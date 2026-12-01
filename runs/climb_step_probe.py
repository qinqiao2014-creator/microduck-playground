"""Gate for the go/hold climb skill: does it step, hold, then step again?

The v10 single-step skill scored 99.3 % on its own test and still froze in the
state machine, because "it climbed once" was never the requirement.  What the
robot has to survive is the sequence:

  1. GO              -> both feet onto riser 1
  2. HOLD  (vx = 0)  -> stay there, body still
  3. GO again        -> both feet onto riser 2

so each stage is reported separately and posture is measured too, otherwise a
policy that climbs but collapses onto its belly hides behind one aggregate
number.

One cycle per episode, and the episode is left to expire: the env's own reset is
the only spawn guaranteed to be correct.  An earlier version teleported the duck
back between cycles and produced nonsense twice over -- it spawned hanging at
125 mm, which put both ankles inside level 1's 33-43 mm band so "climbed level 1"
fired 0.16 s into every cycle; once that was tightened the teleport stopped
settling at all and the numbers came out at -571 mm.

  python runs/climb_step_probe.py --checkpoint <ckpt.pt> --envs 16 --episodes 8
  python runs/climb_step_probe.py --checkpoint <ckpt.pt> --n-steps 2 --terrain podium
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

import skill_climb_step as sk

TASK = "Mjlab-Running-Flat-MicroDuck"

RISE_S = 3.5        # time allowed for one riser
HOLD_S = 1.0        # length of the commanded pause
HOLD_DRIFT = 0.025  # m; more root movement than this during HOLD = not held


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--riser", type=float, default=0.012)
  ap.add_argument("--n-steps", type=int, default=sk.TRAIN_N_STEPS)
  ap.add_argument("--terrain", default="stair", choices=("stair", "podium"))
  ap.add_argument("--envs", type=int, default=16)
  ap.add_argument("--episodes", type=int, default=8)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", default="runs/probe_climb_step.json")
  args = ap.parse_args()

  cycle_s = RISE_S + HOLD_S + RISE_S
  configure_torch_backends()
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = args.envs
  cfg.seed = args.seed
  sk.apply_climb_step(cfg, riser=args.riser, n_steps=args.n_steps,
                      terrain=args.terrain)

  # the probe drives the command by hand; an episode is exactly one cycle, so
  # the timeout does the reset and every cycle starts from the spawn pose
  cmd_cfg = cfg.commands["twist"]
  cmd_cfg.rel_standing_envs = 0.0
  cmd_cfg.rel_heading_envs = 0.0
  cmd_cfg.resampling_time_range = (1e6, 1e6)
  cfg.episode_length_s = cycle_s + 0.6

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(TASK)
  runner = runner_cls(env, asdict(agent_cfg), device=args.device)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True,
              map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)

  obs, _ = env.reset()
  u = env.unwrapped
  n = args.envs
  dt = u.step_dt
  robot = u.scene["robot"]
  cmd_buf = u.command_manager.get_command("twist")
  foot_cfg = sk.SceneEntityCfg("robot", body_names=sk.FOOT_BODIES)
  origin_x = u.scene.env_origins[:, 0]
  origin_z = u.scene.env_origins[:, 2]

  def feet_on(level: int) -> torch.Tensor:
    """Has the body actually got onto tread `level`?

    Root X, not ankle height: the ankle body reads 35-39 mm both on the floor
    and on tread 1, so a height test cannot tell the two apart (that is what
    made the previous reward believe the climb was already done).  "Body 20 mm
    past that riser's edge" is unambiguous.  Returned per-env, wrapped to the
    (n, 1) shape the callers use for `.all(dim=1)`.
    """
    edge = sk.EDGE + (level - 1) * sk.TREAD + 0.02
    return (root_x() > edge).unsqueeze(-1)

  def posture() -> tuple[torch.Tensor, torch.Tensor]:
    lv = sk.level_now(u, foot_cfg, args.riser, args.n_steps)
    z_rel = (robot.data.root_link_pos_w[:, 2] - origin_z) - lv * args.riser
    grav = robot.data.projected_gravity_b
    tilt = torch.rad2deg(torch.acos((-grav[:, 2]).clamp(-1.0, 1.0)))
    return z_rel, tilt

  def root_x() -> torch.Tensor:
    return robot.data.root_link_pos_w[:, 0] - origin_x

  # stage per env: 0 = go for level 1, 1 = hold, 2 = go for level 2, -1 = idle
  stage = [0] * n
  t_stage = [0.0] * n
  rec = [dict(t1=None, held=None, drift=0.0, t2=None, z_min=9.0, tilt_max=0.0,
              x_at_hold=0.0) for _ in range(n)]
  done_count = [0] * n
  finished: list[dict] = []

  def blank() -> dict:
    return dict(t1=None, held=None, drift=0.0, t2=None, z_min=9.0,
                tilt_max=0.0, x_at_hold=0.0)

  def record(i: int, outcome: str) -> None:
    r = rec[i]
    if done_count[i] < args.episodes:
      done_count[i] += 1
      finished.append(dict(
        env=i, outcome=outcome, t1=r["t1"], held=r["held"], t2=r["t2"],
        drift_mm=round(r["drift"] * 1000, 1),
        z_min_mm=round(r["z_min"] * 1000, 1) if r["z_min"] < 9000 else None,
        tilt_max_deg=round(r["tilt_max"], 1),
      ))

  max_steps = int((cycle_s + 3.0) / dt) * (args.episodes + 1)
  for _ in range(max_steps):
    vx_cmd = torch.tensor(
      [0.0 if s in (1, -1) else sk.GO_VX for s in stage], device=u.device)
    cmd_buf[:, 0] = vx_cmd
    cmd_buf[:, 1] = 0.0
    cmd_buf[:, 2] = 0.0

    with torch.no_grad():
      action = policy(obs)
    obs, _, dones, _ = env.step(action)
    done = dones.cpu().bool()

    b1 = feet_on(1).all(dim=1).cpu()
    b2 = feet_on(2).all(dim=1).cpu()
    z_rel, tilt = posture()
    z_rel, tilt = z_rel.cpu(), tilt.cpu()
    rx = root_x().cpu()

    for i in range(n):
      if done[i]:
        if stage[i] == 0:
          record(i, "episode_ended_before_level1")
        elif stage[i] == 1:
          record(i, "episode_ended_during_hold")
        elif stage[i] == 2:
          record(i, "stuck_on_level2")
        stage[i] = 0
        t_stage[i] = 0.0
        rec[i] = blank()
        continue

      if stage[i] == -1:
        continue

      t_stage[i] += dt
      r = rec[i]
      if stage[i] != 1:
        r["z_min"] = min(r["z_min"], float(z_rel[i]))
        r["tilt_max"] = max(r["tilt_max"], float(tilt[i]))

      if stage[i] == 0:
        if bool(b1[i]):
          r["t1"] = round(t_stage[i], 2)
          r["x_at_hold"] = float(rx[i])
          stage[i] = 1
          t_stage[i] = 0.0
        elif t_stage[i] > RISE_S:
          r["t1"] = -1.0
          stage[i] = 1          # still run the hold, to see what it does
          t_stage[i] = 0.0
      elif stage[i] == 1:
        r["drift"] = max(r["drift"], abs(float(rx[i]) - r["x_at_hold"]))
        if t_stage[i] >= HOLD_S:
          r["held"] = bool(b1[i]) and r["drift"] <= HOLD_DRIFT
          stage[i] = 2
          t_stage[i] = 0.0
      else:
        if bool(b2[i]):
          r["t2"] = round(t_stage[i], 2)
          record(i, "ok")
          stage[i] = -1
        elif t_stage[i] > RISE_S:
          r["t2"] = -1.0
          record(i, "stuck_on_level2")
          stage[i] = -1

    if all(c >= args.episodes for c in done_count):
      break

  total = len(finished) or 1
  first = [f for f in finished if f["t1"] is not None and f["t1"] > 0]
  held = [f for f in first if f["held"]]
  two = [f for f in held if f["t2"] is not None and f["t2"] > 0]
  zs = [f["z_min_mm"] for f in finished if f["z_min_mm"] is not None]
  ts = [f["tilt_max_deg"] for f in finished if f["tilt_max_deg"] > 0]
  t1s = [f["t1"] for f in first]
  out = {
    "checkpoint": args.checkpoint,
    "terrain": args.terrain,
    "n_steps": args.n_steps,
    "riser_mm": args.riser * 1000,
    "cycles_measured": len(finished),
    "level1_rate": round(len(first) / total, 3),
    "hold_rate": round(len(held) / total, 3),
    "level2_rate": round(len(two) / total, 3),
    "level1_seconds_median": round(statistics.median(t1s), 2) if t1s else None,
    "trunk_z_min_mm_median": round(statistics.median(zs), 1) if zs else None,
    "tilt_max_deg_median": round(statistics.median(ts), 1) if ts else None,
    "cycles": finished,
  }
  Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
  print(json.dumps({k: v for k, v in out.items() if k != "cycles"}, indent=2))


if __name__ == "__main__":
  main()
