"""Measure whether a get-up checkpoint can actually stand, over many episodes.

Mirrors the FSM's own criteria so the numbers mean the same thing:
  stood  -> tilt < 20 deg AND trunk z > 0.100, held for >= 0.25 s
  failed -> episode ended without ever satisfying that

Starts every episode from the get-up task's own reset distribution (face-down /
sitting / standing), and reports the two groups separately, because a duck that
only "stands" when it was already standing is useless after a fall.

  python runs/standup_probe.py --checkpoint <ckpt.pt> --envs 16 --episodes 12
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

TASK = "Mjlab-StandUp-Flat-MicroDuck"
UP_TILT = 20.0
UP_Z = 0.100
HOLD_S = 0.25


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--envs", type=int, default=16)
  ap.add_argument("--episodes", type=int, default=12)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", default="runs/probe_standup.json")
  ap.add_argument("--start-side", action="store_true",
                  help="force every episode to start lying on its side, which is "
                       "the pose the ledge fall actually produces (FSM measured "
                       "tilt 61-90 deg). The stock reset never samples it dead-on, "
                       "so the default probe flatters the policy.")
  args = ap.parse_args()

  configure_torch_backends()
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = args.envs
  cfg.seed = args.seed

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(TASK)
  runner = runner_cls(env, asdict(agent_cfg), device=args.device)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True,
              map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)

  obs, _ = env.reset()
  u = env.unwrapped
  robot = u.scene["robot"]
  n = args.envs
  dt = u.step_dt

  def state() -> tuple[torch.Tensor, torch.Tensor]:
    grav = robot.data.projected_gravity_b
    cos_tilt = (-grav[:, 2]).clamp(-1.0, 1.0)
    tilt = torch.rad2deg(torch.acos(cos_tilt))
    z = robot.data.root_link_pos_w[:, 2] - u.scene.env_origins[:, 2]
    return tilt, z

  def force_side(ids: torch.Tensor | None = None) -> None:
    """Teleport envs into a side-lying pose on the ground."""
    s = 2.0 ** -0.5
    q = torch.tensor([s, s, -s, s], device=u.device)   # supine, rolled 90 deg
    if ids is None:
      u.sim.data.qpos[:, 2] = 0.08
      u.sim.data.qpos[:, 3:7] = q.unsqueeze(0)
      u.sim.data.qvel[:, :6] = 0.0
    else:
      u.sim.data.qpos[ids, 2] = 0.08
      u.sim.data.qpos[ids, 3:7] = q.unsqueeze(0)
      u.sim.data.qvel[ids, :6] = 0.0

  if args.start_side:
    force_side()

  # record the starting pose class of each episode: is the duck already up?
  tilt0, z0 = state()
  start_up = ((tilt0 < UP_TILT) & (z0 > UP_Z)).cpu().tolist()
  start_tilt = [round(float(v), 1) for v in tilt0.cpu()]
  start_z = [round(float(v), 3) for v in z0.cpu()]

  cur = [dict(hold=0.0, stood=False, best_tilt=180.0, best_z=-9.0,
              t_stood=None, steps=0) for _ in range(n)]
  finished: list[dict] = []
  per_env = [0] * n
  max_steps = int(12.0 / dt)
  latest = [x for x in start_up]

  for step in range(max_steps):
    with torch.no_grad():
      action = policy(obs)
    obs, _, dones, _ = env.step(action)
    tilt, z = state()
    tilt_l, z_l = tilt.cpu().tolist(), z.cpu().tolist()
    done = dones.cpu().bool()

    for i in range(n):
      c = cur[i]
      c["steps"] += 1
      up = tilt_l[i] < UP_TILT and z_l[i] > UP_Z
      c["hold"] = c["hold"] + dt if up else 0.0
      c["best_tilt"] = min(c["best_tilt"], tilt_l[i])
      c["best_z"] = max(c["best_z"], z_l[i])
      if c["hold"] >= HOLD_S and not c["stood"]:
        c["stood"] = True
        c["t_stood"] = round(c["steps"] * dt, 2)

      if done[i]:
        if per_env[i] >= args.episodes:
          continue
        per_env[i] += 1
        finished.append(dict(
          env=i,
          start="already_up" if latest[i] else "down",
          start_tilt=start_tilt[i], start_z=start_z[i],
          outcome="stood" if c["stood"] else "failed",
          t_stood=c["t_stood"],
          seconds=round(c["steps"] * dt, 2),
          best_tilt=round(c["best_tilt"], 1), best_z=round(c["best_z"], 3),
        ))
        cur[i] = dict(hold=0.0, stood=False, best_tilt=180.0, best_z=-9.0,
                      t_stood=None, steps=0)
        # the env was reset in place: this is the new episode's start pose
        t_new = float(tilt[i])
        z_new = float(z[i])
        latest[i] = t_new < UP_TILT and z_new > UP_Z
        start_tilt[i] = round(t_new, 1)
        start_z[i] = round(z_new, 3)

    if args.start_side and bool(done.any()):
      force_side(torch.nonzero(done, as_tuple=False).flatten().to(u.device))
      # re-read the pose we just wrote so the next episode is bucketed correctly
      tilt2, z2 = state()
      for i in range(n):
        if bool(done[i]):
          start_tilt[i] = round(float(tilt2[i]), 1)
          start_z[i] = round(float(z2[i]), 3)
          latest[i] = float(tilt2[i]) < UP_TILT and float(z2[i]) > UP_Z

    if all(c >= args.episodes for c in per_env):
      break

  def rate(sub: list[dict]) -> float:
    return round(sum(1 for f in sub if f["outcome"] == "stood") / len(sub), 3) if sub else 0.0

  down = [f for f in finished if f["start"] == "down"]
  up = [f for f in finished if f["start"] == "already_up"]
  stood_t = [f["t_stood"] for f in down if f["t_stood"] is not None]
  out = {
    "checkpoint": args.checkpoint,
    "episodes_measured": len(finished),
    "stood_rate": rate(finished),
    "stood_rate_from_down": rate(down),
    "stood_rate_already_up": rate(up),
    "n_from_down": len(down),
    "n_already_up": len(up),
    "t_stood_median_from_down": round(statistics.median(stood_t), 2) if stood_t else None,
    "episodes": finished,
  }
  Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
  print(json.dumps({k: v for k, v in out.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
  main()
