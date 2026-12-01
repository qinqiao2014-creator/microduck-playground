"""Measure the continuous climb: how many risers does one episode get up?

Success is read off ROOT X, never off ankle height -- the ankle body moves 12 mm
with crouch depth, which is one whole riser, so it cannot tell a duck on the
tread from a duck squatting on the floor.  Reporting this wrong is what produced
v10's fictitious 99.3 %.

Reported per episode:
  max_level   how many risers up the body got (0 = never crossed riser 1)
  trunk_z     median trunk height while climbing, and its minimum
  tilt_deg    max tilt from vertical
  fell        whether the run ended by falling
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

import skill_climb_flow as sk

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--riser", type=float, default=0.012)
  ap.add_argument("--n-steps", type=int, default=4)
  ap.add_argument("--terrain", default="stair", choices=("stair", "podium"))
  ap.add_argument("--envs", type=int, default=16)
  ap.add_argument("--episodes", type=int, default=4)
  ap.add_argument("--seconds", type=float, default=9.0)
  ap.add_argument("--out", default="")
  args = ap.parse_args()

  configure_torch_backends()
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = args.envs
  cfg.seed = 0
  sk.apply_climb_flow(cfg, riser=args.riser, n_steps=args.n_steps,
                      terrain=args.terrain)
  cmd = cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (sk.GO_VX, sk.GO_VX)
  cmd.rel_standing_envs = 0.0
  cmd.resampling_time_range = (1e6, 1e6)
  cfg.episode_length_s = args.seconds

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(TASK)(env, asdict(agent_cfg), device="cuda:0")
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True,
              map_location="cuda:0")
  pol = runner.get_inference_policy(device="cuda:0")

  obs, _ = env.reset()
  u = env.unwrapped
  rob = u.scene["robot"]
  fc = sk.SceneEntityCfg("robot", body_names=sk.FOOT_BODIES)
  cb = u.command_manager.get_command("twist")
  ox = u.scene.env_origins[:, 0]
  oz = u.scene.env_origins[:, 2]
  n = args.envs

  max_lv = torch.zeros(n, device="cuda:0")
  trunk = [[] for _ in range(n)]
  tilt_max = torch.zeros(n, device="cuda:0")
  fell = torch.zeros(n, dtype=torch.bool, device="cuda:0")
  finished: list[dict] = []

  for _ in range(int(args.seconds / u.step_dt) + 2):
    cb[:, 0] = sk.GO_VX
    with torch.no_grad():
      a = pol(obs)
    obs, _, done, extras = env.step(a)

    lv = sk.level_now(u, fc, args.riser, args.n_steps)
    max_lv = torch.maximum(max_lv, lv)
    rz = rob.data.root_link_pos_w[:, 2] - oz
    z_rel = rz - lv * args.riser
    # tilt: angle between body up-axis and world up
    quat = rob.data.root_link_quat_w
    w, x, y, zq = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    up_z = 1.0 - 2.0 * (x * x + y * y)
    tilt = torch.rad2deg(torch.acos(up_z.clamp(-1.0, 1.0)))
    tilt_max = torch.maximum(tilt_max, tilt)
    for i in range(n):
      trunk[i].append(float(z_rel[i]))

    time_out = extras.get("time_outs", torch.zeros(n, dtype=torch.bool, device="cuda:0"))
    for i in torch.nonzero(done).flatten().tolist():
      if not bool(time_out[i]):
        fell[i] = True
      finished.append({
        "env": i,
        "level": int(max_lv[i]),
        "fell": bool(fell[i]),
      })
    if torch.all(max_lv >= 1) and len(finished) >= n * args.episodes:
      break

  res = []
  for i in range(n):
    t = trunk[i]
    t_sorted = sorted(t)
    res.append({
      "level": int(max_lv[i]),
      "trunk_med_mm": round(t_sorted[len(t_sorted) // 2] * 1000, 1) if t else 0.0,
      "trunk_min_mm": round(min(t) * 1000, 1) if t else 0.0,
      "tilt_max_deg": round(float(tilt_max[i]), 1),
      "fell": bool(fell[i]),
    })

  lvls = [r["level"] for r in res]
  reached = {k: sum(1 for v in lvls if v >= k) / n for k in range(1, args.n_steps + 1)}
  print(f"\n=== {args.terrain} n_steps={args.n_steps} riser={args.riser*1000:.0f}mm "
        f"envs={n} ===")
  print(f"  level distribution : {sorted(lvls)}")
  for k, v in reached.items():
    print(f"  reached riser {k}  : {v:.1%}")
  print(f"  fell              : {sum(r['fell'] for r in res)}/{n}")
  print(f"  trunk median      : {sorted(r['trunk_med_mm'] for r in res)[n//2]:.1f} mm")
  print(f"  trunk min         : {min(r['trunk_min_mm'] for r in res):.1f} mm")
  print(f"  tilt max          : {max(r['tilt_max_deg'] for r in res):.1f} deg")

  if args.out:
    with open(args.out, "w", encoding="utf-8") as f:
      json.dump({"terrain": args.terrain, "n_steps": args.n_steps,
                 "reached": reached, "rows": res}, f, indent=2)
    print(f"  -> {args.out}")


if __name__ == "__main__":
  main()
