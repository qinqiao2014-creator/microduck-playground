"""Where does the duck actually go on the podium terrain?

Per env it reports the furthest forward reach, the lowest trunk height, and the
reason the episode ended.  Used to check the geometry (does anyone reach the
ledge? does anyone fall into the void? does anyone ever end on
`sequence_complete`?), not to score policies.

  python runs/v8_probe.py --checkpoint logs/.../model_8895.pt --envs 16
"""

from __future__ import annotations

import argparse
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

import duck_v8

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--envs", type=int, default=16)
  ap.add_argument("--steps", type=int, default=900)
  ap.add_argument("--vx", type=float, default=0.15)
  ap.add_argument("--riser", type=float, default=duck_v8.RISER)
  ap.add_argument("--drop", type=float, default=duck_v8.DROP)
  ap.add_argument("--vision", action="store_true")
  args = ap.parse_args()

  configure_torch_backends()
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = args.envs
  duck_v8.apply_podium(cfg, riser=args.riser, drop=args.drop)
  if args.vision:
    from train_v7_percept import add_terrain_vision
    add_terrain_vision(cfg)

  cmd = cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (args.vx, args.vx)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 0.0
  cmd.rel_heading_envs = 0.0

  env = RslRlVecEnvWrapper(
      ManagerBasedRlEnv(cfg=cfg, device="cuda:0"),
      clip_actions=agent_cfg.clip_actions,
  )
  unwrapped = env.unwrapped
  runner_cls = load_runner_cls(TASK)
  runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True,
              map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")

  obs, _ = env.reset()
  robot = unwrapped.scene["robot"]
  origin = unwrapped.scene.env_origins.clone()
  ledge = duck_v8.FLAT_LENGTH / 2 + duck_v8.N_STEPS * duck_v8.TREAD
  far_edge = ledge + duck_v8.RECOVERY_LENGTH
  print(f"origin[0]={origin[0].tolist()} ledge_local={ledge:.3f} "
        f"far_edge_local={far_edge:.3f}")

  n = args.envs
  dt = unwrapped.step_dt
  cl = dict(max_x=-9.0, max_abs_y=0.0, min_z=9.0, steps=0)
  cur = [dict(cl) for _ in range(n)]
  done_rows: list[dict] = []

  for _ in range(args.steps):
    with torch.no_grad():
      act = policy(obs)
    pos = robot.data.root_link_pos_w.clone()   # pre-step (done envs reset in place)
    obs, _, dones, _ = env.step(act)
    x = (pos[:, 0] - origin[:, 0]).cpu()
    y = (pos[:, 1] - origin[:, 1]).cpu()
    z = (pos[:, 2] - origin[:, 2]).cpu()
    done = dones.cpu().bool()
    for i in range(n):
      c = cur[i]
      c["max_x"] = max(c["max_x"], float(x[i]))
      c["max_abs_y"] = max(c["max_abs_y"], abs(float(y[i])))
      c["min_z"] = min(c["min_z"], float(z[i]))
      c["steps"] += 1
      if done[i]:
        tm = unwrapped.termination_manager
        names = [nm for nm, v in tm._term_dones.items() if bool(v[i])]
        done_rows.append(dict(max_x=c["max_x"], max_abs_y=c["max_abs_y"],
                              min_z=c["min_z"], steps=c["steps"],
                              end_x=float(x[i]), end_y=float(y[i]),
                              why=",".join(names)))
        cur[i] = dict(cl)
    if len(done_rows) >= 200:
      break

  half_w = duck_v8.TILE_SIZE[1] / 2.0
  print(f"{len(done_rows)} episodes   (tile half-width {half_w:.2f} m)")
  counts: dict[str, int] = {}
  for r in done_rows:
    counts[r["why"]] = counts.get(r["why"], 0) + 1
  for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
    print(f"  {k:34s} {v:3d}  ({v/len(done_rows)*100:.0f}%)")
  off_side = sum(1 for r in done_rows if r["max_abs_y"] > half_w - 0.06)
  print(f"  reached the side edge: {off_side}/{len(done_rows)}")
  for r in done_rows[:20]:
    tag = ("never reached steps" if r["max_x"] < ledge else
           "stopped at ledge" if r["max_x"] < far_edge - 0.2 else
           "crossed the floor")
    print(f"  max_x={r['max_x']:+.3f} max|y|={r['max_abs_y']:.3f} "
          f"min_z={r['min_z']:+.3f} t={r['steps']*dt:5.2f}s "
          f"end=({r['end_x']:+.2f},{r['end_y']:+.2f}) "
          f"why={r['why']:30s} {tag}")


if __name__ == "__main__":
  main()
