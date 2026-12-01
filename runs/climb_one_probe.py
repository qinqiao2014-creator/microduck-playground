"""Success gate for the climb-and-stop skill, using the *trained* criterion.

Two numbers, and both matter:

  stop_rate   episodes that end by `stopped_on_tread` -- both feet on riser 1's
              tread and the body still for 0.25 s.

  overshoot   max(root x) - (EDGE + TREAD), i.e. how far past riser 1's tread
              the duck got.  A policy can satisfy `stopped_on_tread` on a lucky
              frame and still be the "keep walking" policy this replaces, so
              this says whether it really stopped or carried on to riser 2.
              Negative = never reached the far edge of the first tread.

  python runs/climb_one_probe.py --checkpoint <ckpt.pt> --envs 16 --episodes 12
  python runs/climb_one_probe.py --checkpoint <ckpt.pt> --n-steps 2   # FSM layout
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

import skill_climb_one as sk

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--riser", type=float, default=0.012)
  ap.add_argument("--n-steps", type=int, default=sk.TRAIN_N_STEPS)
  ap.add_argument("--terrain", default="stair", choices=("stair", "podium"),
                  help="stair = training layout; podium = the FSM's layout")
  ap.add_argument("--envs", type=int, default=16)
  ap.add_argument("--episodes", type=int, default=12)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--seconds", type=float, default=8.0)
  ap.add_argument("--out", default="runs/probe_climb_one.json")
  args = ap.parse_args()

  configure_torch_backends()
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = args.envs
  cfg.seed = args.seed
  sk.apply_climb_one(cfg, riser=args.riser, n_steps=args.n_steps,
                     terrain=args.terrain)

  cmd = cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (0.10, 0.10)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 0.0
  cmd.rel_heading_envs = 0.0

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
  tm = u.termination_manager
  robot = u.scene["robot"]
  origin_x = u.scene.env_origins[:, 0]
  tread_far = sk.EDGE + sk.TREAD

  cur = [dict(steps=0, max_x=-9.0, last_vx=0.0) for _ in range(n)]
  finished: list[dict] = []
  per_env = [0] * n
  max_steps = int(args.seconds / dt)

  for _ in range(max_steps):
    with torch.no_grad():
      action = policy(obs)
    obs, _, dones, _ = env.step(action)
    done = dones.cpu().bool()

    root_x = (robot.data.root_link_pos_w[:, 0] - origin_x).cpu()
    vx = torch.nan_to_num(robot.data.root_link_lin_vel_w[:, 0], nan=0.0).cpu()

    reasons: dict[int, list[str]] = {}
    for name, flags in tm._term_dones.items():
      f = flags.cpu().bool()
      for i in torch.nonzero(f).flatten().tolist():
        reasons.setdefault(i, []).append(name)

    for i in range(n):
      if not done[i]:
        cur[i]["steps"] += 1
        cur[i]["max_x"] = max(cur[i]["max_x"], float(root_x[i]))
        cur[i]["last_vx"] = float(vx[i])
        continue
      if per_env[i] >= args.episodes:
        continue
      per_env[i] += 1
      rs = reasons.get(i, [])
      if "stopped_on_tread" in rs:
        outcome = "stopped"
      elif any(k in rs for k in ("fell_over", "fell_into_void", "nan_state")):
        outcome = "fell"
      elif "time_out" in rs:
        outcome = "stall"
      else:
        outcome = "other:" + ",".join(rs) if rs else "other:unknown"
      finished.append(dict(
        env=i, outcome=outcome, reasons=rs,
        seconds=round(cur[i]["steps"] * dt, 2),
        max_x_mm=round(cur[i]["max_x"] * 1000, 1),
        overshoot_mm=round((cur[i]["max_x"] - tread_far) * 1000, 1),
        last_vx=round(cur[i]["last_vx"], 3),
      ))
      cur[i] = dict(steps=0, max_x=-9.0, last_vx=0.0)

    if all(c >= args.episodes for c in per_env):
      break

  total = len(finished) or 1
  stopped = [f for f in finished if f["outcome"] == "stopped"]
  overs = [f["overshoot_mm"] for f in stopped]
  times = [f["seconds"] for f in stopped]
  out = {
    "checkpoint": args.checkpoint,
    "riser_mm": args.riser * 1000,
    "n_steps": args.n_steps,
    "tread_mm": sk.TREAD * 1000,
    "criterion": "stopped_on_tread (trained)",
    "episodes_measured": len(finished),
    "stopped": len(stopped),
    "stop_rate": round(len(stopped) / total, 3),
    "stall": sum(1 for f in finished if f["outcome"] == "stall"),
    "fell": sum(1 for f in finished if f["outcome"] == "fell"),
    "other": sum(1 for f in finished if f["outcome"].startswith("other")),
    "overshoot_mm_median": round(statistics.median(overs), 1) if overs else None,
    "kept_walking": sum(1 for f in stopped if f["overshoot_mm"] > 0),
    "stopped_seconds_median": round(statistics.median(times), 2) if times else None,
    "episodes": finished,
  }
  Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
  print(json.dumps({k: v for k, v in out.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
  main()
