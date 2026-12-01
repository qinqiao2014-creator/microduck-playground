"""Success gate for the step-up skill, measured with the *trained* criterion.

`s1_probe.py` classifies an episode as "crossed" when the trunk passes a
distance threshold (stair_cfg's `reached_top`).  The skill itself was trained
with a different, stricter rule -- `skill_step_up.both_feet_up`: both ankles
raised >= 60 % of a riser, trunk past the edge, held 0.25 s.  The FSM uses that
same rule, so the gate has to as well, otherwise a policy can look like 97 %
here and then stall in the state machine (that happened on 2026-11-03).

  python runs/stepup_probe.py --checkpoint <ckpt.pt> --n-steps 2 --riser 0.012 \
      --vx 0.10 --envs 16 --episodes 12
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

import skill_step_up as sk

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--n-steps", type=int, default=2)
  ap.add_argument("--riser", type=float, default=0.012)
  ap.add_argument("--vx", type=float, default=0.10)
  ap.add_argument("--envs", type=int, default=16)
  ap.add_argument("--episodes", type=int, default=12)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--seconds", type=float, default=8.0,
                  help="how long to keep the world running (episodes are short)")
  ap.add_argument("--out", default="runs/probe_stepup.json")
  args = ap.parse_args()

  configure_torch_backends()
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = args.envs
  cfg.seed = args.seed
  sk.apply_step_up(cfg, riser=args.riser, n_steps=args.n_steps)

  cmd = cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (args.vx, args.vx)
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

  cur = [dict(steps=0) for _ in range(n)]
  finished: list[dict] = []
  per_env = [0] * n
  max_steps = int(args.seconds / dt)

  for _ in range(max_steps):
    with torch.no_grad():
      action = policy(obs)
    obs, _, dones, _ = env.step(action)
    done = dones.cpu().bool()

    reasons: dict[int, list[str]] = {}
    for name, flags in tm._term_dones.items():
      f = flags.cpu().bool()
      for i in torch.nonzero(f).flatten().tolist():
        reasons.setdefault(i, []).append(name)

    for i in range(n):
      cur[i]["steps"] += 1
      if done[i]:
        if per_env[i] >= args.episodes:
          continue
        per_env[i] += 1
        rs = reasons.get(i, [])
        if "both_feet_up" in rs:
          outcome = "crossed"
        elif any(k in rs for k in ("fell_over", "fell_into_void", "nan_state")):
          outcome = "fell"
        elif "time_out" in rs:
          outcome = "stall"
        else:
          outcome = "other:" + ",".join(rs) if rs else "other:unknown"
        finished.append(dict(env=i, outcome=outcome, reasons=rs,
                             seconds=round(cur[i]["steps"] * dt, 2)))
        cur[i] = dict(steps=0)

    if all(c >= args.episodes for c in per_env):
      break

  total = len(finished) or 1
  crossed = sum(1 for f in finished if f["outcome"] == "crossed")
  times = [f["seconds"] for f in finished if f["outcome"] == "crossed"]
  out = {
    "checkpoint": args.checkpoint,
    "stair": {"n_steps": args.n_steps, "riser_mm": args.riser * 1000},
    "vx": args.vx,
    "criterion": "both_feet_up (trained)",
    "episodes_measured": len(finished),
    "crossed": crossed,
    "cross_rate": round(crossed / total, 3),
    "stall": sum(1 for f in finished if f["outcome"] == "stall"),
    "fell": sum(1 for f in finished if f["outcome"] == "fell"),
    "other": sum(1 for f in finished if f["outcome"].startswith("other")),
    "crossed_seconds_median": round(statistics.median(times), 2) if times else None,
    "episodes": finished,
  }
  Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
  print(json.dumps({k: v for k, v in out.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
  main()
