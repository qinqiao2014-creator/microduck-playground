"""Measure how often a stair checkpoint actually clears the step, over many episodes.

No video, no training. Runs N envs in parallel on the same stair geometry the
policy trained on and classifies every finished episode:

  crossed  -> trunk went past the step (dx > top_distance)
  stall    -> episode ended without crossing and without falling
  fell     -> trunk dropped / tipped over

Also records how long each episode spent dithering *at the lip* (dx inside a
narrow band just below the step edge), which is the thing the eye notices.

Usage:
  python runs/s1_probe.py --checkpoint <ckpt.pt> --n-steps 1 --riser 0.004 \
      --vx 0.15 --envs 8 --episodes 4
"""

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

import stair_cfg

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-steps", type=int, default=1)
    ap.add_argument("--riser", type=float, default=0.004)
    ap.add_argument("--vx", type=float, default=0.15)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/probe_s1.json")
    args = ap.parse_args()

    configure_torch_backends()
    cfg = load_env_cfg(TASK, play=True)
    agent_cfg = load_rl_cfg(TASK)
    cfg.scene.num_envs = args.envs
    cfg.seed = args.seed
    stair_cfg.apply_stair(cfg, play=True, n_steps=args.n_steps,
                          riser=args.riser, num_rows=1)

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
    robot = u.scene["robot"]
    n = args.envs
    top_distance = stair_cfg.FLAT_LENGTH / 2.0 + args.n_steps * stair_cfg.TREAD + 0.02
    lip_lo, lip_hi = top_distance - 0.16, top_distance - 0.10  # dithering band

    cur = [dict(max_dx=-9e9, max_h=0.0, lip_steps=0, steps=0) for _ in range(n)]
    finished: list[dict] = []
    max_steps = int(90 / u.step_dt)
    per_env = [0] * n
    tm = u.termination_manager

    for step in range(max_steps):
        # state BEFORE the step: env.step() resets done envs in place, so anything
        # read afterwards belongs to the *new* episode.
        dx_pre = (robot.data.root_link_pos_w[:, 0] - u.scene.env_origins[:, 0]).cpu()
        h_pre = robot.data.root_link_pos_w[:, 2].cpu()

        with torch.no_grad():
            action = policy(obs)
        obs, _, dones, _ = env.step(action)
        done = dones.cpu().bool()

        # termination reasons of the step that just finished
        reasons: dict[int, list[str]] = {}
        for name, flags in tm._term_dones.items():
            f = flags.cpu().bool()
            for i in torch.nonzero(f).flatten().tolist():
                reasons.setdefault(i, []).append(name)

        for i in range(n):
            c = cur[i]
            c["max_dx"] = max(c["max_dx"], float(dx_pre[i]))
            c["max_h"] = max(c["max_h"], float(h_pre[i]))
            c["steps"] += 1
            if lip_lo <= float(dx_pre[i]) <= lip_hi:
                c["lip_steps"] += 1
            if done[i]:
                if per_env[i] >= args.episodes:
                    continue
                rs = reasons.get(i, [])
                if "reached_top" in rs:
                    outcome = "crossed"
                elif any(k in rs for k in ("fell_over", "fell_into_void", "nan_state")):
                    outcome = "fell"
                elif "time_out" in rs:
                    outcome = "stall"
                else:
                    outcome = "other:" + ",".join(rs) if rs else "other:unknown"
                finished.append(dict(
                    env=i,
                    outcome=outcome,
                    reasons=rs,
                    max_dx=round(c["max_dx"], 3),
                    max_h=round(c["max_h"], 3),
                    seconds=round(c["steps"] * u.step_dt, 2),
                    lip_seconds=round(c["lip_steps"] * u.step_dt, 2),
                ))
                per_env[i] += 1
                cur[i] = dict(max_dx=-9e9, max_h=0.0, lip_steps=0, steps=0)
        if all(p >= args.episodes for p in per_env):
            break

    outcomes = [f["outcome"] for f in finished]
    total = max(1, len(finished))
    crossed = outcomes.count("crossed")
    lip = [f["lip_seconds"] for f in finished if f["outcome"] == "crossed"]
    summary = {
        "checkpoint": str(args.checkpoint),
        "stair": {"n_steps": args.n_steps, "riser_mm": args.riser * 1000},
        "vx": args.vx,
        "envs": args.envs,
        "episodes_measured": len(finished),
        "crossed": crossed,
        "cross_rate": round(crossed / total, 3),
        "stall": outcomes.count("stall"),
        "fell": outcomes.count("fell"),
        "other": len([o for o in outcomes if o.startswith("other")]),
        "top_distance_m": round(top_distance, 3),
        "median_max_dx": round(statistics.median([f["max_dx"] for f in finished]), 3),
        "crossed_seconds_median": round(statistics.median(
            [f["seconds"] for f in finished if f["outcome"] == "crossed"]), 2) if crossed else None,
        "crossed_lip_seconds_median": round(statistics.median(lip), 2) if lip else None,
        "episodes": finished,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"},
                     ensure_ascii=False, indent=2))
    for f in finished:
        print(f"  env{f['env']:2d} {f['outcome']:16s} max_dx={f['max_dx']:+.3f} "
              f"max_h={f['max_h']:.3f} t={f['seconds']:5.2f}s lip={f['lip_seconds']:5.2f}s "
              f"{','.join(f['reasons'])}")


if __name__ == "__main__":
    main()
