"""Objective gait measurement for a MicroDuck checkpoint.

Eye-balling video frames cannot separate a real gait from a foot-skating cheat.
This script measures, for a fixed velocity command:

  * body-forward speed vs command (steady state)
  * vertical foot lift per foot (max / mean during swing)
  * number of swing events per foot (a "step" = foot rises > LIFT_EPS then lands)
  * left/right alternation (fraction of steps that are properly out of phase)
  * double-support fraction (both feet on the ground)
  * horizontal foot slip while in contact

Usage:
  uv run python runs/gait_stats.py --checkpoint <pt> --vx 0.25 --seconds 8
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

TASK = "Mjlab-Velocity-Flat-MicroDuck"
RUNNING_TASK = "Mjlab-Running-Flat-MicroDuck"
LIFT_EPS = 0.004  # 4 mm above the lowest observed foot height = "lifted"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--vx", type=float, default=0.25)
  ap.add_argument("--seconds", type=float, default=8.0)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--task", default=RUNNING_TASK)
  ap.add_argument("--out", default="")
  args = ap.parse_args()

  configure_torch_backends()
  cfg = load_env_cfg(args.task, play=True)
  agent_cfg = load_rl_cfg(args.task)
  cfg.scene.num_envs = 1
  cfg.seed = args.seed
  cmd = cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (args.vx, args.vx)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 0.0
  cmd.rel_heading_envs = 0.0

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(args.task)
  runner = runner_cls(env, asdict(agent_cfg), device=args.device)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True,
              map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)

  obs, _ = env.reset()
  robot = env.unwrapped.scene["robot"]
  site_names = list(robot.site_names)
  def idx(name: str) -> int:
    return site_names.index(name)
  li, ri = idx("left_foot"), idx("right_foot")

  joint_names = list(robot.joint_names)
  head_joints = [n for n in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
                 if n in joint_names]
  head_ji = [joint_names.index(n) for n in head_joints]
  head_home = robot.data.default_joint_pos[0][head_ji].cpu()

  fps = int(round(1.0 / env.unwrapped.step_dt))
  n = int(round(args.seconds * fps))

  lz_hist: list[float] = []
  rz_hist: list[float] = []
  vx_hist: list[float] = []
  lxy_hist: list[tuple[float, float]] = []
  rxy_hist: list[tuple[float, float]] = []
  head_hist: list[list[float]] = []

  for i in range(n):
    with torch.no_grad():
      action = policy(obs)
    obs, _, _, _ = env.step(action)
    sp = robot.data.site_pos_w[0]
    lz_hist.append(float(sp[li, 2]))
    rz_hist.append(float(sp[ri, 2]))
    lxy_hist.append((float(sp[li, 0]), float(sp[li, 1])))
    rxy_hist.append((float(sp[ri, 0]), float(sp[ri, 1])))
    vx_hist.append(float(robot.data.root_link_lin_vel_b[0, 0]))
    head_hist.append([float(v) for v in robot.data.joint_pos[0][head_ji].cpu()])
    del i

  # Discard the first 20% (spin-up).
  skip = n // 5
  lz = lz_hist[skip:]
  rz = rz_hist[skip:]
  vx = vx_hist[skip:]

  def analyze(z: list[float], xy: list[tuple[float, float]]) -> dict:
    base = min(z)
    lifted = [v > base + LIFT_EPS for v in z]
    steps = 0
    swing_frames = 0
    max_lift = 0.0
    lifts: list[float] = []
    cur: list[float] = []
    for i, up in enumerate(lifted):
      if up:
        swing_frames += 1
        cur.append(z[i] - base)
        max_lift = max(max_lift, z[i] - base)
      elif cur:
        lifts.append(max(cur))
        steps += 1
        cur = []
    # Horizontal slip while in contact.
    slip = 0.0
    slip_n = 0
    for i in range(1, len(z)):
      if not lifted[i]:
        dx = xy[i + skip][0] - xy[i - 1 + skip][0]
        dy = xy[i + skip][1] - xy[i - 1 + skip][1]
        slip += (dx * dx + dy * dy) ** 0.5
        slip_n += 1
    return {
      "steps": steps,
      "mean_lift_during_swing_mm": round(
        1000.0 * (sum(lifts) / len(lifts) if lifts else 0.0), 1),
      "max_lift_mm": round(1000.0 * max_lift, 1),
      "swing_fraction": round(swing_frames / len(z), 3),
      "contact_slip_speed_mps": round(slip / max(slip_n, 1) * fps, 4),
    }

  left = analyze(lz, lxy_hist)
  right = analyze(rz, rxy_hist)

  # Double support: both feet at ground level simultaneously.
  lb, rb = min(lz), min(rz)
  both = sum(
    1 for a, b in zip(lz, rz) if a <= lb + LIFT_EPS and b <= rb + LIFT_EPS
  )
  # Alternation: count frames where exactly one foot is lifted.
  one = sum(
    1 for a, b in zip(lz, rz)
    if (a > lb + LIFT_EPS) != (b > rb + LIFT_EPS)
  )

  mean_vx = sum(vx) / len(vx)
  hs = head_hist[skip:]
  head_report = {}
  for k, name in enumerate(head_joints):
    vals = [row[k] for row in hs]
    mean = sum(vals) / len(vals)
    home = float(head_home[k])
    head_report[name] = {
      "home_deg": round(home * 57.2958, 1),
      "mean_deg": round(mean * 57.2958, 1),
      "error_deg": round((mean - home) * 57.2958, 1),
    }
  # neck_pitch + head_pitch together set how far the head points down.
  pitch_err = 0.0
  for name in ("neck_pitch", "head_pitch"):
    if name in head_report:
      pitch_err += abs(head_report[name]["error_deg"])
  head_report["total_pitch_deviation_deg"] = round(pitch_err, 1)

  summary = {
    "checkpoint": Path(args.checkpoint).name,
    "command_vx": args.vx,
    "mean_vx": round(mean_vx, 4),
    "tracking_ratio": round(mean_vx / args.vx, 3) if args.vx else None,
    "head_joints": head_report,
    "left": left,
    "right": right,
    "double_support_fraction": round(both / len(lz), 3),
    "single_support_fraction": round(one / len(lz), 3),
    "verdict": "",
  }
  total_steps = left["steps"] + right["steps"]
  if abs(args.vx) < 1e-6:
    summary["verdict"] = (
      "STANDING: holding position with both feet planted"
      if abs(mean_vx) < 0.02 and summary["double_support_fraction"] > 0.95
      else "NOT STANDING: drifts while commanded to zero"
    )
  elif total_steps == 0 or max(left["max_lift_mm"], right["max_lift_mm"]) < 8:
    summary["verdict"] = "SKATING: feet never lift off the ground"
  elif summary["single_support_fraction"] < 0.5:
    summary["verdict"] = "WEAK: steps exist but mostly double-support (shuffle)"
  else:
    summary["verdict"] = "WALKING: alternating single-support steps"

  print(json.dumps(summary, indent=2))
  if args.out:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
  main()
