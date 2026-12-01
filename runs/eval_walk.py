"""Evaluate a walking checkpoint at a fixed velocity command and record a video.

Usage:
  uv run python runs/eval_walk.py --checkpoint <path.pt> --vx 0.25 --seconds 20 \
      --out runs/eval/vx025 --device cuda:0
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
from mjlab.utils.wrappers import VideoRecorder

# Must match the task the policy was trained on, otherwise the network sees an
# observation vector built from a different config (head/body pose command
# ranges differ between the velocity and running tasks) and behaves nonsense.
TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--vx", type=float, default=0.0)
  ap.add_argument("--vy", type=float, default=0.0)
  ap.add_argument("--wz", type=float, default=0.0)
  ap.add_argument("--seconds", type=float, default=20.0)
  ap.add_argument("--out", required=True, help="output dir for video")
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--distance", type=float, default=1.1)
  ap.add_argument("--elevation", type=float, default=-8.0)
  ap.add_argument("--azimuth", type=float, default=100.0)
  ap.add_argument("--height", type=int, default=640)
  ap.add_argument("--width", type=int, default=960)
  args = ap.parse_args()

  configure_torch_backends()
  out_dir = Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)

  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = 1
  cfg.seed = args.seed
  cfg.viewer.distance = args.distance
  cfg.viewer.elevation = args.elevation
  cfg.viewer.azimuth = args.azimuth
  cfg.viewer.lookat = (0.0, 0.0, 0.12)
  cfg.viewer.height = args.height
  cfg.viewer.width = args.width

  cmd = cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (args.vx, args.vx)
  cmd.ranges.lin_vel_y = (args.vy, args.vy)
  cmd.ranges.ang_vel_z = (args.wz, args.wz)
  cmd.rel_standing_envs = 0.0
  cmd.rel_heading_envs = 0.0

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode="rgb_array")
  fps = int(round(1.0 / env.step_dt))
  n_steps = int(round(args.seconds * fps))

  env = VideoRecorder(
    env,
    video_folder=out_dir,
    step_trigger=lambda s: s == 0,
    video_length=n_steps,
    name_prefix="eval",
    disable_logger=True,
  )
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(TASK)
  runner = runner_cls(env, asdict(agent_cfg), device=args.device)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True,
              map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)

  obs, _ = env.reset()
  robot = env.unwrapped.scene["robot"]

  vxs, wys, hzs, fell = [], [], [], 0
  p0 = None
  for i in range(n_steps):
    with torch.no_grad():
      action = policy(obs)
    obs, _, dones, _ = env.step(action)
    lin = robot.data.root_link_lin_vel_b[0].cpu()
    ang = robot.data.root_link_ang_vel_b[0].cpu()
    pos = robot.data.root_link_pos_w[0].cpu()
    grav = robot.data.projected_gravity_b[0].cpu()
    if p0 is None:
      p0 = pos
    vxs.append(float(lin[0]))
    hzs.append(float(ang[2]))
    h = float(pos[2])
    upright = -float(grav[2])  # 1.0 = perfectly upright
    if upright < 0.5 or h < 0.05:
      fell += 1
    if i % fps == 0:
      print(
        f"t={i / fps:5.1f}s  vx={float(lin[0]):+.3f}  vy={float(lin[1]):+.3f}  "
        f"wz={float(ang[2]):+.3f}  h={h:.3f}  upright={upright:+.2f}"
        f"{'  <-- FALLEN' if upright < 0.5 or h < 0.05 else ''}",
        flush=True,
      )
    del dones

  mean_vx = sum(vxs) / len(vxs)
  last = vxs[len(vxs) // 4:]  # steady-state window (skip spin-up)
  mean_vx_ss = sum(last) / len(last)
  mean_wz = sum(hzs) / len(hzs)
  summary = {
    "checkpoint": str(args.checkpoint),
    "command": {"vx": args.vx, "vy": args.vy, "wz": args.wz},
    "seconds": args.seconds,
    "mean_vx": round(mean_vx, 4),
    "mean_vx_steady": round(mean_vx_ss, 4),
    "mean_wz": round(mean_wz, 4),
    "fall_steps": fell,
    "fall_fraction": round(fell / n_steps, 3),
    "distance_m": round(float(robot.data.root_link_pos_w[0][0].cpu()) - float(p0[0]), 3),
  }
  print(json.dumps(summary, ensure_ascii=False, indent=2))
  (out_dir / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
  main()
