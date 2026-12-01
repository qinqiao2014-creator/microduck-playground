"""Render the get-up skill: duck lying on its side -> stands up.

Side-lying is the pose the ledge fall actually produces (the FSM measured
tilt 61-90 deg), and it is the pose that used to fail 32/32. This script
records exactly that start so the video shows the real thing, not a
convenient reset.

  python runs/standup_demo.py --checkpoint <ckpt.pt> --video runs/fsm/getup1
"""

from __future__ import annotations

import argparse
import os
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
from mjlab.utils.wrappers.video_recorder import VideoRecorder

TASK = "Mjlab-StandUp-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--envs", type=int, default=4)
  ap.add_argument("--seconds", type=float, default=8.0)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--video", required=True)
  ap.add_argument("--focus", type=int, default=0)
  ap.add_argument("--distance", type=float, default=0.50)
  ap.add_argument("--elevation", type=float, default=-10.0)
  ap.add_argument("--azimuth", type=float, default=60.0)
  ap.add_argument("--height", type=int, default=700)
  ap.add_argument("--width", type=int, default=1000)
  args = ap.parse_args()

  configure_torch_backends()
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = args.envs
  cfg.seed = args.seed
  cfg.episode_length_s = args.seconds + 4.0

  cfg.viewer.distance = args.distance
  cfg.viewer.elevation = args.elevation
  cfg.viewer.azimuth = args.azimuth
  cfg.viewer.height = args.height
  cfg.viewer.width = args.width

  video = Path(args.video)
  video.mkdir(parents=True, exist_ok=True)

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode="rgb_array")
  origin = env.scene.env_origins[args.focus].cpu().numpy()
  cfg.viewer.lookat = (float(origin[0]), float(origin[1]), 0.05)
  fps = int(round(1.0 / env.step_dt))
  env = VideoRecorder(
    env, video_folder=video, step_trigger=lambda s: s == 0,
    video_length=int(args.seconds * fps), name_prefix="getup", disable_logger=True,
  )
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(TASK)
  runner = runner_cls(env, asdict(agent_cfg), device=args.device)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True,
              map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)

  obs, _ = env.reset()
  u = env.unwrapped
  robot = u.scene["robot"]

  # lay every duck flat on its side, feet to the -y direction, and give it a
  # moment to settle onto the floor before the policy takes over
  s = 2.0 ** -0.5
  q = torch.tensor([s, s, -s, s], device=u.device)
  u.sim.data.qpos[:, 2] = 0.08
  u.sim.data.qpos[:, 3:7] = q.unsqueeze(0)
  u.sim.data.qvel[:, :6] = 0.0
  n_act = getattr(env, "num_actions", None) or u.action_manager.total_action_dim
  env.step(torch.zeros((args.envs, n_act), device=u.device))

  n_steps = int(args.seconds / u.step_dt)
  for _ in range(n_steps):
    with torch.no_grad():
      action = policy(obs)
    obs, _, _, _ = env.step(action)

  grav = robot.data.projected_gravity_b
  tilt = torch.rad2deg(torch.acos((-grav[:, 2]).clamp(-1.0, 1.0)))
  z = robot.data.root_link_pos_w[:, 2] - u.scene.env_origins[:, 2]
  print("[getup] final tilt deg =", [round(float(v), 1) for v in tilt.cpu()])
  print("[getup] final trunk z  =", [round(float(v), 3) for v in z.cpu()])
  print("[getup] video ->", video)


if __name__ == "__main__":
  main()
