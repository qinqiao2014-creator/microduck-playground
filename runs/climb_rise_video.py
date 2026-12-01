"""Render the v14 one-beat step-up from a side camera.

  python runs/climb_rise_video.py --checkpoint <run>/model_xxxx.pt --out fsm/v14

Camera defaults are the ones that worked for v11d: azimuth 90 (side-on),
distance 0.60, elevation -8.  At 110 deg the stair blocks the duck; at 60 deg
it is a rear view.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

import mjlab_microduck.tasks  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from mjlab.utils.wrappers import VideoRecorder  # noqa: E402

import skill_climb_rise as sk  # noqa: E402

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--out", default="fsm/v14")
  ap.add_argument("--riser", type=float, default=0.012)
  ap.add_argument("--n-steps", type=int, default=sk.TRAIN_N_STEPS)
  ap.add_argument("--envs", type=int, default=16)
  ap.add_argument("--seconds", type=float, default=7.0)
  ap.add_argument("--focus", type=int, default=0)
  ap.add_argument("--azimuth", type=float, default=90.0)
  ap.add_argument("--distance", type=float, default=0.60)
  ap.add_argument("--elevation", type=float, default=-8.0)
  ap.add_argument("--width", type=int, default=960)
  ap.add_argument("--height", type=int, default=540)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--look-dx", type=float, default=-0.02,
                  help="camera target offset past EDGE, m; use ~0.10 on a "
                       "multi-tread stair so the whole flight is in frame")
  ap.add_argument("--look-z", type=float, default=0.045,
                  help="camera target height, m")
  ap.add_argument("--mixed", action="store_true",
                  help="cheat the camera: one env starts on the floor, others "
                       "already up, so the video shows both states")
  args = ap.parse_args()

  configure_torch_backends()
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = args.envs
  cfg.seed = 0
  sk.apply_climb_rise(cfg, riser=args.riser, n_steps=args.n_steps)
  cmd = cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (sk.GO_VX, sk.GO_VX)
  cmd.rel_standing_envs = 0.0
  cmd.resampling_time_range = (1e6, 1e6)
  cfg.episode_length_s = args.seconds
  cfg.seed = args.seed

  cfg.viewer.distance = args.distance
  cfg.viewer.elevation = args.elevation
  cfg.viewer.azimuth = args.azimuth
  cfg.viewer.height = args.height
  cfg.viewer.width = args.width

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array")
  origin = env.scene.env_origins[args.focus].cpu().numpy()
  # Frame the whole staircase, not just the first riser: on n_steps treads the
  # duck ends up (n_steps * TREAD) forward and (n_steps * riser) high, so a
  # camera pinned to the first edge films an empty floor by second 4.
  cfg.viewer.lookat = (float(origin[0]) + sk.EDGE + args.look_dx,
                       float(origin[1]), args.look_z)

  fps = int(round(1.0 / env.step_dt))
  os.makedirs(args.out, exist_ok=True)
  env = VideoRecorder(
    env, video_folder=args.out, step_trigger=lambda s: s == 0,
    video_length=int(args.seconds * fps), name_prefix="climb_rise",
    disable_logger=True,
  )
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
  n = args.envs
  risen_any = torch.zeros(n, dtype=torch.bool, device="cuda:0")
  trace = {i: [] for i in range(n)}

  for _ in range(int(args.seconds / u.step_dt)):
    cb[:, 0] = sk.GO_VX
    with torch.no_grad():
      a = pol(obs)
    obs, _, _, _ = env.step(a)
    lv = sk.level_now(u, fc, args.riser, args.n_steps)
    risen = sk.is_risen(u, fc, args.riser, args.n_steps)
    risen_any |= risen
    for i in range(n):
      trace[i].append({"t": None, "level": int(lv[i]), "risen": bool(risen[i])})

  summary = {
      "checkpoint": args.checkpoint,
      "riser_mm": args.riser * 1000,
      "envs": n,
      "reached_riser_1": int((sk.level_now(u, fc, args.riser, args.n_steps) >= 1).sum()),
      "risen_now": int(sk.is_risen(u, fc, args.riser, args.n_steps).sum()),
      "risen_any": int(risen_any.sum()),
  }
  with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
