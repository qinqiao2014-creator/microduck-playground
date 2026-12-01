"""Render the stair terrain exactly as the training config builds it."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import stair_cfg

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", default="runs/stair_view.png")
  ap.add_argument("--n-steps", type=int, default=12)
  ap.add_argument("--riser", type=float, default=0.024)
  ap.add_argument("--distance", type=float, default=1.3)
  ap.add_argument("--elevation", type=float, default=-10.0)
  ap.add_argument("--azimuth", type=float, default=100.0)
  ap.add_argument("--dz", type=float, default=0.12)
  ap.add_argument("--dx", type=float, default=0.55)
  ap.add_argument("--height", type=int, default=720)
  ap.add_argument("--width", type=int, default=1080)
  args = ap.parse_args()

  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 1
  stair_cfg.apply_stair(cfg, play=True, n_steps=args.n_steps, riser=args.riser,
                        num_rows=1)
  cfg.viewer.distance = args.distance
  cfg.viewer.elevation = args.elevation
  cfg.viewer.azimuth = args.azimuth
  cfg.viewer.height = args.height
  cfg.viewer.width = args.width

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array")
  env.reset()
  robot = env.scene["robot"]
  pos = robot.data.root_link_pos_w[0].cpu().numpy()
  origin = env.scene.env_origins[0].cpu().numpy()

  # Aim halfway between the spawn point and the middle of the staircase.
  stair_mid = origin[0] + stair_cfg.FLAT_LENGTH / 2.0 + args.n_steps * stair_cfg.TREAD / 2.0
  lookat = (float((pos[0] + stair_mid) / 2 + args.dx), 0.0,
            float(args.dz * (args.n_steps * args.riser) / 0.288 + 0.05))
  cfg.viewer.lookat = lookat
  for attr, val in (("lookat", lookat), ("distance", cfg.viewer.distance),
                    ("elevation", cfg.viewer.elevation),
                    ("azimuth", cfg.viewer.azimuth)):
    if hasattr(env, "viewer") and env.viewer is not None:
      try:
        setattr(env.viewer, attr, val)
      except Exception:
        pass

  frame = np.asarray(env.render())
  Image.fromarray(frame).save(args.out)
  print(f"saved {args.out} spawn={np.round(pos,3)} origin={np.round(origin,3)} "
        f"stair_mid={stair_mid:.2f} lookat={lookat}")
  env.close()


if __name__ == "__main__":
  main()
