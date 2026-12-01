"""Render the official MicroDuck climb checkpoints with explicit geometry control.

The shipped render_staircase_demo.py hard-codes floor starts and one climb
speed; we need to separate "starts already on the ladder" from "starts on the
floor", and to sweep riser/angle/tread depth.  Geometry is read from the
environment by the task config, so it has to be set before load_env_cfg.

usage:
  python runs/render_official.py --task Mjlab-LadderClimb-MicroDuck \
      --ckpt <path.pt> --out <dir> --floor-prob 0 --speed 0.03 \
      --riser-mm 23 --angle-deg 62 --tread-mm 36
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default="Mjlab-LadderClimb-MicroDuck")
  ap.add_argument("--ckpt", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--seconds", type=float, default=12.0)
  ap.add_argument("--azimuth", type=float, default=120.0)
  ap.add_argument("--elevation", type=float, default=-12.0)
  ap.add_argument("--distance", type=float, default=0.6)
  ap.add_argument("--floor-prob", type=float, default=0.0,
                  help="1.0 = start on the floor, 0.0 = start already on treads")
  ap.add_argument("--speed", type=float, default=0.03,
                  help="climb speed command (m/s)")
  ap.add_argument("--riser-mm", type=float, default=None)
  ap.add_argument("--angle-deg", type=float, default=None)
  ap.add_argument("--tread-mm", type=float, default=None)
  ap.add_argument("--level", type=int, default=None)
  ap.add_argument("--alternating", type=int, default=None,
                  help="1 = staggered treads (one footstep per riser, "
                       "cross-tread); 0 = both columns level (two feet can "
                       "share one tread)")
  ap.add_argument("--width", type=int, default=960)
  ap.add_argument("--height", type=int, default=540)
  ap.add_argument("--effects", type=int, default=0)
  args = ap.parse_args()

  # Geometry must be in the environment before the task config is built.
  if args.riser_mm is not None:
    os.environ["MICRODUCK_LADDER_RISER_MM"] = str(args.riser_mm)
  if args.angle_deg is not None:
    os.environ["MICRODUCK_LADDER_ANGLE_DEG"] = str(args.angle_deg)
  if args.tread_mm is not None:
    os.environ["MICRODUCK_LADDER_TREAD_DEPTH_MM"] = str(args.tread_mm)
  if args.level is not None:
    os.environ["MICRODUCK_LADDER_PLAY_LEVEL"] = str(args.level)
  if args.alternating is not None:
    os.environ["MICRODUCK_LADDER_ALTERNATING"] = str(args.alternating)

  import torch  # noqa: E402
  from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
  from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
  from mjlab.tasks.registry import (  # noqa: E402
      load_env_cfg, load_rl_cfg, load_runner_cls)
  from mjlab.utils.wrappers import VideoRecorder  # noqa: E402
  from rsl_rl.runners import OnPolicyRunner  # noqa: E402

  import mjlab_microduck.tasks  # noqa: F401,E402
  from mjlab_microduck.tasks import mdp as m  # noqa: E402
  from mjlab_microduck.video_effects import (  # noqa: E402
      CrashEffects, configure_video_cfg, fix_render_shadows)

  cfg = load_env_cfg(args.task, play=True)
  cfg.scene.num_envs = 1
  p = cfg.events["reset_stair_ladder"].params
  p["floor_spawn_prob"] = args.floor_prob
  p["fixed_level"] = 0
  p["level_mix_prob"] = 0.0
  for k in ("landing_spawn_prob", "landing_approach_prob", "top_spawn_prob"):
    if k in p:
      p[k] = 0.0
  cfg.commands["twist"].ranges.lin_vel_x = (args.speed, args.speed)
  cfg.episode_length_s = args.seconds + 1.0

  configure_video_cfg(cfg)
  cfg.viewer.distance = args.distance
  cfg.viewer.elevation = args.elevation
  cfg.viewer.azimuth = args.azimuth
  if hasattr(cfg.viewer, "width"):
    cfg.viewer.width = args.width
    cfg.viewer.height = args.height

  agent = load_rl_cfg(args.task)
  raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array")
  fix_render_shadows(raw, light_dir=(-0.5, 0.2, -1.0))
  effects = CrashEffects(raw, entity_names=("robot",)) if args.effects else None
  steps = int(round(args.seconds / raw.step_dt))
  env = VideoRecorder(raw, video_folder=Path(args.out),
                      step_trigger=lambda s: s == 0, video_length=steps,
                      disable_logger=True)
  env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
  runner = (load_runner_cls(args.task) or OnPolicyRunner)(
      env, asdict(agent), device="cuda:0")
  runner.load(args.ckpt, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  obs = env.get_observations()

  st = raw._stair
  best = -1
  z0 = float(raw.scene["robot"].data.root_link_pos_w[0, 2])
  zmax = z0
  for _ in range(steps):
    with torch.inference_mode():
      obs, *_ = env.step(policy(obs))
    if effects is not None:
      effects.step()
    c = m._stair_contacts(raw)
    best = max(best, int(c["foot_tread"][0].max()))
    z = float(raw.scene["robot"].data.root_link_pos_w[0, 2])
    zmax = max(zmax, z)
  print(
      f"RESULT task={args.task} floor_prob={args.floor_prob} "
      f"riser={os.environ.get('MICRODUCK_LADDER_RISER_MM', 'default')}mm "
      f"angle={os.environ.get('MICRODUCK_LADDER_ANGLE_DEG', 'default')}deg "
      f"tread={os.environ.get('MICRODUCK_LADDER_TREAD_DEPTH_MM', 'default')}mm "
      f"speed={args.speed} highest_tread={best} "
      f"root_z {z0:.3f}->{zmax:.3f} (risen {(zmax - z0) * 1000:.0f} mm)")
  env.close()


if __name__ == "__main__":
  main()
