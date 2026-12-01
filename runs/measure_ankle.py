"""Measure the ankle-body height the duck actually settles at, per terrain level.

Every climb criterion in this project is written as
``ankle_z > ANKLE_REST_Z + k * riser``, so ANKLE_REST_Z is load-bearing: get it
wrong by a few mm and the band for level 2 can sit above the real tread, making
that level unreachable no matter how well the policy climbs.  This prints the
truth instead of assuming it.

  python runs/measure_ankle.py --riser 0.012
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
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.torch import configure_torch_backends

import skill_climb_step as sk

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--riser", type=float, default=0.012)
  ap.add_argument("--n-steps", type=int, default=2)
  ap.add_argument("--terrain", default="podium", choices=("stair", "podium"))
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--settle", type=float, default=1.5)
  args = ap.parse_args()

  configure_torch_backends()
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = 4
  cfg.seed = 0
  sk.apply_climb_step(cfg, riser=args.riser, n_steps=args.n_steps,
                      terrain=args.terrain)
  cfg.episode_length_s = 60.0

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  obs, _ = env.reset()
  u = env.unwrapped
  robot = u.scene["robot"]
  foot_cfg = sk.SceneEntityCfg("robot", body_names=sk.FOOT_BODIES)
  origin_x = u.scene.env_origins[:, 0]
  origin_z = u.scene.env_origins[:, 2]

  # where the treads actually are, from the terrain layout the skill trained on
  targets = {
      "floor / level 0": sk.EDGE - 0.16,
      "tread 1 / level 1": sk.EDGE + 0.5 * sk.TREAD,
      "tread 2 / level 2": sk.EDGE + 1.5 * sk.TREAD,
  }

  zero_action = torch.zeros((4, getattr(env, "num_actions", 14)), device=u.device)
  print(f"{'spot':22s}{'riser_off':>10s}{'ankle z (mm)':>26s}{'trunk z':>10s}")
  for name, x in targets.items():
    u.sim.data.qpos[:, 0] = origin_x + x
    u.sim.data.qpos[:, 1] = 0.0
    u.sim.data.qpos[:, 2] = 0.13 + args.riser * (1 if "tread 2" in name else
                                                 1 if "tread 1" in name else 0)
    u.sim.data.qpos[:, 3:7] = torch.tensor(
        [1.0, 0.0, 0.0, 0.0], device=u.device).unsqueeze(0)
    u.sim.data.qpos[:, 7:] = robot.data.default_joint_pos
    u.sim.data.qvel[:, :] = 0.0
    for _ in range(int(args.settle / u.step_dt)):
      obs, _, _, _ = env.step(zero_action)

    ids = __import__("duck_v8").ankle_indices(u, foot_cfg)
    z = robot.data.body_link_pose_w[:, ids, 2] - origin_z[:, None]
    trunk = robot.data.root_link_pos_w[:, 2] - origin_z
    lvl = sk.level_now(u, foot_cfg, args.riser, args.n_steps)
    zmm = [round(float(v) * 1000, 1) for v in z.flatten()]
    print(f"{name:22s}{str([int(v) for v in lvl.cpu()]):>10s}"
          f"{str(zmm):>26s}"
          f"{str([round(float(v)*1000,1) for v in trunk.cpu()]):>10s}")

  print(f"\ncurrent ANKLE_REST_Z = {sk.ANKLE_REST_Z*1000:.1f} mm")
  print("level band, level L: z in [rest + riser*(L-1+0.6), rest + riser*(L+0.4)]")


if __name__ == "__main__":
  main()
