"""Drop the duck straight down onto the lower floor and watch where it stops.

Counter-check for "the duck hangs below the floor": if the floor block collides,
a free fall from z=0.30 lands with the trunk at roughly -0.05 + 0.05 = 0.00.
If it ends up at -0.11, the floor is not being collided with at all and the
"clipping" is geometry, not camera.
"""

from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import duck_v8


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--x", type=float, default=0.60, help="dx past the ledge origin")
  ap.add_argument("--z", type=float, default=0.30)
  ap.add_argument("--seconds", type=float, default=1.5)
  a = ap.parse_args()

  configure_torch_backends()
  cfg = load_env_cfg("Mjlab-Running-Flat-MicroDuck", play=True)
  cfg.scene.num_envs = 1
  duck_v8.apply_podium(cfg, n_steps=duck_v8.N_STEPS, riser=duck_v8.RISER,
                       drop=duck_v8.DROP)
  for name in ("sequence_complete", "walked_the_floor", "fallen_too_long"):
    cfg.terminations.pop(name, None)
  cfg.episode_length_s = 60.0
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  u = env.unwrapped
  robot = u.scene["robot"]

  env.reset()
  dt = u.step_dt
  dev = u.device
  n = u.num_envs

  # teleport every env: dx past the origin, z above the lower floor
  root_pos = robot.data.root_link_pos_w.clone()
  root_pos[:, 0] = u.scene.env_origins[:, 0] + a.x
  root_pos[:, 1] = u.scene.env_origins[:, 1]
  root_pos[:, 2] = a.z
  root_quat = robot.data.root_link_quat_w.clone()
  zeros = torch.zeros_like(robot.data.root_link_vel_w)
  robot.write_root_link_pose_to_sim(
    torch.cat([root_pos, root_quat], dim=-1))
  robot.write_root_link_velocity_to_sim(zeros[:, :6])

  print(f"[drop] start dx={a.x:+.3f} z={a.z:+.3f}  step_dt={dt}")
  for step in range(int(a.seconds / dt)):
    obs, *_ = env.step(torch.zeros((n, u.action_manager.total_action_dim),
                                   device=dev))
    z = (robot.data.root_link_pos_w[0, 2]).item()
    if step % max(1, int(0.05 / dt)) == 0:
      print(f"  t={step*dt:4.2f}s  trunk z={z:+.4f}  (floor top -0.050)")


if __name__ == "__main__":
  main()
