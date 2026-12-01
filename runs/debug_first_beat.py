"""Verify the first-beat spawn actually puts a foot on tread 0.

Prints, for a handful of environments right after reset, the measured foot site
heights and the tread index each foot is in contact with.  ``foot_tread`` is the
official classification: -1 = floor, 0 = first tread.
"""

from __future__ import annotations

import torch


def main() -> None:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.utils.torch import configure_torch_backends

  import mjlab_microduck.tasks  # noqa: F401
  from mjlab_microduck.robot.ladder import StairLadderGeometry
  from mjlab_microduck.tasks import mdp
  from mjlab_microduck.tasks.microduck_ladder_env_cfg import (
      make_microduck_ladder_env_cfg)

  import skill_step_v2

  configure_torch_backends()
  torch.set_num_threads(1)

  riser = 0.029
  geometry = StairLadderGeometry(num_treads=12, alternating=False,
                                 tread_depth_m=0.060)
  cfg = make_microduck_ladder_env_cfg(
      play=False, geometry=geometry,
      level_table=({"riser": (riser, riser), "angle": (25.0, 25.0)},),
      episode_length_s=6.0)
  cfg.scene.num_envs = 8
  cfg.seed = 0
  spawn = cfg.events["reset_stair_ladder"].params
  spawn["floor_spawn_prob"] = 1.0     # every env is a floor start ...
  spawn["fixed_level"] = 0
  spawn["level_mix_prob"] = 0.0
  for k in ("landing_spawn_prob", "landing_approach_prob", "top_spawn_prob",
            "swing_spawn_prob"):
    if k in spawn:
      spawn[k] = 0.0
  # ... and all of them get the lead foot lifted onto tread 0.
  skill_step_v2.apply(cfg, riser=riser, floor_gap_m=0.005,
                      first_beat_prob=1.0)

  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  env.reset()
  # let the simulator resolve contact for a few steps with zero action
  act = torch.zeros(env.num_envs, env.action_manager.total_action_dim,
                    device="cuda:0")
  for _ in range(3):
    env.step(act)

  asset = env.scene["robot"]
  sites = mdp._stair_foot_sites(env, asset)
  foot_z = asset.data.site_pos_w[:, sites, 2] - env.scene.env_origins[:, 2:3]
  c = mdp._stair_contacts(env)
  tread = c["foot_tread"]
  sup = c["foot_support"]

  print("\n env |  Lz mm |  Rz mm | Ltread Rtread | Lsup Rsup | root_z mm")
  for i in range(env.num_envs):
    print(f" {i:3d} | {foot_z[i,0].item()*1e3:6.2f} | "
          f"{foot_z[i,1].item()*1e3:6.2f} | {tread[i,0].item():6d} "
          f"{tread[i,1].item():6d} | {int(sup[i,0]):4d} {int(sup[i,1]):4d} | "
          f"{asset.data.root_link_pos_w[i,2].item()*1e3:8.2f}")
  print(f"\nriser = {riser*1e3:.1f} mm; a foot on tread 0 should read "
        f"Ltread=0 and Lz close to {riser*1e3:.1f} mm")
  env.close()


if __name__ == "__main__":
  main()
