"""Check that the trail-stage spawns actually put both feet on tread 0.

Reads the same cfg the trainer builds (``stage_trail``) and prints, per
environment, the foot tread indices and heights right after reset.  ``-1`` is the
floor and ``0`` is the first tread, so a goal spawn must print ``0 0`` and a
first-beat spawn must print ``0 -1``.
"""

from __future__ import annotations

from dataclasses import asdict
import json

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends
import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.robot.ladder import StairLadderGeometry
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_ladder_env_cfg import (
    MicroduckLadderRlCfg, make_microduck_ladder_env_cfg)

import skill_stage


def main() -> None:
  configure_torch_backends()
  torch.set_num_threads(1)
  cfg = _cfg()
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  env.reset()
  c = mdp._stair_contacts(env)
  asset = env.scene["robot"]
  sites = mdp._stair_foot_sites(env, asset)
  for i in range(env.num_envs):
    print(f"env {i}: Ltread={int(c['foot_tread'][i, 0]):2d} "
          f"Rtread={int(c['foot_tread'][i, 1]):2d} "
          f"Lz={asset.data.site_pos_w[i, sites[0], 2].item()*1000:5.1f}mm "
          f"Rz={asset.data.site_pos_w[i, sites[1], 2].item()*1000:5.1f}mm "
          f"root_z={asset.data.root_link_pos_w[i, 2].item()*1000:5.1f}mm")

  # Let the pose settle under zero action: a spawn 2-10 mm in the air is fine if
  # it lands on the tread, and a dead giveaway if it slides off instead.
  act = torch.zeros(env.action_manager.total_action_dim, device=env.device)
  for _ in range(25):
    env.step(act.expand(env.num_envs, -1))
  c = mdp._stair_contacts(env)
  print("--- after 25 zero-action steps (0.5 s) ---")
  for i in range(env.num_envs):
    print(f"env {i}: Ltread={int(c['foot_tread'][i, 0]):2d} "
          f"Rtread={int(c['foot_tread'][i, 1]):2d} "
          f"Lz={asset.data.site_pos_w[i, sites[0], 2].item()*1000:5.1f}mm "
          f"Rz={asset.data.site_pos_w[i, sites[1], 2].item()*1000:5.1f}mm "
          f"root_z={asset.data.root_link_pos_w[i, 2].item()*1000:5.1f}mm")


def _cfg():
  geo = StairLadderGeometry(num_treads=12, alternating=False,
                            tread_depth_m=0.060)
  cfg = make_microduck_ladder_env_cfg(
      play=False, geometry=geo,
      level_table=({"riser": (0.029, 0.029), "angle": (25.0, 25.0)},),
      episode_length_s=2.5)
  cfg.scene.num_envs = 6
  cfg.seed = 0
  spawn = cfg.events["reset_stair_ladder"].params
  spawn["floor_spawn_prob"] = 1.0
  spawn["fixed_level"] = 0
  spawn["level_mix_prob"] = 0.0
  for k in ("landing_spawn_prob", "landing_approach_prob", "top_spawn_prob",
            "swing_spawn_prob"):
    if k in spawn:
      spawn[k] = 0.0
  skill_stage.apply(cfg, stage="trail", riser=0.029, floor_gap_m=0.005,
                    goal_prob=1.0)
  return cfg


if __name__ == "__main__":
  main()
