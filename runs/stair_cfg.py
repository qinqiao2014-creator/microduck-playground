"""Turn the flat-ground walking task into a straight-stair climb.

Every dimension below comes from measuring the robot, not from human stairs:

  measured on MicroDuck (v5 policy, 0.25 m/s on flat ground)
    trunk height at stance ........ 126 mm
    hip -> foot vertical .......... 99.7 mm
    foot collision box ............ 43.5 x 54.5 mm
    foot-to-foot spread (2D) ...... 83.5 mm
    distance between two landings .. 126-141 mm  (one full gait cycle)
    foot lift during swing ........ 22-33 mm

  therefore
    tread  = 70 mm   -> one step advances exactly one stair (cycle/2 = ~65 mm)
    riser  = 4 mm -> 24 mm by curriculum (24 mm = the official ladder riser,
             the tallest rise this body has ever cleared)

The stair is a *normal* staircase: solid blocks, every step reaches the ground,
each tread is deep enough for the whole sole.  It is not the official
alternating ladder (12 mm rungs, 62 degrees).

Dual objective (stand + climb), which is what keeps one policy doing both:
  * the twist command is kept, with 20% of the envs commanded to 0 m/s, so
    "stand still" stays a trained skill rather than something that gets
    overwritten by climbing;
  * `height_progress` pays for upward trunk motion relative to the terrain tile
    (potential-based: climbing pays, holding still pays zero, falling is
    charged), which is the only signal that makes a step up look worthwhile.
"""

from __future__ import annotations

import math

from mjlab.managers import TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from mjlab_microduck.tasks.stair_terrain import StairTerrainCfg

# --- stair geometry (all metres) -------------------------------------------
TREAD = 0.07
N_STEPS = 12
RISER_START = 0.004
RISER_FINAL = 0.024
FLAT_LENGTH = 0.50
LANDING_LENGTH = 0.25
TILE_SIZE = (1.80, 0.80)

# Distance from the spawn point (middle of the approach platform) to the top of
# the staircase.  Used to end the episode as a *success* instead of letting the
# robot walk off the far edge and fall.
TOP_DISTANCE = FLAT_LENGTH / 2.0 + N_STEPS * TREAD + 0.02

HEIGHT_PROGRESS_WEIGHT = 8.0
HEIGHT_CEILING = 0.35  # covers 288 mm of stairs plus stance height


def reached_stair_top(env, asset_cfg: SceneEntityCfg | None = None,
                      distance: float = TOP_DISTANCE) -> "object":
  """True once the robot has walked the full staircase (successful timeout)."""
  asset = env.scene[(asset_cfg or SceneEntityCfg("robot")).name]
  dx = asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
  return dx > distance


def apply_stair(cfg, play: bool = False, n_steps: int = N_STEPS,
                riser: float = RISER_FINAL, num_rows: int = 10) -> None:
  """Mutate an environment config in place into the stair-climb task.

  ``n_steps`` and ``riser`` are the two knobs the staged migration turns: the
  robot first learns to get *one* foot over a single 4 mm lip, and only once
  that works does the staircase grow longer and taller.

  ``num_rows`` > 1 re-introduces a per-row riser curriculum on top of the fixed
  value (not used by the staged script, kept for the single-run variant).
  """
  riser_lo = riser if num_rows > 1 else riser
  # --- terrain
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
      size=TILE_SIZE,
      curriculum=num_rows > 1,
      num_rows=num_rows,
      num_cols=1,
      difficulty_range=(0.0, 1.0),
      color_scheme="height",
      sub_terrains={
        "stair": StairTerrainCfg(
          flat_length=FLAT_LENGTH,
          tread=TREAD,
          n_steps=n_steps,
          riser_range=(riser_lo, riser),
          landing_length=LANDING_LENGTH,
        )
      },
    ),
    max_init_terrain_level=0 if (num_rows > 1 and not play) else None,
  )

  # --- objective: keep the v5 walking stack, add the climb signal
  if "height_progress" in cfg.rewards:
    cfg.rewards["height_progress"].weight = HEIGHT_PROGRESS_WEIGHT
    cfg.rewards["height_progress"].params["ceiling"] = HEIGHT_CEILING
  else:
    from mjlab.managers import RewardTermCfg
    from mjlab_microduck.tasks import mdp as microduck_mdp

    cfg.rewards["height_progress"] = RewardTermCfg(
      func=microduck_mdp.height_progress,
      weight=HEIGHT_PROGRESS_WEIGHT,
      params={"ceiling": HEIGHT_CEILING},
    )
  cfg.rewards["track_linear_velocity"].weight = 3.0
  cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.05)
  cfg.rewards["track_angular_velocity"].weight = 1.0
  cfg.rewards["forward_progress"].weight = 0.0

  # same gait-shaping that produced the 33 mm foot lift in v5
  cfg.rewards["action_rate_l2"].weight = -0.06
  cfg.rewards["air_time"].weight = 1.5
  cfg.rewards["foot_slip"].weight = -0.12
  cfg.rewards["head_pose_tracking"].weight = 1.0
  cfg.rewards["head_pose_bias"].weight = 3.0
  for name in ("action_rate_weight", "head_pose_bias_weight",
               "running_speed_range"):
    cfg.curriculum.pop(name, None)

  # --- commands: slow forward (stairs are slower than flat) + 20% standing
  cmd = cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (0.08, 0.22)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 0.20
  cmd.rel_heading_envs = 0.0
  cmd.rel_turn_in_place_envs = 0.0

  # --- spawn in front of the stairs, facing them.
  # The stock walking task samples +-0.5 m in x and y, which on a staircase means
  # some robots start *inside* the steps and some start behind / beside the tile
  # and fall off.  The approach platform is 0.5 m long with the origin in its
  # middle, so +-0.15 m keeps every spawn on solid flat ground.
  cfg.events["reset_base"].params["pose_range"]["x"] = (-0.18, 0.10)
  cfg.events["reset_base"].params["pose_range"]["y"] = (-0.12, 0.12)
  cfg.events["reset_base"].params["pose_range"]["yaw"] = (0.0, 0.0)

  # --- end the episode at the top instead of falling off the far edge
  top_distance = FLAT_LENGTH / 2.0 + n_steps * TREAD + 0.02
  cfg.terminations["reached_top"] = TerminationTermCfg(
    func=reached_stair_top,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
      "distance": top_distance,
    },
    time_out=True,
  )

  # The stock bound check is centred on the world origin and assumes a wide
  # grid; with a single 2 m tile it fires on the very first step. The generated
  # terrain has no ground plane under it, so walking off the tile simply drops
  # the robot into the void -- catch that instead.
  cfg.terminations.pop("out_of_terrain_bounds", None)
  from mjlab_microduck.tasks import mdp as microduck_mdp

  cfg.terminations["fell_into_void"] = TerminationTermCfg(
    func=microduck_mdp.root_height_below,
    params={
      "min_height": -0.5,
      "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
    },
  )
