"""Skill: step up exactly one 12 mm riser, ending the episode *successfully*
the moment both feet are on the upper tread.

This is one reflex in a hand-written state machine, not an end-to-end policy:

    walk  ->  step_up (x2)  ->  walk off the ledge  ->  fall  ->  standup

Why a separate skill instead of one big policy: the v8 single-policy run spent
1200 iterations learning "stand very still near the stairs" (height_progress
~0, walked_the_floor 0, 96% of episodes just timed out).  Splitting the task
means each policy has one job and one clean reward, and the *timing* of when to
climb moves into the FSM, which can read state the policy never needed to see.

Geometry comes from stair_cfg (measured on the real body): tread 70 mm, step
edge at local x = 0.25 (the env origin sits in the middle of a 0.5 m approach).
"""

from __future__ import annotations

import math

import torch
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import duck_v8
import stair_cfg

FOOT_BODIES = ("ankle_left", "ankle_right")
TRUNK = ("trunk_base",)

# Measured: standing on the floor at the reset pose, the ankle body sits
# 28.6 mm above the env origin (the ankle joint is not at the sole; it drops to
# ~22 mm in a deep crouch).  Any "is the foot up on the step?" test has to be
# relative to THAT, not to zero -- comparing against riser*0.85 (10.2 mm) made
# plain standing count as a completed climb.
ANKLE_REST_Z = 0.0286
RAISE_FRAC = 0.6   # must be raised >= 60% of one riser above the standing height

# Where the step starts, in env-local x (origin = middle of the approach).
EDGE = stair_cfg.FLAT_LENGTH / 2.0
TREAD = stair_cfg.TREAD

# --- reward weights --------------------------------------------------------
HEIGHT_PROGRESS_WEIGHT = 8.0
HEIGHT_CEILING = 0.25
FOOT_ON_TREAD_WEIGHT = 1.5      # fraction of feet resting on the upper tread
FOOT_CLIMB_WEIGHT = 0.6         # potential-based, per foot per tread gained


def _feet_z(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Foot height above the lower floor, in metres (ankle bodies only)."""
  asset = env.scene[asset_cfg.name]
  ids = duck_v8.ankle_indices(env, asset_cfg)
  return asset.data.body_link_pose_w[:, ids, 2] - env.scene.env_origins[:, None, 2]


def _raised(env, asset_cfg: SceneEntityCfg, riser: float) -> torch.Tensor:
  """Per-foot bool: is this foot lifted onto the step (i.e. raised ~one riser)?"""
  z = _feet_z(env, asset_cfg)
  return z > ANKLE_REST_Z + riser * RAISE_FRAC


def feet_on_tread(env, asset_cfg: SceneEntityCfg, riser: float) -> torch.Tensor:
  """0, 0.5 or 1.0 -- how much of the body is up on the step.

  Dense enough to teach the first foot, and its max is only reachable with both
  feet up, so it cannot be farmed by planting one foot and hesitating.
  """
  return _raised(env, asset_cfg, riser).float().mean(dim=1)


def both_feet_up(env, asset_cfg: SceneEntityCfg, riser: float,
                 edge: float = EDGE, hold_s: float = 0.25) -> torch.Tensor:
  """Success: both feet on the tread, body raised, and STAYING there.

  All three conditions matter, and each one was added after watching the robot
  cheat the previous version:

  * both ankles raised  -> otherwise one foot on the riser counted as a climb;
  * trunk raised        -> otherwise a hop in place satisfies "both ankles up";
  * held for `hold_s`   -> otherwise a momentary foot plant counted, the duck
    slid back down, and the downstream state machine saw "climbed" on a robot
    that was still on the floor.

  The trunk term also stops a lucky "rear foot on the floor, front foot up,
  body leaning" pose from being counted.
  """
  raised = _raised(env, asset_cfg, riser).all(dim=1)
  asset = env.scene["robot"]
  dx = asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
  # NOTE: an absolute trunk-height gate was tried and removed -- standing height
  # is 120-127 mm and a climb adds only 12 mm, so the threshold sat exactly on
  # the boundary and never fired.  "Both ankles raised + past the edge" already
  # cannot be satisfied from the lower floor.
  ok = raised & (dx > edge + 0.01)

  if not hasattr(env, "_step_up_hold"):
    env._step_up_hold = torch.zeros(env.num_envs, device=env.device)
  fresh = env.episode_length_buf <= 1
  env._step_up_hold[fresh] = 0.0
  env._step_up_hold = torch.where(ok, env._step_up_hold + env.step_dt,
                                  torch.zeros_like(env._step_up_hold))
  return env._step_up_hold >= hold_s


def apply_step_up(env, riser: float = 0.012, n_steps: int = 1) -> None:
  """Turn the running task into the single-step skill."""
  stair_cfg.apply_stair(env, play=False, n_steps=n_steps, riser=riser,
                        num_rows=1)

  layout = {
    "h0": EDGE,
    "n_steps": n_steps,
    "tread": TREAD,
    "riser": riser,
    # past the steps sits the landing at the same top height, so "drop" is
    # negative: surface_height uses -drop for everything beyond the treads.
    "drop": -riser,
  }

  foot_cfg = SceneEntityCfg("robot", body_names=FOOT_BODIES)
  trunk_cfg = SceneEntityCfg("robot", body_names=TRUNK)

  # --- objective: one clean up-motion
  env.rewards["height_progress"].weight = HEIGHT_PROGRESS_WEIGHT
  env.rewards["height_progress"].params["ceiling"] = HEIGHT_CEILING
  env.rewards["feet_on_tread"] = RewardTermCfg(
    func=feet_on_tread, weight=FOOT_ON_TREAD_WEIGHT,
    params={"asset_cfg": foot_cfg, "riser": riser},
  )
  env.rewards["foot_climb_progress"] = RewardTermCfg(
    func=duck_v8.foot_climb_progress, weight=FOOT_CLIMB_WEIGHT,
    params={"asset_cfg": foot_cfg, "layout": layout},
  )
  env.rewards["track_linear_velocity"].weight = 2.0
  env.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.05)
  env.rewards["planar_drift"].weight = -0.25

  # --- command: one speed, no turning, no "stand still" envs
  cmd = env.commands["twist"]
  cmd.ranges.lin_vel_x = (0.10, 0.10)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 0.0
  cmd.rel_heading_envs = 0.0
  cmd.rel_turn_in_place_envs = 0.0
  cmd.resampling_time_range = (6.0, 12.0)

  # --- spawn 3-9 cm before the edge, so every episode starts the same short
  #     approach instead of a random one on a 0.5 m platform
  env.events["reset_base"].params["pose_range"]["x"] = (0.10, 0.16)
  env.events["reset_base"].params["pose_range"]["y"] = (-0.05, 0.05)
  env.events["reset_base"].params["pose_range"]["yaw"] = (0.0, 0.0)

  # --- success ends the episode positively
  env.terminations["both_feet_up"] = TerminationTermCfg(
    func=both_feet_up,
    params={"asset_cfg": foot_cfg, "riser": riser, "edge": EDGE},
    time_out=True,
  )
  # the trunk-based check from stair_cfg would fire early here (one 70 mm
  # tread means "past the top" is only 20 mm ahead of the edge)
  env.terminations.pop("reached_top", None)

  env.episode_length_s = 6.0
