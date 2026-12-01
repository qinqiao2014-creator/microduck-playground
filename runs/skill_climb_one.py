"""Skill: climb exactly ONE riser, then STOP.

Design history (both earlier versions failed, keep this or repeat them)
----------------------------------------------------------------------
v1 ``skill_step_up`` -- 99.2 % "success", yet the FSM saw it climb two risers
   in a row.  It trained with a *constant* forward command and only earned
   reward for going forward and higher, so the policy it learned was "walk
   forward low, lift a foot at whatever blocks me".  Its success test fired the
   instant both ankles cleared the riser, on a ONE-step terrain where walking
   past the step costs nothing -- so "keep going" was never punished.
v2 (this file, first draft) -- paid for a *destination*: a linear
   ``-|x - 0.285|`` plus a Gaussian park term.  Two mistakes.  The linear term
   applies constant push with no speed limit, so the duck lunged and fell 36 %
   of the time; and pinning the goal to an absolute x made the skill useless
   for riser 2, which is exactly the "one model, called in a loop" requirement.

The current design makes stopping the *decision* instead of an extra rule:

  * the terrain has TWO risers, so walking past riser 1 leads somewhere -- the
    duck can climb riser 2 instead of stopping, and nothing but the reward says
    which is better;
  * the reward pays ``stand_still_on_tread1``: both feet on riser 1's tread
    (level test, not an x window) AND root velocity near zero.  Climbing on
    gets ``track_linear_velocity`` (3.0) and a one-off height bonus; stopping
    gets 6.0 *per step* plus the tread bonus.  Stopping wins by a wide margin;
  * the episode ends successfully once both feet are on riser 1 and the duck
    has been still for 0.25 s.

Because the criterion is "both feet are one level up and the body is still" --
a *relative* statement about the riser in front of the duck -- the same policy
works for riser 2, 3, ... The FSM calls it once per step and never resets.

Level test: a foot standing on the floor reads z = ANKLE_REST_Z, on riser 1 it
reads +riser, on riser 2 +2*riser.  ``on_tread(z, level)`` accepts the band
around one level only, so standing on riser 2 does NOT count as "on riser 1".
"""

from __future__ import annotations

import torch
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import duck_v8
import stair_cfg

FOOT_BODIES = ("ankle_left", "ankle_right")

# Measured: standing on the floor at the reset pose the ankle body sits 28.6 mm
# above the env origin.  Same constant as skill_step_up -- see the long comment
# there for why comparing against zero made plain standing count as a climb.
ANKLE_REST_Z = 0.0286
RAISE_FRAC = 0.6
LEVEL_CAP = 1.4   # upper edge of "on this level", in risers above its floor

EDGE = stair_cfg.FLAT_LENGTH / 2.0
TREAD = stair_cfg.TREAD

# Train on two risers: that is what makes "stop after one" a real choice.
TRAIN_N_STEPS = 2

# Runway to the riser: 8 cm up to 27 cm.  The long end matters -- the FSM hands
# over after a walk of arbitrary length, and the policy has to be able to judge
# "still far" versus "about to step" instead of replaying a fixed rhythm.
SPAWN_X = (EDGE - 0.27, EDGE - 0.08)

# --- reward weights --------------------------------------------------------
STAND_STILL_WEIGHT = 6.0      # the whole point of this skill
STAND_STILL_SIGMA = 0.05      # m/s; "stopped" means |vx| < 5 cm/s
FOOT_ON_TREAD_WEIGHT = 1.5
HEIGHT_PROGRESS_WEIGHT = 2.0  # kept deliberately small: it also pays for riser 2
TRACK_VX_WEIGHT = 3.0         # normal walking pace, NOT the thing to maximise
STILL_HOLD_S = 0.25
STILL_VX = 0.04


def _root_x(env, asset) -> torch.Tensor:
  return asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]


def _feet_z(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  asset = env.scene[asset_cfg.name]
  ids = duck_v8.ankle_indices(env, asset_cfg)
  return asset.data.body_link_pose_w[:, ids, 2] - env.scene.env_origins[:, None, 2]


def on_tread(env, asset_cfg: SceneEntityCfg, riser: float,
             level: int = 1) -> torch.Tensor:
  """Per-foot bool: is this foot resting on riser `level`?

  A band test, not a threshold: ``z`` between 60 % of a riser above the level's
  floor and 40 % into the next one.  Without the upper bound a duck standing on
  riser 2 satisfies "on riser 1" and the skill would reward overshooting.
  """
  z = _feet_z(env, asset_cfg)
  lo = ANKLE_REST_Z + riser * ((level - 1) + RAISE_FRAC)
  hi = ANKLE_REST_Z + riser * (level + LEVEL_CAP - 1)
  return (z > lo) & (z < hi)


def both_on_tread(env, asset_cfg: SceneEntityCfg, riser: float,
                  level: int = 1) -> torch.Tensor:
  return on_tread(env, asset_cfg, riser, level).all(dim=1)


# --- rewards ---------------------------------------------------------------
def feet_on_tread(env, asset_cfg: SceneEntityCfg, riser: float,
                  level: int = 1) -> torch.Tensor:
  """0, 0.5 or 1.0 -- how much of the body is on the first tread.

  Dense enough to teach the first foot, and its max is only reachable with both
  feet up, so it cannot be farmed by planting one foot and hesitating.
  """
  return on_tread(env, asset_cfg, riser, level).float().mean(dim=1)


def stand_still_on_tread(env, asset_cfg: SceneEntityCfg, riser: float,
                         level: int = 1,
                         sigma: float = STAND_STILL_SIGMA) -> torch.Tensor:
  """Both feet on the tread AND the body is not moving forward.

  Gated on the feet, so it cannot be farmed by standing still on the approach;
  the gate comes on only after the climb, and from that moment every step spent
  still pays 6.0 while walking on pays track_linear_velocity = 3.0.
  """
  asset = env.scene[asset_cfg.name]
  up = both_on_tread(env, asset_cfg, riser, level)
  vx = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 0], nan=0.0)
  return up.float() * torch.exp(-((vx / sigma) ** 2))


# --- success ---------------------------------------------------------------
def stopped_on_tread(env, asset_cfg: SceneEntityCfg, riser: float,
                     level: int = 1, hold_s: float = STILL_HOLD_S,
                     vx_max: float = STILL_VX) -> torch.Tensor:
  """Both feet on the tread, body still, held for `hold_s`."""
  asset = env.scene[asset_cfg.name]
  up = both_on_tread(env, asset_cfg, riser, level)
  vx = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 0], nan=0.0)
  ok = up & (torch.abs(vx) < vx_max)

  if not hasattr(env, "_climb_still_hold"):
    env._climb_still_hold = torch.zeros(env.num_envs, device=env.device)
  fresh = env.episode_length_buf <= 1
  env._climb_still_hold[fresh] = 0.0
  env._climb_still_hold = torch.where(
      ok, env._climb_still_hold + env.step_dt,
      torch.zeros_like(env._climb_still_hold))
  return env._climb_still_hold >= hold_s


def apply_climb_one(env, riser: float = 0.012,
                    n_steps: int = TRAIN_N_STEPS,
                    spawn_x: tuple[float, float] = SPAWN_X,
                    terrain: str = "stair") -> None:
  """Turn the running task into the single-riser climb-and-stop skill.

  ``terrain`` selects the ground the skill is measured on.  "stair" is what it
  is trained on (steps then a top landing).  "podium" is the FSM's layout (the
  same two risers, but the last tread is a cliff with a 50 mm drop) -- used to
  check that the skill transfers to the state machine's world and not just to
  the one it was born in.
  """
  if terrain == "podium":
    duck_v8.apply_podium(env, n_steps=n_steps, riser=riser,
                         drop=duck_v8.DROP)
  else:
    stair_cfg.apply_stair(env, play=False, n_steps=n_steps, riser=riser,
                          num_rows=1)

  layout = {
    "h0": EDGE,
    "n_steps": n_steps,
    "tread": TREAD,
    "riser": riser,
    # past the steps sits the landing at the same top height, so "drop" is
    # negative: surface_height uses -drop for everything beyond the treads.
    "drop": -n_steps * riser,
  }

  foot_cfg = SceneEntityCfg("robot", body_names=FOOT_BODIES)

  # --- objective
  env.rewards["height_progress"].weight = HEIGHT_PROGRESS_WEIGHT
  env.rewards["height_progress"].params["ceiling"] = 0.25
  env.rewards["feet_on_tread"] = RewardTermCfg(
    func=feet_on_tread, weight=FOOT_ON_TREAD_WEIGHT,
    params={"asset_cfg": foot_cfg, "riser": riser, "level": 1},
  )
  env.rewards["stand_still_on_tread1"] = RewardTermCfg(
    func=stand_still_on_tread, weight=STAND_STILL_WEIGHT,
    params={"asset_cfg": foot_cfg, "riser": riser, "level": 1},
  )
  env.rewards["foot_climb_progress"] = RewardTermCfg(
    func=duck_v8.foot_climb_progress, weight=0.3,
    params={"asset_cfg": foot_cfg, "layout": layout},
  )
  env.rewards["track_linear_velocity"].weight = TRACK_VX_WEIGHT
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

  # --- spawn a short approach every episode, but from a SPREAD of states.
  #
  # The first version of this skill started every episode from the canonical
  # reset pose at zero velocity and scored 98 % on its own -- then fell on the
  # first hand-off in the state machine.  Measured there (fsm trace, paused and
  # unpaused hand-off both): one frame after taking over it lifted a foot to
  # tread height at dx = 0.141 (11 cm short of the riser), sank to z = 0.057 and
  # fell.  A skill whose job is "decide when to stop" cannot be trained from a
  # single start state; it has to look at where it actually is.  So the start
  # pose, the start velocity and the runway are all randomised here.
  pose = env.events["reset_base"].params["pose_range"]
  pose["x"] = spawn_x
  pose["y"] = (-0.05, 0.05)
  pose["z"] = (0.115, 0.135)
  pose["yaw"] = (0.0, 0.0)
  pose["pitch"] = (-0.10, 0.10)
  env.events["reset_base"].params["velocity_range"] = {
      "x": (-0.12, 0.12),   # includes "already walking" and "still braking"
      "y": (-0.03, 0.03),
      "z": (-0.03, 0.03),
      "roll": (-0.15, 0.15),
      "pitch": (-0.15, 0.15),
      "yaw": (-0.20, 0.20),
  }
  env.events["reset_robot_joints"].params["position_range"] = (-0.10, 0.10)
  env.events["reset_robot_joints"].params["velocity_range"] = (-0.5, 0.5)

  # --- success ends the episode positively
  env.terminations["stopped_on_tread"] = TerminationTermCfg(
    func=stopped_on_tread,
    params={"asset_cfg": foot_cfg, "riser": riser, "level": 1},
    time_out=True,
  )
  # the trunk-based check from stair_cfg would fire early here (one 70 mm
  # tread means "past the top" is only 20 mm ahead of the edge)
  env.terminations.pop("reached_top", None)

  env.episode_length_s = 6.0
