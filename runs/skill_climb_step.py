"""Skill: "on GO, advance exactly one riser; on STOP, stand tall and hold".

Why this replaces skill_climb_one
---------------------------------
skill_climb_one (v10) scored 99.3 % on its own test but froze in the state
machine: once both feet were on tread 1 it stood there forever.  The cause was
in the reward, not the policy -- ``stand_still_on_tread1`` (weight 6.0) paid for
"both feet on riser 1" *regardless of the command*, and that is the single
largest term in the table.  A duck that stays put on tread 1 collects 6.0/step
for as long as the episode lasts; climbing pays only 3.0/step of velocity
tracking.  Stopping was the optimum, so it stopped.  It also collapsed onto its
belly while stepping (trunk 0.116 -> 0.044, tilt 36 deg) because nothing in the
reward priced posture: task terms summed to 9.5, upright (0.75) + pose (0.15)
summed to 0.9.

Two changes here:

1. **The reward is gated on the velocity command.**
   ``twist.lin_vel_x = 0.10`` means "go" -> pay for feet reaching the NEXT
   level.  ``lin_vel_x = 0.0`` means "hold" -> pay for standing still on the
   CURRENT level.  Which level is "current" is read from the root x at every
   step, so the skill is level-relative: the same weights work on riser 1, 2,
   ... and the state machine gets an explicit "step, then hold, then step"
   rhythm instead of having to interrupt a fixed two-beat gait.

2. **Posture is priced.**
   ``trunk_not_low`` pays 1.0 while the trunk stays above 98 mm over the local
   tread and decays below it; ``upright`` weight goes 0.75 -> 2.0 with the
   tolerance tightened 22 deg -> 14 deg.  Target is the pose the duck already
   holds while walking (0.116-0.127 m, tilt 5-11 deg), not a new one.

Level geometry: level 0 is the floor, level L is riser L's tread, sitting at
height L * riser.  A foot standing there reads z = ANKLE_REST_Z + L * riser.
"""

from __future__ import annotations

import torch
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import duck_v8
import stair_cfg

FOOT_BODIES = ("ankle_left", "ankle_right")

# Ankle body height above the env origin with the duck STANDING on flat floor.
#
# Measured, and the earlier 0.0286 was wrong: that figure was taken at the
# spawn pose before the legs settle.  An FSM trace with both feet planted on
# tread 1 reads zmin = zmax = 38.0 mm, and tread 1 is one 12 mm riser up, so a
# settled stance on the floor is 26.0 mm.  The 2.6 mm error was not cosmetic:
# it pushed level 2's band to 47.8 mm and above, while feet standing on tread 2
# read ~48 mm -- a 0.2 mm margin, i.e. level 2 was unreachable by construction
# and no amount of training could fix it (measured level2_rate = 0.000).
ANKLE_REST_Z = 0.0260
RAISE_FRAC = 0.6
LEVEL_CAP = 1.4        # upper edge of "on this level", in risers above its floor

EDGE = stair_cfg.FLAT_LENGTH / 2.0
TREAD = stair_cfg.TREAD

# Train on a full flight, not two risers.  A longer staircase means "go" always
# has somewhere to go, so the policy cannot learn to saturate the reward by
# parking on the last tread, and it sees the climb rhythm many times per
# episode.  The skill is level-relative, so a 2-step podium is just the first
# two calls of the same thing.
TRAIN_N_STEPS = 6

SPAWN_X = (EDGE - 0.27, EDGE - 0.08)

GO_VX = 0.10
GO_THRESH = 0.01       # |cmd| below this means "hold"

# Root x must be this far past the edge before the duck counts as "on tread 1".
# Its root sits ~20 mm behind the beak, so standing at the riser reads d ~ -0.01.
LEVEL_MARGIN = 0.02

# --- reward weights --------------------------------------------------------
ADVANCE_WEIGHT = 6.0     # how close the body gets to the NEXT tread centre, while GO
ADVANCE_SIGMA = 0.060    # m; one tread is 70 mm
HOLD_WEIGHT = 4.0        # body still on a tread, while HOLD
HOLD_SIGMA = 0.05
HEIGHT_PROGRESS_WEIGHT = 1.5
TRACK_VX_WEIGHT = 2.0
TRUNK_WEIGHT = 2.0
TRUNK_MIN = 0.098        # walking trunk height is 0.116-0.127
TRUNK_SOFT = 0.018
UPRIGHT_WEIGHT = 1.5
UPRIGHT_STD = 0.25       # rad, ~14 deg


# --- helpers ---------------------------------------------------------------
def _root_x(env, asset) -> torch.Tensor:
  return asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]


def _root_z(env, asset) -> torch.Tensor:
  return asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


def _cmd_vx(env) -> torch.Tensor:
  return env.command_manager.get_command("twist")[:, 0]


def _feet_z(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  asset = env.scene[asset_cfg.name]
  ids = duck_v8.ankle_indices(env, asset_cfg)
  return asset.data.body_link_pose_w[:, ids, 2] - env.scene.env_origins[:, None, 2]


def level_now(env, asset_cfg: SceneEntityCfg, riser: float,
              n_steps: int = TRAIN_N_STEPS) -> torch.Tensor:
  """Which tread the duck is standing over: 0 = floor, L = riser L's tread."""
  asset = env.scene[asset_cfg.name]
  d = _root_x(env, asset) - EDGE
  raw = torch.floor(d / TREAD) + 1.0
  lv = torch.where(d > LEVEL_MARGIN, raw, torch.zeros_like(raw))
  return lv.clamp(0.0, float(n_steps))


def on_level(env, asset_cfg: SceneEntityCfg, riser: float,
             level: torch.Tensor) -> torch.Tensor:
  """Per-foot bool: is this foot resting on `level`?  `level` may be a tensor."""
  z = _feet_z(env, asset_cfg)
  lo = ANKLE_REST_Z + riser * (level - 1.0 + RAISE_FRAC)
  hi = ANKLE_REST_Z + riser * (level + LEVEL_CAP - 1.0)
  return (z > lo.unsqueeze(-1)) & (z < hi.unsqueeze(-1))


# --- rewards ---------------------------------------------------------------
def advance_one(env, asset_cfg: SceneEntityCfg, riser: float,
                n_steps: int = TRAIN_N_STEPS) -> torch.Tensor:
  """While commanded forward: how close the body is to the NEXT tread's centre.

  Measured on ROOT X, not on ankle height.  The ankle test looked sensible and
  was wrong: the ankle *body* height depends on how the foot is pitched, so this
  duck standing still on the flat floor reads 35-39 mm -- which is exactly the
  band for tread 1 (33-43 mm).  The reward therefore concluded it had already
  climbed, and the policy learned to shuffle backwards to x = -0.077 and stand
  there collecting full marks (measured directly, step by step).  Root x cannot
  be fooled that way: it is where the body actually is.

  Because the target is "the centre of the tread one above where I am now", the
  same weights climb riser 1, 2, 3, ... with no per-level anything.
  """
  asset = env.scene[asset_cfg.name]
  lv = level_now(env, asset_cfg, riser, n_steps)
  target = EDGE + (lv + 0.5) * TREAD
  err = _root_x(env, asset) - target
  frac = torch.exp(-((err / ADVANCE_SIGMA) ** 2))
  go = (_cmd_vx(env) > GO_THRESH).float()
  return go * frac


def hold_here(env, asset_cfg: SceneEntityCfg, riser: float,
              n_steps: int = TRAIN_N_STEPS,
              sigma: float = HOLD_SIGMA) -> torch.Tensor:
  """While commanded to stop, AND already up on the staircase: body still.

  Two gates, and both were learned the hard way.

  No per-foot gate: a duck that halts mid-stride straddles two levels, so the
  first version never paid anything (0.007 for a whole run) and no gradient ever
  reached the policy.

  But no gate at all is worse: with the command zero 45 % of the time, 6.0 per
  step for simply existing made *standing on the flat* the optimal policy.  The
  duck promptly learned to shuffle backwards to x = -0.066 and freeze there,
  collecting hold + trunk + upright and ignoring the forward command entirely
  (measured step by step).  Requiring level >= 1 -- which is read from root X and
  is therefore trustworthy -- pays for standing ON a tread and pays nothing for
  standing in front of the stairs.
  """
  asset = env.scene[asset_cfg.name]
  lv = level_now(env, asset_cfg, riser, n_steps)
  vx = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 0], nan=0.0)
  still = torch.exp(-((vx / sigma) ** 2))
  hold = (1.0 - (_cmd_vx(env) > GO_THRESH).float())
  return hold * still * (lv >= 1.0).float()


def trunk_not_low(env, asset_cfg: SceneEntityCfg, riser: float,
                  n_steps: int = TRAIN_N_STEPS,
                  h_min: float = TRUNK_MIN,
                  soft: float = TRUNK_SOFT) -> torch.Tensor:
  """1.0 while the trunk is at walking height over the local tread.

  Measured, not guessed: walking reads 0.116-0.127 m with 5-11 deg of tilt, so
  the floor is set just under that.  Above it the reward is flat -- nothing is
  paid for standing taller than it already walks.
  """
  asset = env.scene[asset_cfg.name]
  lv = level_now(env, asset_cfg, riser, n_steps)
  z_rel = _root_z(env, asset) - lv * riser
  drop = (h_min - z_rel).clamp(min=0.0)
  return torch.exp(-((drop / soft) ** 2))


# --- reward wiring ---------------------------------------------------------
def apply_climb_step(env, riser: float = 0.012,
                     n_steps: int = TRAIN_N_STEPS,
                     spawn_x: tuple[float, float] = SPAWN_X,
                     terrain: str = "stair") -> None:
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
    "drop": -n_steps * riser,
  }

  foot_cfg = SceneEntityCfg("robot", body_names=FOOT_BODIES)

  # --- objective: level-relative, gated on the command
  env.rewards["height_progress"].weight = HEIGHT_PROGRESS_WEIGHT
  env.rewards["height_progress"].params["ceiling"] = 0.25
  env.rewards["advance_one"] = RewardTermCfg(
    func=advance_one, weight=ADVANCE_WEIGHT,
    params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  env.rewards["hold_here"] = RewardTermCfg(
    func=hold_here, weight=HOLD_WEIGHT,
    params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  env.rewards["trunk_not_low"] = RewardTermCfg(
    func=trunk_not_low, weight=TRUNK_WEIGHT,
    params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  # the absolute-position version of "on riser 1" is exactly what pinned the
  # duck to tread 1; it must not survive here.
  for stale in ("stand_still_on_tread1", "feet_on_tread"):
    env.rewards.pop(stale, None)
  env.rewards["foot_climb_progress"] = RewardTermCfg(
    func=duck_v8.foot_climb_progress, weight=0.3,
    params={"asset_cfg": foot_cfg, "layout": layout},
  )
  env.rewards["track_linear_velocity"].weight = TRACK_VX_WEIGHT
  env.rewards["planar_drift"].weight = -0.25

  # --- posture
  env.rewards["upright"].weight = UPRIGHT_WEIGHT
  env.rewards["upright"].params["std"] = UPRIGHT_STD

  # --- command: GO or HOLD, alternating inside every episode
  #
  # This is the whole "step, hold, step" behaviour.  UniformVelocityCommand
  # zeroes the command for the `rel_standing_envs` share of envs each time it
  # resamples, so with a 1.5-2.5 s period each episode contains several
  # go -> hold -> go transitions and the policy has to react to the command
  # rather than replay one fixed rhythm.
  cmd = env.commands["twist"]
  cmd.ranges.lin_vel_x = (GO_VX, GO_VX)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 0.45
  cmd.rel_heading_envs = 0.0
  cmd.rel_turn_in_place_envs = 0.0
  cmd.resampling_time_range = (1.5, 2.5)

  # --- spawn spread (unchanged from v10: the hand-off is arbitrary)
  pose = env.events["reset_base"].params["pose_range"]
  pose["x"] = spawn_x
  pose["y"] = (-0.05, 0.05)
  pose["z"] = (0.115, 0.135)
  pose["yaw"] = (0.0, 0.0)
  pose["pitch"] = (-0.10, 0.10)
  env.events["reset_base"].params["velocity_range"] = {
      "x": (-0.12, 0.12),
      "y": (-0.03, 0.03),
      "z": (-0.03, 0.03),
      "roll": (-0.15, 0.15),
      "pitch": (-0.15, 0.15),
      "yaw": (-0.20, 0.20),
  }
  env.events["reset_robot_joints"].params["position_range"] = (-0.10, 0.10)
  env.events["reset_robot_joints"].params["velocity_range"] = (-0.5, 0.5)

  # the trunk-based "made it to the top" check would end episodes early on a
  # 6-riser flight, and there is no success termination by design: the episode
  # has to survive at least one go -> hold -> go cycle or the policy never
  # learns to restart.
  env.terminations.pop("reached_top", None)
  env.episode_length_s = 10.0
