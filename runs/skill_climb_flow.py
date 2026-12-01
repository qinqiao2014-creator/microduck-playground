"""Skill: climb the flight continuously, one riser after another, standing tall.

Why this replaces skill_climb_step (v11)
----------------------------------------
v11 tried to make "step, then hold, then step" a *learned* behaviour by gating
the reward on the velocity command (vx=0.10 -> advance, vx=0 -> hold).  It
trained to a good-looking curve and then, in deployment, **walked backwards to
67 mm short of the riser and marched in place forever** -- under all three
terrain settings (training stair/6, stair/2, FSM podium/2), so it was not a
train/deploy mismatch.  Two defects in the reward did it:

  * the target was ``EDGE + (level + 0.5) * TREAD`` with ``level`` a *floor* of
    root x.  Crossing one tread edge makes ``level`` jump by 1, so the target
    teleports 70 mm forward and the reward falls off a cliff exactly where the
    duck has to commit to the step.  The cheapest way to keep the score is to
    never cross: stop short of the edge and shuffle.  That is precisely what it
    learned, and the "advance" term read ~0 there, so nothing pulled it back.
  * ``hold_here`` plus ``rel_standing_envs = 0.45`` paid for standing still on
    45 % of the env-steps.  Two reward terms were actively arguing about whether
    moving is good.

The fix is to stop asking a per-step reward to encode a *sequence*.  Sequence
belongs to the state machine; the skill only has to do the one thing it is good
at -- walk forward up the stairs, upright, both feet landing on each tread.

So: a constant forward command, a continuous target (a triangle wave whose peak
is the centre of whichever tread you are over -- no jump at the edges), and a
posture price that was measured rather than guessed.

``advance_one`` peak: ``EDGE + (floor(d / TREAD) + 0.5) * TREAD``.  At a tread
centre the error is 0 (pay 1.0); at a tread edge it is half a tread in either
direction (pay exp(-(0.035/0.045)^2) = 0.55), and the two sides agree, so the
term is continuous across every edge.  It repeats every tread, which is what
makes one policy serve riser 1, 2, 3, ...
"""

from __future__ import annotations

import torch
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import duck_v8
import stair_cfg

FOOT_BODIES = ("ankle_left", "ankle_right")

# Measured on the settled stance, not at the reset pose (that read 28.6 mm and
# was 2.6 mm off -- enough to make tread 2 unreachable).
ANKLE_REST_Z = 0.0260
RAISE_FRAC = 0.6
LEVEL_CAP = 1.4

EDGE = stair_cfg.FLAT_LENGTH / 2.0
TREAD = stair_cfg.TREAD

# A 4-riser flight: "forward" always has somewhere to go, so the policy cannot
# saturate by parking, and it still sees the FSM's two-riser podium as simply the
# first two beats of the same rhythm.
TRAIN_N_STEPS = 4

SPAWN_X = (EDGE - 0.22, EDGE - 0.07)

GO_VX = 0.10

# --- reward weights --------------------------------------------------------
# 1.5, NOT 6.0.  At 6.0 a duck parked on a tread centre collects 6.0 * 1.0 every
# step for free, which beats walking on (edge of the Gaussian 5.3 plus the
# velocity term) -- measured: v12 walked up riser 1 in 2 s, then sat at x = 273 mm
# for the remaining 7 s, and riser 2 was reached by 0 of 16 envs.  The term is
# here only to aim the duck at the middle of a tread, so it has to be worth
# clearly LESS than the reward for making progress.  Progress is paid by
# ``track_linear_velocity`` and ``height_progress``.
ADVANCE_WEIGHT = 1.5
# 100 mm, not 45.  At 45 the Gaussian is exp(-(0.115/0.045)^2) = 0.0015 at the
# far end of the spawn window -- i.e. the duck started every episode in a flat
# region of the reward where walking forward was worth exactly nothing, and the
# only thing left to collect was "stand still".  A wide kernel does flatten the
# tread-centre peak (edge pays 0.885 instead of 0.55), but the centre is not the
# point any more: ``both_feet_up`` is what enforces "plant on the tread", and
# this term only has to keep a gradient pointing forward everywhere.
ADVANCE_SIGMA = 0.10
BOTH_FEET_WEIGHT = 2.0
BOTH_FEET_SPREAD = 0.008  # m; both ankles at the same height = both feet down
HEIGHT_PROGRESS_WEIGHT = 3.0
TRACK_VX_WEIGHT = 6.0
TRUNK_WEIGHT = 2.0
TRUNK_MIN = 0.098         # walking trunk height is 0.116-0.127
TRUNK_SOFT = 0.018
UPRIGHT_WEIGHT = 1.5
UPRIGHT_STD = 0.25        # rad, ~14 deg


# --- helpers ---------------------------------------------------------------
def _root_x(env, asset) -> torch.Tensor:
  return asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]


def _root_z(env, asset) -> torch.Tensor:
  return asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


def _feet_z(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  asset = env.scene[asset_cfg.name]
  ids = duck_v8.ankle_indices(env, asset_cfg)
  return asset.data.body_link_pose_w[:, ids, 2] - env.scene.env_origins[:, None, 2]


def level_now(env, asset_cfg: SceneEntityCfg, riser: float,
              n_steps: int = TRAIN_N_STEPS) -> torch.Tensor:
  """Which tread the body is over: 0 = floor, L = riser L's tread."""
  asset = env.scene[asset_cfg.name]
  d = _root_x(env, asset) - EDGE
  raw = torch.floor(d / TREAD) + 1.0
  lv = torch.where(d > 0.02, raw, torch.zeros_like(raw))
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
                n_steps: int = TRAIN_N_STEPS,
                sigma: float = ADVANCE_SIGMA) -> torch.Tensor:
  """Continuous "how close to the centre of the tread I am over".

  A triangle wave over root x, peaking at each tread centre and repeating every
  tread.  Continuous at every edge -- that is the whole point, and the reason
  v11's ``floor(level)`` target had to go: a discontinuous target teaches the
  policy to stop just short of the discontinuity.
  """
  asset = env.scene[asset_cfg.name]
  x = _root_x(env, asset)
  d = x - EDGE
  centred = torch.floor(d / TREAD) + 0.5
  target = EDGE + centred * TREAD
  # on the flat approach there is no "tread centre" behind the riser: aim at the
  # first one, otherwise the duck is paid for drifting backwards.
  target = torch.where(d < 0.0,
                       torch.full_like(target, EDGE + 0.5 * TREAD), target)
  err = x - target
  return torch.exp(-((err / sigma) ** 2))


def both_feet_up(env, asset_cfg: SceneEntityCfg, riser: float,
                 n_steps: int = TRAIN_N_STEPS,
                 spread: float = BOTH_FEET_SPREAD) -> torch.Tensor:
  """Both feet planted on the same tread: one level up, and both ankles level.

  Deliberately NOT an absolute ankle-height band.  The ankle *body* height moves
  with how the foot is pitched -- this duck reads 26 mm standing tall and 38 mm
  crouching, a 12 mm swing that is the same size as one riser.  A band test on
  it therefore cannot tell "on tread 1" from "crouching on the floor"; that is
  what made v10's 99.3 % a false positive.

  So the level comes from root x (trustworthy) and "both feet are down" comes
  from the two ankles being at the same height.  Mid-stride they differ by
  10-20 mm; planted, by under 8 mm.
  """
  lv = level_now(env, asset_cfg, riser, n_steps)
  z = _feet_z(env, asset_cfg)
  dz = z.max(dim=1).values - z.min(dim=1).values
  planted = (dz < spread).float()
  return planted * (lv >= 1.0).float()


def trunk_not_low(env, asset_cfg: SceneEntityCfg, riser: float,
                  n_steps: int = TRAIN_N_STEPS,
                  h_min: float = TRUNK_MIN,
                  soft: float = TRUNK_SOFT) -> torch.Tensor:
  """1.0 while the trunk is at walking height over the local tread."""
  asset = env.scene[asset_cfg.name]
  lv = level_now(env, asset_cfg, riser, n_steps)
  z_rel = _root_z(env, asset) - lv * riser
  drop = (h_min - z_rel).clamp(min=0.0)
  return torch.exp(-((drop / soft) ** 2))


# --- reward wiring ---------------------------------------------------------
def apply_climb_flow(env, riser: float = 0.012,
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

  # --- objective: walk forward, keep landing both feet, stay tall
  env.rewards["height_progress"].weight = HEIGHT_PROGRESS_WEIGHT
  env.rewards["height_progress"].params["ceiling"] = 0.25
  env.rewards["advance_one"] = RewardTermCfg(
    func=advance_one, weight=ADVANCE_WEIGHT,
    params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  env.rewards["both_feet_up"] = RewardTermCfg(
    func=both_feet_up, weight=BOTH_FEET_WEIGHT,
    params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  env.rewards["trunk_not_low"] = RewardTermCfg(
    func=trunk_not_low, weight=TRUNK_WEIGHT,
    params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  for stale in ("stand_still_on_tread1", "feet_on_tread", "hold_here"):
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

  # --- command: one constant speed.  No "hold" half of the population.
  cmd = env.commands["twist"]
  cmd.ranges.lin_vel_x = (GO_VX, GO_VX)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 0.0
  cmd.rel_heading_envs = 0.0
  cmd.rel_turn_in_place_envs = 0.0
  cmd.resampling_time_range = (6.0, 12.0)

  # --- spawn spread: the hand-off from walking is arbitrary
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

  # no success termination: the episode has to survive several risers so the
  # climb rhythm is seen many times per episode.
  for stale in ("stopped_on_tread", "reached_top"):
    env.terminations.pop(stale, None)
  env.episode_length_s = 8.0
