"""v8: a duck that SEES the stair, climbs one foot per tread, then falls off the
end and gets back up.

Why a new task instead of another curriculum stage
--------------------------------------------------
The v6 chain ramped step height and step count with a blind 61D policy.  Its
best behaviour was "lean on the riser and grind until it happens to go over",
which is exactly the "random walk, lucky or not" the operator complained about.
Two things were missing:

1. **Eyes.**  The stock recipe deletes `height_scan` ("the microduck has no
   body-mounted terrain sensor"), so the policy had no terrain number at all.
   Here the terrain raycast goes back in (see runs/train_v7_percept.py), which
   takes the observation from 61D to 196D.

2. **A reason to place a foot ON a tread.**  `height_progress` pays for the
   trunk going up, which a lean-and-grind can fake.  `foot_climb_progress`
   below pays for a FOOT moving onto a higher tread, which it cannot: the only
   way the potential rises is by actually putting a foot one level up.

And a third thing the v6 chain actively forbade:

3. **Falling off the end.**  v6 ended the episode as a success the moment the
   trunk passed the top (`reached_top`), and `fell_over` ended it otherwise.
   Both are removed here: the ledge simply ends, the episode keeps running, and
   the duck has to get up.  `fallen_too_long` is the only backstop, so lying
   there forever is not free.

Geometry (all measured on the robot, see runs/body_limits.json)
---------------------------------------------------------------
    approach ................ 0.50 m flat  (0.25 m of run-up before the riser)
    tread ................... 0.07 m       (>= one foot length 0.0545 m)
    steps ................... 2            (left foot on 1, right foot on 2)
    riser ................... 0.012 m
    past the ledge .......... floor 0.05 m BELOW the approach
    total fall off the top .. 2 * 12 + 50 = 74 mm  (~60% of stance height)
"""

from __future__ import annotations

import math

import torch
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.stair_terrain import PodiumTerrainCfg

# --- geometry (metres) ------------------------------------------------------
FLAT_LENGTH = 0.50
TREAD = 0.07
N_STEPS = 2
RISER = 0.012
DROP = 0.05
RECOVERY_LENGTH = 1.00
# The duck drifts sideways by up to ~1.0 m while it is stuck against a riser,
# so a narrow tile sent it off the SIDE (and into the void) instead of off the
# ledge -- which is what made 46-60% of episodes end in `fell_into_void`.
# Measured, not guessed: see runs/v8_probe.py. Geometry is centred on the spawn,
# so the usable half-width is TILE_SIZE[1] / 2.
TILE_SIZE = (1.90, 2.40)

FOOT_BODIES = ("ankle_left", "ankle_right")


def ankle_indices(env, asset_cfg) -> torch.Tensor:
  """Indices of the ankle bodies inside `body_link_pose_w`.

  `env.scene[name]` returns the WHOLE entity (15 bodies for this robot: trunk,
  hips, legs, two ankles, neck, jaw ...), and `SceneEntityCfg.body_names` is not
  applied by the scene -- the mdp term has to index itself.  Reading
  `body_link_pose_w[:, :, 2]` unfiltered therefore measures the head at 0.23 m
  as if it were a foot, which silently turned "both feet up on the step" into
  "the whole body is 3 cm off the floor" (i.e. a jump).
  """
  asset = env.scene[asset_cfg.name]
  cache = "_ankle_ids_cache"
  if not hasattr(env, cache):
    names = list(asset.body_names)
    ids = []
    for want in asset_cfg.body_names:
      ids.append(names.index(want))
    setattr(env, cache, torch.tensor(ids, dtype=torch.long, device=env.device))
  return getattr(env, cache)

# --- reward weights --------------------------------------------------------
HEIGHT_PROGRESS_WEIGHT = 8.0
HEIGHT_CEILING = 0.35
FOOT_CLIMB_WEIGHT = 0.30
UPRIGHT_PROGRESS_WEIGHT = 2.0
FALLEN_TAX_WEIGHT = -0.30
RECOVERY_BOUNTY_WEIGHT = 4.0

FALLEN_TILT_DEG = 45.0
UP_TILT_DEG = 25.0
UP_Z_ABOVE_SURFACE = 0.085
RECOVER_HOLD_S = 0.4
FALLEN_TIMEOUT_S = 4.0


def _layout(flat_length: float, n_steps: int, tread: float, riser: float,
            drop: float, recovery_length: float = RECOVERY_LENGTH) -> dict:
  return {
    "h0": flat_length / 2.0,  # env origin is the middle of the approach
    "n_steps": n_steps,
    "tread": tread,
    "riser": riser,
    "drop": drop,
    "recovery_length": recovery_length,
  }


def surface_height(x_local: torch.Tensor, h0: float, n_steps: int,
                   tread: float, riser: float, drop: float,
                   recovery_length: float = 0.0) -> torch.Tensor:
  """Terrain surface height (m) at env-local x, matching PodiumTerrainCfg.

  approach (x < h0) ........ 0
  step i ..................... (i + 1) * riser
  past the ledge ............. -drop

  This exists because every stock height helper measures z against the *env
  origin*, which is the approach level.  Past the ledge the floor is 50 mm
  lower, so "is the robot standing up?" has to be judged against the surface
  under it, not against the origin -- otherwise a duck standing perfectly on
  the lower floor reads as "still fallen" forever and never earns the recovery
  bounty.

  ``recovery_length`` is accepted only so a layout dict can be splatted in
  whole; the lower floor is flat, so it does not change the answer.
  """
  del recovery_length
  x = x_local
  h = torch.full_like(x, -drop)
  h = torch.where(x < h0, torch.zeros_like(x), h)
  idx = torch.floor((x - h0) / tread)
  on_step = (x >= h0) & (x < h0 + n_steps * tread)
  h = torch.where(on_step, (idx + 1.0) * riser, h)
  return h


def _trunk_z_above_surface(env, asset, layout) -> torch.Tensor:
  x_local = asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
  z_world = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return z_world - surface_height(x_local, **layout)


def _cos_tilt(asset) -> torch.Tensor:
  quat = asset.data.root_link_quat_w
  return torch.nan_to_num(1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2), nan=1.0)


# --- rewards ---------------------------------------------------------------
def foot_climb_progress(env, asset_cfg: SceneEntityCfg,
                        layout: dict) -> torch.Tensor:
  """Potential-based shaping: Δ(sum of tread height under each foot) / riser.

  Returns +1.0 per foot per tread gained, -1.0 per foot per tread lost.  Holding
  a pose pays exactly zero, so it cannot be farmed by standing on the top step;
  the only way up is to physically move a foot onto a higher tread.  This is the
  term that turns "grind against the riser" into "lift the foot and place it".

  Potential-based shaping is policy-invariant (Ng et al. 1999): it changes how
  fast the optimum is found, not what the optimum is.
  """
  asset = env.scene[asset_cfg.name]
  ids = ankle_indices(env, asset_cfg)
  x = asset.data.body_link_pose_w[:, ids, 0] - env.scene.env_origins[:, None, 0]
  pot = surface_height(x, **layout).sum(dim=1) / layout["riser"]

  if not hasattr(env, "_foot_climb_prev"):
    env._foot_climb_prev = pot.clone()
  fresh = env.episode_length_buf <= 1
  env._foot_climb_prev[fresh] = pot[fresh]
  delta = pot - env._foot_climb_prev
  env._foot_climb_prev = pot.clone()
  return delta


def upright_progress(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Δcos(tilt): pays for getting up, charges for going down, holding pays 0."""
  asset = env.scene[asset_cfg.name]
  cos_tilt = _cos_tilt(asset)
  if not hasattr(env, "_v8_upright_prev"):
    env._v8_upright_prev = cos_tilt.clone()
  fresh = env.episode_length_buf <= 1
  env._v8_upright_prev[fresh] = cos_tilt[fresh]
  delta = cos_tilt - env._v8_upright_prev
  env._v8_upright_prev = cos_tilt.clone()
  return delta


def _fall_state(env, asset, layout) -> dict:
  """The per-step fall/recovery state machine, advanced exactly once per step.

  Why a cache: mjlab computes TERMINATIONS BEFORE REWARDS, so several terms want
  the same timers.  Advancing a "seconds spent fallen" counter inside more than
  one of them would multiply dt by the number of terms.  Keying on
  ``common_step_counter`` (incremented once per env step) makes the first caller
  do the bookkeeping and everyone else read the same result.

  Fields
    fallen      tilt > FALLEN_TILT right now
    up          upright AND standing at full height above the surface under it
    saw_fall    this episode has had at least one fall
    down_s      continuous seconds spent fallen
    up_s        continuous seconds upright SINCE the fall
    recovered   just completed a recovery (one frame)
  """
  key = int(env.common_step_counter)
  cached = getattr(env, "_v8_fall_cache", None)
  if cached is not None and cached[0] == key:
    return cached[1]

  cos_tilt = _cos_tilt(asset)
  fallen = cos_tilt < math.cos(math.radians(FALLEN_TILT_DEG))
  up = (cos_tilt > math.cos(math.radians(UP_TILT_DEG))) & (
      _trunk_z_above_surface(env, asset, layout) > UP_Z_ABOVE_SURFACE)

  if not hasattr(env, "_v8_down_s"):
    env._v8_down_s = torch.zeros(env.num_envs, device=env.device)
    env._v8_up_s = torch.zeros(env.num_envs, device=env.device)
    env._v8_saw_fall = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  fresh = env.episode_length_buf <= 1
  env._v8_down_s[fresh] = 0.0
  env._v8_up_s[fresh] = 0.0
  env._v8_saw_fall[fresh] = False

  env._v8_down_s = torch.where(fallen, env._v8_down_s + env.step_dt,
                               torch.zeros_like(env._v8_down_s))
  env._v8_saw_fall |= fallen
  recovered_now = env._v8_saw_fall & up & (env._v8_down_s == 0)
  env._v8_up_s = torch.where(up & env._v8_saw_fall,
                             env._v8_up_s + env.step_dt,
                             torch.zeros_like(env._v8_up_s))
  recovered = recovered_now & (env._v8_up_s >= RECOVER_HOLD_S)

  state = {
    "fallen": fallen,
    "up": up,
    "saw_fall": env._v8_saw_fall.clone(),
    "down_s": env._v8_down_s.clone(),
    "up_s": env._v8_up_s.clone(),
    "recovered": recovered,
  }
  env._v8_fall_cache = (key, state)
  return state


def fallen_tax(env, asset_cfg: SceneEntityCfg, layout: dict) -> torch.Tensor:
  """1.0 from the moment a fall is detected until the duck is genuinely back up.

  Weight it negative.  Hysteresis comes for free here: the flag is set by a fall
  and cleared only by a completed recovery, so a crouch just under the tilt gate
  cannot become a zero-cost resting pose.
  """
  asset = env.scene[asset_cfg.name]
  st = _fall_state(env, asset, layout)
  return (st["saw_fall"] & ~st["recovered"]).float()


def recovery_bounty(env, asset_cfg: SceneEntityCfg, layout: dict) -> torch.Tensor:
  """One-shot payment on the frame a recovery completes."""
  asset = env.scene[asset_cfg.name]
  st = _fall_state(env, asset, layout)
  return st["recovered"].float()


def fallen_too_long(env, asset_cfg: SceneEntityCfg, layout: dict) -> torch.Tensor:
  """Recycle an env that has been down for FALLEN_TIMEOUT_S.

  Without a backstop, disabling `fell_over` would let a duck lie on the floor
  for the whole episode, starving the walk of samples.
  """
  asset = env.scene[asset_cfg.name]
  st = _fall_state(env, asset, layout)
  return st["down_s"] >= FALLEN_TIMEOUT_S


def sequence_complete(env, asset_cfg: SceneEntityCfg, layout: dict) -> torch.Tensor:
  """Success: it fell off the ledge and then stood back up.

  This is the endpoint of the operator's script ("...it falls, then it gets back
  up").  Ending the episode here -- as a POSITIVE time-out, so the value
  function treats it as success -- also stops the duck from walking on across
  the floor and off the far end, which is what made 46% of the first attempt's
  episodes end in the void.
  """
  asset = env.scene[asset_cfg.name]
  st = _fall_state(env, asset, layout)
  return st["recovered"]


def walked_the_floor(env, asset_cfg: SceneEntityCfg, layout: dict,
                     stop_before_edge: float = 0.18) -> torch.Tensor:
  """Success: it crossed the whole layout without falling.

  Backstop so an env that steps down cleanly still ends with a positive
  time-out instead of jogging off the end of the tile into the void.
  """
  asset = env.scene[asset_cfg.name]
  x_local = asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
  far_edge = layout["h0"] + layout["n_steps"] * layout["tread"] + (
      layout.get("recovery_length", 1.0))
  return x_local > far_edge - stop_before_edge


# --- task assembly ---------------------------------------------------------
def apply_podium(cfg, n_steps: int = N_STEPS, riser: float = RISER,
                 drop: float = DROP, tread: float = TREAD) -> dict:
  """Turn the flat running task into the climb-then-fall-then-recover task."""
  layout = _layout(FLAT_LENGTH, n_steps, tread, riser, drop)

  # --- terrain: 2 steps then a ledge
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
      size=TILE_SIZE,
      curriculum=False,
      num_rows=1,
      num_cols=1,
      difficulty_range=(0.0, 1.0),
      color_scheme="height",
      sub_terrains={
        "podium": PodiumTerrainCfg(
          flat_length=FLAT_LENGTH,
          tread=tread,
          n_steps=n_steps,
          riser=riser,
          drop=drop,
          recovery_length=RECOVERY_LENGTH,
        )
      },
    ),
    max_init_terrain_level=None,
  )

  asset_cfg = SceneEntityCfg("robot", body_names=FOOT_BODIES)
  trunk_cfg = SceneEntityCfg("robot", body_names=("trunk_base",))

  # --- keep the walking / standing stack
  cfg.rewards["track_linear_velocity"].weight = 3.0
  cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.05)
  cfg.rewards["track_angular_velocity"].weight = 1.0
  cfg.rewards["forward_progress"].weight = 0.0
  # Measured symptom: when stuck against a riser the duck wanders up to 1.0 m
  # sideways, which is what took it off the side of the tile. -0.05 (the stair
  # chain value) did not discourage that at all.
  cfg.rewards["planar_drift"].weight = -0.25
  cfg.rewards["action_rate_l2"].weight = -0.06
  cfg.rewards["air_time"].weight = 1.5
  cfg.rewards["foot_slip"].weight = -0.12
  cfg.rewards["head_pose_tracking"].weight = 1.0
  cfg.rewards["head_pose_bias"].weight = 3.0
  # measured swing lift is 22-33 mm; asking for 15 mm is what let it scrape over
  # a 12 mm riser instead of clearing it. Raise the target into the real range.
  cfg.rewards["foot_clearance"].params["target_height"] = 0.030
  cfg.rewards["foot_swing_height"].params["target_height"] = 0.030
  for name in ("action_rate_weight", "head_pose_bias_weight",
               "running_speed_range"):
    cfg.curriculum.pop(name, None)

  # --- trunk climb + per-foot climb
  cfg.rewards["height_progress"] = RewardTermCfg(
    func=microduck_mdp.height_progress,
    weight=HEIGHT_PROGRESS_WEIGHT,
    params={"ceiling": HEIGHT_CEILING},
  )
  cfg.rewards["foot_climb_progress"] = RewardTermCfg(
    func=foot_climb_progress,
    weight=FOOT_CLIMB_WEIGHT,
    params={"asset_cfg": asset_cfg, "layout": layout},
  )

  # --- falling is allowed and recoverable
  cfg.rewards["upright_progress"] = RewardTermCfg(
    func=upright_progress, weight=UPRIGHT_PROGRESS_WEIGHT,
    params={"asset_cfg": trunk_cfg},
  )
  cfg.rewards["fallen_tax"] = RewardTermCfg(
    func=fallen_tax, weight=FALLEN_TAX_WEIGHT,
    params={"asset_cfg": trunk_cfg, "layout": layout},
  )
  cfg.rewards["recovery_bounty"] = RewardTermCfg(
    func=recovery_bounty, weight=RECOVERY_BOUNTY_WEIGHT,
    params={"asset_cfg": trunk_cfg, "layout": layout},
  )

  # --- commands: slow forward, and 20% standing so the stand skill survives
  cmd = cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (0.08, 0.22)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 0.20
  cmd.rel_heading_envs = 0.0
  cmd.rel_turn_in_place_envs = 0.0

  # --- spawn on the approach platform, facing the steps
  cfg.events["reset_base"].params["pose_range"]["x"] = (-0.18, 0.10)
  cfg.events["reset_base"].params["pose_range"]["y"] = (-0.12, 0.12)
  cfg.events["reset_base"].params["pose_range"]["yaw"] = (0.0, 0.0)

  # --- terminations: no fall cut-off; the SUCCESS of the sequence is getting up
  cfg.terminations.pop("reached_top", None)
  cfg.terminations.pop("fell_over", None)       # falling must not end the episode
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.terminations["sequence_complete"] = TerminationTermCfg(
    func=sequence_complete, params={"asset_cfg": trunk_cfg, "layout": layout},
    time_out=True,   # positive ending: fell + got up = the requested behaviour
  )
  cfg.terminations["walked_the_floor"] = TerminationTermCfg(
    func=walked_the_floor, params={"asset_cfg": trunk_cfg, "layout": layout},
    time_out=True,
  )
  cfg.terminations["fallen_too_long"] = TerminationTermCfg(
    func=fallen_too_long, params={"asset_cfg": trunk_cfg, "layout": layout},
  )
  cfg.terminations["fell_into_void"] = TerminationTermCfg(
    func=microduck_mdp.root_height_below,
    params={"min_height": -0.6, "asset_cfg": trunk_cfg},
  )

  # --- a fall + get-up needs room inside one episode
  cfg.episode_length_s = 16.0
  return layout
