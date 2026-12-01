"""The consolidated single-step skill ("两拍并脚" step).

What the user asked for, in one sentence: from a two-foot stance on a level the
duck must put ONE foot on the next level, then bring the OTHER foot up beside
it, and stand there -- not walk up continuously.

How that is enforced here (no reference trajectory, no reward hacks):

* ``step_done``  -- the episode ENDS as soon as both feet are planted on the
  same tread, one level above the spawn level, and the trunk is standing still
  for ``HOLD_S``.  Success is therefore "两脚并到同一级并站定".
* ``stride_timeout`` -- if the two feet stay on DIFFERENT treads for longer than
  ``STRIDE_MAX_S`` the episode is failed.  Continuous alternating walking always
  lives in that state, so it cannot survive.
* ``pair_progress`` -- potential based on the LOWER foot's level: it only pays
  when the trailing foot comes up.  Lifting one foot alone is worth nothing.
* ``consolidated`` -- small dense reward for standing on one tread above the
  spawn level, scaled by how still the trunk is.

Level convention (from ``mdp._stair_contacts``): ``foot_tread`` is -1 on the
floor and 0 on the first tread, so ``level = foot_tread + 1`` and the floor is
level 0.

usage (from the training script):
  import skill_single_step
  skill_single_step.apply(cfg, riser_m=0.029, spawn_on_floor=True)
"""

from __future__ import annotations

import torch

from mjlab.managers import RewardTermCfg, TerminationTermCfg

from mjlab_microduck.tasks import mdp

# settle time before a consolidation counts as "standing there"
HOLD_S = 0.30
# how long a stride (feet on different treads) may last before it is a failure
STRIDE_MAX_S = 1.60
# trunk speed that still counts as "standing still" (m/s)
STILL_VX = 0.06

# The walk beat.  Everything above is about WHERE the feet end up; this is about
# HOW the body gets there.  Without it the policy is free to sprint: the dense
# potentials pay per metre gained, so moving faster is strictly better and the
# duck learns to lunge at 0.3 m/s (5-12x a walk) and then freeze.
#
# Two lessons from the failed attempts are baked in here:
#   * a NARROW gaussian speed target (std 0.035) has no gradient -- the duck is
#     never that slow, so the term is dead and only the hard penalty is felt;
#     the official walk recipe uses std=sqrt(0.1) for exactly this reason;
#   * a penalty with no carrot produces cowardice (v68 / s04 both drifted
#     backwards), so the penalty is mild and the reward for FINISHING the step
#     is a one-off terminal bonus.
WALK_VX = 0.06        # deliberate walking pace, m/s (also the command target)
WALK_STD = 0.316      # = sqrt(0.1), official velocity task value
OVERSPEED_VX = 0.20   # above this the body is lunging, not walking
STEP_BONUS = 25.0     # one-off payoff for a completed two-beat step

PAIR_PROGRESS_WEIGHT = 200.0
CONSOLIDATED_WEIGHT = 6.0
WALK_SPEED_WEIGHT = 2.0
OVERSPEED_WEIGHT = 100.0
UPRIGHT_WEIGHT = 2.0
STEP_BONUS_WEIGHT = 1.0

_STATE = ("_ss_start_level", "_ss_prev_pot", "_ss_hold", "_ss_stride",
          "_ss_start_x")


def _feet(env):
  """(level[n,2], planted[n,2]) -- level 0 is the floor."""
  c = mdp._stair_contacts(env)
  level = c["foot_tread"] + 1
  planted = c["foot_support"] | c["foot_on_floor"]
  return level, planted


def _trunk_x(env):
  return env.scene["robot"].data.root_link_pos_w[:, 0]


def _buf(env, name, n, dtype):
  buf = getattr(env, name, None)
  if buf is None or buf.shape[0] != env.num_envs or buf.dtype != dtype:
    buf = torch.zeros(n, dtype=dtype, device=env.device)
    setattr(env, name, buf)
  return buf


def _sync(env):
  """Per-episode bookkeeping; must run before any term reads it."""
  n = env.num_envs
  start = _buf(env, "_ss_start_level", n, torch.long)
  hold = _buf(env, "_ss_hold", n, torch.long)
  stride = _buf(env, "_ss_stride", n, torch.long)
  x0 = _buf(env, "_ss_start_x", n, torch.float32)
  fresh = env.episode_length_buf <= 1
  if bool(fresh.any()):
    level, planted = _feet(env)
    both = planted.all(dim=1)
    base = torch.where(both, level.min(dim=1).values, torch.zeros_like(start))
    start[fresh] = base[fresh]
    hold[fresh] = 0
    stride[fresh] = 0
    x0[fresh] = _trunk_x(env)[fresh]
  return start, hold, stride


def _over_the_step(env, advance: float) -> torch.Tensor:
  """Trunk has actually travelled forward onto the step.

  Feet on a tread is NOT enough: with a 60 mm tread and a 48 mm foot the duck can
  put both feet on the tread while its trunk is still behind the riser, and then
  gravity drags it straight back down (that is the "steps up, falls back, retries"
  loop in the traces).  Standing on a step means the mass has moved over it.
  """
  start, _, _ = _sync(env)
  x0 = _buf(env, "_ss_start_x", env.num_envs, torch.float32)
  return _trunk_x(env) > (x0 + advance)


def pair_progress(env, riser: float) -> torch.Tensor:
  """Potential on the LOWER foot's level, so the trailing foot must come up."""
  start, _, _ = _sync(env)
  level, planted = _feet(env)
  # An unplanted foot is not progress: fall back to the spawn level.
  low = torch.where(planted, level, start.unsqueeze(1))
  pot = low.min(dim=1).values.float() * riser
  prev = _buf(env, "_ss_prev_pot", env.num_envs, torch.float32)
  delta = (pot - prev).clamp(-riser, riser)
  prev.copy_(pot)
  return delta


def consolidated(env, riser: float, advance: float = 0.10) -> torch.Tensor:
  """Dense reward for standing on one tread above spawn, scaled by stillness."""
  start, hold, _ = _sync(env)
  level, planted = _feet(env)
  both = planted.all(dim=1) & (level[:, 0] == level[:, 1])
  up = (level[:, 0] > start) & _over_the_step(env, advance)
  asset = env.scene["robot"]
  vx = asset.data.root_link_lin_vel_w[:, 0].abs()
  still = (1.0 - vx / STILL_VX).clamp(0.0, 1.0)
  return (both & up).float() * still


def walk_speed(env, target: float = WALK_VX, std: float = WALK_STD) -> torch.Tensor:
  """Reward a deliberate walking pace -- but only on the way to the step.

  Disabled once both feet are on a raised tread: at that point the task wants the
  body to settle, and a speed target would walk it straight off the tread again
  (that is exactly why the duck kept going "up, slip back, retry").
  """
  start, _, _ = _sync(env)
  level, _ = _feet(env)
  asset = env.scene["robot"]
  vx = asset.data.root_link_lin_vel_w[:, 0]
  track = torch.exp(-((vx - target) / std) ** 2)
  approaching = (level.min(dim=1).values <= start)
  return track * approaching.float()


def upright(env, std: float = 0.2236) -> torch.Tensor:
  """Reward keeping the trunk vertical (the official walk recipe's term).

  This is what stops the "body leaning on the treads / scrambling up sideways"
  look: the taller the body axis stays, the more it is paid.
  """
  asset = env.scene["robot"]
  q = asset.data.root_link_quat_w  # (w, x, y, z)
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  up_z = 1.0 - 2.0 * (x * x + y * y)
  err = torch.clamp(1.0 - up_z, min=0.0)
  return torch.exp(-(err ** 2) / (std ** 2))


def overspeed(env, limit: float = OVERSPEED_VX) -> torch.Tensor:
  """Quadratic price for travelling faster than a walk (negative reward)."""
  asset = env.scene["robot"]
  vx = asset.data.root_link_lin_vel_w[:, 0]
  over = torch.clamp(vx.abs() - limit, min=0.0)
  return -(over ** 2)


def _settled(env, riser: float, hold_s: float, advance: float) -> torch.Tensor:
  """'Both feet on the next tread, mass over it, and still for hold_s'.

  Memoised per simulator step: several terms read it in the same step and the
  hold counter must only advance once per step.
  """
  key = int(getattr(env, "common_step_counter", -1))
  memo = getattr(env, "_ss_settled", None)
  if memo is not None and memo[0] == key:
    return memo[1]
  start, hold, _ = _sync(env)
  level, planted = _feet(env)
  asset = env.scene["robot"]
  vx = asset.data.root_link_lin_vel_w[:, 0].abs()
  ok = (planted.all(dim=1)
        & (level[:, 0] == level[:, 1])
        & (level[:, 0] > start)
        & _over_the_step(env, advance)
        & (vx < STILL_VX))
  hold = torch.where(ok, hold + 1, torch.zeros_like(hold))
  env._ss_hold = hold
  need = max(1, int(round(hold_s / env.step_dt)))
  out = hold >= need
  env._ss_settled = (key, out)
  return out


def step_bonus(env, riser: float, bonus: float = STEP_BONUS,
               hold_s: float = HOLD_S,
               advance: float = 0.10) -> torch.Tensor:
  """One-off payoff the moment a two-beat step is completed.

  Paid once per episode (latched), so it acts as a terminal success bonus: the
  policy can only collect it by actually putting both feet on the next tread,
  moving its mass over that tread and settling.  Without a carrot of this size
  the potentials from just drifting forward can out-earn finishing the step.
  """
  done = _settled(env, riser, hold_s, advance)
  paid = _buf(env, "_ss_paid", env.num_envs, torch.bool)
  fresh = env.episode_length_buf <= 1
  paid[fresh] = False
  fire = done & (~paid)
  paid |= fire
  return fire.float() * bonus


def step_done(env, riser: float, hold_s: float = HOLD_S,
              advance: float = 0.10) -> torch.Tensor:
  return _settled(env, riser, hold_s, advance)


def stride_timeout(env, max_s: float = STRIDE_MAX_S) -> torch.Tensor:
  start, _, stride = _sync(env)
  level, planted = _feet(env)
  stride_state = planted.all(dim=1) & ((level[:, 0] - level[:, 1]).abs() >= 1)
  stride = torch.where(stride_state, stride + 1, torch.zeros_like(stride))
  env._ss_stride = stride
  need = max(1, int(round(max_s / env.step_dt)))
  return stride >= need


def apply(cfg, riser: float, hold_s: float = HOLD_S,
          stride_max_s: float = STRIDE_MAX_S,
          floor_gap_m: float | None = None,
          walk_vx: float = WALK_VX) -> None:
  """Attach the terms to an already-built stair-ladder env cfg."""
  gap = 0.04 if floor_gap_m is None else floor_gap_m
  # the trunk has to travel the whole approach gap plus a little past the riser
  advance = gap + 0.020

  # The continuous-climb potential is the main driver of lunging (it pays per
  # metre, so faster is always better).  It stays, but well below the walk-speed
  # and step-bonus terms.
  if "upward_progress" in cfg.rewards:
    cfg.rewards["upward_progress"].weight = 60.0
  if "foot_target_progress" in cfg.rewards:
    cfg.rewards["foot_target_progress"].weight = 120.0

  cfg.rewards["pair_progress"] = RewardTermCfg(
      func=pair_progress, weight=PAIR_PROGRESS_WEIGHT,
      params={"riser": riser})
  cfg.rewards["consolidated"] = RewardTermCfg(
      func=consolidated, weight=CONSOLIDATED_WEIGHT,
      params={"riser": riser, "advance": advance})
  cfg.rewards["walk_speed"] = RewardTermCfg(
      func=walk_speed, weight=WALK_SPEED_WEIGHT,
      params={"target": walk_vx, "std": WALK_STD})
  cfg.rewards["upright"] = RewardTermCfg(
      func=upright, weight=UPRIGHT_WEIGHT,
      params={"std": 0.2236})
  cfg.rewards["overspeed"] = RewardTermCfg(
      func=overspeed, weight=OVERSPEED_WEIGHT,
      params={"limit": OVERSPEED_VX})
  cfg.rewards["step_bonus"] = RewardTermCfg(
      func=step_bonus, weight=STEP_BONUS_WEIGHT,
      params={"riser": riser, "bonus": STEP_BONUS, "hold_s": hold_s,
              "advance": advance})

  # The command slot keeps a fixed deliberate pace; the walk reward above is
  # gated so it stops paying once the duck is up on the tread.
  twist = cfg.commands["twist"]
  twist.ranges.lin_vel_x = (walk_vx, walk_vx)
  twist.rel_standing_envs = 0.0

  # ``step_done`` is a SUCCESS termination: it must be marked as a timeout so the
  # value bootstrap continues (the official ``reached_top`` does the same).  With
  # time_out=False the state where the duck has just stepped up is treated as
  # terminal, i.e. worth zero -- which actively teaches it to avoid arriving.
  cfg.terminations["step_done"] = TerminationTermCfg(
      func=step_done, time_out=True,
      params={"riser": riser, "hold_s": hold_s, "advance": advance})
  cfg.terminations["stride_timeout"] = TerminationTermCfg(
      func=stride_timeout, time_out=False,
      params={"max_s": stride_max_s})

  if floor_gap_m is not None and "reset_stair_ladder" in cfg.events:
    cfg.events["reset_stair_ladder"].params["floor_gap_m"] = floor_gap_m
