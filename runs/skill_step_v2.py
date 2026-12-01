"""Single-step skill, v2: the official climb recipe + the two-beat constraint.

The whole point of this file is restraint.  Three runs in a row failed because I
kept inventing reward terms, and every invented term gave the policy a cheaper
way to score than actually stepping up:

* s06 -- a wide-gaussian walk-speed term paid 96% for standing still; the duck
  parked itself in front of the riser and never lifted a foot.
* s07 -- ``over_riser`` paid for the trunk crossing the riser line, so the duck
  learned to lunge forward at 0.45 m/s and lean, moving its root over the line
  with both feet still on the floor.

So this version changes almost nothing about the official recipe.  It only:

1. Sets ``lower_foot_only=True`` on the official swing-foot potential, so the
   reward is exclusively for the LOW foot coming up -- which is exactly the
   user's spec "one foot first, the other follows".
2. Adds ``pair_align``: a dense term that pays only while both feet are planted
   on the SAME tread above the spawn level.  Continuous alternating climbing
   never satisfies it.
3. Adds ``step_bonus`` (a one-off payoff for consolidating) and
   ``stride_timeout`` so a policy that lives permanently in "feet on different
   treads" cannot survive.  Success does NOT terminate the episode -- every term
   here pays per step, so ending on success would forfeit the rest of the
   income and teach the policy to avoid arriving.

The main driver is left exactly as the official recipe has it::

    upward_progress      1000   potential = min(trunk_z, support_z + 0.125)
    foot_target_progress  300   swing foot closing on the next tread

``upward_progress`` is the important one and it is worth spelling out why it is
enough: the potential is capped at the height of the treads the feet are
standing on, so rising on tiptoe or leaning forward raises nothing.  The only
way to collect it is to put a foot on a higher tread.  That is the gradient I
had been starving by cutting this term to 60/600 and diluting it with my own.

Level convention (``mdp._stair_contacts``): ``foot_tread`` is -1 on the floor,
0 on the first tread; ``level = foot_tread + 1``, floor = level 0.
"""

from __future__ import annotations

import math

import torch

from mjlab.managers import RewardTermCfg, TerminationTermCfg

from mjlab_microduck.tasks import mdp

# ----------------------------------------------------------------- constants
HOLD_S = 0.30          # "standing there" dwell before the step counts
STRIDE_MAX_S = 1.50    # feet on different treads longer than this = failure
STILL_VX = 0.07        # trunk speed that still counts as standing still, m/s
CLIMB_VX = 0.07        # the climb command the official potentials key on

# The first beat is only a stepping stone.  It is paid ONCE (see lead_planted):
# as a per-step income it was the cheapest static exploit in the whole reward.
LEAD_BONUS = 30.0             # the first beat: put the lead foot down, once
LEAD_PLANTED_WEIGHT = 1.0     # the bonus already carries its own magnitude
# The second beat must clearly outbid the first: s12 settled for one foot
# planted (lead_planted, 100) and never brought the other up.
PAIR_ALIGN_WEIGHT = 250.0
UPRIGHT_WEIGHT = 3.0
STEP_BONUS = 60.0      # one-off terminal payoff
OFF_SIDE_LATERAL = 0.18  # m, was the official 0.10 (see apply())
BAD_ORIENTATION_DEG = 75.0  # official is 65; see apply()

UPWARD_PROGRESS_WEIGHT = 1000.0   # official
FOOT_TARGET_WEIGHT = 300.0        # official


def _feet(env):
  """(level[n,2], planted[n,2]) -- level 0 is the floor."""
  c = mdp._stair_contacts(env)
  level = c["foot_tread"] + 1
  planted = c["foot_support"] | c["foot_on_floor"]
  return level, planted


def _buf(env, name, n, dtype):
  buf = getattr(env, name, None)
  if buf is None or buf.shape[0] != n or buf.dtype != dtype:
    buf = torch.zeros(n, dtype=dtype, device=env.device)
    setattr(env, name, buf)
  return buf


def _sync(env):
  """Per-episode bookkeeping; must run before any term reads it.

  The baseline level is the HIGHER foot at spawn, taken from the reset
  bookkeeping (``state.foot_last_tread``: -1 = floor, k = tread k), never from
  the contact classification of the first frame and never from the minimum of
  the two foot levels.

  Both of those earlier choices were exploitable, and the policy found it.  A
  stance spawn stands with one foot on tread 0 and one on tread 1; contacts are
  not resolved on the very frame the pose is written, so a "measured" baseline
  collapsed to 0, and a *minimum* baseline made the pair target the LOWER
  tread.  The result was a degenerate "consolidation": the duck brought the
  upper foot DOWN onto tread 0 and collected ``pair_align`` for it -- visible in
  the s18 render as both feet on the lower tread with a root rise of only
  16-20 mm instead of 29 mm.
  """
  n = env.num_envs
  start = _buf(env, "_v2_start_level", n, torch.long)
  hold = _buf(env, "_v2_hold", n, torch.long)
  stride = _buf(env, "_v2_stride", n, torch.long)
  fresh = env.episode_length_buf <= 1
  if bool(fresh.any()):
    state = mdp._stair_state(env)
    last = getattr(state, "foot_last_tread", None)
    if last is not None:
      # -1 on the floor -> level 0; tread k -> level k + 1.  Higher foot wins.
      base = last.max(dim=1).values + 1
    else:
      level, _ = _feet(env)
      base = level.max(dim=1).values
    start[fresh] = base[fresh].to(start.dtype)
    hold[fresh] = 0
    stride[fresh] = 0
  return start, hold, stride


def upright(env, std: float = 0.2236) -> torch.Tensor:
  """Reward keeping the trunk vertical.

  The official recipe folds orientation into the stance composite with
  ``upright_std=0.45``, which is loose enough that a duck tipping onto the
  riser face still collects it.  s09 died of ``bad_orientation`` 19 times per
  iteration while trying to lift a foot, so orientation gets its own explicit
  term here: a raised foot is only worth anything if the body stays up.
  """
  q = env.scene["robot"].data.root_link_quat_w  # (w, x, y, z)
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  up_z = 1.0 - 2.0 * (x * x + y * y)
  err = torch.clamp(1.0 - up_z, min=0.0)
  return torch.exp(-(err ** 2) / (std ** 2))


def lead_planted(env, bonus: float = LEAD_BONUS) -> torch.Tensor:
  """One-off: at least one foot planted on a tread above the spawn level.

  This is the FIRST beat of the two-beat step and it was missing entirely.  The
  s11 trace showed the duck doing everything except the last 2 cm: it charged
  the riser, lifted the lead foot 32 mm (clear of the riser) and then held it in
  the air for six seconds without ever putting it down.

  It is latched, not dense, and that matters.  s12-s15 paid this every step, and
  the policy discovered the cheapest possible exploit: plant the lead foot once
  and then hold that exact pose forever.  ``Episode_Reward/lead_planted`` sat at
  17.9 while ``pair_align`` was never once triggered and the trunk froze at
  0.0834 m.  A constant income for a static pose outbids every moving option, so
  the first beat now pays exactly once per episode.
  """
  start, _, _ = _sync(env)
  level, planted = _feet(env)
  one_up = planted.any(dim=1) & (level.max(dim=1).values > start)
  paid = _buf(env, "_v2_lead_paid", env.num_envs, torch.bool)
  paid[env.episode_length_buf <= 1] = False
  fire = one_up & (~paid)
  paid |= fire
  return fire.float() * bonus


def pair_align(env) -> torch.Tensor:
  """Dense: both feet planted on the SAME tread, above the spawn level."""
  start, _, _ = _sync(env)
  level, planted = _feet(env)
  both = planted.all(dim=1) & (level[:, 0] == level[:, 1])
  return (both & (level[:, 0] > start)).float()


def _settled(env, hold_s: float) -> torch.Tensor:
  """Both feet on the same raised tread and standing still for hold_s.

  Memoised per simulator step: several terms read it in one step and the dwell
  counter must only advance once.
  """
  key = int(getattr(env, "common_step_counter", -1))
  memo = getattr(env, "_v2_settled", None)
  if memo is not None and memo[0] == key:
    return memo[1]
  start, hold, _ = _sync(env)
  level, planted = _feet(env)
  vx = env.scene["robot"].data.root_link_lin_vel_w[:, 0].abs()
  ok = (planted.all(dim=1)
        & (level[:, 0] == level[:, 1])
        & (level[:, 0] > start)
        & (vx < STILL_VX))
  hold = torch.where(ok, hold + 1, torch.zeros_like(hold))
  env._v2_hold = hold
  need = max(1, int(round(hold_s / env.step_dt)))
  out = hold >= need
  env._v2_settled = (key, out)
  return out


def step_bonus(env, bonus: float = STEP_BONUS,
               hold_s: float = HOLD_S) -> torch.Tensor:
  """One-off terminal payoff for a completed two-beat step (latched)."""
  done = _settled(env, hold_s)
  paid = _buf(env, "_v2_paid", env.num_envs, torch.bool)
  fresh = env.episode_length_buf <= 1
  paid[fresh] = False
  fire = done & (~paid)
  paid |= fire
  return fire.float() * bonus


def step_done(env, hold_s: float = HOLD_S) -> torch.Tensor:
  out = _settled(env, hold_s)
  if env.num_envs == 1 and bool(out[0]):
    env._v2_reason = "step_done"
  return out


def stride_timeout(env, max_s: float = STRIDE_MAX_S) -> torch.Tensor:
  """Fail a policy that parks with the two feet on different treads."""
  _, _, stride = _sync(env)
  level, planted = _feet(env)
  in_stride = planted.all(dim=1) & ((level[:, 0] - level[:, 1]).abs() >= 1)
  stride = torch.where(in_stride, stride + 1, torch.zeros_like(stride))
  env._v2_stride = stride
  need = max(1, int(round(max_s / env.step_dt)))
  out = stride >= need
  if env.num_envs == 1 and bool(out[0]):
    env._v2_reason = "stride_timeout"
  return out


def apply(cfg, riser: float, hold_s: float = HOLD_S,
          stride_max_s: float = STRIDE_MAX_S,
          floor_gap_m: float = 0.08,
          walk_vx: float = CLIMB_VX,
          first_beat_prob: float = 0.0) -> None:
  """Attach the two-beat constraint to an already-built stair-ladder cfg."""
  # Official potentials, official weights.  ``lower_foot_only`` is the ONLY
  # change here, and it is the user's spec: pay the trailing foot, not both.
  if "upward_progress" in cfg.rewards:
    cfg.rewards["upward_progress"].weight = UPWARD_PROGRESS_WEIGHT
  if "foot_target_progress" in cfg.rewards:
    cfg.rewards["foot_target_progress"].weight = FOOT_TARGET_WEIGHT
    cfg.rewards["foot_target_progress"].params["lower_foot_only"] = True

  # The official stance composite allows a 55-degree forward lean
  # (``forward_lean_allow=0.55``) with a loose ``upright_std=0.45``.  That is
  # fine for a 62-degree ladder, where the body has to hug the rungs, but on a
  # real staircase it lets the duck crawl up on its belly: the s13 render shows
  # exactly that -- nose down, one yellow foot on the tread, body draped over
  # the step, and a trunk rise of only 8 mm.  The user's spec is "上台阶然后站
  # 定", so the lean allowance is cut and the orientation band tightened.
  if "stance" in cfg.rewards:
    cfg.rewards["stance"].params["upright_std"] = 0.30
    cfg.rewards["stance"].params["forward_lean_allow"] = 0.22

  cfg.rewards["lead_planted"] = RewardTermCfg(
      func=lead_planted, weight=LEAD_PLANTED_WEIGHT,
      params={"bonus": LEAD_BONUS})
  cfg.rewards["pair_align"] = RewardTermCfg(
      func=pair_align, weight=PAIR_ALIGN_WEIGHT, params={})
  cfg.rewards["upright"] = RewardTermCfg(
      func=upright, weight=UPRIGHT_WEIGHT, params={"std": 0.2236})
  cfg.rewards["step_bonus"] = RewardTermCfg(
      func=step_bonus, weight=1.0, params={"bonus": STEP_BONUS, "hold_s": hold_s})

  # A climb command is what unlocks ``upward_progress`` / ``stance``; without
  # one they pay nothing at all (see ladder_upward_progress: delta * (cmd>0)).
  twist = cfg.commands["twist"]
  twist.ranges.lin_vel_x = (walk_vx, walk_vx)
  twist.rel_standing_envs = 0.0

  # NOT terminating on success, on purpose.  Every reward term here (pair_align
  # 250, upright 3) pays per step, so ending the episode the moment the step is
  # consolidated forfeits the entire remaining income -- success would have to
  # outbid "stay here and keep collecting", and it never can.  Leaving the
  # episode running makes the return monotone in "get up there and stay up
  # there": pair_align is by far the largest per-step term, so the optimal
  # behaviour is exactly the user's spec -- step up, put both feet on the tread,
  # stand there.  Success is measured by the evaluator, not by a termination.
  cfg.terminations["stride_timeout"] = TerminationTermCfg(
      func=stride_timeout, time_out=False, params={"max_s": stride_max_s})

  if "reset_stair_ladder" in cfg.events:
    cfg.events["reset_stair_ladder"].params["floor_gap_m"] = floor_gap_m

  # The first beat (lead foot from the floor onto tread 0) is the one link no
  # spawn mode covers: s18 floor rollouts stand frozen with both tread indices
  # at -1, and so does the official ``climber.pt``.  A share of the floor
  # spawns therefore start with that foot already up -- see runs/spawn_first_beat.py.
  if first_beat_prob > 0.0:
    import spawn_first_beat
    spawn_first_beat.wrap_reset(cfg, first_beat_prob, riser)

  # ``off_side`` kills a rollout whose trunk drifts more than 10 cm sideways
  # from the spawn line.  That gate was written for the official 62-degree
  # narrow ladder; here the two feet already sit 84 mm apart on a 110 mm tread,
  # so a duck that leans while it probes for the riser trips it constantly.
  # s08 measured 37 terminations per iteration and a mean episode of 1.2 s --
  # the policy could not even reach the wall, and the only way to survive was
  # to stop moving.  Widened, not removed: real sideways walking still dies.
  if "off_side" in cfg.terminations:
    cfg.terminations["off_side"].params["max_lateral"] = OFF_SIDE_LATERAL

  # ``bad_orientation`` kills at 65 degrees of tilt.  On a flat floor start the
  # duck leans hard while probing the riser and trips this long before it is
  # actually down; 75 still catches a real fall (``fallen`` covers the rest).
  if "bad_orientation" in cfg.terminations:
    cfg.terminations["bad_orientation"].params["limit_angle"] = math.radians(
        BAD_ORIENTATION_DEG)
