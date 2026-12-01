"""One skill per stage of the two-beat step, each with its own spawn.

Why this file exists
--------------------
s01-s21 all tried to learn "walk up to the step, put one foot on it, bring the
other foot alongside, stand, repeat" as a SINGLE task with a single spawn
distribution.  That failed for a reason that is structural rather than a tuning
problem: the two beats never get visited together.  Snippets of the history:

* floor-only spawns learn to stand still in front of the riser (both tread
  indices frozen at -1 for the whole episode -- s18, and the official
  ``climber.pt`` does the same at 25 degrees);
* stance spawns learn to bring the UPPER foot DOWN onto the lower tread, which
  satisfies any "both feet on the same tread" test that is not anchored to the
  higher level (s18: 6/6 "paired" with a root rise of 16-20 mm instead of 29);
* the first-beat spawn (one foot on tread 0, one on the floor) makes
  ``stride_timeout`` fire at 1.5 s for 35% of episodes and, because the old
  criteria were written as ``level > spawn_level``, it silently asked for the
  tread ABOVE the one the duck was supposed to consolidate on (s21:
  ``pair_align`` 0.0018, ``fallen`` 9.0).

So the task is split where the user's state machine splits it:

  ``stage="lead"``   floor stance  ->  lead foot planted on tread 0
  ``stage="trail"``  first beat    ->  trail foot alongside on tread 0

Each stage gets a spawn that already IS its start state, a dense potential that
pays only for closing the gap that stage is about, a one-off bonus for the end
state, and a short episode.  Short episodes matter: with a 2.5 s budget there is
no "stand still and farm the dense terms" attractor, because the dense terms pay
only for DECREASING a distance, and standing still decreases nothing.

The dense potentials here deliberately ignore the lateral axis.  The official
``ladder_foot_target_progress`` aims at the tread centre, which on a full-width
tread (``alternating=False``) sits on the centreline, while the two feet stand
42 mm either side of it.  That permanent lateral offset blunts the potential and
drags the feet together sideways; measured ``foot_target_progress`` never left
-0.006 over 700 iterations.  Fore-aft and height are what the step is about.
"""

from __future__ import annotations

import torch

from mjlab.managers import RewardTermCfg, TerminationTermCfg

from mjlab_microduck.tasks import mdp

# ------------------------------------------------------------------ constants
TRAIL_HOLD_S = 0.25      # dwell with both feet on tread 0 before the bonus
LEAD_HOLD_S = 0.15       # dwell with the lead foot planted on tread 0
# ... and with the trunk actually up on that level: reaching with the body
# still below is not the state the next stage starts from.
LEAD_RISE_FRACTION = 0.7
# s28 showed the split was upside down: the foot field paid 300+60 for reaching
# the tread while the trunk climb paid 120 over 84 steps, so the duck learned to
# hang its toe on the step with its body at floor height (trunk rise 0.00/32).
# The trunk is now the expensive part and the toe is the cheap part.
LEAD_BODY_WEIGHT = 400.0
TRAIL_BONUS = 60.0
LEAD_BONUS = 200.0
TRUNK_GATE_FLOOR = 0.30   # share of the foot field available at rise = 0
APPROACH_WEIGHT = 60.0   # peak field value, reached AT the target
# Standing still must not pay.  s22 proved the point: with ``upright`` (and the
# official ``stance``) paying a few units PER STEP, the ~17 units available for
# lifting the trail foot the whole way up could never outbid ~375 units of
# standing income over a 2.5 s episode -- ``stage_approach`` went NEGATIVE (the
# duck just settled and drifted) while ``stage_bonus`` stayed at 0 for 213
# iterations.  So orientation is a GATE on the approach reward (product, as in
# the official stance composite) and time itself costs.
ALIVE_COST = -1.0
# NOTE: an alive cost is deliberately NOT used.  A negative per-step reward makes
# dying early optimal, and s23 did exactly that: ``fallen`` 14 per iteration with
# the episode cut short, because ending the episode stopped the bleed.  Standing
# still instead earns exactly zero, and the only positive signal is making
# progress.
MAX_DELTA = 0.012        # m/step cap, so one lucky frame cannot pay the lot
FIELD_STD = 0.015        # m, width of the target field for the TRAIL stage
# The lead stage starts much further from its target: on the floor, 5 mm off the
# riser, the nearest foot is ~68 mm from the landing point (31 mm of toe ahead of
# the ankle + 30 mm to the tread centre, and 29 mm up).  exp(-(0.068/0.015)^2) is
# 1e-9, i.e. exactly zero gradient -- the first smoke run of the lead stage
# measured ``stage_approach: 0.0000``.  A wider field keeps a usable slope over
# that whole approach while still peaking at the target.
LEAD_FIELD_STD = 0.050
# Peak gain of the lead field over the whole approach is ~0.85, so the weight
# turns it into ~250 units; the terminal bonus sits on top of that.
LEAD_FIELD_WEIGHT = 180.0


# ------------------------------------------------------------------- helpers
def _foot_pos(env) -> torch.Tensor:
  """(N, 2, 3) world positions of the two foot sites (slot 0 = +y side)."""
  asset = env.scene["robot"]
  sites = mdp._stair_foot_sites(env, asset)
  return torch.stack(
      [asset.data.site_pos_w[:, sites[0], :],
       asset.data.site_pos_w[:, sites[1], :]], dim=1)


def _levels(env):
  """(level[n,2], planted[n,2]); level 0 is the floor, tread k is level k+1."""
  c = mdp._stair_contacts(env)
  level = c["foot_tread"] + 1
  planted = c["foot_support"] | c["foot_on_floor"]
  return level, planted


def _fresh(env) -> torch.Tensor:
  return env.episode_length_buf <= 1


def _hold(env, name, cond, need_steps):
  """Advance a per-env dwell counter where ``cond`` holds; return cond & done."""
  buf = getattr(env, name, None)
  if buf is None or buf.shape[0] != env.num_envs:
    buf = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    setattr(env, name, buf)
  buf[:] = torch.where(cond, buf + 1, torch.zeros_like(buf))
  buf[_fresh(env)] = 0
  return cond & (buf >= need_steps)


def _bell(dist, std: float = FIELD_STD):
  """Bell-shaped field centred on the target: 1 at ``dist`` = 0, ~0 past 3 std.

  Replaces the "decrease of distance" potential used up to s24.  That potential
  stops paying the moment the foot arrives, so the policy had no reason to stop
  where it landed: measured on s24 (``eval_stage.py``, 24 envs) 19/24 passed
  through the consolidated state but finished at ``level = 1,2`` -- the trailing
  foot lifted clear over tread 0 and planted on tread 1 at 58-80 mm.  A field
  with its maximum AT the target makes arriving the best place to be, which is
  also the user's spec: "两脚在同一个台阶，然后站定".
  """
  return torch.exp(-(dist / std) ** 2)


def _rise(env, name, value, max_delta=MAX_DELTA):
  """Positive part of the per-step INCREASE in ``value``.

  This is the potential difference of the field, and it is the only form that
  cannot be farmed.  A wide bell paid on its own level (s26) handed the policy
  ~10 units per step just for existing 68 mm from the target -- it stood still
  and collected, ``stage_done`` stuck at 0.33 per iteration with the foot
  unmoved.  Paying only the rise makes standing worth exactly zero, approaching
  worth a lot, and overshooting worth nothing (the field falls past the peak).
  """
  prev = getattr(env, name, None)
  if prev is None or prev.shape != value.shape:
    prev = value.detach().clone()
    setattr(env, name, prev)
  fresh = _fresh(env)
  delta = torch.nan_to_num(value - prev, nan=0.0).clamp(0.0, max_delta)
  delta = torch.where(fresh, torch.zeros_like(delta), delta)
  prev[:] = value.detach()
  return delta


def _potential(env, name, dist, max_delta=MAX_DELTA):
  """Per-step DECREASE of ``dist``.  Zero on the first frame of an episode."""
  prev = getattr(env, name, None)
  if prev is None or prev.shape[0] != dist.shape[0]:
    prev = dist.detach().clone()
    setattr(env, name, prev)
  fresh = _fresh(env)
  delta = torch.nan_to_num(prev - dist, nan=0.0).clamp(-max_delta, max_delta)
  delta = torch.where(fresh, torch.zeros_like(delta), delta)
  prev[:] = dist.detach()
  return delta


# ------------------------------------------------------------------- rewards
def alive_cost(env) -> torch.Tensor:
  """Constant negative reward per step: doing nothing must not be free."""
  return torch.ones(env.num_envs, device=env.device)


def trail_to_lead(env, std: float = FIELD_STD) -> torch.Tensor:
  """Dense: close the gap between the low foot and the foot already up.

  This is literally the user's second beat -- "另一只脚跟上台阶，此时两只脚在
  同一个台阶".  The lead foot is identified by SITE HEIGHT rather than by
  contact classification, because contacts are not resolved on the frame the
  spawn pose is written and the two feet would be indistinguishable.

  Fore-aft and vertical distance only: the target is the lead foot itself, so
  the lateral offset (+-42 mm) is a constant and is ignored by construction.
  """
  pos = _foot_pos(env)
  hi = pos[:, :, 2].argmax(dim=1)
  lo = pos[:, :, 2].argmin(dim=1)
  idx = torch.arange(env.num_envs, device=env.device)
  p_lo = pos[idx, lo]
  p_hi = pos[idx, hi]
  dist = torch.sqrt((p_lo[:, 0] - p_hi[:, 0]) ** 2
                    + (p_lo[:, 2] - p_hi[:, 2]) ** 2)
  return _bell(dist, std) * upright(env)


def lead_to_tread(env, tread: int = 0,
                  std: float = LEAD_FIELD_STD,
                  riser: float = 0.029) -> torch.Tensor:
  """Dense: bring the NEAREST foot to the landing point of ``tread``.

  Uses the minimum over the two feet, not the sum: only one foot has to move,
  so there is no incentive to swing both (the r13 hopping lesson).

  Gated on the trunk rise -- see ``_trunk_gate``.
  """
  state = mdp._stair_state(env)
  pos = _foot_pos(env)
  centre = state.tread_centre[:, tread, :]
  top = state.tread_top[:, tread]
  dx = centre[:, 0][:, None] - pos[:, :, 0]
  dz = (top + 0.003)[:, None] - pos[:, :, 2]
  dist = torch.sqrt(dx ** 2 + dz ** 2).min(dim=1).values
  # Gated on the trunk rise -- see ``_trunk_gate``.  ``upright`` is deliberately
  # NOT part of this product any more: it was there to stop a standing duck from
  # farming a per-step field (s22), but this field pays only the RISE, so
  # standing still already earns zero.  Keeping the gate would only punish the
  # forward pitch that climbing requires.
  return _rise(env, "_stg_lead_field", _bell(dist, std)) * _trunk_gate(env, riser)


def upright(env, std: float = 0.2236) -> torch.Tensor:
  q = env.scene["robot"].data.root_link_quat_w
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  up_z = 1.0 - 2.0 * (x * x + y * y)
  err = torch.clamp(1.0 - up_z, min=0.0)
  return torch.exp(-(err ** 2) / (std ** 2))


# -------------------------------------------------------------- end states
def _trail_consolidated(env, hold_s: float) -> torch.Tensor:
  level, planted = _levels(env)
  ok = planted.all(dim=1) & (level[:, 0] == 1) & (level[:, 1] == 1)
  need = max(1, int(round(hold_s / env.step_dt)))
  return _hold(env, "_stg_trail_hold", ok, need)


def _trunk_rise(env, riser: float) -> torch.Tensor:
  """How far the trunk has risen out of one riser, clamped to [0, 1]."""
  st = mdp._stair_state(env)
  z = env.scene["robot"].data.root_link_pos_w[:, 2]
  return ((z - st.spawn_root_z) / max(riser, 1e-6)).clamp(0.0, 1.0)


def lead_body_rise(env, riser: float, tread: int = 0) -> torch.Tensor:
  """Dense: move the TRUNK to the standing spot ON the tread.

  Two wrong versions came before this one, and both are worth remembering:

  * s27/s28 paid nothing practical for the body (``_rise`` capped the 0..1
    fraction at ``MAX_DELTA`` metres, so 1.44 units per step), and the duck
    learned to hang its toe on the step with the trunk at floor height.
  * s29 paid pure HEIGHT in metres and the duck lifted its hips while staying
    behind the riser: the legs folded to their stop, ``fallen`` went 2.9 -> 125
    per iteration and the policy collapsed.  Rising out of a riser is not a
    vertical move; the mass has to travel FORWARD over the tread at the same
    time, which is why the official walker climbs by pitching forward.

  So the potential is the distance to the standing spot: ``tread_centre`` in x,
  one riser above the spawn height in z.  Paying the decrease of that distance
  cannot be farmed by bobbing, and it cannot be satisfied by a split.
  """
  st = mdp._stair_state(env)
  data = env.scene["robot"].data
  root = data.root_link_pos_w
  centre = st.tread_centre[:, tread, :]
  z_target = st.spawn_root_z + riser
  dx = centre[:, 0] - root[:, 0]
  dz = z_target - root[:, 2]
  dist = torch.sqrt(dx ** 2 + dz ** 2)
  # Positive part only.  ``_potential`` clamps to [-MAX_DELTA, +MAX_DELTA], so a
  # step that leans back costs points: s31 measured stage_body at -0.011 for 99
  # iterations with stage_done pinned at 0, i.e. the duck learned that ANY move
  # was worse than the one it started with.  Standing still must be worth
  # exactly zero, never a loss.
  #
  # NOT multiplied by ``upright``: climbing a 29 mm riser requires pitching
  # forward over the tread, and ``upright`` (std 0.2236, ~13 degrees) reads that
  # as a fall and zeroes the reward at the exact moment the duck does the right
  # thing.  ``bad_orientation`` already terminates a body that tips over.
  return _potential(env, "_stg_lead_trunk", dist).clamp_min(0.0)


def _trunk_gate(env, riser: float, rise_frac: float = LEAD_RISE_FRACTION,
                floor: float = TRUNK_GATE_FLOOR) -> torch.Tensor:
  """Scale the foot reward by how far the body has actually climbed.

  s28 collected 32/32 "lead planted" with a trunk rise of exactly 0.00: the
  reach-the-toe-with-your-body-below pose scored the full approach field, so
  lifting the body was pure extra work for nothing.  Gating the foot field on
  the trunk makes the leg swing worthless until the mass is coming up with it.
  The floor keeps a little slope at rise=0 so the first step still pays.
  """
  r = (_trunk_rise(env, riser) / max(rise_frac, 1e-6)).clamp(0.0, 1.0)
  return floor + (1.0 - floor) * r


def _trunk_on_tread(env, riser: float, tread: int = 0,
                    tol: float = 0.035) -> torch.Tensor:
  """Trunk standing over the tread: high enough AND actually above it.

  Height alone is not enough -- s28 stood on the floor and hung a toe on the
  step, and a duck can also lift its hips while staying behind the riser.  Both
  fail the trail stage's start state, so both are rejected here.
  """
  st = mdp._stair_state(env)
  root = env.scene["robot"].data.root_link_pos_w
  centre = st.tread_centre[:, tread, :]
  over = (root[:, 0] - centre[:, 0]).abs() <= tol
  high = (root[:, 2] - st.spawn_root_z) >= LEAD_RISE_FRACTION * riser
  return over & high


def lead_goal(env, riser: float, tread: int = 0) -> torch.Tensor:
  """Foot planted on the tread AND the trunk carried up with it."""
  level, planted = _levels(env)
  foot = ((level - 1) == tread).logical_and(planted).any(dim=1)
  return foot & _trunk_on_tread(env, riser, tread)


def _lead_planted(env, hold_s: float, riser: float = 0.029) -> torch.Tensor:
  ok = lead_goal(env, riser, 0)
  need = max(1, int(round(hold_s / env.step_dt)))
  return _hold(env, "_stg_lead_hold", ok, need)


def trail_done(env, hold_s: float = TRAIL_HOLD_S) -> torch.Tensor:
  out = _trail_consolidated(env, hold_s)
  if env.num_envs == 1 and bool(out[0]):
    env._stage_reason = "trail_done"
  return out


def lead_done(env, hold_s: float = LEAD_HOLD_S,
              riser: float = 0.029) -> torch.Tensor:
  out = _lead_planted(env, hold_s, riser)
  if env.num_envs == 1 and bool(out[0]):
    env._stage_reason = "lead_done"
  return out


def trail_bonus(env, bonus: float = TRAIL_BONUS,
                hold_s: float = TRAIL_HOLD_S) -> torch.Tensor:
  # The episode terminates on the same condition, so this lands once.
  return _trail_consolidated(env, hold_s).float() * bonus


def lead_bonus(env, bonus: float = LEAD_BONUS, hold_s: float = LEAD_HOLD_S,
               riser: float = 0.029) -> torch.Tensor:
  return _lead_planted(env, hold_s, riser).float() * bonus


# ---------------------------------------------------------------------- apply
def apply(cfg, stage: str, riser: float, floor_gap_m: float = 0.005,
          walk_vx: float = 0.07, goal_prob: float = 0.0,
          spawn: str = "first_beat") -> None:
  if stage not in ("trail", "lead"):
    raise ValueError(f"unknown stage {stage!r}")

  # The official dense terms are replaced, not stacked: their targets sit on the
  # tread centreline (see the module docstring) and their bookkeeping would
  # double-pay the same motion.
  for name in ("upward_progress", "foot_target_progress", "path_progress"):
    if name in cfg.rewards:
      cfg.rewards[name].weight = 0.0
  # ``stance`` is zeroed, not tuned: it pays every step for a static pose, which
  # is the stand-still attractor.  s22 farmed exactly that -- ``stage_approach``
  # went negative (settle and drift) while ``stage_bonus`` never fired.  Body
  # orientation is enforced by the gate on the approach term plus the ``fallen``
  # and ``bad_orientation`` terminations.
  if "stance" in cfg.rewards:
    cfg.rewards["stance"].weight = 0.0

  if stage == "trail":
    cfg.rewards["stage_approach"] = RewardTermCfg(
        func=trail_to_lead, weight=APPROACH_WEIGHT, params={})
    cfg.rewards["stage_bonus"] = RewardTermCfg(
        func=trail_bonus, weight=1.0,
        params={"bonus": TRAIL_BONUS, "hold_s": TRAIL_HOLD_S})
    cfg.terminations["stage_done"] = TerminationTermCfg(
        func=trail_done, time_out=True, params={"hold_s": TRAIL_HOLD_S})
  else:
    cfg.rewards["stage_approach"] = RewardTermCfg(
        func=lead_to_tread, weight=LEAD_FIELD_WEIGHT,
        params={"tread": 0, "std": LEAD_FIELD_STD, "riser": riser})
    cfg.rewards["stage_body"] = RewardTermCfg(
        func=lead_body_rise, weight=LEAD_BODY_WEIGHT,
        params={"riser": riser, "tread": 0})
    cfg.rewards["stage_bonus"] = RewardTermCfg(
        func=lead_bonus, weight=1.0,
        params={"bonus": LEAD_BONUS, "hold_s": LEAD_HOLD_S, "riser": riser})
    cfg.terminations["stage_done"] = TerminationTermCfg(
        func=lead_done, time_out=True,
        params={"hold_s": LEAD_HOLD_S, "riser": riser})

  twist = cfg.commands["twist"]
  twist.ranges.lin_vel_x = (walk_vx, walk_vx)
  twist.rel_standing_envs = 0.0

  if "reset_stair_ladder" in cfg.events:
    cfg.events["reset_stair_ladder"].params["floor_gap_m"] = floor_gap_m

  if stage == "trail" and spawn == "first_beat":
    # Hand-written pose: the body stays at floor height and ONE leg folds so
    # that foot stands on tread 0.  Verified reachable (Ltread=0, Lz=31 mm,
    # supported).  Lifting BOTH legs this way does NOT work -- the body would
    # also have to rise by one riser, and without that the legs fold to their
    # stop and the duck collapses (root 122 -> 73 mm).  Use ``spawn="stance"``
    # for a pose with the body already at stair height.
    import spawn_first_beat
    spawn_first_beat.wrap_reset(cfg, max(0.0, 1.0 - goal_prob), riser,
                                goal_prob=goal_prob)

  if "off_side" in cfg.terminations:
    cfg.terminations["off_side"].params["max_lateral"] = 0.18
  if "bad_orientation" in cfg.terminations:
    import math
    cfg.terminations["bad_orientation"].params["limit_angle"] = math.radians(80.0)
