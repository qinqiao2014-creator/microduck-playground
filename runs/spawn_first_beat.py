"""Reverse-curriculum spawn for the FIRST beat: one foot already on tread 0.

Why this exists
---------------
The two-beat step has two links and they are learned separately:

* **second beat** -- the trailing foot joins the lead foot on the same tread.
  ``swing_spawn_prob`` / stance spawns cover it and s17-s18 learned it
  (``pair_align`` climbed to ~44 per episode).
* **first beat** -- getting the lead foot from the flat floor up onto tread 0.
  Nothing covered it.  s18's floor rollouts stood dead still for the full six
  seconds with the trunk frozen and both tread indices at -1, and the official
  ``climber.pt`` does the same thing: from a flat start it never reaches tread 0
  either.  This is not a reward-shaping bug, it is a state the policy has to be
  shown.

How it works
------------
``mdp.reset_stair_ladder`` places the ladder so tread 0's rear edge sits
``floor_gap`` ahead of the toe, then leaves the robot in a flat HOME stance.
This wrapper calls it unchanged and then, for a random share of the reset
environments, bends one leg so that foot stands on tread 0 while the other stays
on the floor.  The joint offsets come from the official
``_leg_offsets_bilinear`` table -- the same table the official stance spawns use
to place a foot one riser up and one run forward -- so it is a real, reachable
pose rather than a guessed one.

That state is exactly "first beat done, second beat to go", which is what the
``pair_align`` target is one step away from.  With a fraction of episodes
starting here, the value of the consolidated stance propagates back to a floor
start.
"""

from __future__ import annotations

import functools

import torch

from mjlab_microduck.tasks import mdp

# Where the lead ankle ends up on the 60 mm tread.  The sole is 48 mm long
# (31 mm toe ahead of the site, 17 mm heel behind), so on a 60 mm tread the
# ankle wants to sit ~23 mm past the rear edge: toe 6 mm short of the nose,
# heel 6 mm past the rear edge.  ``floor_gap`` + toe (31 mm) puts the rear edge
# 36 mm ahead of the ankle when floor_gap is 5 mm, hence 36 + 23 = 59 mm.
DEFAULT_LEAD_FORWARD_M = 0.059


def lift_lead_foot(
    env,
    env_ids: torch.Tensor,
    riser_m: float,
    forward_m: float = DEFAULT_LEAD_FORWARD_M,
    asset_name: str = "robot",
    lift_right: bool = False,
) -> None:
  """Bend one leg so it stands on tread 0 while the other stays on the floor.

  With ``lift_right=True`` BOTH legs get the same offsets, which puts both feet
  on tread 0 -- the consolidated end state of the two-beat step.  All three leg
  joints (hip_pitch / knee / ankle) are pitch joints, so the left-leg offset
  table applies unchanged to the right leg.  Spawning in the end state is the
  reverse curriculum that gives "both feet on one tread" a value before the
  policy can reach it; without it the terminal bonus is the only signal and the
  critic never sees the state it is supposed to prefer.
  """
  if env_ids is None or len(env_ids) == 0:
    return
  dev = env.device
  n = len(env_ids)
  asset = env.scene[asset_name]

  # Start from HOME: these are floor spawns, so the base reset applied no
  # stance offsets of its own -- only joint noise, which we are free to drop.
  joint_pos = asset.data.default_joint_pos[env_ids].clone()
  zeros = torch.zeros_like(joint_pos)

  delta = torch.full((n,), float(riser_m), device=dev)
  forward = torch.full((n,), float(forward_m), device=dev)
  offsets = mdp._leg_offsets_bilinear(env, delta, forward)  # left-leg table

  # ``alternating=False`` makes the LEFT leg the swinger / lower foot in the
  # official spawns, so the left leg is the one we lift.  Right-leg joints
  # mirror the left with negated HOME signs, so no negation is needed here.
  left_ids = mdp._stair_leg_joint_ids(env, asset, "left")
  joint_pos[:, left_ids] += offsets
  if lift_right:
    right_ids = mdp._stair_leg_joint_ids(env, asset, "right")
    joint_pos[:, right_ids] += offsets

  servo_ids = mdp._servo_joint_ids(env, asset)
  limits = asset.data.joint_pos_limits[env_ids][:, servo_ids]
  joint_pos[:, servo_ids] = torch.maximum(
      torch.minimum(joint_pos[:, servo_ids], limits[..., 1] - 0.02),
      limits[..., 0] + 0.02,
  )
  asset.write_joint_state_to_sim(joint_pos, zeros, env_ids=env_ids)

  # A custom pose write must clear the constraint warm start, otherwise the new
  # contacts inherit whatever collision ended the previous episode.
  sim = getattr(env, "sim", None)
  if sim is not None and hasattr(sim.data, "qacc_warmstart"):
    sim.data.qacc_warmstart[env_ids] = 0.0

  # Keep the bookkeeping the potentials read in sync with the pose we just
  # wrote: left foot supported at tread 0's top, right foot on the floor.
  state = mdp._stair_state(env)
  if state is not None:
    if not hasattr(state, "foot_support_z"):
      state.foot_support_z = torch.zeros(env.num_envs, 2, device=dev)
    state.foot_support_z[env_ids, 0] = float(riser_m)
    state.foot_support_z[env_ids, 1] = 0.0
    if hasattr(state, "foot_last_tread"):
      state.foot_last_tread[env_ids, 0] = 0     # tread 0
      state.foot_last_tread[env_ids, 1] = 0 if lift_right else -1
    if hasattr(state, "spawn_on_floor"):
      state.spawn_on_floor[env_ids] = True      # it *is* a floor start


def wrap_reset(cfg, prob: float, riser_m: float,
               forward_m: float = DEFAULT_LEAD_FORWARD_M,
               asset_name: str = "robot",
               goal_prob: float = 0.0) -> None:
  """Wrap the registered ``reset_stair_ladder`` event with the first-beat lift.

  ``prob`` is a share of the floor spawns taken AFTER the base reset has run, so
  ``floor_spawn_prob`` still decides how many episodes are floor starts and this
  decides how many of those begin with the lead foot already up.

  ``goal_prob`` is a share of ALL floor spawns that instead start in the END
  state (both feet on tread 0).  Those episodes terminate almost immediately on
  the stage's success test, which is exactly the point: they hand the critic the
  value of the goal so the terminal bonus propagates backwards.
  """
  if prob <= 0.0 and goal_prob <= 0.0:
    return
  term = cfg.events["reset_stair_ladder"]
  base_func = term.func

  @functools.wraps(base_func)
  def patched(env, env_ids, **params):
    base_func(env, env_ids, **params)
    if env_ids is None:
      return
    dev = env.device
    # ONLY floor spawns.  The base reset also places some episodes standing on
    # the ladder (feet on treads k and k+1); lifting a foot there would rewrite
    # a correct stance into a floor-level one and dump the robot on its face.
    # s19 did exactly that: floor_spawn_prob was 0.5, so half of the 70 % that
    # got lifted were ladder starts, and ``fallen`` tripled (1.4 -> 7.2 per
    # iteration) while ``lead_planted`` never rose.
    state = mdp._stair_state(env)
    on_floor = getattr(state, "spawn_on_floor", None)
    if on_floor is None:
      return
    draw = torch.rand(len(env_ids), device=dev)
    on_floor = on_floor[env_ids]
    goal = (draw < float(goal_prob)) & on_floor
    step = (draw < float(goal_prob) + float(prob)) & (~goal) & on_floor
    if bool(goal.any()):
      lift_lead_foot(env, env_ids[goal], riser_m, forward_m, asset_name,
                     lift_right=True)
    if bool(step.any()):
      lift_lead_foot(env, env_ids[step], riser_m, forward_m, asset_name)

  term.func = patched
