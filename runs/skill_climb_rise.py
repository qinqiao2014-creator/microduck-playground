"""Skill: ONE beat -- stand at the riser, step up onto the first tread, settle.

Why the previous shape was wrong
--------------------------------
v12/v13 asked one policy to climb four risers in a row with a *speed* objective in
the loop.  Measured v13: 37.5 % reached riser 1, 0 % riser 2, tilt 28 deg.  Two
stock reward terms quietly paid for the behaviour the user actually complained
about ("it lifts its feet far away from the stairs"):

  * ``forward_progress`` -- ``clamp(vx, 0, 1.2) / 1.2`` at weight 5.0.  Pure
    "faster is better", never saturates at walking speed, and v12/v13 never
    touched it.  The cheapest way to farm 5 points per step is to sprint.
  * ``feet_clearance`` -- weight -2.0, ``target_height = 0.015`` (set by the
    running task).  It charges for a foot that is NOT 15 mm off the ground while
    a velocity command is active.  So the duck was paid to keep picking its feet
    up, independently of whether there was a stair in front of it.

Both go to zero here.  What replaces them is a *position* objective, which is
what a step-up actually is:

    come to rest near the riser -> get one foot onto the tread -> get the other
    one up -> both ankles level -> episode over.

Because the episode ends on success, every one of the 3072 envs replays exactly
that beat thousands of times per hour.  The state machine is what chains the
beats together; the policy never has to know there is a riser 2.

Geometry (measured, not invented)
---------------------------------
  EDGE      front face of riser 1, 250 mm from the spawn origin
  TREAD     70 mm deep, one full duck gait cycle
  RISER     12 mm
  spawn     EDGE-75 mm .. EDGE-8 mm  -- close enough that "walk a bit, then step"
            is the only thing in reach.  v13 spawned up to 220 mm out and the
            duck spent that free space inventing a high-stepping jog.

Level is always read from ROOT X, never from ankle height: this ankle body moves
12 mm with how the foot is pitched (26 mm standing, 38 mm crouching), which is
one whole riser, so a height band cannot distinguish "on tread 1" from
"crouching on the floor".  That mistake produced v10's fictitious 99.3 %.
"""

from __future__ import annotations

from functools import partial

import torch
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import duck_v8
import stair_cfg

FOOT_BODIES = ("ankle_left", "ankle_right")

# Height of the `ankle_left` / `ankle_right` BODY above the surface it stands on.
#
# MEASURED, and the second constant in this file that was wrong by a few mm --
# which on this duck is the difference between "planted" and "in the air".
# runs/_ankle_z.py walks the CLEAN bottom model on flat ground (400 frames,
# 4 envs, 0.08 m/s) and takes the 20th-percentile median of the ankle z:
#     env0 L 21.86 / R 21.91    env1 L 21.85 / R 21.99
#     env2 L 21.62 / R 21.47    env3 L 22.66 / R 23.11
#     => 0.0220 m
# The file said 0.0260, i.e. every `lift` was 4 mm too small.  That is why v32's
# "left foot hanging 8 mm in the air for 82 % of frames" was really a foot
# scuffing 4.5 mm off the ground: not a swing, not a step, just a drag.  Any
# stance / swing threshold built on the wrong base is meaningless.
ANKLE_REST_Z = 0.0220

EDGE = stair_cfg.FLAT_LENGTH / 2.0
TREAD = stair_cfg.TREAD

# Train on a 4-riser flight even though one beat only uses riser 1: the extra
# treads make the far side of the edge look identical to deployment, and they
# stop the policy from learning "the floor ends after one step".
TRAIN_N_STEPS = 4

# Close to the riser on purpose -- v13 spawned up to 220 mm out and the duck
# spent that free space inventing a high-stepping jog -- but not touching it:
# at 20 mm the toe is already against the front face and there is no room to
# swing a leg forward.
#
# v33 pushes this back to 90-140 mm, i.e. TWO full strides.  The earlier 12-50 mm
# window handed the policy a problem with no walk-up: it had to reach the riser
# on its first step, which is a large part of why it answered with a lunge or a
# hop instead of a gait.  The bottom model covers ~50 mm per stride at 0.08 m/s,
# so 2-3 strides of run-up is what a stepping motion actually needs.
# v38 -- FSM split, as designed from the start: WALK brings the duck to the
# riser and stops it, THIS model does one thing -- from a standstill 15-45 mm
# out, lift a foot onto the tread and bring the other one up.
#
# Every version before this one asked the climb policy to also drive the
# approach, which is the walk model's job.  That is why the reward file kept
# needing "speed_to_target", a braking ramp and a run-up window: it was paying
# a step-up skill to solve a locomotion problem, and the 30-40 % that failed
# were the ones that stalled during the hand-off rather than failing to step.
SPAWN_X = (EDGE - 0.070, EDGE - 0.040)

GO_VX = 0.08
SUCCESS_FRAC = 0.45  # root x must pass EDGE + 0.45 * TREAD

# --- reward weights --------------------------------------------------------
# Potential-based (Ng et al. 1999): it pays +1 per foot per tread gained, -1 per
# tread lost, and exactly 0 for holding still.  That makes it the only term that
# can say "put a foot on the tread" and cannot be farmed by a pose.
FOOT_CLIMB_WEIGHT = 4.0
# The driver of the beat, and it has to be: measured v19 parks with its root at
# EDGE + 6 mm -- a foot on the tread, centre of mass still off the lip -- because
# every other term in the file is already satisfied there.  A soft, wide aim let
# that happen (sigma 50 mm at weight 2.0 pays 1.4 at the lip and 2.0 at the
# centre: 0.6 of movement for the whole beat).  Tight and heavy instead:
# sigma 40 mm at weight 5.0 pays 0.4 at the lip and 5.0 at the centre.
ADVANCE_WEIGHT = 6.0
ADVANCE_SIGMA = 0.050
# Both ankles level AND the body over the tread.  This is the "settle" signal.
BOTH_FEET_WEIGHT = 5.0
BOTH_FEET_SPREAD = 0.008
TRUNK_WEIGHT = 4.0
# 6 mm below the settled stance (112).  A crouch that costs the duck more than
# that reads as collapsing rather than stepping, and the old 118 was ABOVE the
# real standing height, so this term charged every correct pose.
TRUNK_MIN = 0.106
TRUNK_SOFT = 0.010
# Potential-based, pays once per riser.  Kept small; discovery only.
HEIGHT_PROGRESS_WEIGHT = 3.0
UPRIGHT_WEIGHT = 2.0
UPRIGHT_STD = 0.25  # rad, ~14 deg
# Low, but not zero.  With 0.5 the duck walked up, put ONE foot on the tread,
# then squatted into a 112 mm half-split and stayed there for the rest of the
# episode (measured, v15): with no forward drive it has no way to carry its
# centre of mass over the edge.  Speed does not cause the high-stepping -- that
# was `foot_clearance` -- so it is safe to keep a real velocity target.
TRACK_VX_WEIGHT = 0.8
# A foot may swing up to `AIRBORNE_ALLOW` above the surface under it, then it
# starts to cost.  This is the direct antidote to "lifts its feet far away".
AIRBORNE_WEIGHT = 1.5
AIRBORNE_ALLOW = 0.018
AIRBORNE_SOFT = 0.012
# v49: HARD constraint on the head, not another weight to tune.  v48 pushed the
# soft penalty to 8.0/step and the neck STILL sat on its +60 deg stop (measured
# -1.11/step of slop): the head is a big part of this duck and swinging it
# forward buys a real centre-of-mass shift, so no finite weight outbid the lean.
# The clean base model stands with its head at default (21.2 / 19.6 / -0.7 / 1.0
# deg on the same rig), so "head straight" is a pose the duck demonstrably holds
# while walking -- climbing just may not use the head as a counterweight.  These
# are metres of action clip around the build default; they are applied as an
# absolute joint-angle clamp on the `joint_pos` action channels.
HEAD_EXCURSION = {"neck_pitch": 0.25, "head_pitch": 0.25,
                  "head_yaw": 0.12, "head_roll": 0.12}
HEAD_REST = {"neck_pitch": 0.349, "head_pitch": 0.349,
             "head_yaw": 0.0, "head_roll": 0.0}
HEAD_SLOP_WEIGHT = 2.0
HEAD_SLOP_STD = 0.25
# ...and the carrot to the stick above: picking a foot up is only PAID for at
# the riser.  The stock `foot_clearance` term paid for it everywhere, which is
# exactly how v13 learned to jog with its knees up 15 cm short of the stairs.
# Deleting it outright (v14a) removed the incentive to lift at all, and the duck
# answered by leaning its head on the riser for five seconds (0 % success).
# The dense signal for the half-beat that never happened: see `trail_follow`.
TRAIL_FOLLOW_WEIGHT = 6.0
TRAIL_LIFT_TARGET = 0.022   # 22 mm of trail-ankle lift is a full-marks step
# The lifted trailing ankle has to be travelling forward at 60 mm/s to count.
SWING_VX = 0.060
# 15 mm of trunk slack: enough for the dip of a weight transfer, not a squat.
TRAIL_UPRIGHT_STD = 0.015
LIFT_AT_EDGE_WEIGHT = 1.5
LIFT_AT_EDGE_SIGMA = 0.030  # m, how near the riser a lifted foot must be
LIFT_TARGET = 0.030         # m of clearance worth full marks
# v37: the measured failure mode (probe, deployment spawn 15-45 mm from rest:
# 54.8 %) is not falling over -- it is ARRIVING and stopping.  `speed_to_target`
# brakes to zero 25 mm out, and nothing paid enough for lifting a foot from a
# standstill: `lift_at_edge` was 1.5 against `feet_near_surface` 1.5 paying the
# opposite thing, and its "am I at the riser" gate only opened inside 35 mm.
# A duck that parks 40 mm out gets neither.
# v62 measured the failure mode of a wide gate: with SPAWN_X moved in to
# EDGE-70..40mm the old 55 mm gate was satisfied AT SPAWN, so the duck could earn
# `lift_at_edge` from frame 0 by waving a foot -- rise_done collapsed 38 -> 0.04
# while lift_at_edge climbed 0.04 -> 0.30 (v62).  The gate has to sit in front of
# the spawn, not behind it.
LIFT_AT_EDGE_GATE = 0.020   # m: start paying for the lift this far behind EDGE
# Hopping onto the tread with both feet at once is not a step-up.
# THE term that was missing from v14-v24.  Every version terminated the episode
# on success, and reward here is a per-step sum -- so succeeding CUT THE RETURN
# SHORT.  The duck was paid best for hovering one millimetre short of the bar
# (measured: v19 parks at EDGE + 6 mm, v24 at EDGE + 0 mm) because that collected
# posture reward forever while a real climb ended the payout.  A bonus worth more
# than the rest of the episode combined removes that incentive to fail.
BEAT_BONUS_WEIGHT = 25.0
BOTH_AIRBORNE_WEIGHT = 0.5
# v51: 20 mm only ever caught a big hop.  Measured with the same 6 mm rule the
# gait probe uses (runs/_posture.py, 48 envs x 250 steps): the clean base model
# spends 4.6 % of frames with BOTH feet off the ground, v50 spends 26.4 % -- the
# duck climbs the riser by little hops and the reward never noticed, because a
# 6-10 mm hop reads as 0 at a 20 mm floor.  10 mm still clears normal foot roll.
BOTH_AIRBORNE_FLOOR = 0.020

# ===========================================================================
# v33 -- 干净底模 + 交替步态硬约束
# ---------------------------------------------------------------------------
# 底模 walk（velocity_v4/2026-11-02_23-08-21_walk_stand_finetune/model_6798.pt）
# 实测本来就是交替步，runs/gait_stats.py 的原话是
#     left 13 步 / right 14 步  single_support 89.7%  double_support 10.3%
#     verdict: "WALKING: alternating single-support steps"
# 是 climb 的奖励把它教坏的。实测 v32（6 mm 台阶，150 帧，runs/_dbg10.py）：
#     右脚站在踏面 2（surf = 12 mm，x = 343..347）
#     左脚 82 % 的帧悬空 8 mm 永不落地（x = 201..216，还在平地）
#     root z = 113 mm，而平地站立就是 112 mm —— 身体根本没升上去
# 也就是"右腿贴着楼梯爬、左腿当装饰"。`trail_follow` 付的正是这个姿势：
# 左脚一直抬着 + 躯干直立，每帧拿满 6.0。
#
# 结论：这类"每帧连续的抬脚胡萝卜"必然被"永远不落地的腿"刷满。v33 不再加
# 胡萝卜，而是把交替步态本身变成硬约束，并且从干净底模重新出发。
# ===========================================================================
STANCE_TOL = 0.006           # 脚离地 < 6 mm 算支撑
SINGLE_STANCE_WEIGHT = 3.0   # 恰好一只脚支撑 —— 交替步的定义
DOUBLE_STANCE_CREDIT = 0.35  # 双脚支撑是真实步态的一部分（底模占 10 %），给部分分
SWING_TIMEOUT = 0.30         # s，单脚连续离地超过这个时间不是"迈步"而是"挂着"
SWING_TIMEOUT_WEIGHT = 9.0

# Measured: settling this duck on flat ground puts the trunk at 126 mm.  One
# riser above that is 138 mm, and a duck that has only reached a foot out over
# the tread without transferring weight reads 127 mm -- i.e. "not up".
# MEASURED, and the single most expensive number in this file.  The duck's
# settled standing trunk height on FLAT ground is 112 mm, not 126 mm.  The figure
# 126 came from a walking peak and was never re-measured, so every "body is on the
# tread" test was asking for 126 + riser - 8 mm while the duck actually reads
# 112 + riser.  That 6 mm shortfall (14 mm before the -8 tolerance) is what made
# eight consecutive training runs report 0 % success *while the duck was standing
# correctly on the tread*.
#
# Measured with runs/_ceiling.py -- put the plain walk/stand model on tread 1 and
# read its settled trunk height:
#     riser  0 mm -> 112.0 mm      riser 12 mm -> 123.2 mm
#     riser  3 mm -> 114.8 mm      riser 18 mm -> 128.7 mm
#     riser  6 mm -> 118.3 mm      riser 24 mm -> 136.1 mm
# i.e. exactly 112 + riser every time, and a 12 mm riser is comfortably within
# reach -- the earlier conclusion that "12 mm exceeds the duck" was this constant,
# not kinematics.
STAND_TRUNK_Z = 0.112
# The densest signal in the whole task, and the one that was missing until v16
# was measured: `max trunk height` never got above 127 mm, meaning the duck
# poked a foot over the tread and never lifted its body.  `height_progress` is
# potential-based, so one riser is worth 12 mm * 3.0 = 0.036 ONCE -- against
# 4.0 per step for standing still.  Nobody would climb for that.
TRUNK_ON_TREAD_WEIGHT = 2.0
# The only term that pays for STOPPING.  Without it the duck reaches tread stance
# (138 mm) and walks straight off again four frames later.
HOLD_STILL_WEIGHT = 0.3
SPEED_TO_TARGET_WEIGHT = 2.0
# 8 mm, not 100.  A wide kernel is worthless here: flat stance is only 12 mm
# below tread stance, so anything much wider than a few mm pays ~0.99 for
# *not* climbing.  At 8 mm: 138 -> 1.00, 133 -> 0.68, 126 -> 0.10.
TRUNK_ON_TREAD_STD = 0.008

# 2 steps = 0.04 s.  This is an anti-fly-by gate, NOT a stance requirement.
#
# Measured on v19 (6 mm riser, 346 episodes): the body reached tread height in
# 65 % of episodes (trunk median 137 mm against a 130 mm bar) but the longest
# continuously-settled run was 0.08 s, so a 0.10 s window scored 0 %.  The duck
# can climb; it cannot *hold*.  Holding is not this policy's job -- the split the
# project is built on is walk/stand = one model, getup = one model, one-beat
# step-up = this model, and PAUSING is the state machine's (it hands control back
# to the stand model with a zero command).  So the skill only has to prove it
# arrived, and 2 frames is enough to reject a pure pass-through.
HOLD_S = 0.04

# Off by default.  Measured: on a 6 mm riser the alternating gait reaches tread 4
# while never putting both feet on one tread, so this gate scored real climbs as
# failures.  Kept as a switch because "feet together on one tread" is the pose the
# FSM eventually wants; it just cannot be the definition of success.
SETTLE_NEEDS_SAME_TREAD = False

# v68 两拍式：一只脚先跨上去、单脚站稳 LEAD_HOLD_S，第二只脚才并上来。
# 参考视频（D:\code\microduck-notes\videos\ref_duck）里就是这个节律。
# 0.10 s 是"站住了"和"冲过去时擦到一下"的分界线。原先写 0.25 s，实测不可达：
# 两只踝的 x 几乎重合，6 mm 立板下"一只脚在台上、一只在台下"的窗口只有约
# 2 cm 的行程，按 0.1 m/s 走也就 0.2 s 左右，再要求连续 12 帧（0.24 s）就
# 永远不成立 —— v68b 跑了 316 轮 rise_done 恒为 0。
LEAD_HOLD_S = 0.10
# "站住了"的速度上限，5 cm/s。walk 是 10 cm/s，所以这条线明确区分"走过去"和"停下"。
TWO_BEAT_STILL_VX = 0.05
# 走路速度上限 0.14 m/s（目标 0.08 的 1.75 倍，允许正常超调）；越冲罚越狠。
OVERSPEED_LIMIT = 0.14
OVERSPEED_WEIGHT = 40.0
TWO_BEAT = False
LEAD_PLANT_WEIGHT = 6.0   # 只在 two_beat 时打开



# --- helpers ---------------------------------------------------------------
def _root_x(env, asset) -> torch.Tensor:
  return asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]


def _root_z(env, asset) -> torch.Tensor:
  return asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


def _feet_xyz(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """(n, 2, 3) ankle positions in env-local frame."""
  asset = env.scene[asset_cfg.name]
  ids = duck_v8.ankle_indices(env, asset_cfg)
  # body_link_pose_w is (n, nbody, 7): xyz then quaternion.  Slice rather than
  # subtract the whole thing, or broadcasting fails on the quaternion columns.
  return (asset.data.body_link_pose_w[:, ids, :3]
          - env.scene.env_origins[:, None, :])


def _feet_z(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return _feet_xyz(env, asset_cfg)[..., 2]


def layout_of(riser: float, n_steps: int = TRAIN_N_STEPS) -> dict:
  return {
      "h0": EDGE,
      "n_steps": n_steps,
      "tread": TREAD,
      "riser": riser,
      "drop": -n_steps * riser,
  }


def level_now(env, asset_cfg: SceneEntityCfg, riser: float,
              n_steps: int = TRAIN_N_STEPS) -> torch.Tensor:
  """Which tread the body is over: 0 = floor, L = riser L's tread."""
  asset = env.scene[asset_cfg.name]
  d = _root_x(env, asset) - EDGE
  raw = torch.floor(d / TREAD) + 1.0
  lv = torch.where(d > 0.005, raw, torch.zeros_like(raw))
  return lv.clamp(0.0, float(n_steps))


# --- rewards ---------------------------------------------------------------
def advance_one(env, asset_cfg: SceneEntityCfg, riser: float,
                n_steps: int = TRAIN_N_STEPS,
                sigma: float = ADVANCE_SIGMA) -> torch.Tensor:
  """Pull toward the centre of tread 1.  One beat, one target.

  v63: on a multi-tread stair (n_steps > 1) the target walks up with the body --
  tread 1 centre, then tread 2 centre, ... -- otherwise the term holds the duck
  on the first tread forever and the climb never chains.  With n_steps == 1 this
  is bit-for-bit the original single-beat target, so v50/v58 reproduce.
  """
  asset = env.scene[asset_cfg.name]
  x = _root_x(env, asset)
  if n_steps > 1:
    lv = level_now(env, asset_cfg, riser, n_steps)
    target = EDGE + (lv + 0.5) * TREAD
  else:
    target = EDGE + 0.5 * TREAD
  err = x - target
  return torch.exp(-((err / sigma) ** 2))


def same_tread(env, asset_cfg: SceneEntityCfg, riser: float,
               n_steps: int = TRAIN_N_STEPS,
               tol: float = 0.004) -> torch.Tensor:
  """Per-env bool: are both feet standing on the SAME level of the stair?

  This replaces the old "the two ankle bodies are within 8 mm of each other"
  test, which was wrong in a way that cost seven training runs.  The ankle body
  rides up and down with how the foot is pitched, so on this duck a perfectly
  flat stance still reads 5-7 mm of ankle-height difference, and one foot on a
  tread with the other still on the floor reads 10-17 mm.  The 8 mm gate
  therefore almost never opened: every episode died with
  `longest level-hold = 0.00 s` while the duck sat correctly on tread 1.

  The terrain surface under each foot is an exact, pitch-independent answer.
  Two feet on the same tread read identical surface heights; one foot up and one
  down differs by exactly one riser.
  """
  xyz = _feet_xyz(env, asset_cfg)
  surf = duck_v8.surface_height(xyz[..., 0], **layout_of(riser, n_steps))
  return (surf.max(dim=1).values - surf.min(dim=1).values) < tol


def both_feet_up(env, asset_cfg: SceneEntityCfg, riser: float,
                 n_steps: int = TRAIN_N_STEPS) -> torch.Tensor:
  """Body over the edge AND neither foot still on the flat.

  This used to require both ankles on the SAME tread (`same_tread`).  Measured on
  the 6 mm riser: the duck climbs by alternating (one foot a tread ahead of the
  other, which is how people walk upstairs too), so that gate was unsatisfiable
  and the 4.0 attached to it was dead weight -- worse, it was gradient pointing at
  a pose the model could not reach from where it was.

  "Both feet off the flat" is reachable by both gaits and is exactly the second
  half of the beat the user described: "second leg follows up".

  `riser` is used twice: once for the surface lookup that says which feet are off
  the flat, once for the level gate.
  """
  xyz = _feet_xyz(env, asset_cfg)
  surf = duck_v8.surface_height(xyz[..., 0], **layout_of(riser, n_steps))
  lv = level_now(env, asset_cfg, riser, n_steps)
  both_off_flat = (surf.min(dim=1).values > 0.0).float()
  return both_off_flat * (lv >= 1.0).float()


def trunk_not_low(env, asset_cfg: SceneEntityCfg, riser: float,
                  n_steps: int = TRAIN_N_STEPS,
                  h_min: float = TRUNK_MIN,
                  soft: float = TRUNK_SOFT) -> torch.Tensor:
  asset = env.scene[asset_cfg.name]
  lv = level_now(env, asset_cfg, riser, n_steps)
  z_rel = _root_z(env, asset) - lv * riser
  drop = (h_min - z_rel).clamp(min=0.0)
  return torch.exp(-((drop / soft) ** 2))


HEAD_JOINTS = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")


def head_straight(env, asset_cfg: SceneEntityCfg,
                  std: float = HEAD_SLOP_STD) -> torch.Tensor:
  """Miss amount (0 = all head joints at their build default, 1 = badly off).

  Measured on v46 with runs/_posture.py (48 envs x 250 steps): the trunk is
  upright -- root pitch median -2.2 deg on flat, +1.4 deg mid-step -- but BOTH
  head joints sit on their mechanical stops: `neck_pitch` at +60.5 deg against a
  +60 deg range, `head_roll` at +25.4 deg against +-25 deg.  The body is straight
  and the head is folded down and cocked sideways, which is the "weird posture"
  in the video.  Nothing in the reward ever mentioned the head; the one stock
  term that did (`head_pose_bias`, 3.0) was killed early because it tilted the
  head BACK.  This is the replacement, and it is a PENALTY on purpose: a positive
  version would pay the idle duck another ~1/step and make standing still even
  more attractive than it already was.
  """
  asset = env.scene[asset_cfg.name]
  names = list(asset.joint_names)
  idx = [names.index(n) for n in HEAD_JOINTS if n in names]
  if not idx:
    return torch.zeros(env.num_envs, device=env.device)
  err = asset.data.joint_pos[:, idx] - asset.data.default_joint_pos[:, idx]
  return 1.0 - torch.exp(-((err / std) ** 2)).mean(dim=1)


def feet_near_surface(env, asset_cfg: SceneEntityCfg, riser: float,
                      n_steps: int = TRAIN_N_STEPS,
                      allow: float = AIRBORNE_ALLOW,
                      soft: float = AIRBORNE_SOFT,
                      edge_extra: float = 0.0,
                      edge_sigma: float = 0.030) -> torch.Tensor:
  """1.0 while each ankle is within `allow` of the surface under that foot.

  Uses the surface *under the foot's own x*, so landing on a higher tread is not
  penalised -- the allowance rides up with the stair.  What it does forbid is
  hanging a foot in the air over ground that is nowhere near it, which is what
  v13 was happily doing 150 mm short of the riser.
  """
  xyz = _feet_xyz(env, asset_cfg)
  surf = duck_v8.surface_height(xyz[..., 0], **layout_of(riser, n_steps))
  lift = xyz[..., 2] - (ANKLE_REST_Z + surf)
  # v62: the allowance opens up right in front of the riser.  Measured at 12 mm
  # (v61, 700 iters, fresh seed): success flat at 67 % and swing-foot lift stuck
  # at 13-16 mm against a 12 mm riser -- i.e. it scuffs the toe up the face
  # instead of picking the foot up.  The reason is arithmetic: a foot 30 mm
  # behind the lip is still measured against the LOWER floor, so the 34 mm of
  # ankle height it needs to clear the step is exactly what this term charges
  # for.  Extra allowance only near the edge, so "jog with high knees anywhere"
  # stays unprofitable.
  extra = 0.0
  if edge_extra > 0.0:
    ahead = torch.ceil((xyz[..., 0] - EDGE) / TREAD).clamp(min=0.0) * TREAD
    gap = (EDGE + ahead - xyz[..., 0]).clamp(min=0.0)
    extra = edge_extra * torch.exp(-((gap / edge_sigma) ** 2))
  over = (lift - (allow + extra)).clamp(min=0.0)
  return torch.exp(-((over / soft) ** 2)).mean(dim=1)


def both_on_tread(env, asset_cfg: SceneEntityCfg, riser: float,
                  n_steps: int = TRAIN_N_STEPS,
                  frac: float = 0.5) -> torch.Tensor:
  """True when BOTH ankles sit on a raised tread (surface > frac * riser).

  This -- not root x -- is what "climbed one beat" means, and getting this wrong
  cost the project every version from v14 to v31.  The two ankles are mounted at
  the same x (y = +/-17.5 mm), so a duck with one foot on the tread and one on the
  floor has its root roughly at the riser edge no matter what it does: measured
  v29/v30, one foot planted on tread 1 (x = EDGE + 35..103 mm) still leaves root x
  at EDGE + 5..25 mm, because the trailing leg holds the centre of mass back.
  Scoring root x >= EDGE + 21.5 mm therefore asked for something that only
  happens AFTER the second foot arrives -- but it was also the only gate on
  `trunk_on_tread`, `hold_still` and the success termination, so none of those
  terms ever switched on during the transition they were written to reward.
  """
  xyz = _feet_xyz(env, asset_cfg)
  surf = duck_v8.surface_height(xyz[..., 0], **layout_of(riser, n_steps))
  return surf.min(dim=1).values >= frac * riser


def one_beat_progress(env, asset_cfg: SceneEntityCfg, riser: float,
                      n_steps: int = TRAIN_N_STEPS) -> torch.Tensor:
  """Potential shaping that pays +1 per foot for reaching TREAD 1 and nothing more.

  `duck_v8.foot_climb_progress` pays +1 per foot per tread, so with four treads
  modelled it paid DOUBLE for a single lunge onto tread 2.  Measured on v29/v30:
  the lead ankle landed at EDGE + 92..103 mm -- a 10 cm stride, on a duck whose
  legs are roughly that long -- while the body stayed on the flat, which is why
  the second foot could never follow.  Saturation at tread 1 removes the payoff
  for over-striding: tread 1 and tread 2 are worth the same, so there is nothing
  to gain from reaching past the beat.
  """
  asset = env.scene[asset_cfg.name]
  ids = duck_v8.ankle_indices(env, asset_cfg)
  x = asset.data.body_link_pose_w[:, ids, 0] - env.scene.env_origins[:, None, 0]
  surf = duck_v8.surface_height(x, **layout_of(riser, n_steps))
  pot = (surf / riser).clamp(0.0, float(n_steps)).sum(dim=1)

  if not hasattr(env, "_beat_prev"):
    env._beat_prev = pot.clone()
  fresh = env.episode_length_buf <= 1
  env._beat_prev[fresh] = pot[fresh]
  delta = pot - env._beat_prev
  env._beat_prev = pot.clone()
  return delta


def trail_follow(env, asset_cfg: SceneEntityCfg, riser: float,
                 n_steps: int = TRAIN_N_STEPS,
                 target: float = TRAIL_LIFT_TARGET) -> torch.Tensor:
  """Pay for the SECOND foot coming up, once the first is planted on a tread.

  This is the half-beat the whole project has been stuck on.  Measured on v27/v28
  (6 mm riser, 175 episodes): the duck gets ONE foot onto a tread in 87-89 % of
  episodes and BOTH feet up in 1 %.  It parks with the lead ankle on the tread,
  the trail ankle on the floor and its root 17 mm past the lip, then holds.

  Nothing in the reward made the trail foot move at that moment:
  `foot_climb_progress` pays a single +1 spike when it lands, `both_feet_up` is
  also binary, and every "you are up" term (`trunk_on_tread`, `hold_still`) is
  gated on root x > EDGE + 20 mm, which one planted foot cannot reach.  So the
  plateau was a genuine local optimum with a flat reward surface around it.

  This term is dense and local: gated on a lead foot sitting on a tread, it pays
  continuously for clearance of the other (lower) ankle above the surface under
  it, so the gradient exists at 1 mm of lift, not only at the landing.
  """
  xyz = _feet_xyz(env, asset_cfg)
  surf = duck_v8.surface_height(xyz[..., 0], **layout_of(riser, n_steps))
  lift = xyz[..., 2] - (ANKLE_REST_Z + surf)
  lead_planted = (surf.max(dim=1).values > 0.0).float()

  # Which foot is the trailing one, and is it SWINGING?  Without the swing gate
  # this term was farmed inside one run: measured on v29 (model_7400) the duck
  # parked with its right foot two treads up (x = EDGE + 103 mm, surface 12 mm)
  # and its left ankle hanging 19 mm above the flat 35 mm BEHIND the riser, then
  # sank its trunk from 117 mm to 77 mm and held that pose -- lifting 6.0/step
  # forever for a foot that never went anywhere.  A lifted foot that is not
  # travelling forward is not the second half of a step, it is a pose.
  asset = env.scene[asset_cfg.name]
  ids = duck_v8.ankle_indices(env, asset_cfg)
  vx = asset.data.body_link_lin_vel_w[:, ids, 0]
  trail = lift.argmin(dim=1, keepdim=True)
  trail_lift = lift.gather(1, trail).squeeze(1)
  trail_vx = vx.gather(1, trail).squeeze(1)
  swing = (trail_vx / SWING_VX).clamp(0.0, 1.0)

  # ...and the body has to still be standing.  Measured on v30: with the swing
  # gate but no height gate the duck answered by sinking -- trunk 119 mm -> 79 mm
  # while it dragged the rear ankle forward 1.5 mm per step and collected 5.2 per
  # step, against a 4.0 opportunity cost for abandoning the upright term.  A gait
  # it can only perform while falling over is not the gait wanted.
  trunk_err = _root_z(env, asset) - (STAND_TRUNK_Z + riser)
  upright = torch.exp(-((trunk_err / TRAIL_UPRIGHT_STD) ** 2))
  return lead_planted * (trail_lift / target).clamp(0.0, 1.0) * swing * upright


def lift_at_edge(env, asset_cfg: SceneEntityCfg, riser: float,
                 n_steps: int = TRAIN_N_STEPS,
                 sigma: float = LIFT_AT_EDGE_SIGMA,
                 target: float = LIFT_TARGET) -> torch.Tensor:
  """Pay for picking a foot up -- but only within a few cm of the next riser.

  The stock `foot_clearance` term is the same idea with the "where" removed: it
  charges any foot that is not 15 mm off the ground, anywhere on the map, while
  a velocity command is active.  That is a licence to jog with the knees high,
  which is precisely the behaviour this project is trying to delete.  Removing it
  altogether (v14a) deleted the incentive to lift at all and the duck spent five
  seconds leaning its head against the riser.

  So keep the carrot, move it: `near` is a Gaussian on the distance from the foot
  to the next riser edge ahead of it.  Lifting 30 mm costs ~0.6 from
  `feet_near_surface` and earns 0.06 * 3.0 = 0.2 at 50 mm out (net negative), but
  2.7 at 10 mm out (net strongly positive).  Lifting is now only profitable at
  the stair.
  """
  xyz = _feet_xyz(env, asset_cfg)
  surf = duck_v8.surface_height(xyz[..., 0], **layout_of(riser, n_steps))
  lift = xyz[..., 2] - (ANKLE_REST_Z + surf)

  ahead = torch.ceil((xyz[..., 0] - EDGE) / TREAD).clamp(min=0.0) * TREAD
  edge_ahead = EDGE + ahead
  dist = (edge_ahead - xyz[..., 0]).clamp(min=0.0)
  near = torch.exp(-((dist / sigma) ** 2))
  amount = (lift / target).clamp(0.0, 1.0)
  # ...but only if the BODY is at the riser too.  Without this gate the term was
  # measured paying 2.67 / 3.0 while the duck's root sat 45 mm back (v26, 3 mm
  # riser): it stretched one foot forward until the ankle was 10 mm from the
  # riser and waved it there, because a foot that is far from the edge in the
  # *root* frame is still close to it in the *foot* frame.  That is the same
  # farmable-pose bug as `hold_here` in v11, just on a different axis.  The body
  # has to be within one stride of the riser for a lifted foot to count.
  root_x = _root_x(env, env.scene[asset_cfg.name])
  at_riser = (root_x > (EDGE - LIFT_AT_EDGE_GATE)).float()
  return (near * amount).max(dim=1).values * at_riser


def trunk_on_tread(env, asset_cfg: SceneEntityCfg, riser: float,
                   n_steps: int = TRAIN_N_STEPS,
                   std: float = TRUNK_ON_TREAD_STD) -> torch.Tensor:
  """Per-step: how much of one riser the trunk has actually been raised by.

  Flat-ground stance is 126 mm; tread 1 stance is 138 mm.  A Gaussian on
  (trunk_z - STAND_TRUNK_Z - riser) pays ~1.0 when the body is genuinely up and
  ~0 when it isn't, EVERY STEP, which is what makes carrying the centre of mass
  over the edge worth more than poking a foot at it.

  Deliberately not gated on level: the moment that matters is exactly the one
  where root x has crossed but the body has not risen yet.
  """
  asset = env.scene[asset_cfg.name]
  lv = level_now(env, asset_cfg, riser, n_steps)
  z = _root_z(env, asset)
  # Single beat: one riser.  On a staircase the body has to be high enough for
  # the tread it is actually standing on, otherwise tread 2/3 read as "not up".
  height = riser if n_steps == 1 else lv.clamp(min=1.0) * riser
  err = z - (STAND_TRUNK_Z + height)
  # Gated on being past the edge.  Ungated, the Gaussian paid 4.3 / 5.0 for merely
  # standing tall on the FLAT (this duck's flat stance reads 135 mm against a
  # 138 mm tread stance), which is why v20 and v21 both stopped 18 cm short and
  # refused to walk -- the reward was already collected.
  return (torch.exp(-((err / std) ** 2)) * (lv >= 1.0).float())


def overspeed(env, asset_cfg: SceneEntityCfg, riser: float,
              n_steps: int = TRAIN_N_STEPS,
              limit: float = OVERSPEED_LIMIT) -> torch.Tensor:
  """超过走路速度就罚 —— 平方形式，越冲罚得越狠。

  v68 之前没有任何一项拦住它加速：`track_linear_velocity` 被关成 0，
  `speed_to_target` 只是"跟不住就少给分"，不扣分。逐帧实测 v67 model_500：
  前向速度 500-600 mm/s，是目标 80 mm/s 的 7 倍，两只脚几乎同时越过台阶边缘，
  `lead_only_on_tread` 从头到尾一次都没成立过 —— 它根本没在"迈步"，是在冲。
  冲到 x=307 被弹回 275，再摔倒重来，这就是画面上的"跌跌撞撞漂移上去"。
  """
  asset = env.scene[asset_cfg.name]
  vx = asset.data.root_link_lin_vel_w[:, 0]
  return (vx - limit).clamp(min=0.0) ** 2


def speed_to_target(env, asset_cfg: SceneEntityCfg, riser: float,
                    n_steps: int = TRAIN_N_STEPS,
                    vmax: float = GO_VX,
                    ramp: float = 0.025,
                    std: float = 0.050) -> torch.Tensor:
  """Track a forward speed that fades to zero as the target is reached.

  Replaces `track_linear_velocity`, which commands a constant 0.08 m/s forever and
  therefore fights every "stop here" term in the file.  Measured both ways: at
  2.5 the duck climbs and walks straight off; at 0.8 it stops 18 cm short and
  never reaches the riser.  A constant command cannot express "arrive".

  The desired speed is `vmax * clamp(error / ramp)`, so beyond `ramp` metres out it
  is a normal walk command and inside it the command decays linearly to zero.

  `ramp` is 25 mm, not the 50 mm first tried.  With 50 mm the braking window
  started 15 mm BEFORE the riser (target = EDGE + 35 mm), so the duck was
  commanded to arrive at zero speed at the lip -- it did exactly that and then had
  no momentum to carry its weight over the edge, which is the measured plateau
  (root x = EDGE + 17 mm with one foot planted, 89 % of episodes).  At 25 mm it
  keeps walking speed until the body is 10 mm past the lip -- reachable only with
  a foot planted on the tread -- and only then starts to slow.
  """
  asset = env.scene[asset_cfg.name]
  x = _root_x(env, asset)
  err = (EDGE + 0.5 * TREAD) - x
  # v66 BUG FIX: the lower clamp used to be -1.0, so once the body passed the
  # tread centre the desired speed went NEGATIVE (up to -vmax) and the reward
  # started paying the duck to walk BACKWARDS off the step it had just taken.
  # That is the arithmetic behind "drifts back down / never settles": the only
  # term that ever asked for zero speed was hold_still at weight 0.3 against a
  # 2.0 that asked for reverse.  Clamped at 0, "arrived" now literally means
  # "vx -> 0", which is the behaviour the FSM needs to hand over.
  want = torch.clamp(err / ramp, 0.0, 1.0) * vmax
  vx = asset.data.root_link_lin_vel_w[:, 0]
  return torch.exp(-(((vx - want) / std) ** 2))


def hold_still_on_tread(env, asset_cfg: SceneEntityCfg, riser: float,
                        n_steps: int = TRAIN_N_STEPS,
                        speed_std: float = 0.03) -> torch.Tensor:
  """Pay for standing still *on a tread*.

  Nothing in the stack ever paid for stopping.  `track_linear_velocity` commands
  0.08 m/s every step, so a model that had climbed (trunk 138 mm, measured) walked
  straight off again after 4 frames -- the FSM would never get a settled pose to
  hand back.  A sequence reward cannot make a policy stop; a per-step reward can.

  Gated on both being up (root over the edge) and being TALL (trunk at tread
  stance), so a crouch on the floor does not qualify.
  """
  asset = env.scene[asset_cfg.name]
  lv = level_now(env, asset_cfg, riser, n_steps)
  trunk = _root_z(env, asset)
  up = (lv >= 1.0) & (trunk > (STAND_TRUNK_Z + riser - 0.012))
  vx = asset.data.root_link_lin_vel_w[:, 0]
  still = torch.exp(-((vx / speed_std) ** 2))
  return up.float() * still


def keep_line(env, asset_cfg: SceneEntityCfg, riser: float,
              n_steps: int = TRAIN_N_STEPS,
              std: float = 0.012) -> torch.Tensor:
  """1.0 while the body stays on the tread's centre line (env-local y = 0).

  "It stumbles and DRIFTS up" is a lateral problem, and nothing in 60 versions
  ever measured lateral position: `planar_drift` is -0.25 on speed, and the
  heading terms were switched off to stop the duck from turning.  The stair is a
  straight line; a step-up that lands 3 cm to the side is not a step-up.
  """
  asset = env.scene[asset_cfg.name]
  y = asset.data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]
  # QUADRATIC on purpose.  The first version was a Gaussian with std = 12 mm and
  # it did nothing: the duck was 30-60 mm off centre, i.e. already at
  # exp(-(40/12)^2) = 1e-6 everywhere, so the term carried no gradient at all and
  # only ever told the policy "you are hopeless".  y^2 keeps pulling at any
  # distance.  600 * (0.01 m)^2 = 0.06 per step at 1 cm, 2.2 at 6 cm.
  return -(y ** 2) * 600.0


def _yaw(env, asset) -> torch.Tensor:
  q = asset.data.root_link_quat_w
  qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  return torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def hold_heading(env, asset_cfg: SceneEntityCfg, riser: float,
                 n_steps: int = TRAIN_N_STEPS) -> torch.Tensor:
  """Quadratic penalty on |yaw|: keep the duck pointed at the stairs.

  Measured on the first v66 run: median peak yaw 36 deg during a single beat.  A
  duck that arrives on the tread facing 40 deg off is "climbed" by every
  positional test and still looks like it staggered up -- this is the term that
  says a step is a straight step.  -20 / rad^2: 10 deg = 0.06, 30 deg = 0.55,
  60 deg = 2.2 per step.
  """
  asset = env.scene[asset_cfg.name]
  return -(_yaw(env, asset) ** 2) * 20.0


def no_sway(env, asset_cfg: SceneEntityCfg, riser: float,
            n_steps: int = TRAIN_N_STEPS,
            vy_std: float = 0.030,
            wz_std: float = 0.40) -> torch.Tensor:
  """1.0 while there is no sideways velocity and no yaw rate.

  Both are what "staggering" physically is.  `track_angular_velocity` still runs
  on a zero yaw command, but at weight 1.0 against the 25.0 one-off beat bonus it
  is background noise; here it is stated as a per-step condition, so a duck that
  reaches the tread by skidding sideways pays for the skid on every frame it is
  up there.
  """
  asset = env.scene[asset_cfg.name]
  vy = asset.data.root_link_lin_vel_w[:, 1]
  wz = asset.data.root_link_ang_vel_w[:, 2]
  return torch.exp(-((vy / vy_std) ** 2)) * torch.exp(-((wz / wz_std) ** 2))


def both_airborne(env, asset_cfg: SceneEntityCfg, riser: float,
                  n_steps: int = TRAIN_N_STEPS,
                  floor: float = BOTH_AIRBORNE_FLOOR) -> torch.Tensor:
  """1.0 when neither foot is supporting: a hop, not a step."""
  xyz = _feet_xyz(env, asset_cfg)
  surf = duck_v8.surface_height(xyz[..., 0], **layout_of(riser, n_steps))
  lift = xyz[..., 2] - (ANKLE_REST_Z + surf)
  return (lift.min(dim=1).values > floor).float()


def _contact(env, asset_cfg: SceneEntityCfg, riser: float,
             n_steps: int = TRAIN_N_STEPS,
             floor: float = BOTH_AIRBORNE_FLOOR) -> torch.Tensor:
  """1.0 while at least one ankle is within `floor` of the surface under it.

  Every "you are getting forward / up" term is multiplied by this.  v50 reached
  96.3 % success while spending 26.4 % of its frames airborne (base model: 4.6 %)
  -- it was hopping up the riser, and taxing the hop was not enough because the
  hop is also the FASTEST way to collect the progress rewards (time to success
  0.88 s).  Cutting the payout during the flight phase removes the reason to hop
  instead of just pricing it.
  """
  return 1.0 - both_airborne(env, asset_cfg, riser, n_steps, floor)


def _foot_lift(env, asset_cfg: SceneEntityCfg, riser: float,
               n_steps: int) -> torch.Tensor:
  xyz = _feet_xyz(env, asset_cfg)
  surf = duck_v8.surface_height(xyz[..., 0], **layout_of(riser, n_steps))
  return xyz[..., 2] - (ANKLE_REST_Z + surf)


def single_stance(env, asset_cfg: SceneEntityCfg, riser: float,
                  n_steps: int = TRAIN_N_STEPS,
                  tol: float = STANCE_TOL) -> torch.Tensor:
  """Pay for EXACTLY ONE foot on the ground: the definition of an alternating gait.

  The bottom model walks this way (89.7 % single support).  Nothing about
  stepping onto a 6 mm riser requires leaving that gait -- and the moment the
  reward stopped requiring it, the policy switched to dragging one leg.
  Double support is real (10.3 % on the bottom model) so it keeps partial
  credit; both feet in the air gets nothing.
  """
  lift = _foot_lift(env, asset_cfg, riser, n_steps)
  n_down = (lift < tol).sum(dim=1)
  one = torch.ones_like(n_down, dtype=lift.dtype)
  return torch.where(n_down == 1, one,
                     torch.where(n_down == 2, one * DOUBLE_STANCE_CREDIT,
                                 torch.zeros_like(one)))


def swing_timeout(env, asset_cfg: SceneEntityCfg, riser: float,
                  n_steps: int = TRAIN_N_STEPS,
                  limit: float = SWING_TIMEOUT,
                  tol: float = STANCE_TOL) -> torch.Tensor:
  """1.0 when any single foot has been off the ground longer than `limit`.

  This is the term that makes every "lift your foot" carrot safe to use.  Any
  per-step reward for a raised foot can be farmed by a leg that never comes
  down -- measured on v32, the left ankle spent 82 % of frames 8 mm in the air
  while the right foot climbed to tread 2 alone.  Capping swing DURATION cannot
  be farmed: a foot that stays up is exactly what it charges.
  """
  lift = _foot_lift(env, asset_cfg, riser, n_steps)
  up = lift > tol
  dt = float(getattr(env, "step_dt", 0.02))
  if getattr(env, "_swing_t", None) is None or env._swing_t.shape != lift.shape:
    env._swing_t = torch.zeros_like(lift)
  env._swing_t = torch.where(up, env._swing_t + dt, torch.zeros_like(lift))
  fresh = env.episode_length_buf <= 1
  if bool(fresh.any()):
    env._swing_t = torch.where(fresh[:, None], torch.zeros_like(lift), env._swing_t)
  return (env._swing_t > limit).any(dim=1).float()


def beat_bonus(env, asset_cfg: SceneEntityCfg, riser: float,
               n_steps: int = TRAIN_N_STEPS,
               still_vx: float = 0.0) -> torch.Tensor:
  """1.0 on the frames where the beat has landed.

  Paired with the success termination: without it, ending the episode early is
  strictly worse than never ending it, because the per-step posture reward stops
  but the time-out does not.
  """
  asset = env.scene[asset_cfg.name]
  on_tread = both_on_tread(env, asset_cfg, riser, n_steps)
  # On a staircase, paying for "some tread" pays forever on tread 1 -- the duck
  # stops there and farms 25/step.  Only the last tread counts as a landed beat.
  if n_steps > 1:
    on_tread = on_tread & (level_now(env, asset_cfg, riser, n_steps)
                           >= float(n_steps))
  top = riser if n_steps == 1 else n_steps * riser
  high = _root_z(env, asset) > (STAND_TRUNK_Z + top - 0.008)
  val = (on_tread & high).float()
  if still_vx > 0.0:
    # v68：不站住就不发这笔钱。发的话，模型会"边跑边穿过踏面"顺手收 25 分 —
    # 实测 v67 每个 episode 的 max x 冲到 EDGE+133mm（踏面只有 70mm 深），
    # 画面上就是从台阶上直接跑过去。
    vx = asset.data.root_link_lin_vel_w[:, 0]
    val = val * torch.exp(-((vx / still_vx) ** 2))
  return val


def idle_penalty(env, asset_cfg: SceneEntityCfg, riser: float,
                 n_steps: int = TRAIN_N_STEPS,
                 grace: float = 2.0) -> torch.Tensor:
  """1.0 per step once `grace` seconds have passed without a foot on the tread.

  Without this, standing still was the mathematically optimal policy.  Measured
  on the v38/v39/v40 entry condition (standstill, 15-45 mm out, 3 s):
      per step, standing still scores upright 2.0 + trunk_not_low 4.0
      + single_stance 3.0 + feet_near_surface 0.8 = 9.8
      over a 150-step episode that is ~1470, while actually stepping up pays
      a one-off beat_bonus of 25 AND ENDS THE EPISODE.
  So the policy stood there and timed out.  v34 only ever climbed because it
  was spawned with 0.12 m/s of forward momentum that carried it onto the tread;
  take the momentum away and the reward gradient points at "do nothing".

  This charges 8.0 per step for that behaviour, which flips the comparison: by
  2 s of standing the duck has already lost more than the beat is worth.
  """
  t = env.episode_length_buf.float() * float(getattr(env, "step_dt", 0.02))
  on_tread = both_on_tread(env, asset_cfg, riser, n_steps)
  if n_steps > 1:
    # Parked on tread 1 of a 3-tread stair is still "doing nothing".
    on_tread = on_tread & (level_now(env, asset_cfg, riser, n_steps)
                           >= float(n_steps))
  return ((t > grace) & (~on_tread)).float()


# --- success / termination -------------------------------------------------
def lead_only_on_tread(env, asset_cfg: SceneEntityCfg, riser: float,
                       n_steps: int = TRAIN_N_STEPS,
                       frac: float = 0.5, tol: float = STANCE_TOL
                       ) -> torch.Tensor:
  """第一拍：恰好一只脚踩在台阶上，另一只脚还在下面（地面或摆腿中都算）。

  这就是 v66 缺的那一拍。`both_on_tread` 只问"两脚脚下的地面是不是都抬高了"，
  所以一只脚甩上去、另一只脚跟着惯性飘上去，也能算数 —— 画面上就是"跌跌撞撞
  漂移上去"。这里额外要求：上台的那只脚真的踩着（｜lift｜< 6 mm，不是悬在踏面
  上方飞过去）。

  ⚠️ 不要要求台下那只脚也"踩着"。第一版就是这么写的，结果 rise_done 300 多轮
  恒为 0：底模本来就是交替步，双脚支撑只占 10.3% 的帧，要求连续 12 帧双脚支撑
  等于要求它站在那里不动。而"另一只脚跟上"之前的真实姿态是**单腿站在台阶上、
  另一条腿还在摆**，那只脚本来就该是离地的。
  """
  xyz = _feet_xyz(env, asset_cfg)
  surf = duck_v8.surface_height(xyz[..., 0], **layout_of(riser, n_steps))
  lift = xyz[..., 2] - (ANKLE_REST_Z + surf)
  planted = lift.abs() < tol
  raised = surf >= frac * riser
  on_tread = planted & raised
  return (on_tread.sum(dim=1) == 1) & ((~raised).sum(dim=1) >= 1)


def lead_plant(env, asset_cfg: SceneEntityCfg, riser: float,
               n_steps: int = TRAIN_N_STEPS) -> torch.Tensor:
  """给"第一拍"付钱：一只脚踩上踏面、另一只脚还撑着，且身体已经升到踏面高度。

  这是 v68 之前完全不存在的一段梯度 —— `trail_follow` 被 farm 到关掉以后，
  "一只脚先上去"这件事没有任何奖励，模型只能靠惯性把自己甩上去。

  防刷：付款随时间衰减（单脚站稳 LEAD_HOLD_S 之后给 0）。不衰减的话，鸭子会
  一只脚踩在踏面、另一只脚赖在下面不动，永远收这份钱 —— 和 v32 那个"左腿永远
  悬空"是同一种病。
  """
  lead = lead_only_on_tread(env, asset_cfg, riser, n_steps)
  asset = env.scene[asset_cfg.name]
  up = (_root_z(env, asset) > (STAND_TRUNK_Z + 0.5 * riser - 0.010)).float()
  steps = getattr(env, "_lead_steps", None)
  if steps is None:
    return lead.float() * up
  need = max(1, int(round(LEAD_HOLD_S / env.step_dt)))
  # 站稳之后（steps >= need）付款降到 0；中途每帧线性递减。
  decay = (1.0 - steps.float() / float(need)).clamp(0.0, 1.0)
  return lead.float() * up * decay


def risen_state(env, asset_cfg: SceneEntityCfg, riser: float,
                n_steps: int = TRAIN_N_STEPS, band: bool = False,
                two_beat: bool = False) -> dict:
  """Shared beat-success detector, advanced exactly once per env step.

  Terminations run before rewards in mjlab, and both want the same hold timer,
  so the bookkeeping is keyed on `common_step_counter` -- advancing it twice
  would double dt.  The FSM imports `is_risen` from here instead of re-deriving
  the test, because a second copy of the criterion has already cost this project
  a full day (v10's 99.3 % "success" that was a duck squatting on flat ground).
  """
  key = (int(env.common_step_counter), bool(band), bool(two_beat))
  cached = getattr(env, "_rise_cache", None)
  if cached is not None and cached[0] == key:
    return cached[1]

  asset = env.scene[asset_cfg.name]
  x = _root_x(env, asset)
  # "On the tread" is a POSITION, not a level index.  `level_now` flips on at
  # root x > EDGE + 5 mm, and that is where the duck parks itself: measured max
  # x past the edge on v19 was +6 mm, i.e. it put a foot up and left its centre
  # of mass hanging off the lip.  Scoring that as "up" is the same class of
  # mistake as the ankle-height criterion -- a threshold that opens one millimetre
  # past the thing it is supposed to detect.  SUCCESS_FRAC of the tread depth
  # (0.45 * 70 = 31.5 mm, less 10 mm of tolerance) is a body actually standing on
  # the tread.
  # Feet, not centre of mass.  See `both_on_tread` for the measurements.
  on_tread = both_on_tread(env, asset_cfg, riser, n_steps)
  # `both_on_tread` asks "are both ankles on SOME raised tread" -- correct for a
  # single beat, useless on a staircase, where standing on tread 1 already
  # satisfies it.  Measured on v50 fed a 2-tread 6 mm stair: 93 % "success" was
  # really 51 % reaching tread 2, the other 42 % having stopped on tread 1.  On a
  # multi-tread stair the beat only counts when the body is over the LAST tread.
  if n_steps > 1:
    on_tread = on_tread & (level_now(env, asset_cfg, riser, n_steps)
                           >= float(n_steps))
  trunk = _root_z(env, asset)
  high = trunk > (STAND_TRUNK_Z + n_steps * riser - 0.008)
  settled = on_tread & high
  if SETTLE_NEEDS_SAME_TREAD:
    settled = settled & same_tread(env, asset_cfg, riser, n_steps)
  if band:
    # "Stood on the step" also means "did not walk straight across it".  v66's
    # first run scored 95 % while the duck's median peak x was EDGE + 178 mm --
    # 108 mm PAST the 70 mm tread, out on the landing, facing 36 deg off.  Both
    # feet were above the raised surface the whole way there, so every existing
    # test called that a successful step.  Requiring the body centre to sit
    # within the tread it claims to be standing on (10 %..95 % of its depth) is
    # the difference between "arrived" and "ran over the top and kept going".
    lv = level_now(env, asset_cfg, riser, n_steps)
    back = EDGE + (lv - 1.0) * TREAD
    frac = (x - back) / TREAD
    settled = settled & (lv >= 1.0) & (frac > 0.10) & (frac < 0.95)

  if not hasattr(env, "_rise_steps"):
    env._rise_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
  fresh = env.episode_length_buf <= 1

  if two_beat:
    # 两拍硬约束：先单脚踩上踏面并站稳 LEAD_HOLD_S，才承认"这只脚上去了"；
    # 之后并脚（两脚同一级）才算这一台阶完成。锁存 `_lead_ok` 是必须的 ——
    # 并脚那一帧单脚条件必然失效，不锁存就会把刚做对的动作又判成没做。
    if (not hasattr(env, "_lead_steps")
            or env._lead_steps.shape[0] != env.num_envs):
      env._lead_steps = torch.zeros(env.num_envs, dtype=torch.long,
                                    device=env.device)
      env._lead_ok = torch.zeros(env.num_envs, dtype=torch.bool,
                                 device=env.device)
      env._ever_both = torch.zeros(env.num_envs, dtype=torch.bool,
                                   device=env.device)
    env._lead_steps[fresh] = 0
    env._lead_ok[fresh] = False
    env._ever_both[fresh] = False
    lead = lead_only_on_tread(env, asset_cfg, riser, n_steps)
    # 已经两脚并到踏面上过一次，就不再认第一拍。没有这一句，"两脚一起冲上去、
    # 再从另一头退回来"会补出一个假的单脚相，把整条时序绕过去 —— 实测 v67
    # model_500 在加了单脚门槛之后仍然 96.7%，就是走这条路。
    lead = lead & (~env._ever_both)
    env._lead_steps = torch.where(lead, env._lead_steps + 1,
                                  torch.zeros_like(env._lead_steps))
    need_lead = max(1, int(round(LEAD_HOLD_S / env.step_dt)))
    env._lead_ok = env._lead_ok | (env._lead_steps >= need_lead)
    env._ever_both = env._ever_both | both_on_tread(
        env, asset_cfg, riser, n_steps)
    # 必须真的停下。没有这一条，鸭子会以 10 cm/s 直着穿过 7 cm 深的踏面，
    # 在穿过的那 0.6 s 里凑满"两脚在踏面 + 高度 + band"的连续 25 帧，
    # 判据照样给满分 —— 这就是"漂过去"能拿到 95 % 的原因。
    vx = asset.data.root_link_lin_vel_w[:, 0]
    settled = settled & env._lead_ok & (vx.abs() < TWO_BEAT_STILL_VX)

  env._rise_steps[fresh] = 0
  # Count STEPS, not seconds.  Accumulating 0.02 ten times gives
  # 0.19999999999999998, so `hold_s >= 0.20` was false forever -- eight training
  # runs died on that inequality while the duck was standing correctly on the
  # tread.  Integers have no such opinion.
  env._rise_steps = torch.where(settled, env._rise_steps + 1,
                                torch.zeros_like(env._rise_steps))

  state = {"settled": settled, "steps": env._rise_steps.clone(),
           "hold_s": env._rise_steps.float() * env.step_dt}
  env._rise_cache = (key, state)
  return state


def is_risen(env, asset_cfg: SceneEntityCfg, riser: float,
             n_steps: int = TRAIN_N_STEPS,
             hold_s: float = HOLD_S,
             band: bool = False,
             two_beat: bool = False) -> torch.Tensor:
  st = risen_state(env, asset_cfg, riser, n_steps, band=band,
                   two_beat=two_beat)
  need = max(1, int(round(hold_s / env.step_dt)))
  return st["steps"] >= need


def _rise_done(env, asset_cfg: SceneEntityCfg, riser: float,
               n_steps: int, hold_s: float = HOLD_S,
               band: bool = False, two_beat: bool = False) -> torch.Tensor:
  """Termination wrapper.  Arguments are bound with functools.partial so the
  criterion lives in one place and deployment can call `is_risen` unchanged."""
  return is_risen(env, asset_cfg, riser, n_steps, hold_s=hold_s, band=band,
                  two_beat=two_beat)


# --- reward wiring ---------------------------------------------------------
def apply_climb_rise(env, riser: float = 0.012,
                     n_steps: int = TRAIN_N_STEPS,
                     spawn_x: tuple[float, float] = SPAWN_X,
                     terrain: str = "stair",
                     clean: bool = False,
                     hold_s: float = HOLD_S,
                     two_beat: bool = False) -> None:
  if terrain == "podium":
    duck_v8.apply_podium(env, n_steps=n_steps, riser=riser, drop=duck_v8.DROP)
  else:
    stair_cfg.apply_stair(env, play=False, n_steps=n_steps, riser=riser,
                          num_rows=1)

  foot_cfg = SceneEntityCfg("robot", body_names=FOOT_BODIES)

  # --- head: clamped, not rewarded.  See HEAD_EXCURSION.
  act = env.actions["joint_pos"]
  clip = dict(act.clip) if isinstance(act.clip, dict) else {}
  for _n, _slack in HEAD_EXCURSION.items():
    clip[_n] = (HEAD_REST[_n] - _slack, HEAD_REST[_n] + _slack)
  act.clip = clip

  # --- kill the stock terms that pay for jogging, hopping and picking feet up.
  # `forward_progress` is 5.0 in the running task: clamp(vx,0,1.2)/1.2, i.e. raw
  # top speed, unsaturated at walking pace.  `foot_clearance` is -2.0 against
  # target_height 15 mm, which charges a foot that is NOT 15 mm off the ground --
  # i.e. it pays for picking feet up.  `air_time` pays for staying off the
  # ground, which together with `foot_clearance` is a hopping incentive.
  # `head_pose_bias` 3.0 is the term suspected of tilting the head back.
  for name in ("forward_progress", "foot_clearance", "foot_swing_height",
               "heading_hold", "air_time", "head_pose_tracking",
               "head_pose_bias", "body_pose_tracking"):
    if name in env.rewards:
      env.rewards[name].weight = 0.0

  # --- objective
  # `height_progress` is potential-based, so a whole riser is worth ~0.04 once.
  # It is restored (v14 had it at 0) as a discovery signal, not as the driver:
  # `trunk_on_tread` pays every step the body is actually up.
  env.rewards["height_progress"].weight = HEIGHT_PROGRESS_WEIGHT
  env.rewards["height_progress"].params["ceiling"] = 0.25
  env.rewards["trunk_on_tread"] = RewardTermCfg(
      func=trunk_on_tread, weight=TRUNK_ON_TREAD_WEIGHT,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  env.rewards["beat_bonus"] = RewardTermCfg(
      func=beat_bonus, weight=BEAT_BONUS_WEIGHT,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps,
              "still_vx": (TWO_BEAT_STILL_VX if two_beat else 0.0)},
  )
  env.rewards["hold_still_on_tread"] = RewardTermCfg(
      func=hold_still_on_tread, weight=HOLD_STILL_WEIGHT,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  if clean:
    # v66 "clean step": the beat is only half the job, arriving straight and
    # still is the other half.  Weights are set so that the steady-state income
    # of a clean stand on the tread (hold 3.0 + line 2.5 + sway 2.5 + upright 2.0
    # + trunk 2.0 + single_stance 3.0) clearly beats a diagonal skid onto the
    # tread, which forfeits line and sway.
    env.rewards["hold_still_on_tread"].weight = 3.0
    env.rewards["keep_line"] = RewardTermCfg(
        func=keep_line, weight=1.0,
        params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
    )
    env.rewards["no_sway"] = RewardTermCfg(
        func=no_sway, weight=2.5,
        params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps,
                "vy_std": 0.060, "wz_std": 0.80},
    )
    env.rewards["hold_heading"] = RewardTermCfg(
        func=hold_heading, weight=1.0,
        params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
    )
    env.rewards["planar_drift"].weight = -1.0
  # Pull to the middle of the tread.  At sigma 50 mm "somewhere on the tread, or
  # past it, or out on the landing" all scored ~0.8, so the duck had no reason to
  # park; the FSM then had to hand over from wherever it happened to stop.  The
  # clean-step mode uses 20 mm, i.e. a step that ends where it was aimed.
  env.rewards["advance_one"] = RewardTermCfg(
      func=advance_one, weight=ADVANCE_WEIGHT,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps,
              "sigma": 0.020 if clean else ADVANCE_SIGMA},
  )
  # v33: `both_feet_up` (5.0) rewarded "two feet on the tread at the same time",
  # which is the OPPOSITE of the alternating gait the bottom model already has.
  # Kept registered at 0 so the switch stays visible; beat_bonus/both_on_tread
  # measure success on their own and never depended on it.
  env.rewards["both_feet_up"] = RewardTermCfg(
      func=both_feet_up, weight=0.0,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  env.rewards["trunk_not_low"] = RewardTermCfg(
      func=trunk_not_low, weight=TRUNK_WEIGHT,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  env.rewards["head_slop"] = RewardTermCfg(
      func=head_straight, weight=-HEAD_SLOP_WEIGHT,
      params={"asset_cfg": foot_cfg},
  )
  # v57: the allowance rides up with the riser.  At a fixed 18 mm a 12 mm step
  # is unreachable BY CONSTRUCTION: the swing foot has to clear the riser while
  # it is still measured against the LOWER floor, so the height it needs (12 mm
  # plus clearance) is exactly what this term charges for.  Measured: 12 mm from
  # the clean base plateaus at 53.5 % with max trunk 133 mm -- it gets up by
  # hopping, not by stepping.
  env.rewards["feet_near_surface"] = RewardTermCfg(
      func=feet_near_surface, weight=0.8,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps,
              "allow": riser + 0.008, "edge_extra": 0.015},
  )
  # v33: `trail_follow` is the term v32 farmed.  It paid for "the lower foot is
  # raised and moving forward while the body is upright" -- and a leg that never
  # lands satisfies that description forever (measured: 82 % of frames).  Kept
  # at 0; `single_stance` + `swing_timeout` below are the farm-proof version.
  env.rewards["trail_follow"] = RewardTermCfg(
      func=trail_follow, weight=0.0,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  env.rewards["single_stance"] = RewardTermCfg(
      func=single_stance, weight=SINGLE_STANCE_WEIGHT,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  # v68: 第一拍的正梯度。不加这个，"一只脚先踩上踏面"没有任何 denser signal，
  # 成功判据再严也只是把错误动作判成失败，学不会正确动作。
  env.rewards["lead_plant"] = RewardTermCfg(
      func=lead_plant, weight=(LEAD_PLANT_WEIGHT if two_beat else 0.0),
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  env.rewards["swing_timeout"] = RewardTermCfg(
      func=swing_timeout, weight=-SWING_TIMEOUT_WEIGHT,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  # v41: the term that stops "stand still and collect posture reward" from being
  # the winning move (see idle_penalty's docstring for the arithmetic).
  env.rewards["idle_penalty"] = RewardTermCfg(
      func=idle_penalty, weight=-8.0,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps,
              "grace": 1.5},
  )
  # v37: raised 1.5 -> 3.0 (and the gate widened, see LIFT_AT_EDGE_GATE) and
  # `feet_near_surface` halved 1.5 -> 0.8, so that lifting a foot at the riser
  # from a standstill is clearly worth more than keeping both feet planted.
  env.rewards["lift_at_edge"] = RewardTermCfg(
      func=lift_at_edge, weight=3.0,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps,
              "target": riser + 0.020, "sigma": 0.022},
  )
  # v46: -6.0.  Measured on v43 (runs/_dbg10.py): still 16.5 % of frames with
  # BOTH feet off the ground, i.e. the duck hops onto the tread.  -3.0 was not
  # enough of a deterrent against a one-off 25.0 beat bonus.
  env.rewards["both_airborne"] = RewardTermCfg(
      func=both_airborne, weight=-6.0,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  for stale in ("stand_still_on_tread1", "hold_here", "foot_climb_progress"):
    env.rewards.pop(stale, None)
  env.rewards["foot_climb_progress"] = RewardTermCfg(
      func=one_beat_progress, weight=FOOT_CLIMB_WEIGHT,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  # constant-command tracking is disabled: `speed_to_target` below replaces it
  env.rewards["track_linear_velocity"].weight = 0.0
  # v40: KEEP the speed signal, shrink the brake.  The bottom model is a
  # velocity-tracking policy -- it does not walk without a commanded speed.
  # Turning this off entirely (v39) left it with no speed signal at all and it
  # collapsed to 4.6 %.  But with the 25 mm ramp it commanded ZERO inside the
  # window the FSM starts in.  Ramp 5 mm = "keep walking" with just enough
  # damping at the very edge, no dead stop.
  env.rewards["speed_to_target"] = RewardTermCfg(
      func=speed_to_target, weight=SPEED_TO_TARGET_WEIGHT,
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps,
              "ramp": 0.005},
  )
  # v68: 不许冲。only in two_beat，否则会改动老 run 的口径。
  env.rewards["overspeed"] = RewardTermCfg(
      func=overspeed, weight=(-OVERSPEED_WEIGHT if two_beat else 0.0),
      params={"asset_cfg": foot_cfg, "riser": riser, "n_steps": n_steps},
  )
  env.rewards["planar_drift"].weight = -0.25

  # The running task ramps `action_rate_l2` from -0.1 to -1.0 and reintroduces
  # standing envs at 2 %.  A -1.0 action rate on a 14-joint 50 Hz policy makes
  # every motion that smooth, which is the opposite of "lift a foot onto a
  # 12 mm riser".  Both are pinned here instead.
  for stale in ("action_rate_weight", "standing_envs"):
    env.curriculum.pop(stale, None)

  # --- posture
  env.rewards["upright"].weight = UPRIGHT_WEIGHT
  env.rewards["upright"].params["std"] = UPRIGHT_STD

  # --- command: a slow creep.  Not zero, because a zero command plus tracking
  # would actively charge for the forward motion the beat needs.
  cmd = env.commands["twist"]
  cmd.ranges.lin_vel_x = (GO_VX, GO_VX)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 0.0
  cmd.rel_heading_envs = 0.0
  cmd.rel_turn_in_place_envs = 0.0
  cmd.resampling_time_range = (6.0, 12.0)

  # --- spawn: at the riser, with the momentum a walk hand-off would bring
  pose = env.events["reset_base"].params["pose_range"]
  pose["x"] = spawn_x
  pose["y"] = (-0.04, 0.04)
  pose["z"] = (0.108, 0.120)
  pose["yaw"] = (0.0, 0.0)
  pose["pitch"] = (-0.08, 0.08)
  env.events["reset_base"].params["velocity_range"] = {
      # v38 set these to zero ("the FSM hands over stopped").  Measured: from a
      # true standstill the policy never steps at all -- but that was the reward
      # geometry (see idle_penalty), not the physics.  v41 keeps a small hand-off
      # residual, which is also what a real brake-to-stop leaves behind, and lets
      # idle_penalty supply the pressure to move.
      "x": (0.00, 0.05),
      "y": (0.0, 0.0),
      "z": (0.0, 0.0),
      "roll": (0.0, 0.0),
      "pitch": (0.0, 0.0),
      "yaw": (0.0, 0.0),
  }
  env.events["reset_robot_joints"].params["position_range"] = (-0.10, 0.10)
  env.events["reset_robot_joints"].params["velocity_range"] = (-0.5, 0.5)

  # --- end the episode the moment the beat lands: 3072 envs x one beat is a
  # far denser stream of "step up" samples than 4 risers inside one 8 s rollout.
  for stale in ("stopped_on_tread", "reached_top", "rise_done"):
    env.terminations.pop(stale, None)
  env.terminations["rise_done"] = TerminationTermCfg(
      func=partial(_rise_done, asset_cfg=foot_cfg, riser=riser,
                   n_steps=n_steps, hold_s=hold_s, band=clean,
                   two_beat=two_beat))
  # v42: 4 s.  v41's 3 s was calibrated against "2.3-2.9 s end to end", but that
  # was measured while the skill still owned the approach.  From the FSM entry
  # point the median successful beat takes 1.16 s and a third of the failures
  # were still mid-step when the clock ran out.
  # v63: one tread is ~1.5 s of walking, so a 3-tread staircase cannot be climbed
  # inside a 5 s episode by construction (measured: 0 rise_done at n_steps=3
  # simply because the clock, not the policy, ended the episode).
  env.episode_length_s = 5.0 + 2.0 * max(0, n_steps - 1)
