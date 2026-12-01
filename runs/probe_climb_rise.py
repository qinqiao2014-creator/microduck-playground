"""Measure the one-beat step-up: success rate, and *how far from the riser the
duck first picks a foot up*.

That second number is the whole reason this file exists.  "It lifts its feet far
away from the stairs" is easy to see and easy to argue about; a histogram of
`first lift x - EDGE` is neither.  Negative = it lifted before reaching the
riser.  A good policy lifts at roughly -20 mm (the foot has to clear the front
face before it moves forward).

  python runs/probe_climb_rise.py --checkpoint <run>/model_xxxx.pt
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

import duck_v8
import skill_climb_rise as sk

TASK = "Mjlab-Running-Flat-MicroDuck"
LIFT_TAG = 0.020  # m, "the foot has left the ground"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--riser", type=float, default=0.012)
  ap.add_argument("--n-steps", type=int, default=sk.TRAIN_N_STEPS)
  ap.add_argument("--terrain", default="stair", choices=("stair", "podium"))
  ap.add_argument("--envs", type=int, default=32)
  ap.add_argument("--seconds", type=float, default=40.0)
  ap.add_argument("--out", default="")
  # Where the duck is put down.  Default = the training distribution; override to
  # ask "would this policy work from where the WALK model actually hands off?".
  ap.add_argument("--spawn-lo", type=float, default=None,
                  help="env-local x (m), same meaning as in train_climb_rise")
  ap.add_argument("--spawn-hi", type=float, default=None,
                  help="env-local x (m), same meaning as in train_climb_rise")
  ap.add_argument("--vx0", type=float, default=None,
                  help="forward launch speed, m/s (0 = from rest)")
  ap.add_argument("--episode-s", type=float, default=5.0)
  ap.add_argument("--two-beat", action="store_true",
                  help="v68: 判据要求先单脚站稳再并脚")
  ap.add_argument("--clean", action="store_true",
                  help="match the v66 training criterion: the beat only counts "
                       "after the duck has SETTLED for --hold-s seconds")
  ap.add_argument("--hold-s", type=float, default=0.5)
  args = ap.parse_args()

  configure_torch_backends()
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = args.envs
  cfg.seed = 0
  sk.apply_climb_rise(cfg, riser=args.riser, n_steps=args.n_steps,
                      terrain=args.terrain, clean=args.clean,
                      hold_s=args.hold_s if args.clean else sk.HOLD_S,
                      two_beat=args.two_beat)
  if args.spawn_lo is not None and args.spawn_hi is not None:
    pose = cfg.events["reset_base"].params["pose_range"]
    # Absolute env-local x, exactly like train_climb_rise.  This used to take
    # "distance behind EDGE in mm" and subtract it here, while the trainer took
    # absolute x -- so every probe that passed a training-style spawn silently
    # measured a duck standing on the lip (start_gap -0.1 mm) and reported ~97 %
    # success for a policy that had not moved.  One convention, or the numbers
    # are decoration.
    pose["x"] = (min(args.spawn_lo, args.spawn_hi),
                 max(args.spawn_lo, args.spawn_hi))
  if args.vx0 is not None:
    cfg.events["reset_base"].params["velocity_range"]["x"] = (args.vx0, args.vx0)
  cmd = cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (sk.GO_VX, sk.GO_VX)
  cmd.rel_standing_envs = 0.0
  cmd.resampling_time_range = (1e6, 1e6)
  cfg.episode_length_s = args.episode_s

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(TASK)(env, asdict_cfg(agent_cfg), device="cuda:0")
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True,
              map_location="cuda:0")
  pol = runner.get_inference_policy(device="cuda:0")

  obs, _ = env.reset()
  u = env.unwrapped
  rob = u.scene["robot"]
  fc = sk.SceneEntityCfg("robot", body_names=sk.FOOT_BODIES)
  layout = sk.layout_of(args.riser, args.n_steps)
  n = args.envs
  dev = "cuda:0"

  # per-episode accumulators
  ep_start_x = torch.full((n,), float("nan"), device=dev)
  ep_first_lift = torch.full((n,), float("nan"), device=dev)
  ep_max_lift = torch.zeros(n, device=dev)
  ep_t = torch.zeros(n, device=dev)
  ep_max_lv = torch.zeros(n, device=dev)
  ep_max_x = torch.zeros(n, device=dev)
  ep_max_trunk = torch.zeros(n, device=dev)
  ep_hold_max = torch.zeros(n, device=dev)
  ep_hold = torch.zeros(n, device=dev)
  # "body actually got onto the tread at some point", independent of whether it
  # then held still.  This is the number that separates "cannot climb" from
  # "climbs but does not stop", which the single `success` column conflated.
  ep_ever_up = torch.zeros(n, dtype=torch.bool, device=dev)
  # "both feet are standing on a tread" -- the physical definition of having
  # climbed one beat, independent of where the body centre happens to be.
  ep_ever_both = torch.zeros(n, dtype=torch.bool, device=dev)
  # v66 quality gauges: "went up" is not the same as "went up straight".
  ep_max_ay = torch.zeros(n, device=dev)      # max |lateral offset|, mm
  ep_max_yaw = torch.zeros(n, device=dev)     # max |yaw|, deg

  need_hold = args.hold_s if args.clean else sk.HOLD_S
  done_rows: list[dict] = []
  prev_buf = u.episode_length_buf.clone()
  iters = int(args.seconds / u.step_dt) + 2

  for _ in range(iters):
    # read the state BEFORE the step: after a step that terminates, the env has
    # already been reset and the numbers belong to the next episode.
    x = sk._root_x(u, rob)
    xyz = sk._feet_xyz(u, fc)
    surf = duck_v8.surface_height(xyz[..., 0], **layout)
    lift = xyz[..., 2] - (sk.ANKLE_REST_Z + surf)
    min_lift = lift.min(dim=1).values
    gap = x - sk.EDGE
    lv = sk.level_now(u, fc, args.riser, args.n_steps)
    risen = sk.is_risen(u, fc, args.riser, args.n_steps,
                        hold_s=args.hold_s if args.clean else sk.HOLD_S,
                        two_beat=args.two_beat)

    fresh = torch.isnan(ep_start_x)
    ep_start_x = torch.where(fresh, gap, ep_start_x)
    first = torch.isnan(ep_first_lift) & (min_lift > LIFT_TAG)
    ep_first_lift = torch.where(first, gap, ep_first_lift)
    ep_max_lift = torch.maximum(ep_max_lift, min_lift)
    ep_t = torch.where(fresh, torch.zeros_like(ep_t), ep_t + u.step_dt)
    ep_max_lv = torch.maximum(ep_max_lv, lv)
    ep_max_x = torch.maximum(ep_max_x, gap)
    ep_max_trunk = torch.maximum(ep_max_trunk, sk._root_z(u, rob))
    hold = sk.risen_state(u, fc, args.riser, args.n_steps)["hold_s"]
    ep_hold = torch.where(fresh, torch.zeros_like(ep_hold), hold)
    ep_hold_max = torch.maximum(ep_hold_max, ep_hold)
    up_now = (sk.both_on_tread(u, fc, args.riser, args.n_steps)
              & (sk._root_z(u, rob) > (sk.STAND_TRUNK_Z + args.riser - 0.008)))
    # v63: on a staircase "both feet on SOME tread" is satisfied by tread 1, so
    # 4-tread runs reported 76.8 % while only 63 % ever reached tread 4.  Same
    # criterion as the skill's own `risen_state`: the body has to be over the
    # LAST tread.
    if args.n_steps > 1:
      up_now = up_now & (lv >= float(args.n_steps))
    ay = (rob.data.root_link_pos_w[:, 1] - u.scene.env_origins[:, 1]).abs()
    q = rob.data.root_link_quat_w
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw_deg = torch.rad2deg(torch.atan2(2 * (qw * qz + qx * qy),
                                        1 - 2 * (qy * qy + qz * qz))).abs()
    ep_max_ay = torch.where(fresh, torch.zeros_like(ep_max_ay),
                            torch.maximum(ep_max_ay, ay * 1000))
    ep_max_yaw = torch.where(fresh, torch.zeros_like(ep_max_yaw),
                             torch.maximum(ep_max_yaw, yaw_deg))
    ep_ever_up = torch.where(fresh, torch.zeros_like(ep_ever_up), ep_ever_up | up_now)
    both_now = surf.min(dim=1).values > 0.0
    ep_ever_both = torch.where(fresh, torch.zeros_like(ep_ever_both),
                               ep_ever_both | both_now)

    with torch.no_grad():
      a = pol(obs)
    obs, _, _, extras = env.step(a)

    newly = u.episode_length_buf < prev_buf
    prev_buf = u.episode_length_buf.clone()
    for i in torch.nonzero(newly).flatten().tolist():
      fl = float(ep_first_lift[i])
      done_rows.append({
          "start_gap_mm": round(float(ep_start_x[i]) * 1000, 1),
          "first_lift_gap_mm": round(fl * 1000, 1) if fl == fl else None,
          "max_lift_mm": round(float(ep_max_lift[i]) * 1000, 1),
          "max_x_mm": round(float(ep_max_x[i]) * 1000, 1),
          "max_trunk_mm": round(float(ep_max_trunk[i]) * 1000, 1),
          "hold_max_s": round(float(ep_hold_max[i]), 2),
          "ever_up": bool(ep_ever_up[i]),
        "ever_both": bool(ep_ever_both[i]),
          "ever_both": bool(ep_ever_both[i]),
          "level": int(ep_max_lv[i]),
          # The env TERMINATES the moment the beat lands, so `is_risen` (which
          # wants HOLD_S of settled frames) is already false again by the time it
          # can be read: the termination fires at the very frame that would make
          # it true, resets the counter, and the probe reports 0 % forever.  The
          # truthful success flag is "both feet got onto the tread with the body
          # at tread height", which is exactly what the termination tests.
          "success": bool(ep_ever_up[i]),
          "t_s": round(float(ep_t[i]), 2),
          "max_absy_mm": round(float(ep_max_ay[i]), 1),
          "max_yaw_deg": round(float(ep_max_yaw[i]), 1),
          # "settled" is the honest success flag under --clean: the duck held a
          # proper stance on the tread for the required time instead of merely
          # touching it on the way through.
          "settled": bool(float(ep_hold_max[i]) >= need_hold * 0.9),
      })
      ep_max_ay[i] = 0.0
      ep_max_yaw[i] = 0.0
      ep_start_x[i] = float("nan")
      ep_first_lift[i] = float("nan")
      ep_max_lift[i] = 0.0
      ep_t[i] = 0.0
      ep_max_lv[i] = 0.0
      ep_max_x[i] = 0.0
      ep_max_trunk[i] = 0.0
      ep_hold_max[i] = 0.0
      ep_hold[i] = 0.0
      ep_ever_up[i] = False
      ep_ever_both[i] = False

  # close out episodes still in flight
  for i in range(n):
    fl = float(ep_first_lift[i])
    done_rows.append({
        "start_gap_mm": round(float(ep_start_x[i]) * 1000, 1),
        "first_lift_gap_mm": round(fl * 1000, 1) if fl == fl else None,
        "max_lift_mm": round(float(ep_max_lift[i]) * 1000, 1),
        "max_x_mm": round(float(ep_max_x[i]) * 1000, 1),
        "max_trunk_mm": round(float(ep_max_trunk[i]) * 1000, 1),
        "hold_max_s": round(float(ep_hold_max[i]), 2),
        "ever_up": bool(ep_ever_up[i]),
        "ever_both": bool(ep_ever_both[i]),
        "level": int(ep_max_lv[i]),
        "success": bool(ep_ever_up[i]),
        "t_s": round(float(ep_t[i]), 2),
    })

  ok = [r for r in done_rows if r["success"]]
  lifts = [r["first_lift_gap_mm"] for r in done_rows
           if r["first_lift_gap_mm"] is not None]
  print(f"\n=== {args.terrain} riser={args.riser*1000:.0f}mm "
        f"n_steps={args.n_steps} envs={n} episodes={len(done_rows)} ===")
  print(f"  success           : {len(ok)}/{len(done_rows)} "
        f"= {len(ok)/max(1,len(done_rows)):.1%}")
  if ok:
    print(f"  time to success   : median {statistics.median(r['t_s'] for r in ok):.2f} s")
  if lifts:
    lifts_s = sorted(lifts)
    print(f"  first lift gap    : median {statistics.median(lifts_s):+.0f} mm "
          f"(min {lifts_s[0]:+.0f}, max {lifts_s[-1]:+.0f})")
    bad = sum(1 for v in lifts if v < -0.060)
    print(f"  lifted >60mm out  : {bad}/{len(lifts)} = {bad/len(lifts):.0%}"
          "   <- should be ~0")
  ever = sum(1 for r in done_rows if r["ever_up"])
  print(f"  body got on tread : {ever}/{len(done_rows)} = "
        f"{ever/max(1,len(done_rows)):.1%}   <- climbed at all, held or not")
  both = sum(1 for r in done_rows if r["ever_both"])
  print(f"  both feet on stair: {both}/{len(done_rows)} = "
        f"{both/max(1,len(done_rows)):.1%}   <- the real 'climbed one beat'")
  print(f"  max level reached : {sorted({r['level'] for r in done_rows})}")
  print(f"  max x past EDGE   : median {statistics.median(r['max_x_mm'] for r in done_rows):+.0f} mm"
        "   (tread centre is +35)")
  print(f"  max trunk height  : median {statistics.median(r['max_trunk_mm'] for r in done_rows):.0f} mm"
        "   (measured: 112 + riser)")
  print(f"  longest level-hold: median {statistics.median(r['hold_max_s'] for r in done_rows):.2f} s"
        f"   (needs {sk.HOLD_S:.2f} to count)")
  print(f"  lift height median: {statistics.median(r['max_lift_mm'] for r in done_rows):.0f} mm")

  if args.out:
    with open(args.out, "w", encoding="utf-8") as f:
      json.dump(done_rows, f, indent=2)
    print(f"  -> {args.out}")


def asdict_cfg(agent_cfg):
  from dataclasses import asdict
  return asdict(agent_cfg)


if __name__ == "__main__":
  main()
