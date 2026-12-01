"""Train the two-beat consolidated stair climb on top of the official ladder env.

What is borrowed from the official recipe (the *method*, not its checkpoints):

* dense potential-based rewards -- pay for getting closer to the landing point,
  never for arriving (``upward_progress`` / ``foot_target_progress``);
* lower-foot-only credit assignment -- only the foot that is actually below
  may swing, which is exactly "one foot steps up while the other supports";
* a multiplicative stance composite (support x upright x tracking) so that
  standing still cannot farm the return.

What is changed to match our own spec:

* ``alternating=False``: both tread columns sit at the same height, so both
  feet can stand on ONE tread (the consolidated / close-up step);
* floor spawns: the skill under test is getting UP the first riser from the
  flat, not continuing an already-started climb;
* the rise per tread is fixed (no geometry curriculum during a single run).

usage:
  python runs/train_stairs_twobeat.py --riser-mm 29 --angle-deg 30 \
      --tread-mm 60 --iters 400 --envs 2048 --run-name s01
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch  # noqa: F401  (imported early: warp needs it before mjlab)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--riser-mm", type=float, default=29.0)
  ap.add_argument("--angle-deg", type=float, default=30.0)
  ap.add_argument("--tread-mm", type=float, default=60.0)
  ap.add_argument("--num-treads", type=int, default=12)
  ap.add_argument("--envs", type=int, default=2048)
  ap.add_argument("--iters", type=int, default=400)
  ap.add_argument("--seed", type=int, default=1)
  ap.add_argument("--run-name", default="s01")
  ap.add_argument("--source", default=None,
                  help="optional warm-start checkpoint (.pt)")
  ap.add_argument("--lr", type=float, default=1e-3)
  ap.add_argument("--episode-s", type=float, default=8.0)
  ap.add_argument("--floor-prob", type=float, default=1.0)
  ap.add_argument("--skill", choices=("climb", "single_step", "step_v2",
                                      "stage_trail", "stage_lead"),
                  default="step_v2",
                  help="climb = continuous ascent (official recipe); "
                       "single_step = v1 consolidated two-beat step "
                       "(runs/skill_single_step.py); step_v2 = rebuilt "
                       "gradient-first version (runs/skill_step_v2.py)")
  ap.add_argument("--hold-s", type=float, default=0.30)
  ap.add_argument("--stride-max-s", type=float, default=1.60)
  ap.add_argument("--swing-spawn-prob", type=float, default=0.0,
                  help="fraction of ON-LADDER spawns placed mid-second-beat: "
                       "the support foot on the upper tread and the other foot "
                       "part-way along its arc onto that same tread. Completing "
                       "the arc IS the target state of pair_align, so this is "
                       "the reverse curriculum that gives 'both feet on one "
                       "tread' a value before the policy can reach it.")
  ap.add_argument("--stance-spawn", action="store_true",
                  help="stage_trail: start from the official settled stance "
                       "(one foot on tread 0, one on the floor, body already "
                       "at stair height) instead of the hand-written "
                       "first-beat pose.")
  ap.add_argument("--goal-prob", type=float, default=0.0,
                  help="stage_trail: share of episodes spawned in the END "
                       "state (both feet on tread 0), so the critic sees "
                       "the goal it is supposed to prefer.")
  ap.add_argument("--first-beat-prob", type=float, default=0.0,
                  help="share of the FLOOR spawns that start with the lead "
                       "foot already standing on tread 0 (reverse curriculum "
                       "for the first beat). 0 = off.")
  ap.add_argument("--max-start-tread", type=int, default=8,
                  help="cap on the stance-spawn tread index")
  ap.add_argument("--floor-gap", type=float, default=0.08,
                  help="distance (m) between the floor spawn and the first "
                       "riser; the duck has to walk this before stepping")
  args = ap.parse_args()

  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.utils.torch import configure_torch_backends

  import mjlab_microduck.tasks  # noqa: F401
  from mjlab_microduck.robot.ladder import StairLadderGeometry
  from mjlab_microduck.tasks import MicroduckOnPolicyRunner
  from mjlab_microduck.tasks.microduck_ladder_env_cfg import (
      MicroduckLadderRlCfg, make_microduck_ladder_env_cfg)

  configure_torch_backends()
  # Warp/MuJoCo are happiest on one thread per process here.
  torch.set_num_threads(1)

  riser = args.riser_mm / 1000.0
  geometry = StairLadderGeometry(
      num_treads=args.num_treads,
      alternating=False,          # both columns level: two feet per tread
      tread_depth_m=args.tread_mm / 1000.0,
  )

  # --- geometry self-consistency -------------------------------------------
  # A tread's nose sits at ``u = (top - base)/tan(angle)`` and its slab runs
  # BACK from the nose by ``tread_depth``.  Consecutive noses are therefore
  # ``run = riser/tan(angle)`` apart.  If run < tread_depth the slabs overlap:
  # the tread above pokes down into the top of the tread below, and "stand on
  # tread 0" becomes "stand inside the staircase".  s01-s15 all ran at
  # 29mm/30deg/60mm, i.e. run = 50.2mm against a 60mm tread: 9.8mm of
  # interpenetration.  A real staircase has run == tread_depth exactly.
  run_m = riser / math.tan(math.radians(args.angle_deg))
  if run_m < geometry.tread_depth_m - 1e-6:
    safe_deg = math.degrees(math.atan(riser / geometry.tread_depth_m)) - 0.4
    print(f"[stairs] !! GEOMETRY OVERLAP: angle {args.angle_deg} deg -> "
          f"run {run_m*1e3:.2f} mm < tread {args.tread_mm:.0f} mm "
          f"(overlap {(geometry.tread_depth_m-run_m)*1e3:.2f} mm). "
          f"Clamping angle to {safe_deg:.2f} deg.", flush=True)
    args.angle_deg = safe_deg
    run_m = riser / math.tan(math.radians(args.angle_deg))
  print(f"[stairs] geometry: riser {args.riser_mm:.1f} mm, tread "
        f"{args.tread_mm:.0f} mm, angle {args.angle_deg:.2f} deg -> run "
        f"{run_m*1e3:.2f} mm, gap {(run_m-geometry.tread_depth_m)*1e3:+.2f} mm",
        flush=True)
  # Fixed difficulty for a single run; the riser/angle curriculum is expressed
  # by running several of these in sequence, not by mixing them mid-run.
  levels = ({"riser": (riser, riser), "angle": (args.angle_deg, args.angle_deg)},)

  cfg = make_microduck_ladder_env_cfg(
      play=False,
      geometry=geometry,
      level_table=levels,
      episode_length_s=args.episode_s,
  )
  cfg.seed = args.seed
  cfg.scene.num_envs = args.envs
  spawn = cfg.events["reset_stair_ladder"].params
  spawn["floor_spawn_prob"] = args.floor_prob
  spawn["fixed_level"] = 0
  spawn["level_mix_prob"] = 0.0
  for key in ("landing_spawn_prob", "landing_approach_prob", "top_spawn_prob"):
    if key in spawn:
      spawn[key] = 0.0
  if "swing_spawn_prob" in spawn:
    spawn["swing_spawn_prob"] = args.swing_spawn_prob
  if "max_start_tread" in spawn:
    spawn["max_start_tread"] = args.max_start_tread

  if args.skill == "single_step":
    import skill_single_step
    skill_single_step.apply(cfg, riser=riser, hold_s=args.hold_s,
                            stride_max_s=args.stride_max_s,
                            floor_gap_m=args.floor_gap)
  elif args.skill in ("stage_trail", "stage_lead"):
    import skill_stage
    stage = "trail" if args.skill == "stage_trail" else "lead"
    # Each stage owns its start state.  Both start on the floor: "lead" right in
    # front of the riser, "trail" additionally lifts the lead foot onto tread 0
    # (spawn_first_beat at 100%), because the trail stage *is* "the first beat
    # already happened".
    if args.stance_spawn and stage == "trail":
      # Official settled stance: feet on tread 0 and on the floor, body at stair
      # height.  Physically consistent, unlike a hand-written single-foot lift.
      spawn["floor_spawn_prob"] = 0.0
      spawn["max_start_tread"] = 0
      spawn["swing_spawn_prob"] = 0.0
      # Record the EFFECTIVE values: the recipe is what the renderer and the
      # evaluator rebuild the world from, and it used to keep the CLI defaults
      # (floor_prob 1.0, max_start_tread 8).  A render then spawned from the
      # floor with the hand-written first-beat lift -- a pose the policy had
      # never been trained on -- and produced completely different behaviour
      # from the evaluator on the same checkpoint.
      args.floor_prob = 0.0
      args.max_start_tread = 0
      args.swing_spawn_prob = 0.0
    else:
      spawn["floor_spawn_prob"] = 1.0
    skill_stage.apply(cfg, stage=stage, riser=riser,
                      floor_gap_m=args.floor_gap,
                      goal_prob=args.goal_prob,
                      spawn=("stance" if args.stance_spawn else "first_beat"))
  elif args.skill == "step_v2":
    import skill_step_v2
    skill_step_v2.apply(cfg, riser=riser, hold_s=args.hold_s,
                        stride_max_s=args.stride_max_s,
                        floor_gap_m=args.floor_gap,
                        first_beat_prob=args.first_beat_prob)

  out = Path("logs/stairs_two_beat") / args.run_name
  out.mkdir(parents=True, exist_ok=True)
  (out / "recipe.json").write_text(json.dumps({
      "riser_mm": args.riser_mm, "angle_deg": args.angle_deg,
      "tread_mm": args.tread_mm, "num_treads": args.num_treads,
      "run_mm": run_m * 1000.0,
      "alternating": False, "envs": args.envs, "iters": args.iters,
      "seed": args.seed, "floor_prob": args.floor_prob,
      "swing_spawn_prob": args.swing_spawn_prob,
      "first_beat_prob": args.first_beat_prob,
      "goal_prob": args.goal_prob,
      "floor_gap_m": args.floor_gap,
      "stride_max_s": args.stride_max_s,
      "max_start_tread": args.max_start_tread,
      "spawn_mode": ("stance" if args.stance_spawn else "first_beat"),
      "stage": ("trail" if args.skill == "stage_trail" else
                "lead" if args.skill == "stage_lead" else None),
      "source": args.source,
  }, indent=2))

  agent = asdict(MicroduckLadderRlCfg)
  agent.update(
      logger="tensorboard", upload_model=False,
      save_interval=50, max_iterations=args.iters, seed=args.seed,
      experiment_name="stairs_two_beat", run_name=args.run_name,
  )
  agent["algorithm"].update(learning_rate=args.lr, schedule="fixed")
  agent["algorithm"]["symmetry_cfg"] = None

  raw = ManagerBasedRlEnv(cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.get("clip_actions"))
  runner = MicroduckOnPolicyRunner(env, agent, str(out), "cuda:0")
  if args.source:
    runner.load(args.source, map_location="cuda:0")
    print(f"[stairs] warm start from {args.source}", flush=True)

  print(
      f"[stairs] envs={args.envs} riser={args.riser_mm}mm "
      f"angle={args.angle_deg}deg tread={args.tread_mm}mm "
      f"alternating=False floor_spawn={args.floor_prob} "
      f"iters={args.iters}", flush=True)
  print(f"[stairs] rewards kept: "
        f"{sorted(k for k in cfg.rewards if cfg.rewards[k].weight != 0.0)}",
        flush=True)
  runner.learn(num_learning_iterations=args.iters, init_at_random_ep_len=True)
  env.close()


if __name__ == "__main__":
  main()
