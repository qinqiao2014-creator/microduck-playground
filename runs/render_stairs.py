"""Render / evaluate a checkpoint trained with runs/train_stairs_twobeat.py.

The training script builds its env programmatically (fixed geometry, flat
spawns), so the task registry cannot be used here: this script rebuilds the
*identical* cfg from the same recipe json plus CLI overrides, loads the rsl_rl
checkpoint and reports the only metric that matters --

  highest_tread : the highest tread index either foot physically rested on
  per-foot landing: whether ONE foot is on the tread while the other still
                    supports below (= the first beat of the two-beat step)

usage:
  python runs/render_stairs.py --run logs/stairs_two_beat/s01_floor29 \
      --ckpt model_499.pt --out D:/code/microduck-notes/videos/s01 --envs 8
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True, help="training run dir (holds recipe.json)")
  ap.add_argument("--ckpt", default="model_499.pt")
  ap.add_argument("--out", default=None, help="video output dir (omit for eval only)")
  ap.add_argument("--envs", type=int, default=8)
  ap.add_argument("--seconds", type=float, default=8.0)
  ap.add_argument("--speed", type=float, default=0.03)
  ap.add_argument("--azimuth", type=float, default=90.0)
  ap.add_argument("--elevation", type=float, default=-6.0)
  ap.add_argument("--distance", type=float, default=0.65)
  ap.add_argument("--width", type=int, default=960)
  ap.add_argument("--height", type=int, default=540)
  ap.add_argument("--video-env", type=int, default=0)
  ap.add_argument("--seed", type=int, default=None,
                  help="cfg seed; pin it to reproduce a specific episode")
  ap.add_argument("--spawn-from-recipe", action="store_true",
                  help="use the training recipe's spawn distribution instead of "
                       "forcing a floor start. Use this to show a skill whose "
                       "curriculum spawns are not floor starts; the video is "
                       "then NOT a from-the-flat demonstration.")
  ap.add_argument("--first-beat-prob", type=float, default=0.0,
                  help="match the recipe's first-beat spawn share (only with "
                       "--spawn-from-recipe)")
  ap.add_argument("--floor-gap", type=float, default=None,
                  help="distance (m) from the floor spawn to the first riser; "
                       "defaults to the recipe's value")
  ap.add_argument("--stance-spawn", action="store_true",
                  help="stage skills trained from the official settled stance: "
                       "start on the ladder (floor_prob 0) with max_start_tread "
                       "0 instead of lifting a foot on a floor spawn.")
  ap.add_argument("--hold-open", action="store_true",
                  help="drop the success termination so the episode runs to the "
                       "end instead of resetting the moment the skill succeeds. "
                       "Terminations are not observed by the policy, so this "
                       "changes what you SEE, not what it does.")
  ap.add_argument("--stage", choices=("", "trail", "lead"), default="",
                  help="render a staged skill (runs/skill_stage.py) instead of "
                       "the whole-step skill. Uses the recipe's spawn mode, so a "
                       "trail render starts with one foot already on tread 0.")
  ap.add_argument("--stride-max-s", type=float, default=None,
                  help="staggered-feet tolerance; defaults to the recipe's")
  args = ap.parse_args()

  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.utils.torch import configure_torch_backends

  import mjlab_microduck.tasks  # noqa: F401
  from mjlab_microduck.robot.ladder import StairLadderGeometry
  from mjlab_microduck.tasks import MicroduckOnPolicyRunner
  from mjlab_microduck.tasks import mdp as m
  from mjlab_microduck.tasks.microduck_ladder_env_cfg import (
      MicroduckLadderRlCfg, make_microduck_ladder_env_cfg)

  recipe = json.loads((Path(args.run) / "recipe.json").read_text())
  configure_torch_backends()
  torch.set_num_threads(1)

  riser = recipe["riser_mm"] / 1000.0
  geometry = StairLadderGeometry(
      num_treads=recipe["num_treads"],
      alternating=False,
      tread_depth_m=recipe["tread_mm"] / 1000.0,
  )
  levels = ({"riser": (riser, riser),
             "angle": (recipe["angle_deg"], recipe["angle_deg"])},)
  cfg = make_microduck_ladder_env_cfg(
      play=False, geometry=geometry, level_table=levels,
      episode_length_s=args.seconds + 0.5)
  cfg.scene.num_envs = args.envs
  if args.seed is not None:
    cfg.seed = args.seed
  spawn = cfg.events["reset_stair_ladder"].params
  # EVALUATION MUST START ON THE FLAT FLOOR.  The training recipe may use a
  # reverse curriculum (``floor_prob`` 0.5 plus mid-swing spawns) so that the
  # target state is visited at all; scoring on that recipe would hand the policy
  # half its episodes already standing on the step.  Floor start only, no
  # ladder spawns of any kind.
  if args.stage and args.stance_spawn:
    # The EXACT spawn the stage was trained on.  Anything else is out of
    # distribution and the render shows behaviour the evaluator never sees.
    spawn["floor_spawn_prob"] = 0.0
    if "max_start_tread" in spawn:
      spawn["max_start_tread"] = 0
  elif args.stage:
    spawn["floor_spawn_prob"] = recipe.get("floor_prob", 0.0)
  else:
    spawn["floor_spawn_prob"] = (
        recipe.get("floor_prob", 1.0) if args.spawn_from_recipe else 1.0)
  spawn["fixed_level"] = 0
  spawn["level_mix_prob"] = 0.0
  for _k in ("swing_spawn_prob", "landing_spawn_prob",
             "landing_approach_prob", "top_spawn_prob"):
    if _k in spawn:
      spawn[_k] = 0.0
  if args.spawn_from_recipe or args.stage:
    if "swing_spawn_prob" in spawn:
      spawn["swing_spawn_prob"] = recipe.get("swing_spawn_prob", 0.0)
    if "max_start_tread" in spawn:
      spawn["max_start_tread"] = recipe.get("max_start_tread", 8)
  for key in ("landing_spawn_prob", "landing_approach_prob", "top_spawn_prob"):
    if key in spawn:
      spawn[key] = 0.0
  # Apply the SAME skill the policy was trained under.  It is not cosmetic: the
  # skill owns the twist command (the climb speed the actor observes), the
  # stagger timeout and the floor gap, so rendering without it feeds the policy
  # a command it has never seen.
  _gap = (args.floor_gap if args.floor_gap is not None
          else recipe.get("floor_gap_m", 0.08))
  if args.stage:
    import skill_stage
    skill_stage.apply(cfg, stage=args.stage, riser=riser, floor_gap_m=_gap,
                      walk_vx=args.speed,
                      spawn=("stance" if args.stance_spawn else "first_beat"))
    if args.hold_open:
      cfg.terminations.pop("stage_done", None)
  else:
    import skill_step_v2
    skill_step_v2.apply(
        cfg, riser=riser,
        stride_max_s=(args.stride_max_s if args.stride_max_s is not None
                      else recipe.get("stride_max_s", 1.5)),
        floor_gap_m=_gap,
        walk_vx=args.speed,
        first_beat_prob=args.first_beat_prob)

  render = args.out is not None
  if render:
    cfg.viewer.distance = args.distance
    cfg.viewer.elevation = args.elevation
    cfg.viewer.azimuth = args.azimuth
    if hasattr(cfg.viewer, "width"):
      cfg.viewer.width = args.width
      cfg.viewer.height = args.height
  raw = ManagerBasedRlEnv(cfg, device="cuda:0",
                          render_mode="rgb_array" if render else None)

  agent = asdict(MicroduckLadderRlCfg)
  agent.update(logger="tensorboard", upload_model=False,
               experiment_name="render_stairs", run_name="render")
  agent["algorithm"]["symmetry_cfg"] = None

  # VideoRecorder wraps the *raw* gym env (5-tuple API); the rsl_rl wrapper
  # (4-tuple API) goes on the outside -- same nesting as the official renderer.
  inner = raw
  if render:
    from mjlab.utils.wrappers import VideoRecorder
    inner = VideoRecorder(raw, video_folder=Path(args.out),
                          step_trigger=lambda s: s == 0,
                          video_length=int(round(args.seconds / raw.step_dt)),
                          disable_logger=True)
  env = RslRlVecEnvWrapper(inner, clip_actions=agent.get("clip_actions"))

  runner = MicroduckOnPolicyRunner(env, agent, str(Path(args.run) / "_render"),
                                   "cuda:0")
  runner.load(str(Path(args.run) / args.ckpt), map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  obs = env.get_observations()

  steps = int(round(args.seconds / raw.step_dt))
  best = torch.full((args.envs,), -1, dtype=torch.long, device=raw.device)
  lead_seen = torch.zeros(args.envs, dtype=torch.bool, device=raw.device)
  same_seen = torch.zeros(args.envs, dtype=torch.bool, device=raw.device)
  same_level = torch.full((args.envs,), -1, dtype=torch.long, device=raw.device)
  hold = torch.zeros(args.envs, dtype=torch.long, device=raw.device)
  step_ok = torch.zeros(args.envs, dtype=torch.bool, device=raw.device)
  need = max(1, int(round(0.30 / raw.step_dt)))
  root0 = raw.scene["robot"].data.root_link_pos_w[:, 2].clone()
  zmax = root0.clone()

  for _ in range(steps):
    with torch.inference_mode():
      obs, *_ = env.step(policy(obs))
    c = m._stair_contacts(raw)
    ft = c["foot_tread"]
    planted = c["foot_support"] | c["foot_on_floor"]
    best = torch.maximum(best, ft.max(dim=1).values)
    one = (ft >= 0).sum(dim=1)
    lead_seen |= (one == 1)
    both = planted.all(dim=1) & (ft[:, 0] == ft[:, 1]) & (ft[:, 0] >= 0)
    same_seen |= both
    same_level = torch.where(both, ft[:, 0], same_level)
    vx = raw.scene["robot"].data.root_link_lin_vel_w[:, 0].abs()
    ok = both & (ft[:, 0] >= 0) & (vx < 0.06)
    hold = torch.where(ok, hold + 1, torch.zeros_like(hold))
    step_ok |= hold >= need
    z = raw.scene["robot"].data.root_link_pos_w[:, 2]
    zmax = torch.maximum(zmax, z)

  b = best.cpu()
  rise = ((zmax - root0) * 1000).cpu()
  # tread index: -1 = flat floor, 0 = FIRST tread, 1 = second tread, ...
  print(f"RESULT ckpt={args.ckpt} envs={args.envs} seconds={args.seconds}")
  print(f"  highest tread idx/env : {b.tolist()}")
  print(f"  上第1级 (idx>=0)      : {(b >= 0).sum().item()}/{args.envs}")
  print(f"  上第2级 (idx>=1)      : {(b >= 1).sum().item()}/{args.envs}")
  print(f"  上第3级 (idx>=2)      : {(b >= 2).sum().item()}/{args.envs}")
  print(f"  出现过单脚在踏面      : {lead_seen.sum().item()}/{args.envs}")
  print(f"  两脚并到同一级(瞬态)  : {same_seen.sum().item()}/{args.envs}")
  print(f"  并脚+站定0.3s(合格)   : {step_ok.sum().item()}/{args.envs}")
  print(f"  最后并脚层级(−1=散)   : {same_level.cpu().tolist()}")
  print(f"  root rise mm median/max: "
        f"{rise.median().item():.0f} / {rise.max().item():.0f}")
  env.close()


if __name__ == "__main__":
  main()
