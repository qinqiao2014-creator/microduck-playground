"""Evaluate one staged skill, separating real success from free spawn success.

The stance spawns place the duck with one foot on tread 0 and one on the floor,
but a share of them can come out with both feet already up.  Those terminate on
the success test within a couple of frames and would be counted as wins by any
naive evaluator.  So every rollout here records the foot treads on the FIRST
frame and reports:

  spawn_ok   already on the target tread for both feet at spawn (free win)
  learned    spawn was NOT the goal, and the goal was reached later
  failed     everything else

Usage::

  python runs/eval_stage.py --run logs/stairs_two_beat/s24_trail_stance \
      --ckpt model_57999.pt --stage trail --stance-spawn --envs 32
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--ckpt", default=None)
  ap.add_argument("--stage", choices=("trail", "lead"), default="trail")
  ap.add_argument("--stance-spawn", action="store_true")
  ap.add_argument("--envs", type=int, default=32)
  ap.add_argument("--seconds", type=float, default=2.5)
  ap.add_argument("--floor-gap", type=float, default=0.005)
  args = ap.parse_args()

  from dataclasses import asdict
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.utils.torch import configure_torch_backends
  import mjlab_microduck.tasks  # noqa: F401
  from mjlab_microduck.robot.ladder import StairLadderGeometry
  from mjlab_microduck.tasks import MicroduckOnPolicyRunner, mdp
  from mjlab_microduck.tasks.microduck_ladder_env_cfg import (
      MicroduckLadderRlCfg, make_microduck_ladder_env_cfg)
  import skill_stage

  run = Path(args.run)
  recipe = json.loads((run / "recipe.json").read_text())
  ckpt = args.ckpt or sorted(p.name for p in run.glob("model_*.pt"))[-1]
  configure_torch_backends()
  torch.set_num_threads(1)

  geo = StairLadderGeometry(num_treads=recipe["num_treads"], alternating=False,
                            tread_depth_m=recipe["tread_mm"] / 1000.0)
  riser = recipe["riser_mm"] / 1000.0
  cfg = make_microduck_ladder_env_cfg(
      play=False, geometry=geo,
      level_table=({"riser": (riser, riser),
                    "angle": (recipe["angle_deg"], recipe["angle_deg"])},),
      episode_length_s=args.seconds + 0.1)
  cfg.scene.num_envs = args.envs
  cfg.seed = 7
  spawn = cfg.events["reset_stair_ladder"].params
  spawn["fixed_level"] = 0
  spawn["level_mix_prob"] = 0.0
  for k in ("landing_spawn_prob", "landing_approach_prob", "top_spawn_prob",
            "swing_spawn_prob"):
    if k in spawn:
      spawn[k] = 0.0
  if args.stance_spawn:
    spawn["floor_spawn_prob"] = 0.0
    spawn["max_start_tread"] = 0
  else:
    spawn["floor_spawn_prob"] = 1.0
  skill_stage.apply(cfg, stage=args.stage, riser=riser,
                    floor_gap_m=args.floor_gap,
                    spawn=("stance" if args.stance_spawn else "first_beat"))

  raw = ManagerBasedRlEnv(cfg, device="cuda:0")
  agent = asdict(MicroduckLadderRlCfg)
  agent.update(logger="tensorboard", upload_model=False,
               experiment_name="eval", run_name="eval")
  agent["algorithm"]["symmetry_cfg"] = None
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.get("clip_actions"))
  runner = MicroduckOnPolicyRunner(env, agent, str(run / "_eval"), "cuda:0")
  runner.load(str(run / ckpt), map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")

  # The success test must be the SAME function the reward uses, otherwise the
  # evaluator reports wins the trainer refuses to terminate on (s28: eval 32/32,
  # training stage_done 0).  Both now require the trunk to be over the tread.
  if args.stage == "lead":
    def _goal(level, planted):
      return skill_stage.lead_goal(raw, riser, 0)
  else:
    def _goal(level, planted):
      return ((level == 1) & planted).all(dim=1)

  obs, _ = env.reset()
  s_level, s_planted = skill_stage._levels(raw)
  spawn_ok = _goal(s_level, s_planted)
  reached = torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device)
  # An episode that ends resets the scene in the same step, so the LAST frame of
  # a rollout says nothing about whether the skill worked -- the printed levels
  # would belong to a brand-new episode.  Everything is therefore recorded at the
  # moment each environment's FIRST episode ends.
  ended = torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device)
  success_at_end = torch.zeros_like(reached)
  level_at_end = torch.zeros((raw.num_envs, 2), dtype=torch.long, device=raw.device)
  # A foot on the tread is not the same thing as standing on it: s27 reached the
  # step with its trunk at 130.6 mm where the trail policy expects 160 mm.  So
  # the trunk rise is recorded at the same instant as everything else.
  trunk_rise_at_end = torch.zeros(raw.num_envs, device=raw.device)
  asset = raw.scene["robot"]
  steps = int(round(args.seconds / raw.step_dt))
  level, planted = skill_stage._levels(raw)
  prev_level = level.clone()
  prev_reached = reached.clone()
  for _ in range(steps):
    with torch.no_grad():
      act = policy(obs)
    prev_level = level.clone()
    prev_reached = reached.clone()
    prev_rise = skill_stage._trunk_rise(raw, riser)
    obs, _, dones, _ = env.step(act)
    level, planted = skill_stage._levels(raw)
    reached |= _goal(level, planted)
    hit = dones.bool() & (~ended)
    if bool(hit.any()):
      level_at_end[hit] = prev_level[hit]
      success_at_end[hit] = prev_reached[hit]
      trunk_rise_at_end[hit] = prev_rise[hit]
      ended |= hit

  n = raw.num_envs
  learned = reached & (~spawn_ok)
  stable = success_at_end & ended
  print(f"# ckpt={ckpt} stage={args.stage} stance_spawn={args.stance_spawn} "
        f"envs={n}")
  print(f"  出生即终点（免费过关）     : {int(spawn_ok.sum())}/{n}")
  print(f"  摸到并脚（真学会）         : {int(learned.sum())}/{n}")
  print(f"  并脚后站定被判定成功       : {int(stable.sum())}/{n}")
  print(f"  回合结束时仍分居不同级     : "
        f"{int((ended & ~success_at_end).sum())}/{n}")
  print(f"  回合未结束（2.5s 内没结论）: {int((~ended).sum())}/{n}")
  # Trunk rise: 1.0 means the body has climbed a full riser, which is what the
  # trail policy needs in order to take over.  Anything below ~0.85 means the
  # duck is hanging on the step rather than standing on it.
  frac = skill_stage.LEAD_RISE_FRACTION
  if args.stage == "lead":
    hi = int((trunk_rise_at_end >= frac).sum())
    print(f"  躯干抬起 >= {frac:.0%} 一级（交棒姿势）: {hi}/{n}")
    print("  躯干抬升分布 / 一级            : "
          + " ".join(f"{float(v):.2f}" for v in trunk_rise_at_end.tolist()))
  for i in range(n):
    flag = "OK" if bool(stable[i]) else ("--" if not bool(ended[i]) else "XX")
    print(f"  env {i:3d}: [{flag}] spawn={'free' if bool(spawn_ok[i]) else '    '} "
          f"end_level={int(level_at_end[i, 0])},{int(level_at_end[i, 1])} "
          f"reached={int(learned[i])}")


if __name__ == "__main__":
  main()
