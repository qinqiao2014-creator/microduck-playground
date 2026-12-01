"""Train the one-beat step-up skill (see skill_climb_rise.py).

  python runs/train_climb_rise.py --iters 400 --run-name v14_climb_rise

Observation and action layouts are unchanged, so a warm start transplants.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mjlab_microduck.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training

import skill_climb_rise

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--riser", type=float, default=0.012)
  ap.add_argument("--n-steps", type=int, default=None,
                  help="number of treads; default = skill_climb_rise.TRAIN_N_STEPS")
  ap.add_argument("--iters", type=int, default=400)
  ap.add_argument("--num-envs", type=int, default=3072)
  ap.add_argument("--lr", type=float, default=2.0e-4)
  ap.add_argument("--seed", type=int, default=501)
  ap.add_argument("--run-name", default="v14_climb_rise")
  ap.add_argument("--experiment", default="velocity_v9")
  ap.add_argument("--spawn-lo", type=float, default=None,
                  help="override SPAWN_X lower bound (env-local x, m)")
  ap.add_argument("--spawn-hi", type=float, default=None,
                  help="override SPAWN_X upper bound (env-local x, m)")
  ap.add_argument("--clean", action="store_true",
                  help="v66 clean-step mode: hold still + stay on the centre "
                       "line + no sway, and end the episode only after the "
                       "duck has actually settled on the tread")
  ap.add_argument("--hold-s", type=float, default=None)
  ap.add_argument("--two-beat", action="store_true",
                  help="v68: 一只脚先跨上去、单脚站稳 %.2fs，第二只脚才并上来"
                       " —— 参考视频那个节律" % skill_climb_rise.LEAD_HOLD_S)
  ap.add_argument("--resume-run", default="")
  ap.add_argument("--resume-ckpt", default="")
  args = ap.parse_args()

  cfg = TrainConfig.from_task(TASK)
  env = cfg.env
  env.scene.num_envs = args.num_envs
  spawn = skill_climb_rise.SPAWN_X
  if args.spawn_lo is not None and args.spawn_hi is not None:
    spawn = (args.spawn_lo, args.spawn_hi)
  hold = args.hold_s if args.hold_s is not None else (
      0.5 if args.clean else skill_climb_rise.HOLD_S)
  skill_climb_rise.apply_climb_rise(
      env, riser=args.riser,
      n_steps=args.n_steps or skill_climb_rise.TRAIN_N_STEPS,
      spawn_x=spawn, clean=args.clean, hold_s=hold,
      two_beat=args.two_beat)

  agent = cfg.agent
  agent.max_iterations = args.iters
  # 2026-11-05: 原来 100 太稀疏 —— v68c 跑到 49 轮被硬杀，一个 checkpoint 都没留下。
  # 缩到 25，最多丢 25 轮（约 1 分钟）。
  agent.save_interval = 25
  agent.seed = args.seed
  agent.logger = "tensorboard"
  agent.experiment_name = args.experiment
  agent.run_name = args.run_name
  agent.learning_rate = args.lr

  if args.resume_run and args.resume_ckpt:
    agent.resume = True
    agent.load_run = args.resume_run
    agent.load_checkpoint = args.resume_ckpt

  print(
    f"[climb_rise] envs={env.scene.num_envs} riser={args.riser*1000:.0f}mm "
    f"steps={args.n_steps or skill_climb_rise.TRAIN_N_STEPS} "
    f"spawn={spawn[0]*100:.1f}..{spawn[1]*100:.1f}cm "
    f"success_x=EDGE+{skill_climb_rise.SUCCESS_FRAC}*TREAD "
    f"hold={hold}s clean={args.clean} two_beat={args.two_beat} "
    f"fwd_prog=0 feet_clearance=0 foot_climb={skill_climb_rise.FOOT_CLIMB_WEIGHT} "
    f"iters={agent.max_iterations} episode={env.episode_length_s:.0f}s",
    flush=True,
  )
  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
