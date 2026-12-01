"""Train the single-step skill (see skill_step_up.py).

  python runs/train_step_up.py --iters 700 --resume-run 2026-11-03_01-52-10_stair_s2
      --resume-ckpt model_8895.pt

Warm start is a straight resume: the s2 checkpoint is 61-dim (no terrain
sensor), same as this skill, and it already clears 12 mm 86% of the time.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mjlab_microduck.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training

import skill_step_up

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--riser", type=float, default=0.012)
  ap.add_argument("--iters", type=int, default=700)
  ap.add_argument("--num-envs", type=int, default=3072)
  ap.add_argument("--lr", type=float, default=4e-4)
  ap.add_argument("--seed", type=int, default=101)
  ap.add_argument("--run-name", default="v9_step_up")
  ap.add_argument("--experiment", default="velocity_v9")
  ap.add_argument("--resume-run", default="")
  ap.add_argument("--resume-ckpt", default="")
  args = ap.parse_args()

  cfg = TrainConfig.from_task(TASK)
  env = cfg.env
  env.scene.num_envs = args.num_envs
  skill_step_up.apply_step_up(env, riser=args.riser, n_steps=1)

  agent = cfg.agent
  agent.max_iterations = args.iters
  agent.save_interval = 100
  agent.seed = args.seed
  agent.logger = "tensorboard"
  agent.experiment_name = args.experiment
  agent.run_name = args.run_name
  agent.learning_rate = args.lr

  if args.resume_run and args.resume_ckpt:
    agent.resume = True
    agent.load_run = args.resume_run
    agent.load_checkpoint = args.resume_ckpt

  print(f"[step_up] envs={env.scene.num_envs} riser={args.riser*1000:.0f}mm "
        f"edge={skill_step_up.EDGE*1000:.0f}mm iters={agent.max_iterations} "
        f"episode={env.episode_length_s:.0f}s", flush=True)
  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
