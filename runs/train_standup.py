"""Train the get-up skill (stock StandUp task, 61-dim obs, same layout as walk).

  python runs/train_standup.py --iters 1200 --resume-run 2026-11-02_23-08-21_walk_stand_finetune
      --resume-ckpt model_6798.pt

The stock task already randomises the starting pose (face-down 20%, sitting
40%, already-standing 40%, face-up introduced by curriculum), which covers what
actually happens after the duck walks off a 74 mm ledge: it lands on its belly.
Warm-starting from the walking policy means it starts from "legs know how to
push" instead of random weights, so the 6 s episodes are not wasted.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mjlab_microduck.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training

TASK = "Mjlab-StandUp-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--iters", type=int, default=1200)
  ap.add_argument("--num-envs", type=int, default=2048)
  ap.add_argument("--lr", type=float, default=4e-4)
  ap.add_argument("--seed", type=int, default=202)
  ap.add_argument("--run-name", default="v9_standup")
  ap.add_argument("--experiment", default="velocity_v9")
  ap.add_argument("--resume-run", default="")
  ap.add_argument("--resume-ckpt", default="")
  args = ap.parse_args()

  cfg = TrainConfig.from_task(TASK)
  cfg.env.scene.num_envs = args.num_envs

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

  print(f"[standup] envs={cfg.env.scene.num_envs} iters={agent.max_iterations} "
        f"episode={cfg.env.episode_length_s:.0f}s", flush=True)
  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
