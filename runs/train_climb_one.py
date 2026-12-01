"""Train the single-riser climb-and-park skill (see skill_climb_one.py).

  python runs/train_climb_one.py --iters 600 \
      --resume-run 2026-11-03_12-21-51_v9_step_up4 --resume-ckpt model_9794.pt

Warm start is a straight resume: the observation (61 actor dims + terrain
scan) and the action (14 joint targets) are identical to the step-up skill, so
the network transplants exactly.  Only the reward changes -- from "walk forward"
to "walk forward, go up one step, stop" -- and 600 iterations at 3e-4 is enough
to bend the policy's terminal behaviour without destroying the gait it already
has.

Do NOT expect this run to be comparable to the 99.2 % step-up number: that one
scored "both feet ever got above the riser", this one scores "both feet on the
tread AND parked within 30 mm for 0.3 s".  The stricter bar is the point --
it is what stops the duck from carrying on into the second riser.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mjlab_microduck.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training

import skill_climb_one

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--riser", type=float, default=0.012)
  ap.add_argument("--iters", type=int, default=600)
  ap.add_argument("--num-envs", type=int, default=3072)
  ap.add_argument("--lr", type=float, default=3e-4)
  ap.add_argument("--seed", type=int, default=211)
  ap.add_argument("--run-name", default="v10_climb1")
  ap.add_argument("--experiment", default="velocity_v10")
  ap.add_argument("--resume-run", default="")
  ap.add_argument("--resume-ckpt", default="")
  args = ap.parse_args()

  cfg = TrainConfig.from_task(TASK)
  env = cfg.env
  env.scene.num_envs = args.num_envs
  skill_climb_one.apply_climb_one(env, riser=args.riser)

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

  print(
    f"[climb_one] envs={env.scene.num_envs} riser={args.riser*1000:.0f}mm "
    f"edge={skill_climb_one.EDGE*1000:.0f}mm "
    f"n_steps={skill_climb_one.TRAIN_N_STEPS} "
    f"spawn={skill_climb_one.SPAWN_X} iters={agent.max_iterations} "
    f"episode={env.episode_length_s:.0f}s",
    flush=True,
  )
  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
