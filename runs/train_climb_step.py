"""Train the go/hold, per-level climb skill (see skill_climb_step.py).

  python runs/train_climb_step.py --iters 900 \
      --resume-run 2026-11-03_23-28-59_v10_climb1c --resume-ckpt model_10842.pt

Warm start from the v10 single-step skill: observation (61 actor dims + 135-ray
terrain scan) and action (14 joint targets) are unchanged, so the network
transplants exactly.  What changes is the objective -- the "stand on tread 1"
term is now gated on the velocity command and the reward is level-relative, plus
trunk height and tilt are priced -- so the gait it already owns survives while
its stopping rule and its posture get rewritten.

The previous warm start kept its walking gait and learned the new terminal
behaviour in ~400 iterations; posture is a bigger change, so budget 900.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mjlab_microduck.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training

import skill_climb_step

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--riser", type=float, default=0.012)
  ap.add_argument("--iters", type=int, default=900)
  ap.add_argument("--num-envs", type=int, default=3072)
  ap.add_argument("--lr", type=float, default=3e-4)
  ap.add_argument("--seed", type=int, default=307)
  ap.add_argument("--run-name", default="v11_climb_step")
  ap.add_argument("--experiment", default="velocity_v11")
  ap.add_argument("--resume-run", default="")
  ap.add_argument("--resume-ckpt", default="")
  args = ap.parse_args()

  cfg = TrainConfig.from_task(TASK)
  env = cfg.env
  env.scene.num_envs = args.num_envs
  skill_climb_step.apply_climb_step(env, riser=args.riser)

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
    f"[climb_step] envs={env.scene.num_envs} riser={args.riser*1000:.0f}mm "
    f"n_steps={skill_climb_step.TRAIN_N_STEPS} "
    f"go_vx={skill_climb_step.GO_VX} hold={env.commands['twist'].rel_standing_envs:.0%} "
    f"trunk_min={skill_climb_step.TRUNK_MIN*1000:.0f}mm "
    f"upright={skill_climb_step.UPRIGHT_WEIGHT}/{skill_climb_step.UPRIGHT_STD}rad "
    f"iters={agent.max_iterations} episode={env.episode_length_s:.0f}s",
    flush=True,
  )
  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
