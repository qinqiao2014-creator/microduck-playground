"""One stage of the staged stair migration (invoked by run_v6_stages.py).

The staircase grows in steps the robot can actually clear, one stage at a time:

  s1  1 step   4 mm    learn to get a foot over a lip
  s2  1 step   8 mm    same single step, twice as tall
  s3  2 steps 12 mm    chained steps
  s4  4 steps 16 mm
  s5  6 steps 20 mm
  s6 12 steps 24 mm    full staircase (24 mm = official ladder riser)

Each stage resumes the previous stage's last checkpoint.  Observation (61D),
action (14D), network and PPO hyper-parameters never change, so the walking
policy is carried along rather than rebuilt.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mjlab_microduck.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training

import stair_cfg

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--n-steps", type=int, required=True)
  ap.add_argument("--riser", type=float, required=True)
  ap.add_argument("--iters", type=int, default=600)
  ap.add_argument("--num-envs", type=int, default=4096)
  ap.add_argument("--lr", type=float, default=4e-4)
  ap.add_argument("--experiment", default="velocity_v4")
  ap.add_argument("--resume-run", default="")
  ap.add_argument("--resume-ckpt", default="")
  ap.add_argument("--run-name", required=True)
  ap.add_argument("--seed", type=int, default=50)
  ap.add_argument("--smoke", action="store_true")
  args = ap.parse_args()

  cfg = TrainConfig.from_task(TASK)
  env = cfg.env
  env.scene.num_envs = 64 if args.smoke else args.num_envs

  # Single fixed riser per stage: the *length* of the staircase is the
  # curriculum here, so all tiles are identical (num_rows=1).
  stair_cfg.apply_stair(env, play=False, n_steps=args.n_steps,
                        riser=args.riser, num_rows=1)

  agent = cfg.agent
  agent.max_iterations = 3 if args.smoke else args.iters
  agent.save_interval = max(1, min(100, agent.max_iterations))
  agent.seed = args.seed
  agent.logger = "tensorboard"
  agent.experiment_name = args.experiment
  agent.run_name = "smoke" if args.smoke else args.run_name
  agent.learning_rate = args.lr

  if args.resume_run and args.resume_ckpt:
    agent.resume = True
    agent.load_run = args.resume_run
    agent.load_checkpoint = args.resume_ckpt

  total_rise = args.n_steps * args.riser * 1000
  print(
    f"[v6:{args.run_name}] steps={args.n_steps} riser={args.riser*1000:.0f}mm "
    f"total_rise={total_rise:.0f}mm envs={env.scene.num_envs} "
    f"resume={args.resume_run or 'v5 weights'}/{args.resume_ckpt or '-'} "
    f"lr={agent.learning_rate} iters={agent.max_iterations}",
    flush=True,
  )
  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
