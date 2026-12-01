"""Train v8 -- see the step, climb one foot per tread, fall off the end, get up.

  python runs/train_v8.py --iters 1200 --run-name v8_podium
      --resume-run warmstart_s2 --resume-ckpt model_0.pt

Warm start: the vision columns are zero-padded onto the s2 walking/climbing
weights (runs/warmstart_percept.py), so iteration 0 already walks and climbs a
single 8 mm step. PPO then learns what the extra 135 terrain numbers mean.

  --smoke   short run that prints the cost, for checking the task builds at all.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mjlab_microduck.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training

import duck_v8
from train_v7_percept import add_terrain_vision

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--n-steps", type=int, default=duck_v8.N_STEPS)
  ap.add_argument("--riser", type=float, default=duck_v8.RISER)
  ap.add_argument("--drop", type=float, default=duck_v8.DROP)
  ap.add_argument("--iters", type=int, default=1200)
  ap.add_argument("--num-envs", type=int, default=4096)
  ap.add_argument("--lr", type=float, default=4e-4)
  ap.add_argument("--seed", type=int, default=91)
  ap.add_argument("--run-name", default="v8_podium")
  ap.add_argument("--experiment", default="velocity_v8")
  ap.add_argument("--resume-run", default="")
  ap.add_argument("--resume-ckpt", default="")
  ap.add_argument("--no-vision", action="store_true")
  ap.add_argument("--smoke", action="store_true")
  args = ap.parse_args()

  cfg = TrainConfig.from_task(TASK)
  env = cfg.env
  env.scene.num_envs = args.num_envs

  duck_v8.apply_podium(env, n_steps=args.n_steps, riser=args.riser,
                       drop=args.drop)

  n_rays = 0
  if not args.no_vision:
    n_rays = add_terrain_vision(env, size=(0.70, 0.40), resolution=0.05,
                                max_distance=1.0)

  agent = cfg.agent
  agent.max_iterations = args.iters
  agent.save_interval = max(1, min(100, agent.max_iterations))
  agent.seed = args.seed
  agent.logger = "tensorboard"
  agent.experiment_name = args.experiment
  agent.run_name = args.run_name
  agent.learning_rate = args.lr

  if args.resume_run and args.resume_ckpt:
    agent.resume = True
    agent.load_run = args.resume_run
    agent.load_checkpoint = args.resume_ckpt

  top = args.n_steps * args.riser
  print(
    f"[v8] envs={env.scene.num_envs} rays={n_rays} "
    f"stair={args.n_steps}x{args.riser*1000:.0f}mm top={top*1000:.0f}mm "
    f"fall={((top + args.drop)*1000):.0f}mm iters={agent.max_iterations} "
    f"episode={env.episode_length_s:.0f}s vision={not args.no_vision}",
    flush=True,
  )
  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
