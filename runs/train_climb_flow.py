"""Train the continuous-climb, upright skill (see skill_climb_flow.py).

  python runs/train_climb_flow.py --iters 500 \
      --resume-run 2026-11-04_01-57-50_v11_climb_step_d --resume-ckpt model_13088.pt

Warm start from v11_d on purpose: that checkpoint already holds the upright
posture we want (trunk 98-103 mm, tilt under 14 deg, measured), it simply refuses
to move forward because v11's reward paid it to stop short of the riser.  Posture
is the expensive thing to learn, so keeping it and re-teaching "walk forward"
should be far cheaper than starting over.

Observation (61 actor dims) and action (14 joint targets) are unchanged, so the
network transplants exactly.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mjlab_microduck.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training

import skill_climb_flow

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--riser", type=float, default=0.012)
  ap.add_argument("--iters", type=int, default=500)
  ap.add_argument("--num-envs", type=int, default=3072)
  ap.add_argument("--lr", type=float, default=2.5e-4)
  ap.add_argument("--seed", type=int, default=401)
  ap.add_argument("--run-name", default="v12_climb_flow")
  ap.add_argument("--experiment", default="velocity_v9")
  ap.add_argument("--resume-run", default="")
  ap.add_argument("--resume-ckpt", default="")
  args = ap.parse_args()

  cfg = TrainConfig.from_task(TASK)
  env = cfg.env
  env.scene.num_envs = args.num_envs
  skill_climb_flow.apply_climb_flow(env, riser=args.riser)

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
    f"[climb_flow] envs={env.scene.num_envs} riser={args.riser*1000:.0f}mm "
    f"n_steps={skill_climb_flow.TRAIN_N_STEPS} go_vx={skill_climb_flow.GO_VX} "
    f"trunk_min={skill_climb_flow.TRUNK_MIN*1000:.0f}mm "
    f"upright={skill_climb_flow.UPRIGHT_WEIGHT}/{skill_climb_flow.UPRIGHT_STD}rad "
    f"adv_sigma={skill_climb_flow.ADVANCE_SIGMA*1000:.0f}mm "
    f"iters={agent.max_iterations} episode={env.episode_length_s:.0f}s",
    flush=True,
  )
  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
