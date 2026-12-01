"""Train a get-up skill that actually uses its legs.

Why this exists rather than just running the stock StandUp task longer
--------------------------------------------------------------------
The stock task's reward can be farmed while lying on the floor:

  Episode_Reward/pose_stand_legs      +1.92   legs in the stand pose -- says
                                              nothing about body orientation
  Episode_Reward/body_pose_tracking   +1.95   curriculum pushes this to 4.0
  Episode_Reward/action_rate_l2       -0.91   curriculum ramps -0.1 -> -1.0

Measured consequence (runs/standup_action_dump.py, side-lying start, inside the
task it was trained on):

  t=0.50  tilt=65.4  z=0.059  leg|a|=0.06  max|a|=3.31
  t=5.50  tilt=67.4  z=0.064  leg|a|=0.06  max|a|=3.45

Every leg command sits at ~0.06 (i.e. "hold the default stand pose") and the
whole output budget is spent on neck_pitch.  The policy holds a stand pose
while lying down and never attempts to rise -- exactly what the state machine
saw.  It is not an observation mismatch, and it is not under-training: 2000
iterations scored 30 % from a fall, 4500 iterations scored 13 %.

So this task keeps the same world and the same 61-dim observation (the state
machine swaps observations freely), and changes only what earns reward:

  * pose_stand_legs / body_pose_tracking / head_pose_tracking -> weight 0
  * action_rate_l2 pinned at -0.05 (no ramp; the config's own comment warns
    that -1.0 is a motion blocker that freezes recovery)
  * the *rise* terms keep their stage-0 strengths: height_stand_sharp 1.0,
    upright_sharp 1.5, standing_composite 3.75, height_stand, upright_linear,
    com_upward_velocity
  * every env starts on the floor (standing_prob 0), weighted to the hard
    poses, with +/-90 deg roll on face-up so dead-on side spawns are covered

Usage:
  python runs/train_getup.py --iters 2500 --run-name v9_getup \
      --resume-run 2026-11-03_11-51-13_v9_standup_scratch --resume-ckpt model_1999.pt
"""

from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mjlab_microduck.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training

TASK = "Mjlab-StandUp-Flat-MicroDuck"

# Rewards that pay for "hold the stand pose" irrespective of whether the duck
# is upright.  Zeroed, not deleted -- the terms stay registered so the config
# stays comparable with the stock task.
#
# Deliberately NOT in this list:
#   height_stand_l1  (-1.80/episode) penalises the trunk being low -- that is a
#                    genuine rise incentive, and it cannot be farmed lying down.
FARMABLE = (
    "pose_stand_legs",
    "body_pose_tracking",
    "head_pose_tracking",
    "head_pose_bias",
    "pose_stand_l1",
    "arrival_damping",
)

# Curricula that either raise the farmable weights or raise the motion penalty.
DROPPED_CURRICULA = (
    "body_pose_tracking_weight",
    "head_pose_bias_weight",
    "arrival_damping_weight",
    "action_rate_weight",
    "torque_rate_weight",
    # keep the sharp rise weights pinned at their stage-0 values instead of
    # annealing them down: this run only has to rise, not to polish a walk
    "height_stand_sharp_weight",
    "upright_sharp_weight",
    "standing_composite_weight",
    # fixed hard start mix instead of the easy->hard ramp
    "ground_state_mix",
)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--iters", type=int, default=2500)
  ap.add_argument("--num-envs", type=int, default=2048)
  ap.add_argument("--lr", type=float, default=4e-4)
  ap.add_argument("--seed", type=int, default=303)
  ap.add_argument("--run-name", default="v9_getup")
  ap.add_argument("--experiment", default="velocity_v9")
  ap.add_argument("--resume-run", default="")
  ap.add_argument("--resume-ckpt", default="")
  args = ap.parse_args()

  cfg = TrainConfig.from_task(TASK)
  cfg.env.scene.num_envs = args.num_envs
  cfg.env.episode_length_s = 6.0

  for name in FARMABLE:
    if name in cfg.env.rewards:
      cfg.env.rewards[name].weight = 0.0
  for name in DROPPED_CURRICULA:
    cfg.env.curriculum.pop(name, None)

  # motion is the whole point of this skill: keep the penalty tiny and constant
  cfg.env.rewards["action_rate_l2"].weight = -0.05

  gs = cfg.env.events["set_ground_state"].params
  gs.update(
      face_down_prob=0.35,
      face_up_prob=0.40,
      sitting_prob=0.25,
      standing_prob=0.0,          # nothing to learn from starting upright
      face_up_roll_max=math.pi / 2,   # includes dead-on side-lying spawns
      prone_z_min=0.05,
      prone_z_max=0.09,
  )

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

  print(f"[getup] envs={cfg.env.scene.num_envs} iters={agent.max_iterations} "
        f"episode={cfg.env.episode_length_s:.0f}s "
        f"action_rate={cfg.env.rewards['action_rate_l2'].weight} "
        f"starts={gs}", flush=True)
  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
