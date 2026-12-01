"""Variant C: running-task reward weights + velocity tracking objective.

Why the previous attempts stalled
---------------------------------
`Mjlab-Velocity-Flat-MicroDuck` (v1) and my narrow-command variant (v2) both
plateaued in the same "stand still and lean forward" local optimum.  Dumping
the per-term episode rewards explains it exactly:

    head_pose_tracking  +1.87   (free -- track a tiny head command)
    upright             +1.84   (free -- stay level)
    pose                +0.75   (free -- hold the HOME joint pose = don't step)
    air_time            +0.49
    ------------------------------------------------
    track_linear        +1.63   (of 2.0 possible, and walking only adds ~0.4)

So roughly 4.4 reward units are collected by simply standing still, while an
actual gait is worth well under one extra unit.  PPO is not broken; the
objective genuinely prefers standing.

What the shipped fast-running policy uses instead
-------------------------------------------------
`Mjlab-Running-Flat-MicroDuck` is the task the repo's released walking/running
policy was trained from scratch on, and it re-tunes exactly those terms:

    pose 0.15 | upright 0.75 | action_rate -0.02 | air_time 0 | head_pose 0
    + forward_progress (weight 5.0, linear in body-forward speed)

with the same 61 -> 14 network and PPO hyper-parameters.

Variant C takes those proven reward weights but keeps a *velocity tracking*
objective instead of an unbounded forward-progress one, because a pure
forward-progress term rewards moving even when the command is zero -- i.e. the
running task can never stand still on command.  Tracking gives us both:
command 0 -> stand, command > 0 -> walk, from one policy, still from scratch.

Only the command box is narrowed (forward only, no lateral, no yaw) so the
duck learns a forward gait before it has to learn turning too.
"""

import math
import os

import mjlab_microduck.tasks  # noqa: F401  (populate the task registry)
from mjlab.scripts.train import TrainConfig, launch_training

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
  cfg = TrainConfig.from_task(TASK)

  env = cfg.env
  env.scene.num_envs = 4096

  # --- objective: track the commanded velocity (this is what makes cmd=0 stand)
  env.rewards["forward_progress"].weight = 0.0
  env.rewards["track_linear_velocity"].weight = 3.0
  env.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.05)
  env.rewards["track_angular_velocity"].weight = 1.0

  # --- command box: forward only, walking speeds, a real standing bucket
  cmd = env.commands["twist"]
  cmd.ranges.lin_vel_x = (0.10, 0.35)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 0.20
  cmd.rel_heading_envs = 0.0
  cmd.rel_turn_in_place_envs = 0.0
  # The running task widens the command box over time for max speed; we hold the
  # walking box fixed instead.
  env.curriculum.pop("running_speed_range", None)

  agent = cfg.agent
  agent.max_iterations = int(os.environ.get("MICRODUCK_V3_ITERS", "6000"))
  agent.save_interval = 100
  agent.seed = 42
  agent.logger = "tensorboard"
  agent.experiment_name = "velocity_v3"
  agent.run_name = os.environ.get("MICRODUCK_V3_RUN", "walk_stand")

  if os.environ.get("MICRODUCK_V3_SMOKE") == "1":
    env.scene.num_envs = 64
    agent.run_name = "smoke"

  print(
    f"[v3] num_envs={env.scene.num_envs} "
    f"vx={cmd.ranges.lin_vel_x} standing={cmd.rel_standing_envs} "
    f"track_lin_w={env.rewards['track_linear_velocity'].weight} "
    f"track_lin_std={env.rewards['track_linear_velocity'].params['std']:.4f} "
    f"pose_w={env.rewards['pose'].weight} upright_w={env.rewards['upright'].weight} "
    f"head_pose_w={env.rewards['head_pose_tracking'].weight} "
    f"action_rate_w={env.rewards['action_rate_l2'].weight} "
    f"forward_progress_w={env.rewards['forward_progress'].weight}",
    flush=True,
  )

  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
