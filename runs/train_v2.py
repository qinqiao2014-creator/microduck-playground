"""Variant B: forward-only, narrow command, weaker action-rate penalty.

Rationale: the stock recipe (`Mjlab-Velocity-Flat-MicroDuck`) samples the full
lin +/-0.4 / lat +/-0.3 / yaw +/-1.0 command box from iteration 0. On a 5070 Ti
that recipe plateaus in a "stand still and lean" local optimum: the duck gets
~6.0/step from upright + head-pose + air-time + action-rate smoothness, and only
~1.35 from velocity tracking, so never-stepping stays competitive.

Variant B keeps the same task/obs/action contract (61 -> 14) and the same PPO
hyper-parameters; it only makes the *command distribution* easier: forward only,
0.05-0.25 m/s, no lateral/yaw, no standing envs, and a weaker action-rate
penalty so the gait is not priced out.

Everything still starts from a randomly initialised policy -- this is a
curriculum on the task, not a warm start.
"""

import dataclasses

import mjlab_microduck.tasks  # noqa: F401  (populate the task registry)
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab_microduck.tasks import microduck_velocity_env_cfg as vel

TASK = "Mjlab-Velocity-Flat-MicroDuck"


def main() -> None:
  cfg = TrainConfig.from_task(TASK)

  env = cfg.env
  env.scene.num_envs = 4096

  cmd = env.commands["twist"]
  cmd.ranges.lin_vel_x = (0.05, 0.25)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 0.0
  cmd.rel_heading_envs = 0.0

  # Pin the action-rate penalty to a mild constant instead of the -0.1 -> -1.0
  # ramp that ends up dominating the tracking term.
  env.rewards["action_rate_l2"].weight = -0.3
  env.curriculum.pop("action_rate_weight", None)

  agent = cfg.agent
  agent.max_iterations = 8000
  agent.save_interval = 100
  agent.seed = 7
  agent.logger = "tensorboard"
  agent.experiment_name = "velocity_v2"
  agent.run_name = "forward_only"

  print(f"[v2] num_envs={env.scene.num_envs} "
        f"vx={cmd.ranges.lin_vel_x} vy={cmd.ranges.lin_vel_y} "
        f"wz={cmd.ranges.ang_vel_z} standing={cmd.rel_standing_envs} "
        f"action_rate={env.rewards['action_rate_l2'].weight}", flush=True)

  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
