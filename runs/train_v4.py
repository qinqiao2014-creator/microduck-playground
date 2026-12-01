"""Variant D: v3 walking recipe + the head-droop fix restored.

v3 zeroed `head_pose_tracking` (inherited from the running task) to stop the
policy from farming posture reward while standing.  That fixed the gait but
left the four neck joints with *no* objective at all, so the 280 g head
(~38% of robot mass) simply sagged under gravity -- the head visibly points at
the floor.

The repository already documented this exact failure and its fix
(see `microduck_velocity_env_cfg.py`, "Head droop fix (2026-08-20)"):

  * `head_pose_tracking` (weight 2.0, std 0.5) -- keeps the neck near the
    commanded small head pose. Deliberately loose: a 280 g head must oscillate
    while stepping, and a tight instantaneous tolerance taxes walking so much
    that the policy stops walking altogether (documented run 5yay13u4).
  * `head_pose_bias` (L1 on a 1 s EMA of the head error, ramped 0 -> 3.0 by
    iteration 1500) -- prices only the *DC* sag, which IS escapable by biasing
    the neck command up. At the optimum it costs a walking policy nothing.

So the head fix is restored exactly as the repo intends, while the leg-related
weights stay in the v3 (walking-capable) configuration.
"""

import math
import os

import mjlab_microduck.tasks  # noqa: F401  (populate the task registry)
from mjlab.managers import CurriculumTermCfg
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import NUM_STEPS_PER_ENV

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
  env.curriculum.pop("running_speed_range", None)

  # --- head: restore the repo's documented droop fix
  env.rewards["head_pose_tracking"].weight = 2.0
  env.rewards["head_pose_bias"].weight = 0.0  # ramped by the curriculum below
  env.curriculum["head_pose_bias_weight"] = CurriculumTermCfg(
    func=microduck_mdp.reward_weight,
    params={
      "reward_name": "head_pose_bias",
      "weight_stages": [
        {"step": 0, "weight": 0.0},
        {"step": 600 * NUM_STEPS_PER_ENV, "weight": 1.0},
        {"step": 1000 * NUM_STEPS_PER_ENV, "weight": 2.0},
        {"step": 1500 * NUM_STEPS_PER_ENV, "weight": 3.0},
      ],
    },
  )

  agent = cfg.agent
  agent.max_iterations = int(os.environ.get("MICRODUCK_V4_ITERS", "6000"))
  agent.save_interval = 100
  agent.seed = 42
  agent.logger = "tensorboard"
  agent.experiment_name = "velocity_v4"
  agent.run_name = os.environ.get("MICRODUCK_V4_RUN", "walk_stand_head")

  if os.environ.get("MICRODUCK_V4_SMOKE") == "1":
    env.scene.num_envs = 64
    agent.run_name = "smoke"

  print(
    f"[v4] num_envs={env.scene.num_envs} "
    f"vx={cmd.ranges.lin_vel_x} standing={cmd.rel_standing_envs} "
    f"track_lin_w={env.rewards['track_linear_velocity'].weight} "
    f"head_pose_tracking_w={env.rewards['head_pose_tracking'].weight} "
    f"head_pose_bias_w={env.rewards['head_pose_bias'].weight} "
    f"pose_w={env.rewards['pose'].weight} upright_w={env.rewards['upright'].weight} "
    f"action_rate_w={env.rewards['action_rate_l2'].weight}",
    flush=True,
  )

  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
