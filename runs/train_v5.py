"""Variant 5: short fine-tune of v4 -- un-shrink the step.

v4 finished 6000 iterations under a schedule that ramps `action_rate_l2` to
-0.10.  That term did its job (the policy stopped twitching, episode length
went to 599/600) but it overshot: the cheapest way for PPO to satisfy it is
to stop lifting the feet, so by iteration 4000 the gait had collapsed into a
~9 mm shuffle with only ~67% single support.  More iterations will not fix
this -- small steps *are* the optimum of that objective.

So this is a reward-weight change on top of the trained policy, not a restart:
observations (61), actions (14), network and PPO hyper-parameters are
unchanged, and the weights being loaded came from a pure random initialisation.

Changes vs v4:
  * action_rate_l2 curriculum removed and frozen at -0.06 (was -0.10)
  * air_time 0.0 -> 1.5  (pays for real flight phases, window 0.125-0.3 s)
  * foot_slip -0.05 -> -0.12  (contact slip measured ~0.10 m/s, too high)
  * head_pose_tracking 2.0 -> 1.0  (static sag is already priced by
    head_pose_bias at 3.0; per-frame exact tracking just taxes the legs)
  * head_pose_bias held constant at 3.0 (no ramp -- already converged)

Run via env vars:
  MICRODUCK_V5_CKPT   checkpoint file name to resume from (default model_6000.pt)
  MICRODUCK_V5_ITERS  number of fine-tune iterations (default 800)
  MICRODUCK_V5_SMOKE  1 -> 64 envs, 3 iterations
"""

import math
import os

import mjlab_microduck.tasks  # noqa: F401  (populate the task registry)
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab_microduck.tasks.microduck_velocity_env_cfg import NUM_STEPS_PER_ENV

TASK = "Mjlab-Running-Flat-MicroDuck"

# v4 run that produced the policy we continue from.  The experiment name has to
# stay `velocity_v4` so the loader can find the checkpoint; the new run gets its
# own timestamped directory, nothing is overwritten.
BASE_EXPERIMENT = "velocity_v4"
BASE_RUN = "2026-11-02_18-14-12_walk_stand_head"


def main() -> None:
  cfg = TrainConfig.from_task(TASK)

  env = cfg.env
  env.scene.num_envs = 4096

  # --- objective: unchanged from v4, this is what makes cmd=0 stand still
  env.rewards["forward_progress"].weight = 0.0
  env.rewards["track_linear_velocity"].weight = 3.0
  env.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.05)
  env.rewards["track_angular_velocity"].weight = 1.0

  # --- same command box as v4 (forward only + 20% standing)
  cmd = env.commands["twist"]
  cmd.ranges.lin_vel_x = (0.10, 0.35)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 0.20
  cmd.rel_heading_envs = 0.0
  cmd.rel_turn_in_place_envs = 0.0
  env.curriculum.pop("running_speed_range", None)

  # --- the actual fine-tune: stop punishing the leg swing quite so hard
  env.curriculum.pop("action_rate_weight", None)
  env.rewards["action_rate_l2"].weight = -0.06

  # --- pay for real flight phases instead of shuffle-stepping
  env.rewards["air_time"].weight = 1.5

  # --- contact slip was ~0.10 m/s, roughly 40% of the body speed
  env.rewards["foot_slip"].weight = -0.12

  # --- head: static sag is already priced by head_pose_bias; loosen tracking
  env.rewards["head_pose_tracking"].weight = 1.0
  env.curriculum.pop("head_pose_bias_weight", None)
  env.rewards["head_pose_bias"].weight = 3.0

  agent = cfg.agent
  agent.max_iterations = int(os.environ.get("MICRODUCK_V5_ITERS", "800"))
  agent.save_interval = 100
  agent.seed = 43
  agent.logger = "tensorboard"
  agent.experiment_name = BASE_EXPERIMENT
  agent.run_name = os.environ.get("MICRODUCK_V5_RUN", "walk_stand_finetune")
  agent.learning_rate = 5e-4

  agent.resume = True
  agent.load_run = BASE_RUN
  agent.load_checkpoint = os.environ.get("MICRODUCK_V5_CKPT", "model_6000.pt")

  if os.environ.get("MICRODUCK_V5_SMOKE") == "1":
    env.scene.num_envs = 64
    agent.max_iterations = 3
    agent.save_interval = 3
    agent.run_name = "smoke"

  print(
    f"[v5] num_envs={env.scene.num_envs} resume={BASE_RUN}/{agent.load_checkpoint} "
    f"vx={cmd.ranges.lin_vel_x} standing={cmd.rel_standing_envs} "
    f"action_rate_w={env.rewards['action_rate_l2'].weight} "
    f"air_time_w={env.rewards['air_time'].weight} "
    f"foot_slip_w={env.rewards['foot_slip'].weight} "
    f"head_track_w={env.rewards['head_pose_tracking'].weight} "
    f"head_bias_w={env.rewards['head_pose_bias'].weight} "
    f"lr={agent.learning_rate} iters={agent.max_iterations}",
    flush=True,
  )

  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
