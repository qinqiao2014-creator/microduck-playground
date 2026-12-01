"""Variant 6: migrate the walking policy onto a staircase, starting absurdly low.

This is the "slow migration" stage the user asked for.  Nothing about the
policy interface changes -- 61D observation, 14D joint action, same network, same
PPO hyper-parameters -- so the weights learned on flat ground carry over
directly.  What changes is the world and a single extra reward term:

  * terrain becomes a straight staircase (tread 70 mm = one step of the current
    gait, riser 4 mm at curriculum row 0 rising to 24 mm at row 9)
  * `height_progress` (potential-based d(min(trunk z, 0.35))) pays for climbing
  * 20% of envs are still commanded to 0 m/s, so standing stays trained

Because row 0 is a 4 mm rise -- less than a third of the foot thickness -- the
policy should survive it with essentially no relearning.  The terrain curriculum
then promotes it row by row, which is what makes 24 mm reachable at all.

Run via env vars:
  MICRODUCK_V6_CKPT    checkpoint file to start from (default model_6798.pt)
  MICRODUCK_V6_ITERS   iterations (default 6000)
  MICRODUCK_V6_SMOKE   1 -> 64 envs, 3 iterations
"""

import os

import mjlab_microduck.tasks  # noqa: F401  (populate the task registry)
from mjlab.scripts.train import TrainConfig, launch_training

import stair_cfg

TASK = "Mjlab-Running-Flat-MicroDuck"

BASE_EXPERIMENT = "velocity_v4"
BASE_RUN = "2026-11-02_23-08-21_walk_stand_finetune"


def main() -> None:
  cfg = TrainConfig.from_task(TASK)
  env = cfg.env
  env.scene.num_envs = 4096

  stair_cfg.apply_stair(env, play=False)

  agent = cfg.agent
  agent.max_iterations = int(os.environ.get("MICRODUCK_V6_ITERS", "6000"))
  agent.save_interval = 100
  agent.seed = 44
  agent.logger = "tensorboard"
  agent.experiment_name = BASE_EXPERIMENT
  agent.run_name = os.environ.get("MICRODUCK_V6_RUN", "stair_climb_v6")
  agent.learning_rate = 5e-4

  agent.resume = True
  agent.load_run = BASE_RUN
  agent.load_checkpoint = os.environ.get("MICRODUCK_V6_CKPT", "model_6798.pt")

  if os.environ.get("MICRODUCK_V6_SMOKE") == "1":
    env.scene.num_envs = 64
    agent.max_iterations = 3
    agent.save_interval = 3
    agent.run_name = "smoke"

  cmd = env.commands["twist"]
  print(
    f"[v6] num_envs={env.scene.num_envs} resume={BASE_RUN}/{agent.load_checkpoint}\n"
    f"[v6] stair: tread={stair_cfg.TREAD*1000:.0f}mm "
    f"riser {stair_cfg.RISER_START*1000:.0f}->{stair_cfg.RISER_FINAL*1000:.0f}mm "
    f"x{stair_cfg.N_STEPS} steps, top=+{stair_cfg.N_STEPS*stair_cfg.RISER_FINAL*1000:.0f}mm\n"
    f"[v6] vx={cmd.ranges.lin_vel_x} standing={cmd.rel_standing_envs} "
    f"height_w={env.rewards['height_progress'].weight} "
    f"ceiling={env.rewards['height_progress'].params['ceiling']} "
    f"lr={agent.learning_rate} iters={agent.max_iterations}",
    flush=True,
  )
  launch_training(TASK, cfg)


if __name__ == "__main__":
  main()
