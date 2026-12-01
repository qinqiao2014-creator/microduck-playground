"""Give the duck eyes: terrain height scan in the policy observations.

The stock MicroDuck recipe deliberately deletes the `height_scan` term that
mjlab adds by default ("the microduck has no body-mounted terrain sensor"), so
the 61D policy is blind: it walks into a step and either gets lucky or grinds
against the riser until the episode times out. That is exactly the 60% we
measured on 2 steps x 12 mm.

This script re-attaches a terrain raycast sensor sized for the duck (not the
1.6 x 1.0 m grid mjlab ships for humanoids) and adds the resulting height field
to the actor observations.

  --smoke   keep 4096 envs, run a few iterations, and print the cost
            (seconds/iteration, VRAM) so the price of vision is known before
            committing hours to a retrain.

NOTE: changing the observation size invalidates every existing checkpoint
(the actor's first layer changes shape). See runs/warmstart_percept.py for the
zero-padded warm start that keeps the walking skill.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.utils.noise import UniformNoiseCfg as Unoise

import stair_cfg

TASK = "Mjlab-Running-Flat-MicroDuck"
BODY = "trunk_base"


def add_terrain_vision(env, size=(0.70, 0.40), resolution=0.05,
                       max_distance=1.0) -> int:
    """Attach a downward grid of rays on the trunk and expose it to the actor.

    The grid is centred on the trunk, so with size 0.70 x 0.40 the policy sees
    0.35 m ahead -- comfortably past the 0.25 m step edge -- at 5 cm resolution,
    which is a third of the foot length. Returns the number of rays.
    """
    sensor = RayCastSensorCfg(
        name="terrain_scan",
        frame=ObjRef(type="body", name=BODY, entity="robot"),
        ray_alignment="yaw",
        pattern=GridPatternCfg(size=size, resolution=resolution),
        max_distance=max_distance,
        exclude_parent_body=True,
        include_geom_groups=(0,),  # terrain only
        debug_vis=False,
    )
    env.scene.sensors = tuple(env.scene.sensors) + (sensor,)

    nx = int(round(size[0] / resolution)) + 1
    ny = int(round(size[1] / resolution)) + 1

    env.observations["actor"].terms["height_scan"] = ObservationTermCfg(
        func=envs_mdp.height_scan,
        params={"sensor_name": "terrain_scan"},
        noise=Unoise(n_min=-0.02, n_max=0.02),
        scale=1.0 / max_distance,
    )
    env.observations["critic"].terms["height_scan"] = ObservationTermCfg(
        func=envs_mdp.height_scan,
        params={"sensor_name": "terrain_scan"},
        scale=1.0 / max_distance,
    )
    return nx * ny


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-steps", type=int, default=1)
    ap.add_argument("--riser", type=float, default=0.012)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", type=float, nargs=2, default=(0.70, 0.40))
    ap.add_argument("--res", type=float, default=0.05)
    ap.add_argument("--run-name", default="v7_percept_smoke")
    ap.add_argument("--experiment", default="velocity_v7")
    ap.add_argument("--resume-run", default="")
    ap.add_argument("--resume-ckpt", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = TrainConfig.from_task(TASK)
    env = cfg.env
    env.scene.num_envs = args.num_envs if not args.smoke else args.num_envs

    stair_cfg.apply_stair(env, play=False, n_steps=args.n_steps,
                          riser=args.riser, num_rows=1)
    n_rays = add_terrain_vision(env, size=tuple(args.size), resolution=args.res,
                                max_distance=1.0)

    agent = cfg.agent
    agent.max_iterations = args.iters
    agent.save_interval = max(1, min(100, agent.max_iterations))
    agent.seed = 77
    agent.logger = "tensorboard"
    agent.experiment_name = args.experiment
    agent.run_name = args.run_name
    agent.learning_rate = args.lr

    if args.resume_run and args.resume_ckpt:
        agent.resume = True
        agent.load_run = args.resume_run
        agent.load_checkpoint = args.resume_ckpt

    print(
        f"[v7] envs={env.scene.num_envs} rays={n_rays} "
        f"grid={args.size[0]:.2f}x{args.size[1]:.2f}@{args.res:.3f}m "
        f"stair={args.n_steps}x{args.riser*1000:.0f}mm iters={agent.max_iterations}",
        flush=True,
    )
    launch_training(TASK, cfg)


if __name__ == "__main__":
    main()
