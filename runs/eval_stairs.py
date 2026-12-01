"""Roll out a stair-stage checkpoint on the exact stair it was trained on, on video.

Same terrain patch as training (`stair_cfg.apply_stair`), so what you see is the
step the policy actually faced -- not a re-built approximation.

Usage:
  python runs/eval_stairs.py --checkpoint <ckpt.pt> --n-steps 1 --riser 0.004 \
      --out runs/eval/s1_side --distance 0.8 --elevation -6 --azimuth 100
"""

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder

import stair_cfg

TASK = "Mjlab-Running-Flat-MicroDuck"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-steps", type=int, default=1)
    ap.add_argument("--riser", type=float, default=0.004)
    ap.add_argument("--vx", type=float, default=0.25)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--distance", type=float, default=0.8)
    ap.add_argument("--elevation", type=float, default=-6.0)
    ap.add_argument("--azimuth", type=float, default=100.0)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--dx", type=float, default=0.05)
    args = ap.parse_args()

    configure_torch_backends()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_env_cfg(TASK, play=True)
    agent_cfg = load_rl_cfg(TASK)
    cfg.scene.num_envs = 1
    cfg.seed = args.seed
    stair_cfg.apply_stair(cfg, play=True, n_steps=args.n_steps,
                          riser=args.riser, num_rows=1)

    cfg.viewer.distance = args.distance
    cfg.viewer.elevation = args.elevation
    cfg.viewer.azimuth = args.azimuth
    cfg.viewer.height = args.height
    cfg.viewer.width = args.width

    cmd = cfg.commands["twist"]
    cmd.ranges.lin_vel_x = (args.vx, args.vx)
    cmd.ranges.lin_vel_y = (args.vy, args.vy)
    cmd.ranges.ang_vel_z = (args.wz, args.wz)
    cmd.rel_standing_envs = 0.0
    cmd.rel_heading_envs = 0.0

    env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode="rgb_array")
    fps = int(round(1.0 / env.step_dt))
    n_steps = int(round(args.seconds * fps))

    # Aim the camera at the step itself.
    robot0 = env.scene["robot"]
    origin = env.scene.env_origins[0].cpu().numpy()
    stair_x = float(origin[0] + stair_cfg.FLAT_LENGTH / 2.0)
    lookat = (stair_x + args.dx, 0.0,
              float(0.03 + args.n_steps * args.riser))
    cfg.viewer.lookat = lookat

    env = VideoRecorder(
        env,
        video_folder=out_dir,
        step_trigger=lambda s: s == 0,
        video_length=n_steps,
        name_prefix=f"s{args.n_steps}",
        disable_logger=True,
    )
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner_cls = load_runner_cls(TASK)
    runner = runner_cls(env, asdict(agent_cfg), device=args.device)
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True,
                map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)

    obs, _ = env.reset()
    robot = env.unwrapped.scene["robot"]
    stair_x_local = stair_x - float(origin[0])  # distance from arena origin

    zs, xs, fell, on_top = [], [], 0, 0
    for i in range(n_steps):
        with torch.no_grad():
            action = policy(obs)
        obs, _, dones, _ = env.step(action)
        pos = robot.data.root_link_pos_w[0].cpu()
        grav = robot.data.projected_gravity_b[0].cpu()
        upright = -float(grav[2])
        h = float(pos[2])
        dx = float(pos[0]) - float(origin[0])
        zs.append(h)
        xs.append(dx)
        if upright < 0.5 or h < 0.05:
            fell += 1
        if dx > stair_x_local + 0.02 and h > 0.10:
            on_top += 1
        if i % fps == 0:
            print(f"t={i/fps:5.1f}s  dx={dx:+.3f}  h={h:.3f}  upright={upright:+.2f}"
                  f"{'  <-- FALLEN' if upright < 0.5 or h < 0.05 else ''}"
                  f"{'  == ON STEP' if dx > stair_x_local + 0.02 and h > 0.10 else ''}",
                  flush=True)

    summary = {
        "checkpoint": str(args.checkpoint),
        "stair": {"n_steps": args.n_steps, "riser_mm": args.riser * 1000},
        "command": {"vx": args.vx, "wz": args.wz},
        "seconds": args.seconds,
        "fps": fps,
        "start_dx": round(xs[0], 3),
        "end_dx": round(xs[-1], 3),
        "step_x_from_origin": round(stair_x_local, 3),
        "max_h": round(max(zs), 3),
        "mean_h": round(sum(zs) / len(zs), 3),
        "fall_fraction": round(fell / n_steps, 3),
        "on_step_fraction": round(on_top / n_steps, 3),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
