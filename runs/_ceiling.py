"""How high can this duck actually stand, one riser up?

Question it answers: at 12 mm the climbing models never got the trunk past
127 mm, so every "body is on the tread" test failed.  Is that a kinematic
ceiling (legs cannot extend that far) or a policy/training failure?

Method: put the plain WALK/STAND model -- which has no interest in stairs -- on
tread 1 with a zero velocity command, at several riser heights, and measure the
trunk height it settles at.  If the trunk reaches 126 + riser, the geometry is
fine and the climb reward is what is wrong.  If it stalls near 126, the legs
genuinely cannot do it and the riser has to stay small.

  python runs/_ceiling.py --checkpoint <walk model> [--riser 0.006 0.012 ...]
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

import skill_climb_rise as sk

TASK = "Mjlab-Running-Flat-MicroDuck"


def run(riser: float, ckpt: str, envs: int, seconds: float) -> str:
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = envs
  cfg.seed = 0
  sk.apply_climb_rise(cfg, riser=riser, n_steps=4)
  # zero command: this is the stand model, asked only to hold its pose
  cmd = cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (0.0, 0.0)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 1.0
  cmd.resampling_time_range = (1e6, 1e6)
  cfg.episode_length_s = seconds
  # spawn ON tread 1, dead centre, at the height a duck on the flat would be
  pose = cfg.events["reset_base"].params["pose_range"]
  pose["x"] = (sk.EDGE + 0.5 * sk.TREAD - 0.004, sk.EDGE + 0.5 * sk.TREAD + 0.004)
  pose["z"] = (sk.STAND_TRUNK_Z + riser - 0.004, sk.STAND_TRUNK_Z + riser + 0.004)
  cfg.events["reset_base"].params["velocity_range"] = {
      "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
      "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
  }
  cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(TASK)(env, asdict(agent_cfg), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  pol = runner.get_inference_policy(device="cuda:0")

  obs, _ = env.reset()
  u = env.unwrapped
  rob = u.scene["robot"]
  z_hist: list[torch.Tensor] = []
  x_hist: list[torch.Tensor] = []
  for _ in range(int(seconds / u.step_dt)):
    with torch.no_grad():
      a = pol(obs)
    obs, _, _, _ = env.step(a)
    z_hist.append(sk._root_z(u, rob).clone())
    x_hist.append(sk._root_x(u, rob).clone())

  z = torch.stack(z_hist)  # (T, n)
  x = torch.stack(x_hist)
  # settle window: last half, so the transients of the spawn drop do not count
  half = z.shape[0] // 2
  zs = z[half:]
  zsmed = zs.median(dim=0).values * 1000
  drift = (x[-1] - x[0]) * 1000
  return (f"  riser={riser*1000:4.0f}mm  target trunk={(sk.STAND_TRUNK_Z+riser)*1000:5.1f}mm  "
          f"settled trunk median={float(zsmed.median()):5.1f}mm "
          f"(min {float(zsmed.min()):5.1f} max {float(zsmed.max()):5.1f})  "
          f"x drift median={float(drift.median()):+6.1f}mm")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--riser", type=float, nargs="+",
                  default=[0.006, 0.012, 0.018, 0.024])
  ap.add_argument("--envs", type=int, default=8)
  ap.add_argument("--seconds", type=float, default=4.0)
  args = ap.parse_args()
  configure_torch_backends()
  out = [f"walk/stand model on tread 1: {args.checkpoint}"]
  for r in args.riser:
    try:
      out.append(run(r, args.checkpoint, args.envs, args.seconds))
      print(out[-1], flush=True)
    except Exception as exc:  # noqa: BLE001
      out.append(f"  riser={r*1000:.0f}mm FAILED: {exc}")
      print(out[-1], flush=True)
  with open("_ceiling.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")


if __name__ == "__main__":
  main()
