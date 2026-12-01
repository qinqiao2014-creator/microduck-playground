"""Dump what the standup policy actually commands, in its own task.

The FSM found that after falling off the ledge the standup policy emits ~0 for
every leg joint (i.e. "hold the default standing pose") while lying on its
side, and burns all of its effort on neck_pitch.  Two explanations:

  (a) the policy degenerated to "freeze in the stand pose" everywhere, or
  (b) the FSM env feeds it observations it does not recognise.

This script isolates (a) by running the policy inside the task it was trained
on, from a genuinely fallen start, and printing per-joint actions over time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--task", default="Mjlab-StandUp-Flat-MicroDuck")
  ap.add_argument("--seconds", type=float, default=8.0)
  ap.add_argument("--envs", type=int, default=4)
  ap.add_argument("--force-side", action="store_true",
                  help="reset every env lying on its side (what the ledge fall gives)")
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()

  configure_torch_backends()

  cfg = load_env_cfg(args.task, play=True)
  agent_cfg = load_rl_cfg(args.task)
  cfg.scene.num_envs = args.envs
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  from dataclasses import asdict
  runner = load_runner_cls(args.task)(env, asdict(agent_cfg), device=args.device)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True,
              map_location=args.device)
  policy = runner.get_inference_policy(device=args.device).eval()

  u = env.unwrapped
  robot = u.scene["robot"]
  jn = list(robot.joint_names)
  dt = u.step_dt
  obs, _ = env.reset()

  # Force every env into a fallen pose: knock the body over onto its side and
  # let the legs keep whatever they had.  Same "on the ground, legs extended"
  # situation the FSM ends up in.
  print(f"[dump] envs={args.envs} dt={dt:.4f} steps={int(args.seconds/dt)}",
        flush=True)

  if args.force_side:
    # 90 deg of roll away from supine = lying on one side, which is what the
    # ledger fall produces (measured tilt ~61-90 deg).  Spawn just above the
    # ground and let it settle.
    n = args.envs
    q = torch.tensor([0.70710678, 0.0, 0.0, 0.70710678], device=u.device)
    side = torch.stack([q[0] * torch.ones(n, device=u.device),
                        torch.zeros(n, device=u.device),
                        torch.zeros(n, device=u.device),
                        q[3] * torch.ones(n, device=u.device)], dim=1)
    # supine = -90 deg pitch, then roll 90 deg about the body long axis
    s = 2.0 ** -0.5
    supine = torch.tensor([s, s, 0.0, 0.0], device=u.device)
    roll = torch.tensor([s, 0.0, 0.0, s], device=u.device)  # 90 deg about z
    w1, x1, y1, z1 = supine
    w2, x2, y2, z2 = roll
    face_side = torch.tensor([w1 * w2 - z1 * z2, x1 * w2 + y1 * z2,
                              y1 * w2 - x1 * z2, w1 * z2 + z1 * w2],
                             device=u.device)
    u.sim.data.qpos[:, 2] = 0.08
    u.sim.data.qpos[:, 3:7] = face_side.unsqueeze(0)
    u.sim.data.qvel[:, :6] = 0.0
    print(f"[dump] forced side-lying start, quat={face_side.tolist()}", flush=True)

  n = int(args.seconds / dt)
  for step in range(n):
    with torch.no_grad():
      act = policy(obs)
    if step % max(1, int(0.5 / dt)) == 0:
      a = act[0]
      legs = torch.tensor([i for i, k in enumerate(jn) if "hip" in k or "knee" in k
                           or "ankle" in k], device=a.device)
      legan = float(a[legs].abs().mean())
      allmax = float(a.abs().max())
      jp = robot.data.joint_pos[0]
      g = robot.data.projected_gravity_b[0]
      tilt = float(torch.rad2deg(torch.arccos((-g[2]).clamp(-1, 1))))
      z = float(robot.data.root_link_pos_w[0, 2] - u.scene.env_origins[0, 2])
      print(f"[dump] t={step*dt:5.2f} tilt={tilt:5.1f} z={z:+.3f} "
            f"leg|a|={legan:6.2f} max|a|={allmax:6.2f}", flush=True)
    obs, _, dones, _ = env.step(act)

  print("\n[dump] final joint actions (env 0):", flush=True)
  a = act[0].tolist()
  for k, nm in enumerate(jn):
    print(f"   {nm:<16s} act={a[k]:+.2f}", flush=True)


if __name__ == "__main__":
  main()
