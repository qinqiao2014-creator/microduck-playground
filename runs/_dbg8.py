"""What is the policy actually being paid for, step by step?

Prints, per env step: root x / trunk height, and the weighted value of every
active reward term (unscaled, i.e. raw * weight, so they are directly
comparable).  This replaces guessing which of the ~20 terms dominates.

  python runs/_dbg8.py <checkpoint> [riser] [seconds]
"""

from __future__ import annotations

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
CKPT = sys.argv[1]
RISER = float(sys.argv[2]) if len(sys.argv) > 2 else 0.006
SECONDS = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0


def log(f, m):
  f.write(str(m) + "\n")
  f.flush()


def main() -> None:
  configure_torch_backends()
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = 4
  cfg.seed = 0
  sk.apply_climb_rise(cfg, riser=RISER, n_steps=4)
  cmd = cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (sk.GO_VX, sk.GO_VX)
  cmd.rel_standing_envs = 0.0
  cmd.resampling_time_range = (1e6, 1e6)
  cfg.episode_length_s = SECONDS + 0.5

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(TASK)(env, asdict(agent_cfg), device="cuda:0")
  runner.load(CKPT, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  pol = runner.get_inference_policy(device="cuda:0")

  out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_dbg8.txt")
  with open(out_path, "w", encoding="utf-8") as f:
    obs, _ = env.reset()
    u = env.unwrapped
    rob = u.scene["robot"]
    fc = sk.SceneEntityCfg("robot", body_names=sk.FOOT_BODIES)
    log(f, f"ckpt={CKPT} riser={RISER*1000:.0f}mm EDGE={sk.EDGE*1000:.0f}")
    log(f, f"success_x = {sk.EDGE + sk.SUCCESS_FRAC*sk.TREAD - 0.010:.3f} m "
           f"(= {sk.EDGE*1000 + sk.SUCCESS_FRAC*sk.TREAD*1000 - 10:.0f} mm local)")

    terms = u.reward_manager._term_names
    for step in range(int(SECONDS / u.step_dt)):
      with torch.no_grad():
        a = pol(obs)
      obs, rew, _, _ = env.step(a)
      wx = float(rob.data.root_link_pos_w[0, 0]) * 1000
      ox = float(u.scene.env_origins[0, 0]) * 1000
      yaw = float(rob.data.root_link_quat_w[0, 3])  # w component only, sanity
      x = sk._root_x(u, rob)[0].item() * 1000
      z = sk._root_z(u, rob)[0].item() * 1000
      pairs = dict(u.reward_manager.get_active_iterable_terms(0))
      vals = []
      for name in terms:
        v = pairs.get(name)
        if v is None:
          continue
        v = v[0] if isinstance(v, (list, tuple)) else v
        try:
          v = float(v)
        except (TypeError, ValueError):
          continue
        vals.append((name, v))
      vals.sort(key=lambda kv: -abs(kv[1]))
      top = "  ".join(f"{n}={v:+.2f}" for n, v in vals[:6])
      log(f, f"t={step:02d} x={x:6.1f} wx={wx:7.1f} o={ox:7.1f} qw={yaw:+.2f} z={z:6.1f} r={float(rew[0]):+.3f} | {top}")
    log(f, "DONE")


if __name__ == "__main__":
  main()
