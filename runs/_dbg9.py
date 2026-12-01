"""Step-by-step view of the CLIMB geometry: where the feet are, what level the
body reads, and whether the settled/hold state machine ever opens.

The probe reports `longest level-hold = 0.00 s` while `max x past EDGE = +49 mm`,
which cannot both be true unless the hold logic never sees a settled frame.
This prints every input to that verdict so the contradiction can be located.

  python runs/_dbg9.py <checkpoint> [riser] [seconds]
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

import duck_v8
import skill_climb_rise as sk

TASK = "Mjlab-Running-Flat-MicroDuck"
CKPT = sys.argv[1]
RISER = float(sys.argv[2]) if len(sys.argv) > 2 else 0.006
SECONDS = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0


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

  out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_dbg9.txt")
  with open(out_path, "w", encoding="utf-8") as f:
    obs, _ = env.reset()
    u = env.unwrapped
    rob = u.scene["robot"]
    fc = sk.SceneEntityCfg("robot", body_names=sk.FOOT_BODIES)
    log(f, f"ckpt={CKPT} riser={RISER*1000:.0f}mm EDGE={sk.EDGE*1000:.0f}mm "
           f"bar_trunk={(sk.STAND_TRUNK_Z + RISER - 0.008)*1000:.1f}mm "
           f"HOLD={sk.HOLD_S:.2f}s steps={int(sk.HOLD_S/u.step_dt)}")
    log(f, "t  x-EDGE  trunk  lv  settled hold  sL  sR  fxL   fxR   liftL liftR")
    for step in range(int(SECONDS / u.step_dt)):
      with torch.no_grad():
        a = pol(obs)
      obs, rew, _, _ = env.step(a)
      x = (sk._root_x(u, rob)[0].item() - sk.EDGE) * 1000
      z = sk._root_z(u, rob)[0].item() * 1000
      lv = int(sk.level_now(u, fc, RISER, 4)[0].item())
      st = sk.risen_state(u, fc, RISER, 4)
      settled = int(st["settled"][0].item())
      hold = float(st["hold_s"][0].item())
      xyz = sk._feet_xyz(u, fc)
      surf = duck_v8.surface_height(xyz[..., 0], **sk.layout_of(RISER, 4))
      lift = (xyz[..., 2] - (sk.ANKLE_REST_Z + surf)) * 1000
      fx = (xyz[..., 0] - sk.EDGE) * 1000
      log(f, f"{step:2d} {x:6.1f} {z:6.1f} {lv:2d} {settled:5d} {hold:5.2f}  "
             f"{surf[0,0].item()*1000:4.1f} {surf[0,1].item()*1000:4.1f}  "
             f"{fx[0,0].item():6.1f} {fx[0,1].item():6.1f}  "
             f"{lift[0,0].item():5.1f} {lift[0,1].item():5.1f}")
    log(f, "DONE")


if __name__ == "__main__":
  main()
