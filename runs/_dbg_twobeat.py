"""逐帧打印一个 env 的两拍判据状态：t / x / vx / 脚下地表 / 离地 / 单脚 / 双脚 / 站住。

用来回答一个具体问题：判据里的每一项到底在哪一帧成立，而不是看着汇总数字猜。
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
CKPT = ("logs/rsl_rl/velocity_v4/2026-11-05_18-45-10_v67_straight6/"
        "model_500.pt")


def main() -> None:
  configure_torch_backends()
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = 1
  cfg.seed = 0
  sk.apply_climb_rise(cfg, riser=0.006, n_steps=1, clean=True, hold_s=0.5,
                      two_beat=True)
  cfg.events["reset_base"].params["pose_range"]["x"] = (0.170, 0.210)
  cfg.episode_length_s = 6.0

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(TASK)(env, asdict(agent_cfg), device="cuda:0")
  runner.load(CKPT, load_cfg={"actor": True}, strict=True,
              map_location="cuda:0")
  pol = runner.get_inference_policy(device="cuda:0")

  obs, _ = env.reset()
  u = env.unwrapped
  rob = u.scene["robot"]
  fc = sk.SceneEntityCfg("robot", body_names=sk.FOOT_BODIES)
  layout = sk.layout_of(0.006, 1)

  print("   t      x     vx   surfL surfR  liftL liftR lead both sett step "
        "lead_ok")
  for i in range(300):
    with torch.no_grad():
      a = pol(obs)
    obs, _, _, _ = env.step(a)
    st = sk.risen_state(u, fc, 0.006, 1, band=True, two_beat=True)
    x = float(sk._root_x(u, rob)[0]) * 1000
    vx = float(rob.data.root_link_lin_vel_w[0, 0]) * 1000
    xyz = sk._feet_xyz(u, fc)
    surf = duck_v8.surface_height(xyz[..., 0], **layout)
    lift = xyz[..., 2] - (sk.ANKLE_REST_Z + surf)
    lead = sk.lead_only_on_tread(u, fc, 0.006, 1)
    both = sk.both_on_tread(u, fc, 0.006, 1)
    lok = getattr(u, "_lead_ok", None)
    lokv = int(lok[0]) if lok is not None else -1
    mark = "*" if bool(st["settled"][0]) else " "
    print(f"{mark}{i*0.02:5.2f} {x:6.1f} {vx:6.1f}  {float(surf[0,0])*1000:5.1f}"
          f" {float(surf[0,1])*1000:5.1f}  {float(lift[0,0])*1000:5.1f}"
          f" {float(lift[0,1])*1000:5.1f}  {int(lead[0])}    {int(both[0])}    "
          f"{int(st['settled'][0])}    {int(st['steps'][0]):2d}   {lokv}")


if __name__ == "__main__":
  main()
