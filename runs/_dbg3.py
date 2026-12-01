"""Diagnose: does v11 climb when placed exactly in its training setup?

Runs the same checkpoint under several conditions and prints the root-x trace so
we can tell "policy is broken" apart from "train/deploy mismatch".

  cond A: terrain=stair, n_steps=6  (exactly the training config)
  cond B: terrain=stair, n_steps=2
  cond C: terrain=podium, n_steps=2 (what the state machine uses)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import asdict
import torch

import mjlab_microduck.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

import duck_v8
import skill_climb_flow as sk

TASK = "Mjlab-Running-Flat-MicroDuck"
CKPT = sys.argv[1]
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 300

CONDS = [
    ("A stair/6 (training cfg)", "stair", 6),
    ("B stair/2", "stair", 2),
    ("C podium/2 (state machine)", "podium", 2),
]

configure_torch_backends()

for label, terrain, n_steps in CONDS:
    cfg = load_env_cfg(TASK, play=True)
    ag = load_rl_cfg(TASK)
    cfg.scene.num_envs = 2
    cfg.seed = 0
    sk.apply_climb_flow(cfg, riser=0.012, n_steps=n_steps, terrain=terrain)
    # pin the command: always "GO", never resample
    c = cfg.commands["twist"]
    c.ranges.lin_vel_x = (sk.GO_VX, sk.GO_VX)
    c.rel_standing_envs = 0.0
    c.resampling_time_range = (1e6, 1e6)
    cfg.episode_length_s = 20.0

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
    runner = load_runner_cls(TASK)(env, asdict(ag), device="cuda:0")
    runner.load(CKPT, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    pol = runner.get_inference_policy(device="cuda:0")

    obs, _ = env.reset()
    u = env.unwrapped
    rob = u.scene["robot"]
    fc = sk.SceneEntityCfg("robot", body_names=sk.FOOT_BODIES)
    ids = duck_v8.ankle_indices(u, fc)
    cb = u.command_manager.get_command("twist")
    ox = u.scene.env_origins[:, 0]
    oz = u.scene.env_origins[:, 2]

    print(f"\n=== {label}  edge={sk.EDGE*1000:.0f}mm tread={sk.TREAD*1000:.0f}mm ===")
    print(f"{'k':>4} {'cmd':>6} {'x_mm':>8} {'z_mm':>7} {'feet':>16} {'lv':>3}")
    for k in range(STEPS):
        cb[:, 0] = sk.GO_VX
        with torch.no_grad():
            a = pol(obs)
        obs, _, d, _ = env.step(a)
        if k % 30 == 0 or k < 3:
            rx = rob.data.root_link_pos_w[:, 0] - ox
            rz = rob.data.root_link_pos_w[:, 2] - oz
            fz = rob.data.body_link_pose_w[:, ids, 2] - oz[:, None]
            lv = sk.level_now(u, fc, 0.012, n_steps)
            print(f"{k:>4} {float(cb[0,0]):>6.2f} "
                  f"{float(rx[0])*1000:>+8.1f} {float(rz[0])*1000:>7.1f} "
                  f"{[round(float(v)*1000,1) for v in fz[0]]} {float(lv[0]):>3.0f}")
    del env, runner
    torch.cuda.empty_cache()
