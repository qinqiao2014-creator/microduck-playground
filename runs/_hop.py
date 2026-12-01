"""双脚同时离地时，到底离了多高？6mm 的阈值可能把脚踝浮动算成了"跳"。

判据：一次真正的跳，最低那只脚也会离地 15mm 以上；脚踝正常浮动只有 5-8mm。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataclasses import asdict  # noqa: E402

import torch  # noqa: E402

import mjlab_microduck.tasks  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402

import duck_v8  # noqa: E402
import skill_climb_rise as sk  # noqa: E402

CKPT = sys.argv[1]
RISER = float(sys.argv[2]) if len(sys.argv) > 2 else 0.006
NE = int(sys.argv[3]) if len(sys.argv) > 3 else 32
NS = int(sys.argv[4]) if len(sys.argv) > 4 else 250
OUTP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_hop.txt")


def log(m):
  with open(OUTP, "a", encoding="utf-8") as f:
    f.write(str(m) + "\n")


configure_torch_backends()
cfg = load_env_cfg("Mjlab-Running-Flat-MicroDuck", play=True)
agent_cfg = load_rl_cfg("Mjlab-Running-Flat-MicroDuck")
cfg.scene.num_envs = NE
cfg.seed = 0
sk.apply_climb_rise(cfg, riser=RISER)
cmd = cfg.commands["twist"]
cmd.ranges.lin_vel_x = (sk.GO_VX, sk.GO_VX)
cmd.rel_standing_envs = 0.0
cmd.resampling_time_range = (1e6, 1e6)
cfg.episode_length_s = NS * 0.02 + 1.0

env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = load_runner_cls("Mjlab-Running-Flat-MicroDuck")(env, asdict(agent_cfg),
                                                         device="cuda:0")
runner.load(CKPT, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = runner.get_inference_policy(device="cuda:0")

obs, _ = env.reset()
u = env.unwrapped
fc = sk.SceneEntityCfg("robot", body_names=sk.FOOT_BODIES)
layout = sk.layout_of(RISER, 4)
cb = u.command_manager.get_command("twist")

open(OUTP, "w").close()
log(f"ckpt={os.path.basename(CKPT)} riser={RISER*1000:.0f}mm envs={NE} steps={NS}")
mins = []
for i in range(NS):
  cb[:, 0] = sk.GO_VX
  with torch.no_grad():
    a = pol(obs)
  obs, _, _, _ = env.step(a)
  xyz = sk._feet_xyz(u, fc)
  surf = duck_v8.surface_height(xyz[..., 0], **layout)
  lift = (xyz[..., 2] - (sk.ANKLE_REST_Z + surf)) * 1000
  m = lift.min(dim=1).values
  mins.append(m.cpu())

v = torch.cat(mins)
n = v.numel()
log("\n=== 最低那只脚的离地高度分布（mm）===")
for lo, hi in [(0, 2), (2, 6), (6, 10), (10, 15), (15, 25), (25, 1e9)]:
  c = ((v >= lo) & (v < hi)).float().mean().item() * 100
  log(f"  [{lo:>3.0f},{hi if hi < 1e9 else 999:>4.0f}) mm : {c:5.1f}%")
log(f"\n  两脚都在 6mm 以上的帧: {(v > 6).float().mean()*100:.1f}%")
log(f"  两脚都在 15mm 以上的帧(真跳): {(v > 15).float().mean()*100:.1f}%")
log(f"  两脚都在 25mm 以上的帧: {(v > 25).float().mean()*100:.1f}%")
log(f"  分位: p50 {v.median():.1f}  p90 {v.quantile(0.9):.1f}  "
    f"p99 {v.quantile(0.99):.1f}  max {v.max():.1f}")
log("DONE")
print(OUTP)
