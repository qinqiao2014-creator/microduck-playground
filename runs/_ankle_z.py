"""实测 ANKLE_REST_Z：脚真正踩在地上时，ankle body 的 z 是多少？

skill_climb_rise.ANKLE_REST_Z = 0.0260 是"脚踩地时踝相对支撑面的高度"，
所有 lift = z - (ANKLE_REST_Z + surf) 都依赖它。如果它偏小，站在地上的脚
会被判成"悬空"，stance/swing 类奖励全废 —— 这和当初 STAND_TRUNK_Z 错 14 mm
是同一类错误，代价是八个版本白跑。

方法：干净底模在平地走，脚落地时的 z 中位数 = 真实值。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataclasses import asdict  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import mjlab_microduck.tasks  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402

CKPT = sys.argv[1] if len(sys.argv) > 1 else (
    "logs/rsl_rl/velocity_v4/2026-11-02_23-08-21_walk_stand_finetune/model_6798.pt")
VX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.08
NFRAME = int(sys.argv[3]) if len(sys.argv) > 3 else 400

configure_torch_backends()
cfg = load_env_cfg("Mjlab-Running-Flat-MicroDuck", play=True)
agent_cfg = load_rl_cfg("Mjlab-Running-Flat-MicroDuck")
cfg.scene.num_envs = 4
cfg.seed = 0
cmd = cfg.commands["twist"]
cmd.ranges.lin_vel_x = (VX, VX)
cmd.ranges.lin_vel_y = (0.0, 0.0)
cmd.ranges.ang_vel_z = (0.0, 0.0)
cmd.rel_standing_envs = 0.0
cmd.resampling_time_range = (1e6, 1e6)
cfg.episode_length_s = 20.0

env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = load_runner_cls("Mjlab-Running-Flat-MicroDuck")(env, asdict(agent_cfg),
                                                         device="cuda:0")
runner.load(CKPT, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = runner.get_inference_policy(device="cuda:0")

obs, _ = env.reset()
u = env.unwrapped
rob = u.scene["robot"]
body_names = list(rob.body_names)
print("body names with ankle/foot:", [b for b in body_names if "ankle" in b or "foot" in b])
li = body_names.index("ankle_left")
ri = body_names.index("ankle_right")

zs = []
for i in range(NFRAME):
  with torch.no_grad():
    a = pol(obs)
  obs, _, _, _ = env.step(a)
  z = rob.data.body_link_pose_w[:, [li, ri], 2].cpu().numpy()
  zs.append(z)
zs = np.stack(zs)  # (T, 4env, 2)
print("shape", zs.shape)

for e in range(zs.shape[1]):
  for f, nm in enumerate(("left", "right")):
    col = zs[:, e, f] * 1000
    # 落地帧 = 该脚高度的低分位（底部 20%）
    low = col < np.percentile(col, 20)
    med_low = float(np.median(col[low]))
    print(f"env{e} {nm:5s}: min={col.min():7.2f} p10={np.percentile(col,10):7.2f} "
          f"p50={np.median(col):7.2f} max={col.max():7.2f} | "
          f"落地中位 z = {med_low:.2f} mm")

allz = zs.reshape(-1, 2) * 1000
per_foot_low = []
for f in range(2):
  col = allz[:, f]
  per_foot_low.append(float(np.median(col[col < np.percentile(col, 20)])))
print(f"\n=> 实测 ANKLE_REST_Z = {np.mean(per_foot_low)/1000:.4f} m "
      f"(L {per_foot_low[0]:.2f} / R {per_foot_low[1]:.2f} mm)")
print(f"   当前代码里的值 = 0.0260 m")
