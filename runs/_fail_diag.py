"""失败诊断：那 11% 到底是怎么输的？

分类：
  fall  = 回合提前结束（fell_over 之类）
  stall = 跑满 5 s 但没上去（超时）
并记录失败回合最终 root 位置，看它卡在哪。
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataclasses import asdict  # noqa: E402

import numpy as np  # noqa: E402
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
ENVS = int(sys.argv[3]) if len(sys.argv) > 3 else 96
SECONDS = float(sys.argv[4]) if len(sys.argv) > 4 else 60.0

configure_torch_backends()
cfg = load_env_cfg("Mjlab-Running-Flat-MicroDuck", play=True)
agent_cfg = load_rl_cfg("Mjlab-Running-Flat-MicroDuck")
cfg.scene.num_envs = ENVS
cfg.seed = 0
sk.apply_climb_rise(cfg, riser=RISER)
cmd = cfg.commands["twist"]
cmd.ranges.lin_vel_x = (sk.GO_VX, sk.GO_VX)
cmd.rel_standing_envs = 0.0
cmd.resampling_time_range = (1e6, 1e6)

env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = load_runner_cls("Mjlab-Running-Flat-MicroDuck")(env, asdict(agent_cfg),
                                                         device="cuda:0")
runner.load(CKPT, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = runner.get_inference_policy(device="cuda:0")

obs, _ = env.reset()
u = env.unwrapped
rob = u.scene["robot"]
fc = sk.SceneEntityCfg("robot", body_names=sk.FOOT_BODIES)
layout = sk.layout_of(RISER, sk.TRAIN_N_STEPS)
ep_len = float(u.max_episode_length) * float(getattr(u, "step_dt", 0.02))
print(f"episode limit = {ep_len:.2f} s, envs={ENVS}")

prev_buf = u.episode_length_buf.clone()
run_len = torch.zeros(ENVS, device="cuda:0")
recs = []

n = int(SECONDS / float(getattr(u, "step_dt", 0.02)))
for i in range(n):
  with torch.no_grad():
    a = pol(obs)
  obs, _, _, _ = env.step(a)
  run_len += 1
  fresh = u.episode_length_buf < prev_buf
  if bool(fresh.any()):
    idx = torch.nonzero(fresh).squeeze(-1)
    x = sk._root_x(u, rob)
    z = sk._root_z(u, rob)
    xyz = sk._feet_xyz(u, fc)
    surf = duck_v8.surface_height(xyz[..., 0], **layout)
    feet_up = (surf.min(dim=1).values >= 0.5 * RISER)
    for j in idx.tolist():
      dur = float(run_len[j]) * float(getattr(u, "step_dt", 0.02))
      recs.append({
          "dur": dur,
          "x": float(x[j] - sk.EDGE) * 1000,
          "z": float(z[j]) * 1000,
          "ok": bool(feet_up[j]),
      })
      run_len[j] = 0
    prev_buf = u.episode_length_buf.clone()

ok = [r for r in recs if r["ok"]]
bad = [r for r in recs if not r["ok"]]
print(f"\n回合数 {len(recs)}  成功 {len(ok)} ({len(ok)/max(1,len(recs))*100:.1f}%)  "
      f"失败 {len(bad)}")

cat = Counter()
for r in bad:
  if r["dur"] >= ep_len * 0.95:
    cat["stall (跑满时间没上去)"] += 1
  else:
    cat["fall (中途摔了)"] += 1
print("\n=== 失败分类 ===")
for k, v in cat.most_common():
  print(f"  {k:28s} {v:5d}  {v/len(bad)*100:5.1f}%")

if bad:
  bx = np.array([r["x"] for r in bad])
  bz = np.array([r["z"] for r in bad])
  bd = np.array([r["dur"] for r in bad])
  print(f"\n失败回合 root x (相对 EDGE, mm): "
        f"p10={np.percentile(bx,10):+7.0f} p50={np.median(bx):+7.0f} "
        f"p90={np.percentile(bx,90):+7.0f}")
  print(f"失败回合 root z: p10={np.percentile(bz,10):6.1f} "
        f"p50={np.median(bz):6.1f} p90={np.percentile(bz,90):6.1f} mm")
  print(f"失败回合时长:  p10={np.percentile(bd,10):5.2f} "
        f"p50={np.median(bd):5.2f} p90={np.percentile(bd,90):5.2f} s")

if ok:
  ox = np.array([r["x"] for r in ok])
  print(f"成功回合 root x: p10={np.percentile(ox,10):+7.0f} "
        f"p50={np.median(ox):+7.0f} p90={np.percentile(ox,90):+7.0f} mm")
