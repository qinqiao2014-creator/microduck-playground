"""逐帧解剖 climb 策略的步态：它到底是"交替迈步"还是"双脚同步跳"？

判据来自底模实测（gait_stats.py）：
  left 13 步 / right 14 步, double_support 10.3%, single_support 89.7%
  -> 底模是标准交替步。

这里对 climb 策略做同样的测量，只是地形换成台阶。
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
NFRAME = int(sys.argv[3]) if len(sys.argv) > 3 else 200
OUTP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_dbg10.txt")
OUT = open(OUTP, "w", encoding="utf-8")


def log(m):
  OUT.write(str(m) + "\n")
  OUT.flush()


configure_torch_backends()
cfg = load_env_cfg("Mjlab-Running-Flat-MicroDuck", play=True)
agent_cfg = load_rl_cfg("Mjlab-Running-Flat-MicroDuck")
cfg.scene.num_envs = 1
cfg.seed = 0
sk.apply_climb_rise(cfg, riser=RISER)
cmd = cfg.commands["twist"]
cmd.ranges.lin_vel_x = (sk.GO_VX, sk.GO_VX)
cmd.rel_standing_envs = 0.0
cmd.resampling_time_range = (1e6, 1e6)
cfg.episode_length_s = 8.0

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
layout = sk.layout_of(RISER, 4)
cb = u.command_manager.get_command("twist")

log(f"riser={RISER*1000:.1f}mm  ckpt={CKPT}")
log("t     x_root  z_root | Lx    Lsurf Lz    | Rx    Rsurf Rz    | phase")
rows = []
for i in range(NFRAME):
  cb[:, 0] = sk.GO_VX
  x = sk._root_x(u, rob)
  xyz = sk._feet_xyz(u, fc)
  surf = duck_v8.surface_height(xyz[..., 0], **layout)
  lift = (xyz[..., 2] - (sk.ANKLE_REST_Z + surf)) * 1000
  rz = sk._root_z(u, rob) * 1000
  lx = xyz[0, 0, 0] * 1000
  rx = xyz[0, 1, 0] * 1000
  ls = surf[0, 0] * 1000
  rs = surf[0, 1] * 1000
  lz = xyz[0, 0, 2] * 1000
  rzz = xyz[0, 1, 2] * 1000
  # 单脚支撑：恰好一只脚离地 > 4mm
  l_up = lift[0, 0] > 4
  r_up = lift[0, 1] > 4
  if l_up and not r_up:
    ph = "Lswing"
  elif r_up and not l_up:
    ph = "Rswing"
  elif l_up and r_up:
    ph = "BOTH-AIR"
  else:
    ph = "double"
  rows.append((ph, float(lx), float(rx), float(ls), float(rs),
               float(lift[0, 0]), float(lift[0, 1]), float(x[0]) * 1000, float(rz[0])))
  log(f"{i*0.02:5.2f} {x[0]*1000:7.1f} {rz[0]:7.1f} | {lx:7.1f} {ls:5.1f} {lz:6.1f} "
      f"| {rx:7.1f} {rs:5.1f} {rzz:6.1f} | {ph}")
  with torch.no_grad():
    a = pol(obs)
  obs, _, _, _ = env.step(a)

# --- 汇总 ---
from collections import Counter
c = Counter(r[0] for r in rows)
n = len(rows)
log("\n=== 汇总 ===")
for k in ("Lswing", "Rswing", "double", "BOTH-AIR"):
  log(f"  {k:9s} {c.get(k,0):4d} 帧  {c.get(k,0)/n*100:5.1f}%")
log(f"  单脚支撑比例 (交替) = {(c.get('Lswing',0)+c.get('Rswing',0))/n*100:.1f}%")
log(f"  双脚离地比例 (跳)   = {c.get('BOTH-AIR',0)/n*100:.1f}%")
log(f"  root x: {rows[0][7]:.0f} -> {rows[-1][7]:.0f} mm "
    f"(EDGE={sk.EDGE*1000:.0f})")
log(f"  root z: {rows[0][8]:.1f} -> {rows[-1][8]:.1f} mm "
    f"(flat stance {sk.STAND_TRUNK_Z*1000:.0f})")

# 脚在踏面上停留的级数
lvl_l = [r[3] / (RISER * 1000) for r in rows]
lvl_r = [r[4] / (RISER * 1000) for r in rows]
log(f"  左脚最高踏面级 = {max(lvl_l):.2f}, 右脚最高 = {max(lvl_r):.2f}")
log(f"  两脚同级(same tread)帧数 = {sum(1 for r in rows if abs(r[3]-r[4]) < 1e-6)} / {n}")
log("DONE")
OUT.close()
print(OUTP)
