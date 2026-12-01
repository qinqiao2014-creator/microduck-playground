"""正向运动学探测：两脚在 x 方向最多能错开多少？

回答一个核心问题：MicroDuck 的两条腿根在同一个 x 上（y=+-17.5mm），
但它有 left_hip_yaw / right_hip_yaw 关节（-25deg..+30deg）。
yaw 可以让一只脚往前、一只脚往后 —— 这就是人类式交替迈步的关键自由度。

这个脚本不训练、不渲染，纯 FK：设定关节角 -> mj_forward -> 读 site 位置。
"""
import os
import sys
import itertools

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "..", "src", "mjlab_microduck", "robot", "microduck",
                   "scene_walk.xml")

m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)

Jn = {m.joint(i).name: i for i in range(m.njnt)}
LF = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
RF = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
print("joints:", [n for n in Jn if "hip" in n or "knee" in n or "ankle" in n])
print("site ids", LF, RF)

# 关节角范围
rng = {}
for n in ("left_hip_yaw", "right_hip_yaw", "left_hip_roll", "right_hip_roll",
          "left_hip_pitch", "right_hip_pitch", "left_knee", "right_knee",
          "left_ankle", "right_ankle"):
    j = m.joint(Jn[n])
    rng[n] = (float(j.range[0]), float(j.range[1]))
    print(f"{n:16s} range = {np.degrees(j.range[0]):7.1f} .. {np.degrees(j.range[1]):7.1f} deg")


def set_pose(pose):
    d.qpos[:] = m.qpos0
    d.qpos[0:3] = [0.0, 0.0, 0.20]   # trunk 抬高一点免得脚穿地
    d.qpos[3:7] = [1, 0, 0, 0]
    for name, val in pose.items():
        d.qpos[m.jnt_qposadr[Jn[name]]] = val
    mujoco.mj_forward(m, d)
    return d.site_xpos[LF].copy(), d.site_xpos[RF].copy()


z0 = set_pose({})[0][2]
print(f"\nneutral ankle site z = {z0*1000:.1f} mm")

# --- 1. 只动 hip_yaw：看两脚 x 能否错开 ---
print("\n=== hip_yaw sweep (左右反相) ===")
best = None
for a in np.linspace(0, np.radians(30), 13):
    lp, rp = set_pose({"left_hip_yaw": a, "right_hip_yaw": -a})
    dx = (lp[0] - rp[0]) * 1000
    dy = (lp[1] - rp[1]) * 1000
    print(f"  yaw={np.degrees(a):5.1f}deg  Lx-Rx={dx:7.1f}mm  Ly-Ry={dy:7.1f}mm  "
          f"Lz={lp[2]*1000:6.1f} Rz={rp[2]*1000:6.1f}")
    if best is None or abs(dx) > abs(best[0]):
        best = (dx, a)
print(f"  -> 纯 yaw 最大 x 错开 {best[0]:.1f} mm @ {np.degrees(best[1]):.0f} deg")

# --- 2. yaw + pitch 全组合搜索：最大化 x 错开，同时两脚都在可行高度 ---
print("\n=== yaw + pitch + knee 组合搜索 ===")
best = None
for yaw_l, yaw_r in itertools.product([0, .1, .2, .3, .4, .5], repeat=2):
    for pl in np.linspace(-0.6, 0.9, 7):
        for pr in np.linspace(-0.6, 0.9, 7):
            for kl in np.linspace(-1.0, 0.2, 4):
                for kr in np.linspace(-1.0, 0.2, 4):
                    lp, rp = set_pose({
                        "left_hip_yaw": yaw_l, "right_hip_yaw": -yaw_r,
                        "left_hip_pitch": pl, "right_hip_pitch": pr,
                        "left_knee": kl, "right_knee": kr,
                        "left_ankle": -(pl + kl), "right_ankle": -(pr + kr),
                    })
                    dx = (lp[0] - rp[0]) * 1000
                    dz = abs(lp[2] - rp[2]) * 1000
                    # 前脚不能低于后脚太多（要在踏面上），高差 < 12mm
                    if dz < 12 and (best is None or dx > best[0]):
                        best = (dx, yaw_l, yaw_r, pl, pr, kl, kr, lp, rp)
if best:
    dx, yl, yr, pl, pr, kl, kr, lp, rp = best
    print(f"  最大 x 错开 = {dx:.1f} mm")
    print(f"    left : yaw={np.degrees(yl):5.1f} pitch={np.degrees(pl):6.1f} knee={np.degrees(kl):6.1f}")
    print(f"    right: yaw={np.degrees(-yr):5.1f} pitch={np.degrees(pr):6.1f} knee={np.degrees(kr):6.1f}")
    print(f"    L foot = {lp*1000} mm")
    print(f"    R foot = {rp*1000} mm")
    print(f"    两脚高差 = {abs(lp[2]-rp[2])*1000:.1f} mm")

# --- 3. 抬脚高度能力：单腿能抬多高 ---
print("\n=== 单腿抬脚高度 ===")
base_l, base_r = set_pose({})
for knee in [-0.2, -0.5, -0.8, -1.1, -1.4]:
    for pitch in [-0.3, 0.0, 0.3]:
        lp, rp = set_pose({"left_knee": knee, "left_hip_pitch": pitch,
                           "left_ankle": -(knee + pitch)})
        print(f"  knee={np.degrees(knee):6.1f} pitch={np.degrees(pitch):5.1f} "
              f"-> 左脚 z={lp[2]*1000:6.1f} mm (相对中性 {(lp[2]-base_l[2])*1000:+6.1f}) "
              f" 前后 x={(lp[0]-base_l[0])*1000:+6.1f}")
