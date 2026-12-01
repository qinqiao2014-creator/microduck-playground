"""探测：单腿"往前伸 + 抬高"能不能同时成立？这是交替迈步的必要条件。"""
import os
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "..", "src", "mjlab_microduck", "robot", "microduck",
                   "scene_walk.xml")
m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
Jn = {m.joint(i).name: i for i in range(m.njnt)}
LF = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_foot")


def set_pose(pose, z=0.20):
    d.qpos[:] = m.qpos0
    d.qpos[0:3] = [0, 0, z]
    d.qpos[3:7] = [1, 0, 0, 0]
    for name, val in pose.items():
        d.qpos[m.jnt_qposadr[Jn[name]]] = val
    mujoco.mj_forward(m, d)
    return d.site_xpos[LF].copy()


base = set_pose({})
print(f"neutral L foot = {base*1000} mm\n")
print("pitch  knee  ankle |   dx       dz      (相对中性, mm)")
print("-" * 58)
rows = []
for pitch in np.radians([-60, -45, -30, -20, -10, 0, 10, 20, 30, 45, 60]):
    for knee in np.radians([-60, -45, -30, -15, 0, 15]):
        for ank in (0.0, -pitch - knee):
            p = set_pose({"left_hip_pitch": pitch, "left_knee": knee,
                          "left_ankle": ank})
            dx = (p[0] - base[0]) * 1000
            dz = (p[2] - base[2]) * 1000
            rows.append((dx, dz, np.degrees(pitch), np.degrees(knee), np.degrees(ank)))
            if dz > 8:
                print(f"{np.degrees(pitch):6.0f} {np.degrees(knee):5.0f} {np.degrees(ank):6.0f} |"
                      f" {dx:+7.1f} {dz:+7.1f}")

print("\n=== 前伸(dx>+25mm) 且 抬高(dz>+15mm) 的姿态 ===")
cand = [r for r in rows if r[0] > 25 and r[1] > 15]
cand.sort(key=lambda r: -r[0])
for dx, dz, p, k, a in cand[:12]:
    print(f"  pitch={p:6.0f} knee={k:5.0f} ankle={a:6.0f} -> dx={dx:+6.1f} dz={dz:+6.1f}")

print(f"\n满足条件的姿态数: {len(cand)} / {len(rows)}")
# 只看"脚掌朝下"合理姿态：ankle 补偿使脚底近似水平
print("\n=== 前伸能力上限（脚底水平、可踩踏的姿势）===")
for pitch in np.radians([-70, -60, -50, -40, -30, -20, -10, 0]):
    p = set_pose({"left_hip_pitch": pitch, "left_knee": 0.0, "left_ankle": -pitch})
    print(f"  pitch={np.degrees(pitch):5.0f} -> dx={(p[0]-base[0])*1000:+6.1f} "
          f"dz={(p[2]-base[2])*1000:+6.1f} mm")
