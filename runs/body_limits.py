"""Measure the physical envelope of the MicroDuck legs (pure CPU MuJoCo).

Everything the stair geometry needs comes from here, so the numbers are not
guesses: leg lengths, how high the foot can be lifted, how far it can reach.
"""
import argparse, json, itertools
from pathlib import Path
import numpy as np
import mujoco

ROBOT_XML = "src/mjlab_microduck/robot/microduck/robot_walk.xml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default=ROBOT_XML)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(args.xml)
    d = mujoco.MjData(m)
    jn = [m.joint(i).name for i in range(m.njnt)]
    def jid(suffix):
        for i, n in enumerate(jn):
            if n == suffix or n.endswith("/" + suffix):
                return i
        raise KeyError(suffix + " in " + str(jn))

    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    if sid < 0:
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "robot/left_foot")
    rid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
    if rid < 0:
        rid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "robot/right_foot")
    if sid < 0:
        sites = [m.site(i).name for i in range(m.nsite)]
        raise SystemExit("left_foot site not found. sites=" + str(sites))

    mujoco.mj_forward(m, d)
    home_foot = d.site_xpos[sid].copy()
    home_rfoot = d.site_xpos[rid].copy()
    footp = d.qpos[0:3].copy()
    hip = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hip_l")] if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hip_l") > 0 else None

    def bodyz(name):
        for cand in (name, "robot/" + name):
            i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cand)
            if i > 0:
                return i
        return -1

    leg_chain = {}
    for nm in ("trunk_base", "hip_l", "upper_leg_left", "leg", "ankle_left"):
        i = bodyz(nm)
        if i > 0:
            leg_chain[nm] = [round(1000 * float(v), 1) for v in d.xpos[i]]
    # world z of each link -> segment drops
    drops = {}
    keys = [k for k in ("hip_l", "upper_leg_left", "leg", "ankle_left") if k in leg_chain]
    for a, b in zip(keys[:-1], keys[1:]):
        drops[f"{a}->{b}_dz_mm"] = round(leg_chain[a][2] - leg_chain[b][2], 1)

    res = {
        "root_z_mm": round(1000 * float(footp[2]), 1),
        "foot_z_mm": round(1000 * float(home_foot[2]), 1),
        "feet_lateral_mm": round(1000 * float(np.linalg.norm(home_foot[:2] - home_rfoot[:2])), 1),
        "foot_box_mm": None,
        "leg_chain_z_mm": leg_chain,
        "leg_drops_mm": drops,
    }

    # Foot collision box size (from the ankle body's geoms).
    ai = bodyz("ankle_left")
    sizes = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == ai and m.geom_contype[g]:
            sizes.append([round(2000 * float(v), 1) for v in m.geom_size[g]])
    res["foot_geom_full_size_mm"] = sizes

    # Sweep the left leg to find the reachable envelope of the foot tip.
    hj, kj, aj = jid("left_hip_pitch"), jid("left_knee"), jid("left_ankle")
    base_q = d.qpos.copy()
    def setj(j, val):
        d.qpos[m.jnt_qposadr[j]] = val
    rng = np.deg2rad
    best = {"lift": -1e9, "fwd": -1e9, "lift_pose": None, "fwd_pose": None}
    for th, ph, ps in itertools.product(rng(range(-90, 91, 5)), rng(range(-90, 91, 5)), rng(range(-40, 41, 20))):
        d.qpos[:] = base_q
        for j, v in ((hj, th), (kj, ph), (aj, ps)):
            lo, hi = m.jnt_range[j]
            if not (lo <= v <= hi):
                break
            setj(j, v)
        else:
            mujoco.mj_forward(m, d)
            rel = d.site_xpos[sid] - home_foot
            if rel[2] > best["lift"]:
                best["lift"] = float(rel[2]); best["lift_pose"] = (th, ph, ps)
            if rel[1] > best["fwd"]:
                best["fwd"] = float(rel[1]); best["fwd_pose"] = (th, ph, ps)
    res["max_foot_lift_mm"] = round(1000 * best["lift"], 1)
    res["max_foot_reach_fwd_mm"] = round(1000 * best["fwd"], 1)
    res["max_lift_pose_deg"] = [round(float(v) * 57.2958, 1) for v in best["lift_pose"]] if best["lift_pose"] else None
    res["max_fwd_pose_deg"] = [round(float(v) * 57.2958, 1) for v in best["fwd_pose"]] if best["fwd_pose"] else None

    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
