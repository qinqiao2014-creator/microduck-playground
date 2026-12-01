"""Dump every terrain geom actually present in the climb-rise scene.

The hypothesis to kill or confirm: the 12 mm risers never made it into the
physics model, so every policy so far has been "climbing" a flat floor while the
reward and the level estimator believed otherwise.  Evidence for it: a duck
spawned at tread stance height (trunk 138) settled at trunk 124 -- flat-ground
height -- while its root x read well past two risers.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import mjlab_microduck.tasks  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

import skill_climb_rise as sk  # noqa: E402

OUT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "_dbg6.txt"), "w", encoding="utf-8")


def log(m):
  OUT.write(str(m) + "\n")
  OUT.flush()


cfg = load_env_cfg("Mjlab-Running-Flat-MicroDuck", play=True)
cfg.scene.num_envs = 1
sk.apply_climb_rise(cfg, riser=0.012)
env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
u = env.unwrapped
m = u.sim.model

import mujoco  # noqa: E402

nbody = int(m.nbody.item() if hasattr(m.nbody, "item") else m.nbody)
ngeom = int(m.ngeom.item() if hasattr(m.ngeom, "item") else m.ngeom)
log(f"nbody={nbody} ngeom={ngeom}")

rows = []
for g in range(ngeom):
  gtype = int(m.geom_type[g].item() if hasattr(m.geom_type[g], "item") else m.geom_type[g])
  bid = int(m.geom_bodyid[g].item() if hasattr(m.geom_bodyid[g], "item")
            else m.geom_bodyid[g])
  pos = np.asarray(m.geom_pos[g]).reshape(-1)[:3]
  size = np.asarray(m.geom_size[g]).reshape(-1)[:3]
  rows.append((bid, g, gtype, pos, size))

log("\n=== all geoms, sorted by body then x ===")
for bid, g, gtype, pos, size in sorted(rows, key=lambda r: (r[0], r[3][0])):
  log(f"  body{bid:2d} geom{g:3d} type={gtype} "
      f"pos=({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f}) "
      f"size=({size[0]:.3f},{size[1]:.3f},{size[2]:.3f})")

log("\n=== raycast down from z=0.3 along the stair ===")
data = u.sim.data
for x in (0.10, 0.18, 0.24, 0.26, 0.30, 0.32, 0.36, 0.40, 0.50):
  geomid = np.array([-1], dtype=np.int32)
  dist = np.array([10.0], dtype=np.float64)
  pnt = np.zeros(3, dtype=np.float64)
  mjv = mujoco.MjvGeom()
  from mujoco import mj_ray  # noqa: PLC0415
  # mj_ray(model, data, pnt, vec, geomgroup, flg_static, bodyexclude, geomid)
  dist_arr = np.array([10.0], dtype=np.float64)
  rc = mj_ray(
    m, data,
    np.array([x, 0.0, 0.30], dtype=np.float64),
    np.array([0.0, 0.0, -1.0], dtype=np.float64),
    None, 1, -1, geomid,
  )
  log(f"  x={x:.2f}  hit_geom={int(geomid[0])}  hit_z={0.30 - rc:.4f}")
log("DONE")
OUT.close()
