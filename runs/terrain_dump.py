"""Dump the terrain collision geoms of the podium task.

Diagnosis for "the duck clips through the lower floor after the fall": we need
to know whether the floor block exists as a *collidable* geom, where its
surfaces actually are, and what the physics timestep is.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: F401

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import duck_v8


def num(x) -> float:
  if hasattr(x, "item"):
    try:
      return float(x.item())
    except Exception:
      pass
  return float(x)


def vec(x, n: int) -> list[float]:
  try:
    if hasattr(x, "tolist"):
      out = x.tolist()
      if isinstance(out, list):
        return [num(v) for v in out[:n]]
  except Exception:
    pass
  return [num(x[i]) for i in range(n)]


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--drop", type=float, default=duck_v8.DROP)
  a = ap.parse_args()

  cfg = load_env_cfg("Mjlab-Running-Flat-MicroDuck", play=True)
  cfg.scene.num_envs = 1
  duck_v8.apply_podium(cfg, n_steps=duck_v8.N_STEPS, riser=duck_v8.RISER,
                       drop=a.drop)
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  u = env.unwrapped

  m = u.sim.model
  print(f"timestep = {num(m.opt.timestep)}   decimation = {u.cfg.decimation}")
  print(f"ngeom = {int(num(m.ngeom))}   nbody = {int(num(m.nbody))}")

  import mujoco

  names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i)
           for i in range(int(num(m.nbody)))]
  for g in range(int(num(m.ngeom))):
    bid = int(num(m.geom_bodyid[g]))
    bname = names[bid] or f"body{bid}"
    if bname not in ("terrain", "world"):
      continue
    pos = vec(m.geom_pos[g], 3)
    size = vec(m.geom_size[g], 3)
    print(f"geom {g:3d} body={bname:<8s} type={int(num(m.geom_type[g]))} "
          f"pos=({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f}) "
          f"size=({size[0]:.3f},{size[1]:.3f},{size[2]:.3f}) "
          f"contype={int(num(m.geom_contype[g]))} "
          f"conaffinity={int(num(m.geom_conaffinity[g]))} "
          f"margin={num(m.geom_margin[g]):.4f}")


if __name__ == "__main__":
  main()
