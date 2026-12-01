"""Dump every static geom's world position so EDGE can be measured, not assumed."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import mjlab_microduck.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends
import duck_v8, skill_climb_rise as sk

TASK = "Mjlab-Running-Flat-MicroDuck"
configure_torch_backends()
cfg = load_env_cfg(TASK, play=True)
cfg.scene.num_envs = 1
sk.apply_climb_rise(cfg, riser=0.006, n_steps=2, terrain="podium")
cfg.episode_length_s = 5.0
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
u = env.unwrapped
org = u.scene.env_origins[0].cpu().numpy()
print("env_origin", org)
m = u.sim.model
n = m.ngeom
names = [u.sim.model.geom(i).name for i in range(n)] if hasattr(u.sim.model,'geom') else []
import numpy as np
def _np(t):
    if hasattr(t,'detach'):
        return t.detach().cpu().numpy()
    return np.array(t)
gx = _np(m.geom_pos); gs = _np(m.geom_size); gt = _np(m.geom_type)
rows = []
for i in range(n):
    if int(gt.reshape(-1)[i]) in (0, 6):   # plane / box
        xi = float(np.asarray(gx).reshape(n, 3)[i][0]) - float(org[0])
        zi = float(np.asarray(gx).reshape(n, 3)[i][2])
        si = tuple(round(float(v), 4) for v in np.asarray(gs).reshape(n, 3)[i])
        rows.append((xi, zi, int(gt.reshape(-1)[i]), i, si))
rows.sort()
print(f"{'x_rel':>8} {'z':>8} type{'':4} id  size/radius")
for r in rows[:25]:
    print(f"{r[0]:+8.3f} {r[1]:+8.3f}  {int(r[2]):3d} {r[3]:4d} {r[4]}")
print("...")
for r in rows[-8:]:
    print(f"{r[0]:+8.3f} {r[1]:+8.3f}  {int(r[2]):3d} {r[3]:4d} {r[4]}")
