"""Where is the stair, really?

Drops the duck at a series of root-x positions with zero action and reads the
ankle height once it is resting.  A flat floor reads ~26 mm everywhere; a tread
reads 26 + riser * level.

This exists because every coordinate argument about "is it at the riser" is
guesswork while `env_origins` may or may not include `TerrainOutput.origin`.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

import mjlab_microduck.tasks  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402

import skill_climb_rise as sk  # noqa: E402

OUT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "_dbg7.txt"), "w", encoding="utf-8")


def log(m):
  OUT.write(str(m) + "\n")
  OUT.flush()


XS = [0.00, 0.10, 0.20, 0.24, 0.26, 0.28, 0.30, 0.32, 0.36, 0.40, 0.46, 0.52, 0.60]

configure_torch_backends()
cfg = load_env_cfg("Mjlab-Running-Flat-MicroDuck", play=True)
cfg.scene.num_envs = len(XS)
cfg.seed = 0
sk.apply_climb_rise(cfg, riser=0.012)
cfg.commands["twist"].rel_standing_envs = 0.0

pose = cfg.events["reset_base"].params["pose_range"]
pose["x"] = (XS[0], XS[-1])  # overwritten per-env below by direct teleport
pose["y"] = (0.0, 0.0)
pose["z"] = (0.24, 0.24)
cfg.events["reset_base"].params["velocity_range"] = {
    "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
    "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
}
cfg.episode_length_s = 2.0
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
u = env.unwrapped
rob = u.scene["robot"]
fc = sk.SceneEntityCfg("robot", body_names=sk.FOOT_BODIES)

env.extras.setdefault("log", {})
env.reset()

# teleport each env to its target x, high above the terrain, then let it drop
origin = u.scene.env_origins
root_state = rob.data.root_link_pos_w.clone()
root_state[:, 0] = origin[:, 0] + torch.tensor(XS, device="cuda:0")
root_state[:, 1] = origin[:, 1]
root_state[:, 2] = 0.24
rob.write_root_link_pose_to_sim(
  torch.cat([root_state, torch.tensor([[1.0, 0.0, 0.0, 0.0]] * len(XS),
                                       device="cuda:0")], dim=1)
)

for _ in range(100):
  env.step(torch.zeros(len(XS), 14, device="cuda:0"))

xyz = sk._feet_xyz(u, fc)
ankle = xyz[..., 2].mean(dim=1) * 1000
rootz = sk._root_z(u, rob) * 1000
xnow = sk._root_x(u, rob) * 1000
log("x_spawn  x_now  ankle_z_mm  trunk_z_mm   -> implied surface")
for i, xs in enumerate(XS):
  log(f"  {xs*100:6.1f}  {float(xnow[i]):6.1f}   {float(ankle[i]):7.1f}   "
      f"{float(rootz[i]):7.1f}     {float(ankle[i]) - 26:+.1f}")
log("DONE")
OUT.close()
