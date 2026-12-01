import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

import mjlab_microduck.tasks  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402

import duck_v8  # noqa: E402
import skill_climb_rise as sk  # noqa: E402

OUT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "_smoke_rise.txt"), "w", encoding="utf-8")


def log(msg: str) -> None:
  OUT.write(msg + "\n")
  OUT.flush()


configure_torch_backends()
cfg = load_env_cfg("Mjlab-Running-Flat-MicroDuck", play=True)
cfg.scene.num_envs = 8
sk.apply_climb_rise(cfg, riser=0.012)

try:
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env.extras.setdefault("log", {})
  env.reset()
  u = env
  rob = u.scene["robot"]
  fc = sk.SceneEntityCfg("robot", body_names=sk.FOOT_BODIES)
  layout = sk.layout_of(0.012, 4)

  def snap(tag: str) -> None:
    wx = rob.data.root_link_pos_w[:, 0]
    ox = u.scene.env_origins[:, 0]
    log(f"{tag} world_x_mm={[round(v*1000) for v in wx.cpu().numpy().tolist()]} "
        f"origin_mm={round(float(ox[0])*1000)} "
        f"local_x_mm={[round(v*1000) for v in (wx-ox).cpu().numpy().tolist()]}")

  snap("after_reset")
  for i in range(6):
    env.step(torch.zeros(8, 14, device="cuda:0"))
    snap(f"S{i:02d}   ")

  for i in range(20):
    env.step(torch.zeros(8, 14, device="cuda:0"))
  snap("S20+  ")
  x = sk._root_x(u, rob)
  xyz = sk._feet_xyz(u, fc)
  surf = duck_v8.surface_height(xyz[..., 0], **layout)
  lift = xyz[..., 2] - (sk.ANKLE_REST_Z + surf)
  log(f"lift_mm={[round(v*1000) for v in lift.cpu().numpy().flatten().tolist()]}")
  log("DONE")
except Exception:
  import traceback
  log(traceback.format_exc())
finally:
  OUT.close()
