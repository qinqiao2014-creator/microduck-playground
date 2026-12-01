"""Can the duck STAND on tread 1 at all?

Spawns it directly on the tread centre at tread stance height and lets it settle.
If it holds, "getting up there" is a transition problem.  If it slides off, the
70 mm tread cannot hold this body and the target is wrong.

Also runs the reverse: spawn 5 mm short of the edge to see the near-edge rest
state.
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

import skill_climb_rise as sk  # noqa: E402

CKPT = sys.argv[1]
OUT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "_dbg5.txt"), "w", encoding="utf-8")


def log(m):
  OUT.write(str(m) + "\n")
  OUT.flush()


configure_torch_backends()
cfg = load_env_cfg("Mjlab-Running-Flat-MicroDuck", play=True)
agent_cfg = load_rl_cfg("Mjlab-Running-Flat-MicroDuck")
cfg.scene.num_envs = 4
cfg.seed = 0
sk.apply_climb_rise(cfg, riser=0.012)
cmd = cfg.commands["twist"]
cmd.ranges.lin_vel_x = (sk.GO_VX, sk.GO_VX)
cmd.rel_standing_envs = 0.0
cmd.resampling_time_range = (1e6, 1e6)
cfg.episode_length_s = 3.0

# put the duck ON the tread: x = EDGE + 35 mm, trunk at 126 + 12 mm
pose = cfg.events["reset_base"].params["pose_range"]
pose["x"] = (sk.EDGE + 0.030, sk.EDGE + 0.040)
pose["z"] = (0.136, 0.140)
cfg.events["reset_base"].params["velocity_range"] = {
    "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
    "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
}
# do NOT end the episode on success: we want to see whether the pose survives
for name in ("rise_done",):
  cfg.terminations.pop(name, None)
cfg.episode_length_s = 3.0

env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = load_runner_cls("Mjlab-Running-Flat-MicroDuck")(
    env, asdict(agent_cfg), device="cuda:0")
runner.load(CKPT, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = runner.get_inference_policy(device="cuda:0")

obs, _ = env.reset()
u = env.unwrapped
rob = u.scene["robot"]
fc = sk.SceneEntityCfg("robot", body_names=sk.FOOT_BODIES)
cb = u.command_manager.get_command("twist")

log("spawned ON tread 1 (x should be ~285, trunk ~138)")
for i in range(150):
  cb[:, 0] = sk.GO_VX
  x = sk._root_x(u, rob)
  z = sk._root_z(u, rob) * 1000
  xyz = sk._feet_xyz(u, fc)
  vz = xyz[..., 2] * 1000
  lv = sk.level_now(u, fc, 0.012, 4)
  if i % 10 == 0:
    log(f"t={i*0.02:.2f} x={[round(v*1000) for v in x.tolist()]} "
        f"trunk_z={[round(v) for v in z.tolist()]} "
        f"ankle_z={[[round(a), round(b)] for a, b in vz.tolist()]} "
        f"lv={[int(v) for v in lv.tolist()]}")
  with torch.no_grad():
    a = pol(obs)
  obs, _, _, _ = env.step(a)
log("DONE")
OUT.close()
