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
OUT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "_dbg4.txt"), "w", encoding="utf-8")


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
layout = sk.layout_of(0.012, 4)
cb = u.command_manager.get_command("twist")

for i in range(150):
  cb[:, 0] = sk.GO_VX
  x = sk._root_x(u, rob)
  xyz = sk._feet_xyz(u, fc)
  surf = duck_v8.surface_height(xyz[..., 0], **layout)
  lift = (xyz[..., 2] - (sk.ANKLE_REST_Z + surf)) * 1000
  dz = (lift.max(dim=1).values - lift.min(dim=1).values)
  lv = sk.level_now(u, fc, 0.012, 4)
  rz = sk._root_z(u, rob) * 1000
  log(f"t={i*0.02:.2f} x={[round(v*1000) for v in x.tolist()]} "
      f"z={[round(v) for v in rz.tolist()]} lv={[int(v) for v in lv.tolist()]} "
      f"lift={[[round(a), round(b)] for a, b in lift.tolist()]} "
      f"dz={[round(v) for v in dz.tolist()]}")
  with torch.no_grad():
    a = pol(obs)
  obs, _, _, _ = env.step(a)
log("DONE")
OUT.close()
