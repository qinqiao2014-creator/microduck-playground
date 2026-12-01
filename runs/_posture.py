"""量"头往前栽"到底有多严重：根节点俯仰角。

视频里看出来的"头往前栽"必须变成数字，否则只能靠感觉调权重。
指标：
  pitch_deg  = asin(forward_z)，负值 = 机头朝下（前倾），正值 = 仰头
  trunk_z    = 根节点离地高度（平地站 112mm，6mm 台阶上应为 118mm）
分两个阶段统计：平地站立（两脚都在地面）和迈步中（一只脚已在踏面）。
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

import duck_v8  # noqa: E402
import skill_climb_rise as sk  # noqa: E402

CKPT = sys.argv[1]
RISER = float(sys.argv[2]) if len(sys.argv) > 2 else 0.006
NENV = int(sys.argv[3]) if len(sys.argv) > 3 else 48
NSTEP = int(sys.argv[4]) if len(sys.argv) > 4 else 250
OUTP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_posture.txt")
OUT = open(OUTP, "w", encoding="utf-8")


def log(m):
  OUT.write(str(m) + "\n")
  OUT.flush()


def quat_pitch_deg(q):
  """q=(n,4) wxyz -> pitch in degrees, negative = nose down."""
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  # world-frame forward = R @ (1,0,0)
  fx = 1 - 2 * (y * y + z * z)
  fy = 2 * (x * y + w * z)
  fz = 2 * (x * z - w * y)
  return torch.rad2deg(torch.asin(fz.clamp(-1.0, 1.0)))


configure_torch_backends()
cfg = load_env_cfg("Mjlab-Running-Flat-MicroDuck", play=True)
agent_cfg = load_rl_cfg("Mjlab-Running-Flat-MicroDuck")
cfg.scene.num_envs = NENV
cfg.seed = 0
sk.apply_climb_rise(cfg, riser=RISER)
cmd = cfg.commands["twist"]
cmd.ranges.lin_vel_x = (sk.GO_VX, sk.GO_VX)
cmd.rel_standing_envs = 0.0
cmd.resampling_time_range = (1e6, 1e6)
cfg.episode_length_s = float(NSTEP) * 0.02 + 1.0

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
layout = sk.layout_of(RISER, 4)
cb = u.command_manager.get_command("twist")

qkey = "root_link_quat_w" if hasattr(rob.data, "root_link_quat_w") else "root_quat_w"
log(f"riser={RISER*1000:.1f}mm envs={NENV} steps={NSTEP} quat_field={qkey}")

jnames = list(rob.joint_names)
HIDX = {n: jnames.index(n) for n in
        ("neck_pitch", "head_pitch", "head_yaw", "head_roll")}
dbg = rob.data.default_joint_pos[0].cpu()
log("头部关节默认值(rad/deg): " + "  ".join(
    f"{n}={dbg[i].item():+.3f}/{torch.rad2deg(dbg[i]).item():+.1f}"
    for n, i in HIDX.items()))

buckets = {"flat": [], "step": []}
zrec = {"flat": [], "step": []}
hrec = {"flat": {n: [] for n in HIDX}, "step": {n: [] for n in HIDX}}
gait = {"both_air": 0, "single": 0, "double": 0, "frames": 0}
for i in range(NSTEP):
  cb[:, 0] = sk.GO_VX
  with torch.no_grad():
    a = pol(obs)
  obs, _, _, _ = env.step(a)

  q = getattr(rob.data, qkey)
  pitch = quat_pitch_deg(q)
  xyz = sk._feet_xyz(u, fc)
  surf = duck_v8.surface_height(xyz[..., 0], **layout)
  lvl = surf / max(RISER, 1e-6)
  rz = sk._root_z(u, rob) * 1000
  on_tread = (lvl >= 0.5).any(dim=1)
  both_flat = (lvl < 0.5).all(dim=1)
  # 步态：同一套 6mm 判据，和训练里的 both_airborne 一致
  liftall = xyz[..., 2] - (sk.ANKLE_REST_Z + surf)
  up = liftall > 0.006
  gait["frames"] += up.shape[0]
  gait["both_air"] += int((up.sum(dim=1) == 2).sum())
  gait["single"] += int((up.sum(dim=1) == 1).sum())
  gait["double"] += int((up.sum(dim=1) == 0).sum())
  jp = rob.data.joint_pos
  m = on_tread.nonzero().flatten()
  if m.numel():
    buckets["step"].append(pitch[m].cpu())
    zrec["step"].append(rz[m].cpu())
    for n, j in HIDX.items():
      hrec["step"][n].append(torch.rad2deg(jp[m, j]).cpu())
  m = both_flat.nonzero().flatten()
  if m.numel():
    buckets["flat"].append(pitch[m].cpu())
    zrec["flat"].append(rz[m].cpu())
    for n, j in HIDX.items():
      hrec["flat"][n].append(torch.rad2deg(jp[m, j]).cpu())

log("\n=== 俯仰角（负=机头朝下）===")
for k in ("flat", "step"):
  if not buckets[k]:
    log(f"  {k}: 无样本")
    continue
  v = torch.cat(buckets[k])
  z = torch.cat(zrec[k])
  log(f"  {k:5s} n={v.numel():6d}  median {v.median():+6.1f}°  "
      f"p10 {v.quantile(0.1):+6.1f}°  p90 {v.quantile(0.9):+6.1f}°  "
      f"mean {v.mean():+6.1f}°  |z| median {z.median():.1f}mm")
  log(f"        前倾超过 10°: {(v < -10).float().mean()*100:.1f}%   "
      f"超过 20°: {(v < -20).float().mean()*100:.1f}%")

log("\n=== 头部关节（度，相对默认值）===")
for n in HIDX:
  d = torch.rad2deg(dbg[HIDX[n]]).item()
  parts = []
  for k in ("flat", "step"):
    if not hrec[k][n]:
      continue
    v = torch.cat(hrec[k][n])
    parts.append(f"{k:5s} median {v.median():+6.1f}° p10 {v.quantile(0.1):+6.1f}° "
                 f"p90 {v.quantile(0.9):+6.1f}°")
  log(f"  {n:11s} default {d:+6.1f}°  " + " | ".join(parts))

n = max(gait["frames"], 1)
log("\n=== 步态（离地阈值 6mm，与训练一致）===")
log(f"  单脚支撑 {gait['single']/n*100:5.1f}%   "
    f"双脚着地 {gait['double']/n*100:5.1f}%   "
    f"双脚离地 {gait['both_air']/n*100:5.1f}%  (n={n})")
log("DONE")
OUT.close()
print(OUTP)
