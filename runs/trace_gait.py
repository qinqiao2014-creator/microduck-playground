"""Trace one rollout: what the feet actually do, frame by frame.

Prints a compact table so the gait can be judged from numbers instead of a
blurry contact sheet: per foot the tread index, the foot site height above the
floor, and the trunk forward speed.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--ckpt", default="model_1950.pt")
  ap.add_argument("--seconds", type=float, default=6.0)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--every", type=int, default=5, help="print every N sim steps")
  ap.add_argument("--speed", type=float, default=0.03)
  ap.add_argument("--floor-gap", type=float, default=0.04,
                  help="floor spawn distance to the first riser, m")
  ap.add_argument("--skill", choices=("none", "single_step", "step_v2"),
                  default="none",
                  help="mirror the training-time skill terms (terminations + "
                       "rewards) so the rollout ends where training ends it")
  args = ap.parse_args()

  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.utils.torch import configure_torch_backends

  import mjlab_microduck.tasks  # noqa: F401
  from mjlab_microduck.robot.ladder import StairLadderGeometry
  from mjlab_microduck.tasks import MicroduckOnPolicyRunner
  from mjlab_microduck.tasks import mdp as m
  from mjlab_microduck.tasks.microduck_ladder_env_cfg import (
      MicroduckLadderRlCfg, make_microduck_ladder_env_cfg)

  recipe = json.loads((Path(args.run) / "recipe.json").read_text())
  configure_torch_backends()
  torch.set_num_threads(1)

  riser = recipe["riser_mm"] / 1000.0
  geometry = StairLadderGeometry(num_treads=recipe["num_treads"],
                                 alternating=False,
                                 tread_depth_m=recipe["tread_mm"] / 1000.0)
  cfg = make_microduck_ladder_env_cfg(
      play=False, geometry=geometry,
      level_table=({"riser": (riser, riser),
                    "angle": (recipe["angle_deg"], recipe["angle_deg"])},),
      episode_length_s=args.seconds + 0.5)
  cfg.scene.num_envs = 1
  cfg.seed = args.seed
  spawn = cfg.events["reset_stair_ladder"].params
  # EVALUATION MUST START ON THE FLAT FLOOR.  The training recipe may use a
  # reverse curriculum (``floor_prob`` 0.5 plus mid-swing spawns) so that the
  # target state is visited at all; scoring on that recipe would hand the policy
  # half its episodes already standing on the step.  Floor start only, no
  # ladder spawns of any kind.
  spawn["floor_spawn_prob"] = 1.0
  spawn["fixed_level"] = 0
  spawn["level_mix_prob"] = 0.0
  for _k in ("swing_spawn_prob", "landing_spawn_prob",
             "landing_approach_prob", "top_spawn_prob"):
    if _k in spawn:
      spawn[_k] = 0.0
  if "floor_gap_m" in spawn:
    spawn["floor_gap_m"] = args.floor_gap
  if args.skill == "single_step":
    import skill_single_step
    skill_single_step.apply(cfg, riser=riser,
                            floor_gap_m=args.floor_gap)
  elif args.skill == "step_v2":
    import skill_step_v2
    skill_step_v2.apply(cfg, riser=riser, floor_gap_m=args.floor_gap)
  for key in ("landing_spawn_prob", "landing_approach_prob", "top_spawn_prob"):
    if key in spawn:
      spawn[key] = 0.0
  cfg.commands["twist"].ranges.lin_vel_x = (args.speed, args.speed)

  raw = ManagerBasedRlEnv(cfg, device="cuda:0")
  agent = asdict(MicroduckLadderRlCfg)
  agent.update(logger="tensorboard", upload_model=False,
               experiment_name="trace", run_name="trace")
  agent["algorithm"]["symmetry_cfg"] = None
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.get("clip_actions"))
  runner = MicroduckOnPolicyRunner(env, agent, str(Path(args.run) / "_trace"),
                                   "cuda:0")
  runner.load(str(Path(args.run) / args.ckpt), map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  obs = env.get_observations()

  asset = raw.scene["robot"]
  # site ids by name: site_xpos is indexed over ALL sites (incl. env_origin_*)
  model = raw.sim.mj_model
  idx = {model.site(i).name: i for i in range(model.nsite)}
  lf = idx["robot/left_foot"]
  rf = idx["robot/right_foot"]
  steps = int(round(args.seconds / raw.step_dt))
  print(f"# ckpt={args.ckpt} seed={args.seed} dt={raw.step_dt * 1000:.0f}ms "
        f"riser={riser * 1000:.0f}mm")
  print(f"{'t':>5} {'vx':>7} {'trunk_z':>8} {'Lz':>7} {'Rz':>7} "
        f"{'Ltread':>7} {'Rtread':>7} {'sup':>6}")

  # ---- frame-by-frame log used for the verdict -----------------------------
  log = []
  ended = None
  for i in range(steps):
    raw._v2_reason = None          # the skill terms record why they fired
    with torch.inference_mode():
      obs, *_ = env.step(policy(obs))
    # a termination resets the scene in the same step, so stop BEFORE reading
    # state (the frame we keep is the last pre-reset one).
    if bool(raw.reset_terminated[0]):
      ended = getattr(raw, "_v2_reason", None) or "terminated"
      break
    c = m._stair_contacts(raw)
    sp = raw.sim.data.site_xpos[0]
    q = asset.data.root_link_quat_w[0]
    w, qx, qy, qz = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
    yaw = math.degrees(math.atan2(2.0 * (w * qz + qx * qy),
                                  1.0 - 2.0 * (qy * qy + qz * qz)))
    row = dict(
        t=i * raw.step_dt,
        vx=float(asset.data.root_link_lin_vel_w[0, 0]),
        x=float(asset.data.root_link_pos_w[0, 0]),
        y=float(asset.data.root_link_pos_w[0, 1]),
        z=float(asset.data.root_link_pos_w[0, 2]),
        up_z=up_z, yaw=yaw,
        lz=float(sp[lf, 2]), rz=float(sp[rf, 2]),
        lt=int(c["foot_tread"][0, 0]), rt=int(c["foot_tread"][0, 1]),
        ls=bool(c["foot_support"][0, 0]), rs=bool(c["foot_support"][0, 1]),
    )
    log.append(row)
    if i % args.every and i != steps - 1:
      continue
    print(f"{row['t']:5.2f} {row['vx']:7.3f} {row['z']:8.4f} "
          f"{row['lz']:7.4f} {row['rz']:7.4f} "
          f"{row['lt']:7d} {row['rt']:7d} "
          f"{str([row['ls'], row['rs']]):>6}")
  env.close()
  _verdict(log, raw.step_dt, riser, ended)


def _verdict(log, dt, riser, ended=None):
  """Judge the rollout against the spec: walk -> one foot -> other foot -> hold."""
  t0 = [r["lt"] for r in log]
  t1 = [r["rt"] for r in log]
  n = len(log)
  level = [min(a, b) for a, b in zip(t0, t1)]  # -1 floor, 0 first tread
  start = level[0]

  # first moment either foot lands on a tread above the start level
  up = [i for i in range(n) if max(t0[i], t1[i]) > start]
  print(f"\n{'=' * 68}")
  print("逐帧判定")
  print(f"{'=' * 68}")
  if ended == "step_done":
    outcome = "✓ 成功结束（step_done：两脚并到同一级并站定）"
  elif ended == "stride_timeout":
    outcome = "✗ 失败（stride_timeout：两脚长时间停在不同一级）"
  elif ended:
    outcome = "✗ 被其他终止条件打断（摔倒 / 出界 / 甩脚 / 越级），不是成功"
  else:
    outcome = "6 秒内没完成，还在动"
  print(f"  回合结局         : {outcome}")
  if log:
    print(f"  实际时长         : {log[-1]['t']:.2f}s ({len(log)} 帧)")
  if not up:
    print(f"  ✗ 全程没有一只脚踩上台阶（起点 mtread={start}），"
          f"躯干最高 {max(r['z'] for r in log):.4f}")
    _speed_block(log)
    return

  i_first = up[0]
  # single support on the step: exactly one foot on a raised tread
  lead = [i for i in range(n) if (t0[i] > start) != (t1[i] > start)]
  # close-up: both feet on the same raised tread
  both = [i for i in range(n) if t0[i] == t1[i] and t0[i] > start]

  print(f"  第一次抬脚上台阶 : t={log[i_first]['t']:.2f}s  "
        f"(左脚 tread={t0[i_first]}, 右脚 tread={t1[i_first]})")
  print(f"  前向速度(抬脚之前): 最大 {max(abs(r['vx']) for r in log[:i_first + 1]):.3f} m/s")
  if lead:
    # longest run of consecutive single-support frames
    runs, cur = [], 0
    for i in range(n):
      if i in lead:
        cur += 1
      else:
        runs.append(cur); cur = 0
    runs.append(cur)
    print(f"  单脚站在台阶上   : 最长连续 {max(runs) * dt * 1000:.0f} ms"
          f"  ({'✓ 是真迈步' if max(runs) * dt >= 0.12 else '✗ 一闪而过，是冲上去的'})")
  else:
    print("  单脚站在台阶上   : 从未出现（两脚同时越过）✗")
  if both:
    i_both = both[0]
    print(f"  两脚并到同一级   : t={log[i_both]['t']:.2f}s  "
          f"第 {log[i_both]['lt'] - start} 级")
    # does it then stay there, still?
    stayed = 0
    for i in range(i_both, n):
      if t0[i] == t1[i] == log[i_both]["lt"] and abs(log[i]["vx"]) < 0.05:
        stayed += 1
      else:
        break
    print(f"  并脚后站定       : {stayed * dt * 1000:.0f} ms"
          f"  ({'✓' if stayed * dt >= 0.3 else '✗ 没站住'})")
    print(f"  最终位置         : 第 {level[-1] - start} 级  "
          f"躯干 z={log[-1]['z']:.4f}")
  else:
    print("  两脚并到同一级   : 从未出现 ✗")
  print(f"  躯干直立度 up_z  : 最小 {min(r['up_z'] for r in log):.3f}"
        f" (1=完全直立, 0.85≈32°)"
        f" {'✓' if min(r['up_z'] for r in log) > 0.9 else '✗ 身体明显歪'}")
  print(f"  横向偏移 |y|     : 最大 {max(abs(r['y'] - log[0]['y']) for r in log) * 1000:.0f} mm")
  print(f"  偏航 yaw         : 最大 {max(abs(r['yaw'] - log[0]['yaw']) for r in log):.0f}°")
  _speed_block(log)


def _speed_block(log):
  vx = [r["vx"] for r in log]
  print(f"  前向速度         : 峰值 {max(vx):.3f} / 最小 {min(vx):.3f} / "
        f"全程最大绝对值 {max(abs(v) for v in vx):.3f} m/s")
  print(f"  目标步速 0.06 m/s → "
        f"{'✓ 没有冲刺' if max(abs(v) for v in vx) < 0.15 else '✗ 超速，仍是冲/窜'}")


if __name__ == "__main__":
  main()
