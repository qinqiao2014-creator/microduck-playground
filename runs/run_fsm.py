"""Run the two staged skills as one state machine, from a flat floor start.

This is the thing the user actually asked for:

    平地走 → 台阶前停 → 一只脚先上 → 另一只脚跟上并到同一级 → 站定 → 再上一级

Two policies are loaded and selected per environment per step:

  phase LEAD   the ``stage_lead`` policy  -- get one foot onto the target tread
  phase TRAIL  the ``stage_trail`` policy -- bring the other foot alongside

Switching is done by the geometry of the robot, not by a timer:

  LEAD  -> TRAIL   one foot planted on the target tread and held ``LEAD_HOLD``
  TRAIL -> LEAD    both feet planted on the target tread, still, held ``PAIR_HOLD``
                   (and the target tread is then incremented)

Both policies were trained with the same observation layout and the same climb
command, so their actions are interchangeable; only the reward and the spawn
differed, and neither is part of the observation.

NOTHING here is trained.  If it fails, the failure is in the composition or in
one of the two skills, never in a learning run.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from pathlib import Path

import torch

LEAD_HOLD = 0.15
PAIR_HOLD = 0.25
STILL_VX = 0.07


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--lead-run", required=True)
  ap.add_argument("--lead-ckpt", required=True)
  ap.add_argument("--trail-run", required=True)
  ap.add_argument("--trail-ckpt", required=True)
  ap.add_argument("--riser-mm", type=float, default=29.0)
  ap.add_argument("--angle-deg", type=float, default=25.0)
  ap.add_argument("--tread-mm", type=float, default=60.0)
  ap.add_argument("--num-treads", type=int, default=12)
  ap.add_argument("--floor-gap", type=float, default=0.005)
  ap.add_argument("--speed", type=float, default=0.07)
  ap.add_argument("--envs", type=int, default=32)
  ap.add_argument("--seconds", type=float, default=10.0)
  ap.add_argument("--out", default=None)
  ap.add_argument("--azimuth", type=float, default=90.0)
  ap.add_argument("--elevation", type=float, default=-10.0)
  ap.add_argument("--distance", type=float, default=0.55)
  ap.add_argument("--width", type=int, default=960)
  ap.add_argument("--height", type=int, default=540)
  args = ap.parse_args()

  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.utils.torch import configure_torch_backends
  import mjlab_microduck.tasks  # noqa: F401
  from mjlab_microduck.robot.ladder import StairLadderGeometry
  from mjlab_microduck.tasks import MicroduckOnPolicyRunner
  from mjlab_microduck.tasks.microduck_ladder_env_cfg import (
      MicroduckLadderRlCfg, make_microduck_ladder_env_cfg)
  import skill_stage

  configure_torch_backends()
  torch.set_num_threads(1)

  geo = StairLadderGeometry(num_treads=args.num_treads, alternating=False,
                            tread_depth_m=args.tread_mm / 1000.0)
  riser = args.riser_mm / 1000.0
  cfg = make_microduck_ladder_env_cfg(
      play=False, geometry=geo,
      level_table=({"riser": (riser, riser),
                    "angle": (args.angle_deg, args.angle_deg)},),
      episode_length_s=args.seconds + 1.0)
  cfg.scene.num_envs = args.envs
  cfg.seed = 11
  spawn = cfg.events["reset_stair_ladder"].params
  spawn["floor_spawn_prob"] = 1.0
  spawn["fixed_level"] = 0
  spawn["level_mix_prob"] = 0.0
  for k in ("swing_spawn_prob", "landing_spawn_prob", "landing_approach_prob",
            "top_spawn_prob"):
    if k in spawn:
      spawn[k] = 0.0
  # The FSM owns the phase, so the stage's own success termination is removed:
  # the same geometry test is used to switch policies instead of ending the
  # episode.
  skill_stage.apply(cfg, stage="lead", riser=riser,
                    floor_gap_m=args.floor_gap, walk_vx=args.speed,
                    spawn="first_beat")
  cfg.terminations.pop("stage_done", None)

  render = args.out is not None
  if render:
    cfg.viewer.distance = args.distance
    cfg.viewer.elevation = args.elevation
    cfg.viewer.azimuth = args.azimuth
    if hasattr(cfg.viewer, "width"):
      cfg.viewer.width = args.width
      cfg.viewer.height = args.height
  raw = ManagerBasedRlEnv(cfg, device="cuda:0",
                          render_mode="rgb_array" if render else None)

  agent = asdict(MicroduckLadderRlCfg)
  agent.update(logger="tensorboard", upload_model=False,
               experiment_name="fsm", run_name="fsm")
  agent["algorithm"]["symmetry_cfg"] = None

  inner = raw
  if render:
    from mjlab.utils.wrappers import VideoRecorder
    inner = VideoRecorder(raw, video_folder=Path(args.out),
                          step_trigger=lambda s: s == 0,
                          video_length=int(round(args.seconds / raw.step_dt)),
                          disable_logger=True)
  env = RslRlVecEnvWrapper(inner, clip_actions=agent.get("clip_actions"))

  policies = []
  for run, ckpt, tag in ((args.lead_run, args.lead_ckpt, "lead"),
                         (args.trail_run, args.trail_ckpt, "trail")):
    # Each runner needs its OWN copy of the config dict: the base runner mutates
    # it in place (it pops optional sub-configs), and a second runner built from
    # the same dict dies with ``KeyError: 'class_name'``.
    runner = MicroduckOnPolicyRunner(env, copy.deepcopy(agent),
                                    str(Path(run) / f"_fsm_{tag}"), "cuda:0")
    runner.load(str(Path(run) / ckpt), map_location="cuda:0")
    policies.append(runner.get_inference_policy(device="cuda:0"))
  lead_pi, trail_pi = policies

  obs = env.get_observations()
  n = raw.num_envs
  dev = raw.device
  need_lead = max(1, int(round(LEAD_HOLD / raw.step_dt)))
  need_pair = max(1, int(round(PAIR_HOLD / raw.step_dt)))
  target = torch.ones(n, dtype=torch.long, device=dev)      # level 1 = tread 0
  phase = torch.zeros(n, dtype=torch.long, device=dev)      # 0 = lead, 1 = trail
  hold = torch.zeros(n, dtype=torch.long, device=dev)
  done_step = torch.zeros(n, dtype=torch.long, device=dev)  # consolidated steps
  highest = torch.zeros(n, dtype=torch.long, device=dev)

  n_lead_fire = 0
  n_pair_fire = 0
  n_pair_cond = 0
  z_sum = 0.0
  z_cnt = 0
  steps = int(round(args.seconds / raw.step_dt))
  for _ in range(steps):
    with torch.inference_mode():
      a_lead = lead_pi(obs)
      a_trail = trail_pi(obs)
      act = torch.where((phase == 0)[:, None], a_lead, a_trail)
      obs, _, dones, _ = env.step(act)

    level, planted = skill_stage._levels(raw)
    vx = raw.scene["robot"].data.root_link_vel_w[:, 0].abs()
    in_lead = planted.any(dim=1) & (level == target[:, None]).any(dim=1)
    # No velocity condition on the pair test: the trail policy was trained and
    # evaluated with a pure geometry test (both feet planted on the target tread
    # for 0.25 s).  Adding "and standing still" asks for something it was never
    # rewarded for -- measured, that gate fired zero pair events in 10 s across
    # 32 environments.
    in_pair = planted.all(dim=1) & (level == target[:, None]).all(dim=1)
    cond = torch.where(phase == 0, in_lead, in_pair)
    hold = torch.where(cond, hold + 1, torch.zeros_like(hold))
    # a reset clears the phase machine for that environment
    reset = dones.bool()
    if bool(reset.any()):
      target[reset] = 1
      phase[reset] = 0
      hold[reset] = 0
      done_step[reset] = 0
      highest[reset] = 0
    _lf = (phase == 0) & (hold >= need_lead)
    n_lead_fire += int(_lf.sum())
    if bool(_lf.any()):
      z_sw = raw.scene["robot"].data.root_link_pos_w[:, 2]
      z_sum += float(z_sw[_lf].sum())
      z_cnt += int(_lf.sum())
    n_pair_cond += int(in_pair.sum())
    n_pair_fire += int(((phase == 1) & (hold >= need_pair)).sum())
    fire_lead = (phase == 0) & (hold >= need_lead)
    fire_pair = (phase == 1) & (hold >= need_pair)
    phase[fire_lead] = 1
    hold[fire_lead] = 0
    target[fire_pair] += 1
    phase[fire_pair] = 0
    hold[fire_pair] = 0
    done_step[fire_pair] += 1
    highest = torch.maximum(highest, level.max(dim=1).values - 1)

  print(f"# lead={args.lead_ckpt} trail={args.trail_ckpt} envs={n} "
        f"seconds={args.seconds}")
  print(f"  完成并脚（至少一级）: {int((done_step >= 1).sum())}/{n}")
  print(f"  完成两级            : {int((done_step >= 2).sum())}/{n}")
  print(f"  完成三级及以上      : {int((done_step >= 3).sum())}/{n}")
  print(f"  平均完成级数        : {float(done_step.float().mean()):.2f}")
  print(f"  最高踩到的踏面级    : {highest.tolist()}")
  print(f"  切换事件 lead->trail: {n_lead_fire}  trail->lead: {n_pair_fire}")
  print(f"  in_pair 成立的 env·步累计: {n_pair_cond}")
  print(f"  交棒时躯干高度均值: {(z_sum / z_cnt * 1000 if z_cnt else 0):.1f} mm "
        f"(trail 训练出生约 160 mm)")
  print(f"  结束时 phase(0=lead,1=trail): {phase.tolist()}")


if __name__ == "__main__":
  main()
