"""Print every input of skill_step_v2._settled() step by step, one rollout.

Built exactly like runs/trace_gait.py so the numbers are comparable.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path


def main() -> None:
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.utils.torch import configure_torch_backends

  import mjlab_microduck.tasks  # noqa: F401
  from mjlab_microduck.robot.ladder import StairLadderGeometry
  from mjlab_microduck.tasks import MicroduckOnPolicyRunner
  from mjlab_microduck.tasks.microduck_ladder_env_cfg import (
      MicroduckLadderRlCfg, make_microduck_ladder_env_cfg)
  import skill_step_v2 as sk

  run = Path("logs/stairs_two_beat")
  ckpt = "official_climber.pt"
  recipe = json.loads((run / "recipe.json").read_text())
  configure_torch_backends()
  torch.set_num_threads(1)

  riser = recipe["riser_mm"] / 1000.0
  gap = 0.08
  geo = StairLadderGeometry(num_treads=recipe["num_treads"],
                            alternating=False,
                            tread_depth_m=recipe["tread_mm"] / 1000.0)
  cfg = make_microduck_ladder_env_cfg(
      play=False, geometry=geo,
      level_table=({"riser": (riser, riser),
                    "angle": (recipe["angle_deg"], recipe["angle_deg"])},),
      episode_length_s=8.5)
  cfg.scene.num_envs = 1
  cfg.seed = 0
  spawn = cfg.events["reset_stair_ladder"].params
  spawn["floor_spawn_prob"] = recipe["floor_prob"]
  spawn["fixed_level"] = 0
  spawn["level_mix_prob"] = 0.0
  for k in ("landing_spawn_prob", "landing_approach_prob", "top_spawn_prob"):
    if k in spawn:
      spawn[k] = 0.0
  sk.apply(cfg, riser=riser, floor_gap_m=gap)
  cfg.commands["twist"].ranges.lin_vel_x = (0.07, 0.07)

  raw = ManagerBasedRlEnv(cfg, device="cuda:0")
  agent = asdict(MicroduckLadderRlCfg)
  agent.update(logger="tensorboard", upload_model=False,
               experiment_name="dbg", run_name="dbg")
  agent["algorithm"]["symmetry_cfg"] = None
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.get("clip_actions"))
  runner = MicroduckOnPolicyRunner(env, agent, str(run / "_dbg"), "cuda:0")
  runner.load(str(run / ckpt), map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  obs = env.get_observations()

  print(f"{'t':>5} {'trunk_x':>8} {'x0':>8} {'riser':>8} {'pass':>7} "
        f"{'Lv0':>4} {'Lv1':>4} {'start':>5} {'pl0':>4} {'pl1':>4} "
        f"{'vx':>7} {'hold':>4} {'ok':>3}")
  for i in range(60):
    tm0 = raw.termination_manager
    pre = {}
    for nm in tm0.active_terms:
      t = tm0.get_term_cfg(nm)
      try:
        pre[nm] = bool(t.func(raw, **t.params)[0])
      except Exception:  # noqa: BLE001
        pre[nm] = None
    with torch.no_grad():
      obs, *_ = env.step(policy(obs))
    terminated = bool(raw.reset_terminated[0])
    st, hold, _ = sk._sync(raw)
    lvl, pl = sk._feet(raw)
    x = float(sk._trunk_x(raw)[0])
    x0b = sk._buf(raw, "_v2_start_x", raw.num_envs, torch.float32)
    x0 = float(x0b[0])
    vx = float(raw.scene["robot"].data.root_link_lin_vel_w[0, 0])
    ok = bool(sk._settled(raw, gap, 0.25)[0])
    if i % 2 == 0 or ok:
      print(f"{i * raw.step_dt:5.2f} {x:8.4f} {x0:8.4f} {x0 + gap:8.4f} "
            f"{x - (x0 + gap - 0.01):7.4f} {lvl[0, 0].item():4d} "
            f"{lvl[0, 1].item():4d} {st[0].item():5d} {int(pl[0, 0]):4d} "
            f"{int(pl[0, 1]):4d} {vx:7.4f} {hold[0].item():4d} {int(ok):3d}"
            + ("   <-- RESET" if terminated else ""))
    if terminated:
      print("FIRED:", [k for k, v in pre.items() if v])
      print("ALL  :", pre)
      break


if __name__ == "__main__":
  main()
