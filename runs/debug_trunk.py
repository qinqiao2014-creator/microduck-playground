"""Print spawn_root_z next to the live root height to see if _trunk_rise is sane."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends
import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.robot.ladder import StairLadderGeometry
from mjlab_microduck.tasks import MicroduckOnPolicyRunner, mdp
from mjlab_microduck.tasks.microduck_ladder_env_cfg import (
    MicroduckLadderRlCfg, make_microduck_ladder_env_cfg)
import skill_stage

RUN = Path("logs/stairs_two_beat/s28_lead_up")
CKPT = "model_58898.pt"

recipe = json.loads((RUN / "recipe.json").read_text())
configure_torch_backends()
torch.set_num_threads(1)

riser = recipe["riser_mm"] / 1000.0
geo = StairLadderGeometry(num_treads=recipe["num_treads"], alternating=False,
                          tread_depth_m=recipe["tread_mm"] / 1000.0)
cfg = make_microduck_ladder_env_cfg(
    play=False, geometry=geo,
    level_table=({"riser": (riser, riser),
                  "angle": (recipe["angle_deg"], recipe["angle_deg"])},),
    episode_length_s=2.6)
cfg.scene.num_envs = 8
cfg.seed = 7
spawn = cfg.events["reset_stair_ladder"].params
spawn["fixed_level"] = 0
spawn["level_mix_prob"] = 0.0
for k in ("landing_spawn_prob", "landing_approach_prob", "top_spawn_prob",
          "swing_spawn_prob"):
    if k in spawn:
        spawn[k] = 0.0
spawn["floor_spawn_prob"] = 0.0
spawn["max_start_tread"] = 0
skill_stage.apply(cfg, stage="lead", riser=riser, floor_gap_m=0.005, spawn="stance")

raw = ManagerBasedRlEnv(cfg, device="cuda:0")
agent = asdict(MicroduckLadderRlCfg)
agent.update(logger="tensorboard", upload_model=False,
             experiment_name="eval", run_name="eval")
agent["algorithm"]["symmetry_cfg"] = None
env = RslRlVecEnvWrapper(raw, clip_actions=agent.get("clip_actions"))
runner = MicroduckOnPolicyRunner(env, agent, str(RUN / "_dbg"), "cuda:0")
runner.load(str(RUN / CKPT), map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

obs, _ = env.reset()
for _ in range(3):
    with torch.no_grad():
        obs, _, _, _ = env.step(policy(obs))

st = mdp._stair_state(raw)
robot = raw.scene["robot"]
z = robot.data.root_link_pos_w[:, 2]
print(f"step_dt={raw.step_dt:.4f} riser={riser*1000:.1f}mm")
print("spawn_root_z :", [round(float(v), 4) for v in st.spawn_root_z.tolist()])
print("root z (w)   :", [round(float(v), 4) for v in z.tolist()])
print("raw rise     :", [round(float(v), 3) for v in ((z - st.spawn_root_z) / riser).tolist()])

# Also report the body heights the reset actually asked for.
print("body z       :", [round(float(v), 4) for v in
                          robot.data.body_link_pos_w[:, 0, 2].tolist()])
