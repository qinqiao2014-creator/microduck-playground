"""Transfer the walking actor to a single solid step and evaluate loaded landings."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg, RewardTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab_microduck.tasks import mdp

import skill_climb_rise as skill


TASK = "Mjlab-Running-Flat-MicroDuck"
TARGET_X = skill.EDGE + skill.TREAD / 2
BRAKE_DISTANCE = 0.030
CONTACT = {"target_x": TARGET_X, "tread_depth": skill.TREAD}
SOURCE = Path(
    "logs/rsl_rl/velocity_v4/2026-11-02_23-08-21_walk_stand_finetune/model_6798.pt"
)


def build(args, configure_env=None):
    cfg = load_env_cfg(TASK, play=False)
    cfg.seed = args.seed
    cfg.scene.num_envs = args.envs
    original_clip = deepcopy(cfg.actions["joint_pos"].clip)
    if args.walking_rewards:
        walking = deepcopy(cfg)
        skill.stair_cfg.apply_stair(walking, n_steps=args.steps, riser=args.riser, num_rows=1)
    skill.apply_climb_rise(cfg, riser=args.riser, n_steps=args.steps,
                           spawn_x=(0.170, 0.210), clean=True)
    cfg.actions["joint_pos"].clip = original_clip
    cfg.commands["twist"].ranges.lin_vel_x = (args.speed, args.speed)
    # One tile contains the approach, target tread and landing in that order.
    cfg.scene.sensors += tuple(
        ContactSensorCfg(
            name=f"stair_tread_contact_{index}",
            primary=ContactMatch("geom", r"^(left_foot_collision|right_foot_collision)$", "robot"),
            secondary=ContactMatch("geom", f"terrain_{index + 1}"),
            fields=("found", "force"), reduce="netforce",
        )
        for index in range(args.steps)
    )
    cfg.events["brake_on_tread"] = EventTermCfg(
        func=mdp.stair_brake_command, mode="step",
        params={"target_x": TARGET_X, "speed": args.speed,
                "brake_distance": args.brake_distance, "tread_depth": skill.TREAD},
    )
    cfg.rewards["speed_to_target"].params.update(ramp=args.brake_distance, vmax=args.speed)
    for name in ("beat_bonus", "hold_still_on_tread", "single_stance"):
        cfg.rewards[name].weight = 0.0
    if args.walking_rewards:
        cfg.rewards = walking.rewards
        cfg.curriculum = walking.curriculum
        cfg.curriculum.pop("standing_envs", None)
    cfg.rewards["loaded_landing"] = RewardTermCfg(
        func=mdp.stair_step_landing, weight=12.0 if args.walking_rewards else 18.0,
        params={**CONTACT, "num_treads": args.steps},
    )
    cfg.terminations.pop("rise_done")
    if configure_env is not None:
        configure_env(cfg)
    agent = asdict(load_rl_cfg(TASK))
    agent.update(logger="tensorboard", upload_model=False, seed=args.seed,
                 save_interval=args.save_every, run_name=args.out.name,
                 max_iterations=args.iters)
    agent["algorithm"].update(learning_rate=args.lr, schedule="fixed")
    if getattr(args, "entropy", None) is not None:
        agent["algorithm"]["entropy_coef"] = args.entropy
    if getattr(args, "mirror_loss", 0.) > 0:
        agent["algorithm"]["symmetry_cfg"] = {
            "use_data_augmentation": False, "use_mirror_loss": True,
            "mirror_loss_coeff": args.mirror_loss,
            "data_augmentation_func": "mjlab_microduck.tasks.symmetry.microduck_stair_symmetry",
        }
    raw = ManagerBasedRlEnv(cfg, device="cuda:0")
    # Fail early if a terrain generator change makes the sensor point elsewhere.
    for level in range(1, args.steps + 1):
        geom = raw.sim.mj_model.geom(f"terrain_{level}")
        if abs(float(geom.pos[2] + geom.size[2]) - level * args.riser) > 1e-6:
            raise RuntimeError(f"The support sensor must target tread {level}")
    env = RslRlVecEnvWrapper(raw, clip_actions=agent["clip_actions"])
    return env, load_runner_cls(TASK)(env, agent, str(args.out), "cuda:0")


@torch.inference_mode()
def evaluate(env, runner, steps):
    raw = env.unwrapped
    policy = runner.get_inference_policy(device=raw.device)
    obs, _ = env.reset()
    ended = torch.zeros(raw.num_envs, device=raw.device, dtype=torch.bool)
    lead = ended.clone()
    pair = ended.clone()
    passed = ended.clone()
    fell = ended.clone()
    completed = torch.zeros_like(ended, dtype=torch.long)
    if steps > 1:
        raw._stair_target_index = completed.clamp_max(steps - 1)
    hold_frames = round(0.5 / raw.step_dt)
    for _ in range(round(raw.cfg.episode_length_s / raw.step_dt) + 2):
        obs, _, done, _ = env.step(policy(obs))
        state = mdp.stair_step_state(raw, **CONTACT, num_treads=steps)
        live = ~ended & (completed < steps)
        lead |= live & state["lead_ok"]
        pair |= live & state["pair"]
        completed += (live & (state["hold_steps"] >= hold_frames)).long()
        passed |= completed == steps
        if steps > 1:
            raw._stair_target_index = completed.clamp_max(steps - 1)
        fell |= ~ended & raw.termination_manager.terminated
        ended |= done.bool()
        if bool(ended.all()):
            break
    print("STAIR_EVAL " + json.dumps({
        "episodes": int(ended.sum()), "lead": int(lead.sum()), "pair": int(pair.sum()),
        "held_half_second": int(passed.sum()), "passed": int((passed & ~fell).sum()),
        "fell": int(fell.sum()), "completed_by_level": [
            int((completed >= level).sum()) for level in range(1, steps + 1)
        ],
    }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--riser", type=float, default=0.006)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--iters", type=int, default=320)
    parser.add_argument("--save-every", type=int, default=40)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--speed", type=float, default=skill.GO_VX)
    parser.add_argument("--brake-distance", type=float, default=BRAKE_DISTANCE)
    parser.add_argument("--initial-std", type=float, default=None,
                        help="Set PPO sampling noise while retaining the walking actor mean.")
    parser.add_argument("--walking-rewards", action="store_true",
                        help="Keep the base locomotion objective and add the contact landing reward.")
    args = parser.parse_args()
    if args.steps < 1 or (args.steps != 1 and not args.eval):
        parser.error("--steps must be positive. Training supports one tread at a time.")
    if args.initial_std is not None and (args.eval or not 0 < args.initial_std <= 1):
        parser.error("--initial-std must be in (0, 1] and is only used for training.")
    if not 0 < args.speed <= 0.35 or not 0 < args.brake_distance <= skill.TREAD:
        parser.error("Expected a positive walking speed and a brake distance within the tread depth.")
    configure_torch_backends()
    torch.set_num_threads(1)
    if not args.eval:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "recipe.json").write_text(json.dumps({
            **vars(args), "out": str(args.out.resolve()), "source": str(args.source.resolve()),
            "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
            "loaded": "actor_and_normalizer", "initial_step": 0,
        }, indent=2), encoding="utf-8")
    env, runner = build(args)
    runner.load(str(args.source), load_cfg={"actor": True}, map_location="cuda:0")
    env.unwrapped.common_step_counter = 0
    if args.initial_std is not None:
        with torch.no_grad():
            runner.alg.actor.distribution.std_param.fill_(args.initial_std)
    assert runner.current_learning_iteration == 0 and not runner.alg.optimizer.state
    assert all(group["lr"] == args.lr for group in runner.alg.optimizer.param_groups)
    print(f"STAIR_SOURCE {args.source.resolve()} lr={args.lr} riser={args.riser}", flush=True)
    if args.eval:
        evaluate(env, runner, args.steps)
    else:
        env.reset()
        runner.learn(num_learning_iterations=args.iters, init_at_random_ep_len=True)
        evaluate(env, runner, args.steps)
    env.close()


if __name__ == "__main__":
    main()
