"""Adapt the user's walking actor to restart from verified top-tread stances."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from mjlab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg

import train_own_stair as stair


def configure(cfg, args, samples):
    cfg.episode_length_s = 3.5
    cfg.events.pop("brake_on_tread")
    cfg.events.pop("push_robot", None)
    cfg.rewards.pop("loaded_landing")
    cfg.events["top_start"] = EventTermCfg(
        func=stair.mdp.stair_transfer_reset, mode="reset",
        params={"samples": samples, "bank_fraction": 1., "approach_fraction": 1.},
    )
    for group in ("actor", "critic"):
        cfg.observations[group].terms["actions"] = ObservationTermCfg(
            func=stair.mdp.stair_transfer_previous_action,
        )
    for name in ("running_speed_range", "action_rate_weight", "standing_envs"):
        cfg.curriculum.pop(name, None)
    cfg.rewards["track_linear_velocity"].weight = 4.
    cfg.rewards["track_linear_velocity"].params["std"] = .12
    cfg.rewards["track_angular_velocity"].weight = 1.5
    cfg.rewards["heading_hold"] = RewardTermCfg(
        func=stair.mdp.heading_hold_reward, weight=2., params={"std": .28},
    )


@torch.inference_mode()
def evaluate(env, runner, samples):
    raw = env.unwrapped
    policy = runner.get_inference_policy(device=raw.device)
    robot = raw.scene["robot"].data
    top = raw.sim.mj_model.geom("terrain_3")
    edge_x = float(top.pos[0] - top.size[0])
    obs, _ = env.reset()
    dead = torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device)
    passed = dead.clone()
    fell = dead.clone()
    furthest = torch.full_like(robot.root_link_pos_w[:, 0], -torch.inf)
    for _ in range(round(raw.cfg.episode_length_s / raw.step_dt)):
        obs, _, done, _ = env.step(policy(obs))
        distance = robot.root_link_pos_w[:, 0] - edge_x
        live = ~dead & ~passed & ~done.bool()
        furthest = torch.where(live, torch.maximum(furthest, distance), furthest)
        passed |= live & (distance >= .14)
        fell |= ~dead & ~passed & raw.termination_manager.terminated
        dead |= done.bool()
        if bool((dead | passed).all()):
            break
    print("EXIT_EVAL " + json.dumps({"episodes": raw.num_envs, "source_poses": len(samples["approach"]),
                                      "passed": int(passed.sum()), "fell": int(fell.sum()),
                                      "median_distance_mm": 1000 * float(furthest.median())}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=stair.SOURCE)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--envs", type=int, default=512)
    parser.add_argument("--iters", type=int, default=140)
    parser.add_argument("--seed", type=int, default=5809)
    args = parser.parse_args()
    args.steps, args.riser, args.speed = 2, .012, .13
    args.walking_rewards, args.brake_distance = True, .035
    args.save_every, args.lr, args.entropy = 40, .000065, .003
    bank = torch.load(args.bank, weights_only=True, map_location="cpu")
    count = len(bank["approach"])
    if count < 30 or count != len(bank["approach_action"]):
        parser.error("Expected at least 30 verified top poses paired with their actual previous actions.")
    order = torch.randperm(count, generator=torch.Generator().manual_seed(4117))
    split = max(10, count // 4)
    rows = order[:split] if args.eval else order[split:]
    samples = {key: value[rows] for key, value in bank.items()}
    stair.configure_torch_backends()
    torch.set_num_threads(1)
    if not args.eval:
        args.out.mkdir(parents=True, exist_ok=False)
        recipe = dict(vars(args), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                      bank_sha256=hashlib.sha256(args.bank.read_bytes()).hexdigest(), sampled_rows=rows.tolist())
        (args.out / "recipe.json").write_text(json.dumps(recipe, default=str, indent=2), encoding="utf-8")
    env, runner = stair.build(args, configure_env=lambda cfg: configure(cfg, args, samples))
    runner.load(str(args.source), load_cfg={"actor": True}, map_location="cuda:0")
    if not args.eval:
        with torch.no_grad():
            runner.alg.actor.distribution.std_param.fill_(.16)
        env.reset()
        runner.learn(num_learning_iterations=args.iters, init_at_random_ep_len=False)
    evaluate(env, runner, samples)
    env.close()


if __name__ == "__main__":
    main()
