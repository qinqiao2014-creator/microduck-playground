"""Train one ordered 12 mm step from the user's walking actor."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from mjlab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg

import train_own_stair as stair


def configure(cfg, args, samples):
    cfg.episode_length_s = 4.0
    geometry = cfg.scene.terrain.terrain_generator.sub_terrains["stair"]
    geometry.tread = args.tread_depth
    target_x = stair.skill.EDGE + .5 * args.tread_depth
    cfg.events["brake_on_tread"].params.update(target_x=target_x, tread_depth=args.tread_depth)
    pose = cfg.events["reset_base"].params["pose_range"]
    pose.update(x=(.153, .177), y=(-.025, .025), z=(.110, .114), pitch=(-.035, .035))
    cfg.events["reset_base"].params["velocity_range"] = {"x": (0., .015)}
    cfg.events["reset_robot_joints"].params.update(position_range=(-.06, .06), velocity_range=(-.15, .15))
    cfg.events.pop("push_robot", None)
    cfg.events["transfer_start"] = EventTermCfg(
        func=stair.mdp.stair_transfer_reset, mode="reset",
        params={"samples": samples, "bank_fraction": args.bank_fraction,
                "trail_only": args.trail_only, "second_fraction": args.second_fraction,
                "pair_recovery": getattr(args, "pair_recovery", False),
                "ordered_starts": getattr(args, "ordered_starts", False),
                "approach_fraction": getattr(args, "approach_fraction", .42),
                "goal_x_noise": getattr(args, "goal_x_noise", 0.)},
    )
    for sensor in cfg.scene.sensors:
        if sensor.name.startswith("stair_tread_contact_"):
            sensor.fields = ("found", "force", "normal")
            sensor.reduce = "maxforce"
    params = {"target_x": target_x, "tread_depth": args.tread_depth, "num_treads": args.steps}
    cfg.terminations["overstep"] = TerminationTermCfg(
        func=stair.mdp.stair_transfer_overstep,
        params={**params, "reject_first_contact": getattr(args, "strict_overstep", False)})
    completion_bonus = getattr(args, "completion_bonus", 0.)
    if completion_bonus > 0:
        cfg.terminations["stable_hold"] = TerminationTermCfg(
            func=stair.mdp.stair_transfer_held, params=params)
    keep = {"upright", "body_ang_vel", "dof_pos_limits", "action_rate_l2", "foot_slip",
            "head_pose_tracking", "head_pose_bias", "track_angular_velocity"}
    cfg.rewards = {key: cfg.rewards[key] for key in cfg.rewards if key in keep}
    cfg.rewards["transfer_goal"] = RewardTermCfg(func=stair.mdp.stair_transfer_reward,
        weight=1., params={**params, "riser": args.riser, "alignment_scale": args.alignment_scale,
                           "heading_scale": getattr(args, "heading_scale", 0.),
                           "lead_retention": getattr(args, "lead_retention", 0.),
                           "hold_scale": getattr(args, "hold_scale", 0.),
                           "completion_bonus": completion_bonus})
    for group in ("actor", "critic"):
        if any(key.endswith("_action") for key in samples):
            cfg.observations[group].terms["actions"] = ObservationTermCfg(
                func=stair.mdp.stair_transfer_previous_action,
            )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=stair.mdp.stair_transfer_observation,
            params={"target_x": target_x, "tread_depth": args.tread_depth, "target_z": args.riser},
        )
        if getattr(args, "contact_features", False):
            cfg.observations[group].terms["head_command"] = ObservationTermCfg(
                func=stair.mdp.stair_transfer_contact_observation,
                params={"num_treads": args.steps},
            )


@torch.inference_mode()
def evaluate(env, runner):
    raw = env.unwrapped
    policy = runner.get_inference_policy(device=raw.device)
    obs, _ = env.reset()
    target = raw._stair_target_index.clone()
    ended = torch.zeros(raw.num_envs, device=raw.device, dtype=torch.bool)
    lead, pair, held, fell = (ended.clone() for _ in range(4))
    terminal_hold = "stable_hold" in raw.cfg.terminations
    no_success = torch.zeros_like(held)
    for _ in range(round(raw.cfg.episode_length_s / raw.step_dt) + 1):
        obs, _, done, _ = env.step(policy(obs))
        state = raw._single_stair_state[1]
        live = ~ended & ~done.bool()
        lead |= live & state["lead_ok"]
        pair |= live & state["pair"]
        reached = state["hold_steps"] >= round(1. / raw.step_dt)
        succeeded = ~ended & raw.termination_manager.get_term("stable_hold") if terminal_hold else no_success
        held |= (live & reached) | succeeded
        fell |= ~ended & raw.termination_manager.terminated & ~succeeded
        ended |= done.bool()
        if bool(ended.all()):
            break
    print("TRANSFER_EVAL " + json.dumps({
        "envs": raw.num_envs, "lead": int(lead.sum()), "pair": int(pair.sum()),
        "held_one_second": int(held.sum()), "passed": int((held & ~fell).sum()),
        "fell_or_overstepped": int(fell.sum()),
        "passed_by_target": [{"target": i + 1, "envs": int((target == i).sum()),
                              "passed": int((held & ~fell & (target == i)).sum())}
                             for i in range(2) if bool((target == i).any())],
    }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=stair.SOURCE)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--bank-fraction", type=float, default=.70)
    parser.add_argument("--approach-fraction", type=float, default=.42)
    parser.add_argument("--goal-x-noise", type=float, default=0.)
    parser.add_argument("--second-fraction", type=float, default=0.)
    parser.add_argument("--trail-only", action="store_true")
    parser.add_argument("--pair-recovery", action="store_true",
                        help="Train recovery from recorded both-loaded approaches to a stance.")
    parser.add_argument("--alignment-scale", type=float, default=0.)
    parser.add_argument("--heading-scale", type=float, default=0.)
    parser.add_argument("--lead-retention", type=float, default=0.)
    parser.add_argument("--hold-scale", type=float, default=0.)
    parser.add_argument("--completion-bonus", type=float, default=0.,
                        help="Reward and terminate at the first complete one-second hold.")
    parser.add_argument("--strict-overstep", action="store_true")
    parser.add_argument("--mirror-loss", type=float, default=0.)
    parser.add_argument("--contact-features", action="store_true")
    parser.add_argument("--contact-source", action="store_true",
                        help="Source already interprets two slots as support flags.")
    parser.add_argument("--goal-source", action="store_true", help="Source already has the six new features.")
    parser.add_argument("--warm-critic", action="store_true", help="Reuse the source goal critic with a fresh optimizer.")
    parser.add_argument("--resume", action="store_true", help="Restore the actor, critic, optimizer and completed iterations.")
    parser.add_argument("--entropy", type=float)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--eval-bank", action="store_true",
                        help="Evaluate real recorded start states instead of fresh floor poses.")
    parser.add_argument("--riser", type=float, default=.012)
    parser.add_argument("--tread-depth", type=float, default=stair.skill.TREAD)
    parser.add_argument("--launch-speed", type=float, default=.13)
    parser.add_argument("--envs", type=int, default=768)
    parser.add_argument("--iters", type=int, default=320)
    parser.add_argument("--save-every", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--initial-std", type=float, default=.22)
    parser.add_argument("--seed", type=int, default=1601)
    args = parser.parse_args()
    if not all(0 <= value <= 1 for value in (args.bank_fraction, args.second_fraction, args.approach_fraction)):
        parser.error("Reset fractions must be between zero and one")
    if not 0 <= args.goal_x_noise <= .012:
        parser.error("Goal observation noise must be between zero and 12 mm")
    if not .06 <= args.tread_depth <= .14 or not 0 < args.launch_speed <= .35:
        parser.error("Use a tread depth of 60–140 mm and a launch speed above zero and at most .35 m/s")
    if args.warm_critic and not args.goal_source:
        parser.error("--warm-critic requires compatible source goal observations.")
    if args.resume and (args.eval or not args.goal_source or (args.contact_features and not args.contact_source)):
        parser.error("Resuming requires training with the checkpoint's original observation schema.")
    if args.contact_source and not args.contact_features:
        parser.error("A contact source requires --contact-features.")
    if args.pair_recovery and (args.trail_only or args.second_fraction):
        parser.error("Pair recovery uses a first-tread reset bank.")
    if args.completion_bonus and (args.completion_bonus < 0 or not args.strict_overstep):
        parser.error("A completion bonus requires strict premature-contact termination.")
    args.steps, args.walking_rewards = 2, True
    args.speed, args.brake_distance = args.launch_speed, .035
    stair.configure_torch_backends()
    torch.set_num_threads(1)
    samples = torch.load(args.bank, weights_only=True, map_location="cpu") if args.bank else {}
    if args.second_fraction and ("second_start" not in samples or (args.eval and not args.eval_bank)):
        parser.error("Second-tread training requires a bank of verified first-tread stances.")
    if args.eval and not args.eval_bank:
        samples = {}
    if args.pair_recovery and not {"near_pair", "pair"}.issubset(samples):
        parser.error("Pair recovery requires both near-pair and quiet-pair observations.")
    if not args.eval:
        args.out.mkdir(parents=True, exist_ok=False)
        recipe = dict(vars(args), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                      visited_states={key: len(value) for key, value in samples.items()})
        (args.out / "recipe.json").write_text(json.dumps(recipe, default=str, indent=2), encoding="utf-8")
    env, runner = stair.build(args, configure_env=lambda cfg: configure(cfg, args, samples))
    raw = env.unwrapped
    if args.resume:
        runner.load(str(args.source), map_location="cuda:0")
        if not runner.alg.optimizer.state:
            raise RuntimeError("The checkpoint has no initialized PPO optimizer state.")
        runner.current_learning_iteration += 1  # Checkpoints name the last completed update.
        print(f"TRANSFER_RESUME next_iteration={runner.current_learning_iteration} "
              f"env_steps={raw.common_step_counter}", flush=True)
    else:
        runner.load(str(args.source), load_cfg={"actor": True, "critic": args.warm_critic}, map_location="cuda:0")
        raw.common_step_counter = 0
        actor = runner.alg.actor
        with torch.no_grad():
            if not args.goal_source:
                actor.mlp[0].weight[:, -6:] = 0.
                actor.obs_normalizer._mean[:, -6:] = 0.
                actor.obs_normalizer._std[:, -6:] = 1.
                actor.obs_normalizer._var[:, -6:] = 1.
            if args.contact_features and not args.contact_source:
                actor.mlp[0].weight[:, 53:55] = 0.
                actor.obs_normalizer._mean[:, 53:55] = 0.
                actor.obs_normalizer._std[:, 53:55] = 1.
                actor.obs_normalizer._var[:, 53:55] = 1.
            if not args.eval:
                actor.distribution.std_param.fill_(args.initial_std)
        assert not runner.alg.optimizer.state and runner.current_learning_iteration == 0
    print(f"TRANSFER_SOURCE {args.source.resolve()} bank={list(samples)} lr={args.lr}", flush=True)
    if not args.eval:
        env.reset()
        runner.learn(num_learning_iterations=args.iters, init_at_random_ep_len=False)
        if not args.eval_bank:
            raw.event_manager.get_term_cfg("transfer_start").params["bank_fraction"] = 0.
    evaluate(env, runner)
    env.close()


if __name__ == "__main__":
    main()
