"""Improve an inherited climb policy with its own verified successful attempts."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch
from mjlab.tasks.registry import load_rl_cfg
from rsl_rl.models import MLPModel
from tensordict import TensorDict

import train_own_stair as stair
import train_stair_transfer as transfer


@torch.inference_mode()
def collect(env, policy, noise_scale: float, until_hold: bool = False):
    raw = env.unwrapped
    obs, _ = env.reset()
    ended = torch.zeros(raw.num_envs, device=raw.device, dtype=torch.bool)
    held = ended.clone()
    failed = ended.clone()
    noise = torch.zeros((raw.num_envs, raw.action_manager.total_action_dim), device=raw.device)
    saved_obs, saved_actions, active = [], [], []
    for _ in range(round(raw.cfg.episode_length_s / raw.step_dt) + 1):
        mean = policy(obs)
        # Correlated exploration changes a real swing or weight transfer; it
        # does not average to frame-by-frame actuator jitter.
        noise.mul_(.88).add_(torch.randn_like(noise), alpha=noise_scale * .475)
        action = mean + noise
        if env.clip_actions is not None:
            action = action.clamp(-env.clip_actions, env.clip_actions)
        saved_obs.append(obs["actor"].to(torch.float16))
        saved_actions.append(action.to(torch.float16))
        active.append(~ended & ~held if until_hold else ~ended)
        obs, _, done, _ = env.step(action)
        state = raw._single_stair_state[1]
        held |= ~ended & ~done.bool() & (state["hold_steps"] >= round(1. / raw.step_dt))
        failed |= ~ended & raw.termination_manager.terminated
        ended |= done.bool()
        if bool(ended.all()):
            break
    keep = held & ~failed
    include = torch.stack(active)[:, keep]
    states = torch.stack(saved_obs)[:, keep][include].clone()
    actions = torch.stack(saved_actions)[:, keep][include].clone()
    # Inference tensors cannot be saved for backward by the supervised actor.
    return states.cpu(), actions.cpu(), int(keep.sum())


def distill_examples(args):
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    data = []
    next_episode = 0
    for path in args.examples:
        examples = torch.load(path, weights_only=True, map_location="cpu")
        target_rows = examples["target"] == args.target - 1
        if not bool(target_rows.any()):
            continue
        target = {key: value[target_rows] for key, value in examples.items()}
        _, ids = target["rollout"].unique(return_inverse=True)
        target["rollout"] = ids + next_episode
        next_episode += int(ids.max()) + 1
        data.append(target)
    if next_episode < args.min_success:
        raise RuntimeError(f"Need {args.min_success} successful demonstrations, found {next_episode}")

    x = torch.cat([entry["actor"] for entry in data]).float()
    y = torch.cat([entry["action"] for entry in data]).float()
    episodes = torch.cat([entry["rollout"] for entry in data])
    settling = torch.cat([entry["settling"] for entry in data])
    held_out = torch.zeros(next_episode, dtype=torch.bool)
    held_out[torch.randperm(next_episode)[:max(1, next_episode // 6)]] = True
    validation = held_out[episodes].nonzero().flatten()
    training = (~held_out[episodes]).nonzero().flatten()
    frequency = episodes.bincount().float()
    weight = torch.where(settling, .45, 1.) * (frequency.mean() / frequency[episodes]).sqrt()

    cfg = load_rl_cfg(stair.TASK).actor
    observation = TensorDict({"actor": x[:1]}, batch_size=[1])
    actor = MLPModel(observation, {"actor": ["actor"]}, "actor", y.shape[1],
                     hidden_dims=cfg.hidden_dims, activation=cfg.activation,
                     obs_normalization=cfg.obs_normalization, distribution_cfg=deepcopy(cfg.distribution_cfg))
    checkpoint = torch.load(args.source, weights_only=True, map_location="cpu")
    actor.load_state_dict(checkpoint["actor_state_dict"])
    actor.eval()

    def predict(rows):
        return actor(TensorDict({"actor": x[rows]}, batch_size=[len(rows)]))

    with torch.no_grad():
        anchor = torch.cat([predict(rows) for rows in torch.arange(len(x)).split(2048)])
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    for epoch in range(args.epochs):
        for rows in training[torch.randperm(len(training))].split(1024):
            action = predict(rows)
            error = (action - y[rows]).square().mean(dim=1)
            anchor_error = (action - anchor[rows]).square().mean(dim=1)
            loss = ((error + .15 * anchor_error) * weight[rows]).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
            optimizer.step()
        with torch.no_grad():
            errors = [(predict(rows) - y[rows]).square().mean(dim=1) for rows in validation.split(2048)]
            score = float((torch.cat(errors) * weight[validation]).mean())
        print(f"DISTILL_EPOCH {epoch} heldout={score:.6f} frames={len(x)} episodes={next_episode}", flush=True)
        if score < best:
            best = score
            torch.save({"actor_state_dict": actor.state_dict(), "critic_state_dict": checkpoint["critic_state_dict"],
                        "iter": 0, "infos": None}, args.out / "model_0.pt")
    recipe = dict(vars(args), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  example_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in args.examples},
                  successful_rollouts=next_episode, supervised_frames=len(x), heldout_loss=best)
    (args.out / "recipe.json").write_text(json.dumps(recipe, default=str, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--examples", type=Path, action="append",
                        help="Fit ordered stands recorded from actual ray-routed approaches.")
    parser.add_argument("--target", choices=(1, 2), type=int, default=1)
    parser.add_argument("--envs", type=int, default=1536)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--min-success", type=int, default=32)
    parser.add_argument("--noise", type=float, default=.09)
    parser.add_argument("--strict-overstep", action="store_true")
    parser.add_argument("--until-hold", action="store_true",
                        help="Fit the movement through the first verified stand.")
    parser.add_argument("--zero-entry-memory", action="store_true",
                        help="Match a zeroed previous-action observation at the climb handoff.")
    parser.add_argument("--goal-x-noise", type=float, default=0.)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=2159)
    parser.add_argument("--tread-depth", type=float, default=.07)
    parser.add_argument("--launch-speed", type=float, default=.13)
    args = parser.parse_args()
    if args.examples:
        distill_examples(args)
        return
    args.steps, args.riser, args.walking_rewards = 2, .012, True
    args.speed, args.brake_distance = args.launch_speed, .035
    args.save_every, args.iters = 5, 5
    args.bank_fraction = 1. if args.target == 1 else 0.
    args.second_fraction = float(args.target == 2)
    args.trail_only, args.alignment_scale = False, 0.
    args.approach_fraction = 1.
    bank = torch.load(args.bank, weights_only=True, map_location="cpu") if args.bank else {}
    if args.target == 1:
        bank = {key: value for key, value in bank.items() if key in {"approach", "approach_action"}}
    elif "second_start" not in bank:
        parser.error("A second-tread rollout requires verified first-tread start states.")
    if args.zero_entry_memory:
        bank = {key: value for key, value in bank.items() if not key.endswith("_action")}
    stair.configure_torch_backends()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    env, runner = stair.build(args, configure_env=lambda cfg: transfer.configure(cfg, args, bank))
    runner.load(str(args.source), load_cfg={"actor": True, "critic": True}, map_location="cuda:0")
    raw = env.unwrapped
    raw.common_step_counter = 0
    actor = runner.get_inference_policy(device=raw.device)
    states, actions, successes = [], [], 0
    for batch in range(args.batches):
        obs, act, n = collect(env, actor, args.noise, args.until_hold)
        print(f"IMITATION_BATCH {batch} successes={n}/{raw.num_envs} frames={len(obs)}", flush=True)
        if len(obs):
            states.append(obs)
            actions.append(act)
        successes += n
    if successes < args.min_success:
        env.close()
        raise RuntimeError(f"Only {successes} valid trajectories, need {args.min_success}")
    x = torch.cat(states).to(device=raw.device, dtype=torch.float32)
    y = torch.cat(actions).to(device=raw.device, dtype=torch.float32)
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        total = 0.
        for ids in torch.randperm(len(x), device=raw.device).split(2048):
            obs = TensorDict({"actor": x[ids]}, batch_size=[len(ids)])
            loss = (actor(obs) - y[ids]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        print(f"IMITATION_EPOCH {epoch} mse={total / len(x):.6f}", flush=True)
    checkpoint = {"actor_state_dict": actor.state_dict(),
                  "critic_state_dict": runner.alg.critic.state_dict(), "iter": 0, "infos": None}
    torch.save(checkpoint, args.out / "model_0.pt")
    recipe = dict(vars(args), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  successful_rollouts=successes, supervised_frames=len(x))
    (args.out / "recipe.json").write_text(json.dumps(recipe, default=str, indent=2), encoding="utf-8")
    raw.event_manager.get_term_cfg("transfer_start").params["bank_fraction"] = 0.
    transfer.evaluate(env, runner)
    env.close()


if __name__ == "__main__":
    main()
