"""Measure which learned climbers recover the same physically observed starts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import train_own_stair as stair
import train_stair_transfer as transfer


@torch.inference_mode()
def rollout(env, runner, seed: int):
    raw = env.unwrapped
    raw.seed(seed)
    obs, _ = env.reset()
    initial = obs["actor"].clone().cpu()
    policy = runner.get_inference_policy(device=raw.device)
    ended = torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device)
    passed = ended.clone()
    early = ended.clone()
    required = round(1. / raw.step_dt)
    for _ in range(round(raw.cfg.episode_length_s / raw.step_dt)):
        obs, _, done, _ = env.step(policy(obs))
        state = raw._single_stair_state[1]
        active = ~ended & ~passed
        early |= active & state["higher_loaded"]
        passed |= active & ~done.bool() & ~early & (state["hold_steps"] >= required)
        ended |= done.bool()
        if bool((ended | passed).all()):
            break
    return initial, passed.cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--seed", type=int, default=6089)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    bank = torch.load(args.bank, weights_only=True, map_location="cpu")
    samples = {"approach": bank["approach"]}
    args.envs = len(samples["approach"])
    args.steps, args.riser, args.tread_depth = 2, .012, .07
    args.speed, args.brake_distance = .17, .035
    args.walking_rewards, args.save_every, args.iters, args.lr = True, 5, 5, .000065
    args.bank_fraction, args.approach_fraction, args.second_fraction = 1., 1., 0.
    args.trail_only, args.alignment_scale = False, 0.
    args.ordered_starts, args.strict_overstep, args.goal_x_noise = True, True, .002
    stair.configure_torch_backends()
    torch.set_num_threads(1)
    env, runner = stair.build(args, configure_env=lambda cfg: transfer.configure(cfg, args, samples))
    observations, labels = [], []
    for repeat in range(args.repeats):
        score = []
        initial = None
        for model in args.source:
            runner.load(str(model), load_cfg={"actor": True}, map_location="cuda:0")
            observed, success = rollout(env, runner, args.seed + repeat * 83)
            if initial is None:
                initial = observed
            elif not torch.allclose(initial, observed, atol=1e-4, rtol=1e-5):
                raise RuntimeError("Experts received different initial observations for the same reset seed.")
            score.append(success)
            print(f"EXPERT {repeat} {model} {int(success.sum())}/{args.envs}", flush=True)
        observations.append(initial)
        labels.append(torch.stack(score, dim=1))
    env.close()
    scores = torch.stack(labels)
    output = {"actor": torch.stack(observations), "passed": scores,
              "experts": [str(path) for path in args.source], "seed": args.seed}
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(output, args.out / "expert_overlap.pt")
    statistics = {"starts": args.envs, "repeats": args.repeats,
                  "per_expert": scores.float().mean(dim=(0, 1)).tolist(),
                  "any_expert": float(scores.any(dim=2).float().mean()),
                  "same_expert_all_repeats": float(scores.all(dim=0).any(dim=1).float().mean())}
    print("EXPERT_OVERLAP " + json.dumps(statistics), flush=True)


if __name__ == "__main__":
    main()
