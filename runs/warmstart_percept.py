"""Warm-start a 61D blind checkpoint into the 196D vision policy.

Adding the terrain scan changes the actor's input width (61 -> 196). Loading the
old weights strictly would fail, and retraining from scratch would throw away
the walking + 8 mm climbing skill that took the whole night to learn.

So: copy the old weights into the FIRST 61 columns of the new first layer and
zero the 135 new columns. Zero input weights mean the network initially ignores
the height scan entirely -- it behaves exactly like the old policy -- and then
PPO learns to use the new input on top of a working gait.

The observation normaliser and the Adam moments for those two layers are padded
the same way (mean 0 / var 1 / std 1 / moments 0), which is the neutral value
for "this input does not exist yet".

Usage:
  python runs/warmstart_percept.py \
      --src logs/rsl_rl/velocity_v4/2026-11-03_01-52-10_stair_s2/model_8895.pt \
      --dst logs/rsl_rl/velocity_v7/warmstart_s2/model_0.pt \
      --new-actor-in 196 --new-critic-in 211
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def pad_matrix(old: torch.Tensor, new_in: int) -> torch.Tensor:
    assert old.dim() == 2 and old.shape[1] <= new_in, (old.shape, new_in)
    out = torch.zeros(old.shape[0], new_in, dtype=old.dtype)
    out[:, : old.shape[1]] = old
    return out


def pad_vector(old: torch.Tensor, new_in: int, fill: float) -> torch.Tensor:
    out = torch.full((1, new_in), fill, dtype=old.dtype)
    out[:, : old.shape[1]] = old
    return out


def patch_model(sd: dict, new_in: int) -> dict:
    """Widen the first linear layer + observation normaliser in place."""
    key = "mlp.0.weight"
    old_in = sd[key].shape[1]
    if old_in == new_in:
        return sd
    sd[key] = pad_matrix(sd[key], new_in)
    for name, fill in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
        nk = f"obs_normalizer.{name}"
        if nk in sd and sd[nk].shape[1] != new_in:
            sd[nk] = pad_vector(sd[nk], new_in, fill)
    return sd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--new-actor-in", type=int, default=196)
    ap.add_argument("--new-critic-in", type=int, default=211)
    args = ap.parse_args()

    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    old_actor_in = ck["actor_state_dict"]["mlp.0.weight"].shape[1]
    old_critic_in = ck["critic_state_dict"]["mlp.0.weight"].shape[1]
    old_shapes = {
        tuple(ck["actor_state_dict"]["mlp.0.weight"].shape),
        tuple(ck["critic_state_dict"]["mlp.0.weight"].shape),
    }

    ck["actor_state_dict"] = patch_model(ck["actor_state_dict"], args.new_actor_in)
    ck["critic_state_dict"] = patch_model(ck["critic_state_dict"], args.new_critic_in)

    # Adam moments for the two widened layers: zeros for the new columns, which
    # means "no gradient history yet" rather than a stale step size.
    opt = ck.get("optimizer_state_dict")
    padded = 0
    if opt:
        for state in opt["state"].values():
            for key in ("exp_avg", "exp_avg_sq"):
                t = state.get(key)
                if t is None or t.dim() != 2 or tuple(t.shape) not in old_shapes:
                    continue
                new_in = args.new_actor_in if t.shape[1] == old_actor_in else args.new_critic_in
                state[key] = pad_matrix(t, new_in)
                padded += 1

    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, dst)

    print(f"actor  {old_actor_in:3d} -> {args.new_actor_in}")
    print(f"critic {old_critic_in:3d} -> {args.new_critic_in}")
    print(f"padded {padded} optimizer tensors")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
