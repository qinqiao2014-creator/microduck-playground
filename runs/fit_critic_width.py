"""Make a walk checkpoint loadable by the StandUp task.

The StandUp task's critic observes 74 numbers, the walking task's critic 76, so
`runner.load(..., strict=True)` refuses the file.  The ACTOR is 61 in both and
is what determines behaviour, so it is copied untouched; only the critic's
input layer and its observation-normaliser statistics are trimmed to the new
width (prefix of the columns, which is the least wrong guess available -- the
value head re-fits within a few dozen iterations anyway).

  python runs/fit_critic_width.py --src <walk ckpt> --dst <new ckpt> --actor-in 61 --critic-in 74
"""

from __future__ import annotations

import argparse

import torch


def trim_first_dim(t: torch.Tensor, new_in: int) -> torch.Tensor:
  if t.dim() == 2 and t.shape[1] > new_in:
    return t[:, :new_in].contiguous()
  return t


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", required=True)
  ap.add_argument("--dst", required=True)
  ap.add_argument("--critic-in", type=int, required=True)
  args = ap.parse_args()

  ck = torch.load(args.src, map_location="cpu", weights_only=False)
  sd = ck["critic_state_dict"]
  for key in list(sd):
    if key == "mlp.0.weight":
      sd[key] = trim_first_dim(sd[key], args.critic_in)
    elif key.startswith("obs_normalizer._"):
      sd[key] = trim_first_dim(sd[key], args.critic_in)
  ck["critic_state_dict"] = sd

  # Adam's moments are shaped like the params, so the critic's first layer
  # leaves 76-wide exp_avg/exp_avg_sq behind and the first optimizer step dies
  # with "size of tensor a (76) must match b (74)".  Trim them the same way.
  opt = ck.get("optimizer_state_dict")
  trimmed = 0
  if isinstance(opt, dict):
    for st in opt.get("state", {}).values():
      for k, v in list(st.items()):
        if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == 76:
          st[k] = v[:, :args.critic_in].contiguous()
          trimmed += 1

  print(f"[fit] actor in  = {tuple(ck['actor_state_dict']['mlp.0.weight'].shape)}")
  print(f"[fit] critic in = {tuple(sd['mlp.0.weight'].shape)} (target {args.critic_in})")
  print(f"[fit] trimmed {trimmed} optimizer tensors")
  torch.save(ck, args.dst)
  print(f"[fit] wrote {args.dst}")


if __name__ == "__main__":
  main()
