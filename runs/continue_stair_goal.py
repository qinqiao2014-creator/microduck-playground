"""Continue the fixed 12 mm stair task, selecting by physical route evaluations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch


def wait_for(path: Path, seconds: int = 5400) -> None:
    until = time.monotonic() + seconds
    while not path.is_file() or time.time() - path.stat().st_mtime < 3.:
        if time.monotonic() >= until:
            raise TimeoutError(f"The preceding run did not produce {path}")
        time.sleep(15)


def execute(root: Path, name: str, script: str, *args) -> str:
    path = root / f"{name}.log"
    print(f"RUN {name}", flush=True)
    with path.open("w", encoding="utf-8") as output:
        subprocess.run([sys.executable, "-u", f"runs/{script}.py", *map(str, args)],
                       stdout=output, stderr=subprocess.STDOUT, check=True)
    return path.read_text(encoding="utf-8", errors="replace")


def metric(output: str, key: str) -> dict:
    return json.loads(next(line[len(key) + 1:] for line in reversed(output.splitlines())
                           if line.startswith(key + " ")))


def route(root, name, first, speed, upper, seed, envs=128, capture=None):
    flags = ("--capture", capture) if capture else ()
    result = metric(execute(root, name, "run_ray_stairs", "--riser", .012,
                            "--steps", 2, "--seconds", 12, "--envs", envs, "--seed", seed,
                            "--climb", first, "--upper", upper, "--climb-goal-features",
                            "--climb-speed", speed, "--upper-climb-speed", .13,
                            "--position-brake-time", .13, *flags), "RAY_ROUTE")
    print(name, json.dumps(result), flush=True)
    return result


def train(root, name, source, bank, speed, seed, *, steps, bank_fraction, second_fraction,
          alignment, learning_rate, noise):
    common = ("--source", source, "--goal-source", "--warm-critic", "--bank", bank,
              "--bank-fraction", bank_fraction, "--second-fraction", second_fraction,
              "--launch-speed", speed, "--lr", learning_rate, "--entropy", .004,
              "--initial-std", noise, "--alignment-scale", alignment, "--seed", seed)
    execute(root, f"{name}_smoke", "train_stair_transfer", "--out", root / f"{name}_smoke",
            "--envs", 64, "--iters", 5, *common)
    execute(root, f"{name}_train", "train_stair_transfer", "--out", root / name,
            "--envs", 768, "--iters", steps, "--save-every", 40, *common)
    return root / name / f"model_{steps - 1}.pt"


def select(root, existing):
    first = [(existing / "stage_a/model_319.pt", .13),
             (existing / "stage_d_narrow85/model_160.pt", .17),
             (existing / "stage_d_narrow85/model_259.pt", .17)]
    upper = [existing / f"stage_e_upper/model_{i}.pt" for i in (80, 160, 229)]
    for path in (first[-1][0], upper[-1]):
        wait_for(path)
    imitation = existing / "stage_f_imitation/model_0.pt"
    if imitation.is_file():
        first.append((imitation, .13))
    upper_ranking = []
    for i, model in enumerate(upper):
        scored = metric(execute(root, f"upper_select_{i}", "train_stair_transfer",
            "--out", root / f"_upper_select_{i}", "--source", model, "--goal-source",
            "--eval", "--eval-bank", "--bank", existing / "second_start_holdout.pt",
            "--bank-fraction", 0, "--second-fraction", 1, "--seed", 3793, "--envs", 128), "TRANSFER_EVAL")
        upper_ranking.append((scored["passed"], i, model))
    upper = max(upper_ranking)[2]
    rankings = []
    for i, (model, speed) in enumerate(first):
        result = route(root, f"first_select_{i}", model, speed, upper, 3889)
        rankings.append(((result["walked_on_platform"], result["stood_by_level"][0]), i, model, speed))
    score, _, model, speed = max(rankings)
    return model, speed, upper, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    existing = Path("logs/rsl_rl/own_stair/transfer12")
    bank_path = existing.parent / "transfer12_states.pt"
    bank = torch.load(bank_path, weights_only=True)
    first, speed, upper, best = select(root, existing)
    for i in range(args.rounds):
        # Keep the held-out route seed constant for model selection. The final
        # audit has separate seeds that the optimizer never sees.
        align = (5., 9., 3., 7.)[i % 4]
        noise = (.20, .16, .24, .18)[i % 4]
        name = f"cycle_{i}"
        candidate = train(root, f"{name}_first", first, bank_path, speed, 3907 + i * 71,
                          steps=180, bank_fraction=.65, second_fraction=0., alignment=align,
                          learning_rate=.000065, noise=noise)
        single = route(root, f"{name}_first_check", candidate, speed, upper, 3889)
        first_score = (single["walked_on_platform"], single["stood_by_level"][0])
        if first_score >= best:
            first, best = candidate, first_score
        fresh_bank = root / f"{name}_recorded.pt"
        execute(root, f"{name}_collect", "collect_stair_states", "--source", first,
                "--goal-features", "--climb-speed", speed, "--seed", 4817 + i * 173,
                "--envs", 384, "--out", fresh_bank)
        new = torch.load(fresh_bank, weights_only=True)
        if len(new.get("stood", ())) >= 10:
            second_bank = root / f"{name}_upper_states.pt"
            torch.save({**bank, "second_start": new["stood"]}, second_bank)
            candidate_upper = train(root, f"{name}_upper", upper, second_bank, .13, 5419 + i * 71,
                                    steps=140, bank_fraction=.45, second_fraction=.90, alignment=align,
                                    learning_rate=.000055, noise=noise)
            combined = route(root, f"{name}_upper_check", first, speed, candidate_upper, 3889)
            upper_score = (combined["walked_on_platform"], combined["stood_by_level"][0])
            if upper_score >= best:
                upper, best = candidate_upper, upper_score
        progress = {"cycle": i, "first": str(first), "first_speed": speed,
                    "upper": str(upper), "selection": best}
        (root / "best.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
        if best[0] < 116:
            continue
        replay = root / "verified_route.pt"
        audit = [route(root, f"audit_{i}_{seed}", first, speed, upper, seed, 256, replay if j == 0 else None)
                 for j, seed in enumerate((27191, 31793))]
        if any(result["walked_on_platform"] < 231 for result in audit):
            continue
        execute(root, "render", "render_ray_stairs_replay", replay, "--video", args.video)
        subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-v", "error", "-xerror", "-i",
                        str(args.video), "-f", "null", "-"], check=True)
        progress.update(audit=audit, video=str(args.video.resolve()),
                        sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (first, upper)})
        (root / "verified.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
        print("VERIFIED", progress, flush=True)
        return
    print("REVIEW", best, flush=True)


if __name__ == "__main__":
    main()
