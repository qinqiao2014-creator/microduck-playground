"""Resume both verified stair PPO checkpoints with their saved training recipes."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from zipfile import is_zipfile

from stair_checkpoint_tournament import Candidate, audit, evaluate, run

# Selection gate.  A reseed moves 128 environments by roughly four, so ranking on the single worst
# seed turned ordinary noise into a "regression" and discarded rounds that had actually raised the
# ceiling (round 9 scored 92/99 with exits falls down from 22/16 to 3/3 and was still thrown away).
# Rank on the total, let one seed give back GATE_SLACK, and refuse the round only if the bad
# actions grew, so a score can never be bought with falls or stolen steps.
GATE_SLACK = 4
BAD_ACTION_SLACK = 1.35
BAD_ACTION_FLOOR = 6
AUDIT_EVERY = 4

BAD_ACTION_KEYS = ("failed_exit_falls", "stepped_ahead", "premature_upper_contact")


def bad_actions(metrics: list[dict | None] | None) -> int | None:
    """Falls, stolen steps and early upper contacts, summed over every selection seed."""
    if not metrics or any(result is None for result in metrics):
        return None
    return sum(result.get(key, 0) for result in metrics for key in BAD_ACTION_KEYS)


def save_state(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temporary.replace(path)


def train(root: Path, name: str, source: Path, recipe: dict, iters: int, smoke: bool = False,
          seed_offset: int = 0) -> Path:
    values = ("bank", "bank_fraction", "approach_fraction", "second_fraction", "goal_x_noise",
              "alignment_scale", "heading_scale", "lead_retention", "hold_scale", "completion_bonus",
              "mirror_loss", "entropy", "riser", "tread_depth", "launch_speed", "save_every", "lr", "seed")
    switches = ("trail_only", "pair_recovery", "strict_overstep", "contact_features", "contact_source")
    flags = [argument for key in values if recipe.get(key) is not None
             for argument in ("--" + key.replace("_", "-"), recipe[key])]
    flags.extend("--" + key.replace("_", "-") for key in switches if recipe.get(key))
    if seed_offset and "--seed" in flags:
        # Retraining from the same best checkpoint with an identical seed would reproduce the
        # previous rollout exactly, so exploration would stall on a repeated result.
        position = flags.index("--seed")
        flags[position + 1] = int(recipe["seed"]) + seed_offset
        print(f"SEED {name}: {recipe['seed']} -> {flags[position + 1]} (restart from a used checkpoint)",
              flush=True)
    start = iteration(source)
    end = start + iters
    for attempt in range(3):
        outputs = [root / name, *sorted(root.glob(f"{name}_retry*"))]
        saved = [path for output in outputs for path in output.glob("model_*.pt")
                 if start < iteration(path) <= end and is_zipfile(path)]
        latest = max(saved, key=iteration, default=source)
        if iteration(latest) == end:
            return latest
        suffix = 0
        while True:
            output = root / (f"{name}_retry{suffix}" if suffix else name)
            if not output.exists():
                break
            suffix += 1
        try:
            run(root, output.name, "train_stair_transfer", "--source", latest, "--resume", "--goal-source",
                "--out", output, "--iters", end - iteration(latest),
                "--envs", 64 if smoke else recipe["envs"], *flags)
        except subprocess.CalledProcessError as error:
            print(f"{output.name} exited with {error.returncode}; checking saved checkpoints", flush=True)
            if attempt == 2 and not is_zipfile(output / f"model_{end}.pt"):
                raise
        checkpoint = output / f"model_{end}.pt"
        if is_zipfile(checkpoint):
            return checkpoint
    raise RuntimeError(f"No completed checkpoint for {name} at iteration {end}")


def iteration(checkpoint: Path) -> int:
    return int(checkpoint.stem.split("_")[-1])


def measure(root: Path, candidate: Candidate, seeds: tuple[int, ...], envs: int = 128) -> list[dict | None]:
    results = []
    for seed in seeds:
        for attempt in range(2):
            trial = candidate if not attempt else replace(candidate, label=f"{candidate.label}_retry")
            try:
                results.append(evaluate(root, trial, seed, envs))
                break
            except (subprocess.CalledProcessError, StopIteration) as error:
                print(f"Evaluation {trial.label} seed {seed} failed: {error}", flush=True)
        else:
            results.append(None)
    return results


def collect_handoffs(root: Path, label: str, first: Path, seed: int) -> Path:
    bank = root / f"{label}.pt"
    if not is_zipfile(bank):
        run(root, label, "collect_stair_states", "--source", first, "--out", bank,
            "--envs", 512, "--seed", seed, "--climb-speed", .17, "--goal-features",
            "--action-history", "--match-route")
    if not is_zipfile(bank):
        raise RuntimeError(f"No complete route handoff bank at {bank}")
    return bank


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--first", type=Path)
    parser.add_argument("--upper", type=Path)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--continuous-block", type=int,
                        help="Updates per actor between evaluations, with no score-based rollback.")
    parser.add_argument("--refresh-handoffs", action="store_true",
                        help="Train from recorded route starts and refresh upper starts from each new first actor.")
    args = parser.parse_args()
    if args.rounds < 1 or bool(args.first) != bool(args.upper):
        parser.error("Use a positive round count and supply both source checkpoints together.")
    if args.continuous_block is not None and (args.continuous_block < 1 or not args.refresh_handoffs):
        parser.error("Continuous blocks need a positive update count and --refresh-handoffs.")
    args.composed = False
    args.out.mkdir(parents=True, exist_ok=True)
    base = Path("logs/rsl_rl/own_stair/transfer12")
    previous = base / "autonomous_20261106_172218"
    first = args.first or previous / "cycle_4_first/model_179.pt"
    upper = args.upper or previous / "cycle_3_upper/model_139.pt"
    walk = Path("logs/rsl_rl/velocity_v4/2026-11-02_23-08-21_walk_stand_finetune/model_6798.pt")
    exit_actor = base / "stage_s_top_walk/model_109.pt"
    recipes = [json.loads(model.with_name("recipe.json").read_text(encoding="utf-8")) for model in (first, upper)]
    journal = args.out / "fixed_progress.json"
    seeds = (7091, 7193)
    iterations_per_actor = args.continuous_block or 120
    evaluation_envs = 512 if args.continuous_block else 128
    manifest = args.out / "fixed_recipe.json"
    frozen = {"initial_first": str(first), "initial_upper": str(upper), "flat_walk": str(walk),
              "top_walk": str(exit_actor), "recipes": recipes, "iterations_per_actor_per_round": iterations_per_actor,
              "selection_seeds": list(seeds)}
    if args.refresh_handoffs:
        seeds = (11311, 12421)
        args.audit_seeds = (69241, 75407)
        frozen.update(refresh_handoffs=True, selection_seeds=list(seeds), audit_seeds=list(args.audit_seeds),
                      collection_seed=11681)
    if args.continuous_block:
        seeds = (16273, 16811)
        args.audit_seeds = (80149, 86257)
        frozen.update(continuous_block=True, selection_seeds=list(seeds), audit_seeds=list(args.audit_seeds),
                      evaluation_envs=evaluation_envs, minimum_gain_points=3)
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != frozen:
        raise RuntimeError("The requested configuration differs from the saved training recipe.")
    if not manifest.exists():
        save_state(manifest, frozen)
    if (args.out / "verified.json").is_file():
        return
    initial_recipes = recipes
    if args.refresh_handoffs and not args.continuous_block:
        initial_bank = collect_handoffs(args.out, "initial_handoffs", first, 11681)
        initial_recipes = [dict(recipe, bank=str(initial_bank)) for recipe in recipes]
    if journal.is_file():
        state = json.loads(journal.read_text(encoding="utf-8"))
    else:
        train(args.out, "smoke_first_resume", first, initial_recipes[0], 5, smoke=True)
        train(args.out, "smoke_upper_resume", upper, initial_recipes[1], 5, smoke=True)
        state = {"round": 0, "first": str(first), "upper": str(upper), "baseline": None, "best": None}
        save_state(journal, state)

    while state["round"] < args.rounds:
        index = state["round"] + 1
        previous_best = state.get("best")
        restarting = bool(previous_best) and Path(state["first"]) == Path(previous_best["first"])
        seed_offset = index if restarting and not args.continuous_block else 0
        first = train(args.out, f"fixed_{index:04d}_first", Path(state["first"]), initial_recipes[0], iterations_per_actor,
                      seed_offset=seed_offset)
        upper_recipe = initial_recipes[1]
        if args.refresh_handoffs:
            bank = collect_handoffs(args.out, f"fixed_{index:04d}_handoffs", first, 11681 + 43 * index)
            upper_recipe = dict(upper_recipe, bank=str(bank))
        upper = train(args.out, f"fixed_{index:04d}_upper", Path(state["upper"]), upper_recipe, iterations_per_actor,
                      seed_offset=seed_offset)
        candidate = Candidate(f"fixed_{index:04d}", first, upper, walk, (), exit_actor)
        if state.get("baseline") is None:
            baseline = Candidate("fixed_baseline", Path(frozen["initial_first"]),
                                 Path(frozen["initial_upper"]), walk, (), exit_actor)
            baseline_metrics = measure(args.out, baseline, seeds, evaluation_envs)
            if all(metric is not None for metric in baseline_metrics):
                state["baseline"] = baseline_metrics
                if state["best"] is None:
                    state["best"] = {"first": str(baseline.first), "upper": str(baseline.upper),
                                     "metrics": baseline_metrics}
        measured = measure(args.out, candidate, seeds, evaluation_envs)
        score = [result["walked_on_platform"] for result in measured if result is not None]
        best = state["best"]
        best_score = [result["walked_on_platform"] for result in best["metrics"]] if best else [-1]
        complete = len(score) == len(seeds)
        adopt = complete and sum(score) > sum(best_score) and min(score) >= min(best_score) - GATE_SLACK
        if args.continuous_block:
            gain = sum(score) - sum(best_score)
            adopt = (complete and best is not None and 100 * gain >= 3 * evaluation_envs * len(seeds)
                     and all(after >= before for after, before in zip(score, best_score, strict=True)))
        elif adopt and best is not None:
            before, after = bad_actions(best["metrics"]), bad_actions(measured)
            if before is not None and after is not None and after > before * BAD_ACTION_SLACK + BAD_ACTION_FLOOR:
                print(f"REFUSE round={index} score={score} totals {sum(score)}>{sum(best_score)} but bad "
                      f"actions {after} vs {before}; keeping the cleaner pair", flush=True)
                adopt = False
        if adopt:
            state["best"] = {"first": str(first), "upper": str(upper), "metrics": measured}
            best = state["best"]
            best_score = list(score)
            print(f"BEST round={index} score={score} total={sum(score)}", flush=True)
        state["round"] = index
        state["metrics"] = measured
        # Keep this round's pair unless it truly collapsed.  Restarting from the best checkpoint after
        # every wobble throws away the 120 iterations just trained and the run circles one checkpoint
        # forever, which is exactly what the 135-round line showed: best still at round 49.
        if not args.continuous_block and complete and best is not None and min(score) < min(best_score) - GATE_SLACK:
            state["first"] = best["first"]
            state["upper"] = best["upper"]
            print(f"REGRESS round={index} min={min(score)} best_min={min(best_score)} slack={GATE_SLACK}; "
                  f"next round restarts from the best pair, not from this round", flush=True)
        else:
            state["first"] = str(first)
            state["upper"] = str(upper)
        save_state(journal, state)
        audit_seeds = getattr(args, "audit_seeds", None)
        if audit_seeds and not args.continuous_block and complete and index % AUDIT_EVERY == 0:
            # Same checkpoints, different seeds: catches a pair that only looks good on the two seeds
            # used for selection, without letting it change what gets adopted.
            checked = measure(args.out, replace(candidate, label=f"{candidate.label}_audit"), audit_seeds)
            audit_score = [result["walked_on_platform"] for result in checked if result is not None]
            state["audit"] = {"round": index, "seeds": list(audit_seeds), "score": audit_score,
                              "selection": score}
            save_state(journal, state)
            spread = (sum(audit_score) / len(audit_score) - sum(score) / len(score)) if audit_score else None
            print(f"AUDIT round={index} seeds={audit_seeds} score={audit_score} vs selection {score}"
                  + (f" ({spread:+.1f}/seed)" if spread is not None else ""), flush=True)
        if complete and 10 * min(score) >= 9 * evaluation_envs:
            try:
                if audit(args, candidate):
                    return
            except (subprocess.CalledProcessError, StopIteration) as error:
                print(f"Independent evaluation failed: {error}", flush=True)
    print(f"Completed {state['round']} fixed PPO rounds", flush=True)


if __name__ == "__main__":
    main()
