"""Height-parameterised version of the 60 mm long run: train, screen, audit, never stop.

Derived from `run_curriculum60_longrun.py` (left untouched as the record of the 60 mm
pass).  Two substantive differences:

  * the target riser is argv[1], and the starting actor pair is argv[3]/argv[4] -- the
    pair that passed the previous height;
  * `--ray-max-rise` is threaded through BOTH the sample collection and the evaluation.
    Without it every stage silently runs on the 60 mm default and a 64 mm step is
    invisible to the ray controller: collection saves zero legal handoffs and the run
    dies with `no_legal_ray_handoff` before training ever starts.

Usage:
    python runs/run_curriculum_height.py <height_mm> <root_dir> <first.pt> <upper.pt> \
        [boost.pt] [exit_accel]
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from zipfile import is_zipfile

import torch

sys.path.insert(0, str(Path("runs").resolve()))
from continue_fixed_stair_ppo import save_state, train
from stair_checkpoint_tournament import Candidate, evaluate, run

HEIGHT = int(sys.argv[1])
ROOT = Path(sys.argv[2])
START = (Path(sys.argv[3]), Path(sys.argv[4]))
BOOST = Path(sys.argv[5]) if len(sys.argv) > 5 else START[0]
WALK = Path("logs/rsl_rl/velocity_v4/2026-11-02_23-08-21_walk_stand_finetune/model_6798.pt")
VIDEO_DIR = Path("D:/code/microduck-notes/videos")
ENVS = 512
THRESHOLD = 410
UPDATES = 360
# The run never stops on its own any more (user instruction 2026-11-11: "keep training
# until I tell you to stop").  After this many blocks without a new best, the chain is
# rewound to the best pair and training continues from there -- rewinding is not a stop,
# it prevents the chain from drifting downhill block after block.
RESET_AFTER = 8
MIN_UPPER_STARTS = 32
BANK_ENVS = 1024
BOOST_ENVS = 512
EXIT_ACCEL = float(sys.argv[6]) if len(sys.argv) > 6 else .18
RISE_TOLERANCE = .00001  # Ray hit heights can differ by rounding at the cut-off height.
RAY_MAX_RISE = HEIGHT / 1000.
RAY_ARGS = ("--rise-tolerance", str(RISE_TOLERANCE), "--ray-max-rise", f"{RAY_MAX_RISE:.4f}")
SEEDS = (90001 + 997 * HEIGHT, 90504 + 997 * HEIGHT)  # same screening seeds as the plateau run
TRAINING_RECIPE = {"first_approach": .88, "first_bank": .9, "hold": 2., "bonus": 18.}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def status(phase, **details):
    save_state(ROOT / "status.json", {"height_mm": HEIGHT, "phase": phase,
                                      "last_verified_height_mm": HEIGHT if phase == "completed" else HEIGHT - 2,
                                      **details})


def as_paths(record):
    return Path(record["first"]), Path(record["upper"])


def as_record(pair, metrics):
    return {"first": str(pair[0]), "upper": str(pair[1]), "metrics": metrics}


def scores(metrics):
    return [row["walked_on_platform"] for row in metrics]


def rank(metrics):
    counts = scores(metrics)
    return min(counts), sum(counts)


def merge_banks(paths, out):
    merged = {}
    for path in paths:
        if not path.exists():
            continue
        data = torch.load(path, weights_only=True, map_location="cpu")
        for key, value in data.items():
            merged.setdefault(key, []).append(value)
    combined = {key: torch.cat(values) for key, values in merged.items() if values}
    torch.save(combined, out)
    return out, {key: len(value) for key, value in combined.items()}


def collect(root, label, source, seed, envs):
    path = root / f"{label}.pt"
    for attempt in range(3):
        suffix = f"_retry{attempt}" if attempt else ""
        target = root / f"{label}{suffix}.pt"
        try:
            if not is_zipfile(target):
                run(root, f"{label}_collect_{attempt}", "collect_stair_states",
                    "--source", source, "--out", target, "--envs", envs,
                    "--seed", seed + 29 * attempt, "--riser", HEIGHT / 1000,
                    "--climb-speed", .17, "--goal-features", "--action-history",
                    "--match-route", "--allow-partial", *RAY_ARGS)
            samples = torch.load(target, weights_only=True, map_location="cpu")
        except (subprocess.CalledProcessError, OSError, RuntimeError):
            continue
        if len(samples.get("approach", ())):
            return target
    return None


def bank(root, label, first, seed):
    """Collect from the active policy and merge a second bank from the accepted 58 mm actor."""
    primary = collect(root, f"{label}_primary", first, seed, BANK_ENVS)
    if primary is None:
        return None, 0
    boost = collect(root, f"{label}_boost", BOOST, seed + 911, BOOST_ENVS)
    merged, counts = merge_banks([primary, boost] if boost else [primary],
                                 root / f"{label}.pt")
    samples = torch.load(merged, weights_only=True, map_location="cpu")
    print(f"BANK {label} {json.dumps(counts)}", flush=True)
    return merged, len(samples.get("second_start", ()))


def recipes(sample_path, seed):
    common = {"riser": HEIGHT / 1000, "tread_depth": .07, "bank": str(sample_path),
              "envs": 768, "save_every": 40, "entropy": .004, "strict_overstep": True,
              "hold_scale": TRAINING_RECIPE["hold"], "completion_bonus": TRAINING_RECIPE["bonus"]}
    first = dict(common, bank_fraction=TRAINING_RECIPE["first_bank"],
                 approach_fraction=TRAINING_RECIPE["first_approach"],
                 second_fraction=0., alignment_scale=5., launch_speed=.17, lr=6.5e-5, seed=seed)
    upper = dict(common, bank_fraction=.45, approach_fraction=.42, second_fraction=.95,
                 alignment_scale=7., launch_speed=.13, lr=5.5e-5, seed=seed + 101)
    return first, upper


def measure(root, label, pair, seeds, captures=()):
    rows = []
    for index, seed in enumerate(seeds):
        for attempt in range(3):
            name = label if attempt == 0 else f"{label}_retry{attempt}"
            candidate = Candidate(name, *pair, WALK, ("--exit-accel", str(EXIT_ACCEL), *RAY_ARGS))
            try:
                replay = captures[index] if captures else None
                row = evaluate(root, candidate, seed, ENVS, replay, riser=HEIGHT / 1000)
                if row["geometry"] != {"rises_mm": [float(HEIGHT)] * 2, "treads_mm": [70.] * 2}:
                    raise RuntimeError(f"Unexpected evaluation geometry: {row['geometry']}")
                rows.append(row)
                break
            except (subprocess.CalledProcessError, StopIteration):
                if attempt == 2:
                    raise
    return rows


def inspect_replay(path, pair=None):
    trace = torch.load(path, weights_only=True, map_location="cpu")
    holds = [float(trace["hold_steps"][trace["target"] == index].max()) * trace["dt"]
             if bool((trace["target"] == index).any()) else 0. for index in range(2)]
    walking = (trace["phase"] == 3) & (trace["top_distance"] >= .02)
    orientation = trace["qpos"][walking, 3:7]
    upright = 1 - 2 * orientation[:, 1:3].square().sum(dim=1)
    tilt = float(torch.rad2deg(torch.acos(upright.clamp(-1, 1))).max()) if len(orientation) else 180.
    x = trace["top_distance"][walking]
    backtrack = float((x.cummax(dim=0).values - x).max()) if len(x) else float("inf")
    walk = trace.get("walk")
    checkpoint_match = pair is None or all(
        trace.get(key) is not None and Path(trace[key]).resolve() == model.resolve()
        for key, model in zip(("climb", "upper"), pair, strict=True)
    )
    passed = (trace["geometry"] == {"rises_mm": [float(HEIGHT)] * 2, "treads_mm": [70.] * 2}
              and trace["passed"] and trace["stood"] == 2 and not trace["fell"]
              and min(holds) >= 1. - 1e-6 and not bool(trace["premature_upper_contact"].any())
              and .014 <= trace["first_actual_toe_gap"] <= .040
              and bool((trace["phase"] == 4).any()) and trace["exit_policy"] is None
              and walk is not None and Path(walk).resolve() == WALK.resolve() and checkpoint_match
              and bool(torch.isfinite(trace["qpos"]).all()) and float(trace["top_distance"].max()) >= .1399
              and tilt <= 30. and backtrack <= .025)
    return {"passed": passed, "row": trace["row"], "hold_seconds": holds,
            "max_platform_tilt_deg": round(tilt, 2),
            "max_platform_backtrack_mm": round(1000 * backtrack, 2) if len(x) else None}


def render_verified(root, label, replays):
    video = VIDEO_DIR / f"microduck_{HEIGHT}mm_independent_80.mp4"
    pending = video.with_name(f"{video.stem}_pending.mp4")
    for attempt in range(3):
        try:
            run(root, f"{label}_render_{attempt}", "render_ray_stairs_replay", *replays,
                "--video", pending, "--title", f"MicroDuck · {HEIGHT} mm · 独立验收通过")
            subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(pending),
                            "-map", "0:v:0", "-f", "null", "-"], check=True)
            pending.replace(video)
            return video
        except (subprocess.CalledProcessError, OSError):
            if attempt == 2:
                raise


def try_audit(root, stage, pair, metrics, label, force=False):
    count = scores(metrics)
    if not force and (min(count) < 405 or sum(count) < 2 * THRESHOLD):
        return None
    base_seed = 1000003 + HEIGHT * 100000 + (stage * 2 + int(force)) * 1009
    seeds = (base_seed, base_seed + 503)
    replays = tuple(root / f"{label}_audit_{seed}.pt" for seed in seeds)
    status("audit", block=stage, first=str(pair[0]), upper=str(pair[1]), screening=count)
    audit = measure(root, f"{label}_audit", pair, seeds, replays)
    record = as_record(pair, audit) | {"height_mm": HEIGHT, "seeds": seeds, "block": stage,
                                       "screening": count, "exit_accel": EXIT_ACCEL,
                                       "ray_rise_tolerance_m": RISE_TOLERANCE,
                                       "ray_max_rise_m": RAY_MAX_RISE}
    audit_path = root / f"{label}_audit.json"
    save_state(audit_path, record)
    if not all(item >= THRESHOLD for item in scores(audit)):
        return None
    record["replay_checks"] = [inspect_replay(path, pair) for path in replays]
    save_state(audit_path, record)
    if not all(check["passed"] for check in record["replay_checks"]):
        return None
    status("rendering", block=stage, scores=scores(audit))
    record["video"] = str(render_verified(root, label, replays))
    save_state(root / "passed.json", record)
    return pair


def record_limit(reason, **details):
    record = {"attempted_height_mm": HEIGHT, "reason": reason, **details}
    save_state(ROOT / "limit.json", record)
    status("limit", **record)


def stage():
    root = ROOT / f"rise_{HEIGHT}mm"
    root.mkdir(parents=True, exist_ok=True)
    journal = root / "journal.json"
    passed = root / "passed.json"
    if passed.exists():
        return as_paths(read(passed))
    if journal.exists():
        state = read(journal)
    else:
        status("collecting_initial", first=str(START[0]), upper=str(START[1]))
        initial_bank, upper_starts = bank(root, "initial_handoffs", START[0], 19000 + 137 * HEIGHT)
        if initial_bank is None:
            record_limit("no_legal_ray_handoff", attempted_episodes=BANK_ENVS + BOOST_ENVS)
            return None
        status("smoke", first=str(START[0]), upper=str(START[1]))
        first_smoke, upper_smoke = recipes(initial_bank, 21000 + 137 * HEIGHT)
        train(root, "smoke_first", START[0], first_smoke, 5, smoke=True)
        upper_ready = upper_starts >= MIN_UPPER_STARTS
        if upper_ready:
            train(root, "smoke_upper", START[1], upper_smoke, 5, smoke=True)
        status("baseline", first=str(START[0]), upper=str(START[1]))
        baseline = measure(root, "baseline", START, SEEDS)
        best = as_record(START, baseline)
        state = {"block": 0, "chain": best, "best": best, "exit_accel": EXIT_ACCEL,
                 "upper_ready": upper_ready, "blocks_without_gain": 0, "rise_tolerance": RISE_TOLERANCE}
        save_state(journal, state)

    if state.get("rise_tolerance", 0.) != RISE_TOLERANCE:
        status("rebaseline_ray_tolerance", block=state["block"])
        candidates = dict.fromkeys((as_paths(state["best"]), as_paths(state["chain"])))
        measured = [as_record(pair, measure(root, f"ray_rebaseline_{index}", pair, SEEDS))
                    for index, pair in enumerate(candidates)]
        best = max(measured, key=lambda record: rank(record["metrics"]))
        first, upper = as_paths(best)
        status("smoke_ray_tolerance", block=state["block"], first=str(first), upper=str(upper))
        sample_path = collect(root, "ray_tolerance_smoke_handoffs", first, 231801, 128)
        if sample_path is None:
            raise RuntimeError("No legal handoffs were captured with the corrected ray comparison.")
        first_smoke, upper_smoke = recipes(sample_path, 231807)
        train(root, "ray_tolerance_smoke_first", first, first_smoke, 5, smoke=True)
        train(root, "ray_tolerance_smoke_upper", upper, upper_smoke, 5, smoke=True)
        state.update(best=best, chain=best, blocks_without_gain=0, rise_tolerance=RISE_TOLERANCE)
        save_state(journal, state)

    while True:
        block = state["block"] + 1
        label = f"block_{block:03}"
        first, upper = as_paths(state["chain"])
        seed = 26003 + HEIGHT * 1109 + block * 131
        status("collecting_first", block=block, first=str(first), upper=str(upper))
        first_bank, _ = bank(root, f"{label}_before", first, seed)
        if first_bank is None:
            record_limit("no_legal_ray_handoff", attempted_episodes=BANK_ENVS + BOOST_ENVS)
            return None
        first_recipe, _ = recipes(first_bank, seed + 17)
        status("training_first", block=block, first=str(first), upper=str(upper), iterations=UPDATES)
        first = train(root, f"{label}_first", first, first_recipe, UPDATES)

        status("collecting_upper", block=block, first=str(first), upper=str(upper))
        upper_bank, upper_starts = bank(root, f"{label}_after", first, seed + 71)
        if upper_starts >= MIN_UPPER_STARTS:
            _, upper_recipe = recipes(upper_bank, seed + 17)
            if not state.get("upper_ready", True):
                status("smoke_upper", block=block, first=str(first), upper=str(upper))
                train(root, "smoke_upper", upper, upper_recipe, 5, smoke=True)
                state["upper_ready"] = True
            status("training_upper", block=block, first=str(first), upper=str(upper), iterations=UPDATES)
            upper = train(root, f"{label}_upper", upper, upper_recipe, UPDATES)

        pair = (first, upper)
        status("screening", block=block, first=str(first), upper=str(upper))
        metrics = measure(root, label, pair, SEEDS)
        result = as_record(pair, metrics) | {"legal_upper_starts": upper_starts}
        save_state(root / f"{label}.json", result)
        if (verified := try_audit(root, block, pair, metrics, label)) is not None:
            return verified

        if rank(metrics) > rank(state["best"]["metrics"]):
            state["best"] = result
            state["blocks_without_gain"] = 0
        else:
            state["blocks_without_gain"] = state.get("blocks_without_gain", 0) + 1
        state["block"] = block
        state["chain"] = result
        save_state(journal, state)
        if state["blocks_without_gain"] >= RESET_AFTER:
            # Never stop: rewind to the strongest pair and keep going.
            state["chain"] = state["best"]
            state["blocks_without_gain"] = 0
            save_state(journal, state)
            status("rewound_to_best", block=block,
                   best_screening=scores(state["best"]["metrics"]),
                   next_block=block + 1)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    save_state(ROOT / "recipe.json", {
        "initial_first": str(START[0]), "initial_upper": str(START[1]),
        "boost_source": str(BOOST), "original_walk": str(WALK),
        "height_mm": HEIGHT, "tread_mm": 70, "evaluation_episodes": ENVS,
        "minimum_each": THRESHOLD, "screen_seeds": SEEDS,
        "updates_per_actor_per_block": UPDATES, "training_recipe": TRAINING_RECIPE,
        "bank_envs": BANK_ENVS, "boost_envs": BOOST_ENVS,
        "exit_acceleration": EXIT_ACCEL, "rewind_after_blocks": RESET_AFTER,
        "ray_rise_tolerance_m": RISE_TOLERANCE, "ray_max_rise_m": RAY_MAX_RISE,
        "stops_on_its_own": False,
        "require_rendered_verified_replays": True,
    })
    pair = stage()
    if pair is None:
        return
    status("completed", first=str(pair[0]), upper=str(pair[1]))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save_state(ROOT / "failure.json", {"error": repr(error)})
        raise
