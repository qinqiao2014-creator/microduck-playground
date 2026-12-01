"""Formal acceptance measurement for one stair height with an existing model pair.

Mirrors the 60 mm acceptance protocol (512 episodes x 2 fresh seeds, then a replay
audit: 1.0 s hold on both treads, upright, no backtrack, no premature contact) but
keeps the height as a parameter so higher steps can be checked without a new
curriculum script.

Usage: probe_accept_height.py <height_mm> <first.pt> <upper.pt> [seed_a seed_b]
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import torch

sys.path.insert(0, str(Path("runs").resolve()))
from continue_fixed_stair_ppo import save_state
from stair_checkpoint_tournament import Candidate, evaluate, run

HEIGHT = int(sys.argv[1])
PAIR = (Path(sys.argv[2]), Path(sys.argv[3]))
SEEDS = tuple(int(value) for value in sys.argv[4:6]) if len(sys.argv) > 5 else (550007, 660013)
THRESHOLD = 410
WALK = Path("logs/rsl_rl/velocity_v4/2026-11-02_23-08-21_walk_stand_finetune/model_6798.pt")
VIDEO_DIR = Path("D:/code/microduck-notes/videos")
ROOT = Path("logs/rsl_rl/own_stair/transfer12/ray_60mm_longrun_20261111") / f"accept_{HEIGHT}mm"
ROOT.mkdir(parents=True, exist_ok=True)
RISER = HEIGHT / 1000.


def inspect(path: Path) -> dict:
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
    checkpoint_match = all(
        trace.get(key) is not None and Path(trace[key]).resolve() == model.resolve()
        for key, model in zip(("climb", "upper"), PAIR, strict=True)
    )
    passed = (trace["geometry"] == {"rises_mm": [float(HEIGHT)] * 2, "treads_mm": [70.] * 2}
              and bool(trace["passed"]) and int(trace["stood"]) == 2 and not bool(trace["fell"])
              and min(holds) >= 1. - 1e-6
              and not bool(trace["premature_upper_contact"].any())
              and .014 <= trace["first_actual_toe_gap"] <= .040
              and bool((trace["phase"] == 4).any()) and trace["exit_policy"] is None
              and walk is not None and Path(walk).resolve() == WALK.resolve()
              and checkpoint_match and bool(torch.isfinite(trace["qpos"]).all())
              and float(trace["top_distance"].max()) >= .1399
              and tilt <= 30. and backtrack <= .025)
    return {"seed": None, "passed": passed, "hold_seconds": holds,
            "max_platform_tilt_deg": round(tilt, 2),
            "max_platform_backtrack_mm": round(1000 * backtrack, 2) if len(x) else None,
            "geometry": trace["geometry"]}


def main() -> int:
    print(f"height {HEIGHT} mm  model {PAIR[0].name} / {PAIR[1].name}  seeds {SEEDS}", flush=True)
    flags = ("--exit-accel", ".18", "--rise-tolerance", ".00001",
             "--ray-max-rise", f"{RISER:.4f}")
    candidate = Candidate(f"accept_{HEIGHT}", *PAIR, WALK, flags)
    rows, checks = [], []
    for seed in SEEDS:
        trace = ROOT / f"trace_{seed}.pt"
        row = evaluate(ROOT, candidate, seed, 512, trace, riser=RISER)
        check = inspect(trace)
        check["seed"] = seed
        rows.append({"seed": seed, "walked": row["walked_on_platform"],
                     "engaged": row["engaged"], "stood": row["stood_by_level"],
                     "exit_falls": row["failed_exit_falls"]})
        checks.append(check)
        print(f"  seed {seed}  walked {row['walked_on_platform']}  engaged {row['engaged']}"
              f"  replay {'PASS' if check['passed'] else 'FAIL'}"
              f"  hold {check['hold_seconds']}  tilt {check['max_platform_tilt_deg']}", flush=True)

    scores = [row["walked"] for row in rows]
    accepted = all(value >= THRESHOLD for value in scores) and all(c["passed"] for c in checks)
    record = {"height_mm": HEIGHT, "seeds": SEEDS, "first": str(PAIR[0]), "upper": str(PAIR[1]),
              "threshold": THRESHOLD, "scores": scores, "rows": rows,
              "replay_checks": checks, "accepted": accepted}
    save_state(ROOT / "acceptance.json", record)
    print(f"VERDICT {HEIGHT} mm  {scores}  min {min(scores)}  "
          f"replay {'all pass' if all(c['passed'] for c in checks) else 'failed'}  "
          f"-> {'ACCEPTED' if accepted else 'REJECTED'}", flush=True)

    if accepted:
        video = VIDEO_DIR / f"microduck_{HEIGHT}mm_independent_80.mp4"
        pending = video.with_name(f"{video.stem}_pending.mp4")
        traces = [str(ROOT / f"trace_{seed}.pt") for seed in SEEDS]
        run(ROOT, "render", "render_ray_stairs_replay", *traces, "--video", pending,
            "--title", f"MicroDuck · {HEIGHT} mm · 独立验收通过")
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(pending),
                        "-map", "0:v:0", "-f", "null", "-"], check=True)
        pending.replace(video)
        record["video"] = str(video)
        save_state(ROOT / "acceptance.json", record)
        print(f"VIDEO {video}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
