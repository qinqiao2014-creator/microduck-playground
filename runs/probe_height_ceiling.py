"""Probe heights above 60 mm with the accepted 60 mm pair, no extra training.

The 60 mm acceptance only worked once the ray rise tolerance stopped rejecting an
exactly 60 mm riser on a floating-point comparison.  That fix also means the old
"58-60 mm is a hard geometric limit" claim has to be re-tested: the range check that
discovers a step uses ray_max_rise, so each probe height needs ray_max_rise set to
that height (plus the same 0.01 mm tolerance).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path("runs").resolve()))
from continue_fixed_stair_ppo import save_state
from stair_checkpoint_tournament import Candidate, evaluate

ROOT = Path("logs/rsl_rl/own_stair/transfer12/ray_60mm_longrun_20261111/height_probe")
RISE = Path("logs/rsl_rl/own_stair/transfer12/ray_60mm_longrun_20261111/rise_60mm")
WALK = Path("logs/rsl_rl/velocity_v4/2026-11-02_23-08-21_walk_stand_finetune/model_6798.pt")
SEEDS = (340019, 360037)
HEIGHTS = (56, 60, 62, 64, 66)

ROOT.mkdir(parents=True, exist_ok=True)
record = json.loads((RISE / "block_012.json").read_text(encoding="utf-8"))
pair = tuple(Path(record[key]) for key in ("first", "upper"))
print("model", pair[0].name, pair[1].name, flush=True)

table = {}
for height in HEIGHTS:
    riser = height / 1000.
    flags = ("--exit-accel", ".18", "--rise-tolerance", ".00001",
             "--ray-max-rise", f"{riser:.4f}")
    candidate = Candidate(f"probe_{height}mm", *pair, WALK, flags)
    rows = []
    for seed in SEEDS:
        row = evaluate(ROOT, candidate, seed, 512, None, riser=riser)
        rows.append({"seed": seed, "walked": row["walked_on_platform"],
                     "engaged": row["engaged"], "detected": row["detected"],
                     "stood": row["stood_by_level"],
                     "exit_falls": row["failed_exit_falls"]})
    table[height] = rows
    print(f"{height:3d} mm",
          [r["walked"] for r in rows],
          "min", min(r["walked"] for r in rows),
          "engaged", [r["engaged"] for r in rows],
          "detected", [r["detected"] for r in rows],
          "stood", [r["stood"] for r in rows], flush=True)
    save_state(ROOT / "height_probe.json", {"seeds": SEEDS,
                                            "first": str(pair[0]), "upper": str(pair[1]),
                                            "table": table})
