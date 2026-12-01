"""Re-run the exact 60 mm acceptance measurement with the current code.

passed.json recorded 426 / 412 on seeds 340019 / 360037 at 00:51.  mdp.py and
run_ray_stairs.py were both rewritten at 10:56, after that record was written.
This script repeats the identical measurement so we can tell whether those edits
changed the evaluation itself.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path("runs").resolve()))
from continue_fixed_stair_ppo import save_state
from stair_checkpoint_tournament import Candidate, evaluate

ROOT = Path("logs/rsl_rl/own_stair/transfer12/ray_60mm_longrun_20261111/ray_recheck")
RISE = Path("logs/rsl_rl/own_stair/transfer12/ray_60mm_longrun_20261111/rise_60mm")
WALK = Path("logs/rsl_rl/velocity_v4/2026-11-02_23-08-21_walk_stand_finetune/model_6798.pt")
SEEDS = (340019, 360037)

ROOT.mkdir(parents=True, exist_ok=True)
record = json.loads((RISE / "block_012.json").read_text(encoding="utf-8"))
pair = tuple(Path(record[key]) for key in ("first", "upper"))
accepted = json.loads((RISE / "passed.json").read_text(encoding="utf-8"))

print("model", pair[0].name, pair[1].name, flush=True)
print("accepted_at_0051", [row["walked_on_platform"] for row in accepted["metrics"]], flush=True)

results = {}
for label, flags in (
    ("asis_rise_tol", ("--exit-accel", ".18", "--rise-tolerance", ".00001")),
    ("plain", ("--exit-accel", ".18")),
):
    candidate = Candidate(label, *pair, WALK, flags)
    rows = [evaluate(ROOT, candidate, seed, 512, None, riser=.060) for seed in SEEDS]
    results[label] = rows
    print(f"{label:16s}", [row["walked_on_platform"] for row in rows],
          "engaged", [row["engaged"] for row in rows],
          "stood", [row["stood_by_level"] for row in rows], flush=True)
    save_state(ROOT / "recheck.json", {"seeds": SEEDS, "results": results,
                                       "accepted": [row["walked_on_platform"]
                                                    for row in accepted["metrics"]]})
