"""Re-screen the strongest 60 mm pairs on seeds none of them ever saw.

Screening scores come from the two seeds that also drove checkpoint selection, so the
top of that list is partly fitted.  This rerun uses three fresh seeds to pick a start
pair for the long run on evidence that transfers.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path("runs").resolve()))
from continue_fixed_stair_ppo import save_state
from stair_checkpoint_tournament import Candidate, evaluate

WALK = Path("logs/rsl_rl/velocity_v4/2026-11-02_23-08-21_walk_stand_finetune/model_6798.pt")
ROOT = Path("logs/rsl_rl/own_stair/transfer12/ray_60mm_push_20261110/pick_best")
SEEDS = (3300011, 4410017, 5520023)  # disjoint from screening (149821/150324) and audits (7xxxxxx)
CANDIDATES = (
    ("new_block_009",
     "logs/rsl_rl/own_stair/transfer12/ray_60mm_push_20261110/rise_60mm/block_009_first/model_23320.pt",
     "logs/rsl_rl/own_stair/transfer12/ray_60mm_push_20261110/rise_60mm/block_009_upper/model_23400.pt"),
    ("old_block_010",
     "logs/rsl_rl/own_stair/transfer12/ray_80_height_curriculum_20261109/rise_60mm/block_010_first/model_22480.pt",
     "logs/rsl_rl/own_stair/transfer12/ray_80_height_curriculum_20261109/rise_60mm/block_010_upper/model_22560.pt"),
    ("new_block_007",
     "logs/rsl_rl/own_stair/transfer12/ray_60mm_push_20261110/rise_60mm/block_007_first/model_22600.pt",
     "logs/rsl_rl/own_stair/transfer12/ray_60mm_push_20261110/rise_60mm/block_007_upper/model_22680.pt"),
    ("old_block_008",
     "logs/rsl_rl/own_stair/transfer12/ray_80_height_curriculum_20261109/rise_60mm/block_008_first/model_22000.pt",
     "logs/rsl_rl/own_stair/transfer12/ray_80_height_curriculum_20261109/rise_60mm/block_008_upper/model_22080.pt"),
    ("new_block_001",
     "logs/rsl_rl/own_stair/transfer12/ray_60mm_push_20261110/rise_60mm/block_001_first/model_20440.pt",
     "logs/rsl_rl/own_stair/transfer12/ray_60mm_push_20261110/rise_60mm/block_001_upper/model_20520.pt"),
)


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    for label, first, upper in CANDIDATES:
        rows = [evaluate(ROOT, Candidate(f"{label}_{seed}", Path(first), Path(upper), WALK,
                                        ("--exit-accel", ".18")), seed, 512, None, riser=.06)
                for seed in SEEDS]
        walked = [row["walked_on_platform"] for row in rows]
        record = {"label": label, "first": first, "upper": upper, "walked": walked,
                  "min": min(walked), "mean": round(sum(walked) / len(walked), 1),
                  "engaged": [row["engaged"] for row in rows]}
        results.append(record)
        print("PICK " + json.dumps(record), flush=True)
        save_state(ROOT / "pick_best.json", {"seeds": SEEDS, "results": sorted(
            results, key=lambda item: (item["min"], item["mean"]), reverse=True)})
    best = max(results, key=lambda item: (item["min"], item["mean"]))
    print("BEST " + json.dumps(best), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
