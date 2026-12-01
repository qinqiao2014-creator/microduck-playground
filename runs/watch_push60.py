"""Wait for the plateau run to record its limit, then start the 60 mm push run.

The plateau run (ray_80_height_curriculum_20261109) ends either by writing
rise_60mm/passed.json (accepted) or rise_60mm/limit.json (screening_plateau).
Only in the second case do we start the push run, and only once.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

JOB = Path("logs/rsl_rl/own_stair/transfer12/ray_80_height_curriculum_20261109")
STAGE = JOB / "rise_60mm"
NEW = Path("logs/rsl_rl/own_stair/transfer12/ray_60mm_push_20261110")
LOG = JOB / "push60_watch.log"  # the .out file is held open by the cmd redirection
MARK = JOB / "push60_started.json"
PYTHON = Path(".venv/Scripts/python.exe")


def log(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")


def main() -> int:
    log(f"watching {STAGE} for limit/passed before starting {NEW}")
    while True:
        if (STAGE / "passed.json").exists():
            log("60 mm was accepted by the plateau run; push run not needed")
            return 0
        limit = STAGE / "limit.json"
        if limit.exists():
            try:
                reason = json.loads(limit.read_text(encoding="utf-8")).get("reason")
            except (OSError, ValueError):
                reason = "unreadable"
            log(f"plateau run stopped ({reason}); starting push run")
            break
        time.sleep(60)
    MARK.parent.mkdir(parents=True, exist_ok=True)
    MARK.write_text(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "target": str(NEW)}), encoding="utf-8")
    NEW.mkdir(parents=True, exist_ok=True)
    with (JOB / "push60_launcher.out").open("a", encoding="utf-8") as out:
        process = subprocess.Popen(
            [str(PYTHON), "-u", "runs/run_curriculum60_push.py", str(NEW), "0.18"],
            stdout=out, stderr=subprocess.STDOUT, cwd=str(Path.cwd()))
    log(f"push run launched, pid {process.pid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
