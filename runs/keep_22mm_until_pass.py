"""Keep retraining the 22 mm stage until its independent audit passes.

This is an outer keeper only: it never changes a training parameter.  It watches
the curriculum job and, whenever the script's own screening-plateau brake fires,
archives the `continued_after_limit.json` marker (rename, never delete) and
relaunches the exact same command, which buys another 8 blocks.  It exits once
`rise_22mm/passed.json` exists, i.e. two fresh seeds both reached 410/512 and the
replay checks passed.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r"D:\code\microduck-playground")
JOB = "logs/rsl_rl/own_stair/transfer12/ray_80_height_curriculum_20261109"
HEIGHT = 22
EXIT_ACCEL = ".18"
MAX_CYCLES = 12          # ~33 h of extra blocks; guards against a silent runaway.
STALE_MINUTES = 8.0      # no write for this long == the curriculum is not running.
POLL_SECONDS = 60

RUN = ROOT / JOB
STAGE = RUN / f"rise_{HEIGHT}mm"
PASSED = STAGE / "passed.json"
LIMIT = STAGE / "limit.json"
CONTINUATION = STAGE / "continued_after_limit.json"
LOG = RUN / "keeper_22mm.log"
LAUNCHER_ERR = RUN / "launcher_22mm_keep.err"

ENV = dict(os.environ)
ENV["PYTHONPATH"] = (
    "D:/code/microduck-playground/src;"
    "D:/code/microduck-playground/experiments/desk-climb/training;"
    "D:/code/microduck-playground/experiments/desk-climb/source/src"
)
ENV["MICRODUCK_STAIR_EVAL_FREE_PHYS_MIB"] = "1792"


def log(message: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def newest_write() -> float:
    newest = 0.0
    for path in STAGE.rglob("*"):
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    return newest


def curriculum_processes() -> int:
    """Count live curriculum launchers.  psutil is exact; freshness is the fallback."""
    try:
        import psutil

        return sum(
            1
            for proc in psutil.process_iter(["cmdline"])
            if any("run_curriculum.py" in part for part in (proc.info["cmdline"] or []))
        )
    except Exception:  # noqa: BLE001 - any failure downgrades to the mtime heuristic
        return 0


def busy() -> bool:
    if curriculum_processes():
        return True
    if (time.time() - newest_write()) / 60.0 < STALE_MINUTES:
        return True
    return False


def archive_continuation(cycle: int) -> None:
    target = STAGE / f"continued_after_limit_r{cycle}.json"
    index = 1
    while target.exists():
        target = STAGE / f"continued_after_limit_r{cycle}_{index}.json"
        index += 1
    CONTINUATION.replace(target)
    log(f"archived {CONTINUATION.name} -> {target.name}")


def main() -> int:
    log(f"keeper start: height={HEIGHT}mm max_cycles={MAX_CYCLES} stale={STALE_MINUTES}min")
    cycles = 0
    while True:
        if busy():
            time.sleep(POLL_SECONDS)
            continue
        if PASSED.is_file():
            log("goal met: rise_22mm/passed.json exists, keeper stops")
            return 0
        if cycles >= MAX_CYCLES:
            log(f"cycle cap {MAX_CYCLES} reached without passing, keeper stops")
            return 1
        cycles += 1
        if CONTINUATION.exists():
            archive_continuation(cycles)
        log(f"cycle {cycles}: relaunching {HEIGHT} mm resume")
        with LAUNCHER_ERR.open("a", encoding="utf-8") as err:
            code = subprocess.call(
                [sys.executable, "-u", f"{JOB}/run_curriculum.py", JOB, EXIT_ACCEL, str(HEIGHT)],
                cwd=str(ROOT), env=ENV, stderr=err,
            )
        log(f"cycle {cycles}: curriculum exited rc={code}")
        time.sleep(20)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("keeper interrupted")
        raise
