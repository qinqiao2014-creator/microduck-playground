"""Keep the 60 mm long run alive: restart it whenever the trainer exits unexpectedly.

The run is configured to never stop on its own.  This watcher only handles the case
where the python process dies (OOM, driver reset, reboot).  It restarts from
journal.json, which stores the current chain/best pair, so no progress is lost.

Stop conditions (the watcher then exits and stops relaunching):
  * rise_60mm/passed.json exists  -> 60 mm accepted, nothing left to train
  * the sentinel file STOP_LONG60 exists at the repo root -> user asked to stop
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import psutil

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "logs/rsl_rl/own_stair/transfer12/ray_60mm_longrun_20261111"
RISE = ROOT / "rise_60mm"
PASSED = RISE / "passed.json"
STOP = REPO / "STOP_LONG60"
LAUNCHER = REPO / "runs" / "start_long60.cmd"
LOG = ROOT / "watch_long60.log"
POLL = 90


def say(message: str) -> None:
    line = time.strftime("[%m-%d %H:%M:%S] ") + message
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def trainer_alive() -> bool:
    for proc in psutil.process_iter(["cmdline"]):
        try:
            cmdline = " ".join(proc.info["cmdline"] or ())
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if "run_curriculum60_longrun" in cmdline:
            return True
    return False


def progress() -> str:
    journal = RISE / "journal.json"
    if not journal.exists():
        return "no journal yet"
    try:
        state = json.loads(journal.read_text(encoding="utf-8"))
    except Exception:
        return "journal unreadable"
    best = [row["walked_on_platform"] for row in state["best"]["metrics"]]
    return (f"block={state.get('block')} best={best} "
            f"since_best={state.get('blocks_without_gain')}")


def main() -> int:
    say("watcher up")
    while True:
        if PASSED.exists():
            say("60 mm passed - watcher exits")
            return 0
        if STOP.exists():
            say("STOP_LONG60 found - watcher exits")
            return 0
        if trainer_alive():
            time.sleep(POLL)
            continue
        say(f"trainer not running ({progress()}) - relaunching")
        subprocess.Popen(["cmd.exe", "/c", str(LAUNCHER)], cwd=str(REPO),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(POLL)


if __name__ == "__main__":
    sys.exit(main())
