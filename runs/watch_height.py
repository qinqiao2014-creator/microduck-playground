"""Keep a height long run alive: restart it whenever the trainer exits unexpectedly.

The runner (`runs/run_curriculum_height.py`) is configured never to stop on its own;
this watcher only handles the case where the python process dies (OOM, driver reset,
reboot).  It restarts from `journal.json`, which holds the current chain/best pair, so
no progress is lost.

Stop conditions (the watcher then exits and stops relaunching):
  * rise_<height>mm/passed.json exists -> this height is accepted, nothing left to train
  * the sentinel file STOP_LONG<height> exists at the repo root -> user asked to stop

Usage:
    python runs/watch_height.py <height_mm> <root_dir> <launcher.cmd>
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import psutil

HEIGHT = int(sys.argv[1])
REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / sys.argv[2]
RISE = ROOT / f"rise_{HEIGHT}mm"
PASSED = RISE / "passed.json"
STOP = REPO / f"STOP_LONG{HEIGHT}"
LAUNCHER = REPO / sys.argv[3]
LOG = ROOT / f"watch_long{HEIGHT}.log"
MARKER = Path(sys.argv[3]).stem  # matched against live command lines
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
        if "run_curriculum_height" in cmdline:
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
    say(f"watcher up for {HEIGHT} mm ({MARKER})")
    while True:
        if PASSED.exists():
            say(f"{HEIGHT} mm passed - watcher exits")
            return 0
        if STOP.exists():
            say(f"{STOP.name} found - watcher exits")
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
