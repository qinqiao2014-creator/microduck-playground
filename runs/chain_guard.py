"""Gate keeper for the v6 chain: stop the migration unless the stage really passes.

Designed to be run from Task Scheduler while nobody is watching.

What it does, once per call:
  1. finds the newest checkpoint of the stage that just finished,
  2. measures its real step-clearing rate (192 episodes, `gate.py`),
  3. records the verdict in runs/v6_gate_<tag>.json,
  4. if the stage FAILED the 90% bar: kills the running chain and relaunches it
     so that stage is retrained (with its own retry loop) instead of advancing.

`--dry-run` computes and records the verdict but never kills or relaunches.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gate  # noqa: E402
import watch_v6  # noqa: E402

PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
CHAIN_TASK = "MicroDuckTrainV6"
# watch_v6 keeps the riser in millimetres for display; the envs want metres.
STAGES = {s[0]: {"n_steps": s[1], "riser": s[2] / 1000.0, "iters": s[3]}
          for s in watch_v6.STAGES}


def latest_ckpt(tag: str) -> Path | None:
    import re

    files = list((ROOT / "logs" / "rsl_rl" / "velocity_v4").glob(f"*_{tag}/model_*.pt"))
    if not files:
        return None

    def num(p: Path) -> int:
        m = re.search(r"model_(\d+)\.pt$", p.name)
        return int(m.group(1)) if m else -1

    return max(files, key=num)


def chain_pids() -> list[int]:
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "
          "'*run_v6_stages*' } | Select-Object -ExpandProperty ProcessId")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=60).stdout
        return [int(x) for x in out.split() if x.strip().isdigit()]
    except Exception:
        return []


def stop_chain() -> list[int]:
    pids = chain_pids()
    for pid in pids:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                       capture_output=True, text=True)
    subprocess.run(["schtasks", "/end", "/tn", CHAIN_TASK],
                   capture_output=True, text=True)
    return pids


def relaunch_chain(skip: list[str]) -> None:
    args = f"'D:\\code\\microduck-playground\\runs\\run_v6_stages.py' " + " ".join(skip)
    cmd = (
        f"$a = New-ScheduledTaskAction -Execute '{PY}' -Argument \"{args}\" "
        f"-WorkingDirectory 'D:\\code\\microduck-playground'; "
        f"Register-ScheduledTask -TaskName '{CHAIN_TASK}' -Action $a -Force | Out-Null; "
        f"Start-ScheduledTask -TaskName '{CHAIN_TASK}'"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                   capture_output=True, text=True, timeout=120)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch-stage", default="stair_s2")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    snap = watch_v6.build_snapshot()
    tag = args.watch_stage
    st = next((s for s in snap["stages"] if s["tag"] == tag), None)
    if st is None or st["status"] != "done":
        print(f"[guard] {tag} status={st['status'] if st else 'missing'} -- nothing to gate")
        return 0

    verdict_path = HERE / f"v6_gate_{tag}.json"
    if verdict_path.exists():
        print(f"[guard] verdict already recorded: {verdict_path.name}")
        return 0

    ckpt = latest_ckpt(tag)
    if ckpt is None:
        print(f"[guard] no checkpoint for {tag}")
        return 2

    res = gate.gate_probe(ckpt, STAGES[tag]["n_steps"], STAGES[tag]["riser"])
    res["checked_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    res["dry_run"] = args.dry_run
    verdict_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[guard] {tag} cross_rate={res.get('cross_rate')} passed={res.get('passed')}")

    if res.get("passed"):
        (HERE / "v6_ALARM.txt").write_text(
            f"[{res['checked_at']}] OK\n{tag} 门禁通过：过坎率 {res['cross_rate']*100:.1f}%"
            f"（{res['episodes']} 集）\n", encoding="utf-8")
        return 0

    msg = (f"{tag} 门禁未过：过坎率 {res.get('cross_rate', 0)*100:.1f}%"
           f" < {gate.PASS_RATE*100:.0f}%（{res.get('episodes')} 集，"
           f"摔 {res.get('fell')} / 卡 {res.get('stall')}）")
    if args.dry_run:
        print(f"[guard] DRY-RUN, would stop chain and retrain {tag}: {msg}")
        return 0

    pids = stop_chain()
    relaunch_chain(["stair_s1"])
    (HERE / "v6_ALARM.txt").write_text(
        f"[{res['checked_at']}] ALARM\n{msg}\n已停链（pids={pids}），"
        f"改为重训 {tag}\n", encoding="utf-8")
    print(f"[guard] stopped chain {pids}, relaunched to retrain {tag}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
