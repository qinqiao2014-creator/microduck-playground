"""Heartbeat watchdog for the v6 stair chain. Meant to be run by Task Scheduler.

Every call:
  * refreshes runs/v6_status.json
  * appends one line to runs/v6_heartbeat.log
  * writes runs/v6_ALARM.txt (current alarm state, "OK" when healthy)

Alarm conditions:
  * chain reported a failed stage
  * the active stage's log has not grown for > STALL_S seconds
  * the log contains a traceback / CUDA OOM
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import watch_v6  # noqa: E402

HEARTBEAT = HERE / "v6_heartbeat.log"
ALARM = HERE / "v6_ALARM.txt"
STALL_S = 420


def main() -> int:
    snap = watch_v6.build_snapshot()
    active = [
        s for s in snap["stages"] if s["status"] in ("running", "finishing", "stalled?")
    ]
    cur = active[0] if active else None

    problems: list[str] = []
    if snap.get("chain_failed"):
        problems.append(f"chain FAILED: {snap['chain_failed']}")
    if cur is not None:
        age = cur.get("log_age_s")
        if age is not None and age > STALL_S and cur["status"] != "finishing":
            problems.append(f"{cur['tag']} 日志 {age/60:.0f} 分钟没增长（疑似卡死/进程被杀）")
        if cur.get("error_hint"):
            problems.append(f"{cur['tag']} 日志里出现 Traceback / CUDA error / OOM")

    if cur is None:
        if snap.get("chain_complete"):
            line = "DONE all stages complete"
        elif snap.get("chain_failed"):
            line = "FAILED"
        else:
            line = "IDLE no active stage"
    else:
        eta = cur.get("eta_real_s")
        eta_s = f"{eta//60}m{eta%60:02d}s" if eta is not None else "?"
        line = (
            f"{cur['tag']} {cur.get('new_iters','?')}/{cur.get('planned_iters','?')} "
            f"({cur.get('iter_frac',0)*100:.0f}%) rew={cur.get('mean_reward','?')} "
            f"top={cur.get('reached_top','?')}% eta={eta_s} age={cur.get('log_age_s','?')}s"
        )

    stamp = time.strftime("%H:%M:%S")
    with HEARTBEAT.open("a", encoding="utf-8") as fh:
        fh.write(f"{stamp} {line}{'  !! ' + '; '.join(problems) if problems else ''}\n")

    if problems:
        ALARM.write_text(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] ALARM\n" + "\n".join(problems) + "\n",
            encoding="utf-8",
        )
        print("ALARM: " + "; ".join(problems))
        return 1

    ALARM.write_text(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] OK\n{line}\n", encoding="utf-8"
    )
    print("OK: " + line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
