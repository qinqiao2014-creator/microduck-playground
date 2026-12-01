"""Keep the stair curriculum climbing 12 -> 40 mm, retrying any height that plateaus.

This is an outer keeper only: it never touches a training parameter, a threshold
or a checkpoint.  It watches the curriculum job and, whenever the script's own
screening-plateau brake fires (`rise_XXmm/limit.json` with reason
`screening_plateau`, after which `run_curriculum.py` exits), it:

  1. archives that stage's `continued_after_limit.json` marker if present
     (rename only -- never delete),
  2. relaunches the exact same command with the stage height as
     `RESUME_LIMIT_MM`, which buys that height another 8 blocks and resets
     `blocks_without_gain` to 0.

Heights that already passed are skipped by the curriculum itself, and passing a
height automatically advances to the next one (12, 14, ... 40 mm).  The keeper
only exists to handle the plateau case, which otherwise ends the whole run.

Stops when every height has a `passed.json`, when a per-height retry cap is hit,
or when the curriculum stops for a reason that is not a screening plateau
(e.g. `no_legal_ray_handoff`).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r"D:\code\microduck-playground")
JOB = "logs/rsl_rl/own_stair/transfer12/ray_80_height_curriculum_20261109"
EXIT_ACCEL = ".18"
HEIGHTS = tuple(range(12, 61, 2))   # keep in sync with run_curriculum.MAX_SENSOR_RISE_MM
PER_HEIGHT_CYCLES = 8               # eight long runs per height; the 8th miss stops the keeper.
                                    # One "long run" = the script's own 8-block block + forced audit.
STALE_MINUTES = 8.0                 # no write for this long == the curriculum is not running.
POLL_SECONDS = 60

RUN = ROOT / JOB
LOG = RUN / "keeper_auto.log"
NOTICE = RUN / "ATTENTION_NEEDED.md"
COUNT_FILE = RUN / "keeper_auto_cycles.json"
LAUNCHER_ERR = RUN / "launcher_auto_keep.err"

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


def write_notice(headline: str, body: list[str]) -> None:
    """One authoritative hand-off note for the human. Overwritten each time, never deleted."""
    lines = [
        "# MicroDuck 长训：需要你处理",
        "",
        f"- 时间：{datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- 结论：{headline}",
        "",
        "## 明细",
        "",
        *[f"- {item}" for item in body],
        "",
        "## 已通过的高度",
        "",
    ]
    done = [height for height in HEIGHTS if passed(height)]
    lines.append(f"{done}" if done else "（无）")
    lines += [
        "",
        "## 文件位置",
        "",
        f"- 作业目录：`{RUN}`",
        f"- 看护日志：`{LOG}`",
        f"- 各档成绩：`rise_XXmm/block_YYY.json`（筛选）与 `block_YYY_audit.json`（独立验收）",
        "",
        "看护进程已停止。模型、日志、检查点一个都没有删。",
        "",
    ]
    NOTICE.write_text("\n".join(lines), encoding="utf-8")
    log(f"notice written: {NOTICE}")


def load_cycles() -> dict[int, int]:
    """Retry counters survive a keeper restart, otherwise the five-run cap could reset."""
    try:
        raw = json.loads(COUNT_FILE.read_text(encoding="utf-8"))
        return {int(key): int(value) for key, value in raw.items()}
    except (OSError, ValueError):
        return {}


def save_cycles(cycles: dict[int, int]) -> None:
    COUNT_FILE.write_text(
        json.dumps({str(key): value for key, value in sorted(cycles.items())}, indent=2),
        encoding="utf-8",
    )


def scores_of(height: int) -> tuple[list[int] | None, list[int] | None]:
    """Best screening scores and the forced final-audit scores for one height."""
    stage = stage_dir(height)
    best = None
    journal = stage / "journal.json"
    try:
        state = json.loads(journal.read_text(encoding="utf-8"))
        best = [row["walked_on_platform"] for row in state["best"]["metrics"]]
    except (OSError, ValueError, KeyError):
        pass
    audit = None
    try:
        record = json.loads((stage / "limit.json").read_text(encoding="utf-8"))
        audit = record.get("final_audit")
    except (OSError, ValueError):
        pass
    return best, audit


def newest_write() -> float:
    newest = 0.0
    for path in RUN.rglob("*"):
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


def stage_dir(height: int) -> Path:
    return RUN / f"rise_{height}mm"


def passed(height: int) -> bool:
    return (stage_dir(height) / "passed.json").is_file()


def current_phase() -> str | None:
    """`status.json` phase of the last thing the curriculum did (completed/limit/...)."""
    try:
        return json.loads((RUN / "status.json").read_text(encoding="utf-8")).get("phase")
    except (OSError, ValueError):
        return None


def plateau_reason(height: int) -> str | None:
    """Return the recorded reason for a stopped stage, or None if it did not stop."""
    limit = stage_dir(height) / "limit.json"
    if not limit.is_file():
        return None
    try:
        return json.loads(limit.read_text(encoding="utf-8")).get("reason")
    except (OSError, ValueError):
        return "unreadable"


def archive_continuation(height: int, cycle: int) -> str | None:
    """Move the resume latch aside so the next relaunch is accepted. Rename only."""
    stage = stage_dir(height)
    continuation = stage / "continued_after_limit.json"
    if not continuation.exists():
        return None
    target = stage / f"continued_after_limit_c{cycle}.json"
    index = 1
    while target.exists():
        target = stage / f"continued_after_limit_c{cycle}_{index}.json"
        index += 1
    continuation.replace(target)
    return target.name


def relaunch(height: int) -> int:
    log(f"cycling {height} mm: relaunching with RESUME_LIMIT_MM={height} (+8 blocks)")
    with LAUNCHER_ERR.open("a", encoding="utf-8") as err:
        return subprocess.call(
            [sys.executable, "-u", f"{JOB}/run_curriculum.py", JOB, EXIT_ACCEL, str(height)],
            cwd=str(ROOT), env=ENV, stderr=err,
        )


def relaunch_plain() -> int:
    """No RESUME argument: the script skips every passed height and opens the next one."""
    with LAUNCHER_ERR.open("a", encoding="utf-8") as err:
        return subprocess.call(
            [sys.executable, "-u", f"{JOB}/run_curriculum.py", JOB, EXIT_ACCEL],
            cwd=str(ROOT), env=ENV, stderr=err,
        )


def main() -> int:
    cycles = load_cycles()
    log(f"keeper start: heights={HEIGHTS[0]}..{HEIGHTS[-1]}mm "
        f"per_height_cycles={PER_HEIGHT_CYCLES} stale={STALE_MINUTES}min prior={cycles}")
    while True:
        if busy():
            time.sleep(POLL_SECONDS)
            continue

        done = [height for height in HEIGHTS if passed(height)]
        if len(done) == len(HEIGHTS):
            log(f"curriculum complete: all {len(HEIGHTS)} heights passed; keeper stops")
            write_notice(
                f"全部 {len(HEIGHTS)} 档（{HEIGHTS[0]}–{HEIGHTS[-1]} mm）都已通过独立验收",
                ["看护正常退出，不需要任何操作。"],
            )
            return 0

        stopped = [(height, plateau_reason(height)) for height in HEIGHTS if not passed(height)]
        stopped = [(height, reason) for height, reason in stopped if reason is not None]

        if not stopped:
            phase = current_phase()
            unpassed = [height for height in HEIGHTS if not passed(height)]
            if phase == "completed" and unpassed:
                height = min(unpassed)
                used = cycles.get(height, 0)
                if used >= PER_HEIGHT_CYCLES:
                    log(f"{height} mm hit the retry cap ({PER_HEIGHT_CYCLES}) while extending the ceiling")
                    write_notice(
                        f"{height} mm 连续 {PER_HEIGHT_CYCLES} 次都没能起步，已停止，请人工决定",
                        [
                            f"高度：{height} mm（门槛 410/512 = 80.1%）",
                            f"已通过高度：{done}",
                            "课程在同高度反复无法产出合法的 handoff，通常说明这一高度超出身体能力。",
                        ],
                    )
                    return 1
                cycles[height] = used + 1
                save_cycles(cycles)
                log(f"{height} mm: curriculum finished its ceiling; opening {height} mm "
                    f"(attempt {cycles[height]}/{PER_HEIGHT_CYCLES})")
                code = relaunch_plain()
                log(f"{height} mm: curriculum exited rc={code} at {datetime.now():%H:%M:%S}")
                time.sleep(20)
                continue
            failure = RUN / "failure.json"
            detail = failure.read_text(encoding="utf-8")[:400] if failure.is_file() else "no limit.json"
            log(f"stopped without a screening plateau (passed={done}, phase={phase}); "
                f"keeper stops. detail={detail}")
            write_notice(
                f"课程停下了，但不是「8 段没刷新」（phase={phase}），看护没有重试",
                [f"已通过高度：{done}", f"程序输出：{detail}"],
            )
            return 1

        height, reason = min(stopped)
        if reason != "screening_plateau":
            log(f"{height} mm stopped with reason={reason!r}; retry would not help, keeper stops")
            write_notice(
                f"{height} mm 停下的原因不是成绩停滞（reason={reason}），重训也解决不了，看护没有重试",
                [f"已通过高度：{done}", f"原因：{reason}"],
            )
            return 1

        used = cycles.get(height, 0)
        if used >= PER_HEIGHT_CYCLES:
            best, audit = scores_of(height)
            log(f"{height} mm hit the retry cap ({PER_HEIGHT_CYCLES}); keeper stops, "
                f"best verified height stays {max(done) if done else None} mm")
            write_notice(
                f"{height} mm 连续 {PER_HEIGHT_CYCLES} 次长训都没能通过 80%，已停止，请人工决定",
                [
                    f"高度：{height} mm，门槛 410/512 = 80.1%，两个新种子都要过",
                    f"每次长训 = 8 段 × 240 迭代，每次约 2.8 小时",
                    f"最好筛选成绩：{best}",
                    f"最后一次强制验收：{audit}",
                    f"已通过高度：{done}",
                    "模型、检查点、日志全部保留，随时可以人工续跑或换方案。",
                ],
            )
            return 1

        cycles[height] = used + 1
        save_cycles(cycles)
        archived = archive_continuation(height, cycles[height])
        if archived:
            log(f"{height} mm: archived resume latch -> {archived}")
        log(f"{height} mm: cycle {cycles[height]}/{PER_HEIGHT_CYCLES} after plateau "
            f"(passed so far={done})")
        code = relaunch(height)
        log(f"{height} mm: curriculum exited rc={code} at {datetime.now():%H:%M:%S}")
        time.sleep(20)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("keeper interrupted")
        raise
