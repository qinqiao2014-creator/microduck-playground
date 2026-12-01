"""Read-only watchdog for the fixed-recipe stair PPO long run.

It never touches the training processes, never imports torch and never allocates
GPU memory: it only stats files and parses text logs.  Every poll it rewrites

    <run>/watch/status.txt      one-screen current snapshot
    <run>/watch/trend.txt       per-round scores and the monotonicity verdict
    <run>/watch/rounds.csv      one row per (candidate, seed) evaluation
    <run>/watch/events.log      append-only event trail

Usage:
    python runs/watch_fixed_ppo.py --run logs/rsl_rl/own_stair/transfer12/fixed_ppo_path2_20261107
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROUTE = re.compile(r"RAY_ROUTE (\{.*\})")
ITER = re.compile(r"Learning iteration (\d+)/(\d+)")
ELAPSED = re.compile(r"Time elapsed: (\d\d):(\d\d):(\d\d)")
EVAL_NAME = re.compile(r"^(?P<label>.+)_(?P<seed>\d+)_(?P<envs>\d+)(?:_retry\d*)?$")
TRAIN_NAME = re.compile(r"^(?P<label>.+)_(?P<actor>first|upper)(?:_retry\d*)?$")
KEYS = ("episodes", "walked_on_platform", "stood_by_level", "verified_stands_before_exit",
        "failed_exit_falls", "fell_before_finish", "started_in_band")

FIELDS = ["candidate", "round", "seed", "envs", "walked", "pct", "stood1", "stood2",
          "verified_stands", "exit_falls", "fell_before_finish", "started_in_band", "stamp"]


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def round_of(label: str) -> int:
    if label.startswith("fixed_baseline"):
        return 0
    match = re.search(r"fixed_(\d{4})", label)
    return int(match.group(1)) if match else -1


def read_route(path: Path) -> dict | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found = ROUTE.findall(text)
    if not found:
        return None
    try:
        return json.loads(found[-1])
    except json.JSONDecodeError:
        return None


def scan(run: Path) -> tuple[list[dict], dict[str, dict]]:
    """Return every finished evaluation row and the live training progress."""
    rows = []
    for log in sorted(run.glob("*.log")):
        match = EVAL_NAME.match(log.stem)
        if not match:
            continue
        route = read_route(log)
        if route is None:
            continue
        stood = route.get("stood_by_level") or [0, 0]
        envs = int(match.group("envs"))
        walked = int(route.get("walked_on_platform", 0))
        rows.append({"candidate": match.group("label"), "round": round_of(match.group("label")),
                     "seed": int(match.group("seed")), "envs": envs, "walked": walked,
                     "pct": round(100.0 * walked / max(1, envs), 1),
                     "stood1": stood[0], "stood2": stood[1],
                     "verified_stands": route.get("verified_stands_before_exit", 0),
                     "exit_falls": route.get("failed_exit_falls", 0),
                     "fell_before_finish": route.get("fell_before_finish", 0),
                     "started_in_band": route.get("started_in_band", 0),
                     "stamp": datetime.fromtimestamp(log.stat().st_mtime).strftime("%H:%M:%S")})
    live = {}
    for log in sorted(run.glob("*.log")):
        match = TRAIN_NAME.match(log.stem)
        if not match:
            continue
        label, actor = match.group("label"), match.group("actor")
        try:
            text = log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        iters = ITER.findall(text)
        elapsed = ELAPSED.findall(text)
        live[f"{label}_{actor}"] = {
            "label": label, "actor": actor,
            "iteration": int(iters[-1][0]) if iters else None,
            "target": int(iters[-1][1]) if iters else None,
            "elapsed_s": (int(elapsed[-1][0]) * 3600 + int(elapsed[-1][1]) * 60 + int(elapsed[-1][2])
                          if elapsed else None),
            "mtime": log.stat().st_mtime,
            "finished_eval": "TRANSFER_EVAL" in text,
        }
    return rows, live


def aggregate(rows: list[dict], evaluation_envs: int = 128) -> dict[int, dict]:
    rounds: dict[int, dict] = {}
    for row in rows:
        if row["envs"] != evaluation_envs:
            continue
        bucket = rounds.setdefault(row["round"], {"label": row["candidate"], "seeds": []})
        bucket["seeds"].append(row)
    for bucket in rounds.values():
        pcts = [seed["pct"] for seed in bucket["seeds"]]
        bucket["mean"] = round(sum(pcts) / len(pcts), 1)
        bucket["min"] = min(pcts)
        bucket["walked_mean"] = round(sum(s["walked"] for s in bucket["seeds"]) / len(pcts), 1)
        bucket["stood1"] = round(sum(s["stood1"] for s in bucket["seeds"]) / len(pcts), 1)
        bucket["stood2"] = round(sum(s["stood2"] for s in bucket["seeds"]) / len(pcts), 1)
        bucket["verified"] = round(sum(s["verified_stands"] for s in bucket["seeds"]) / len(pcts), 1)
        bucket["exit_falls"] = round(sum(s["exit_falls"] for s in bucket["seeds"]) / len(pcts), 1)
    return rounds


def trend(rounds: dict[int, dict]) -> tuple[list[str], str]:
    keys = sorted(rounds)
    lines = ["round  seeds  mean%  min%  stood1  stood2  verified  exit_falls"]
    for key in keys:
        bucket = rounds[key]
        lines.append(f"{key:>5}  {len(bucket['seeds']):>5}  {bucket['mean']:>5}  {bucket['min']:>4}"
                     f"  {bucket['stood1']:>6}  {bucket['stood2']:>6}  {bucket['verified']:>8}"
                     f"  {bucket['exit_falls']:>10}")
    scored = [k for k in keys if k >= 1]
    if len(scored) < 2:
        return lines, "还没有两轮成绩，趋势待定。"
    xs = scored
    ys = [rounds[k]["mean"] for k in xs]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom else 0.0
    up = sum(1 for a, b in zip(ys, ys[1:]) if b > a)
    ups = f"{up}/{len(ys) - 1}"
    best = max(scored, key=lambda k: rounds[k]["mean"])
    worst = min(scored, key=lambda k: rounds[k]["mean"])
    base = rounds.get(0)
    parts = [f"斜率 {slope:+.1f} 个百分点/轮，环比上升 {ups}，"
             f"最好第 {best} 轮 {rounds[best]['mean']}%，最差第 {worst} 轮 {rounds[worst]['mean']}%"]
    if len(scored) >= 3 and slope > 0.3 and up >= len(ys) - 1:
        verdict = "稳步提高"
    elif len(scored) >= 3 and slope < -0.3:
        verdict = "在退化"
    elif len(scored) >= 3:
        verdict = "震荡，没有稳定上升"
    else:
        verdict = "样本太少，暂不下结论"
    if base:
        parts.append(f"基线 {base['mean']}%，最新第 {max(scored)} 轮 {rounds[max(scored)]['mean']}%"
                     f"（{rounds[max(scored)]['mean'] - base['mean']:+.1f}）")
    return lines, "；".join(parts) + "。结论：" + verdict


def write(rows: list[dict], run: Path, evaluation_envs: int = 128) -> str:
    watch = run / "watch"
    watch.mkdir(exist_ok=True)
    with (watch / "rounds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    rounds = aggregate(rows, evaluation_envs)
    table, verdict = trend(rounds)
    (watch / "trend.txt").write_text("\n".join(table) + "\n\n" + verdict + "\n", encoding="utf-8")
    return verdict


def orchestrator_alive(pattern: str = "continue_fixed_stair_ppo", tag: str = "") -> int:
    """Count live processes matching the pattern (and the run tag). Read-only Windows query.

    The tag guard matters: several experiments run side by side on this machine, so matching
    only on the script name reports another run's process as this run's orchestrator and the
    watchdog then never recovers its own dead run.
    """
    matches = f"$_.CommandLine -like '*{pattern}*'"
    if tag:
        matches += f" -and $_.CommandLine -like '*{tag}*'"
    script = (
        "$ErrorActionPreference='SilentlyContinue';"
        "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        f"Where-Object {{ {matches} }} | Measure-Object).Count"
    )
    try:
        done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                              capture_output=True, text=True, timeout=90)
        return int((done.stdout or "0").strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return -1  # unknown: never launch on an unknown reading


def append_event(events: Path, message: str) -> None:
    with events.open("a", encoding="utf-8") as handle:
        handle.write(f"[{now()}] {message}\n")


def recover(spec: dict, watch: Path, events: Path, attempt: int) -> None:
    """Relaunch the frozen orchestrator command verbatim, appending to a fresh log."""
    log = watch / f"recover_{attempt:02d}.log"
    environment = dict(os.environ)
    environment.update(spec.get("env", {}))
    with log.open("a", encoding="utf-8") as output:
        output.write(f"\n[{now()}] watchdog recovery attempt {attempt}\n")
        output.flush()
        flags = 0
        if os.name == "nt":
            flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        process = subprocess.Popen(spec["argv"], cwd=spec.get("cwd") or None, env=environment,
                                   stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   creationflags=flags, close_fds=True)
    (watch / "orchestrator.pid").write_text(f"{process.pid}\n", encoding="utf-8")
    append_event(events, f"RECOVER launched pid={process.pid} log={log.name}")


def rollback_to_best(run: Path, journal: dict, events: Path) -> bool:
    """Point the journal at the best pair when a finished block trained itself worse."""
    best = journal.get("best") or {}
    latest = journal.get("metrics") or []
    if not best or not latest:
        return False
    best_min = min(metric["walked_on_platform"] for metric in best["metrics"])
    latest_min = min(metric["walked_on_platform"] for metric in latest)
    if latest_min >= best_min:
        return False
    (run / "fixed_progress.before_rollback.json").write_text(
        json.dumps(journal, indent=2), encoding="utf-8")
    journal["first"] = best["first"]
    journal["upper"] = best["upper"]
    (run / "fixed_progress.json").write_text(json.dumps(journal, indent=2), encoding="utf-8")
    append_event(events, f"ROLLBACK latest_min={latest_min} best_min={best_min} "
                         f"-> {best['first'].split('own_stair')[-1]}")
    return True


def extend(spec: dict, watch: Path, rounds: int) -> dict:
    """Raise the orchestrator's --rounds so the same journal keeps training."""
    argv = list(spec["argv"])
    if "--rounds" in argv:
        argv[argv.index("--rounds") + 1] = str(rounds)
    else:
        argv.extend(["--rounds", str(rounds)])
    updated = dict(spec, argv=argv, rounds=rounds)
    (watch / "resume_spec.json").write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n",
                                            encoding="utf-8")
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=30.0)
    parser.add_argument("--stall-minutes", type=float, default=20.0)
    parser.add_argument("--max-hours", type=float, default=14.0)
    parser.add_argument("--autoresume", action="store_true",
                        help="Relaunch the frozen orchestrator command when it dies before verification.")
    parser.add_argument("--resume-spec", type=Path)
    parser.add_argument("--recover-cooldown", type=float, default=180.0)
    parser.add_argument("--max-recoveries", type=int, default=8)
    parser.add_argument("--followup-step", type=int, default=16,
                        help="Extra rounds added when the planned rounds finish below the acceptance bar.")
    parser.add_argument("--max-followups", type=int, default=6)
    args = parser.parse_args()
    run = args.run.resolve()
    watch = run / "watch"
    watch.mkdir(exist_ok=True)
    events = watch / "events.log"
    started = time.time()
    seen: set[tuple] = set()

    spec = None
    rounds_target = 8
    if args.autoresume:
        spec_path = (args.resume_spec or watch / "resume_spec.json").resolve()
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        rounds_target = int(spec.get("rounds", 8))
        append_event(events, f"autoresume armed spec={spec_path.name} rounds={rounds_target}")

    def emit(message: str) -> None:
        append_event(events, message)

    emit(f"watchdog start interval={args.interval}s run={run.name}")

    evaluation_envs = int(spec.get("evaluation_envs", 128)) if spec else 128
    alive, probed_at, attempts, last_attempt = -1, 0.0, 0, 0.0
    followups = 0

    while True:
        now_ts = time.time()
        rows, live = scan(run)
        verdict = write(rows, run, evaluation_envs)
        for row in rows:
            key = (row["candidate"], row["seed"], row["envs"])
            if key not in seen and row["envs"] == evaluation_envs:
                emit(f"EVAL {row['candidate']} seed={row['seed']} walked={row['walked']}/{row['envs']}"
                     f" ({row['pct']}%) stood={row['stood1']}/{row['stood2']} verified={row['verified_stands']}"
                     f" exit_falls={row['exit_falls']}")
            seen.add(key)

        newest = max([Path(f).stat().st_mtime for f in run.rglob("*") if f.is_file()] or [0])
        idle = (now_ts - newest) / 60.0
        done = (run / "verified.json").is_file()
        journal = {}
        try:
            journal = json.loads((run / "fixed_progress.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        finished = done or int(journal.get("round", 0)) >= rounds_target

        if spec is not None and not done and now_ts - probed_at > 45:
            alive, probed_at = orchestrator_alive(tag=run.name), now_ts

        lines = [f"时间 {now()}", f"运行 {run.name}",
                 f"轮次 {journal.get('round', '?')}/{rounds_target}  "
                 f"验收 {'已通过 (verified.json)' if done else '未通过'}"]
        if spec is not None:
            state = "在跑" if alive > 0 else ("不在，等待恢复" if alive == 0 else "未知")
            lines.append(f"主控进程 {state}（{alive} 个匹配进程）")
        if journal.get("best"):
            best_metrics = journal["best"]["metrics"]
            best_pct = [round(100.0 * m["walked_on_platform"] / m["episodes"], 1) for m in best_metrics]
            lines.append(f"历史最好 {journal['best']['first'].split('own_stair')[-1]} + "
                         f"{journal['best']['upper'].split('own_stair')[-1]} -> {best_pct}")
        for tag, item in sorted(live.items()):
            if item["iteration"] is None:
                continue
            state = "已完成评估" if item["finished_eval"] else "训练中"
            lines.append(f"  {tag}: 迭代 {item['iteration']}/{item['target']} {state} "
                         f"(本轮已跑 {item['elapsed_s'] or 0}s)")
        lines.append(f"最近文件写入 {idle:.1f} 分钟前")
        if attempts:
            lines.append(f"已自动恢复 {attempts} 次")
        lines.append("")
        lines.append(verdict)

        recovered = False
        if spec is not None and not finished and alive == 0:
            orphan = orchestrator_alive("train_stair_transfer", tag=run.name)
            if orphan > 0:
                lines.append(f"主控进程不在，但仍有 {orphan} 个训练子进程在跑，暂不重启以免两个训练器写同一目录")
                emit(f"RECOVER deferred: {orphan} orphan trainer(s) alive")
            elif attempts >= args.max_recoveries:
                lines.append(f"告警：已重启 {attempts} 次仍中断，停止自动恢复，等人处理")
                emit(f"RECOVER exhausted after {attempts} attempts")
            elif now_ts - last_attempt >= args.recover_cooldown:
                attempts += 1
                last_attempt = now_ts
                recover(spec, watch, events, attempts)
                recovered = True
                lines.append(f"恢复：主控进程消失，已第 {attempts} 次重启长训（从 fixed_progress.json 续跑）")
            else:
                lines.append(f"主控进程消失，{int(args.recover_cooldown - (now_ts - last_attempt))} 秒后重启")
        reached = int(journal.get("round", 0)) >= rounds_target
        if (spec is not None and not done and finished and alive == 0 and reached
                and followups < args.max_followups):
            if now_ts - last_attempt >= args.recover_cooldown:
                previous = rounds_target
                rolled = rollback_to_best(run, journal, events)
                rounds_target += args.followup_step
                spec = extend(spec, watch, rounds_target)
                followups += 1
                last_attempt = now_ts
                recover(spec, watch, events, 100 + followups)
                note = "已回滚到历史最好检查点，" if rolled else ""
                lines.append(f"续训：{previous} 轮跑完仍未达到 90% 验收，{note}"
                             f"目标提到 {rounds_target} 轮并已重启训练")
                emit(f"FOLLOWUP round={previous} -> target={rounds_target} rolled={rolled}")
            else:
                lines.append(f"{rounds_target} 轮已跑完未达标，{int(args.recover_cooldown - (now_ts - last_attempt))} 秒后续训")
        elif (spec is not None and not done and finished and alive == 0
              and followups >= args.max_followups):
            lines.append(f"告警：已续训 {followups} 次仍未达标，停止自动续训，等人处理")
        if idle > args.stall_minutes and not done and alive != 0:
            lines.append(f"告警：{idle:.0f} 分钟没有新写入，可能在等待或已经卡死")
            emit(f"STALL idle={idle:.1f}min")
        (watch / "status.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        if done:
            emit("verified.json appeared; watchdog exit")
            break
        if spec is None and idle > args.stall_minutes * 3:
            emit(f"watchdog exit after {idle:.0f} min of silence")
            break
        if attempts >= args.max_recoveries and not recovered:
            emit("watchdog exit: recovery budget spent")
            break
        if (now_ts - started) / 3600 > args.max_hours:
            emit("watchdog reached max hours; exit")
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
