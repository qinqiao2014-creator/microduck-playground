"""One-shot status probe for the v6 stair-migration chain.

Cheap: only reads log tails + the progress json, never touches the GPU.
Writes runs/v6_status.json and prints a compact human report.

  python runs/watch_v6.py           # report
  python runs/watch_v6.py --json    # machine-readable only
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
PROGRESS = RUNS / "v6_stages_progress.json"
STATUS = RUNS / "v6_status.json"
CHAIN_LOG = RUNS / "v6_chain.log"

STAGES = [
    ("stair_s1", 1, 4, 700),
    ("stair_s2", 1, 8, 700),
    ("stair_s3", 2, 12, 800),
    ("stair_s4", 4, 16, 800),
    ("stair_s5", 6, 20, 900),
    ("stair_s6", 12, 24, 1200),
]

NUM = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"


def last_match(pat: str, text: str) -> float | None:
    hits = re.findall(pat, text)
    if not hits:
        return None
    v = hits[-1]
    return float(v if isinstance(v, str) else v[0])


def tail(path: Path, max_bytes: int = 400_000) -> str:
    if not path.exists():
        return ""
    size = path.stat().st_size
    with path.open("rb") as fh:
        if size > max_bytes:
            fh.seek(-max_bytes, 2)
            fh.readline()  # drop partial line
        return fh.read().decode("utf-8", "replace")


def head(path: Path, max_bytes: int = 8000) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as fh:
        return fh.read(max_bytes).decode("utf-8", "replace")


def stage_state(tag: str, planned: int = 0) -> dict:
    log = RUNS / f"train_v6_{tag}.log"
    t = tail(log)
    st: dict = {"tag": tag, "log": str(log), "exists": log.exists()}
    if not t:
        return st

    st["log_age_s"] = round(time.time() - log.stat().st_mtime, 1)

    # Resume offset: iteration counter continues from the loaded checkpoint, so the
    # raw "X/Y" progress is useless on its own (X starts at ~6800).
    off = re.search(r"--resume-ckpt\s+model_(\d+)\.pt", head(log))
    st["resume_offset"] = int(off.group(1)) if off else 0

    m = re.findall(r"Learning iteration\s+(\d+)/(\d+)", t)
    if m:
        st["iter"], st["iter_total"] = int(m[-1][0]), int(m[-1][1])
        if "resume_offset" not in st or not st["resume_offset"]:
            # fallback: total = offset + planned
            st["resume_offset"] = max(0, st["iter_total"] - planned)
        new = max(0, st["iter"] - st["resume_offset"])
        st["new_iters"] = new
        st["iter_frac"] = round(new / max(1, planned), 4)
        # Own ETA: use the run's OWN "Time elapsed" field. Do NOT use the file's
        # ctime -- on NTFS truncating a log keeps the old creation time, so a
        # restarted stage inherits hours of phantom elapsed time.
        el = re.findall(r"Time elapsed:\s*(\d+):(\d+):(\d+)", t)
        elapsed = (int(el[-1][0]) * 3600 + int(el[-1][1]) * 60 + int(el[-1][2])) if el else 0
        if new >= 5 and elapsed > 30:
            rate = elapsed / new
            st["s_per_iter_real"] = round(rate, 2)
            st["eta_real_s"] = int((planned - new) * rate)

    for key, pat in [
        ("mean_reward", r"Mean reward:\s*" + NUM),
        ("iter_time_s", r"Iteration time:\s*" + NUM),
        ("eta_s", r"ETA:\s*(\d+):(\d+)"),
        ("reached_top", r"Episode_Termination/reached_top:\s*" + NUM),
        ("fell_over", r"Episode_Termination/fell_over:\s*" + NUM),
        ("time_out", r"Episode_Termination/time_out:\s*" + NUM),
        ("fell_void", r"Episode_Termination/fell_into_void:\s*" + NUM),
        ("head_err", r"head_pose_tracking:\s*" + NUM),
        ("height_prog", r"Episode_Reward/height_progress:\s*" + NUM),
        ("vel_err_xy", r"Metrics/twist/error_vel_xy:\s*" + NUM),
        ("air_time", r"Metrics/air_time_mean:\s*" + NUM),
        ("slip", r"Metrics/slip_velocity_mean:\s*" + NUM),
    ]:
        if key == "eta_s":
            mm = re.findall(pat, t)
            if mm:
                st[key] = int(mm[-1][0]) * 60 + int(mm[-1][1])
            continue
        v = last_match(pat, t)
        if v is not None:
            st[key] = v

    # Termination numbers are *counts of envs per reset event*, not percentages
    # (mjlab logs torch.count_nonzero on 4096 envs). Convert to a share.
    blocks = re.split(r"Learning iteration\s+\d+/\d+", t)[-21:]
    shares, falls, counts = [], [], []
    for b in blocks:
        c = {}
        for key in ("reached_top", "fell_over", "time_out", "fell_into_void"):
            m = re.findall(rf"Episode_Termination/{key}:\s*([-\d.]+)", b)
            c[key] = float(m[-1]) if m else 0.0
        tot = sum(c.values())
        if tot > 0:
            shares.append(c["reached_top"] / tot)
            falls.append(c["fell_over"] / tot)
            counts.append(tot)
    if shares:
        st["top_share_pct"] = round(100 * sum(shares) / len(shares), 1)
        st["fall_share_pct"] = round(100 * sum(falls) / len(falls), 1)
        st["episodes_per_reset"] = round(sum(counts) / len(counts), 1)

    if re.search(r"Traceback|CUDA error|out of memory", t):
        st["error_hint"] = True
    return st


def chain_state() -> dict:
    out: dict = {"stages": [], "done": [], "failed": None}
    if not CHAIN_LOG.exists():
        return out
    txt = CHAIN_LOG.read_text(encoding="utf-8", errors="replace")
    out["current"] = None
    for line in txt.splitlines():
        m = re.search(r"=== (\w+) k=(\d+) riser=(\d+)mm iters=(\d+)", line)
        if m:
            out["current"] = m.group(1)
        if "FAILED" in line:
            out["failed"] = line.strip()
        if "ALL STAGES COMPLETE" in line:
            out["complete"] = True
    if PROGRESS.exists():
        try:
            p = json.loads(PROGRESS.read_text(encoding="utf-8"))
            out["done"] = p.get("done", [])
            out["failed"] = out["failed"] or p.get("failed")
        except Exception:
            pass
    return out


def build_snapshot() -> dict:
    ch = chain_state()
    done_tags = {d["stage"] for d in ch.get("done", [])}
    current = ch.get("current")
    order = [s[0] for s in STAGES]
    cur_idx = order.index(current) if current in order else len(order)
    report = []
    for tag, k, riser, iters in STAGES:
        st = stage_state(tag, iters)
        st.update({"k": k, "riser_mm": riser, "planned_iters": iters})
        # A "done" entry that belongs to a stage AFTER the chain's current one is a
        # leftover from an earlier aborted chain -- that weight never passed the gate
        # in this pass, so do not dress it up as finished.
        stale_done = tag in done_tags and order.index(tag) > cur_idx
        # Only the stage the chain is actually on can be "running". A log left by a
        # killed run must not masquerade as live progress.
        is_current = tag == ch.get("current")
        if stale_done:
            st["status"] = "redo"
        elif is_current and st.get("new_iters") is None and st["exists"]:
            st["status"] = "starting"
        elif is_current and st.get("new_iters") is not None:
            if st["new_iters"] >= st["planned_iters"]:
                st["status"] = "finishing"
            elif st.get("log_age_s", 9999) < 180:
                st["status"] = "running"
            else:
                st["status"] = "stalled?"
        elif tag in done_tags:
            st["status"] = "done"
        elif ch.get("failed") and str(ch["failed"]).endswith(tag):
            st["status"] = "failed"
        elif st["exists"] and st.get("iter"):
            st["status"] = "old-run"
        else:
            st["status"] = "pending"
        report.append(st)

    snapshot = {
        "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "chain_complete": ch.get("complete", False),
        "chain_failed": ch.get("failed"),
        "current_stage": current,
        "stages": report,
    }
    STATUS.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    return snapshot


def main() -> int:
    snapshot = build_snapshot()
    ch = {"failed": snapshot["chain_failed"]}
    current = snapshot["current_stage"]
    report = snapshot["stages"]

    if "--json" in sys.argv:
        print(json.dumps(snapshot, indent=2, ensure_ascii=False))
        return 0

    print(f"[{snapshot['checked_at']}] chain={current or '-'} failed={ch.get('failed') or '-'}")
    print(f"{'stage':10s} {'st':9s} {'new/plan':>12s} {'prog':>6s} {'rew':>7s} {'登顶%':>6s} "
          f"{'摔倒%':>6s} {'s/it':>5s} {'ETA':>7s} {'age':>6s}")
    for st in report:
        it = f"{st.get('new_iters','-')}/{st.get('planned_iters','-')}"
        prog = f"{st.get('iter_frac',0)*100:.0f}%" if st.get("iter_frac") is not None else "-"
        rew = f"{st['mean_reward']:.1f}" if st.get("mean_reward") is not None else "-"
        top = f"{st['top_share_pct']:.1f}" if st.get("top_share_pct") is not None else "-"
        fell = f"{st['fall_share_pct']:.1f}" if st.get("fall_share_pct") is not None else "-"
        it_s = f"{st['s_per_iter_real']:.2f}" if st.get("s_per_iter_real") is not None else "-"
        eta = f"{st['eta_real_s']//60}m{st['eta_real_s']%60:02d}s" if st.get("eta_real_s") is not None else "-"
        age = f"{st['log_age_s']:.0f}s" if st.get("log_age_s") is not None else "-"
        print(f"{st['tag']:10s} {st['status']:9s} {it:>12s} {prog:>6s} {rew:>7s} {top:>6s} "
              f"{fell:>6s} {it_s:>5s} {eta:>7s} {age:>6s}")
        if st.get("error_hint"):
            print(f"  !! {st['tag']}: log 里出现 Traceback/CUDA error/OOM")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
