"""Success gate: measure a checkpoint's real step-clearing rate before migrating.

Runs `s1_probe.py` in a subprocess (so the GPU world is fully released
afterwards) and returns the parsed summary.  A stage only counts as "stable"
when cross_rate >= PASS_RATE over at least MIN_EPISODES finished episodes.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")

PASS_RATE = 0.90
MIN_EPISODES = 150


def gate_probe(ckpt: str | Path, n_steps: int, riser: float,
               envs: int = 16, episodes: int = 12, vx: float = 0.15) -> dict:
    out = HERE / f"probe_gate_{Path(ckpt).stem}_{n_steps}s_{int(riser*1000)}mm.json"
    cmd = [
        PY, str(HERE / "s1_probe.py"),
        "--checkpoint", str(ckpt),
        "--n-steps", str(n_steps),
        "--riser", str(riser),
        "--vx", str(vx),
        "--envs", str(envs),
        "--episodes", str(episodes),
        "--out", str(out),
    ]
    print("[gate] " + " ".join(cmd[1:]), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        return {"ok": False, "error": "probe failed", "stderr": proc.stderr[-2000:],
                "returncode": proc.returncode}
    try:
        data = json.loads(out.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": f"cannot read probe json: {exc}"}

    rate = float(data.get("cross_rate", 0.0))
    n = int(data.get("episodes_measured", 0))
    passed = rate >= PASS_RATE and n >= MIN_EPISODES
    return {
        "ok": True,
        "passed": passed,
        "cross_rate": rate,
        "episodes": n,
        "crossed": data.get("crossed"),
        "fell": data.get("fell"),
        "stall": data.get("stall"),
        "median_seconds": data.get("crossed_seconds_median"),
        "median_lip_seconds": data.get("crossed_lip_seconds_median"),
        "checkpoint": str(ckpt),
        "n_steps": n_steps,
        "riser_mm": riser * 1000,
        "pass_rate_required": PASS_RATE,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-steps", type=int, required=True)
    ap.add_argument("--riser", type=float, required=True)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--episodes", type=int, default=12)
    a = ap.parse_args()
    res = gate_probe(a.checkpoint, a.n_steps, a.riser, a.envs, a.episodes)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    sys.exit(0 if res.get("passed") else 1)
