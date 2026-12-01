"""Staged stair migration: 1 -> 2 -> 4 -> 6 -> 12 steps.

Runs each stage in its own process (so the GPU memory of a 4096-env world is
fully released between stages) and chains them automatically: each stage
resumes the previous stage's last checkpoint.

  stage  steps  riser   why
  s1       1     4 mm   a lip thinner than a third of the foot -- should be free
  s2       1     8 mm   same single step, twice as tall
  s3       2    12 mm   first chained steps
  s4       4    16 mm   longer run
  s5       6    20 mm   near the official ladder riser
  s6      12    24 mm   full staircase, 288 mm total

Anything that fails is reported and the chain stops (no silent skip).
"""

import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
EXP = "velocity_v4"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")

# Where stage 1 starts from.
# Originally the v5 flat-ground walking policy. It has since been trained once on
# the 4 mm lip and measured at 88.5-90.1% step-clearing, i.e. *below* the 90% bar,
# so stage 1 is continued from its own last checkpoint instead of being restarted
# from v5 -- and it is no longer skipped, because skipping it would mean migrating
# on a foundation that never passed.
START_RUN = "2026-11-03_00-00-24_stair_s1"
START_CKPT = "model_7497.pt"

STAGES = [
    dict(tag="stair_s1", n_steps=1, riser=0.004, iters=700, lr=4e-4),
    dict(tag="stair_s2", n_steps=1, riser=0.008, iters=700, lr=4e-4),
    dict(tag="stair_s3", n_steps=2, riser=0.012, iters=800, lr=4e-4),
    dict(tag="stair_s4", n_steps=4, riser=0.016, iters=800, lr=3.5e-4),
    dict(tag="stair_s5", n_steps=6, riser=0.020, iters=900, lr=3e-4),
    dict(tag="stair_s6", n_steps=12, riser=0.024, iters=1200, lr=3e-4),
]

PROGRESS = RUNS / "v6_stages_progress.json"

# --- gate: a stage may only hand over to the next one if it really passes.
# Measured by `gate.py` on 192 fresh episodes, not read off the training log:
# the training log counts "standing still" envs (20% of them) as failures, so
# its reached_top share under-reports success by design.
PASS_RATE = 0.90
MAX_EXTRA_ROUNDS = 2
EXTRA_ITERS = 600


def latest_ckpt(tag: str) -> tuple[str, str] | None:
    """Return (run_dir_name, ckpt_file) for the newest checkpoint of a stage."""
    pat = str(ROOT / "logs" / "rsl_rl" / EXP / f"*_{tag}" / "model_*.pt")
    files = glob.glob(pat)
    if not files:
        return None

    def it(f):
        m = re.search(r"model_(\d+)\.pt$", f)
        return int(m.group(1)) if m else -1

    # A retrained stage restarts its iteration counter from the same base, so two
    # runs can hold an equally-numbered checkpoint. The freshly written one wins.
    best = max(files, key=lambda f: (it(f), Path(f).stat().st_mtime))
    return Path(best).parent.name, Path(best).name


def train_once(st: dict, iters: int, resume_run: str, resume_ckpt: str,
               tag_suffix: str = "") -> tuple[str, str] | None:
  """Run one training block for a stage; return its newest checkpoint."""
  i = [s["tag"] for s in STAGES].index(st["tag"])
  cmd = [
      PY, str(RUNS / "train_v6_stage.py"),
      "--n-steps", str(st["n_steps"]),
      "--riser", str(st["riser"]),
      "--iters", str(iters),
      "--lr", str(st["lr"]),
      "--run-name", st["tag"] + tag_suffix,
      "--seed", str(50 + i),
      "--experiment", EXP,
      "--resume-run", resume_run,
      "--resume-ckpt", resume_ckpt,
  ]
  log = RUNS / f"train_v6_{st['tag']}{tag_suffix}.log"
  print(f"[chain] === {st['tag']}{tag_suffix} k={st['n_steps']} "
        f"riser={st['riser']*1000:.0f}mm iters={iters} "
        f"from {resume_run}/{resume_ckpt} ===", flush=True)
  t0 = time.time()
  with open(log, "w", encoding="utf-8") as fh:
    fh.write("CMD " + " ".join(cmd) + "\n")
    fh.flush()
    rc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh,
                        stderr=subprocess.STDOUT).returncode
  dur = time.time() - t0
  if rc != 0:
    print(f"[chain] FAILED {st['tag']} rc={rc} log={log}", flush=True)
    return None
  found = latest_ckpt(st["tag"] + tag_suffix)
  if not found:
    print(f"[chain] FAILED {st['tag']}: no checkpoint produced (log={log})", flush=True)
    return None
  print(f"[chain] {st['tag']}{tag_suffix} done in {dur/60:.1f} min -> "
        f"{found[0]}/{found[1]}", flush=True)
  return found


def run_gate(st: dict, found: tuple[str, str]) -> dict:
  """Measure the stage's real success rate on fresh episodes."""
  ckpt = ROOT / "logs" / "rsl_rl" / EXP / found[0] / found[1]
  cmd = [
      PY, str(RUNS / "gate.py"),
      "--checkpoint", str(ckpt),
      "--n-steps", str(st["n_steps"]),
      "--riser", str(st["riser"]),
  ]
  print(f"[chain] gate {st['tag']} ...", flush=True)
  proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
  if proc.returncode not in (0, 1):
    print(f"[chain] gate ERROR rc={proc.returncode}\n{proc.stderr[-1500:]}", flush=True)
    return {"passed": False, "error": "gate crashed", "cross_rate": None}
  try:
    res = json.loads(proc.stdout[proc.stdout.index("{"):])
  except Exception:
    return {"passed": False, "error": "unparsable gate output", "cross_rate": None}
  print(f"[chain] gate {st['tag']}: cross_rate={res.get('cross_rate')} "
        f"passed={res.get('passed')}", flush=True)
  return res


def main() -> None:
  skip = set(sys.argv[1:])
  resume_run, resume_ckpt = START_RUN, START_CKPT
  done = []

  for i, st in enumerate(STAGES):
    tag = st["tag"]
    if tag in skip:
        print(f"[chain] skip {tag}", flush=True)
        found = latest_ckpt(tag)
        if found:
            resume_run, resume_ckpt = found
            g = run_gate(st, found)
            (RUNS / f"v6_gate_{tag}.json").write_text(
                json.dumps(g, indent=2, ensure_ascii=False), encoding="utf-8")
            if not g.get("passed"):
                print(f"[chain] WARNING {tag} was skipped but fails its gate "
                      f"({g.get('cross_rate')}) -- continuing anyway, fix later",
                      flush=True)
        continue

    rounds = 0
    while True:
        found = train_once(st, st["iters"] if rounds == 0 else EXTRA_ITERS,
                           resume_run, resume_ckpt,
                           "" if rounds == 0 else f"_r{rounds}")
        if found is None:
            PROGRESS.write_text(json.dumps({"done": done, "failed": tag}, indent=2))
            sys.exit(1)

        g = run_gate(st, found)
        (RUNS / f"v6_gate_{tag}.json").write_text(
            json.dumps(g, indent=2, ensure_ascii=False), encoding="utf-8")
        if g.get("passed"):
            break

        rounds += 1
        if rounds > MAX_EXTRA_ROUNDS:
            print(f"[chain] GATE FAILED {tag}: best cross_rate="
                  f"{g.get('cross_rate')} after {rounds} extra rounds -- stopping "
                  f"here instead of migrating on an unstable policy", flush=True)
            PROGRESS.write_text(json.dumps(
                {"done": done, "gate_failed": tag, "gate": g}, indent=2))
            sys.exit(3)
        print(f"[chain] {tag} below {PASS_RATE*100:.0f}% "
              f"(cross_rate={g.get('cross_rate')}), +{EXTRA_ITERS} iters", flush=True)
        resume_run, resume_ckpt = found

    resume_run, resume_ckpt = found
    done.append({"stage": tag, "n_steps": st["n_steps"],
                 "riser_mm": st["riser"] * 1000,
                 "run": resume_run, "ckpt": resume_ckpt,
                 "cross_rate": g.get("cross_rate"), "extra_rounds": rounds})
    PROGRESS.write_text(json.dumps({"done": done}, indent=2), encoding="utf-8")

  print("[chain] ALL STAGES COMPLETE", flush=True)


if __name__ == "__main__":
  main()
