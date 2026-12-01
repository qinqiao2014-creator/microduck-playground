"""Screen transfer checkpoints on the fixed two-rise route, with a separate audit."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
        (field, ctypes.c_ulonglong) for field in (
            "total_phys", "free_phys", "total_commit", "free_commit",
            "total_virtual", "free_virtual", "extended_virtual",
        )
    ]


def wait_for_resources() -> None:
    if os.name != "nt":
        return
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    commit_gib = int(os.environ.get("MICRODUCK_STAIR_EVAL_COMMIT_GIB", "12"))
    free_phys_mib = int(os.environ.get("MICRODUCK_STAIR_EVAL_FREE_PHYS_MIB", "2048"))
    while ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        if status.free_commit >= commit_gib * 1024**3 and status.free_phys >= free_phys_mib * 1024**2:
            return
        time.sleep(25)
    raise ctypes.WinError()


@dataclass(frozen=True)
class Candidate:
    label: str
    first: Path
    upper: Path
    walk: Path
    flags: tuple[str, ...] = ("--clear-action-on-handoff",)
    exit_actor: Path | None = None

    def checkpoints(self) -> tuple[Path, ...]:
        paths = (self.walk, self.first, self.upper)
        return (*paths, self.exit_actor) if self.exit_actor is not None else paths


def run(root: Path, label: str, script: str, *args) -> str:
    wait_for_resources()
    print(f"RUN {label}", flush=True)
    log = root / f"{label}.log"
    with log.open("w", encoding="utf-8") as output:
        subprocess.run([sys.executable, "-u", f"runs/{script}.py", *map(str, args)],
                       stdout=output, stderr=subprocess.STDOUT, check=True)
    return log.read_text(encoding="utf-8", errors="replace")


def evaluate(root: Path, candidate: Candidate, seed: int, envs: int, capture: Path | None = None,
             *, riser: float = .012) -> dict:
    capture_flags = ("--capture", capture) if capture else ()
    exit_flags = ("--exit-policy", candidate.exit_actor) if candidate.exit_actor is not None else ()
    output = run(root, f"{candidate.label}_{seed}_{envs}", "run_ray_stairs",
                 "--walk", candidate.walk, "--climb", candidate.first, "--upper", candidate.upper,
                 "--out", root / "eval", "--riser", riser, "--steps", 2, "--seconds", 14,
                 "--envs", envs, "--seed", seed, "--climb-goal-features", "--climb-speed", .17,
                 "--upper-climb-speed", .13, "--position-brake-time", .13,
                 *candidate.flags, *exit_flags, *capture_flags)
    prefix = "RAY_ROUTE "
    result = json.loads(next(line[len(prefix):] for line in reversed(output.splitlines())
                             if line.startswith(prefix)))
    print(candidate.label, seed, json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--composed", action="store_true",
                        help="Test combinations of the latest approach, stair and exit components.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    bank = Path("logs/rsl_rl/own_stair/transfer12")
    walk = Path("logs/rsl_rl/velocity_v4/2026-11-02_23-08-21_walk_stand_finetune/model_6798.pt")
    upper_e = bank / "stage_e_upper/model_229.pt"
    upper_i = bank / "stage_i_upper_actual/model_80.pt"
    g40 = bank / "stage_g_rayspawn70/model_40.pt"
    clear = ("--clear-action-on-handoff",)
    candidates = [
        Candidate("d259_e229", bank / "stage_d_narrow85/model_259.pt", upper_e, walk),
        Candidate("g40_e229", g40, upper_e, walk),
        Candidate("g160_i80", bank / "stage_g_rayspawn70/model_160.pt", upper_i, walk),
        Candidate("g239_i160", bank / "stage_g_rayspawn70/model_239.pt",
                  bank / "stage_i_upper_actual/model_160.pt", walk),
        Candidate("j80_i80", bank / "stage_j_contact70/model_80.pt", upper_i, walk,
                  (*clear, "--climb-contact-features")),
        Candidate("k80_i80", bank / "stage_k_lead70/model_80.pt", upper_i, walk),
        Candidate("g40_i80", g40, upper_i, walk),
        Candidate("m164_g40_i80", g40, upper_i, bank / "stage_m_spawn_heading/model_164.pt",
                  (*clear, "--heading-kp", "1")),
        Candidate("g40_guard_e229", g40, upper_e, walk, (*clear, "--foothold-guard", "1")),
    ]
    if args.composed:
        exit_actor = bank / "stage_s_top_walk/model_109.pt"
        g239 = bank / "stage_g_rayspawn70/model_239.pt"
        i160 = bank / "stage_i_upper_actual/model_160.pt"
        m164 = bank / "stage_m_spawn_heading/model_164.pt"
        candidates = [
            Candidate("g239_i160_control", g239, i160, walk),
            Candidate("g239_i160_s109", g239, i160, walk, exit_actor=exit_actor),
            Candidate("g239_i160_s109_assist", g239, i160, walk,
                      (*clear, "--trailing-assist", ".65"), exit_actor),
            Candidate("m164_g239_i160_s109", g239, i160, m164,
                      (*clear, "--heading-kp", "1", "--heading-tolerance", "3.15"), exit_actor),
            Candidate("r149_i160_s109", bank / "stage_r_completion70/model_149.pt", i160, walk,
                      exit_actor=exit_actor),
            Candidate("t_first_upper_s109", bank / "stage_t_distill_first/model_0.pt",
                      bank / "stage_t_distill_upper/model_0.pt", walk, exit_actor=exit_actor),
        ]
    screen_seed, selection_seed = (6263, 6353) if args.composed else (5251, 5351)

    ranking = []
    missing = candidates.copy()
    deadline = time.monotonic() + 90 * 60
    while missing and time.monotonic() < deadline:
        for candidate in missing.copy():
            if any(not p.is_file() or time.time() - p.stat().st_mtime < 4
                   for p in candidate.checkpoints()):
                continue
            missing.remove(candidate)
            try:
                result = evaluate(args.out, candidate, screen_seed, 64)
            except subprocess.CalledProcessError as error:
                print(candidate.label, error, flush=True)
                continue
            ranking.append((candidate, result))
            if result["walked_on_platform"] >= 58 and audit(args, candidate):
                return
        if missing:
            time.sleep(30)
    leaders = sorted(ranking, key=lambda entry: (entry[1]["walked_on_platform"],
                                                  entry[1]["stood_by_level"][0]), reverse=True)
    confirmed = []
    for candidate, screen in leaders[:3]:
        result = evaluate(args.out, candidate, selection_seed, 128)
        confirmed.append({"label": candidate.label, "first": str(candidate.first),
                          "upper": str(candidate.upper), "walk": str(candidate.walk),
                          "exit_actor": str(candidate.exit_actor) if candidate.exit_actor else None,
                          "flags": candidate.flags, "screen": screen, "validation": result})
        (args.out / "selection.json").write_text(json.dumps(confirmed, indent=2), encoding="utf-8")
        if result["walked_on_platform"] >= 116 and audit(args, candidate):
            return


def audit(args, candidate: Candidate) -> bool:
    replay = args.out / f"{candidate.label}_verified_route.pt"
    seeds = getattr(args, "audit_seeds", (63823, 65147) if args.composed else (58391, 60127))
    results = [evaluate(args.out, candidate, seed, 256, replay if index == 0 else None)
               for index, seed in enumerate(seeds)]
    expected_geometry = {"rises_mm": [12., 12.], "treads_mm": [70., 70.]}
    if any(result["walked_on_platform"] < 231 or result["geometry"] != expected_geometry
           for result in results):
        return False
    replay_facts = audit_replay(replay, expected_geometry)
    rendered = args.video.with_name(f"{args.video.stem}-audit{args.video.suffix}")
    run(args.out, "render", "render_ray_stairs_replay", replay, "--video", rendered)
    subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-v", "error", "-xerror", "-i",
                    str(rendered), "-f", "null", "-"], check=True)
    rendered.replace(args.video)
    proof = {"candidate": candidate.label, "flags": candidate.flags, "seeds": seeds, "audit": results,
             "video": str(args.video.resolve()), "capture": str(replay.resolve()),
             "replay_facts": replay_facts,
             "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in candidate.checkpoints()}}
    (args.out / "verified.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    return True


def audit_replay(path: Path, expected_geometry: dict) -> dict:
    import torch

    replay = torch.load(path, weights_only=True, map_location="cpu")
    phase = replay["phase"]
    first_climb = int((phase == 1).nonzero()[0])
    required_frames = round(1. / replay["dt"])
    hold_ends = [int(((replay["target"] == level)
                      & (replay["hold_steps"] >= required_frames)).nonzero()[0]) for level in (0, 1)]
    toe_gap = replay["first_actual_toe_gap"]
    velocity = float(replay["speed"][first_climb])
    distance = float(replay["top_distance"][phase == 3].max())
    verified = (replay["passed"] and replay["stood"] == 2 and replay["geometry"] == expected_geometry
                and bool(((phase[:first_climb] == 4) & replay["toe_gap"][:first_climb].isfinite()).any())
                and .014 <= toe_gap <= .040 and velocity < .035
                and first_climb < hold_ends[0] < hold_ends[1] and distance >= .14
                and not bool(replay["premature_upper_contact"].any()))
    if not verified:
        raise RuntimeError(f"Captured replay did not satisfy the physical route audit: {path}")
    return {"geometry": expected_geometry, "start_toe_gap_mm": 1000 * toe_gap,
            "start_speed_mps": velocity, "hold_end_frames": hold_ends,
            "hold_duration_s": required_frames * replay["dt"], "distance_on_top_m": distance}


if __name__ == "__main__":
    main()
