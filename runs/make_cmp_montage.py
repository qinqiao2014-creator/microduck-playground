"""Stitch the four terrain variants into one labelled 2x2 video.

Same checkpoint, same camera, same speed command -- the only differences are the
two knobs the staged chain turns: how many steps, and how tall each step is.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

RUNS = Path(__file__).resolve().parent
CMP = RUNS / "cmp"

# (folder, label) laid out as 1x8 1x12 / 2x8 2x12
CELLS = [
    ("1x8", "1 step, 8 mm  -- s2 PASSED 93.6%"),
    ("1x12", "1 step, 12 mm  -- taller only"),
    ("2x8", "2 steps, 8 mm  -- one more step only"),
    ("2x12", "2 steps, 12 mm  -- s3 FAILED 60%"),
]

FONT = "C\\:/Windows/Fonts/arialbd.ttf"
W, H = 560, 385


def cell(idx: int, folder: str, label: str) -> str:
    src = next((CMP / folder).glob("s*.mp4"))
    # drawtext's text expansion eats '%' (it prints "Stray %" and drops the whole
    # label), so turn expansion off explicitly instead of trying to escape it.
    text = label.replace(":", r"\:").replace("'", r"\'")
    # Source is 900x620 (1.452); the cell is 560x385 (1.4545) -- close enough that a
    # plain scale keeps the geometry honest, and it avoids pad()'s rounding trap
    # (900x620 -> 560x386, which is one pixel TALLER than the pad box).
    return (
        f"[{idx}:v]scale={W}:{H},"
        f"drawtext=fontfile='{FONT}':expansion=none:text='{text}':x=14:y=12:fontsize=21:"
        f"fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8,"
        f"setsar=1[v{idx}]"
    )


def main() -> None:
    inputs: list[str] = []
    for folder, _ in CELLS:
        inputs += ["-i", str(next((CMP / folder).glob("s*.mp4")))]

    filters = [cell(i, f, l) for i, (f, l) in enumerate(CELLS)]
    filters.append("[v0][v1]hstack[top]")
    filters.append("[v2][v3]hstack[bot]")
    filters.append("[top][bot]vstack[out]")

    out = CMP / "compare_4way.mp4"
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y", *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "21", "-shortest", str(out),
    ]
    subprocess.run(cmd, check=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
