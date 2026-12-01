"""2x2 montage of the four terrain variants, rendered with ONE checkpoint.

All four clips come from the same policy (s2, the last one that passed a gate),
so the only thing changing between cells is the terrain: step count and riser.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

RUNS = Path(__file__).resolve().parent
DEMO = RUNS / "demo"

CELLS = [
    ("1x8", "1级 8mm · 92.6%（s2 练的就是这个）"),
    ("1x12", "1级 12mm · 86.1%（只把每级加高 4mm）"),
    ("2x8", "2级 8mm · 85.2%（只多一级台阶）"),
    ("2x12", "2级 12mm · 63.6%（两个一起改 = s3）"),
]

# msyh.ttc renders Chinese; arial does not.
FONT = "C\\:/Windows/Fonts/msyh.ttc"
W, H = 600, 413


def cell(idx: int, folder: str, label: str) -> str:
    # No ':' or "'" allowed in the label text (they collide with filter syntax),
    # and expansion=none keeps '%' from being read as a format directive.
    text = label.replace(":", "：").replace("'", "’")
    return (
        f"[{idx}:v]scale={W}:{H},"
        f"drawtext=fontfile='{FONT}':expansion=none:text='{text}':x=14:y=12:"
        f"fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10,"
        f"setsar=1[v{idx}]"
    )


def main() -> None:
    inputs: list[str] = []
    for folder, _ in CELLS:
        inputs += ["-i", str(next((DEMO / folder).glob("s*.mp4")))]

    filters = [cell(i, f, l) for i, (f, l) in enumerate(CELLS)]
    filters += [
        "[v0][v1]hstack[top]",
        "[v2][v3]hstack[bot]",
        "[top][bot]vstack[out]",
    ]

    out = DEMO / "compare_step_height_vs_count.mp4"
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
