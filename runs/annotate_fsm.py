"""Burn the FSM state timeline onto the recorded video.

Reads `state_timeline.json` from the run directory (written by fsm_duck.py) and
draws a bottom banner naming the active state + skill, switching at each
transition, plus a moving timecode.

  python runs/annotate_fsm.py runs/fsm/run1
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

FONT = "C\\:/Windows/Fonts/msyh.ttc"
LABELS = {
  "WALK":     "走到台阶前  (walk 策略)",
  "STEP1":    "迈上第 1 级  (step_up 策略)",
  "STEP2":    "迈上第 2 级  (step_up 策略)",
  "WALK_OFF": "走向台阶尽头  (walk 策略)",
  "FALLEN":   "踩空摔倒",
  "GETUP":    "起身  (standup 策略)",
  "DONE":     "完成",
}


def main() -> None:
  d = Path(sys.argv[1])
  tl = json.loads((d / "state_timeline.json").read_text(encoding="utf-8"))
  vids = sorted(d.glob("fsm-*.mp4"))
  if not vids:
    vids = sorted(d.glob("*.mp4"))
  src = vids[0]
  fps = 50.0

  parts = []
  for i, seg in enumerate(tl):
    t0 = seg["t"]
    t1 = tl[i + 1]["t"] if i + 1 < len(tl) else 1e6
    text = LABELS.get(seg["state"], seg["state"])
    parts.append(
      f"drawtext=fontfile='{FONT}':text='{text}':x=(w-text_w)/2:y=h-58:"
      f"fontsize=26:fontcolor=white:box=1:boxcolor=0x000000@0.55:boxborderw=12:"
      f"expansion=none:enable='between(t,{t0},{t1})'"
    )
  parts.append(
    f"drawtext=fontfile='{FONT}':text='%{{pts\\:hms}}':x=18:y=16:fontsize=22:"
    f"fontcolor=white:box=1:boxcolor=0x000000@0.5:boxborderw=8"
  )
  out = d / "fsm_annotated.mp4"
  cmd = ["ffmpeg", "-loglevel", "error", "-i", str(src),
         "-vf", ",".join(parts), "-c:v", "libx264", "-crf", "20",
         "-pix_fmt", "yuv420p", "-y", str(out)]
  subprocess.run(cmd, check=True)
  print(f"[annotate] {src.name} -> {out.name}  ({len(tl)} segments)")


if __name__ == "__main__":
  main()
