#!/bin/bash
CK="logs/rsl_rl/velocity_v4/2026-11-05_01-59-58_v58_rise12s/model_7157.pt"
for s in 1 2 3 4 5 6; do
  out="fsm/v58s$s"
  .venv/Scripts/python.exe runs/climb_rise_video.py --checkpoint "$CK" --out "$out" \
    --riser 0.012 --envs 1 --seconds 6 --seed $s > "runs/vid_v58s$s.log" 2>&1
  echo "seed $s -> $(python -c "import json;d=json.load(open('$out/summary.json'));print(d['risen_any'])" 2>/dev/null)"
done
