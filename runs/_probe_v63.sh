#!/bin/bash
D=logs/rsl_rl/velocity_v4/2026-11-05_13-45-04_v63_stair4x6
for m in 450 550 599; do
  .venv/Scripts/python.exe runs/probe_climb_rise.py --checkpoint "$D/model_$m.pt" \
    --riser 0.006 --n-steps 4 --envs 96 --seconds 14 --out "runs/_probe_v63_$m.txt" \
    > "runs/_probe_v63_$m.log" 2>&1
  echo "=== model_$m ==="
  grep -aE "success  |both feet|max level|lift height" "runs/_probe_v63_$m.log"
done
