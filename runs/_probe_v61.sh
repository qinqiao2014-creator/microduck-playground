#!/bin/bash
D=logs/rsl_rl/velocity_v4/2026-11-05_11-50-21_v61_rise12L
for m in 500 600 699; do
  .venv/Scripts/python.exe runs/probe_climb_rise.py --checkpoint "$D/model_$m.pt" \
    --riser 0.012 --n-steps 1 --envs 96 --seconds 8 --out "runs/_probe_v61_$m.txt" \
    > "runs/_probe_v61_$m.log" 2>&1
  echo "=== model_$m ==="
  grep -E "success  |both feet|longest level|lift height" "runs/_probe_v61_$m.log"
done
