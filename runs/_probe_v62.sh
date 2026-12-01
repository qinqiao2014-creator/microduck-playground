#!/bin/bash
D=$(ls -d logs/rsl_rl/velocity_v4/*v62_rise12lift)
for m in 400 500 599; do
  .venv/Scripts/python.exe runs/probe_climb_rise.py --checkpoint "$D/model_$m.pt" \
    --riser 0.012 --n-steps 1 --envs 96 --seconds 8 --out "runs/_probe_v62_$m.txt" \
    > "runs/_probe_v62_$m.log" 2>&1
  echo "=== model_$m ==="
  grep -aE "success  |both feet|longest level|lift height" "runs/_probe_v62_$m.log"
done
