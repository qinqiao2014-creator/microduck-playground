#!/usr/bin/env bash
set -u
export PYTHONPATH="D:/code/microduck-playground/src;D:/code/microduck-playground/experiments/desk-climb/training;D:/code/microduck-playground/experiments/desk-climb/source/src"
A="logs/rsl_rl/own_stair/transfer12/autonomous_20261106_172218"
echo "########## 12mm FIRST 240iter ##########"
.venv/Scripts/python.exe runs/train_stair_transfer.py \
  --out logs/rsl_rl/own_stair/transfer12/solid/first --source "$A/cycle_4_first/model_179.pt" \
  --bank logs/rsl_rl/own_stair/transfer12_states.pt --bank-fraction 0.65 --approach-fraction 0.42 \
  --riser 0.012 --tread-depth 0.07 --goal-source --warm-critic --alignment-scale 5.0 \
  --entropy 0.004 --launch-speed 0.17 --envs 768 --iters 240 --save-every 40 \
  --lr 6.5e-5 --initial-std 0.2 --seed 4401
echo "########## 12mm UPPER 200iter ##########"
.venv/Scripts/python.exe runs/train_stair_transfer.py \
  --out logs/rsl_rl/own_stair/transfer12/solid/upper --source "$A/cycle_3_upper/model_139.pt" \
  --bank "$A/cycle_3_upper_states.pt" --bank-fraction 0.45 --approach-fraction 0.42 \
  --second-fraction 0.9 --riser 0.012 --tread-depth 0.07 --goal-source --warm-critic \
  --alignment-scale 7.0 --entropy 0.004 --launch-speed 0.13 --envs 768 --iters 200 \
  --save-every 40 --lr 5.5e-5 --initial-std 0.18 --seed 4402
echo "########## SOLID12 COMPLETE ##########"
