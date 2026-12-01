#!/usr/bin/env bash
set -u
export PYTHONPATH="D:/code/microduck-playground/src;D:/code/microduck-playground/experiments/desk-climb/training;D:/code/microduck-playground/experiments/desk-climb/source/src"
SRC="logs/rsl_rl/own_stair/transfer12/autonomous_20261106_172218/cycle_4_first/model_179.pt"
for R in 016 020 024 029; do
  OUT="logs/rsl_rl/own_stair/ladder_${R}/first"
  echo "########## RUNG ${R} riser=0.${R} source=$SRC ##########"
  .venv/Scripts/python.exe runs/train_stair_transfer.py \
    --out "$OUT" --source "$SRC" --riser "0.${R}" --tread-depth 0.07 \
    --goal-source --warm-critic --alignment-scale 5.0 --entropy 0.004 \
    --launch-speed 0.17 --envs 768 --iters 120 --save-every 40 \
    --lr 6.5e-5 --initial-std 0.2 --seed 4301
  echo "########## RUNG ${R} DONE ##########"
  SRC="${OUT}/model_119.pt"
done
echo "########## LADDER COMPLETE ##########"
