#!/usr/bin/env bash
# Frozen-recipe loop: train first+upper with the EXACT cycle_4 / cycle_3 recipe,
# checkpoint every cycle, then verify the full route. No hyper-parameter drift.
set -u

export PYTHONPATH="D:/code/microduck-playground/src;D:/code/microduck-playground/experiments/desk-climb/training;D:/code/microduck-playground/experiments/desk-climb/source/src"

PY=".venv/Scripts/python.exe"
A="logs/rsl_rl/own_stair/transfer12/autonomous_20261106_172218"
ROOT="logs/rsl_rl/own_stair/frozen"
CSV="$ROOT/results.csv"
TARGET=115          # 90% of 128

FIRST="$A/cycle_4_first/model_179.pt"
UPPER="$A/cycle_3_upper/model_139.pt"
BANK_FIRST="logs/rsl_rl/own_stair/transfer12_states.pt"
BANK_UPPER="$A/cycle_3_upper_states.pt"

mkdir -p "$ROOT"
if [ ! -f "$CSV" ]; then
  echo "cycle,riser_mm,stood_1,stood_2,platform,fell,platform_pct,first_ckpt,upper_ckpt" > "$CSV"
fi

for C in 1 2 3 4 5 6; do
  FO="$ROOT/c${C}_first"
  UO="$ROOT/c${C}_upper"
  if [ -d "$FO" ] || [ -d "$UO" ]; then
    echo "########## CYCLE ${C} already exists, skipping train ##########"
  else
    echo "########## CYCLE ${C} FIRST ##########"
    "$PY" runs/train_stair_transfer.py \
      --out "$FO" --source "$FIRST" \
      --bank "$BANK_FIRST" --bank-fraction 0.65 --approach-fraction 0.42 \
      --riser 0.012 --tread-depth 0.07 --goal-source --warm-critic \
      --alignment-scale 5.0 --entropy 0.004 --launch-speed 0.17 \
      --envs 768 --iters 180 --save-every 40 --lr 6.5e-5 --initial-std 0.2 \
      --seed $((5000 + C))
    [ $? -ne 0 ] && { echo "CYCLE ${C} first failed"; break; }

    echo "########## CYCLE ${C} UPPER ##########"
    "$PY" runs/train_stair_transfer.py \
      --out "$UO" --source "$UPPER" \
      --bank "$BANK_UPPER" --bank-fraction 0.45 --approach-fraction 0.42 \
      --second-fraction 0.9 --riser 0.012 --tread-depth 0.07 --goal-source --warm-critic \
      --alignment-scale 7.0 --entropy 0.004 --launch-speed 0.13 \
      --envs 768 --iters 140 --save-every 40 --lr 5.5e-5 --initial-std 0.18 \
      --seed $((6000 + C))
    [ $? -ne 0 ] && { echo "CYCLE ${C} upper failed"; break; }
  fi

  # NOTE: the directory path contains underscores (own_stair, cN_first), so
  # `sort -t_ -k2` picks the wrong field and silently returns model_80 instead of
  # the final checkpoint.  Extract the digits from the basename only.
  FC="$FO/model_$(ls "$FO"/model_*.pt | sed 's#.*/model_##; s#\.pt$##' | sort -n | tail -1).pt"
  UC="$UO/model_$(ls "$UO"/model_*.pt | sed 's#.*/model_##; s#\.pt$##' | sort -n | tail -1).pt"
  echo "########## CYCLE ${C} CHECK  fc=$FC uc=$UC ##########"
  "$PY" runs/run_ray_stairs.py --climb "$FC" --climb-goal-features --upper "$UC" \
    --riser 0.012 --envs 128 --seconds 16 --capture "$ROOT/c${C}_cap" \
    > "$ROOT/c${C}_check.log" 2>&1

  LINE=$("$PY" - "$ROOT/c${C}_check.log" <<'PYEOF'
import json, re, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
m = re.findall(r"RAY_ROUTE (\{.*\})", txt)
if not m:
    print(",,,,") ; raise SystemExit
d = json.loads(m[-1])
sb = d.get("stood_by_level", [0, 0])
p = d.get("walked_on_platform", 0)
n = d.get("episodes", 128)
print(f"{sb[0]},{sb[1]},{p},{d.get('fell_before_finish', 0)},{100.0*p/max(1,n):.1f}")
PYEOF
)
  echo "CYCLE ${C} RESULT ${LINE}"
  echo "${C},12.0,${LINE},${FC},${UC}" >> "$CSV"

  PCT=$(echo "$LINE" | awk -F, '{print int($5)}')
  FIRST="$FC"
  UPPER="$UC"
  if [ "$PCT" -ge "$(python -c "print(int(100*$TARGET/128))")" ]; then
    echo "########## TARGET REACHED at cycle ${C}: ${PCT}% ##########"
    break
  fi
done
echo "########## FROZEN LOOP END ##########"
