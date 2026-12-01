#!/usr/bin/env bash
# Height progression along the planned path:
#   algorithm frozen -> only stair geometry + validation route change ->
#   every version starts from the previous PASSING checkpoint.
#
# Usage:
#   bash runs/path_loop.sh <start_height_mm> <first_ckpt> <upper_ckpt>
#
# Rules
#   * Recipe is nailed down to the cycle_4_first / cycle_3_upper values. No drift.
#   * A height is only left once the FULL route passes 90% of 128 episodes.
#   * The state bank is only valid at 12 mm (collect_stair_states hard-codes .012),
#     so higher rungs train from floor resets only.
set -u

H0="${1:?start height mm}"
F0="${2:?first ckpt}"
U0="${3:?upper ckpt}"

export PYTHONPATH="D:/code/microduck-playground/src;D:/code/microduck-playground/experiments/desk-climb/training;D:/code/microduck-playground/experiments/desk-climb/source/src"
PY=".venv/Scripts/python.exe"
A="logs/rsl_rl/own_stair/transfer12/autonomous_20261106_172218"
ROOT="logs/rsl_rl/own_stair/path"
BANK_FIRST="logs/rsl_rl/own_stair/transfer12_states.pt"
BANK_UPPER="$A/cycle_3_upper_states.pt"
MAXC=5
NEED=90

mkdir -p "$ROOT"
CSV="$ROOT/results.csv"
[ -f "$CSV" ] || echo "height_mm,cycle,stood_1,stood_2,platform,fell,platform_pct,first_ckpt,upper_ckpt" > "$CSV"

FIRST="$F0"
UPPER="$U0"

for H in 12 16 20 24 29; do
  [ "$H" -lt "$H0" ] && continue
  RISER=$(python -c "print($H/1000.0)")
  PASSED=0
  for C in $(seq 1 $MAXC); do
    TAG="h${H}c${C}"
    FO="$ROOT/${TAG}_first"
    UO="$ROOT/${TAG}_upper"

    if [ -d "$FO" ] && [ -d "$UO" ]; then
      echo "########## ${TAG} train skipped (exists) ##########"
    else
      echo "########## ${TAG} FIRST riser=${RISER} src=${FIRST} ##########"
      B1=""; [ "$H" -eq 12 ] && B1="--bank $BANK_FIRST --bank-fraction 0.65"
      "$PY" runs/train_stair_transfer.py \
        --out "$FO" --source "$FIRST" $B1 --approach-fraction 0.42 \
        --riser "$RISER" --tread-depth 0.07 --goal-source --warm-critic \
        --alignment-scale 5.0 --entropy 0.004 --launch-speed 0.17 \
        --envs 768 --iters 180 --save-every 40 --lr 6.5e-5 --initial-std 0.2 \
        --seed $((7000 + H * 10 + C)) || { echo "${TAG} first failed"; break; }

      echo "########## ${TAG} UPPER riser=${RISER} src=${UPPER} ##########"
      B2=""; [ "$H" -eq 12 ] && B2="--bank $BANK_UPPER --bank-fraction 0.45 --second-fraction 0.9"
      [ "$H" -eq 12 ] || B2="--second-fraction 0.9"
      "$PY" runs/train_stair_transfer.py \
        --out "$UO" --source "$UPPER" $B2 --approach-fraction 0.42 \
        --riser "$RISER" --tread-depth 0.07 --goal-source --warm-critic \
        --alignment-scale 7.0 --entropy 0.004 --launch-speed 0.13 \
        --envs 768 --iters 140 --save-every 40 --lr 5.5e-5 --initial-std 0.18 \
        --seed $((8000 + H * 10 + C)) || { echo "${TAG} upper failed"; break; }
    fi

    # Directory names contain underscores, so `sort -t_ -k2` would split on the
    # wrong separator and silently pick a middle checkpoint.  Read the digits off
    # the basename instead.
    FC="$FO/model_$(ls "$FO"/model_*.pt | sed 's#.*/model_##; s#\.pt$##' | sort -n | tail -1).pt"
    UC="$UO/model_$(ls "$UO"/model_*.pt | sed 's#.*/model_##; s#\.pt$##' | sort -n | tail -1).pt"

    echo "########## ${TAG} CHECK ##########"
    "$PY" runs/run_ray_stairs.py --climb "$FC" --climb-goal-features --upper "$UC" \
      --riser "$RISER" --envs 128 --seconds 16 --capture "$ROOT/${TAG}_cap" \
      > "$ROOT/${TAG}_check.log" 2>&1

    LINE=$("$PY" - "$ROOT/${TAG}_check.log" <<'PYEOF'
import json, re, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
m = re.findall(r"RAY_ROUTE (\{.*\})", txt)
if not m:
    print("0,0,0,0,0.0"); raise SystemExit
d = json.loads(m[-1])
sb = d.get("stood_by_level", [0, 0])
p = d.get("walked_on_platform", 0)
n = d.get("episodes", 128)
print(f"{sb[0]},{sb[1]},{p},{d.get('fell_before_finish', 0)},{100.0*p/max(1,n):.1f}")
PYEOF
)
    echo "${TAG} RESULT ${LINE}"
    echo "${H},${C},${LINE},${FC},${UC}" >> "$CSV"

    FIRST="$FC"; UPPER="$UC"
    PCT=$(echo "$LINE" | awk -F, '{print int($5 + 0.5)}')
    if [ "$PCT" -ge "$NEED" ]; then
      echo "########## ${H}mm PASSED at cycle ${C}: ${PCT}% -> promoting ##########"
      PASSED=1
      break
    fi
  done

  if [ "$PASSED" -eq 0 ]; then
    echo "########## ${H}mm did NOT reach ${NEED}% after ${MAXC} cycles; staying here ##########"
    break
  fi
done
echo "########## PATH LOOP END ##########"
