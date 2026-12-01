#!/usr/bin/env bash
# Planned path: training recipe frozen; only stair geometry and the validation
# route change; every version starts from the previous PASSING checkpoint.
#
# Per cycle:
#   1. train first + upper with the frozen recipe
#   2. screen the saved checkpoints on the full route (64 envs, 12 s)  <- the last
#      checkpoint is NOT the best one (c1: model_80 39.1% vs model_179 32.0%)
#   3. confirm the winning pair at full strength (128 envs, 16 s)
#   4. chain from the winning pair, never from the last one
#
# Usage: bash runs/path2.sh <start_height_mm> <first_ckpt> <upper_ckpt>
set -u

H0="${1:?start height mm}"
F0="${2:?first ckpt}"
U0="${3:?upper ckpt}"

export PYTHONPATH="D:/code/microduck-playground/src;D:/code/microduck-playground/experiments/desk-climb/training;D:/code/microduck-playground/experiments/desk-climb/source/src"
PY=".venv/Scripts/python.exe"
A="logs/rsl_rl/own_stair/transfer12/autonomous_20261106_172218"
ROOT="logs/rsl_rl/own_stair/path2"
BANK_FIRST="logs/rsl_rl/own_stair/transfer12_states.pt"
BANK_UPPER="$A/cycle_3_upper_states.pt"
MAXC=5
NEED=90

mkdir -p "$ROOT"
CSV="$ROOT/results.csv"
[ -f "$CSV" ] || echo "height_mm,cycle,best_first,best_upper,stood_1,stood_2,platform,fell,platform_pct" > "$CSV"

latest() { ls "$1"/model_*.pt | sed 's#.*/model_##; s#\.pt$##' | sort -n | tail -1; }
ckpt()   { echo "$1/model_$(latest "$1").pt"; }

# run_ray_stairs + parse -> "stood1,stood2,platform,fell,pct"
probe() {  # $1 first  $2 upper  $3 riser  $4 envs  $5 seconds  $6 tag
  local log="$ROOT/probe_$6.log"
  "$PY" runs/run_ray_stairs.py --climb "$1" --climb-goal-features --upper "$2" \
    --riser "$3" --envs "$4" --seconds "$5" > "$log" 2>&1
  "$PY" - "$log" <<'PYEOF'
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
}

FIRST="$F0"; UPPER="$U0"

for H in 12 16 20 24 29; do
  [ "$H" -lt "$H0" ] && continue
  RISER=$(python -c "print($H/1000.0)")
  PASSED=0

  for C in $(seq 1 $MAXC); do
    TAG="h${H}c${C}"
    FO="$ROOT/${TAG}_first"; UO="$ROOT/${TAG}_upper"

    if [ -d "$FO" ] && [ -d "$UO" ]; then
      echo "########## ${TAG} train skipped ##########"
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
      if [ "$H" -eq 12 ]; then
        B2="--bank $BANK_UPPER --bank-fraction 0.45 --second-fraction 0.9"
      else
        B2="--second-fraction 0.9"
      fi
      "$PY" runs/train_stair_transfer.py \
        --out "$UO" --source "$UPPER" $B2 --approach-fraction 0.42 \
        --riser "$RISER" --tread-depth 0.07 --goal-source --warm-critic \
        --alignment-scale 7.0 --entropy 0.004 --launch-speed 0.13 \
        --envs 768 --iters 140 --save-every 40 --lr 5.5e-5 --initial-std 0.18 \
        --seed $((8000 + H * 10 + C)) || { echo "${TAG} upper failed"; break; }
    fi

    # ---------- screen first checkpoints against the current upper ----------
    BEST_F="$FIRST"; BEST_SCORE=-1
    for CK in $(ls "$FO"/model_*.pt | sed 's#.*/model_##; s#\.pt$##' | sort -n | awk 'NR>1'); do
      R=$(probe "$FO/model_${CK}.pt" "$UPPER" "$RISER" 64 12 "${TAG}_f${CK}")
      P=$(echo "$R" | awk -F, '{print $3}')
      echo "  screen first model_${CK}: ${R}"
      if [ "$P" -gt "$BEST_SCORE" ]; then BEST_SCORE=$P; BEST_F="$FO/model_${CK}.pt"; fi
    done
    echo "########## ${TAG} best first = ${BEST_F} (${BEST_SCORE}/64) ##########"

    # ---------- screen upper checkpoints against the best first ----------
    BEST_U="$UPPER"; BEST_SCORE=-1
    for CK in $(ls "$UO"/model_*.pt | sed 's#.*/model_##; s#\.pt$##' | sort -n | awk 'NR>1'); do
      R=$(probe "$BEST_F" "$UO/model_${CK}.pt" "$RISER" 64 12 "${TAG}_u${CK}")
      P=$(echo "$R" | awk -F, '{print $3}')
      echo "  screen upper model_${CK}: ${R}"
      if [ "$P" -gt "$BEST_SCORE" ]; then BEST_SCORE=$P; BEST_U="$UO/model_${CK}.pt"; fi
    done
    echo "########## ${TAG} best upper = ${BEST_U} (${BEST_SCORE}/64) ##########"

    # ---------- confirm the winning pair ----------
    R=$(probe "$BEST_F" "$BEST_U" "$RISER" 128 16 "${TAG}_confirm")
    echo "${TAG} CONFIRM ${R}"
    echo "${H},${C},${BEST_F},${BEST_U},${R}" >> "$CSV"

    FIRST="$BEST_F"; UPPER="$BEST_U"
    PCT=$(echo "$R" | awk -F, '{print int($5 + 0.5)}')
    if [ "$PCT" -ge "$NEED" ]; then
      echo "########## ${H}mm PASSED cycle ${C}: ${PCT}% -> promoting ##########"
      PASSED=1; break
    fi
  done

  [ "$PASSED" -eq 0 ] && { echo "########## ${H}mm plateaued below ${NEED}%; holding height ##########"; break; }
done
echo "########## PATH2 END ##########"
