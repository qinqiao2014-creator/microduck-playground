#!/usr/bin/env bash
# Single-variable test: ONLY --approach-fraction changes (0.42 -> 0.85).
# Everything else is byte-identical to the frozen recipe that produced c2
# (the best cycle so far, 46.9%).  Branch from c2's winning pair, not from the
# degraded c5 chain.
set -u
export PYTHONPATH="D:/code/microduck-playground/src;D:/code/microduck-playground/experiments/desk-climb/training;D:/code/microduck-playground/experiments/desk-climb/source/src"
PY=".venv/Scripts/python.exe"
P="logs/rsl_rl/own_stair/path2"
A="logs/rsl_rl/own_stair/transfer12/autonomous_20261106_172218"
OUT="logs/rsl_rl/own_stair/af85"
BANK_FIRST="logs/rsl_rl/own_stair/transfer12_states.pt"
BANK_UPPER="$A/cycle_3_upper_states.pt"
AF=0.85
RISER=0.012

mkdir -p "$OUT"

echo "########## af85 FIRST approach-fraction=$AF src=c2 ##########"
"$PY" runs/train_stair_transfer.py \
  --out "$OUT/first" --source "$P/h12c2_first/model_40.pt" \
  --bank "$BANK_FIRST" --bank-fraction 0.65 --approach-fraction "$AF" \
  --riser "$RISER" --tread-depth 0.07 --goal-source --warm-critic \
  --alignment-scale 5.0 --entropy 0.004 --launch-speed 0.17 \
  --envs 768 --iters 180 --save-every 40 --lr 6.5e-5 --initial-std 0.2 \
  --seed 9101

echo "########## af85 UPPER approach-fraction=$AF src=c2 ##########"
"$PY" runs/train_stair_transfer.py \
  --out "$OUT/upper" --source "$P/h12c2_upper/model_120.pt" \
  --bank "$BANK_UPPER" --bank-fraction 0.45 --approach-fraction "$AF" \
  --second-fraction 0.9 \
  --riser "$RISER" --tread-depth 0.07 --goal-source --warm-critic \
  --alignment-scale 7.0 --entropy 0.004 --launch-speed 0.13 \
  --envs 768 --iters 140 --save-every 40 --lr 5.5e-5 --initial-std 0.18 \
  --seed 9102

echo "########## af85 SCREEN ##########"
probe() {  # $1 first $2 upper $3 tag
  local log="$OUT/probe_$3.log"
  "$PY" runs/run_ray_stairs.py --climb "$1" --climb-goal-features --upper "$2" \
    --riser "$RISER" --envs "$4" --seconds "$5" > "$log" 2>&1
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

BEST_F="$P/h12c2_first/model_40.pt"; BEST_S=-1
for CK in $(ls "$OUT/first"/model_*.pt | sed 's#.*/model_##; s#\.pt$##' | sort -n | awk 'NR>1'); do
  R=$(probe "$OUT/first/model_${CK}.pt" "$P/h12c2_upper/model_120.pt" "f$CK" 64 12)
  P0=$(echo "$R" | awk -F, '{print $3}')
  echo "  screen first model_${CK}: ${R}"
  if [ "$P0" -gt "$BEST_S" ]; then BEST_S="$P0"; BEST_F="$OUT/first/model_${CK}.pt"; fi
done
echo "########## af85 best first = ${BEST_F} (${BEST_S}/64) ##########"

BEST_U="$P/h12c2_upper/model_120.pt"; BEST_S=-1
for CK in $(ls "$OUT/upper"/model_*.pt | sed 's#.*/model_##; s#\.pt$##' | sort -n | awk 'NR>1'); do
  R=$(probe "$BEST_F" "$OUT/upper/model_${CK}.pt" "u$CK" 64 12)
  P0=$(echo "$R" | awk -F, '{print $3}')
  echo "  screen upper model_${CK}: ${R}"
  if [ "$P0" -gt "$BEST_S" ]; then BEST_S="$P0"; BEST_U="$OUT/upper/model_${CK}.pt"; fi
done
echo "########## af85 best upper = ${BEST_U} (${BEST_S}/64) ##########"

R=$(probe "$BEST_F" "$BEST_U" confirm 128 16)
echo "af85 CONFIRM ${R}"
echo "variant,best_first,best_upper,stood_1,stood_2,platform,fell,pct" > "$OUT/results.csv"
echo "af85,${BEST_F},${BEST_U},${R}" >> "$OUT/results.csv"
echo "########## af85 END ##########"
