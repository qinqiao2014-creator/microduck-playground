#!/bin/bash
# 等 v68c 训练跑完，自动评测（两拍判据 + 部署起点 17-21cm）
cd /d/code/microduck-playground || exit 1
D=logs/rsl_rl/velocity_v4/2026-11-05_19-44-12_v68c_twobeat6
TLOG=runs/train_v68c.log
LOG=runs/_v68c_autoeval.log
: > "$LOG"

echo "[wait] watching v68c..." >> "$LOG"
STALL=0
while true; do
  if grep -qa "Training session finished\|Training session ended" "$TLOG" 2>/dev/null; then
    echo "[wait] finished $(date +%H:%M:%S)" >> "$LOG"; break
  fi
  AGE=$(( $(date +%s) - $(stat -c %Y "$TLOG") ))
  if [ "$AGE" -gt 180 ]; then
    STALL=$((STALL+1)); echo "[wait] stale ${AGE}s ($STALL)" >> "$LOG"
    [ "$STALL" -ge 4 ] && { echo "[wait] dead" >> "$LOG"; break; }
  else STALL=0; fi
  sleep 20
done

sleep 3
for m in 300 400 500 600 700 799; do
  C="$D/model_$m.pt"; [ -f "$C" ] || continue
  echo "" >> "$LOG"; echo "=== model_$m ===" >> "$LOG"
  .venv/Scripts/python.exe runs/probe_climb_rise.py --checkpoint "$C" \
    --riser 0.006 --n-steps 1 --envs 128 --seconds 8 \
    --spawn-lo 0.170 --spawn-hi 0.210 --clean --hold-s 0.5 --two-beat \
    --out "runs/_v68c_p_$m.txt" > "runs/_v68c_p_$m.log" 2>&1
  grep -aE "success  |both feet on stair|max x past EDGE|longest level-hold|lifted >60mm out|first lift gap|time to success" \
    "runs/_v68c_p_$m.log" >> "$LOG" 2>/dev/null
  .venv/Scripts/python.exe - "$m" >> "$LOG" 2>&1 <<'PY'
import json, sys, statistics
m = sys.argv[1]
rows = json.load(open(f"runs/_v68c_p_{m}.txt", encoding="utf-8"))
ay = [r.get("max_absy_mm") for r in rows if r.get("max_absy_mm") is not None]
yw = [r.get("max_yaw_deg") for r in rows if r.get("max_yaw_deg") is not None]
st = sum(1 for r in rows if r.get("settled"))
print(f"  settled : {st}/{len(rows)} = {st/len(rows):.1%}")
if ay: print(f"  |y| 横移 中位/最大 : {statistics.median(ay):.1f} / {max(ay):.1f} mm")
if yw: print(f"  yaw 偏航 中位/最大 : {statistics.median(yw):.1f} / {max(yw):.1f} deg")
PY
done
echo "" >> "$LOG"; echo "[done] $(date +%H:%M:%S)" >> "$LOG"
