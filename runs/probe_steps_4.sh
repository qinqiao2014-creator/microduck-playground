#!/usr/bin/env bash
# Same model pair, same seed: 2-step vs 4-step stair, identical everything else.
set -u
cd /d/code/microduck-playground

export PYTHONPATH="D:/code/microduck-playground/src;D:/code/microduck-playground/experiments/desk-climb/training;D:/code/microduck-playground/experiments/desk-climb/source/src"
export MICRODUCK_STAIR_EVAL_FREE_PHYS_MIB=1792

C=logs/rsl_rl/own_stair/transfer12/ray_80_height_curriculum_20261109
D=$C/rise_38mm
CLIMB=$D/block_001_first/model_14560.pt
UPPER=$D/block_001_upper/model_14640.pt
WALK=logs/rsl_rl/velocity_v4/2026-11-02_23-08-21_walk_stand_finetune/model_6798.pt
EXIT=logs/rsl_rl/own_stair/transfer12/stage_s_top_walk/model_109.pt
OUT=$C/probe_steps4
mkdir -p "$OUT"

SEED=620117
RISER=.038

run_one () {
  local steps=$1 seconds=$2 tag=steps${1}
  .venv/Scripts/python.exe -u runs/run_ray_stairs.py \
    --walk "$WALK" --climb "$CLIMB" --upper "$UPPER" --exit-policy "$EXIT" \
    --out "$OUT/$tag" --riser "$RISER" --steps "$steps" --seconds "$seconds" \
    --envs 128 --seed "$SEED" --climb-goal-features --climb-speed .17 \
    --upper-climb-speed .13 --position-brake-time .13 --exit-accel .18 \
    > "$OUT/$tag.log" 2>&1
  echo "=== $tag (riser ${RISER}m x $steps) ==="
  grep "RAY_ROUTE" "$OUT/$tag.log" | tail -1 | .venv/Scripts/python.exe -c "
import sys,json
d=json.loads(sys.stdin.read().split('RAY_ROUTE ',1)[1])
print(' geometry   ', d['geometry'])
print(' walked     ', d['walked_on_platform'], '/', d['episodes'])
print(' stood      ', d['stood_by_level'])
print(' started_ok ', d['started_in_band'], '| engaged', d['engaged'], '| detected', d['detected'])
print(' exit_falls ', d['failed_exit_falls'], '| fell_all', d['fell_before_finish'])
print(' premature  ', d['premature_upper_contact'], '| stepped_ahead', d['stepped_ahead'])
"
}

run_one 2 14
run_one 4 30
