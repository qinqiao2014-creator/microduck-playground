#!/usr/bin/env bash
# 4 steps x 50 mm, same verified 50 mm model pair. Capture + render.
set -u
cd /d/code/microduck-playground

export PYTHONPATH="D:/code/microduck-playground/src;D:/code/microduck-playground/experiments/desk-climb/training;D:/code/microduck-playground/experiments/desk-climb/source/src"
export MICRODUCK_STAIR_EVAL_FREE_PHYS_MIB=1792

C=logs/rsl_rl/own_stair/transfer12/ray_80_height_curriculum_20261109
D=$C/rise_50mm
CLIMB=$D/block_001_first/model_16960.pt
UPPER=$D/block_001_upper/model_17040.pt
WALK=logs/rsl_rl/velocity_v4/2026-11-02_23-08-21_walk_stand_finetune/model_6798.pt
EXIT=logs/rsl_rl/own_stair/transfer12/stage_s_top_walk/model_109.pt
OUT=$C/probe_steps4_50mm
REPLAY=$OUT/replay_steps4_50mm.pt
VIDEO=D:/code/microduck-notes/videos/microduck_4steps_50mm.mp4
mkdir -p "$OUT"

.venv/Scripts/python.exe -u runs/run_ray_stairs.py \
  --walk "$WALK" --climb "$CLIMB" --upper "$UPPER" --exit-policy "$EXIT" \
  --out "$OUT/eval" --riser .050 --steps 4 --seconds 36 \
  --envs 128 --seed 620211 --climb-goal-features --climb-speed .17 \
  --upper-climb-speed .13 --position-brake-time .13 --exit-accel .18 \
  --capture "$REPLAY" > "$OUT/eval.log" 2>&1
echo "eval rc=$?"
grep "RAY_ROUTE" "$OUT/eval.log" | tail -1 | .venv/Scripts/python.exe -c "
import sys,json
d=json.loads(sys.stdin.read().split('RAY_ROUTE ',1)[1])
print(' geometry   ', d['geometry'])
print(' walked     ', d['walked_on_platform'], '/', d['episodes'])
print(' stood      ', d['stood_by_level'])
print(' started_ok ', d['started_in_band'], '| engaged', d['engaged'], '| detected', d['detected'])
print(' fell_all   ', d['fell_before_finish'], '| exit_falls', d['failed_exit_falls'])
print(' premature  ', d['premature_upper_contact'], '| stepped_ahead', d['stepped_ahead'])
"
.venv/Scripts/python.exe -c "
import torch
t=torch.load(r'$REPLAY', weights_only=True, map_location='cpu')
print('replay frames', len(t['qpos']), '| stood', t['stood'], '| passed', t['passed'], '| steps', t['steps'])
"
.venv/Scripts/python.exe -u runs/render_ray_stairs_replay.py \
  "$REPLAY" --video "$VIDEO" --title "MicroDuck · 4 steps x 50 mm" > "$OUT/render.log" 2>&1
echo "render rc=$?"
ls -l --time-style=+%H:%M "$VIDEO" 2>/dev/null
