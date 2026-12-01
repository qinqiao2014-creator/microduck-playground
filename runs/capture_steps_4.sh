#!/usr/bin/env bash
# Capture one passing 4-step rollout and render it to mp4.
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
REPLAY=$OUT/replay_steps4.pt
VIDEO=D:/code/microduck-notes/videos/microduck_4steps_38mm.mp4

.venv/Scripts/python.exe -u runs/run_ray_stairs.py \
  --walk "$WALK" --climb "$CLIMB" --upper "$UPPER" --exit-policy "$EXIT" \
  --out "$OUT/capture4" --riser .038 --steps 4 --seconds 30 \
  --envs 128 --seed 620117 --climb-goal-features --climb-speed .17 \
  --upper-climb-speed .13 --position-brake-time .13 --exit-accel .18 \
  --capture "$REPLAY" > "$OUT/capture4.log" 2>&1
echo "capture rc=$?"
grep "RAY_ROUTE" "$OUT/capture4.log" | tail -1 | .venv/Scripts/python.exe -c "
import sys,json
d=json.loads(sys.stdin.read().split('RAY_ROUTE ',1)[1])
print('walked', d['walked_on_platform'], '/', d['episodes'], '| stood', d['stood_by_level'])
"
.venv/Scripts/python.exe -c "
import torch
t=torch.load(r'$REPLAY', weights_only=True, map_location='cpu')
print('replay frames', len(t['qpos']), '| row', t['row'], '| stood', t['stood'], '| passed', t['passed'], '| steps', t['steps'])
"
.venv/Scripts/python.exe -u runs/render_ray_stairs_replay.py \
  "$REPLAY" --video "$VIDEO" --title "MicroDuck · 4 steps x 38 mm" > "$OUT/render4.log" 2>&1
echo "render rc=$?"
tail -3 "$OUT/render4.log"
ls -l --time-style=+%H:%M "$VIDEO" 2>/dev/null
