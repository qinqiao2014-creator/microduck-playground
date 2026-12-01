#!/bin/bash
# Measure FSM success over N envs (statistics only, no video).
WALK="logs/rsl_rl/velocity_v4/2026-11-02_23-08-21_walk_stand_finetune/model_6798.pt"
CLIMB="$1"
STAND="logs/rsl_rl/velocity_v9/2026-11-03_21-35-33_v9_getup/model_4498.pt"
STEPS="${2:-4}"
.venv/Scripts/python.exe runs/fsm_stairs.py --walk "$WALK" --climb "$CLIMB" --standup "$STAND" \
  --terrain podium --n-steps "$STEPS" --riser 0.006 --envs 8 --episodes 2 --seconds 400 \
  --episode-seconds 40 --spawn-lo -0.16 --spawn-hi -0.12 \
  --heading-feed 0 --heading-kp 0.3 --stop-before 0.045 2>&1 | tail -40
