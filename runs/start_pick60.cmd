@echo off
setlocal
cd /d D:\code\microduck-playground
set PYTHONPATH=D:/code/microduck-playground/src;D:/code/microduck-playground/experiments/desk-climb/training;D:/code/microduck-playground/experiments/desk-climb/source/src
set MICRODUCK_STAIR_EVAL_FREE_PHYS_MIB=1792
.venv\Scripts\python.exe -u runs\pick_60_best.py >> logs\rsl_rl\own_stair\transfer12\ray_60mm_push_20261110\pick_best.out 2>&1
