@echo off
setlocal
cd /d D:\code\microduck-playground
set PYTHONPATH=D:/code/microduck-playground/src;D:/code/microduck-playground/experiments/desk-climb/training;D:/code/microduck-playground/experiments/desk-climb/source/src
set MICRODUCK_STAIR_EVAL_FREE_PHYS_MIB=1792
set JOB=logs\rsl_rl\own_stair\transfer12\ray_80_height_curriculum_20261109
.venv\Scripts\python.exe -u runs\keep_22mm_until_pass.py >> %JOB%\keeper_22mm.out 2>&1
