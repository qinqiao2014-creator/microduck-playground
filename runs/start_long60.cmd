@echo off
setlocal
cd /d D:\code\microduck-playground
set PYTHONPATH=D:/code/microduck-playground/src;D:/code/microduck-playground/experiments/desk-climb/training;D:/code/microduck-playground/experiments/desk-climb/source/src
set MICRODUCK_STAIR_EVAL_FREE_PHYS_MIB=1792
set ROOT=logs\rsl_rl\own_stair\transfer12\ray_60mm_longrun_20261111
.venv\Scripts\python.exe -u runs\run_curriculum60_longrun.py %ROOT% 0.18 >> %ROOT%\longrun.out 2>&1
