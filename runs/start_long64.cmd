@echo off
setlocal
cd /d D:\code\microduck-playground
set PYTHONPATH=D:/code/microduck-playground/src;D:/code/microduck-playground/experiments/desk-climb/training;D:/code/microduck-playground/experiments/desk-climb/source/src
set MICRODUCK_STAIR_EVAL_FREE_PHYS_MIB=1792
set ROOT=logs\rsl_rl\own_stair\transfer12\ray_64mm_longrun_20261112
set PREV=logs\rsl_rl\own_stair\transfer12\ray_60mm_longrun_20261111\rise_60mm
set BOOST=logs\rsl_rl\own_stair\transfer12\ray_60mm_longrun_20261111\rise_60mm
.venv\Scripts\python.exe -u runs\run_curriculum_height.py 64 %ROOT% ^
  %PREV%\block_012_first\model_26920.pt ^
  %PREV%\block_012_upper\model_27000.pt ^
  %BOOST%\block_011_first\model_26560.pt ^
  0.18 >> %ROOT%\longrun.out 2>&1
