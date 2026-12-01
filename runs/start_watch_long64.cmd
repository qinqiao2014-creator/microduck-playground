@echo off
setlocal
cd /d D:\code\microduck-playground
.venv\Scripts\python.exe -u runs\watch_height.py 64 logs\rsl_rl\own_stair\transfer12\ray_64mm_longrun_20261112 runs\start_long64.cmd >> logs\rsl_rl\own_stair\transfer12\ray_64mm_longrun_20261112\watch_long64.out 2>&1
