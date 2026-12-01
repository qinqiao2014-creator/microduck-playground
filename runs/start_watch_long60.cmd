@echo off
setlocal
cd /d D:\code\microduck-playground
.venv\Scripts\python.exe -u runs\watch_long60.py >> logs\rsl_rl\own_stair\transfer12\ray_60mm_longrun_20261111\watch_long60.out 2>&1
