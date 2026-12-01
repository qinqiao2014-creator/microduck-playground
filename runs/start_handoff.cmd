@echo off
setlocal
set "PYTHONPATH=D:\code\microduck-playground\src;D:\code\microduck-playground\experiments\desk-climb\training;D:\code\microduck-playground\experiments\desk-climb\source\src"
cd /d D:\code\microduck-playground
set "R=logs\rsl_rl\own_stair\transfer12\handoff_ppo_20261108"

rem --- single instance guard: only this run's orchestrator counts (other experiments run in parallel) ---
powershell -NoProfile -Command "$p = Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*continue_fixed_stair_ppo*' -and $_.CommandLine -like '*handoff_ppo_20261108*' }; if ($p) { exit 1 } else { exit 0 }"
if errorlevel 1 (
  echo [%date% %time%] handoff orchestrator already running; supervisor skips this tick>>"%R%\watch\supervisor.log"
  exit /b 0
)

if exist "%R%\verified.json" (
  echo [%date% %time%] verified.json present; nothing to do>>"%R%\watch\supervisor.log"
  exit /b 0
)

echo [%date% %time%] handoff orchestrator starting>>"%R%\watch\supervisor.log"
.venv\Scripts\python.exe -u runs\continue_fixed_stair_ppo.py --out %R% --video C:/Users/A/.codex/visualizations/2026/11/06/01a1aeec-627e-7712-a240-e20df0160fc7/microduck-handoff-ppo-verified.mp4 --first logs\rsl_rl\own_stair\transfer12\fixed_ppo_path2_20261107\fixed_0049_first\model_1840.pt --upper logs\rsl_rl\own_stair\transfer12\fixed_ppo_path2_20261107\fixed_0049_upper\model_1920.pt --rounds 24 --refresh-handoffs >> runs\goal_handoff.log 2>&1
echo [%date% %time%] handoff orchestrator exited code=%errorlevel%>>"%R%\watch\supervisor.log"
