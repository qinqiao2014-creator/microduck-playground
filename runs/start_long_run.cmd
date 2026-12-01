@echo off
setlocal
set "PYTHONPATH=D:\code\microduck-playground\src;D:\code\microduck-playground\experiments\desk-climb\training;D:\code\microduck-playground\experiments\desk-climb\source\src"
cd /d D:\code\microduck-playground
set "R=logs\rsl_rl\own_stair\transfer12\fixed_ppo_path2_20261107"

rem --- single instance guard: skip when the orchestrator is already alive ---
powershell -NoProfile -Command "$p = Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*continue_fixed_stair_ppo*' }; if ($p) { exit 1 } else { exit 0 }"
if errorlevel 1 (
  echo [%date% %time%] orchestrator already running; supervisor skips this tick>>"%R%\watch\supervisor.log"
  exit /b 0
)

if exist "%R%\verified.json" (
  echo [%date% %time%] verified.json present; nothing to do>>"%R%\watch\supervisor.log"
  exit /b 0
)

echo [%date% %time%] orchestrator starting>>"%R%\watch\supervisor.log"
.venv\Scripts\python.exe -u runs\continue_fixed_stair_ppo.py --out %R% --video C:/Users/A/.codex/visualizations/2026/11/06/01a1aeec-627e-7712-a240-e20df0160fc7/microduck-verified-two-steps-12mm.mp4 --first logs\rsl_rl\own_stair\path2\h12c2_first\model_40.pt --upper logs\rsl_rl\own_stair\path2\h12c2_upper\model_120.pt --rounds 200 >> runs\goal_fixed_ppo_r2.log 2>&1
echo [%date% %time%] orchestrator exited code=%errorlevel%>>"%R%\watch\supervisor.log"
