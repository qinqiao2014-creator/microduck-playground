@echo off
setlocal
set "PYTHONPATH=D:\code\microduck-playground\src;D:\code\microduck-playground\experiments\desk-climb\training;D:\code\microduck-playground\experiments\desk-climb\source\src"
cd /d D:\code\microduck-playground
set "R=logs\rsl_rl\own_stair\transfer12\fixed_ppo_path2_20261107"

rem --- single instance guard: skip when a watchdog is already alive ---
powershell -NoProfile -Command "$p = Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*watch_fixed_ppo*' }; if ($p) { exit 1 } else { exit 0 }"
if errorlevel 1 (
  echo [%date% %time%] watchdog already running; supervisor skips this tick>>"%R%\watch\supervisor.log"
  exit /b 0
)

echo [%date% %time%] watchdog starting>>"%R%\watch\supervisor.log"
.venv\Scripts\python.exe -u runs\watch_fixed_ppo.py --run %R% --interval 30 --autoresume --followup-step 8 --max-followups 500 --max-recoveries 200 --max-hours 2000 >>"%R%\watch\watchdog.log" 2>&1
echo [%date% %time%] watchdog exited code=%errorlevel%>>"%R%\watch\supervisor.log"
