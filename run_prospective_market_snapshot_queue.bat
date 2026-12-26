@echo off
setlocal
cd /d "%~dp0data"
"%~dp0.venv\Scripts\python.exe" prospective_market_snapshot_runner.py
set "snapshot_exit=%errorlevel%"
"%~dp0.venv\Scripts\python.exe" prospective_market_decision_queue.py
set "decision_exit=%errorlevel%"
if not "%snapshot_exit%"=="0" exit /b %snapshot_exit%
exit /b %decision_exit%
