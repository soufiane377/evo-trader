@echo off
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python is not installed. Get it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
echo Installing / checking packages...
python -m pip install -q -r requirements.txt
if not exist data\EURUSD_H1.csv python fetch_data.py
if not exist .env (
  if not exist .env.example goto run
  echo.
  echo No .env file yet. Copy .env.example to .env and paste your API key into it, then run this again.
  echo To test for free first, run:  start.bat --mock
  echo.
)
:run
python run.py %*
pause
