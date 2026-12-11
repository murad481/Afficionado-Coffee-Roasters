@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto :error
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto :error
pip install -r requirements.txt
if errorlevel 1 goto :error
echo.
echo Setup complete. Run run_dashboard.bat to start the app.
pause
exit /b 0
:error
echo Setup failed. Read the error above and check your Python installation/internet connection.
pause
exit /b 1
