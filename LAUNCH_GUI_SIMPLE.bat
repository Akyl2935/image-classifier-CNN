@echo off
REM Simple launcher - activates venv and runs GUI

cd /d "%~dp0"
echo Activating virtual environment...
call venv\Scripts\activate.bat
echo.
echo Launching GUI...
python predict_gui.py
pause




