@echo off
echo ========================================
echo Launching Image Classifier GUI
echo ========================================
echo.

cd /d "%~dp0"

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Check if activation worked
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment!
    echo Make sure venv folder exists.
    pause
    exit /b 1
)

REM Run the GUI
echo Starting GUI application...
python predict_gui.py

REM Keep window open if there's an error
if errorlevel 1 (
    echo.
    echo ERROR: Failed to start GUI!
    pause
)




