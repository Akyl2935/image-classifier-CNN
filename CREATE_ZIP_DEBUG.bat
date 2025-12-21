@echo off
echo ========================================
echo Creating Submission Zip - DEBUG MODE
echo ========================================
echo.

cd /d "%~dp0"

echo Current directory:
cd
echo.

echo Checking if folders exist:
if exist "src" (echo [OK] src folder exists) else (echo [ERROR] src folder NOT FOUND!)
if exist "models" (echo [OK] models folder exists) else (echo [ERROR] models folder NOT FOUND!)
echo.

echo Running Python script...
python create_submission_zip.py

echo.
echo ========================================
if exist "Akyl_Abdrakhmanov_41984_DL_Lab01.zip" (
    echo [OK] Zip file created!
    echo Checking contents...
    python -c "import zipfile; z=zipfile.ZipFile('Akyl_Abdrakhmanov_41984_DL_Lab01.zip'); files=[f for f in z.namelist()]; print(f'Total files: {len(files)}'); src_files=[f for f in files if f.startswith('src/')]; models_files=[f for f in files if f.startswith('models/')]; print(f'src/ files: {len(src_files)}'); [print(f'  - {f}') for f in src_files[:5]]; print(f'models/ files: {len(models_files)}'); [print(f'  - {f}') for f in models_files[:5]]"
) else (
    echo [ERROR] Zip file was NOT created!
)
echo ========================================
pause

