@echo off
setlocal
cd /d "%~dp0"

REM --- Activate venv (checks both "venv" and ".venv") ---
if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
) else if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else (
    echo [ERROR] Could not find a virtual environment folder ^(venv or .venv^).
    pause
    exit /b 1
)

echo.
echo --- Installing / verifying PyInstaller in venv ---
python -m pip install --upgrade PyInstaller
if errorlevel 1 (
    echo [ERROR] Failed to install PyInstaller.
    pause
    exit /b 1
)

echo.
echo --- Building Brigid.exe and ALPHA_ONE_PROXY.exe ---
python build_exes.py
if errorlevel 1 (
    echo [ERROR] build_exes.py failed.
    pause
    exit /b 1
)

echo.
echo --- Launching ALPHA_ONE_PROXY.exe and Brigid.exe ---
if exist "ALPHA_ONE_PROXY.exe" (
    start "" "ALPHA_ONE_PROXY.exe"
) else (
    echo [ERROR] ALPHA_ONE_PROXY.exe was not found.
    pause
    exit /b 1
)

timeout /t 2 /nobreak >nul

if exist "Brigid.exe" (
    start "" "Brigid.exe"
) else (
    echo [ERROR] Brigid.exe was not found.
    pause
    exit /b 1
)

echo.
echo Done!
endlocal