@echo off
setlocal enabledelayedexpansion

REM Always work from the folder where this batch file lives
cd /d "%~dp0"

set "VENV_DIR=venv"
set "VENV_PY=%~dp0%VENV_DIR%\Scripts\python.exe"
set "PROXY_SCRIPT=ALPHA_ONE_PROXY.py"
set "SCRIPT=Brigid.py"

if not exist "%SCRIPT%" (
    echo [ERROR] Could not find %SCRIPT% in %cd%
    pause
    exit /b 1
)

if not exist "%PROXY_SCRIPT%" (
    echo [ERROR] Could not find %PROXY_SCRIPT% in %cd%
    pause
    exit /b 1
)

REM Check for Python
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    pause
    exit /b 1
)

REM Create venv if it doesn't already exist
if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo [INFO] Creating virtual environment in %VENV_DIR%...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [INFO] Virtual environment already exists.
)

REM Activate the virtual environment
echo [INFO] Activating virtual environment...
call "%VENV_DIR%\Scripts\activate.bat"

REM Always install/sync dependencies into the venv (even if venv already existed)
echo [INFO] Upgrading pip in venv...
"%VENV_PY%" -m pip install --upgrade pip

if exist "requirements.txt" (
    echo [INFO] Installing packages from requirements.txt into venv...
    "%VENV_PY%" -m pip install -r requirements.txt
) else (
    echo [INFO] Installing core dependencies into venv...
    "%VENV_PY%" -m pip install pygame pillow numpy sounddevice librosa faster-whisper httpx fastapi uvicorn requests websockets piper-tts ddgs
)

if errorlevel 1 (
    echo [ERROR] Package installation failed.
    pause
    exit /b 1
)

REM Ensure ddgs is installed in venv even when requirements.txt omits it
"%VENV_PY%" -c "from ddgs import DDGS" >nul 2>nul
if errorlevel 1 (
    echo [INFO] Installing ddgs into %VENV_DIR%...
    "%VENV_PY%" -m pip install --upgrade ddgs
    if errorlevel 1 (
        echo [ERROR] Failed to install ddgs.
        pause
        exit /b 1
    )
)

REM Ensure Piper TTS (venv\Scripts\piper.exe) is installed
if not exist "%VENV_DIR%\Scripts\piper.exe" (
    echo [INFO] Installing piper-tts to create %VENV_DIR%\Scripts\piper.exe...
    "%VENV_PY%" -m pip install --upgrade piper-tts
    if errorlevel 1 (
        echo [ERROR] Failed to install piper-tts.
        pause
        exit /b 1
    )
)

REM Verify imports inside the venv before launching windows
"%VENV_PY%" -c "import httpx, faster_whisper, pygame, fastapi, uvicorn, requests, websockets; from ddgs import DDGS; print('[OK] venv imports verified')"
if errorlevel 1 (
    echo [ERROR] Dependency verification failed inside %VENV_DIR%.
    pause
    exit /b 1
)

REM Spawn 2 new windows, each activating venv and running its script
echo [INFO] Launching %PROXY_SCRIPT% in a new window...
start "ALPHA_ONE_PROXY" cmd /k "cd /d "%~dp0" && call "%VENV_DIR%\Scripts\activate.bat" && python "%PROXY_SCRIPT%""

REM Brief pause so the proxy starts initializing before Brigid launches
timeout /t 2 /nobreak >nul

echo [INFO] Launching %SCRIPT% in a new window...
start "Brigid" cmd /k "cd /d "%~dp0" && call "%VENV_DIR%\Scripts\activate.bat" && python "%SCRIPT%""

echo [INFO] Both windows launched.
pause