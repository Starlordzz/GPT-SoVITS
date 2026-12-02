@echo off
chcp 65001 >nul
set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

set "MPLBACKEND=Agg"
set "GRADIO_ANALYTICS_ENABLED=False"

if exist "%SCRIPT_DIR%\runtime\python.exe" (
    set "PATH=%SCRIPT_DIR%\runtime;%PATH%"
    "%SCRIPT_DIR%\runtime\python.exe" -I -u studio.py %*
    goto :end
)

where conda >nul 2>nul
if %errorlevel%==0 (
    call conda activate GPTSoVITS
    python -u studio.py %*
    goto :end
)

python -u studio.py %*

:end
pause
