@echo off
chcp 65001 >nul
set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%\applio"

set "MPLBACKEND=Agg"
set "GRADIO_ANALYTICS_ENABLED=False"

if exist "%SCRIPT_DIR%\applio\.venv\Scripts\python.exe" (
    echo [INFO] 使用 applio\.venv 启动 Applio 歌声替换中文界面: http://localhost:6969
    "%SCRIPT_DIR%\applio\.venv\Scripts\python.exe" -u app.py --port 6969 --server-name 0.0.0.0 --open
    goto :end
)

where conda >nul 2>nul
if %errorlevel%==0 (
    echo [INFO] 使用 Conda 环境 Applio 启动 Applio 歌声替换中文界面: http://localhost:6969
    call conda activate Applio
    python -u app.py --port 6969 --server-name 0.0.0.0 --open
    goto :end
)

echo [INFO] 使用当前 Python 启动 Applio 歌声替换中文界面: http://localhost:6969
python -u app.py --port 6969 --server-name 0.0.0.0 --open

:end
pause
