@echo off
chcp 65001 >nul
set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%\rvc"

set "language=zh_CN"
set "MPLBACKEND=Agg"
set "GRADIO_ANALYTICS_ENABLED=False"

if exist "%SCRIPT_DIR%\rvc\.venv\Scripts\python.exe" (
    echo [INFO] 使用 rvc\.venv 启动 RVC 歌声替换中文界面: http://localhost:7865
    "%SCRIPT_DIR%\rvc\.venv\Scripts\python.exe" -u webui.py --port 7865
    goto :end
)

where conda >nul 2>nul
if %errorlevel%==0 (
    echo [INFO] 使用 Conda 环境 RVC 启动 RVC 歌声替换中文界面: http://localhost:7865
    call conda activate RVC
    python -u webui.py --port 7865
    goto :end
)

echo [INFO] 使用当前 Python 启动 RVC 歌声替换中文界面: http://localhost:7865
python -u webui.py --port 7865

:end
pause
