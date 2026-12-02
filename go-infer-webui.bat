@echo off
chcp 65001 >nul
set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

set "PYTHONPATH=%SCRIPT_DIR%;%SCRIPT_DIR%\GPT_SoVITS;%PYTHONPATH%"
set "language=zh_CN"
set "is_share=False"
set "is_half=True"
set "infer_ttswebui=9872"
set "GRADIO_SERVER_NAME=127.0.0.1"
set "MPLBACKEND=Agg"
set "GRADIO_ANALYTICS_ENABLED=False"

if exist "%SCRIPT_DIR%\runtime\python.exe" (
    set "PATH=%SCRIPT_DIR%\runtime;%PATH%"
    echo [INFO] 使用整合包 Python 启动中文推理界面: http://localhost:9872
    "%SCRIPT_DIR%\runtime\python.exe" -I -u GPT_SoVITS\inference_webui.py zh_CN
    goto :end
)

where conda >nul 2>nul
if %errorlevel%==0 (
    echo [INFO] 使用 Conda 环境 GPTSoVITS 启动中文推理界面: http://localhost:9872
    call conda activate GPTSoVITS
    python -u GPT_SoVITS\inference_webui.py zh_CN
    goto :end
)

echo [INFO] 使用当前 PATH 中的 Python 启动中文推理界面: http://localhost:9872
python -u GPT_SoVITS\inference_webui.py zh_CN

:end
pause
