#!/usr/bin/env bash
# 本地一键启动中文推理 WebUI（支持 WSL2 / Linux，自动识别 Conda 环境 GPTSoVITS）
# 用法：
#   bash go-infer-webui.sh                                        # 启动标准中文推理 WebUI (127.0.0.1:9872)
#   bash go-infer-webui.sh --fast                                 # 启动并行加速版推理 WebUI
#   bash go-infer-webui.sh --gpt path/to.ckpt --sovits path/to.pth # 指定初始加载的本地权重
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "$SCRIPT_DIR"

USE_FAST=false
GPT_PATH_ARG=""
SOVITS_PATH_ARG=""
PORT="${infer_ttswebui:-9872}"

while [[ $# -gt 0 ]]; do
    case "$1" in
    --fast)
        USE_FAST=true
        shift
        ;;
    --gpt)
        GPT_PATH_ARG="$2"
        shift 2
        ;;
    --sovits)
        SOVITS_PATH_ARG="$2"
        shift 2
        ;;
    --port)
        PORT="$2"
        shift 2
        ;;
    -h | --help)
        echo "用法: bash go-infer-webui.sh [--fast] [--gpt <ckpt路径>] [--sovits <pth路径>] [--port 9872]"
        exit 0
        ;;
    *)
        echo "[ERROR] 未知参数: $1"
        exit 1
        ;;
    esac
done

# 自动寻找 GPTSoVITS Conda 环境或当前激活的 Python
PYTHON_BIN=""
if [[ "${CONDA_DEFAULT_ENV:-}" == "GPTSoVITS" ]] && command -v python &>/dev/null; then
    PYTHON_BIN="$(command -v python)"
else
    for candidate in \
        "$HOME/.local/share/wsl-dev/toolchains/miniforge3/envs/GPTSoVITS/bin/python" \
        "$HOME/.local/share/wsl-dev/conda-envs/GPTSoVITS/bin/python" \
        "$HOME/miniforge3/envs/GPTSoVITS/bin/python" \
        "$HOME/miniconda3/envs/GPTSoVITS/bin/python" \
        "$HOME/anaconda3/envs/GPTSoVITS/bin/python" \
        "/opt/miniforge/envs/GPTSoVITS/bin/python" \
        "/opt/conda/envs/GPTSoVITS/bin/python"; do
        if [[ -x "$candidate" ]]; then
            PYTHON_BIN="$candidate"
            export PATH="$(dirname "$candidate"):$PATH"
            break
        fi
    done
fi

if [[ -z "$PYTHON_BIN" ]]; then
    if command -v conda &>/dev/null; then
        CONDA_BASE="$(conda info --base)"
        if [[ -x "$CONDA_BASE/envs/GPTSoVITS/bin/python" ]]; then
            PYTHON_BIN="$CONDA_BASE/envs/GPTSoVITS/bin/python"
            export PATH="$(dirname "$PYTHON_BIN"):$PATH"
        fi
    fi
fi

if [[ -z "$PYTHON_BIN" ]]; then
    echo "[ERROR] 未找到 Conda 环境 GPTSoVITS！请先按 docs/cn/本地权重推理教程.md 创建环境并执行 install.sh。"
    exit 1
fi

export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/GPT_SoVITS:${PYTHONPATH:-}"
export language="${language:-zh_CN}"
export is_share="${is_share:-False}"
export is_half="${is_half:-True}"
export infer_ttswebui="$PORT"
export GRADIO_SERVER_NAME="${GRADIO_SERVER_NAME:-0.0.0.0}"
export MPLBACKEND="Agg"
export GRADIO_ANALYTICS_ENABLED="False"

if [[ -n "$GPT_PATH_ARG" ]]; then
    export gpt_path="$GPT_PATH_ARG"
fi
if [[ -n "$SOVITS_PATH_ARG" ]]; then
    export sovits_path="$SOVITS_PATH_ARG"
fi

TARGET_SCRIPT="GPT_SoVITS/inference_webui.py"
if [[ "$USE_FAST" = true ]]; then
    TARGET_SCRIPT="GPT_SoVITS/inference_webui_fast.py"
fi

WSL_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo "[INFO] Python: $PYTHON_BIN"
echo "[INFO] 本机访问地址:         http://localhost:$PORT"
if [[ -n "$WSL_IP" ]]; then
    echo "[INFO] Windows 宿主机直连地址: http://$WSL_IP:$PORT"
fi
exec "$PYTHON_BIN" -u "$TARGET_SCRIPT" zh_CN
