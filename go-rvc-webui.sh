#!/usr/bin/env bash
# 本地一键启动 RVC 歌声替换中文 WebUI（使用独立 Python 3.12 环境 RVC，默认端口 7865）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RVC_DIR="$SCRIPT_DIR/rvc"
cd "$RVC_DIR"

PORT="${RVC_PORT:-7865}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
    --port)
        PORT="$2"
        shift 2
        ;;
    --share | --colab)
        EXTRA_ARGS+=(--colab)
        shift
        ;;
    *)
        EXTRA_ARGS+=("$1")
        shift
        ;;
    esac
done

PYTHON_BIN=""
if [[ "${CONDA_DEFAULT_ENV:-}" == "RVC" ]] && command -v python &>/dev/null; then
    PYTHON_BIN="$(command -v python)"
else
    for candidate in \
        "$HOME/.local/share/wsl-dev/toolchains/miniforge3/envs/RVC/bin/python" \
        "$HOME/.local/share/wsl-dev/conda-envs/RVC/bin/python" \
        "$HOME/miniforge3/envs/RVC/bin/python" \
        "$HOME/miniconda3/envs/RVC/bin/python" \
        "$HOME/anaconda3/envs/RVC/bin/python" \
        "/opt/miniforge/envs/RVC/bin/python" \
        "/opt/conda/envs/RVC/bin/python" \
        "$RVC_DIR/.venv/bin/python"; do
        if [[ -x "$candidate" ]]; then
            PYTHON_BIN="$candidate"
            export PATH="$(dirname "$candidate"):$PATH"
            break
        fi
    done
fi

if [[ -z "$PYTHON_BIN" ]]; then
    echo "[ERROR] 未找到独立 Conda 环境 RVC（Python 3.12）！"
    echo "[TIP] 请先执行: conda create -n RVC python=3.12 -y && conda activate RVC && bash rvc/install_rvc.sh --device CU128 --source HF"
    exit 1
fi

export language="${language:-zh_CN}"
export MPLBACKEND="Agg"
export GRADIO_ANALYTICS_ENABLED="False"

WSL_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo "[INFO] Python: $PYTHON_BIN"
echo "[INFO] RVC 歌声替换中文界面:"
echo "[INFO]   本机访问地址:         http://localhost:$PORT"
if [[ -n "$WSL_IP" ]]; then
    echo "[INFO]   Windows 宿主机直连地址: http://$WSL_IP:$PORT"
fi
exec "$PYTHON_BIN" -u webui.py --port "$PORT" --noautoopen "${EXTRA_ARGS[@]}"
