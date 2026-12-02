#!/usr/bin/env bash
# 本地一键启动 Applio 歌声替换中文 WebUI（使用独立 Python 3.12 环境 Applio，默认端口 6969）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
APPLIO_DIR="$SCRIPT_DIR/applio"
cd "$APPLIO_DIR"

PORT="${APPLIO_PORT:-6969}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
    --port)
        PORT="$2"
        shift 2
        ;;
    --share)
        EXTRA_ARGS+=(--share)
        shift
        ;;
    *)
        EXTRA_ARGS+=("$1")
        shift
        ;;
    esac
done

PYTHON_BIN=""
if [[ "${CONDA_DEFAULT_ENV:-}" == "Applio" ]] && command -v python &>/dev/null; then
    PYTHON_BIN="$(command -v python)"
else
    for candidate in \
        "$HOME/.local/share/wsl-dev/toolchains/miniforge3/envs/Applio/bin/python" \
        "$HOME/.local/share/wsl-dev/conda-envs/Applio/bin/python" \
        "$HOME/miniforge3/envs/Applio/bin/python" \
        "$HOME/miniconda3/envs/Applio/bin/python" \
        "$HOME/anaconda3/envs/Applio/bin/python" \
        "/opt/miniforge/envs/Applio/bin/python" \
        "/opt/conda/envs/Applio/bin/python" \
        "$APPLIO_DIR/.venv/bin/python"; do
        if [[ -x "$candidate" ]]; then
            PYTHON_BIN="$candidate"
            export PATH="$(dirname "$candidate"):$PATH"
            break
        fi
    done
fi

if [[ -z "$PYTHON_BIN" ]]; then
    echo "[ERROR] 未找到独立 Conda 环境 Applio（Python 3.12）！"
    echo "[TIP] 请先执行: conda create -n Applio python=3.12 -y && conda activate Applio && bash applio/install_applio.sh --device CU128 --source HF-Mirror"
    exit 1
fi

export LD_LIBRARY_PATH="$(dirname "$PYTHON_BIN")/../lib:${LD_LIBRARY_PATH:-}"
export MPLBACKEND="Agg"
export GRADIO_ANALYTICS_ENABLED="False"

WSL_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo "[INFO] Python: $PYTHON_BIN"
echo "[INFO] Applio 歌声替换中文界面:"
echo "[INFO]   本机访问地址:         http://localhost:$PORT"
if [[ -n "$WSL_IP" ]]; then
    echo "[INFO]   Windows 宿主机直连地址: http://$WSL_IP:$PORT"
fi
exec "$PYTHON_BIN" -u app.py --port "$PORT" --server-name 0.0.0.0 "${EXTRA_ARGS[@]}"
