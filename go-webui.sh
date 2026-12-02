#!/usr/bin/env bash
# 本地一键启动完整 GPT-SoVITS 中文主 WebUI（预处理 UVR5 / 切分 / 降噪 / ASR / 打标 / 训练 / 推理 + Tab 2 RVC 入口）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "$SCRIPT_DIR"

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
    echo "[ERROR] 未找到 Conda 环境 GPTSoVITS！请先创建环境并运行 bash install.sh --device CU126 --source ModelScope --download-uvr5。"
    exit 1
fi

export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/GPT_SoVITS:${PYTHONPATH:-}"
export language="${language:-zh_CN}"
export is_share="${is_share:-False}"
export is_half="${is_half:-True}"
export MPLBACKEND="Agg"
export GRADIO_ANALYTICS_ENABLED="False"

WSL_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo "[INFO] Python: $PYTHON_BIN"
echo "[INFO] 完整 GPT-SoVITS 主界面（预处理/训练/推理/RVC）:"
echo "[INFO]   本机访问地址:         http://localhost:9874"
if [[ -n "$WSL_IP" ]]; then
    echo "[INFO]   Windows 宿主机直连地址: http://$WSL_IP:9874"
fi
exec "$PYTHON_BIN" -u webui.py zh_CN
