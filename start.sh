#!/usr/bin/env bash
# Voice AI Studio 统一公共入口（支持 Web 控制台 + 命令行快捷子命令）
# 用法：
#   bash start.sh               # 启动统一中文 Web 控制台（端口 7860，可一键管理 GPT-SoVITS 与 Applio）
#   bash start.sh --share       # 启动统一 Web 控制台并生成 Gradio 公网链接（可穿透 TUN 代理）
#   bash start.sh gsv           # 直接启动完整版 GPT-SoVITS（端口 9874）
#   bash start.sh infer         # 直接启动 GPT-SoVITS 纯推理（端口 9872）
#   bash start.sh applio        # 直接启动 Applio 歌声替换（端口 6969）
#   bash start.sh cosyvoice     # 直接启动 CosyVoice3 0.5B（端口 7866）
#   bash start.sh import <路径>  # 一键归位本地权重文件
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "$SCRIPT_DIR"

SUBCMD="${1:-}"
case "$SUBCMD" in
gsv | full | webui)
    shift
    exec bash "$SCRIPT_DIR/go-webui.sh" "$@"
    ;;
infer | tts)
    shift
    exec bash "$SCRIPT_DIR/go-infer-webui.sh" "$@"
    ;;
applio | svc | sing)
    shift
    exec bash "$SCRIPT_DIR/go-applio-webui.sh" "$@"
    ;;
cosyvoice | cosyvoice3)
    shift
    exec bash "$SCRIPT_DIR/go-cosyvoice-webui.sh" "$@"
    ;;
import | weights)
    shift
    exec bash "$SCRIPT_DIR/import-weights.sh" "$@"
    ;;
separate | uvr | batch-songs)
    shift
    # 复用下方找到的 GPTSoVITS Python 直接运行批量歌曲三步分离
    RUN_BATCH_SEPARATE="1"
    ;;
-h | --help | help)
    cat <<'EOF'
Voice AI Studio 统一公共入口：
  bash start.sh                 启动统一中文 Web 控制台（默认端口 7860）
  bash start.sh --share         启动统一 Web 控制台并生成 Gradio 公网链接
  bash start.sh --port 7861     指定控制中心端口
  bash start.sh separate ...    命令行批量歌曲三步提取（BS-Roformer -> HP5 -> FoxJoy 去混响）
  bash start.sh gsv             直接启动完整版 GPT-SoVITS（预处理/训练/推理，9874）
  bash start.sh infer           直接启动 GPT-SoVITS 纯推理（9872）
  bash start.sh applio          直接启动 Applio 歌声替换（6969）
  bash start.sh cosyvoice       直接启动 CosyVoice3 0.5B 本地推理（7866）
  bash install-cosyvoice.sh     安装 CosyVoice3 独立环境与权重
  bash start.sh import <路径>   一键归位本地 .zip / .ckpt / .pth 权重
EOF
    exit 0
    ;;
esac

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

export MPLBACKEND="Agg"
export GRADIO_ANALYTICS_ENABLED="False"
if [[ "${RUN_BATCH_SEPARATE:-0}" == "1" ]]; then
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/tools/uvr5/batch_song_pipeline.py" "$@"
fi
exec "$PYTHON_BIN" -u "$SCRIPT_DIR/studio.py" "$@"
