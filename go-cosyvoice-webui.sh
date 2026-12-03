#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cosy_root="${COSYVOICE_HOME:-$HOME/.local/share/voice-ai-studio/cosyvoice3}"
cosy_python="${COSYVOICE_PYTHON:-$cosy_root/venv/bin/python}"
if [[ ! -x "$cosy_python" || ! -f "$cosy_root/source/cosyvoice/cli/cosyvoice.py" || ! -f "$cosy_root/model/cosyvoice3.yaml" ]]; then
    echo "CosyVoice3 环境或权重缺失，请先运行 bash install-cosyvoice.sh。" >&2
    exit 1
fi

export GRADIO_ANALYTICS_ENABLED=False
exec "$cosy_python" -u "$repo_root/tools/cosyvoice3_webui.py" \
    --source "$cosy_root/source" --model "$cosy_root/model" "$@"
