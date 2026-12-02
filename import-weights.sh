#!/usr/bin/env bash
# 一键将下载的权重 (.zip / 文件夹 / .ckpt / .pth) 归位到项目对应权重目录（支持直接粘贴 Windows 路径）
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
exec python3 "$SCRIPT_DIR/tools/import_local_weights.py" "$@"
