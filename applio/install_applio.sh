#!/usr/bin/env bash
# Applio 歌声替换独立环境安装脚本（Python 3.12，与 GPTSoVITS Python 3.10 完全隔离）
# 用法：
#   bash applio/install_applio.sh --device CU128 --source HF
#   bash applio/install_applio.sh --device CU128 --source HF-Mirror
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "$SCRIPT_DIR"

DEVICE="CU128"
SOURCE="HF-Mirror"

while [[ $# -gt 0 ]]; do
    case "$1" in
    --device)
        DEVICE="$2"
        shift 2
        ;;
    --source)
        SOURCE="$2"
        shift 2
        ;;
    -h | --help)
        echo "用法: bash applio/install_applio.sh [--device CU128|CU126|CPU] [--source HF|HF-Mirror]"
        exit 0
        ;;
    *)
        echo "[ERROR] 未知参数: $1"
        exit 1
        ;;
    esac
done

echo "[INFO] Applio 安装配置: DEVICE=$DEVICE | SOURCE=$SOURCE"

# 1. 安装 Conda ffmpeg 与 portaudio（免 sudo，兼容 WSL2 与 Colab，修复 sounddevice 缺少 PortAudio 报错）
if command -v conda &>/dev/null; then
    echo "[INFO] 安装 Conda ffmpeg 与 portaudio..."
    conda install --yes --quiet -c conda-forge ffmpeg portaudio
fi

PYPI_INDEX="https://pypi.org/simple"
if [[ "$SOURCE" == "HF-Mirror" ]]; then
    PYPI_INDEX="https://mirrors.pku.edu.cn/pypi/simple"
    export HF_ENDPOINT="https://hf-mirror.com"
fi

case "$DEVICE" in
CU128)
    TORCH_INDEX="https://download.pytorch.org/whl/cu128"
    if [[ "$SOURCE" == "HF-Mirror" ]]; then
        TORCH_INDEX="https://mirrors.nju.edu.cn/pytorch/whl/cu128"
    fi
    ;;
CU126)
    TORCH_INDEX="https://download.pytorch.org/whl/cu126"
    if [[ "$SOURCE" == "HF-Mirror" ]]; then
        TORCH_INDEX="https://mirrors.nju.edu.cn/pytorch/whl/cu126"
    fi
    ;;
CPU)
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
    if [[ "$SOURCE" == "HF-Mirror" ]]; then
        TORCH_INDEX="https://mirrors.nju.edu.cn/pytorch/whl/cpu"
    fi
    ;;
*)
    echo "[ERROR] 不支持的 --device: $DEVICE（可选 CU128 | CU126 | CPU）"
    exit 1
    ;;
esac

python -m pip install --upgrade pip setuptools wheel --index-url "$PYPI_INDEX"

echo "[INFO] 阶段 1/3：安装 PyTorch 2.11.0 ($DEVICE)..."
python -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url "$TORCH_INDEX" --extra-index-url "$PYPI_INDEX"

echo "[INFO] 阶段 2/3：安装 Applio 全部依赖 (requirements.txt)..."
python -m pip install -r requirements.txt --index-url "$PYPI_INDEX" --extra-index-url "$TORCH_INDEX"

# 2. 若克隆的仓库因零音频规则未提交静音模板 wav，自动本地生成纯静音模板文件（0 音频进 Git）
python - <<'PYMUTE'
import wave
from pathlib import Path

for group in ["mute", "mute_spin", "mute_spin-v2"]:
    for sr in [24000, 32000, 40000, 44100, 48000]:
        p = Path("logs") / group / "sliced_audios" / f"mute{sr}.wav"
        if not p.is_file():
            p.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(b"\x00\x00" * sr)
    p16 = Path("logs") / group / "sliced_audios_16k" / "mute.wav"
    if not p16.is_file():
        p16.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(p16), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 16000)
print("[OK] Applio 静音训练模板已就绪")
PYMUTE

# 3. 预下载 Applio 核心底模（contentvec / rmvpe / fcpe + 默认 48k HiFi-GAN 预训练模型，其余采样率训练时按需自动拉取）
echo "[INFO] 阶段 3/3：预下载 Applio 核心底模 (HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co})..."
python - <<'PYPRE'
import os, sys
sys.path.insert(0, os.getcwd())
from core import run_prerequisites_script
from rvc.lib.tools.prerequisites_download import ensure_pretrained
run_prerequisites_script(pretraineds_hifigan=False, models=True, exe=False)
ensure_pretrained("HiFi-GAN", 48000)
print("[SUCCESS] Applio 核心底模下载完成！")
PYPRE

echo "[SUCCESS] Applio 安装完成！"
