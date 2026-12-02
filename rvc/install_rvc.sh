#!/usr/bin/env bash
# RVC 歌声替换独立环境安装脚本（Python 3.12，与 GPTSoVITS Python 3.10 环境完全隔离）
# 用法：
#   bash rvc/install_rvc.sh --device CU128 --source HF [--download-pymss]
#   bash rvc/install_rvc.sh --device CU128 --source HF-Mirror [--download-pymss]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "$SCRIPT_DIR"

DEVICE="CU128"
SOURCE="HF"
DOWNLOAD_PYMSS=false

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
    --download-pymss)
        DOWNLOAD_PYMSS=true
        shift
        ;;
    -h | --help)
        echo "用法: bash rvc/install_rvc.sh [--device CU128|CU118|CPU] [--source HF|HF-Mirror] [--download-pymss]"
        exit 0
        ;;
    *)
        echo "[ERROR] 未知参数: $1"
        exit 1
        ;;
    esac
done

echo "[INFO] RVC 安装配置: DEVICE=$DEVICE | SOURCE=$SOURCE | DOWNLOAD_PYMSS=$DOWNLOAD_PYMSS"

# 1. 安装 FFmpeg（Conda 环境内）
if command -v conda &>/dev/null; then
    echo "[INFO] 安装 Conda ffmpeg..."
    conda install --yes --quiet -c conda-forge ffmpeg
fi

# 2. 两阶段安装 PyTorch 与项目依赖（保留官方已验证版本窗口）
python -m pip install --upgrade "pip>=24.0" "setuptools>=75.0,<81" "wheel>=0.45,<1"

PYPI_INDEX="https://pypi.org/simple"
if [[ "$SOURCE" == "HF-Mirror" ]]; then
    PYPI_INDEX="https://mirrors.pku.edu.cn/pypi/simple"
fi

case "$DEVICE" in
CU128)
    TORCH_SPEC="torch==2.7.1+cu128 torchaudio==2.7.1+cu128"
    TORCH_INDEX="https://download.pytorch.org/whl/cu128"
    REQ_FILE="requirments_cu128_py312.txt"
    if [[ "$SOURCE" == "HF-Mirror" ]]; then
        TORCH_INDEX="https://mirrors.nju.edu.cn/pytorch/whl/cu128"
    fi
    ;;
CU118)
    TORCH_SPEC="torch==2.7.1+cu118 torchaudio==2.7.1+cu118"
    TORCH_INDEX="https://download.pytorch.org/whl/cu118"
    REQ_FILE="requirments_cu118_py312.txt"
    if [[ "$SOURCE" == "HF-Mirror" ]]; then
        TORCH_INDEX="https://mirrors.nju.edu.cn/pytorch/whl/cu118"
    fi
    ;;
CPU)
    TORCH_SPEC="torch==2.7.1 torchaudio==2.7.1"
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
    REQ_FILE="requirments_cpu_py312.txt"
    if [[ "$SOURCE" == "HF-Mirror" ]]; then
        TORCH_INDEX="https://mirrors.nju.edu.cn/pytorch/whl/cpu"
    fi
    ;;
*)
    echo "[ERROR] 不支持的 --device: $DEVICE（可选 CU128 | CU118 | CPU）"
    exit 1
    ;;
esac

echo "[INFO] 阶段 1/2：安装 $TORCH_SPEC ..."
# shellcheck disable=SC2086
python -m pip install $TORCH_SPEC --index-url "$TORCH_INDEX" --extra-index-url "$PYPI_INDEX"

echo "[INFO] 阶段 2/2：安装 RVC 依赖 ($REQ_FILE)..."
TMP_REQ="/tmp/rvc_requirements_clean.txt"
grep -v '^--index-url' "$REQ_FILE" > "$TMP_REQ"
python -m pip install -r "$TMP_REQ" --index-url "$PYPI_INDEX"
rm -f "$TMP_REQ"

python -m pip install -q "huggingface_hub>=0.25.0,<2.0" --index-url "$PYPI_INDEX"

# 3. 下载 RVC 核心底模（hubert_base / rmvpe / pretrained_v2 / mute / 可选 pymss_weights）
if [[ "$SOURCE" == "HF-Mirror" ]]; then
    export HF_ENDPOINT="https://hf-mirror.com"
fi

echo "[INFO] 正在下载 RVC 底模与音高模型 (HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co})..."
python - <<PYDL
import os
import zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

repo_id = "lj1995/VoiceConversionWebUI"
download_pymss = "${DOWNLOAD_PYMSS}" == "true"

if not Path("assets/hubert_base/pytorch_model.bin").is_file():
    print("[DL] hubert_base/* ...")
    snapshot_download(repo_id=repo_id, revision="main", allow_patterns=["hubert_base/*"], local_dir="assets")
else:
    print("[SKIP] assets/hubert_base 已存在")

if not Path("assets/rmvpe/rmvpe.pt").is_file():
    print("[DL] rmvpe.pt ...")
    Path("assets/rmvpe").mkdir(parents=True, exist_ok=True)
    hf_hub_download(repo_id=repo_id, revision="main", filename="rmvpe.pt", local_dir="assets/rmvpe")
else:
    print("[SKIP] assets/rmvpe/rmvpe.pt 已存在")

if not Path("assets/pretrained_v2/f0G48k.pth").is_file():
    print("[DL] pretrained_v2/* ...")
    snapshot_download(repo_id=repo_id, revision="main", allow_patterns=["pretrained_v2/*"], local_dir="assets")
else:
    print("[SKIP] assets/pretrained_v2 已存在")

if not Path("logs/mute").is_dir() or not any(Path("logs/mute").iterdir()):
    print("[DL] mute.zip ...")
    Path(".model-downloads").mkdir(parents=True, exist_ok=True)
    mute_zip = hf_hub_download(repo_id=repo_id, revision="main", filename="mute.zip", local_dir=".model-downloads")
    Path("logs").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(mute_zip, "r") as zf:
        zf.extractall("logs")
else:
    print("[SKIP] logs/mute 已存在")

if download_pymss:
    if not Path("assets/pymss_weights").is_dir() or len([p for p in Path("assets/pymss_weights").iterdir() if p.name != ".gitignore"]) == 0:
        print("[DL] pymss_weights/* ...")
        snapshot_download(repo_id=repo_id, revision="main", allow_patterns=["pymss_weights/*"], local_dir="assets")
    else:
        print("[SKIP] assets/pymss_weights 已存在")

Path("assets/weights").mkdir(parents=True, exist_ok=True)
Path("assets/indices").mkdir(parents=True, exist_ok=True)
print("[SUCCESS] RVC 模型下载完毕！")
PYDL

echo "[SUCCESS] RVC 安装完成！"
