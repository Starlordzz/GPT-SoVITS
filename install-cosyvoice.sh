#!/usr/bin/env bash
set -euo pipefail

cosy_root="${COSYVOICE_HOME:-$HOME/.local/share/voice-ai-studio/cosyvoice3}"
source_dir="$cosy_root/source"
source_revision=074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc
seed_python="${COSYVOICE_BOOTSTRAP_PYTHON:-python3.10}"

if ! command -v "$seed_python" >/dev/null; then
    seed_python="$HOME/.local/share/wsl-dev/toolchains/miniforge3/envs/GPTSoVITS/bin/python"
fi
if ! command -v "$seed_python" >/dev/null || ! "$seed_python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 10))'; then
    echo "需要 Python 3.10。可通过 COSYVOICE_BOOTSTRAP_PYTHON 指定解释器。" >&2
    exit 1
fi

mkdir -p "$cosy_root"
if [[ ! -d "$source_dir/.git" ]]; then
    git clone https://github.com/FunAudioLLM/CosyVoice.git "$source_dir"
fi
if ! git -C "$source_dir" cat-file -e "$source_revision^{commit}"; then
    git -C "$source_dir" fetch origin "$source_revision"
fi
git -C "$source_dir" checkout --detach "$source_revision"
git -C "$source_dir" submodule update --init --recursive

if [[ ! -x "$cosy_root/venv/bin/python" ]]; then
    "$seed_python" -m venv "$cosy_root/venv"
fi
cosy_python="$cosy_root/venv/bin/python"
"$cosy_python" -m pip install --upgrade pip
"$cosy_python" -m pip install --timeout 60 --extra-index-url https://download.pytorch.org/whl/cu126 \
    torch==2.6.0+cu126 torchaudio==2.6.0+cu126
"$cosy_python" -m pip install "setuptools<81" wheel
"$cosy_python" -m pip install --timeout 60 --no-build-isolation openai-whisper==20250625
"$cosy_python" -m pip install --timeout 60 \
    conformer==0.3.2 diffusers==0.31.0 einops gdown==5.1.0 gradio==5.49.1 "huggingface_hub>=0.34,<1" \
    hydra-core==1.3.2 HyperPyYAML==1.2.3 inflect==7.3.1 librosa==0.10.2 \
    lightning==2.2.4 matplotlib==3.7.5 modelscope==1.20.0 numpy==1.26.4 \
    omegaconf==2.3.0 onnxruntime==1.20.1 pyarrow==18.1.0 \
    pyworld==0.3.4 soundfile==0.12.1 transformers==4.51.3 wetext==0.0.9 wget==3.2 x-transformers==2.11.24

"$cosy_python" - "$cosy_root/model" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
    revision="29e01c4e8d000f4bcd70751be16fa94bf3d85a18",
    local_dir=sys.argv[1],
    allow_patterns=[
        "CosyVoice-BlankEN/*", "cosyvoice3.yaml", "llm.pt", "flow.pt",
        "hift.pt", "campplus.onnx", "speech_tokenizer_v3.onnx",
    ],
    max_workers=4,
)
PY
