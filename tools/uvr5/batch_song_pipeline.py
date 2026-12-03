"""批量歌曲自定义工作流人声提取流水线（支持任意步数与每步自选 UVR5 模型）。

流程设计（按阶段批处理，每个模型整批只加载一次，阶段结束立即释放显存）：
- 默认 3 步工作流：
  1. model_bs_roformer_ep_317_sdr_12.9755：分离总人声 + 伴奏（伴奏保存至 <输出目录>/伴奏/）。
  2. HP5_only_main_vocal：对总人声去和声，仅保留主唱。
  3. onnx_dereverb_By_FoxJoy：对主唱去混响防电音，输出至 <输出目录>/主唱干声/。
- 工作流模式：通过 --steps 指定 1~N 步及每步使用的模型（BS-Roformer / Mel-Band Roformer /
  HP2 / HP3 / HP5 / FoxJoy / VR-DeEchoNormal / VR-DeEchoAggressive / VR-DeEchoDeReverb
  或自定义权重），第 1 步非人声轨保存至 <输出目录>/伴奏/，最后一步主轨保存至 <输出目录>/主唱干声/。

用法示例：
    python -u tools/uvr5/batch_song_pipeline.py --input-dir private_audio/songs
    python -u tools/uvr5/batch_song_pipeline.py --input-dir private_audio/songs --steps model_bs_roformer_ep_317_sdr_12.9755 HP5_only_main_vocal onnx_dereverb_By_FoxJoy VR-DeEchoAggressive
"""

from __future__ import annotations

import argparse
import atexit
import gc
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock

if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

REPO_ROOT = Path(__file__).resolve().parents[2]
UVR5_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(UVR5_DIR) not in sys.path:
    sys.path.insert(0, str(UVR5_DIR))

from tools.portable_runtime import FFMPEG_EXE, FFPROBE_EXE, activate as _activate_runtime

AUDIO_EXTS = {
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".ogg",
    ".aac",
    ".opus",
    ".wma",
    ".aiff",
    ".aif",
}

WEIGHT_ROOT = UVR5_DIR / "uvr5_weights"
STEP1_MODEL = "model_bs_roformer_ep_317_sdr_12.9755"
STEP2_MODEL = "HP5_only_main_vocal"
STEP3_MODEL = "onnx_dereverb_By_FoxJoy"
DEFAULT_WORKFLOW_STEPS = [STEP1_MODEL, STEP2_MODEL, STEP3_MODEL]

_HF_UVR5_BASE = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/uvr5_weights"
_GH_ROFORMER_BASE = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models"

WORKFLOW_MODEL_CATALOG: list[dict] = [
    {
        "name": "model_bs_roformer_ep_317_sdr_12.9755",
        "backend": "roformer",
        "rel_path": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "label": "BS-Roformer (SDR 12.9755 · 人声/伴奏分离首选)",
        "urls": [
            f"{_GH_ROFORMER_BASE}/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "https://huggingface.co/DeepBeepMeep/Wan2.1/resolve/main/roformer/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        ],
        "sha256": "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa",
        "expected_size": 639331213,
    },
    {
        "name": "model_bs_roformer_ep_368_sdr_12.9628",
        "backend": "roformer",
        "rel_path": "model_bs_roformer_ep_368_sdr_12.9628.ckpt",
        "label": "BS-Roformer (SDR 12.9628 · 人声/伴奏分离备选)",
        "urls": [f"{_GH_ROFORMER_BASE}/model_bs_roformer_ep_368_sdr_12.9628.ckpt"],
        "sha256": None,
        "expected_size": 639317465,
    },
    {
        "name": "model_mel_band_roformer_ep_3005_sdr_11.4360",
        "backend": "roformer",
        "rel_path": "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
        "label": "Mel-Band Roformer (SDR 11.4360 · 人声/伴奏分离备选)",
        "urls": [f"{_GH_ROFORMER_BASE}/model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt"],
        "sha256": None,
        "expected_size": 1007816988,
    },
    {
        "name": "HP2_all_vocals",
        "backend": "vr",
        "rel_path": "HP2_all_vocals.pth",
        "label": "HP2_all_vocals（保留全部人声 · 无和声清唱）",
        "urls": [f"{_HF_UVR5_BASE}/HP2_all_vocals.pth"],
        "sha256": "39796caa5db18d7f9382d8ac997ac967bfd85f7761014bb807d2543cc844ef05",
        "expected_size": None,
    },
    {
        "name": "HP3_all_vocals",
        "backend": "vr",
        "rel_path": "HP3_all_vocals.pth",
        "label": "HP3_all_vocals（保留全部人声 · 主唱保留更完整）",
        "urls": [f"{_HF_UVR5_BASE}/HP3_all_vocals.pth"],
        "sha256": "45e6b65199e781b4a6542002699be9f19cd3d1cb7d1558bc2bfbcd84674dfe28",
        "expected_size": None,
    },
    {
        "name": "HP5_only_main_vocal",
        "backend": "vr",
        "rel_path": "HP5_only_main_vocal.pth",
        "label": "HP5_only_main_vocal（去和声 · 仅保留主唱）",
        "urls": [f"{_HF_UVR5_BASE}/HP5_only_main_vocal.pth"],
        "sha256": "5908891829634926119720241e8573d97cbeb8277110a7512bdb0bd7563258ee",
        "expected_size": None,
    },
    {
        "name": "onnx_dereverb_By_FoxJoy",
        "backend": "mdxnet",
        "rel_path": "onnx_dereverb_By_FoxJoy/vocals.onnx",
        "label": "onnx_dereverb_By_FoxJoy（双声道去混响防电音）",
        "urls": [f"{_HF_UVR5_BASE}/onnx_dereverb_By_FoxJoy/vocals.onnx"],
        "sha256": "233bb5c6aaa365e568659a0a81211746fa881f8f47f82d9e864fce1f7692db80",
        "expected_size": None,
    },
    {
        "name": "VR-DeEchoNormal",
        "backend": "vr_deecho",
        "rel_path": "VR-DeEchoNormal.pth",
        "label": "VR-DeEchoNormal（常规去回声）",
        "urls": [f"{_HF_UVR5_BASE}/VR-DeEchoNormal.pth"],
        "sha256": "56aba59db3bcdd14a14464e62f3129698ecdea62eee0f003b9360923eb3ac79e",
        "expected_size": None,
    },
    {
        "name": "VR-DeEchoAggressive",
        "backend": "vr_deecho",
        "rel_path": "VR-DeEchoAggressive.pth",
        "label": "VR-DeEchoAggressive（强力去回声 · 推荐接 FoxJoy 后）",
        "urls": [f"{_HF_UVR5_BASE}/VR-DeEchoAggressive.pth"],
        "sha256": "8c8fd1582f9aabc363e47af62ddb88df6cae7e064cae75bbf041a067a5e0aee2",
        "expected_size": None,
    },
    {
        "name": "VR-DeEchoDeReverb",
        "backend": "vr_deecho",
        "rel_path": "VR-DeEchoDeReverb.pth",
        "label": "VR-DeEchoDeReverb（去回声 + 单声道去混响）",
        "urls": [f"{_HF_UVR5_BASE}/VR-DeEchoDeReverb.pth"],
        "sha256": "01376dd2a571bf3cb9cced680732726d2d732609d09216a610b0d110f133febe",
        "expected_size": None,
    },
]
WORKFLOW_MODEL_MAP: dict[str, dict] = {item["name"]: item for item in WORKFLOW_MODEL_CATALOG}


def normalize_model_name(raw: str | None) -> str:
    name = (raw or "").strip()
    if not name:
        return ""
    if "（" in name and name.split("（", 1)[0].strip() in WORKFLOW_MODEL_MAP:
        name = name.split("（", 1)[0].strip()
    if name.endswith("/vocals.onnx") or name.endswith("\\vocals.onnx"):
        name = name[:-12]
    for ext in (".ckpt", ".pth", ".onnx"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    return name.strip()


def infer_model_backend(model_name: str, weight_root: Path = WEIGHT_ROOT) -> tuple[str, Path]:
    """推断模型运行后端（roformer / vr / vr_deecho / mdxnet）及其权重文件路径。"""
    clean = normalize_model_name(model_name)
    if clean in WORKFLOW_MODEL_MAP:
        spec = WORKFLOW_MODEL_MAP[clean]
        return spec["backend"], weight_root / spec["rel_path"]
    low = clean.lower()
    if clean == "onnx_dereverb_By_FoxJoy" or "onnx" in low:
        return "mdxnet", weight_root / "onnx_dereverb_By_FoxJoy" / "vocals.onnx"
    if "roformer" in low or (weight_root / f"{clean}.ckpt").is_file():
        return "roformer", weight_root / f"{clean}.ckpt"
    if "deecho" in low:
        return "vr_deecho", weight_root / f"{clean}.pth"
    return "vr", weight_root / f"{clean}.pth"


def list_workflow_model_choices(weight_root: Path = WEIGHT_ROOT, include_catalog: bool = True) -> list[str]:
    """列出可选工作流模型（优先内置目录，并自动附带本地 uvr5_weights 中的自定义模型）。"""
    choices: list[str] = []
    seen: set[str] = set()
    if include_catalog:
        for item in WORKFLOW_MODEL_CATALOG:
            choices.append(item["name"])
            seen.add(item["name"])
    if weight_root.is_dir():
        for entry in sorted(weight_root.iterdir(), key=lambda p: p.name.lower()):
            if entry.name.startswith("."):
                continue
            cand = ""
            if entry.is_file() and entry.suffix.lower() in {".pth", ".ckpt"}:
                cand = entry.stem
            elif entry.is_dir() and "onnx" in entry.name.lower() and (entry / "vocals.onnx").is_file():
                cand = entry.name
            if cand and cand not in seen:
                choices.append(cand)
                seen.add(cand)
    return choices


def resolve_workflow_steps(
    steps: list[str] | tuple[str, ...] | str | None = None,
    remove_harmony: bool = True,
    dereverb: bool = True,
) -> list[str]:
    """解析最终执行步骤列表；未提供 steps 时兼容旧版三步开关。"""
    if steps is not None:
        raw_items = [steps] if isinstance(steps, str) else list(steps)
        resolved: list[str] = []
        for item in raw_items:
            for part in re.split(r"[,;\n]+", str(item or "")):
                cleaned = normalize_model_name(part)
                if cleaned:
                    resolved.append(cleaned)
        if not resolved:
            raise ValueError("工作流模式至少需要选择 1 个模型步骤。")
        return resolved

    legacy = [STEP1_MODEL]
    if remove_harmony:
        legacy.append(STEP2_MODEL)
    if dereverb:
        legacy.append(STEP3_MODEL)
    return legacy


def _safe_model_slug(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", normalize_model_name(model_name)) or "model"


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_workflow_models(
    steps: list[str],
    weight_root: Path = WEIGHT_ROOT,
    auto_download: bool = False,
    log_fn=print,
) -> list[str]:
    """检查并按需自动下载工作流所需内置权重，返回仍然缺失的相对路径列表。"""
    missing: list[str] = []
    checked: set[str] = set()
    for raw_name in steps:
        model_name = normalize_model_name(raw_name)
        if not model_name or model_name in checked:
            continue
        checked.add(model_name)
        _, weight_path = infer_model_backend(model_name, weight_root=weight_root)
        if weight_path.is_file() and weight_path.stat().st_size > 1024 * 1024:
            continue

        spec = WORKFLOW_MODEL_MAP.get(model_name)
        if auto_download and spec and spec.get("urls"):
            weight_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = weight_path.with_suffix(weight_path.suffix + ".part")
            downloaded = False
            try:
                log_fn(f"[模型下载] 正在下载工作流模型：{model_name} ...")
                for url in spec["urls"]:
                    cmd = [
                        "curl",
                        "--fail",
                        "--location",
                        "--silent",
                        "--show-error",
                        "--retry",
                        "2",
                        "--connect-timeout",
                        "20",
                        "--max-time",
                        "900",
                        "--output",
                        str(tmp_path),
                        url,
                    ]
                    res = subprocess.run(cmd)
                    if res.returncode != 0 or not tmp_path.is_file():
                        continue
                    expected_sha = spec.get("sha256")
                    expected_size = spec.get("expected_size")
                    if expected_sha and _sha256_file(tmp_path) != expected_sha:
                        log_fn(f"  ✗ 校验 SHA-256 失败，尝试下一个镜像：{url}")
                        continue
                    if not expected_sha and expected_size and tmp_path.stat().st_size != expected_size:
                        log_fn(f"  ✗ 文件大小不符（{tmp_path.stat().st_size} != {expected_size}），尝试下一个镜像：{url}")
                        continue
                    tmp_path.replace(weight_path)
                    downloaded = True
                    log_fn(f"  ✓ 权重就绪：{weight_path.relative_to(weight_root)}")
                    break
            finally:
                tmp_path.unlink(missing_ok=True)
            if downloaded:
                continue

        rel = str(weight_path.relative_to(weight_root)) if weight_path.is_relative_to(weight_root) else str(weight_path)
        missing.append(rel)
    return missing


def mix_vocal_and_accompaniment(
    vocal_path: str | Path,
    accompaniment_path: str | Path,
    output_wav: str | Path,
    vocal_weight: float = 1.0,
    accompaniment_weight: float = 1.0,
) -> Path:
    """将人声与伴奏合成为立体声 PCM16 WAV（两条音轨开头对齐，保留至较长轨结束）。"""
    import math

    _activate_runtime(change_cwd=False)
    v_path = Path(normalize_user_path(str(vocal_path))).expanduser().resolve()
    a_path = Path(normalize_user_path(str(accompaniment_path))).expanduser().resolve()
    out_path = Path(normalize_user_path(str(output_wav))).expanduser().resolve()

    if out_path.suffix.lower() != ".wav" or out_path in (v_path, a_path):
        raise ValueError("输出路径必须是 .wav 且不能与人声或伴奏输入路径相同。")
    if not all(math.isfinite(w) and w > 0 for w in (float(vocal_weight), float(accompaniment_weight))):
        raise ValueError("人声与伴奏的音量权重都必须是大于 0 的有限数值。")
    if not v_path.is_file():
        raise FileNotFoundError(f"找不到人声文件：{v_path}")
    if not a_path.is_file():
        raise FileNotFoundError(f"找不到伴奏文件：{a_path}")

    mix_filter = (
        "[0:a:0]aformat=channel_layouts=stereo[vocal];"
        "[1:a:0]aformat=channel_layouts=stereo[backing];"
        "[vocal][backing]amix=inputs=2:duration=longest:dropout_transition=0:"
        f"weights='{float(vocal_weight)} {float(accompaniment_weight)}':normalize=1[mix]"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_path.parent, prefix=".mix_") as staging_dir:
        staged_wav = Path(staging_dir) / "mixed.wav"
        res = subprocess.run(
            [
                str(FFMPEG_EXE),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(v_path),
                "-i",
                str(a_path),
                "-filter_complex",
                mix_filter,
                "-map",
                "[mix]",
                "-c:a",
                "pcm_s16le",
                str(staged_wav),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if res.returncode != 0 or not staged_wav.is_file() or staged_wav.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg 合轨失败：{res.stderr.strip() or res.stdout.strip()}")
        staged_wav.replace(out_path)
    return out_path

_WIN_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")


def normalize_user_path(raw: str | None) -> str:
    """清理引号、空白，并在 WSL2 下自动将 D:\\... 转为 /mnt/d/..."""
    if not raw:
        return ""
    cleaned = raw.strip().strip('"').strip("'").strip()
    if not cleaned:
        return ""
    if os.path.exists(cleaned):
        return cleaned
    if os.name != "nt":
        m = _WIN_DRIVE_RE.match(cleaned)
        if m:
            drive = m.group(1).lower()
            rest = m.group(2).replace("\\", "/")
            wsl_path = f"/mnt/{drive}/{rest}"
            if os.path.exists(wsl_path) or os.path.isdir(f"/mnt/{drive}"):
                return wsl_path
    return cleaned


def _expand_zip_to_dir(zip_path: Path, extract_root: Path) -> list[Path]:
    extracted: list[Path] = []
    dst_base = extract_root / zip_path.stem
    dst_base.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for m in zf.infolist():
            if m.is_dir() or "__MACOSX" in m.filename:
                continue
            mp = Path(m.filename.replace("\\", "/"))
            if mp.name.startswith(".") or mp.suffix.lower() not in AUDIO_EXTS:
                continue
            dst = dst_base / mp.name
            idx = 2
            while dst.exists():
                dst = dst_base / f"{mp.stem}_{idx}{mp.suffix}"
                idx += 1
            with zf.open(m, "r") as rf, open(dst, "wb") as wf:
                shutil.copyfileobj(rf, wf)
            extracted.append(dst)
    return extracted


def collect_audio_files(
    input_dir: str = "",
    files: list[str] | None = None,
    zip_extract_dir: Path | None = None,
) -> list[Path]:
    """收集待处理音频文件（支持文件夹、多文件上传与 .zip 压缩包，自动过滤隐藏文件与非音频）。"""
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        if not p.is_file():
            return
        if p.name.startswith("."):
            return
        if p.suffix.lower() == ".zip" and zip_extract_dir is not None:
            for ef in _expand_zip_to_dir(p, zip_extract_dir):
                _add(ef)
            return
        if p.suffix.lower() not in AUDIO_EXTS:
            return
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            found.append(rp)

    norm_dir = normalize_user_path(input_dir)
    if norm_dir:
        dp = Path(norm_dir)
        if dp.is_file():
            _add(dp)
        elif dp.is_dir():
            for child in sorted(dp.iterdir(), key=lambda x: x.name.lower()):
                _add(child)

    if files:
        for item in files:
            if not item:
                continue
            p = Path(normalize_user_path(str(item)))
            _add(p)

    return found


def format_staged_queue(queue: list[str]) -> str:
    if not queue:
        return "暂无已拖入歌曲（可连续多次拖入单首/多首音频或 .zip，也可在下方直接填文件夹路径）"
    lines = [f"当前待处理队列（共 {len(queue)} 个文件，可继续拖入追加）："]
    for idx, p_str in enumerate(queue, start=1):
        p = Path(p_str)
        size_txt = ""
        try:
            mb = p.stat().st_size / (1024 * 1024)
            size_txt = f" ({mb:.1f} MB)"
        except OSError:
            size_txt = " (文件不存在)"
        lines.append(f"{idx}. {p.name}{size_txt}")
    return "\n".join(lines)


DEFAULT_STAGE_DIR = REPO_ROOT / "private_audio" / ".batch_queue_tmp"


def stage_uploaded_files(
    incoming_files,
    current_queue: list[str] | None,
    stage_dir: Path | None = None,
) -> tuple[list[str], str]:
    """将单次/多次拖入或文件夹上传的文件持久化追加到暂存队列（落盘而非占用 /tmp 内存盘）。"""
    queue = list(current_queue or [])
    if not incoming_files:
        return queue, format_staged_queue(queue)

    if not isinstance(incoming_files, (list, tuple)):
        incoming_files = [incoming_files]

    if stage_dir is None:
        stage_dir = DEFAULT_STAGE_DIR
    stage_dir.mkdir(parents=True, exist_ok=True)

    existing_resolved = {str(Path(p).resolve()) for p in queue if Path(p).is_file()}

    for item in incoming_files:
        raw = item if isinstance(item, (str, Path)) else getattr(item, "name", "")
        if not raw:
            continue
        src = Path(str(raw))
        if not src.is_file() or src.name.startswith("."):
            continue
        ext = src.suffix.lower()
        if ext not in AUDIO_EXTS and ext != ".zip":
            continue

        # 避免重复添加完全相同的已暂存路径
        try:
            src_resolved = str(src.resolve())
        except OSError:
            src_resolved = str(src)
        if src_resolved in existing_resolved:
            continue

        # 复制/硬链接到独立暂存目录，保留原始歌名，防止上传组件重置时被回收
        dst = stage_dir / src.name
        if dst.exists():
            # 若已有同名但大小不同的文件则自动加序号，若大小一致且已在队列则跳过重复拖入
            try:
                if dst.stat().st_size == src.stat().st_size and str(dst.resolve()) in existing_resolved:
                    continue
            except OSError:
                pass
            n = 2
            while (stage_dir / f"{src.stem}_{n}{src.suffix}").exists():
                n += 1
            dst = stage_dir / f"{src.stem}_{n}{src.suffix}"

        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

        dst_str = str(dst.resolve())
        queue.append(dst_str)
        existing_resolved.add(dst_str)

    return queue, format_staged_queue(queue)


def remove_last_staged(current_queue: list[str] | None) -> tuple[list[str], str]:
    queue = list(current_queue or [])
    if queue:
        removed = Path(queue.pop())
        try:
            if removed.parent.name in {"gsv_batch_song_queue", ".batch_queue_tmp"} and removed.is_file():
                removed.unlink(missing_ok=True)
        except OSError:
            pass
    return queue, format_staged_queue(queue)


def clear_staged_queue(current_queue: list[str] | None) -> tuple[list[str], str]:
    for p_str in list(current_queue or []):
        p = Path(p_str)
        try:
            if p.parent.name in {"gsv_batch_song_queue", ".batch_queue_tmp"} and p.is_file():
                p.unlink(missing_ok=True)
        except OSError:
            pass
    return [], format_staged_queue([])


def _safe_unique_stems(paths: list[Path]) -> list[str]:
    """为每首歌分配安全且不冲突的输出基础名。"""
    used: dict[str, int] = {}
    stems: list[str] = []
    for p in paths:
        base = p.stem.strip() or "track"
        # 避免路径分隔符污染
        base = re.sub(r'[\\/:*?"<>|]+', "_", base)
        count = used.get(base, 0)
        if count == 0:
            used[base] = 1
            stems.append(base)
        else:
            used[base] = count + 1
            stems.append(f"{base}_{count + 1}")
    return stems


def _is_stereo_44100_pcm_wav(path: Path) -> bool:
    if path.suffix.lower() != ".wav":
        return False
    try:
        out = subprocess.check_output(
            [
                str(FFPROBE_EXE),
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_name,sample_rate,channels",
                "-of",
                "default=noprint_wrappers=1",
                str(path),
            ],
            text=True,
            timeout=10,
        )
        kv = {}
        for line in out.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()
        return (
            kv.get("codec_name", "").startswith("pcm_")
            and kv.get("sample_rate") == "44100"
            and kv.get("channels") == "2"
        )
    except Exception:
        return False


def _prepare_44100_stereo_wav(src: Path, dst_wav: Path) -> Path:
    """将任意格式/单声道/非44.1k音频安全转为 44100Hz 双声道 PCM16 WAV。"""
    if _is_stereo_44100_pcm_wav(src):
        shutil.copy2(src, dst_wav)
        return dst_wav
    cmd = [
        str(FFMPEG_EXE),
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "2",
        "-ar",
        "44100",
        str(dst_wav),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not dst_wav.is_file():
        raise RuntimeError(f"ffmpeg 转码失败：{res.stderr.strip() or res.stdout.strip()}")
    return dst_wav


def _export_audio(src_wav: Path, dst_path: Path, fmt: str) -> None:
    """将无损 WAV 导出为目标格式（wav / flac / mp3 / m4a）。"""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    codecs = {
        "flac": ["-c:a", "flac"],
        "mp3": ["-c:a", "libmp3lame", "-b:a", "320k"],
        "m4a": ["-c:a", "aac", "-b:a", "256k"],
    }
    with tempfile.NamedTemporaryFile(dir=dst_path.parent, prefix=".export_", suffix=f".{fmt}", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        if fmt == "wav":
            shutil.copy2(src_wav, temp_path)
        else:
            cmd = [str(FFMPEG_EXE), "-y", "-v", "error", "-i", str(src_wav), "-vn", *codecs[fmt], str(temp_path)]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0 or not temp_path.stat().st_size:
                raise RuntimeError(f"ffmpeg 导出 {fmt} 失败：{res.stderr.strip() or res.stdout.strip()}")
        temp_path.replace(dst_path)
    finally:
        temp_path.unlink(missing_ok=True)


def _release_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check_required_models(
    remove_harmony: bool = True,
    dereverb: bool = True,
    steps: list[str] | tuple[str, ...] | str | None = None,
) -> list[str]:
    """检查本次流程所需模型文件是否齐全，返回缺失列表。"""
    active_steps = resolve_workflow_steps(steps=steps, remove_harmony=remove_harmony, dereverb=dereverb)
    return ensure_workflow_models(active_steps, auto_download=False)


@dataclass
class TrackJob:
    index: int
    src_path: Path
    stem: str
    work_id: str
    out_instrumental: Path
    out_dry_vocal: Path
    prep_wav: Path | None = None
    current_wav: Path | None = None
    completed_step: int = 0
    error: str = ""
    skipped: bool = False


def _find_existing_stage_file(folder: Path, stem: str, suffix_tag: str) -> Path | None:
    if not folder.is_dir():
        return None
    for ext in ("wav", "flac", "mp3", "m4a"):
        cand = folder / f"{stem}_{suffix_tag}.{ext}"
        if cand.is_file() and cand.stat().st_size > 1024:
            return cand
    return None


def _find_cached_step_output(inter_dir: Path, step_idx: int, model_name: str, stem: str) -> Path | None:
    slug = _safe_model_slug(model_name)
    cand = _find_existing_stage_file(inter_dir / f"{step_idx:02d}_{slug}", stem, f"step{step_idx:02d}")
    if cand is not None:
        return cand
    if step_idx == 1 and model_name == STEP1_MODEL:
        return _find_existing_stage_file(inter_dir / "01_总人声", stem, "总人声")
    if step_idx == 2 and model_name == STEP2_MODEL:
        return _find_existing_stage_file(inter_dir / "02_主唱去和声", stem, "去和声主唱")
    return None


def _safe_unlink_if_temp(path: Path | None, tmp_root: Path) -> None:
    if path is None:
        return
    try:
        if path.resolve().is_relative_to(tmp_root.resolve()):
            path.unlink(missing_ok=True)
    except Exception:
        pass


class _ProgressTracker:
    """将批量歌曲工作流进度实时原子写入 <output_dir>/_batch_progress.json，便于前端进度条与刷新恢复。"""

    def __init__(
        self,
        out_root: Path,
        total_songs: int,
        skipped_songs: int,
        steps: list[str],
        device: str,
    ) -> None:
        self.path = out_root / "_batch_progress.json"
        self.started_at = time.time()
        self.total_songs = total_songs
        self.skipped_songs = skipped_songs
        self.steps = list(steps)
        self.device = device
        self.step_done_counts = [skipped_songs for _ in self.steps]
        self.failed_songs = 0
        self.status = "running"
        self.stage_idx = 0
        self.stage_name = "准备中"
        self.current_song = ""
        self.stage_done = 0
        self.stage_total = max(total_songs, 1)
        self.recent: list[str] = []
        self._step_times: list[float] = []
        self.total_units = total_songs * max(len(self.steps), 1)
        self._write()

    def _done_units(self) -> int:
        return sum(self.step_done_counts)

    def _eta_seconds(self) -> int | None:
        rem = max(self.total_units - self._done_units(), 0)
        if rem == 0:
            return 0
        if not self._step_times:
            return None
        avg = sum(self._step_times[-12:]) / len(self._step_times[-12:])
        return int(round(avg * rem))

    def update(
        self,
        *,
        status: str | None = None,
        stage_idx: int | None = None,
        stage_name: str | None = None,
        current_song: str | None = None,
        stage_done: int | None = None,
        stage_total: int | None = None,
        step_done_counts: list[int] | None = None,
        failed_songs: int | None = None,
        step_elapsed: float | None = None,
        note: str | None = None,
    ) -> None:
        if status is not None:
            self.status = status
        if stage_idx is not None:
            self.stage_idx = stage_idx
        if stage_name is not None:
            self.stage_name = stage_name
        if current_song is not None:
            self.current_song = current_song
        if stage_done is not None:
            self.stage_done = stage_done
        if stage_total is not None:
            self.stage_total = stage_total
        if step_done_counts is not None:
            self.step_done_counts = list(step_done_counts)
        if failed_songs is not None:
            self.failed_songs = failed_songs
        if step_elapsed is not None and step_elapsed > 0:
            self._step_times.append(step_elapsed)
        if note:
            self.recent.append(note)
            self.recent = self.recent[-8:]
        self._write()

    def _write(self) -> None:
        done_u = min(self._done_units(), self.total_units)
        pct = 100.0 if self.total_units == 0 else round(done_u * 100.0 / self.total_units, 1)
        s1_done = self.step_done_counts[0] if len(self.step_done_counts) >= 1 else 0
        s2_done = self.step_done_counts[1] if len(self.step_done_counts) >= 2 else 0
        s3_done = self.step_done_counts[-1] if self.step_done_counts else 0
        payload = {
            "status": self.status,
            "pid": os.getpid(),
            "started_at": self.started_at,
            "updated_at": time.time(),
            "elapsed_s": round(time.time() - self.started_at, 1),
            "eta_s": self._eta_seconds(),
            "total_songs": self.total_songs,
            "skipped_songs": self.skipped_songs,
            "failed_songs": self.failed_songs,
            "steps": self.steps,
            "step_done_counts": self.step_done_counts,
            "remove_harmony": STEP2_MODEL in self.steps,
            "dereverb": STEP3_MODEL in self.steps,
            "device": self.device,
            "s1_done": s1_done,
            "s2_done": s2_done,
            "s3_done": s3_done,
            "stage_idx": self.stage_idx,
            "stage_name": self.stage_name,
            "stage_done": self.stage_done,
            "stage_total": self.stage_total,
            "current_song": self.current_song,
            "overall_pct": pct,
            "recent": self.recent,
        }
        tmp_p = self.path.with_suffix(".json.tmp")
        try:
            tmp_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_p, self.path)
        except OSError:
            pass


def _load_step_runner(
    model_name: str,
    *,
    device: str,
    is_half: bool,
    agg: int,
    roformer_batch_size: int,
    log_fn=print,
):
    import torch

    backend, weight_path = infer_model_backend(model_name)
    if backend == "roformer":
        from bsroformer import Roformer_Loader

        runner = Roformer_Loader(
            model_path=str(weight_path),
            config_path=str(WEIGHT_ROOT / f"{model_name}.yaml"),
            device=device,
            is_half=is_half,
        )
        if roformer_batch_size > 0:
            runner.config["inference"]["batch_size"] = roformer_batch_size
        elif device.startswith("cuda"):
            try:
                total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if total_vram_gb <= 8.5:
                    runner.config["inference"]["batch_size"] = 1
                    log_fn(
                        f"  检测到显存 {total_vram_gb:.1f} GB，已自动设置 {model_name} batch_size=1 保证稳定运行。"
                    )
            except Exception:
                pass
        return backend, runner

    if backend == "vr":
        from vr import AudioPre

        runner = AudioPre(agg=int(agg), model_path=str(weight_path), device=device, is_half=is_half)
        return backend, runner

    if backend == "vr_deecho":
        from vr import AudioPreDeEcho

        runner = AudioPreDeEcho(agg=int(agg), model_path=str(weight_path), device=device, is_half=is_half)
        return backend, runner

    if backend == "mdxnet":
        from mdxnet import MDXNetDereverb

        runner = MDXNetDereverb(15, inference_device=device)
        log_fn(f"[FoxJoy 推理设备] {', '.join(runner.pred.model.get_providers())}")
        return backend, runner

    raise ValueError(f"不支持的模型后端：{backend}（{model_name}）")


def _unload_step_runner(backend: str, runner) -> None:
    if runner is None:
        return
    try:
        if backend == "mdxnet":
            del runner.pred.model
            del runner.pred.model_
        else:
            del runner.model
    except Exception:
        pass
    del runner
    _release_cuda()


def _run_step_on_track(
    backend: str,
    runner,
    model_name: str,
    in_wav: Path,
    pri_dir: Path,
    sec_dir: Path,
    *,
    need_secondary: bool,
    agg: int,
    log_fn=print,
) -> tuple[Path, Path | None]:
    import torch

    pri_dir.mkdir(parents=True, exist_ok=True)
    sec_dir.mkdir(parents=True, exist_ok=True)

    if backend == "roformer":
        try:
            runner._path_audio_(str(in_wav), str(sec_dir), str(pri_dir), "wav", False)
        except torch.cuda.OutOfMemoryError:
            log_fn("    检测到显存不足，自动降级 batch_size=1 并重试...")
            _release_cuda()
            runner.config["inference"]["batch_size"] = 1
            runner._path_audio_(str(in_wav), str(sec_dir), str(pri_dir), "wav", False)

        training_cfg = runner.config.get("training", {})
        instruments = training_cfg.get("instruments") or ["vocals", "other"]
        target_inst = training_cfg.get("target_instrument")
        if target_inst:
            other_insts = [i for i in instruments if i != target_inst]
            pri_wav = pri_dir / f"{in_wav.stem}_{target_inst}.wav"
            sec_wav = (sec_dir / f"{in_wav.stem}_{other_insts[0]}.wav") if other_insts else None
        else:
            pri_wav = pri_dir / f"{in_wav.stem}_{instruments[0]}.wav"
            sec_wav = (sec_dir / f"{in_wav.stem}_{instruments[1]}.wav") if len(instruments) > 1 else None
        if not pri_wav.is_file():
            raise RuntimeError(f"{model_name} 未生成预期主轨文件：{pri_wav.name}")
        return pri_wav, (sec_wav if sec_wav and sec_wav.is_file() else None)

    if backend == "vr":
        is_hp3 = "HP3" in model_name
        sec_arg = str(sec_dir) if need_secondary else None
        runner._path_audio_(str(in_wav), sec_arg, str(pri_dir), "wav", is_hp3)
        pri_wav = pri_dir / f"vocal_{in_wav.name}_{int(agg)}.wav"
        sec_wav = sec_dir / f"instrument_{in_wav.name}_{int(agg)}.wav"
        if not pri_wav.is_file():
            raise RuntimeError(f"{model_name} 未生成预期人声文件：{pri_wav.name}")
        return pri_wav, (sec_wav if sec_wav.is_file() else None)

    if backend == "vr_deecho":
        # AudioPreDeEcho._path_audio_ 参数顺序与 AudioPre 相反：
        # 第 2 位置参数保存非主轨（回声/混响），第 3 位置参数保存干声主轨（与 tools/uvr5/webui.py 一致）。
        sec_arg = str(sec_dir) if need_secondary else None
        runner._path_audio_(str(in_wav), sec_arg, str(pri_dir), "wav", False)
        pri_wav = pri_dir / f"vocal_{in_wav.name}_{int(agg)}.wav"
        sec_wav = sec_dir / f"instrument_{in_wav.name}_{int(agg)}.wav"
        if not pri_wav.is_file():
            raise RuntimeError(f"{model_name} 未生成预期干声文件：{pri_wav.name}")
        return pri_wav, (sec_wav if sec_wav.is_file() else None)

    if backend == "mdxnet":
        runner._path_audio_(str(in_wav), str(sec_dir), str(pri_dir), "wav", False)
        pri_wav = pri_dir / f"{in_wav.name}_main_vocal.wav"
        sec_wav = sec_dir / f"{in_wav.name}_others.wav"
        if not pri_wav.is_file():
            raise RuntimeError(f"{model_name} 未生成预期干声文件：{pri_wav.name}")
        return pri_wav, (sec_wav if sec_wav.is_file() else None)

    raise ValueError(f"不支持的模型后端：{backend}")


_STEP_WORKER_STATE: dict = {}


def _cleanup_step_worker() -> None:
    backend = _STEP_WORKER_STATE.pop("backend", "")
    runner = _STEP_WORKER_STATE.pop("runner", None)
    if runner is not None:
        _unload_step_runner(backend, runner)


def _init_step_worker(
    model_name: str,
    device: str,
    is_half: bool,
    agg: int,
    roformer_batch_size: int,
) -> None:
    _activate_runtime(change_cwd=False)
    atexit.register(_cleanup_step_worker)
    backend, runner = _load_step_runner(
        model_name,
        device=device,
        is_half=is_half,
        agg=agg,
        roformer_batch_size=roformer_batch_size,
        log_fn=lambda msg: None,
    )
    _STEP_WORKER_STATE["backend"] = backend
    _STEP_WORKER_STATE["runner"] = runner
    _STEP_WORKER_STATE["model_name"] = model_name


def _execute_single_job_in_step(
    *,
    backend: str,
    runner,
    model_name: str,
    step_idx: int,
    total_steps: int,
    step_slug: str,
    work_id: str,
    stem: str,
    in_wav_path: Path,
    prep_dir: Path,
    pri_dir: Path,
    sec_dir: Path,
    tmp_root: Path,
    inter_dir: Path,
    out_instrumental: Path,
    out_dry_vocal: Path,
    fmt: str,
    need_secondary: bool,
    keep_intermediate: bool,
    agg: int,
    log_fn=print,
) -> Path | None:
    temp_reencoded: Path | None = None
    in_wav = in_wav_path
    if in_wav.suffix.lower() != ".wav":
        temp_reencoded = prep_dir / f"{work_id}_s{step_idx:02d}.wav"
        in_wav = _prepare_44100_stereo_wav(in_wav, temp_reencoded)

    job_pri_dir = pri_dir / work_id
    job_sec_dir = sec_dir / work_id
    pri_wav, sec_wav = _run_step_on_track(
        backend,
        runner,
        model_name,
        in_wav,
        job_pri_dir,
        job_sec_dir,
        need_secondary=need_secondary,
        agg=agg,
        log_fn=log_fn,
    )

    if step_idx == 1 and sec_wav is not None:
        _export_audio(sec_wav, out_instrumental, fmt)
    elif step_idx > 1 and keep_intermediate and sec_wav is not None:
        _export_audio(
            sec_wav,
            inter_dir
            / f"{step_idx:02d}_{step_slug}_分离轨"
            / f"{stem}_step{step_idx:02d}_分离轨.{fmt}",
            fmt,
        )

    if step_idx == total_steps:
        _export_audio(pri_wav, out_dry_vocal, fmt)
    elif keep_intermediate:
        _export_audio(
            pri_wav,
            inter_dir / f"{step_idx:02d}_{step_slug}" / f"{stem}_step{step_idx:02d}.{fmt}",
            fmt,
        )

    _safe_unlink_if_temp(sec_wav, tmp_root)
    _safe_unlink_if_temp(temp_reencoded, tmp_root)
    _safe_unlink_if_temp(in_wav_path, tmp_root)
    if step_idx == total_steps:
        _safe_unlink_if_temp(pri_wav, tmp_root)
        return None
    return pri_wav


def _run_step_job_worker(payload: dict) -> tuple[int, str | None, float, str | None]:
    st = time.time()
    idx = int(payload["index"])
    try:
        next_wav = _execute_single_job_in_step(
            backend=_STEP_WORKER_STATE["backend"],
            runner=_STEP_WORKER_STATE["runner"],
            model_name=_STEP_WORKER_STATE["model_name"],
            step_idx=int(payload["step_idx"]),
            total_steps=int(payload["total_steps"]),
            step_slug=str(payload["step_slug"]),
            work_id=str(payload["work_id"]),
            stem=str(payload["stem"]),
            in_wav_path=Path(payload["in_wav"]),
            prep_dir=Path(payload["prep_dir"]),
            pri_dir=Path(payload["pri_dir"]),
            sec_dir=Path(payload["sec_dir"]),
            tmp_root=Path(payload["tmp_root"]),
            inter_dir=Path(payload["inter_dir"]),
            out_instrumental=Path(payload["out_instrumental"]),
            out_dry_vocal=Path(payload["out_dry_vocal"]),
            fmt=str(payload["fmt"]),
            need_secondary=bool(payload["need_secondary"]),
            keep_intermediate=bool(payload["keep_intermediate"]),
            agg=int(payload["agg"]),
            log_fn=lambda msg: None,
        )
        return idx, (str(next_wav) if next_wav is not None else None), time.time() - st, None
    except Exception as e:
        return idx, None, time.time() - st, f"{e}\n{traceback.format_exc()}"


def run_batch_pipeline(
    input_dir: str = "",
    files: list[str] | None = None,
    output_dir: str = "private_audio/separated_songs",
    remove_harmony: bool = True,
    dereverb: bool = True,
    steps: list[str] | tuple[str, ...] | str | None = None,
    auto_download: bool = False,
    export_format: str = "wav",
    agg: int = 10,
    keep_intermediate: bool = False,
    skip_existing: bool = True,
    resume_from_intermediate: bool = False,
    device: str | None = None,
    is_half: bool | None = None,
    roformer_batch_size: int = 0,
    workers: int = 1,
    log_fn=print,
) -> dict:
    """执行批量歌曲自定义工作流人声提取流水线（临时目录落盘在输出目录下，避免 /tmp 内存盘爆满）。"""
    _activate_runtime(change_cwd=False)
    import torch

    t0 = time.time()
    workers = max(1, int(workers or 1))
    fmt = export_format.lower().lstrip(".")
    if fmt not in {"wav", "flac", "mp3", "m4a"}:
        raise ValueError(f"不支持的导出格式：{export_format}")

    active_steps = resolve_workflow_steps(
        steps=steps, remove_harmony=remove_harmony, dereverb=dereverb
    )
    total_steps = len(active_steps)

    out_root = Path(normalize_user_path(output_dir) or "private_audio/separated_songs")
    if not out_root.is_absolute():
        out_root = (REPO_ROOT / out_root).resolve()
    ins_dir = out_root / "伴奏"
    vocal_dir = out_root / "主唱干声"
    inter_dir = out_root / "中间产物"
    ins_dir.mkdir(parents=True, exist_ok=True)
    vocal_dir.mkdir(parents=True, exist_ok=True)

    missing = ensure_workflow_models(
        active_steps, auto_download=auto_download, log_fn=log_fn
    )
    if missing:
        raise FileNotFoundError(
            f"缺少 UVR5 模型文件：{', '.join(missing)}（目录：{WEIGHT_ROOT}）"
        )

    # 临时工作目录与文件锁：若输出目录在 Google Drive FUSE (/content/drive) 下，
    # 必须放到本地 SSD (/content/.batch_work) 以避免 flock 挂死和 Drive 临时文件 I/O 卡顿；
    # 本地磁盘则直接放输出根目录下的隐藏文件夹，不占用 /tmp tmpfs 内存盘。
    import hashlib as _hashlib

    if str(out_root).startswith("/content/drive"):
        _key = _hashlib.md5(str(out_root).encode("utf-8")).hexdigest()[:12]
        _local_base = Path("/content/.batch_work") / _key
        work_tmp_base = _local_base / "tmp"
        lock_file = _local_base / "batch.lock"
    else:
        work_tmp_base = out_root / ".batch_tmp"
        lock_file = out_root / ".batch.lock"
    work_tmp_base.mkdir(parents=True, exist_ok=True)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock_file), timeout=0), tempfile.TemporaryDirectory(
        prefix="run_", dir=work_tmp_base
    ) as tmp_str:
        tmp_root = Path(tmp_str)
        zip_dir = tmp_root / "00_zip"
        zip_dir.mkdir(parents=True, exist_ok=True)

        jobs: list[TrackJob] = []
        if resume_from_intermediate and not input_dir and not files:
            step1_slug = _safe_model_slug(active_steps[0])
            s1_inter_dir = inter_dir / f"01_{step1_slug}"
            if not s1_inter_dir.is_dir() and active_steps[0] == STEP1_MODEL:
                s1_inter_dir = inter_dir / "01_总人声"
            if not s1_inter_dir.is_dir():
                raise ValueError(f"未找到第 1 步中间产物目录：{s1_inter_dir}")
            inter_files = sorted(
                [
                    p
                    for p in s1_inter_dir.iterdir()
                    if p.is_file()
                    and not p.name.startswith(".")
                    and p.suffix.lower() in AUDIO_EXTS
                ],
                key=lambda x: x.name.lower(),
            )
            if not inter_files:
                raise ValueError(f"目录 {s1_inter_dir} 中没有任何第 1 步人声文件可续跑。")
            for idx, p in enumerate(inter_files, start=1):
                stem = p.stem
                for suffix in ("_step01", "_总人声"):
                    if stem.endswith(suffix):
                        stem = stem[: -len(suffix)]
                        break
                out_ins = ins_dir / f"{stem}_伴奏.{fmt}"
                out_voc = vocal_dir / f"{stem}_主唱干声.{fmt}"
                job = TrackJob(
                    index=idx,
                    src_path=p,
                    stem=stem,
                    work_id=f"track_{idx:04d}",
                    out_instrumental=out_ins,
                    out_dry_vocal=out_voc,
                    current_wav=p,
                    completed_step=1,
                )
                if skip_existing and out_voc.is_file():
                    job.skipped = True
                    job.completed_step = total_steps
                jobs.append(job)
        else:
            audio_paths = collect_audio_files(
                input_dir=input_dir, files=files, zip_extract_dir=zip_dir
            )
            if not audio_paths:
                raise ValueError(
                    "未找到任何可处理的音频文件（支持 wav / mp3 / flac / m4a / ogg / aac / opus / zip）。"
                )
            stems = _safe_unique_stems(audio_paths)
            for idx, (src, stem) in enumerate(zip(audio_paths, stems), start=1):
                out_ins = ins_dir / f"{stem}_伴奏.{fmt}"
                out_voc = vocal_dir / f"{stem}_主唱干声.{fmt}"
                job = TrackJob(
                    index=idx,
                    src_path=src,
                    stem=stem,
                    work_id=f"track_{idx:04d}",
                    out_instrumental=out_ins,
                    out_dry_vocal=out_voc,
                )
                if skip_existing and out_ins.is_file() and out_voc.is_file():
                    job.skipped = True
                    job.completed_step = total_steps
                jobs.append(job)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if is_half is None:
            is_half = device.startswith("cuda")

        # 复用当前工作流已保留的中间产物（从最高已完成步向下匹配）
        for job in jobs:
            if job.skipped or not skip_existing or total_steps <= 1:
                continue
            if job.completed_step == 0 and not job.out_instrumental.is_file():
                continue
            for step_k in range(total_steps - 1, job.completed_step, -1):
                reused = _find_cached_step_output(
                    inter_dir, step_k, active_steps[step_k - 1], job.stem
                )
                if reused is not None:
                    job.current_wav = reused
                    job.completed_step = step_k
                    break

        active_jobs = [j for j in jobs if not j.skipped]
        skipped_count = len(jobs) - len(active_jobs)

        tracker = _ProgressTracker(
            out_root=out_root,
            total_songs=len(jobs),
            skipped_songs=skipped_count,
            steps=active_steps,
            device=device,
        )
        initial_done = [
            skipped_count + sum(1 for j in active_jobs if j.completed_step >= k)
            for k in range(1, total_steps + 1)
        ]
        tracker.update(step_done_counts=initial_done)

        steps_desc = [
            f"{k}) {name}" for k, name in enumerate(active_steps, start=1)
        ]
        log_fn("=" * 64)
        log_fn(
            f"[批量歌曲工作流] 共发现 {len(jobs)} 首歌曲（待处理 {len(active_jobs)} 首，跳过已存在 {skipped_count} 首）"
        )
        log_fn(
            f"[设备配置] device={device}, is_half={is_half}, 导出格式={fmt}, 步数={total_steps}, 并行数={workers}"
        )
        log_fn(f"[输出目录] {out_root}")
        log_fn(f"  - 伴奏目录（第 1 步非人声轨，供后期混音）：{ins_dir}")
        log_fn(f"  - 主唱干声目录（最终步输出）：{vocal_dir}")
        log_fn("[执行工作流] " + "  ->  ".join(steps_desc))
        log_fn("=" * 64)

        if not active_jobs:
            tracker.update(
                status="done",
                stage_idx=total_steps,
                stage_name="全部已完成",
                current_song="",
            )
            log_fn("[完成] 所有歌曲均已存在输出文件，已全部跳过。")
            return {
                "total": len(jobs),
                "succeeded": 0,
                "skipped": skipped_count,
                "failed": 0,
                "steps": active_steps,
                "output_dir": str(out_root),
                "ins_dir": str(ins_dir),
                "vocal_dir": str(vocal_dir),
                "elapsed": round(time.time() - t0, 1),
            }

        prep_dir = tmp_root / "00_prep"
        prep_dir.mkdir(parents=True, exist_ok=True)

        # 预处理：仅对尚未完成第 1 步的歌曲转为 44100Hz 双声道 WAV
        need_s1_jobs = [j for j in active_jobs if j.completed_step == 0]
        if need_s1_jobs:
            prep_workers = min(workers, len(need_s1_jobs))
            log_fn(
                f"\n[准备阶段] 标准化音频格式（44.1kHz 双声道 WAV），共 {len(need_s1_jobs)} 首"
                + (f"（并行 {prep_workers} 路）..." if prep_workers > 1 else "...")
            )
            if prep_workers > 1:
                tracker.update(stage_name=f"并行准备输入音频（{prep_workers} 路）", current_song="")
                with ThreadPoolExecutor(max_workers=prep_workers) as prep_pool:
                    fut_map = {
                        prep_pool.submit(
                            _prepare_44100_stereo_wav,
                            job.src_path,
                            prep_dir / f"{job.work_id}.wav",
                        ): job
                        for job in need_s1_jobs
                    }
                    for pos, fut in enumerate(as_completed(fut_map), start=1):
                        job = fut_map[fut]
                        try:
                            job.prep_wav = fut.result()
                            job.current_wav = job.prep_wav
                            log_fn(f"  [{pos}/{len(need_s1_jobs)}] 就绪：{job.src_path.name}")
                        except Exception as e:
                            job.error = f"预处理失败：{e}"
                            tracker.update(failed_songs=tracker.failed_songs + 1)
                            log_fn(f"  [{pos}/{len(need_s1_jobs)}] 失败：{job.src_path.name} -> {e}")
            else:
                for pos, job in enumerate(need_s1_jobs, start=1):
                    tracker.update(stage_name="准备输入音频", current_song=job.stem)
                    try:
                        job.prep_wav = _prepare_44100_stereo_wav(
                            job.src_path, prep_dir / f"{job.work_id}.wav"
                        )
                        job.current_wav = job.prep_wav
                        log_fn(f"  [{pos}/{len(need_s1_jobs)}] 就绪：{job.src_path.name}")
                    except Exception as e:
                        job.error = f"预处理失败：{e}"
                        tracker.update(failed_songs=tracker.failed_songs + 1)
                        log_fn(f"  [{pos}/{len(need_s1_jobs)}] 失败：{job.src_path.name} -> {e}")
        else:
            log_fn("\n[第 1 步] 全部待处理歌曲均已命中既有中间产物缓存，自动跳过。")

        # ------------------------------------------------------------------
        # 按工作流步骤顺序批处理（每步模型整批只加载一次，结束即释放显存）
        # ------------------------------------------------------------------
        for step_idx, model_name in enumerate(active_steps, start=1):
            step_jobs = [
                j
                for j in active_jobs
                if not j.error and j.completed_step == step_idx - 1 and j.current_wav is not None
            ]
            reused_here = sum(
                1 for j in active_jobs if not j.error and j.completed_step >= step_idx
            )
            if reused_here and step_idx > 1:
                log_fn(
                    f"\n[第 {step_idx}/{total_steps} 步 · {model_name}] 已有 {reused_here} 首命中缓存，直接跳过。"
                )
            if not step_jobs:
                continue

            step_slug = _safe_model_slug(model_name)
            pri_dir = tmp_root / f"step_{step_idx:02d}_pri"
            sec_dir = tmp_root / f"step_{step_idx:02d}_sec"
            pri_dir.mkdir(parents=True, exist_ok=True)
            sec_dir.mkdir(parents=True, exist_ok=True)
            need_secondary = (step_idx == 1) or keep_intermediate

            step_workers = min(workers, len(step_jobs))
            tracker.update(
                stage_idx=step_idx,
                stage_name=f"加载第 {step_idx}/{total_steps} 步模型 · {model_name}",
                current_song="",
            )
            log_fn(
                f"\n[第 {step_idx}/{total_steps} 步 · {model_name}] 正在加载模型（共 {len(step_jobs)} 首，并行 {step_workers} 路）..."
            )

            def _mark_job_done(job: TrackJob, next_wav: Path | None, dt: float) -> None:
                if step_idx == total_steps:
                    job.current_wav = None
                else:
                    job.current_wav = next_wav
                job.completed_step = step_idx
                counts = list(tracker.step_done_counts)
                counts[step_idx - 1] += 1
                tracker.update(
                    step_done_counts=counts,
                    stage_done=counts[step_idx - 1],
                    step_elapsed=dt,
                    note=f"[第 {step_idx} 步 · {model_name}] {job.stem} ({dt:.1f}s)",
                )
                if step_idx == 1 and step_idx == total_steps:
                    log_fn(
                        f"    ✓ 已保存伴奏与主唱干声：{job.out_dry_vocal.name}（耗时 {dt:.1f}s）"
                    )
                elif step_idx == 1:
                    log_fn(
                        f"    ✓ 已保存伴奏：{job.out_instrumental.name}（耗时 {dt:.1f}s）"
                    )
                elif step_idx == total_steps:
                    log_fn(
                        f"    ✓ 已保存主唱干声：{job.out_dry_vocal.name}（耗时 {dt:.1f}s）"
                    )
                else:
                    log_fn(f"    ✓ 第 {step_idx} 步完成：{job.stem}（耗时 {dt:.1f}s）")

            def _mark_job_failed(job: TrackJob, err_text: str) -> None:
                job.error = f"第 {step_idx} 步 {model_name} 失败：{err_text.splitlines()[0]}"
                tracker.update(failed_songs=tracker.failed_songs + 1)
                log_fn(f"    ✗ 失败：{job.stem} -> {err_text.splitlines()[0]}")
                log_fn(err_text)

            if step_workers > 1:
                job_by_idx = {j.index: j for j in step_jobs}
                mp_ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(
                    max_workers=step_workers,
                    mp_context=mp_ctx,
                    initializer=_init_step_worker,
                    initargs=(model_name, device, is_half, agg, roformer_batch_size),
                ) as pool:
                    tracker.update(
                        stage_idx=step_idx,
                        stage_name=f"第 {step_idx}/{total_steps} 步（并行 {step_workers} 路）· {model_name}",
                        current_song=f"并行处理 {len(step_jobs)} 首",
                        stage_done=tracker.step_done_counts[step_idx - 1],
                        stage_total=len(jobs),
                    )
                    fut_map = {}
                    for job in step_jobs:
                        assert job.current_wav is not None
                        payload = {
                            "index": job.index,
                            "step_idx": step_idx,
                            "total_steps": total_steps,
                            "step_slug": step_slug,
                            "work_id": job.work_id,
                            "stem": job.stem,
                            "in_wav": str(job.current_wav),
                            "prep_dir": str(prep_dir),
                            "pri_dir": str(pri_dir),
                            "sec_dir": str(sec_dir),
                            "tmp_root": str(tmp_root),
                            "inter_dir": str(inter_dir),
                            "out_instrumental": str(job.out_instrumental),
                            "out_dry_vocal": str(job.out_dry_vocal),
                            "fmt": fmt,
                            "need_secondary": need_secondary,
                            "keep_intermediate": keep_intermediate,
                            "agg": agg,
                        }
                        fut_map[pool.submit(_run_step_job_worker, payload)] = job

                    for pos, fut in enumerate(as_completed(fut_map), start=1):
                        job = fut_map[fut]
                        try:
                            _, next_wav_s, dt, err_text = fut.result()
                            if err_text:
                                _mark_job_failed(job, err_text)
                            else:
                                log_fn(
                                    f"  [第 {step_idx}/{total_steps} 步 {pos}/{len(step_jobs)}] {model_name} 完成：{job.stem}"
                                )
                                _mark_job_done(
                                    job,
                                    Path(next_wav_s) if next_wav_s else None,
                                    dt,
                                )
                        except Exception as e:
                            _mark_job_failed(job, f"{e}\n{traceback.format_exc()}")
                _release_cuda()
                log_fn(f"[第 {step_idx}/{total_steps} 步结束] 已释放 {model_name} 并行进程显存。")
            else:
                backend = ""
                runner = None
                try:
                    backend, runner = _load_step_runner(
                        model_name,
                        device=device,
                        is_half=is_half,
                        agg=agg,
                        roformer_batch_size=roformer_batch_size,
                        log_fn=log_fn,
                    )
                    for pos, job in enumerate(step_jobs, start=1):
                        st = time.time()
                        tracker.update(
                            stage_idx=step_idx,
                            stage_name=f"第 {step_idx}/{total_steps} 步 · {model_name}",
                            current_song=job.stem,
                            stage_done=tracker.step_done_counts[step_idx - 1],
                            stage_total=len(jobs),
                        )
                        log_fn(
                            f"  [第 {step_idx}/{total_steps} 步 {pos}/{len(step_jobs)}] {model_name} 处理：{job.stem}"
                        )
                        try:
                            assert job.current_wav is not None
                            next_wav = _execute_single_job_in_step(
                                backend=backend,
                                runner=runner,
                                model_name=model_name,
                                step_idx=step_idx,
                                total_steps=total_steps,
                                step_slug=step_slug,
                                work_id=job.work_id,
                                stem=job.stem,
                                in_wav_path=job.current_wav,
                                prep_dir=prep_dir,
                                pri_dir=pri_dir,
                                sec_dir=sec_dir,
                                tmp_root=tmp_root,
                                inter_dir=inter_dir,
                                out_instrumental=job.out_instrumental,
                                out_dry_vocal=job.out_dry_vocal,
                                fmt=fmt,
                                need_secondary=need_secondary,
                                keep_intermediate=keep_intermediate,
                                agg=agg,
                                log_fn=log_fn,
                            )
                            _mark_job_done(job, next_wav, time.time() - st)
                        except Exception as e:
                            _mark_job_failed(job, f"{e}\n{traceback.format_exc()}")
                finally:
                    _unload_step_runner(backend, runner)
                    log_fn(f"[第 {step_idx}/{total_steps} 步结束] 已释放 {model_name} 显存。")

        succeeded = [j for j in active_jobs if not j.error]
        failed = [j for j in active_jobs if j.error]
        elapsed = round(time.time() - t0, 1)
        tracker.update(
            status=(
                ("partial" if succeeded or skipped_count else "error")
                if failed
                else "done"
            ),
            stage_idx=total_steps,
            stage_name="全部处理完成",
            current_song="",
            failed_songs=len(failed),
        )

        log_fn("\n" + "=" * 64)
        log_fn(
            f"[批量完成] 总计 {len(jobs)} 首 ｜ 成功 {len(succeeded)} 首 ｜ 跳过 {skipped_count} 首 ｜ 失败 {len(failed)} 首 ｜ 总耗时 {elapsed}s"
        )
        log_fn(f"  工作流：{' -> '.join(active_steps)}")
        log_fn(f"  伴奏保存目录：{ins_dir}")
        log_fn(f"  主唱干声目录：{vocal_dir}")
        if failed:
            log_fn("  失败清单：")
            for j in failed:
                log_fn(f"    - {j.src_path.name}: {j.error}")
        log_fn("=" * 64)

        return {
            "total": len(jobs),
            "succeeded": len(succeeded),
            "skipped": skipped_count,
            "failed": len(failed),
            "failed_items": [(j.src_path.name, j.error) for j in failed],
            "steps": active_steps,
            "output_dir": str(out_root),
            "ins_dir": str(ins_dir),
            "vocal_dir": str(vocal_dir),
            "elapsed": elapsed,
        }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量歌曲自定义工作流人声提取（支持 1~N 步及每步自选 UVR5 模型）"
    )
    parser.add_argument(
        "--input-dir", default="", help=r"待处理歌曲文件夹路径（支持 Windows 路径如 D:\Songs）"
    )
    parser.add_argument("--files", nargs="*", default=[], help="待处理歌曲文件路径列表（可多选）")
    parser.add_argument(
        "--output-dir",
        default="private_audio/separated_songs",
        help="输出根目录（自动创建 伴奏/ 与 主唱干声/ 子目录）",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        default=None,
        help="工作流模式：按顺序列出每一步使用的模型名称（空格或逗号分隔）；提供后覆盖 --no-harmony / --no-dereverb",
    )
    parser.add_argument(
        "--auto-download",
        action="store_true",
        help="缺失内置工作流模型权重时自动下载并校验",
    )
    parser.add_argument(
        "--no-harmony", action="store_true", help="兼容模式：跳过默认第 2 步 HP5 去和声"
    )
    parser.add_argument(
        "--no-dereverb", action="store_true", help="兼容模式：跳过默认第 3 步 FoxJoy 去混响"
    )
    parser.add_argument(
        "--format",
        default="wav",
        choices=["wav", "flac", "mp3", "m4a"],
        help="导出音频格式（默认 wav，便于直接进 Applio/混音）",
    )
    parser.add_argument(
        "--agg", type=int, default=10, help="VR 类模型（HP2/HP3/HP5/DeEcho）激进程度（0~20，默认 10）"
    )
    parser.add_argument(
        "--keep-intermediate", action="store_true", help="保留各步骤中间产物与分离轨"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="覆盖已存在的同名结果（默认跳过已处理歌曲）"
    )
    parser.add_argument(
        "--resume-intermediate",
        action="store_true",
        help="直接从第 1 步中间产物目录续跑后续步骤",
    )
    parser.add_argument("--device", default=None, help="计算设备（默认自动选 cuda/cpu）")
    parser.add_argument(
        "--fp32", action="store_true", help="强制使用 FP32 精度（默认 GPU 使用 FP16）"
    )
    parser.add_argument(
        "--batch-size", type=int, default=0, help="Roformer batch_size（0 为按显存自动选择）"
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="并行处理歌曲数量（默认 1；显存充足可设为 2~4）"
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = run_batch_pipeline(
        input_dir=args.input_dir,
        files=args.files,
        output_dir=args.output_dir,
        remove_harmony=not args.no_harmony,
        dereverb=not args.no_dereverb,
        steps=args.steps,
        auto_download=args.auto_download,
        export_format=args.format,
        agg=args.agg,
        keep_intermediate=args.keep_intermediate,
        skip_existing=not args.overwrite,
        resume_from_intermediate=args.resume_intermediate,
        device=args.device,
        is_half=False if args.fp32 else None,
        roformer_batch_size=args.batch_size,
        workers=args.workers,
        log_fn=lambda msg: print(msg, flush=True),
    )
    if summary["failed"] > 0 and summary["succeeded"] == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
