"""批量歌曲三步人声提取流水线（BS-Roformer -> HP5 去和声 -> FoxJoy 去混响）。

流程设计（按阶段批处理，每个模型整批只加载一次，阶段结束立即释放显存）：
1. 第一步（必选）：model_bs_roformer_ep_317_sdr_12.9755
   分离总人声 + 伴奏；伴奏直接保存到 <输出目录>/伴奏/ 留作后期混音。
2. 第二步（可选，有和声时开启）：HP5_only_main_vocal
   对第一步总人声去和声，仅保留主唱；单人清唱关闭该步可减少音质损耗。
3. 第三步（可选，默认开启）：onnx_dereverb_By_FoxJoy
   对主唱人声去混响（防电音），输出最终干声到 <输出目录>/主唱干声/。

用法示例：
    python -u tools/uvr5/batch_song_pipeline.py --input-dir private_audio/songs
    python -u tools/uvr5/batch_song_pipeline.py --files song1.mp3 song2.flac --no-harmony
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from dataclasses import dataclass
from pathlib import Path

if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

REPO_ROOT = Path(__file__).resolve().parents[2]
UVR5_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(UVR5_DIR) not in sys.path:
    sys.path.insert(0, str(UVR5_DIR))

from tools.portable_runtime import FFMPEG_EXE, FFPROBE_EXE, activate as _activate_runtime

_activate_runtime(change_cwd=False)

import torch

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
    fmt = fmt.lower().lstrip(".")
    if fmt == "wav":
        shutil.copy2(src_wav, dst_path)
        return

    if fmt == "flac":
        codec_args = ["-c:a", "flac"]
    elif fmt == "mp3":
        codec_args = ["-c:a", "libmp3lame", "-b:a", "320k"]
    elif fmt == "m4a":
        codec_args = ["-c:a", "aac", "-b:a", "256k"]
    else:
        raise ValueError(f"不支持的导出格式：{fmt}")

    cmd = [str(FFMPEG_EXE), "-y", "-v", "error", "-i", str(src_wav), "-vn", *codec_args, str(dst_path)]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not dst_path.is_file():
        raise RuntimeError(f"ffmpeg 导出 {fmt} 失败：{res.stderr.strip() or res.stdout.strip()}")


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check_required_models(remove_harmony: bool, dereverb: bool) -> list[str]:
    """检查本次流程所需模型文件是否齐全，返回缺失列表。"""
    missing: list[str] = []
    if not (WEIGHT_ROOT / f"{STEP1_MODEL}.ckpt").is_file():
        missing.append(f"{STEP1_MODEL}.ckpt")
    if remove_harmony and not (WEIGHT_ROOT / f"{STEP2_MODEL}.pth").is_file():
        missing.append(f"{STEP2_MODEL}.pth")
    if dereverb and not (WEIGHT_ROOT / STEP3_MODEL / "vocals.onnx").is_file():
        missing.append(f"{STEP3_MODEL}/vocals.onnx")
    return missing


@dataclass
class TrackJob:
    index: int
    src_path: Path
    stem: str
    work_id: str
    out_instrumental: Path
    out_dry_vocal: Path
    prep_wav: Path | None = None
    stage1_vocal_wav: Path | None = None
    stage2_vocal_wav: Path | None = None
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


def _safe_unlink_if_temp(path: Path | None, tmp_root: Path) -> None:
    if path is None:
        return
    try:
        if path.resolve().is_relative_to(tmp_root.resolve()):
            path.unlink(missing_ok=True)
    except Exception:
        pass


def run_batch_pipeline(
    input_dir: str = "",
    files: list[str] | None = None,
    output_dir: str = "private_audio/separated_songs",
    remove_harmony: bool = True,
    dereverb: bool = True,
    export_format: str = "wav",
    agg: int = 10,
    keep_intermediate: bool = False,
    skip_existing: bool = True,
    resume_from_intermediate: bool = False,
    device: str | None = None,
    is_half: bool | None = None,
    roformer_batch_size: int = 0,
    log_fn=print,
) -> dict:
    """执行批量歌曲三步提取流水线（临时目录落盘在输出目录下，避免 WSL /tmp 内存盘爆满）。"""
    t0 = time.time()
    fmt = export_format.lower().lstrip(".")
    if fmt not in {"wav", "flac", "mp3", "m4a"}:
        raise ValueError(f"不支持的导出格式：{export_format}")

    out_root = Path(normalize_user_path(output_dir) or "private_audio/separated_songs")
    if not out_root.is_absolute():
        out_root = (REPO_ROOT / out_root).resolve()
    ins_dir = out_root / "伴奏"
    vocal_dir = out_root / "主唱干声"
    inter_dir = out_root / "中间产物"
    ins_dir.mkdir(parents=True, exist_ok=True)
    vocal_dir.mkdir(parents=True, exist_ok=True)

    missing = check_required_models(remove_harmony=remove_harmony, dereverb=dereverb)
    if missing:
        raise FileNotFoundError(
            f"缺少 UVR5 模型文件：{', '.join(missing)}（目录：{WEIGHT_ROOT}）"
        )

    # 临时工作目录放在输出根目录下的隐藏文件夹（磁盘空间），不占用 WSL2 /tmp tmpfs 内存盘
    work_tmp_base = out_root / ".batch_tmp"
    work_tmp_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="run_", dir=str(work_tmp_base)) as tmp_str:
        tmp_root = Path(tmp_str)
        zip_dir = tmp_root / "00_zip"
        zip_dir.mkdir(parents=True, exist_ok=True)

        jobs: list[TrackJob] = []
        if resume_from_intermediate and not input_dir and not files:
            s1_inter_dir = inter_dir / "01_总人声"
            if not s1_inter_dir.is_dir():
                raise ValueError(f"未找到第一步中间产物目录：{s1_inter_dir}")
            inter_files = sorted(
                [p for p in s1_inter_dir.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in AUDIO_EXTS],
                key=lambda x: x.name.lower(),
            )
            if not inter_files:
                raise ValueError(f"目录 {s1_inter_dir} 中没有任何第一步人声文件可续跑。")
            for idx, p in enumerate(inter_files, start=1):
                stem = p.stem[:-4] if p.stem.endswith("_总人声") else p.stem
                out_ins = ins_dir / f"{stem}_伴奏.{fmt}"
                out_voc = vocal_dir / f"{stem}_主唱干声.{fmt}"
                job = TrackJob(
                    index=idx,
                    src_path=p,
                    stem=stem,
                    work_id=f"track_{idx:04d}",
                    out_instrumental=out_ins,
                    out_dry_vocal=out_voc,
                    stage1_vocal_wav=p,
                )
                if skip_existing and out_voc.is_file():
                    job.skipped = True
                jobs.append(job)
        else:
            audio_paths = collect_audio_files(input_dir=input_dir, files=files, zip_extract_dir=zip_dir)
            if not audio_paths:
                raise ValueError("未找到任何可处理的音频文件（支持 wav / mp3 / flac / m4a / ogg / aac / opus / zip）。")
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
                elif skip_existing and out_ins.is_file():
                    reused_s1 = _find_existing_stage_file(inter_dir / "01_总人声", stem, "总人声")
                    if reused_s1 is not None:
                        job.stage1_vocal_wav = reused_s1
                jobs.append(job)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if is_half is None:
            is_half = device.startswith("cuda")

        # 复用已生成的第二步去和声主唱（若有）
        for job in jobs:
            if not job.skipped and skip_existing and remove_harmony:
                reused_s2 = _find_existing_stage_file(inter_dir / "02_主唱去和声", job.stem, "去和声主唱")
                if reused_s2 is not None and (job.stage1_vocal_wav is not None or job.out_instrumental.is_file()):
                    job.stage2_vocal_wav = reused_s2

        active_jobs = [j for j in jobs if not j.skipped]
        skipped_count = len(jobs) - len(active_jobs)

        steps_desc = [f"1) {STEP1_MODEL}（人声+伴奏）"]
        if remove_harmony:
            steps_desc.append(f"2) {STEP2_MODEL}（去和声留主唱）")
        else:
            steps_desc.append("2) 跳过和声分离（单人清唱模式）")
        if dereverb:
            steps_desc.append(f"3) {STEP3_MODEL}（去混响防电音）")
        else:
            steps_desc.append("3) 跳过去混响")

        log_fn("=" * 64)
        log_fn(f"[批量歌曲处理] 共发现 {len(jobs)} 首歌曲（待处理 {len(active_jobs)} 首，跳过已存在 {skipped_count} 首）")
        log_fn(f"[设备配置] device={device}, is_half={is_half}, 导出格式={fmt}")
        log_fn(f"[输出目录] {out_root}")
        log_fn(f"  - 伴奏目录（留作后期混音）：{ins_dir}")
        log_fn(f"  - 主唱干声目录：{vocal_dir}")
        log_fn("[执行流水线] " + "  ->  ".join(steps_desc))
        log_fn("=" * 64)

        if not active_jobs:
            log_fn("[完成] 所有歌曲均已存在输出文件，已全部跳过。")
            return {
                "total": len(jobs),
                "succeeded": 0,
                "skipped": skipped_count,
                "failed": 0,
                "output_dir": str(out_root),
                "ins_dir": str(ins_dir),
                "vocal_dir": str(vocal_dir),
                "elapsed": round(time.time() - t0, 1),
            }

        prep_dir = tmp_root / "00_prep"
        s1_vocal_dir = tmp_root / "01_vocal"
        s1_ins_dir = tmp_root / "01_ins"
        s2_vocal_dir = tmp_root / "02_vocal"
        s2_harmony_dir = tmp_root / "02_harmony"
        s3_dry_dir = tmp_root / "03_dry"
        s3_reverb_dir = tmp_root / "03_reverb"
        for d in (prep_dir, s1_vocal_dir, s1_ins_dir, s2_vocal_dir, s2_harmony_dir, s3_dry_dir, s3_reverb_dir):
            d.mkdir(parents=True, exist_ok=True)

        # ------------------------------------------------------------------
        # 预处理：仅对尚未完成第一步的歌曲转为 44100Hz 双声道 WAV
        # ------------------------------------------------------------------
        need_s1_jobs = [j for j in active_jobs if j.stage1_vocal_wav is None and j.stage2_vocal_wav is None]
        if need_s1_jobs:
            log_fn(f"\n[准备阶段] 标准化音频格式（44.1kHz 双声道 WAV），共 {len(need_s1_jobs)} 首...")
            for pos, job in enumerate(need_s1_jobs, start=1):
                try:
                    job.prep_wav = _prepare_44100_stereo_wav(job.src_path, prep_dir / f"{job.work_id}.wav")
                    log_fn(f"  [{pos}/{len(need_s1_jobs)}] 就绪：{job.src_path.name}")
                except Exception as e:
                    job.error = f"预处理失败：{e}"
                    log_fn(f"  [{pos}/{len(need_s1_jobs)}] 失败：{job.src_path.name} -> {e}")
        else:
            log_fn("\n[第一步] 全部待处理歌曲均已命中既有总人声缓存，自动跳过 BS-Roformer。")

        stage1_jobs = [j for j in need_s1_jobs if not j.error and j.prep_wav is not None]

        # ------------------------------------------------------------------
        # 第一步：model_bs_roformer_ep_317_sdr_12.9755（整批仅加载一次）
        # ------------------------------------------------------------------
        if stage1_jobs:
            log_fn(f"\n[第一步 · {STEP1_MODEL}] 正在加载模型（整批仅加载一次）...")
            from bsroformer import Roformer_Loader

            roformer = None
            try:
                roformer = Roformer_Loader(
                    model_path=str(WEIGHT_ROOT / f"{STEP1_MODEL}.ckpt"),
                    config_path=str(WEIGHT_ROOT / f"{STEP1_MODEL}.yaml"),
                    device=device,
                    is_half=is_half,
                )
                if roformer_batch_size > 0:
                    roformer.config["inference"]["batch_size"] = roformer_batch_size
                elif device.startswith("cuda"):
                    # 6GB 显存卡自动保守使用 batch_size=1，防止长歌曲显存溢出
                    try:
                        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                        if total_vram_gb <= 8.5:
                            roformer.config["inference"]["batch_size"] = 1
                            log_fn(f"  检测到显存 {total_vram_gb:.1f} GB，已自动设置 BS-Roformer batch_size=1 保证稳定运行。")
                    except Exception:
                        pass

                for pos, job in enumerate(stage1_jobs, start=1):
                    st = time.time()
                    log_fn(f"  [第一步 {pos}/{len(stage1_jobs)}] 正在分离人声与伴奏：{job.src_path.name}")
                    try:
                        try:
                            roformer._path_audio_(
                                str(job.prep_wav), str(s1_ins_dir), str(s1_vocal_dir), "wav", False
                            )
                        except torch.cuda.OutOfMemoryError:
                            log_fn("    检测到显存不足，自动降级 batch_size=1 并重试...")
                            _release_cuda()
                            roformer.config["inference"]["batch_size"] = 1
                            roformer._path_audio_(
                                str(job.prep_wav), str(s1_ins_dir), str(s1_vocal_dir), "wav", False
                            )

                        voc_wav = s1_vocal_dir / f"{job.work_id}_vocals.wav"
                        ins_wav = s1_ins_dir / f"{job.work_id}_other.wav"
                        if not voc_wav.is_file() or not ins_wav.is_file():
                            raise RuntimeError("BS-Roformer 未生成预期的 vocals/other 输出文件")

                        # 立即导出伴奏，留着后期混音
                        _export_audio(ins_wav, job.out_instrumental, fmt)
                        if keep_intermediate:
                            _export_audio(
                                voc_wav,
                                inter_dir / "01_总人声" / f"{job.stem}_总人声.{fmt}",
                                fmt,
                            )
                        # 删除临时伴奏与预处理原曲，节省磁盘空间
                        ins_wav.unlink(missing_ok=True)
                        if job.prep_wav and job.prep_wav.is_file():
                            job.prep_wav.unlink(missing_ok=True)

                        job.stage1_vocal_wav = voc_wav
                        log_fn(
                            f"    ✓ 已保存伴奏：{job.out_instrumental.name}（耗时 {time.time() - st:.1f}s）"
                        )
                    except Exception as e:
                        job.error = f"第一步 BS-Roformer 失败：{e}"
                        log_fn(f"    ✗ 失败：{job.src_path.name} -> {e}")
                        traceback.print_exc()
            finally:
                if roformer is not None:
                    try:
                        del roformer.model
                    except Exception:
                        pass
                    del roformer
                _release_cuda()
                log_fn("[第一步结束] 已释放 BS-Roformer 显存。")

        # ------------------------------------------------------------------
        # 第二步：HP5_only_main_vocal（去和声，仅当歌曲有和声时做）
        # ------------------------------------------------------------------
        stage2_jobs = [
            j
            for j in active_jobs
            if not j.error and j.stage1_vocal_wav is not None and j.stage2_vocal_wav is None
        ]
        reused_s2_count = sum(
            1 for j in active_jobs if not j.error and j.stage2_vocal_wav is not None
        )
        if reused_s2_count:
            log_fn(f"\n[第二步] 已有 {reused_s2_count} 首命中既有去和声主唱缓存，直接复用进入第三步。")
        if stage2_jobs and remove_harmony:
            log_fn(f"\n[第二步 · {STEP2_MODEL}] 正在加载去和声模型（整批仅加载一次，共 {len(stage2_jobs)} 首）...")
            from vr import AudioPre

            hp5 = None
            try:
                hp5 = AudioPre(
                    agg=int(agg),
                    model_path=str(WEIGHT_ROOT / f"{STEP2_MODEL}.pth"),
                    device=device,
                    is_half=is_half,
                )
                for pos, job in enumerate(stage2_jobs, start=1):
                    st = time.time()
                    log_fn(f"  [第二步 {pos}/{len(stage2_jobs)}] 正在去除和声保留主唱：{job.stem}")
                    try:
                        assert job.stage1_vocal_wav is not None
                        ins_arg = str(s2_harmony_dir) if keep_intermediate else None
                        hp5._path_audio_(
                            str(job.stage1_vocal_wav),
                            ins_root=ins_arg,
                            vocal_root=str(s2_vocal_dir),
                            format="wav",
                            is_hp3=False,
                        )
                        src_base = job.stage1_vocal_wav.name
                        out_main = s2_vocal_dir / f"vocal_{src_base}_{int(agg)}.wav"
                        if not out_main.is_file():
                            raise RuntimeError(f"HP5 未生成预期主唱文件：{out_main.name}")

                        if keep_intermediate:
                            _export_audio(
                                out_main,
                                inter_dir / "02_主唱去和声" / f"{job.stem}_去和声主唱.{fmt}",
                                fmt,
                            )
                            out_harm = s2_harmony_dir / f"instrument_{src_base}_{int(agg)}.wav"
                            if out_harm.is_file():
                                _export_audio(
                                    out_harm,
                                    inter_dir / "02_分离出的和声" / f"{job.stem}_和声.{fmt}",
                                    fmt,
                                )
                                _safe_unlink_if_temp(out_harm, tmp_root)

                        # 仅清理临时目录中的第一步文件，绝不删除用户保留的中间产物
                        _safe_unlink_if_temp(job.stage1_vocal_wav, tmp_root)
                        job.stage2_vocal_wav = out_main
                        log_fn(f"    ✓ 去和声完成（耗时 {time.time() - st:.1f}s）")
                    except Exception as e:
                        job.error = f"第二步 HP5 去和声失败：{e}"
                        log_fn(f"    ✗ 失败：{job.stem} -> {e}")
                        traceback.print_exc()
            finally:
                if hp5 is not None:
                    try:
                        del hp5.model
                    except Exception:
                        pass
                    del hp5
                _release_cuda()
                log_fn("[第二步结束] 已释放 HP5 显存。")
        elif stage2_jobs:
            log_fn("\n[第二步] 已跳过和声分离（单人清唱无损直通第三步）。")
            for job in stage2_jobs:
                job.stage2_vocal_wav = job.stage1_vocal_wav

        # ------------------------------------------------------------------
        # 第三步：onnx_dereverb_By_FoxJoy（去混响，防电音）
        # ------------------------------------------------------------------
        stage3_jobs = [j for j in active_jobs if not j.error and j.stage2_vocal_wav is not None]
        if stage3_jobs and dereverb:
            log_fn(f"\n[第三步 · {STEP3_MODEL}] 正在加载去混响模型（整批仅加载一次，共 {len(stage3_jobs)} 首）...")
            from mdxnet import MDXNetDereverb

            mdx = None
            try:
                mdx = MDXNetDereverb(15)
                for pos, job in enumerate(stage3_jobs, start=1):
                    st = time.time()
                    log_fn(f"  [第三步 {pos}/{len(stage3_jobs)}] 正在去混响生成干声：{job.stem}")
                    try:
                        assert job.stage2_vocal_wav is not None
                        mdx._path_audio_(
                            str(job.stage2_vocal_wav),
                            str(s3_reverb_dir),
                            str(s3_dry_dir),
                            "wav",
                            False,
                        )
                        src_base = job.stage2_vocal_wav.name
                        dry_wav = s3_dry_dir / f"{src_base}_main_vocal.wav"
                        rev_wav = s3_reverb_dir / f"{src_base}_others.wav"
                        if not dry_wav.is_file():
                            raise RuntimeError(f"FoxJoy 去混响未生成预期干声文件：{dry_wav.name}")

                        _export_audio(dry_wav, job.out_dry_vocal, fmt)
                        if keep_intermediate and rev_wav.is_file():
                            _export_audio(
                                rev_wav,
                                inter_dir / "03_分离出的混响" / f"{job.stem}_混响.{fmt}",
                                fmt,
                            )

                        _safe_unlink_if_temp(dry_wav, tmp_root)
                        _safe_unlink_if_temp(rev_wav, tmp_root)
                        _safe_unlink_if_temp(job.stage2_vocal_wav, tmp_root)
                        log_fn(f"    ✓ 已保存主唱干声：{job.out_dry_vocal.name}（耗时 {time.time() - st:.1f}s）")
                    except Exception as e:
                        job.error = f"第三步 FoxJoy 去混响失败：{e}"
                        log_fn(f"    ✗ 失败：{job.stem} -> {e}")
                        traceback.print_exc()
            finally:
                if mdx is not None:
                    try:
                        del mdx.pred.model
                        del mdx.pred.model_
                    except Exception:
                        pass
                    del mdx
                _release_cuda()
                log_fn("[第三步结束] 已释放去混响模型资源。")
        elif stage3_jobs:
            log_fn("\n[第三步] 已跳过去混响，直接导出当前主唱人声。")
            for job in stage3_jobs:
                assert job.stage2_vocal_wav is not None
                _export_audio(job.stage2_vocal_wav, job.out_dry_vocal, fmt)
                _safe_unlink_if_temp(job.stage2_vocal_wav, tmp_root)

    succeeded = [j for j in active_jobs if not j.error]
    failed = [j for j in active_jobs if j.error]
    elapsed = round(time.time() - t0, 1)

    log_fn("\n" + "=" * 64)
    log_fn(
        f"[批量完成] 总计 {len(jobs)} 首 ｜ 成功 {len(succeeded)} 首 ｜ 跳过 {skipped_count} 首 ｜ 失败 {len(failed)} 首 ｜ 总耗时 {elapsed}s"
    )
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
        "output_dir": str(out_root),
        "ins_dir": str(ins_dir),
        "vocal_dir": str(vocal_dir),
        "elapsed": elapsed,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量歌曲三步人声提取（BS-Roformer -> HP5 去和声 -> FoxJoy 去混响）"
    )
    parser.add_argument("--input-dir", default="", help="待处理歌曲文件夹路径（支持 Windows 路径如 D:\\Songs）")
    parser.add_argument("--files", nargs="*", default=[], help="待处理歌曲文件路径列表（可多选）")
    parser.add_argument(
        "--output-dir",
        default="private_audio/separated_songs",
        help="输出根目录（自动创建 伴奏/ 与 主唱干声/ 子目录）",
    )
    parser.add_argument("--no-harmony", action="store_true", help="跳过第二步 HP5 去和声（适合单人清唱无和声）")
    parser.add_argument("--no-dereverb", action="store_true", help="跳过第三步 FoxJoy 去混响")
    parser.add_argument(
        "--format",
        default="wav",
        choices=["wav", "flac", "mp3", "m4a"],
        help="导出音频格式（默认 wav，便于直接进 Applio/混音）",
    )
    parser.add_argument("--agg", type=int, default=10, help="HP5 去和声激进程度（0~20，默认 10）")
    parser.add_argument("--keep-intermediate", action="store_true", help="保留中间产物（总人声、和声、混响）")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的同名结果（默认跳过已处理歌曲）")
    parser.add_argument(
        "--resume-intermediate",
        action="store_true",
        help="直接从 <output-dir>/中间产物/01_总人声/ 断点续跑第二步与第三步（无需重跑 BS-Roformer）",
    )
    parser.add_argument("--device", default=None, help="计算设备（默认自动选 cuda/cpu）")
    parser.add_argument("--fp32", action="store_true", help="强制使用 FP32 精度（默认 GPU 使用 FP16）")
    parser.add_argument("--batch-size", type=int, default=0, help="BS-Roformer batch_size（0 为按显存自动选择）")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = run_batch_pipeline(
        input_dir=args.input_dir,
        files=args.files,
        output_dir=args.output_dir,
        remove_harmony=not args.no_harmony,
        dereverb=not args.no_dereverb,
        export_format=args.format,
        agg=args.agg,
        keep_intermediate=args.keep_intermediate,
        skip_existing=not args.overwrite,
        resume_from_intermediate=args.resume_intermediate,
        device=args.device,
        is_half=False if args.fp32 else None,
        roformer_batch_size=args.batch_size,
        log_fn=lambda msg: print(msg, flush=True),
    )
    if summary["failed"] > 0 and summary["succeeded"] == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
