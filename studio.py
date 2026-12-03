"""Voice AI Studio — GPT-SoVITS 全流程 + Applio 歌声替换 统一公共入口。

启动方式：
    bash start.sh            # 默认监听 0.0.0.0:7860（自动提示 localhost 与 WSL IP）
    bash start.sh --share    # 额外开启 Gradio 公网链接（可绕过本地 TUN 代理）
"""

from __future__ import annotations

import argparse
import atexit
import collections
import html
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

REPO_ROOT = Path(__file__).resolve().parent
COSYVOICE_HOME = Path(os.environ.get("COSYVOICE_HOME") or Path.home() / ".local/share/voice-ai-studio/cosyvoice3")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr
import psutil

PUBLIC_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.gradio\.live")


def _get_wsl_ip() -> str:
    try:
        out = subprocess.check_output(["hostname", "-I"], text=True, timeout=2).strip()
        return out.split()[0] if out else ""
    except Exception:
        return ""


def _get_gpu_summary() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=3,
        ).strip()
        if out:
            return out.splitlines()[0]
    except Exception:
        pass
    return "未检测到 NVIDIA GPU（CPU 模式）"


def _find_conda_python(env_name: str, fallback_venv: Path | None = None) -> str | None:
    env_override = os.environ.get(f"{env_name.upper()}_PYTHON", "")
    if env_override and os.path.isfile(env_override):
        return env_override

    home = Path.home()
    candidates = [
        home / ".local/share/wsl-dev/toolchains/miniforge3/envs" / env_name / "bin/python",
        home / ".local/share/wsl-dev/conda-envs" / env_name / "bin/python",
        home / "miniforge3/envs" / env_name / "bin/python",
        home / "miniconda3/envs" / env_name / "bin/python",
        home / "anaconda3/envs" / env_name / "bin/python",
        Path("/opt/miniforge/envs") / env_name / "bin/python",
        Path("/opt/conda/envs") / env_name / "bin/python",
    ]
    if os.name == "nt":
        candidates.extend([
            home / "miniforge3/envs" / env_name / "python.exe",
            home / "miniconda3/envs" / env_name / "python.exe",
            home / "anaconda3/envs" / env_name / "python.exe",
            REPO_ROOT / "runtime/python.exe",
        ])
    if fallback_venv is not None:
        candidates.append(fallback_venv / "bin/python")
        candidates.append(fallback_venv / "Scripts/python.exe")

    for cand in candidates:
        if cand.is_file():
            return str(cand)

    if os.environ.get("CONDA_DEFAULT_ENV") == env_name:
        return sys.executable
    return None


def _is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _kill_proc_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    children = parent.children(recursive=True)
    for child in children:
        try:
            child.terminate()
        except psutil.Error:
            pass
    try:
        parent.terminate()
    except psutil.Error:
        pass
    _, alive = psutil.wait_procs([*children, parent], timeout=3)
    for proc in alive:
        try:
            proc.kill()
        except psutil.Error:
            pass


class ManagedService:
    def __init__(self, key: str, label: str, port: int, env_name: str, cwd: Path, fallback_venv: Path | None = None):
        self.key = key
        self.label = label
        self.port = port
        self.env_name = env_name
        self.cwd = cwd
        self.fallback_venv = fallback_venv
        self.proc: subprocess.Popen | None = None
        self.logs: collections.deque[str] = collections.deque(maxlen=160)
        self.public_url: str = ""
        self.started_at: float | None = None
        self._lock = threading.Lock()

    def python_bin(self) -> str | None:
        return _find_conda_python(self.env_name, self.fallback_venv)

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _reader_thread(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            text = line.rstrip("\r\n")
            with self._lock:
                self.logs.append(text)
                m = PUBLIC_URL_RE.search(text)
                if m:
                    self.public_url = m.group(0)

    def start(self, cmd: list[str], extra_env: dict[str, str]) -> str:
        with self._lock:
            if self.is_running():
                return f"{self.label} 已在运行（PID {self.proc.pid}，端口 {self.port}）。"
            py = self.python_bin()
            if not py:
                return f"无法启动 {self.label}：未检测到独立环境 {self.env_name}。"

            env = os.environ.copy()
            py_dir = str(Path(py).parent)
            env["PATH"] = py_dir + os.pathsep + env.get("PATH", "")
            lib_dir = str((Path(py).parent / ".." / "lib").resolve())
            if os.path.isdir(lib_dir):
                env["LD_LIBRARY_PATH"] = lib_dir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
            env["MPLBACKEND"] = "Agg"
            env["PYTHONUNBUFFERED"] = "1"
            env["GRADIO_ANALYTICS_ENABLED"] = "False"
            env.update(extra_env)

            self.logs.clear()
            self.public_url = ""
            self.started_at = time.time()
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(self.cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            t = threading.Thread(target=self._reader_thread, args=(self.proc,), daemon=True)
            t.start()
            return f"正在启动 {self.label}（PID {self.proc.pid}，端口 {self.port}），通常需 10 ~ 25 秒加载模型，点击「刷新状态」查看就绪链接。"

    def stop(self) -> str:
        with self._lock:
            if not self.is_running():
                self.proc = None
                self.public_url = ""
                return f"{self.label} 当前未运行。"
            assert self.proc is not None
            pid = self.proc.pid
            _kill_proc_tree(pid)
            self.proc = None
            self.public_url = ""
            self.started_at = None
            return f"已停止 {self.label}（PID {pid}）。"

    def status_html(self, wsl_ip: str) -> str:
        py = self.python_bin()
        if not py:
            return (
                f'<div class="studio-status studio-err">'
                f'<span class="dot dot-err"></span>'
                f'<span>环境缺失：未找到 <code>{self.env_name}</code></span>'
                f'</div>'
            )

        ready = _is_port_open(self.port)
        if self.is_running() or ready:
            if ready:
                pid_txt = f"PID {self.proc.pid}" if self.is_running() else "外部进程运行中"
                badge = f'<span class="dot dot-ok"></span><strong>运行中</strong>（{pid_txt} · 端口 {self.port}）'
            else:
                elapsed = int(time.time() - (self.started_at or time.time()))
                badge = f'<span class="dot dot-warn"></span><strong>启动加载中...</strong>（已耗时 {elapsed}s · 端口 {self.port}）'

            btns = []
            if self.public_url:
                btns.append(
                    f'<a class="studio-link-btn studio-link-primary" href="{self.public_url}" target="_blank" rel="noopener">直接打开公网界面 ↗</a>'
                )
            elif ready:
                btns.append(
                    f'<a class="studio-link-btn studio-link-primary" href="http://localhost:{self.port}" '
                    f'onclick="event.preventDefault(); window.open(\'http://\' + window.location.hostname + \':{self.port}\', \'_blank\');">'
                    f'直接打开界面 ↗</a>'
                )

            sub_links = [
                f'<a class="studio-sub-link" href="http://localhost:{self.port}" target="_blank" rel="noopener">localhost:{self.port}</a>'
            ]
            if wsl_ip:
                sub_links.append(
                    f'<a class="studio-sub-link" href="http://{wsl_ip}:{self.port}" target="_blank" rel="noopener">{wsl_ip}:{self.port}</a>'
                )
            if self.public_url:
                sub_links.append(
                    f'<a class="studio-sub-link" href="{self.public_url}" target="_blank" rel="noopener">{self.public_url}</a>'
                )

            return (
                f'<div class="studio-status">{badge}</div>'
                f'<div class="studio-links">{"".join(btns)}</div>'
                f'<div class="studio-sub-links">{" · ".join(sub_links)}</div>'
            )

        return (
            f'<div class="studio-status">'
            f'<span class="dot dot-idle"></span>'
            f'<span>未启动 · 端口 <code>{self.port}</code> · 环境 <code>{self.env_name}</code> 已就绪</span>'
            f'</div>'
        )

    def tail_logs(self, lines: int = 40) -> str:
        with self._lock:
            if not self.logs:
                return f"暂无 {self.label} 运行日志。"
            return "\n".join(list(self.logs)[-lines:])


SERVICES = {
    "gsv_full": ManagedService("gsv_full", "GPT-SoVITS 完整全流程", 9874, "GPTSoVITS", REPO_ROOT),
    "gsv_infer": ManagedService("gsv_infer", "GPT-SoVITS 纯推理", 9872, "GPTSoVITS", REPO_ROOT),
    "applio": ManagedService(
        "applio",
        "Applio 歌声替换",
        6969,
        "Applio",
        REPO_ROOT / "applio",
        fallback_venv=REPO_ROOT / "applio" / ".venv",
    ),
    "cosyvoice": ManagedService(
        "cosyvoice", "CosyVoice3 0.5B", 7866, "CosyVoice", REPO_ROOT, fallback_venv=COSYVOICE_HOME / "venv"
    ),
}

_BATCH_LOCK = threading.Lock()
_BATCH_PROC: subprocess.Popen | None = None
_BATCH_ROOT: Path | None = None
_BATCH_STOPPED = False
DEFAULT_BATCH_OUTPUT = "private_audio/separated_songs"
_BATCH_SONG_LOG = re.compile(r"^\s*\[(?:第一步|第二步|第三步) \d+/\d+\] 正在")
_BATCH_SEGMENTS = re.compile(r"^Processing:\s*\d+%\|.*?\|\s*(\d+/\d+)")


def _batch_output_root(output_dir: str) -> Path:
    from tools.uvr5.batch_song_pipeline import normalize_user_path

    return (REPO_ROOT / (normalize_user_path(output_dir) or DEFAULT_BATCH_OUTPUT)).resolve()


def _read_batch_progress(root: Path) -> dict:
    try:
        data = json.loads((root / "_batch_progress.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _batch_active_pid(progress: dict) -> int | None:
    if progress.get("status") != "running":
        return None
    try:
        pid = int(progress["pid"])
        proc = psutil.Process(pid)
        if proc.status() == psutil.STATUS_ZOMBIE or abs(proc.create_time() - float(progress["started_at"])) >= 300:
            return None
        script_path = REPO_ROOT / "tools/uvr5/batch_song_pipeline.py"
        for arg in proc.cmdline()[1:]:
            if Path(arg).name == script_path.name and (Path(proc.cwd()) / arg).resolve() == script_path:
                return pid
    except (KeyError, TypeError, ValueError, psutil.Error):
        pass
    return None


def _batch_status_snapshot(output_dir: str) -> tuple[str, str]:
    root = _batch_output_root(output_dir)
    progress = _read_batch_progress(root)
    with _BATCH_LOCK:
        proc = _BATCH_PROC if _BATCH_ROOT == root else None
        rc = proc.poll() if proc else None
        stopped = _BATCH_STOPPED if proc else False

    active_pid = _batch_active_pid(progress)
    state = progress.get("status", "idle")
    if stopped:
        state = "stopped"
    elif proc and (not active_pid or active_pid != proc.pid) and rc is None:
        progress = {}
        state = "starting"
    elif rc not in (None, 0) and state != "partial":
        state = "error"
    elif state == "running" and not active_pid:
        state = "interrupted"

    lines = progress.get("recent", [])
    segment = ""
    try:
        with (root / "_batch_run.log").open("rb") as log:
            if os.fstat(log.fileno()).st_mtime >= progress.get("started_at", 0):
                log.seek(max(0, log.seek(0, os.SEEK_END) - 32768))
                log_lines = log.read().decode("utf-8", errors="replace").splitlines()
                lines = [line for line in log_lines if "%|" not in line][-24:]
                if state == "running":
                    for line in reversed(log_lines):
                        if _BATCH_SONG_LOG.match(line):
                            break
                        if "%|" in line:
                            lines.append(line)
                            match = _BATCH_SEGMENTS.match(line)
                            if match:
                                segment = f"分段 {match[1]}"
                            break
    except OSError:
        pass

    labels = {
        "idle": ("idle", "待命"),
        "starting": ("warn", "正在启动分离进程"),
        "running": ("warn", f"处理中 · PID {active_pid}"),
        "done": ("ok", "批量处理完成"),
        "partial": ("warn", "处理结束，部分歌曲失败"),
        "stopped": ("idle", "已手动停止"),
        "interrupted": ("err", "进程已中断，可从中间产物续跑"),
        "error": ("err", "批处理失败，详情见日志"),
    }
    dot, label = labels.get(state, labels["idle"])
    badge = f'<div class="studio-status"><span class="dot dot-{dot}"></span><strong>{label}</strong></div>'
    if progress:
        total = int(progress.get("total_songs", 0))
        pct = float(progress.get("overall_pct", 0))
        phase = html.escape(str(progress.get("stage_name", "")))
        song = html.escape(str(progress.get("current_song", "")))
        device = html.escape(str(progress.get("device", "")))
        failed = int(progress.get("failed_songs", 0))
        steps = progress.get("steps") or []
        step_counts = progress.get("step_done_counts") or []
        if steps and len(step_counts) == len(steps):
            counts = [
                f"第{idx}步 {html.escape(str(name))} {int(done)}/{total}"
                for idx, (name, done) in enumerate(zip(steps, step_counts), start=1)
            ]
            counts.append(f"失败 {failed} 首")
        else:
            counts = [
                f'总人声与伴奏 {int(progress.get("s1_done", 0))}/{total}',
                f'去和声 {int(progress.get("s2_done", 0))}/{total}' if progress.get("remove_harmony") else "去和声已跳过",
                f'{"去混响" if progress.get("dereverb") else "导出干声"} {int(progress.get("s3_done", 0))}/{total}',
                f"失败 {failed} 首",
            ]
        updated = time.strftime("%H:%M:%S", time.localtime(progress.get("updated_at", 0)))
        detail = " · ".join(part for part in (phase, song, segment, device, f"更新于 {updated}") if part)
        badge += (
            f'<div class="studio-batch-progress"><div>{detail}</div>'
            f'<progress value="{pct}" max="100" aria-label="批量分离总进度"></progress>'
            f'<div>{pct:.1f}% · {" ｜ ".join(counts)}</div></div>'
        )

    return badge, "\n".join(lines) or "暂无批处理日志。"


def _stop_batch_proc(output_dir: str) -> tuple[str, str]:
    global _BATCH_STOPPED
    root = _batch_output_root(output_dir)
    with _BATCH_LOCK:
        proc = _BATCH_PROC if _BATCH_ROOT == root else None
        pid = proc.pid if proc and proc.poll() is None else _batch_active_pid(_read_batch_progress(root))
        if pid:
            _kill_proc_tree(pid)
            if proc and proc.pid == pid:
                _BATCH_STOPPED = True
    badge, _ = _batch_status_snapshot(output_dir)
    msg = f"已停止分离进程（PID {pid}）。" if pid else "当前输出目录没有正在运行的分离任务。"
    return badge, msg


def _package_batch_outputs(output_dir: str) -> tuple[str | None, str]:
    import tempfile

    from tools.uvr5.batch_song_pipeline import normalize_user_path

    out_root = Path(normalize_user_path(output_dir) or "private_audio/separated_songs")
    if not out_root.is_absolute():
        out_root = (REPO_ROOT / out_root).resolve()

    targets = [out_root / "伴奏", out_root / "主唱干声"]
    files_to_zip: list[tuple[Path, str]] = []
    for folder in targets:
        if folder.is_dir():
            for f in sorted(folder.iterdir()):
                if f.is_file() and not f.name.startswith("."):
                    files_to_zip.append((f, f"{folder.name}/{f.name}"))

    if not files_to_zip:
        return None, f"目录 {out_root} 下的「伴奏/」「主唱干声/」暂无可打包文件。"

    zip_path = Path(tempfile.gettempdir()) / f"separated_songs_{int(time.time())}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for src, arcname in files_to_zip:
            zf.write(src, arcname=arcname)
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    return str(zip_path), f"已打包 {len(files_to_zip)} 个音频文件（{size_mb:.1f} MB），点击上方文件即可下载。"


def _batch_append_from_drop(incoming, current_queue):
    from tools.uvr5.batch_song_pipeline import stage_uploaded_files

    new_queue, preview = stage_uploaded_files(incoming, current_queue)
    return new_queue, preview, None


def _batch_append_from_btn(incoming, current_queue):
    from tools.uvr5.batch_song_pipeline import stage_uploaded_files

    new_queue, preview = stage_uploaded_files(incoming, current_queue)
    return new_queue, preview


def _batch_remove_last(current_queue):
    from tools.uvr5.batch_song_pipeline import remove_last_staged

    return remove_last_staged(current_queue)


def _batch_clear_queue(current_queue):
    from tools.uvr5.batch_song_pipeline import clear_staged_queue

    return clear_staged_queue(current_queue)


def _launch_batch_subprocess(cmd: list[str], py: str, output_dir: str) -> tuple[str, str]:
    global _BATCH_PROC, _BATCH_ROOT, _BATCH_STOPPED
    root = _batch_output_root(output_dir)
    env = os.environ.copy()
    py_dir = str(Path(py).parent)
    env["PATH"] = py_dir + os.pathsep + env.get("PATH", "")
    lib_dir = str((Path(py).parent / ".." / "lib").resolve())
    if os.path.isdir(lib_dir):
        env["LD_LIBRARY_PATH"] = lib_dir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{REPO_ROOT / 'tools' / 'uvr5'}"
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    env["TQDM_MININTERVAL"] = "2.0"

    try:
        with _BATCH_LOCK:
            if _BATCH_PROC is not None and _BATCH_PROC.poll() is None and _BATCH_ROOT != root:
                return '<div class="studio-status">另一个输出目录的任务仍在运行。</div>', str(_BATCH_ROOT)
            if not (_BATCH_PROC and _BATCH_PROC.poll() is None) and not _batch_active_pid(_read_batch_progress(root)):
                root.mkdir(parents=True, exist_ok=True)
                with (root / "_batch_run.log").open("w", encoding="utf-8") as log:
                    _BATCH_PROC = subprocess.Popen(
                        cmd,
                        cwd=str(REPO_ROOT),
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=os.name != "nt",
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                    )
                _BATCH_ROOT = root
                _BATCH_STOPPED = False
    except OSError as exc:
        return '<div class="studio-status studio-err">分离进程启动失败</div>', str(exc)
    return _batch_status_snapshot(output_dir)


def _batch_python_bin() -> str:
    return SERVICES["gsv_full"].python_bin() or sys.executable


def _workflow_model_choices() -> list[str]:
    from tools.uvr5.batch_song_pipeline import list_workflow_model_choices

    return list_workflow_model_choices()


def _workflow_step_visibility(step_count: int):
    n = max(1, min(5, int(step_count or 1)))
    return tuple(gr.update(visible=(i <= n)) for i in range(1, 6))


def _collect_workflow_steps(
    step_count: int,
    step1_model: str,
    step2_model: str,
    step3_model: str,
    step4_model: str,
    step5_model: str,
    custom_workflow: str,
) -> list[str]:
    from tools.uvr5.batch_song_pipeline import resolve_workflow_steps

    if (custom_workflow or "").strip():
        return resolve_workflow_steps(steps=custom_workflow.strip())
    n = max(1, min(5, int(step_count or 1)))
    slots = [step1_model, step2_model, step3_model, step4_model, step5_model]
    return resolve_workflow_steps(steps=slots[:n])


def _run_batch_song_separation(
    staged_queue,
    pending_drop,
    input_dir: str,
    output_dir: str,
    step_count: int,
    step1_model: str,
    step2_model: str,
    step3_model: str,
    step4_model: str,
    step5_model: str,
    custom_workflow: str,
    auto_download: bool,
    export_format: str,
    agg: int,
    keep_intermediate: bool,
    skip_existing: bool,
    workers: int = 1,
):
    py = _batch_python_bin()

    file_list: list[str] = []
    for source in (staged_queue, pending_drop):
        if not source:
            continue
        items = source if isinstance(source, (list, tuple)) else [source]
        for item in items:
            p = item if isinstance(item, (str, Path)) else getattr(item, "name", "")
            if p and str(p) not in file_list:
                file_list.append(str(p))

    if not file_list and not (input_dir or "").strip():
        return '<div class="studio-status studio-err"><span class="dot dot-err"></span><span>请先拖入歌曲或填写歌曲文件夹路径</span></div>', "请先多次拖入单首/多首歌曲加入待处理队列，或填写待处理歌曲文件夹路径（支持直接粘贴 Windows 路径如 D:\\Songs 或 Colab Drive 路径）。"

    try:
        steps = _collect_workflow_steps(
            step_count, step1_model, step2_model, step3_model, step4_model, step5_model, custom_workflow
        )
    except ValueError as exc:
        return '<div class="studio-status studio-err"><span class="dot dot-err"></span><span>工作流配置无效</span></div>', str(exc)

    cmd = [
        py,
        "-u",
        str(REPO_ROOT / "tools/uvr5/batch_song_pipeline.py"),
        "--output-dir",
        (output_dir or "private_audio/separated_songs").strip(),
        "--format",
        export_format,
        "--agg",
        str(int(agg)),
        "--workers",
        str(max(1, int(workers or 1))),
        "--steps",
        *steps,
    ]
    if auto_download:
        cmd.append("--auto-download")
    if (input_dir or "").strip():
        cmd.extend(["--input-dir", input_dir.strip()])
    if file_list:
        cmd.append("--files")
        cmd.extend(file_list)
    if keep_intermediate:
        cmd.append("--keep-intermediate")
    if not skip_existing:
        cmd.append("--overwrite")

    return _launch_batch_subprocess(cmd, py, output_dir)


def _resume_batch_from_intermediate(
    output_dir: str,
    step_count: int,
    step1_model: str,
    step2_model: str,
    step3_model: str,
    step4_model: str,
    step5_model: str,
    custom_workflow: str,
    auto_download: bool,
    export_format: str,
    agg: int,
    keep_intermediate: bool,
    workers: int = 1,
):
    py = _batch_python_bin()
    try:
        steps = _collect_workflow_steps(
            step_count, step1_model, step2_model, step3_model, step4_model, step5_model, custom_workflow
        )
    except ValueError as exc:
        return '<div class="studio-status studio-err"><span class="dot dot-err"></span><span>工作流配置无效</span></div>', str(exc)

    cmd = [
        py,
        "-u",
        str(REPO_ROOT / "tools/uvr5/batch_song_pipeline.py"),
        "--output-dir",
        (output_dir or "private_audio/separated_songs").strip(),
        "--format",
        export_format,
        "--agg",
        str(int(agg)),
        "--workers",
        str(max(1, int(workers or 1))),
        "--steps",
        *steps,
        "--resume-intermediate",
    ]
    if auto_download:
        cmd.append("--auto-download")
    if keep_intermediate:
        cmd.append("--keep-intermediate")
    return _launch_batch_subprocess(cmd, py, output_dir)


def _mix_audio_tracks_ui(
    vocal_file,
    vocal_path_text: str,
    acc_file,
    acc_path_text: str,
    output_wav_text: str,
    vocal_weight: float,
    acc_weight: float,
) -> tuple[str, str | None]:
    from tools.uvr5.batch_song_pipeline import mix_vocal_and_accompaniment

    v_src = (vocal_path_text or "").strip() or (
        vocal_file if isinstance(vocal_file, str) else getattr(vocal_file, "name", "")
    )
    a_src = (acc_path_text or "").strip() or (
        acc_file if isinstance(acc_file, str) else getattr(acc_file, "name", "")
    )
    if not v_src or not a_src:
        return "请分别上传或填写「人声」和「伴奏」文件路径。", None

    out_text = (output_wav_text or "").strip()
    if not out_text:
        out_dir = REPO_ROOT / "private_audio" / "mixed_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_text = str(out_dir / f"mixed_{time.strftime('%Y%m%d_%H%M%S')}.wav")
    elif not Path(out_text).is_absolute():
        out_text = str((REPO_ROOT / out_text).resolve())

    try:
        out_path = mix_vocal_and_accompaniment(
            vocal_path=v_src,
            accompaniment_path=a_src,
            output_wav=out_text,
            vocal_weight=float(vocal_weight),
            accompaniment_weight=float(acc_weight),
        )
        size_mb = out_path.stat().st_size / (1024 * 1024)
        return f"合轨完成：{out_path}（{size_mb:.1f} MB）", str(out_path)
    except Exception as exc:
        return f"合轨失败：{exc}", None


def _cleanup_all() -> None:
    for svc in SERVICES.values():
        if svc.is_running():
            svc.stop()


atexit.register(_cleanup_all)


def _scan_local_assets() -> tuple[int, int, int, int]:
    gpt_count = 0
    sovits_count = 0
    for d in REPO_ROOT.iterdir():
        if not d.is_dir():
            continue
        if d.name.startswith("GPT_weights"):
            gpt_count += sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() == ".ckpt")
        elif d.name.startswith("SoVITS_weights"):
            sovits_count += sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() == ".pth")

    applio_count = 0
    applio_logs = REPO_ROOT / "applio" / "logs"
    skip = {"mute", "mute_spin", "mute_spin-v2", "reference"}
    if applio_logs.is_dir():
        for exp in applio_logs.iterdir():
            if exp.is_dir() and exp.name not in skip:
                applio_count += sum(
                    1
                    for f in exp.iterdir()
                    if f.is_file() and f.suffix.lower() == ".pth" and not f.name.startswith(("G_", "D_"))
                )

    audio_count = 0
    audio_dir = REPO_ROOT / "private_audio"
    audio_exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}
    if audio_dir.is_dir():
        audio_count = sum(1 for f in audio_dir.rglob("*") if f.is_file() and f.suffix.lower() in audio_exts)
    return gpt_count, sovits_count, applio_count, audio_count


def _is_applio_pretrained_filename(name: str) -> bool:
    low = name.lower()
    return low.endswith(".pth") and (
        low.startswith(("g-f0", "d-f0", "f0g", "f0d", "g_", "d_"))
        or "titan" in low
        or "pretrain" in low
    )


def _import_weights_from_ui(files, target_target: str, applio_model_name: str) -> str:
    if not files:
        return "请先选择要归位的权重文件（支持 .zip / .ckpt / .pth / .index）。"
    if not isinstance(files, (list, tuple)):
        files = [files]

    saved: list[str] = []
    applio_custom_pretrain_dir = REPO_ROOT / "applio" / "rvc" / "models" / "pretraineds" / "custom"
    for item in files:
        src = Path(item if isinstance(item, (str, Path)) else item.name)
        if not src.is_file():
            continue
        ext = src.suffix.lower()
        if target_target == "Applio 预训练底模 (G/D)":
            applio_custom_pretrain_dir.mkdir(parents=True, exist_ok=True)
            if ext == ".zip":
                with zipfile.ZipFile(src, "r") as zf:
                    for m in zf.infolist():
                        if m.is_dir() or "__MACOSX" in m.filename:
                            continue
                        mp = Path(m.filename.replace("\\", "/"))
                        if mp.suffix.lower() != ".pth":
                            continue
                        dst = applio_custom_pretrain_dir / mp.name
                        with zf.open(m, "r") as rf, open(dst, "wb") as wf:
                            shutil.copyfileobj(rf, wf)
                        saved.append(str(dst.relative_to(REPO_ROOT)))
            elif ext == ".pth":
                dst = applio_custom_pretrain_dir / src.name
                shutil.copy2(src, dst)
                saved.append(str(dst.relative_to(REPO_ROOT)))
        elif target_target == "Applio 歌声模型":
            model_name = (applio_model_name or src.stem).strip() or "my_singer"
            dst_dir = REPO_ROOT / "applio" / "logs" / model_name
            if ext == ".zip":
                with zipfile.ZipFile(src, "r") as zf:
                    for m in zf.infolist():
                        if m.is_dir() or "__MACOSX" in m.filename:
                            continue
                        mp = Path(m.filename.replace("\\", "/"))
                        if mp.suffix.lower() not in {".pth", ".index"}:
                            continue
                        target_folder = (
                            applio_custom_pretrain_dir
                            if _is_applio_pretrained_filename(mp.name)
                            else dst_dir
                        )
                        target_folder.mkdir(parents=True, exist_ok=True)
                        dst = target_folder / mp.name
                        with zf.open(m, "r") as rf, open(dst, "wb") as wf:
                            shutil.copyfileobj(rf, wf)
                        saved.append(str(dst.relative_to(REPO_ROOT)))
            elif ext in {".pth", ".index"}:
                target_folder = (
                    applio_custom_pretrain_dir
                    if _is_applio_pretrained_filename(src.name)
                    else dst_dir
                )
                target_folder.mkdir(parents=True, exist_ok=True)
                dst = target_folder / src.name
                shutil.copy2(src, dst)
                saved.append(str(dst.relative_to(REPO_ROOT)))
        elif target_target == "UVR5 自定义模型权重":
            uvr_dir = REPO_ROOT / "tools" / "uvr5" / "uvr5_weights"
            uvr_dir.mkdir(parents=True, exist_ok=True)
            if ext == ".zip":
                with zipfile.ZipFile(src, "r") as zf:
                    for m in zf.infolist():
                        if m.is_dir() or "__MACOSX" in m.filename:
                            continue
                        mp = Path(m.filename.replace("\\", "/"))
                        if mp.suffix.lower() not in {".ckpt", ".pth", ".yaml", ".onnx"}:
                            continue
                        dst = uvr_dir / mp.name
                        with zf.open(m, "r") as rf, open(dst, "wb") as wf:
                            shutil.copyfileobj(rf, wf)
                        saved.append(str(dst.relative_to(REPO_ROOT)))
            elif ext in {".ckpt", ".pth", ".yaml", ".onnx"}:
                dst = uvr_dir / src.name
                shutil.copy2(src, dst)
                saved.append(str(dst.relative_to(REPO_ROOT)))
        else:
            # GPT-SoVITS 归位
            if ext == ".zip":
                with zipfile.ZipFile(src, "r") as zf:
                    for m in zf.infolist():
                        if m.is_dir() or "__MACOSX" in m.filename:
                            continue
                        mp = Path(m.filename.replace("\\", "/"))
                        mext = mp.suffix.lower()
                        if mext not in {".ckpt", ".pth"}:
                            continue
                        if len(mp.parts) > 1 and (
                            mp.parts[0].startswith("GPT_weights") or mp.parts[0].startswith("SoVITS_weights")
                        ):
                            dst_dir = REPO_ROOT / mp.parts[0]
                        else:
                            dst_dir = REPO_ROOT / ("GPT_weights_v2Pro" if mext == ".ckpt" else "SoVITS_weights_v2Pro")
                        dst_dir.mkdir(parents=True, exist_ok=True)
                        dst = dst_dir / mp.name
                        with zf.open(m, "r") as rf, open(dst, "wb") as wf:
                            shutil.copyfileobj(rf, wf)
                        saved.append(str(dst.relative_to(REPO_ROOT)))
            elif ext == ".ckpt":
                dst_dir = REPO_ROOT / "GPT_weights_v2Pro"
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / src.name
                shutil.copy2(src, dst)
                saved.append(str(dst.relative_to(REPO_ROOT)))
            elif ext == ".pth":
                dst_dir = REPO_ROOT / "SoVITS_weights_v2Pro"
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / src.name
                shutil.copy2(src, dst)
                saved.append(str(dst.relative_to(REPO_ROOT)))

    if not saved:
        return "未找到可归位的模型文件（仅处理 .ckpt / .pth / .index 或包含它们的 .zip）。"
    return f"已归位 {len(saved)} 个权重文件：\n" + "\n".join(f"- {s}" for s in saved)


STUDIO_CSS = """
:root {
  --studio-bg: #0f1115;
  --studio-surface: #171a21;
  --studio-border: #2a2f3a;
  --studio-text: #eef1f6;
  --studio-muted: #98a2b3;
  --studio-accent: #2563eb;
  --studio-space-2: 8px;
  --studio-radius-sm: 6px;
  --studio-radius-md: 10px;
}
.gradio-container {
  max-width: 1120px !important;
  margin: 0 auto !important;
  font-variant-numeric: tabular-nums;
}
.studio-card {
  border: 1px solid var(--studio-border) !important;
  border-radius: var(--studio-radius-md) !important;
  padding: 16px !important;
  background: var(--studio-surface) !important;
}
.studio-kpi {
  font-size: 13px;
  color: var(--studio-muted);
  border-bottom: 1px solid var(--studio-border);
  padding-bottom: 12px;
  margin-bottom: 12px;
}
.studio-status {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  margin: 8px 0;
}
.studio-batch-progress { margin-block: var(--studio-space-2); }
.studio-batch-progress progress {
  display: block;
  width: 100%;
  accent-color: var(--studio-accent);
  margin-block: var(--studio-space-2);
}
.dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}
.dot-ok { background: #22c55e; }
.dot-warn { background: #f59e0b; }
.dot-idle { background: #64748b; }
.dot-err { background: #ef4444; }
.studio-links {
  margin: 10px 0 6px 0;
}
.studio-link-btn {
  display: inline-block;
  padding: 6px 14px;
  border-radius: var(--studio-radius-sm);
  font-size: 13px;
  font-weight: 600;
  text-decoration: none !important;
  cursor: pointer;
}
.studio-link-primary {
  background: var(--studio-accent);
  color: #ffffff !important;
}
.studio-link-primary:hover {
  opacity: 0.9;
}
.studio-sub-links {
  font-size: 12px;
  color: var(--studio-muted);
  margin-bottom: 6px;
  word-break: break-all;
}
.studio-sub-link {
  color: #60a5fa !important;
  text-decoration: underline !important;
}
"""


def _wait_until_ready(svc: ManagedService, use_share: bool, wsl_ip: str, start_msg: str, timeout: int = 45):
    yield start_msg, svc.status_html(wsl_ip), svc.tail_logs(25)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not svc.is_running():
            yield f"{svc.label} 启动异常退出，请展开下方日志查看原因。", svc.status_html(wsl_ip), svc.tail_logs(35)
            return
        port_ok = _is_port_open(svc.port)
        if port_ok and (not use_share or svc.public_url):
            ready_url = svc.public_url or f"http://localhost:{svc.port}"
            yield f"{svc.label} 已就绪，请点击卡片上的「直接打开界面」进入（{ready_url}）。", svc.status_html(wsl_ip), svc.tail_logs(25)
            return
        time.sleep(1.0)
        yield f"{svc.label} 启动加载中...", svc.status_html(wsl_ip), svc.tail_logs(25)
    yield f"{svc.label} 仍在后台加载中，可稍候点击「刷新状态与日志」。", svc.status_html(wsl_ip), svc.tail_logs(30)


def build_portal() -> gr.Blocks:
    wsl_ip = _get_wsl_ip()

    def render_overview() -> str:
        gpu = _get_gpu_summary()
        gpt_n, sovits_n, applio_n, audio_n = _scan_local_assets()
        gsv_ok = "就绪" if SERVICES["gsv_full"].python_bin() else "未安装"
        app_ok = "就绪" if SERVICES["applio"].python_bin() else "未安装"
        cosy_ok = "就绪" if SERVICES["cosyvoice"].python_bin() else "未安装"
        ip_hint = f" ｜ WSL IP: `{wsl_ip}`" if wsl_ip else ""
        return (
            f"**硬件**：`{gpu}`{ip_hint}\n\n"
            f"**环境**：`GPTSoVITS (Py3.10)` {gsv_ok} ｜ `Applio (Py3.12)` {app_ok} ｜ `CosyVoice3` {cosy_ok}  \n"
            f"**本地资产**：GPT 权重 `{gpt_n}` ｜ SoVITS 权重 `{sovits_n}` ｜ Applio 歌手模型 `{applio_n}` ｜ 私有音频 `{audio_n}`"
        )

    def refresh_all():
        return (
            render_overview(),
            SERVICES["gsv_full"].status_html(wsl_ip),
            SERVICES["gsv_infer"].status_html(wsl_ip),
            SERVICES["applio"].status_html(wsl_ip),
            SERVICES["cosyvoice"].status_html(""),
            SERVICES["gsv_full"].tail_logs(25),
            SERVICES["gsv_infer"].tail_logs(25),
            SERVICES["applio"].tail_logs(25),
            SERVICES["cosyvoice"].tail_logs(25),
        )

    def start_gsv_full(use_share: bool):
        svc = SERVICES["gsv_full"]
        py = svc.python_bin()
        if not py:
            yield "未检测到 GPTSoVITS 环境。", svc.status_html(wsl_ip), svc.tail_logs()
            return
        msg = svc.start(
            [py, "-u", "webui.py", "zh_CN"],
            {
                "PYTHONPATH": f"{REPO_ROOT}{os.pathsep}{REPO_ROOT / 'GPT_SoVITS'}",
                "language": "zh_CN",
                "is_share": "True" if use_share else "False",
                "is_half": "True",
            },
        )
        yield from _wait_until_ready(svc, use_share, wsl_ip, msg, timeout=45)

    def stop_gsv_full():
        svc = SERVICES["gsv_full"]
        msg = svc.stop()
        return msg, svc.status_html(wsl_ip), svc.tail_logs()

    def start_gsv_infer(use_share: bool, use_fast: bool):
        svc = SERVICES["gsv_infer"]
        py = svc.python_bin()
        if not py:
            yield "未检测到 GPTSoVITS 环境。", svc.status_html(wsl_ip), svc.tail_logs()
            return
        script = "GPT_SoVITS/inference_webui_fast.py" if use_fast else "GPT_SoVITS/inference_webui.py"
        msg = svc.start(
            [py, "-u", script, "zh_CN"],
            {
                "PYTHONPATH": f"{REPO_ROOT}{os.pathsep}{REPO_ROOT / 'GPT_SoVITS'}",
                "language": "zh_CN",
                "is_share": "True" if use_share else "False",
                "is_half": "True",
                "infer_ttswebui": str(svc.port),
                "GRADIO_SERVER_NAME": "0.0.0.0",
            },
        )
        yield from _wait_until_ready(svc, use_share, wsl_ip, msg, timeout=60)

    def stop_gsv_infer():
        svc = SERVICES["gsv_infer"]
        msg = svc.stop()
        return msg, svc.status_html(wsl_ip), svc.tail_logs()

    def start_applio(use_share: bool):
        svc = SERVICES["applio"]
        py = svc.python_bin()
        if not py:
            yield "未检测到 Applio 环境。", svc.status_html(wsl_ip), svc.tail_logs()
            return
        cmd = [py, "-u", "app.py", "--port", str(svc.port), "--server-name", "0.0.0.0"]
        if use_share:
            cmd.append("--share")
        msg = svc.start(cmd, {})
        yield from _wait_until_ready(svc, use_share, wsl_ip, msg, timeout=45)

    def stop_applio():
        svc = SERVICES["applio"]
        msg = svc.stop()
        return msg, svc.status_html(wsl_ip), svc.tail_logs()

    def start_cosyvoice():
        svc = SERVICES["cosyvoice"]
        py = svc.python_bin()
        if not py or not (COSYVOICE_HOME / "model" / "cosyvoice3.yaml").is_file():
            yield "请先运行 bash install-cosyvoice.sh。", svc.status_html(""), svc.tail_logs()
            return
        cmd = ["bash", "go-cosyvoice-webui.sh", "--port", str(svc.port)]
        msg = svc.start(cmd, {"COSYVOICE_PYTHON": py})
        yield from _wait_until_ready(svc, False, "", msg, timeout=90)

    def stop_cosyvoice():
        svc = SERVICES["cosyvoice"]
        return svc.stop(), svc.status_html(""), svc.tail_logs()

    def stop_all_services():
        msgs = [svc.stop() for svc in SERVICES.values()]
        return (
            " ｜ ".join(msgs),
            render_overview(),
            SERVICES["gsv_full"].status_html(wsl_ip),
            SERVICES["gsv_infer"].status_html(wsl_ip),
            SERVICES["applio"].status_html(wsl_ip),
            SERVICES["cosyvoice"].status_html(""),
        )

    is_colab = bool(os.environ.get("COLAB_RELEASE_TAG") or os.path.isdir("/content"))
    wf_choices = _workflow_model_choices()

    with gr.Blocks(title="Voice AI Studio", css=STUDIO_CSS) as demo:
        gr.Markdown("# Voice AI Studio")
        overview_md = gr.Markdown(value=render_overview, elem_classes=["studio-kpi"])

        with gr.Row():
            share_toggle = gr.Checkbox(
                label="为启动的服务开启 Gradio 公网链接（穿透 TUN / Colab 远程访问）",
                value=is_colab,
            )
            btn_refresh = gr.Button("刷新状态与日志", variant="primary")
            btn_stop_all = gr.Button("停止全部服务（释放显存）", variant="stop")

        notice_box = gr.Textbox(label="操作反馈", interactive=False, lines=1)

        with gr.Tabs():
            with gr.Tab("1. 服务控制台"):
                with gr.Row():
                    with gr.Column(elem_classes=["studio-card"]):
                        gr.Markdown("### GPT-SoVITS 完整全流程\n预处理（UVR5 / 切分 / ASR / 标注）→ 训练 → 推理")
                        gsv_full_status = gr.HTML(value=lambda: SERVICES["gsv_full"].status_html(wsl_ip))
                        with gr.Row():
                            btn_start_gsv_full = gr.Button("启动全流程", variant="primary")
                            btn_stop_gsv_full = gr.Button("停止")

                    with gr.Column(elem_classes=["studio-card"]):
                        gr.Markdown("### GPT-SoVITS 纯推理\n直接加载本地 `.ckpt` + `.pth` 合成中文语音")
                        gsv_infer_status = gr.HTML(value=lambda: SERVICES["gsv_infer"].status_html(wsl_ip))
                        fast_toggle = gr.Checkbox(label="启用并行加速推理版", value=False)
                        with gr.Row():
                            btn_start_gsv_infer = gr.Button("启动纯推理", variant="primary")
                            btn_stop_gsv_infer = gr.Button("停止")

                    with gr.Column(elem_classes=["studio-card"]):
                        gr.Markdown("### Applio 歌声替换\nAI 翻唱、RMVPE 音高提取与歌手模型训练")
                        applio_status = gr.HTML(value=lambda: SERVICES["applio"].status_html(wsl_ip))
                        with gr.Row():
                            btn_start_applio = gr.Button("启动 Applio", variant="primary")
                            btn_stop_applio = gr.Button("停止")

                    with gr.Column(elem_classes=["studio-card"]):
                        gr.Markdown("### CosyVoice3 0.5B\n用参考音频和逐字稿在本机合成语音")
                        cosyvoice_status = gr.HTML(value=lambda: SERVICES["cosyvoice"].status_html(""))
                        with gr.Row():
                            btn_start_cosyvoice = gr.Button("启动 CosyVoice3", variant="primary")
                            btn_stop_cosyvoice = gr.Button("停止")

                with gr.Accordion("服务运行日志（启动后点「刷新状态与日志」查看最新链接）", open=False):
                    with gr.Row():
                        gsv_full_log = gr.Textbox(label="GPT-SoVITS 全流程日志", lines=10, interactive=False)
                        gsv_infer_log = gr.Textbox(label="GPT-SoVITS 纯推理日志", lines=10, interactive=False)
                        applio_log = gr.Textbox(label="Applio 日志", lines=10, interactive=False)
                        cosyvoice_log = gr.Textbox(label="CosyVoice3 日志", lines=10, interactive=False)

            with gr.Tab("2. 批量人声提取（工作流模式）"):
                gr.Markdown(
                    "### 批量歌曲工作流人声提取（可自由选择步数与每步模型）\n"
                    "按阶段批量运行（每步模型整批只加载一次，完成后独立子进程退出、100% 释放显存）：\n"
                    "- **第 1 步**的非人声轨自动保存至 `<输出目录>/伴奏/` 供后期混音；**最后一步**主轨输出至 `<输出目录>/主唱干声/`。\n"
                    "- 默认 3 步：`model_bs_roformer_ep_317_sdr_12.9755` → `HP5_only_main_vocal` → `onnx_dereverb_By_FoxJoy`；支持 1~5 步滑块或逗号分隔自定义工作流。"
                )
                batch_queue_state = gr.State([])
                batch_status_html = gr.HTML()
                with gr.Row():
                    with gr.Column(scale=1):
                        batch_files = gr.File(
                            label="拖入或点击上传歌曲（每次拖入后自动加入下方队列并清空上传框，可连续多次拖入）",
                            file_count="multiple",
                            type="filepath",
                            height=110,
                        )
                        with gr.Row():
                            btn_batch_add_dir = gr.UploadButton(
                                "选择整个文件夹追加",
                                file_count="directory",
                                type="filepath",
                            )
                            btn_batch_pop = gr.Button("移除最后一首")
                            btn_batch_clear = gr.Button("清空队列")
                        batch_queue_preview = gr.Textbox(
                            label="待处理歌曲队列（支持多次拖入累加）",
                            value="暂无已拖入歌曲（可连续多次拖入单首/多首音频或 .zip，也可在下方直接填文件夹路径）",
                            lines=5,
                            interactive=False,
                        )
                        batch_input_dir = gr.Textbox(
                            label="或填写原曲文件夹路径（支持 Windows 路径如 D:\\Songs 或 Colab Drive 路径）",
                            placeholder="例如：private_audio/songs 或 /content/drive/MyDrive/歌曲",
                        )
                        batch_output_dir = gr.Textbox(
                            label="输出根目录（自动建 伴奏/ 与 主唱干声/ 子目录）",
                            value="/content/drive/MyDrive/UVR5 批量分离/batch-01/results"
                            if os.path.isdir("/content/drive/MyDrive")
                            else "private_audio/separated_songs",
                        )
                    with gr.Column(scale=1):
                        batch_step_count = gr.Slider(
                            minimum=1,
                            maximum=5,
                            step=1,
                            value=3,
                            label="工作流步数（1 ~ 5 步）",
                        )
                        batch_step1 = gr.Dropdown(
                            label="第 1 步模型（分离伴奏 + 进入下一步的人声）",
                            choices=wf_choices,
                            value="model_bs_roformer_ep_317_sdr_12.9755",
                            allow_custom_value=True,
                            visible=True,
                        )
                        batch_step2 = gr.Dropdown(
                            label="第 2 步模型",
                            choices=wf_choices,
                            value="HP5_only_main_vocal",
                            allow_custom_value=True,
                            visible=True,
                        )
                        batch_step3 = gr.Dropdown(
                            label="第 3 步模型",
                            choices=wf_choices,
                            value="onnx_dereverb_By_FoxJoy",
                            allow_custom_value=True,
                            visible=True,
                        )
                        batch_step4 = gr.Dropdown(
                            label="第 4 步模型",
                            choices=wf_choices,
                            value="VR-DeEchoAggressive",
                            allow_custom_value=True,
                            visible=False,
                        )
                        batch_step5 = gr.Dropdown(
                            label="第 5 步模型",
                            choices=wf_choices,
                            value="VR-DeEchoDeReverb",
                            allow_custom_value=True,
                            visible=False,
                        )
                        batch_custom_wf = gr.Textbox(
                            label="或自定义工作流（逗号分隔，支持任意步数；留空按上方步骤执行）",
                            placeholder="例如：model_bs_roformer_ep_317_sdr_12.9755, HP5_only_main_vocal, onnx_dereverb_By_FoxJoy, VR-DeEchoAggressive",
                        )
                        with gr.Row():
                            batch_format = gr.Radio(
                                label="导出格式",
                                choices=["wav", "flac", "mp3", "m4a"],
                                value="wav",
                            )
                            batch_agg = gr.Slider(
                                minimum=0,
                                maximum=20,
                                step=1,
                                value=10,
                                label="VR 类模型强度 agg（默认 10）",
                            )
                        batch_workers = gr.Slider(
                            minimum=1,
                            maximum=8,
                            step=1,
                            value=1,
                            label="并行处理数量（workers，默认 1 串行；显存充足如 L4/A100 可调至 2~4 提速）",
                        )
                        with gr.Row():
                            batch_auto_dl = gr.Checkbox(
                                label="缺失内置权重时自动下载",
                                value=True,
                            )
                            batch_skip_existing = gr.Checkbox(
                                label="跳过已处理歌曲（断点续传）",
                                value=True,
                            )
                            batch_keep_inter = gr.Checkbox(
                                label="保留中间产物",
                                value=False,
                            )
                        with gr.Row():
                            btn_batch_start = gr.Button("开始运行工作流", variant="primary")
                            btn_batch_resume = gr.Button("从第 1 步中间产物续跑")
                            btn_batch_refresh = gr.Button("刷新批处理进度")
                            btn_batch_stop = gr.Button("停止当前批处理", variant="stop")

                batch_log_box = gr.Textbox(
                    label="批量处理实时进度日志",
                    lines=14,
                    interactive=False,
                )
                with gr.Row():
                    btn_batch_zip = gr.Button("一键打包本次结果下载 (.zip)")
                    batch_zip_msg = gr.Textbox(label="打包状态", interactive=False, lines=1)
                batch_zip_file = gr.File(label="打包结果下载", interactive=False)

                batch_step_count.change(
                    _workflow_step_visibility,
                    [batch_step_count],
                    [batch_step1, batch_step2, batch_step3, batch_step4, batch_step5],
                )
                batch_files.upload(
                    _batch_append_from_drop,
                    [batch_files, batch_queue_state],
                    [batch_queue_state, batch_queue_preview, batch_files],
                )
                btn_batch_add_dir.upload(
                    _batch_append_from_btn,
                    [btn_batch_add_dir, batch_queue_state],
                    [batch_queue_state, batch_queue_preview],
                )
                btn_batch_pop.click(
                    _batch_remove_last,
                    [batch_queue_state],
                    [batch_queue_state, batch_queue_preview],
                )
                btn_batch_clear.click(
                    _batch_clear_queue,
                    [batch_queue_state],
                    [batch_queue_state, batch_queue_preview],
                )
                btn_batch_start.click(
                    _run_batch_song_separation,
                    [
                        batch_queue_state,
                        batch_files,
                        batch_input_dir,
                        batch_output_dir,
                        batch_step_count,
                        batch_step1,
                        batch_step2,
                        batch_step3,
                        batch_step4,
                        batch_step5,
                        batch_custom_wf,
                        batch_auto_dl,
                        batch_format,
                        batch_agg,
                        batch_keep_inter,
                        batch_skip_existing,
                        batch_workers,
                    ],
                    [batch_status_html, batch_log_box],
                )
                btn_batch_resume.click(
                    _resume_batch_from_intermediate,
                    [
                        batch_output_dir,
                        batch_step_count,
                        batch_step1,
                        batch_step2,
                        batch_step3,
                        batch_step4,
                        batch_step5,
                        batch_custom_wf,
                        batch_auto_dl,
                        batch_format,
                        batch_agg,
                        batch_keep_inter,
                        batch_workers,
                    ],
                    [batch_status_html, batch_log_box],
                )
                batch_outputs = [batch_status_html, batch_log_box]
                demo.load(_batch_status_snapshot, [batch_output_dir], batch_outputs, queue=False, show_progress="hidden")
                gr.Timer(2).tick(
                    _batch_status_snapshot, [batch_output_dir], batch_outputs, queue=False, show_progress="hidden"
                )
                btn_batch_refresh.click(
                    _batch_status_snapshot, [batch_output_dir], batch_outputs, queue=False, show_progress="hidden"
                )
                btn_batch_stop.click(_stop_batch_proc, [batch_output_dir], [batch_status_html, batch_zip_msg])
                btn_batch_zip.click(
                    _package_batch_outputs,
                    [batch_output_dir],
                    [batch_zip_file, batch_zip_msg],
                )

            with gr.Tab("3. 人声与伴奏一键合轨"):
                gr.Markdown(
                    "### 人声与伴奏一键合轨\n"
                    "将换声后的人声和同一首歌的伴奏对齐混成立体声 WAV。可直接上传文件，或填写本地 / Google Drive 路径（路径优先于上传文件）。"
                )
                with gr.Row():
                    with gr.Column():
                        mix_vocal_file = gr.File(label="上传人声音频（可选）", type="filepath")
                        mix_vocal_path = gr.Textbox(
                            label="或填写人声路径（支持本地 / Google Drive 路径）",
                            placeholder="例如：/content/drive/MyDrive/翻唱/新人声.wav",
                        )
                    with gr.Column():
                        mix_acc_file = gr.File(label="上传伴奏音频（可选）", type="filepath")
                        mix_acc_path = gr.Textbox(
                            label="或填写伴奏路径（支持本地 / Google Drive 路径）",
                            placeholder="例如：/content/drive/MyDrive/翻唱/纯伴奏.wav",
                        )
                with gr.Row():
                    mix_vocal_weight = gr.Number(label="人声权重", value=1.0)
                    mix_acc_weight = gr.Number(label="伴奏权重（降低可让人声更突出）", value=1.0)
                    mix_output_path = gr.Textbox(
                        label="输出 WAV 路径（留空自动保存到 private_audio/mixed_outputs/）",
                        placeholder="例如：/content/drive/MyDrive/翻唱/翻唱成品.wav",
                    )
                btn_mix_run = gr.Button("开始合轨生成 WAV", variant="primary")
                mix_status = gr.Textbox(label="合轨结果", interactive=False, lines=2)
                mix_preview = gr.Audio(label="成品试听与下载", type="filepath")
                btn_mix_run.click(
                    _mix_audio_tracks_ui,
                    [
                        mix_vocal_file,
                        mix_vocal_path,
                        mix_acc_file,
                        mix_acc_path,
                        mix_output_path,
                        mix_vocal_weight,
                        mix_acc_weight,
                    ],
                    [mix_status, mix_preview],
                )

            with gr.Tab("4. 本地权重归位与目录"):
                gr.Markdown(
                    "上传或拖入 `.zip` / `.ckpt` / `.pth` / `.index` / `.yaml` / `.onnx` 权重，自动放入正确目录（所有权重与音频均受 `.gitignore` 屏蔽，绝不上传 GitHub）。\n\n"
                    "- GPT-SoVITS 权重目录：`GPT_weights_v2Pro/`、`SoVITS_weights_v2Pro/`\n"
                    "- Applio 歌手模型目录：`applio/logs/<模型名>/`\n"
                    "- Applio 自定义预训练底模目录：`applio/rvc/models/pretraineds/custom/`\n"
                    "- UVR5 自定义模型权重目录：`tools/uvr5/uvr5_weights/`\n"
                    "- 私有音频目录：`private_audio/`"
                )
                with gr.Row():
                    target_radio = gr.Radio(
                        label="权重归属模块",
                        choices=[
                            "GPT-SoVITS 权重",
                            "Applio 歌声模型",
                            "Applio 预训练底模 (G/D)",
                            "UVR5 自定义模型权重",
                        ],
                        value="GPT-SoVITS 权重",
                    )
                    applio_name_input = gr.Textbox(
                        label="Applio 模型名（仅归位到 Applio 时生效，留空自动用文件名）",
                        placeholder="例如：my_singer",
                    )
                upload_weights = gr.File(
                    label="选择本地权重文件（支持多选 .ckpt / .pth / .index / .yaml / .onnx 或 .zip）",
                    file_count="multiple",
                    type="filepath",
                )
                btn_import = gr.Button("一键归位权重", variant="primary")
                import_result = gr.Textbox(label="归位结果", lines=6, interactive=False)

                btn_import.click(
                    _import_weights_from_ui,
                    [upload_weights, target_radio, applio_name_input],
                    [import_result],
                )

            with gr.Tab("5. Google Colab 总启动入口"):
                gr.Markdown(
                    "### Google Colab 唯一总启动入口（T4 / L4 / A100 · 支持 Google Drive）\n\n"
                    "所有云端功能统一整合在一份 Notebook 中（按需安装、启动统一总控制台、人声提取工作流、GPT-SoVITS 训练/推理、Applio 歌声替换、一键合轨与权重导出）：\n\n"
                    "- **Voice AI Studio Colab 总启动**：  \n"
                    "  [打开 Colab-Studio.ipynb](https://colab.research.google.com/github/Starlordzz/GPT-SoVITS/blob/main/Colab-Studio.ipynb)\n\n"
                    "### 本地详细文档\n"
                    "- `docs/cn/Applio歌声替换与全流程使用指南.md`\n"
                    "- `docs/cn/本地权重推理教程.md`\n"
                    "- `docs/cn/Colab使用指南.md`"
                )

        btn_start_gsv_full.click(start_gsv_full, [share_toggle], [notice_box, gsv_full_status, gsv_full_log])
        btn_stop_gsv_full.click(stop_gsv_full, [], [notice_box, gsv_full_status, gsv_full_log])

        btn_start_gsv_infer.click(
            start_gsv_infer, [share_toggle, fast_toggle], [notice_box, gsv_infer_status, gsv_infer_log]
        )
        btn_stop_gsv_infer.click(stop_gsv_infer, [], [notice_box, gsv_infer_status, gsv_infer_log])

        btn_start_applio.click(start_applio, [share_toggle], [notice_box, applio_status, applio_log])
        btn_stop_applio.click(stop_applio, [], [notice_box, applio_status, applio_log])
        btn_start_cosyvoice.click(start_cosyvoice, [], [notice_box, cosyvoice_status, cosyvoice_log])
        btn_stop_cosyvoice.click(stop_cosyvoice, [], [notice_box, cosyvoice_status, cosyvoice_log])

        btn_refresh.click(
            refresh_all,
            [],
            [
                overview_md, gsv_full_status, gsv_infer_status, applio_status, cosyvoice_status,
                gsv_full_log, gsv_infer_log, applio_log, cosyvoice_log,
            ],
        )
        btn_stop_all.click(
            stop_all_services,
            [],
            [notice_box, overview_md, gsv_full_status, gsv_infer_status, applio_status, cosyvoice_status],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Voice AI Studio 统一公共入口")
    parser.add_argument("--port", type=int, default=7860, help="控制中心端口（默认 7860）")
    parser.add_argument("--server-name", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    parser.add_argument("--share", action="store_true", help="开启 Gradio 公网链接")
    args = parser.parse_args()

    wsl_ip = _get_wsl_ip()
    print("=" * 60, flush=True)
    print("Voice AI Studio — GPT-SoVITS / Applio / CosyVoice3", flush=True)
    print(f"  本机访问地址:         http://localhost:{args.port}", flush=True)
    if wsl_ip:
        print(f"  Windows 宿主机直连地址: http://{wsl_ip}:{args.port}", flush=True)
    print("  提示: 如需绕过本地 TUN 代理，可加 --share 或在页面内勾选公网链接。", flush=True)
    print("=" * 60, flush=True)

    allowed_paths = [p for p in os.environ.get("GRADIO_ALLOWED_PATHS", "").split(os.pathsep) if p]
    if not allowed_paths and os.path.isdir("/content"):
        allowed_paths = ["/content"]

    demo = build_portal()
    demo.queue().launch(
        server_name=args.server_name,
        server_port=args.port,
        share=args.share,
        inbrowser=False,
        allowed_paths=allowed_paths or None,
    )


if __name__ == "__main__":
    main()
