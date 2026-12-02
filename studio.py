"""Voice AI Studio — GPT-SoVITS 全流程 + Applio 歌声替换 统一公共入口。

启动方式：
    bash start.sh            # 默认监听 0.0.0.0:7860（自动提示 localhost 与 WSL IP）
    bash start.sh --share    # 额外开启 Gradio 公网链接（可绕过本地 TUN 代理）
"""

from __future__ import annotations

import argparse
import atexit
import collections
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
}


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


def _import_weights_from_ui(files, target_target: str, applio_model_name: str) -> str:
    if not files:
        return "请先选择要归位的权重文件（支持 .zip / .ckpt / .pth / .index）。"
    if not isinstance(files, (list, tuple)):
        files = [files]

    saved: list[str] = []
    for item in files:
        src = Path(item if isinstance(item, (str, Path)) else item.name)
        if not src.is_file():
            continue
        ext = src.suffix.lower()
        if target_target == "Applio 歌声模型":
            model_name = (applio_model_name or src.stem).strip() or "my_singer"
            dst_dir = REPO_ROOT / "applio" / "logs" / model_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            if ext == ".zip":
                with zipfile.ZipFile(src, "r") as zf:
                    for m in zf.infolist():
                        if m.is_dir() or "__MACOSX" in m.filename:
                            continue
                        mp = Path(m.filename.replace("\\", "/"))
                        if mp.suffix.lower() not in {".pth", ".index"}:
                            continue
                        dst = dst_dir / mp.name
                        with zf.open(m, "r") as rf, open(dst, "wb") as wf:
                            shutil.copyfileobj(rf, wf)
                        saved.append(str(dst.relative_to(REPO_ROOT)))
            elif ext in {".pth", ".index"}:
                dst = dst_dir / src.name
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
        ip_hint = f" ｜ WSL IP: `{wsl_ip}`" if wsl_ip else ""
        return (
            f"**硬件**：`{gpu}`{ip_hint}\n\n"
            f"**环境**：`GPTSoVITS (Py3.10)` {gsv_ok} ｜ `Applio (Py3.12)` {app_ok}  \n"
            f"**本地资产**：GPT 权重 `{gpt_n}` ｜ SoVITS 权重 `{sovits_n}` ｜ Applio 歌手模型 `{applio_n}` ｜ 私有音频 `{audio_n}`"
        )

    def refresh_all():
        return (
            render_overview(),
            SERVICES["gsv_full"].status_html(wsl_ip),
            SERVICES["gsv_infer"].status_html(wsl_ip),
            SERVICES["applio"].status_html(wsl_ip),
            SERVICES["gsv_full"].tail_logs(25),
            SERVICES["gsv_infer"].tail_logs(25),
            SERVICES["applio"].tail_logs(25),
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

    def stop_all_services():
        msgs = [svc.stop() for svc in SERVICES.values()]
        return (
            " ｜ ".join(msgs),
            render_overview(),
            SERVICES["gsv_full"].status_html(wsl_ip),
            SERVICES["gsv_infer"].status_html(wsl_ip),
            SERVICES["applio"].status_html(wsl_ip),
        )

    with gr.Blocks(title="Voice AI Studio — GPT-SoVITS & Applio 统一入口", css=STUDIO_CSS) as demo:
        gr.Markdown("# Voice AI Studio（GPT-SoVITS + Applio 统一公共入口）")
        overview_md = gr.Markdown(value=render_overview, elem_classes=["studio-kpi"])

        with gr.Row():
            share_toggle = gr.Checkbox(
                label="为启动的服务开启 Gradio 公网链接（穿透 TUN / 远程访问）",
                value=False,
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

                with gr.Accordion("服务运行日志（启动后点「刷新状态与日志」查看最新链接）", open=False):
                    with gr.Row():
                        gsv_full_log = gr.Textbox(label="GPT-SoVITS 全流程日志", lines=10, interactive=False)
                        gsv_infer_log = gr.Textbox(label="GPT-SoVITS 纯推理日志", lines=10, interactive=False)
                        applio_log = gr.Textbox(label="Applio 日志", lines=10, interactive=False)

            with gr.Tab("2. 本地权重归位与目录"):
                gr.Markdown(
                    "上传或拖入你的 `.zip` / `.ckpt` / `.pth` / `.index` 权重，自动放入正确目录（所有权重与音频均受 `.gitignore` 屏蔽，绝不上传 GitHub）。\n\n"
                    "- GPT-SoVITS 权重目录：`GPT_weights_v2Pro/`、`SoVITS_weights_v2Pro/`（也自动识别 Colab 产出的 `*_Auto_*`）\n"
                    "- Applio 歌手模型目录：`applio/logs/<模型名>/`\n"
                    "- 私有音频目录：`private_audio/`"
                )
                with gr.Row():
                    target_radio = gr.Radio(
                        label="权重归属模块",
                        choices=["GPT-SoVITS 权重", "Applio 歌声模型"],
                        value="GPT-SoVITS 权重",
                    )
                    applio_name_input = gr.Textbox(
                        label="Applio 模型名（仅归位到 Applio 时生效，留空自动用文件名）",
                        placeholder="例如：my_singer",
                    )
                upload_weights = gr.File(
                    label="选择本地权重文件（支持多选 .ckpt / .pth / .index 或 Colab 下载的 .zip）",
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

            with gr.Tab("3. Google Colab 云端入口"):
                gr.Markdown(
                    "### Google Colab 网页版一键启动（T4 / L4 / A100，免 Google Drive，音频不进 GitHub）\n\n"
                    "- **GPT-SoVITS 全流程（预处理 + 训练 + 网格微调 + 推理）**：  \n"
                    "  [打开 Colab-WebUI.ipynb](https://colab.research.google.com/github/Starlordzz/GPT-SoVITS/blob/main/Colab-WebUI.ipynb)\n"
                    "- **GPT-SoVITS 纯推理**：  \n"
                    "  [打开 Colab-Inference.ipynb](https://colab.research.google.com/github/Starlordzz/GPT-SoVITS/blob/main/Colab-Inference.ipynb)\n"
                    "- **Applio 歌声替换 / AI 翻唱**：  \n"
                    "  [打开 Colab-Applio.ipynb](https://colab.research.google.com/github/Starlordzz/GPT-SoVITS/blob/main/Colab-Applio.ipynb)\n\n"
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

        btn_refresh.click(
            refresh_all,
            [],
            [overview_md, gsv_full_status, gsv_infer_status, applio_status, gsv_full_log, gsv_infer_log, applio_log],
        )
        btn_stop_all.click(
            stop_all_services,
            [],
            [notice_box, overview_md, gsv_full_status, gsv_infer_status, applio_status],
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
    print("Voice AI Studio — GPT-SoVITS & Applio 统一公共入口", flush=True)
    print(f"  本机访问地址:         http://localhost:{args.port}", flush=True)
    if wsl_ip:
        print(f"  Windows 宿主机直连地址: http://{wsl_ip}:{args.port}", flush=True)
    print("  提示: 如需绕过本地 TUN 代理，可加 --share 或在页面内勾选公网链接。", flush=True)
    print("=" * 60, flush=True)

    demo = build_portal()
    demo.queue().launch(
        server_name=args.server_name,
        server_port=args.port,
        share=args.share,
        inbrowser=False,
    )


if __name__ == "__main__":
    main()
