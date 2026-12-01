"""Colab <-> 本地硬盘 双向文件直传工具（无需 Google Drive、不经过 GitHub）。

用法：
    python tools/colab_local_bridge.py --port 9875

功能：
1. 上传本地私有音频（支持多选音频或 .zip/.tar.gz 自动解压）到 /content/private_audio。
2. 上传本地已有训练权重（.ckpt / .pth）或本地纯代码包到项目目录。
3. 浏览并打包下载云端训练完成的 GPT / SoVITS 权重直接回本地电脑。
4. 每次启动自动生成一次性随机密码（Gradio auth），防止公网链接被他人访问。
"""

from __future__ import annotations

import argparse
import datetime
import os
import secrets
import shutil
import tarfile
import zipfile
from pathlib import Path

if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

import gradio as gr

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".opus", ".wma"}
ARCHIVE_EXTS = {".zip", ".tar", ".gz", ".tgz"}

GPT_WEIGHT_DIRS = [
    "GPT_weights_v2Pro",
    "GPT_weights_v2ProPlus",
    "GPT_weights_v2",
    "GPT_weights_v3",
    "GPT_weights_v4",
    "GPT_weights_v5dev",
    "GPT_weights_v5turbo",
    "GPT_weights",
]

SOVITS_WEIGHT_DIRS = [
    "SoVITS_weights_v2Pro",
    "SoVITS_weights_v2ProPlus",
    "SoVITS_weights_v2",
    "SoVITS_weights_v3",
    "SoVITS_weights_v4",
    "SoVITS_weights_v5dev",
    "SoVITS_weights_v5turbo",
    "SoVITS_weights",
]


def _normalize_files(files) -> list[Path]:
    if not files:
        return []
    if not isinstance(files, (list, tuple)):
        files = [files]
    result: list[Path] = []
    for item in files:
        if isinstance(item, (str, Path)):
            result.append(Path(item))
        elif hasattr(item, "name"):
            result.append(Path(item.name))
    return result


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> int:
    dest_resolved = dest_dir.resolve()
    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            member_name = member.filename.replace("\\", "/")
            if member_name.startswith("__MACOSX/") or "/__MACOSX/" in member_name:
                continue
            target = (dest_dir / member_name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def _safe_extract_tar(tar_path: Path, dest_dir: Path, block_audio: bool = False) -> int:
    dest_resolved = dest_dir.resolve()
    count = 0
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            if block_audio and Path(member.name).suffix.lower() in AUDIO_EXTS:
                raise ValueError(f"代码包中检测到音频文件，已拒绝解压: {member.name}")
            target = (dest_dir / member.name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is not None:
                with src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                count += 1
    return count


def build_app(project_dir: Path, audio_dir: Path, export_dir: Path) -> gr.Blocks:
    audio_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    def list_audio_summary() -> str:
        files = sorted(
            p for p in audio_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
        if not files:
            return f"目录 {audio_dir} 当前为空。请从上方上传本地音频文件或 .zip 音频压缩包。"
        total_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
        lines = [f"音频目录：{audio_dir}", f"文件数量：{len(files)} 个（总计 {total_mb:.2f} MB）", ""]
        for p in files[:50]:
            rel = p.relative_to(audio_dir)
            lines.append(f"- {rel} ({p.stat().st_size / 1024:.1f} KB)")
        if len(files) > 50:
            lines.append(f"... 仅展示前 50 个，共 {len(files)} 个文件")
        return "\n".join(lines)

    def handle_audio_upload(files) -> str:
        paths = _normalize_files(files)
        if not paths:
            return "未选择任何文件。\n\n" + list_audio_summary()
        logs = []
        for src in paths:
            name_lower = src.name.lower()
            if name_lower.endswith(".zip"):
                n = _safe_extract_zip(src, audio_dir)
                logs.append(f"[已解压 ZIP] {src.name} -> {n} 个文件")
            elif name_lower.endswith((".tar.gz", ".tgz", ".tar")):
                n = _safe_extract_tar(src, audio_dir)
                logs.append(f"[已解压 TAR] {src.name} -> {n} 个文件")
            else:
                dst = audio_dir / src.name
                shutil.copy2(src, dst)
                logs.append(f"[已上传] {dst}")
        return "\n".join(logs) + "\n\n" + list_audio_summary()

    def clear_audio_dir() -> str:
        if audio_dir.exists():
            for child in audio_dir.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        return f"[已清空] {audio_dir}\n\n" + list_audio_summary()

    def handle_weight_upload(files, gpt_target_dir: str, sovits_target_dir: str) -> str:
        paths = _normalize_files(files)
        if not paths:
            return "未选择任何权重文件。"
        logs = []
        for src in paths:
            ext = src.suffix.lower()
            if ext == ".ckpt":
                dst_dir = project_dir / gpt_target_dir
            elif ext == ".pth":
                dst_dir = project_dir / sovits_target_dir
            else:
                logs.append(f"[跳过] 不支持的后缀（仅支持 .ckpt / .pth）: {src.name}")
                continue
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / src.name
            shutil.copy2(src, dst)
            logs.append(f"[已保存] {dst} ({dst.stat().st_size / (1024 * 1024):.1f} MB)")
        return "\n".join(logs)

    def handle_code_upload(file_obj) -> str:
        paths = _normalize_files(file_obj)
        if not paths:
            return "未选择代码包（请上传 bash tools/pack_code_for_colab.sh 生成的 .tar.gz）。"
        src = paths[0]
        if not src.name.lower().endswith((".tar.gz", ".tgz", ".tar")):
            return f"请上传 .tar.gz 纯代码压缩包，当前文件: {src.name}"
        try:
            n = _safe_extract_tar(src, project_dir, block_audio=True)
        except ValueError as exc:
            return f"[拦截] {exc}"
        return f"[成功] 已将本地纯代码覆盖更新到 {project_dir}（共更新 {n} 个文件）。"

    def scan_trained_weights() -> list[str]:
        found: list[str] = []
        for d in sorted(project_dir.iterdir()):
            if d.is_dir() and (d.name.startswith("GPT_weights") or d.name.startswith("SoVITS_weights")):
                for f in sorted(d.iterdir()):
                    if f.is_file() and f.suffix.lower() in {".ckpt", ".pth"}:
                        found.append(str(f.relative_to(project_dir)))
        return found

    def refresh_weights_ui():
        items = scan_trained_weights()
        if not items:
            return gr.update(choices=[], value=[]), "暂未检测到训练生成的权重文件（.ckpt / .pth）。"
        summary = f"共检测到 {len(items)} 个权重文件：\n" + "\n".join(f"- {item}" for item in items)
        return gr.update(choices=items, value=items), summary

    def export_selected_weights(selected: list[str]):
        if not selected:
            return None, "请先勾选至少一个权重文件，或点击「刷新权重列表」。"
        if len(selected) == 1:
            target = project_dir / selected[0]
            if target.is_file():
                return str(target), f"[就绪] 单个权重可直接下载：{selected[0]}"
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        zip_out = export_dir / f"GPT-SoVITS-weights-{ts}.zip"
        with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_STORED) as zf:
            for rel in selected:
                full = project_dir / rel
                if full.is_file():
                    zf.write(full, arcname=rel)
        size_mb = zip_out.stat().st_size / (1024 * 1024)
        return str(zip_out), f"[打包完成] {zip_out.name}（{len(selected)} 个文件，{size_mb:.1f} MB），点击上方下载按钮保存到本地硬盘。"

    with gr.Blocks(title="GPT-SoVITS 本地↔Colab 文件直传面板（免网盘）") as demo:
        gr.Markdown(
            "## GPT-SoVITS 本地 ↔ Colab 文件直传面板（不经过 Google Drive / GitHub）\n"
            "- 所有上传文件仅存于 Colab 当前临时盘 `/content`，实例关闭后自动销毁。\n"
            "- 训练完成后务必在「3. 下载权重回本地」中将模型保存到你的本地硬盘。"
        )

        with gr.Tab("1. 上传本地私有音频"):
            audio_upload = gr.File(
                label="选择本地音频文件（可多选 .wav/.mp3/.flac 等，或直接上传打包好的 .zip 文件夹）",
                file_count="multiple",
                type="filepath",
            )
            with gr.Row():
                btn_upload_audio = gr.Button("上传到 /content/private_audio", variant="primary")
                btn_refresh_audio = gr.Button("刷新目录状态")
                btn_clear_audio = gr.Button("清空 /content/private_audio", variant="stop")
            audio_status = gr.Textbox(label="云端私有音频目录状态", value=list_audio_summary, lines=12)

            btn_upload_audio.click(handle_audio_upload, [audio_upload], [audio_status])
            btn_refresh_audio.click(list_audio_summary, [], [audio_status])
            btn_clear_audio.click(clear_audio_dir, [], [audio_status])

        with gr.Tab("2. 上传本地已有权重 / 本地代码"):
            gr.Markdown("### 2.1 上传本地已有模型权重（用于续训或直接推理）")
            with gr.Row():
                gpt_dir_dd = gr.Dropdown(label="GPT (.ckpt) 存放目录", choices=GPT_WEIGHT_DIRS, value="GPT_weights_v2Pro")
                sovits_dir_dd = gr.Dropdown(
                    label="SoVITS (.pth) 存放目录", choices=SOVITS_WEIGHT_DIRS, value="SoVITS_weights_v2Pro"
                )
            weight_upload = gr.File(label="选择本地 .ckpt / .pth 文件（可多选）", file_count="multiple", type="filepath")
            btn_upload_weight = gr.Button("上传权重到 Colab 项目目录", variant="primary")
            weight_upload_log = gr.Textbox(label="上传结果", lines=4)
            btn_upload_weight.click(handle_weight_upload, [weight_upload, gpt_dir_dd, sovits_dir_dd], [weight_upload_log])

            gr.Markdown("### 2.2 上传本地纯代码更新包（由 `bash tools/pack_code_for_colab.sh` 生成）")
            code_upload = gr.File(label="选择 GPT-SoVITS-code-only.tar.gz", file_count="single", type="filepath")
            btn_upload_code = gr.Button("覆盖更新云端代码（自动拦截音频）")
            code_upload_log = gr.Textbox(label="代码更新结果", lines=3)
            btn_upload_code.click(handle_code_upload, [code_upload], [code_upload_log])

        with gr.Tab("3. 下载训练权重回本地电脑"):
            gr.Markdown("点击刷新后勾选要带回本地的 `.ckpt` / `.pth`，点击打包生成下载链接。")
            btn_refresh_w = gr.Button("刷新权重列表")
            initial_weights = scan_trained_weights()
            weight_selector = gr.CheckboxGroup(
                label="检测到的训练权重",
                choices=initial_weights,
                value=initial_weights,
            )
            btn_export_w = gr.Button("生成下载文件（多选自动打包为 ZIP）", variant="primary")
            download_file = gr.File(label="点击此处下载到本地电脑")
            export_status = gr.Textbox(label="状态信息", lines=5)

            btn_refresh_w.click(refresh_weights_ui, [], [weight_selector, export_status])
            btn_export_w.click(export_selected_weights, [weight_selector], [download_file, export_status])

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="GPT-SoVITS Colab <-> 本地文件直传面板")
    parser.add_argument("--project-dir", default="/content/GPT-SoVITS", help="Colab 中 GPT-SoVITS 项目目录")
    parser.add_argument("--audio-dir", default="/content/private_audio", help="Colab 中私有音频目录")
    parser.add_argument("--export-dir", default="/content/weight_exports", help="打包下载临时目录")
    parser.add_argument("--port", type=int, default=9875, help="监听端口")
    parser.add_argument("--no-auth", action="store_true", help="关闭随机密码保护（不推荐）")
    args = parser.parse_args()

    project_dir = Path(args.project_dir)
    audio_dir = Path(args.audio_dir)
    export_dir = Path(args.export_dir)
    demo = build_app(project_dir, audio_dir, export_dir)

    auth = None
    if not args.no_auth:
        password = secrets.token_urlsafe(9)
        auth = ("gsv", password)
        print("=" * 60, flush=True)
        print("【本地↔Colab 直传面板一次性登录凭证】", flush=True)
        print("  用户名: gsv", flush=True)
        print(f"  密  码: {password}", flush=True)
        print("  提示: 上传/下载完成后请点击停止本 Cell，关闭临时通道。", flush=True)
        print("=" * 60, flush=True)

    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=True,
        inbrowser=False,
        auth=auth,
        allowed_paths=[str(project_dir), str(audio_dir), str(export_dir), "/content"],
    )


if __name__ == "__main__":
    main()
