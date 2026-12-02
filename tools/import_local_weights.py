#!/usr/bin/env python3
"""将本地下载的 GPT-SoVITS 权重（.zip / 目录 / 单个 .ckpt 或 .pth）一键归位到项目对应目录。

用法示例：
    python3 tools/import_local_weights.py "/mnt/c/Users/xxx/Downloads/Auto-GPT-SoVITS-weights.zip"
    python3 tools/import_local_weights.py "/mnt/c/Users/xxx/Downloads/my_models"
    python3 tools/import_local_weights.py model-e10.ckpt model_e8_s100.pth
"""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pick_target_dir(rel_parent: Path | None, ext: str, default_version: str) -> Path:
    if rel_parent is not None:
        parts = rel_parent.parts
        if parts and (parts[0].startswith("GPT_weights") or parts[0].startswith("SoVITS_weights")):
            return REPO_ROOT / parts[0]
    if ext == ".ckpt":
        return REPO_ROOT / f"GPT_weights_{default_version}"
    return REPO_ROOT / f"SoVITS_weights_{default_version}"


def import_path(src: Path, default_version: str) -> list[Path]:
    imported: list[Path] = []
    if not src.exists():
        print(f"[跳过] 路径不存在: {src}")
        return imported

    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            for member in zf.infolist():
                if member.is_dir() or "__MACOSX" in member.filename:
                    continue
                member_path = Path(member.filename.replace("\\", "/"))
                ext = member_path.suffix.lower()
                if ext not in {".ckpt", ".pth"}:
                    continue
                target_dir = _pick_target_dir(member_path.parent if len(member_path.parts) > 1 else None, ext, default_version)
                target_dir.mkdir(parents=True, exist_ok=True)
                dst = target_dir / member_path.name
                with zf.open(member, "r") as rf, open(dst, "wb") as wf:
                    shutil.copyfileobj(rf, wf)
                imported.append(dst)
                print(f"[已解压归位] {member.filename} -> {dst.relative_to(REPO_ROOT)}")
        return imported

    if src.is_file():
        ext = src.suffix.lower()
        if ext not in {".ckpt", ".pth"}:
            print(f"[跳过] 非权重文件（仅支持 .ckpt / .pth / .zip）: {src}")
            return imported
        target_dir = _pick_target_dir(None, ext, default_version)
        target_dir.mkdir(parents=True, exist_ok=True)
        dst = target_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        imported.append(dst)
        print(f"[已复制归位] {src} -> {dst.relative_to(REPO_ROOT)}")
        return imported

    if src.is_dir():
        for file_path in sorted(src.rglob("*")):
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            if ext not in {".ckpt", ".pth"}:
                continue
            rel = file_path.relative_to(src)
            target_dir = _pick_target_dir(rel.parent if len(rel.parts) > 1 else None, ext, default_version)
            target_dir.mkdir(parents=True, exist_ok=True)
            dst = target_dir / file_path.name
            if file_path.resolve() != dst.resolve():
                shutil.copy2(file_path, dst)
            imported.append(dst)
            print(f"[已归位] {file_path.name} -> {dst.relative_to(REPO_ROOT)}")
    return imported


def main() -> None:
    parser = argparse.ArgumentParser(description="一键归位本地 GPT / SoVITS 权重文件")
    parser.add_argument("paths", nargs="+", help="权重文件路径（支持 .zip / 文件夹 / .ckpt / .pth，可传多个）")
    parser.add_argument(
        "--version",
        default="v2Pro",
        choices=["v2Pro", "v2ProPlus", "v2", "v3", "v4", "v5dev", "v5turbo"],
        help="无子目录结构时的默认目标版本目录（默认: v2Pro）",
    )
    args = parser.parse_args()

    total: list[Path] = []
    for raw in args.paths:
        # 兼容直接粘贴 Windows 路径（如 D:\Downloads\xxx.zip -> /mnt/d/Downloads/xxx.zip）
        cleaned = raw.strip().strip('"').strip("'")
        if len(cleaned) >= 3 and cleaned[1] == ":" and cleaned[2] in ("\\", "/"):
            drive = cleaned[0].lower()
            rest = cleaned[3:].replace("\\", "/")
            cleaned = f"/mnt/{drive}/{rest}"
        total.extend(import_path(Path(cleaned), args.version))

    print(f"\n[完成] 共归位 {len(total)} 个权重文件。在推理网页点击「刷新模型路径」即可看到。")


if __name__ == "__main__":
    main()
