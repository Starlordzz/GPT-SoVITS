"""Runtime initialization for the bundled GPT-SoVITS environment."""

from __future__ import annotations

import os
import shutil
import sys
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.metadata import version
from pathlib import Path
from threading import RLock
from types import ModuleType

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = PROJECT_ROOT / "runtime"
SITE_PACKAGES = RUNTIME_DIR / "Lib" / "site-packages"


def _resolve_media_binary(name: str) -> Path | str:
    exe_name = f"{name}.exe" if os.name == "nt" else name
    for candidate in (RUNTIME_DIR / exe_name, Path(sys.executable).resolve().parent / exe_name):
        if candidate.is_file():
            return candidate
    return shutil.which(name) or name


FFMPEG_EXE = _resolve_media_binary("ffmpeg")
FFPROBE_EXE = _resolve_media_binary("ffprobe")
_DLL_HANDLES = []
_DLL_READY = False
_ACTIVE = False
_FLASH_IMPORT_READY = False
_FLASH_IMPORT_LOCK = RLock()
_TORCH_LOAD_PATCHED = False


def _patch_torch_load() -> None:
    global _TORCH_LOAD_PATCHED
    if _TORCH_LOAD_PATCHED:
        return
    try:
        import pathlib
        import torch

        if hasattr(torch, "serialization") and hasattr(torch.serialization, "add_safe_globals"):
            torch.serialization.add_safe_globals([pathlib.PosixPath, pathlib.WindowsPath])
        orig_load = getattr(torch, "load", None)
        if callable(orig_load):
            def _patched_load(*args, **kwargs):
                if kwargs.get("weights_only") is None:
                    kwargs["weights_only"] = False
                return orig_load(*args, **kwargs)

            torch.load = _patched_load
        _TORCH_LOAD_PATCHED = True
    except Exception:
        pass


def _prepare_dlls() -> None:
    global _DLL_READY
    if _DLL_READY or os.name != "nt":
        return
    directories = [
        RUNTIME_DIR,
        SITE_PACKAGES / "torch" / "lib",
        PROJECT_ROOT / "GPT_SoVITS" / "Accel" / "vendor" / "cuda" / "bin",
        *sorted((SITE_PACKAGES / "nvidia").glob("*/bin")),
    ]
    for directory in directories:
        if directory.is_dir():
            _DLL_HANDLES.append(os.add_dll_directory(str(directory)))
            # cuDNN dynamically loads its component DLLs through the process PATH.
            os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
    _DLL_READY = True


def _lazy_apply_rotary_emb(*args, **kwargs):
    return import_module("flash_attn.layers.rotary").apply_rotary_emb(*args, **kwargs)


def prepare_transformers_flash_attention() -> None:
    global _FLASH_IMPORT_READY
    with _FLASH_IMPORT_LOCK:
        if _FLASH_IMPORT_READY:
            return
        _prepare_dlls()
        import_utils = import_module("transformers.utils.import_utils")
        if import_utils.is_flash_attn_2_available():
            from tools.acceleration import _flash_attention_module

            if _flash_attention_module() is None:
                import_utils.is_flash_attn_2_available = lambda: False
                import_module("transformers.utils").is_flash_attn_2_available = import_utils.is_flash_attn_2_available
        if os.name != "nt" or version("transformers") != "4.51.3":
            _FLASH_IMPORT_READY = True
            return
        # Transformers 4.51.3 imports Triton rotary even for BERT/HuBERT, which never use it.
        rotary_name = "flash_attn.layers.rotary"
        previous_rotary = sys.modules.get(rotary_name)
        if previous_rotary is None:
            rotary = ModuleType(rotary_name)
            rotary.__spec__ = ModuleSpec(rotary_name, loader=None)
            rotary.apply_rotary_emb = _lazy_apply_rotary_emb
            sys.modules[rotary_name] = rotary
        try:
            import_module("transformers.modeling_flash_attention_utils")
        finally:
            if previous_rotary is None:
                sys.modules.pop(rotary_name, None)
        _FLASH_IMPORT_READY = True


def activate(*, change_cwd: bool = False) -> None:
    global _ACTIVE
    if change_cwd:
        os.chdir(PROJECT_ROOT)
    if not _ACTIVE:
        sys.path.insert(0, str(PROJECT_ROOT))
        sys.path.insert(0, str(PROJECT_ROOT / "GPT_SoVITS"))
        if RUNTIME_DIR.is_dir():
            os.environ["PATH"] = str(RUNTIME_DIR) + os.pathsep + os.environ.get("PATH", "")
        os.environ.setdefault("G2PW", "0")
        bundled_nltk_data = RUNTIME_DIR / "nltk_data"
        prefix_nltk_data = Path(sys.prefix) / "nltk_data"
        if bundled_nltk_data.is_dir():
            os.environ["NLTK_DATA"] = str(bundled_nltk_data)
        elif prefix_nltk_data.is_dir():
            os.environ.setdefault("NLTK_DATA", str(prefix_nltk_data))
        try:
            import _distutils_hack
            _distutils_hack.add_shim()
        except ImportError:
            pass
        _prepare_dlls()
        _patch_torch_load()
        _ACTIVE = True
    prepare_transformers_flash_attention()
