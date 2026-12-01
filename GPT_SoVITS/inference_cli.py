import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_GPT_SOVITS_DIR = os.path.join(_REPO_ROOT, "GPT_SoVITS")
if _GPT_SOVITS_DIR not in sys.path:
    sys.path.insert(0, _GPT_SOVITS_DIR)

if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

import soundfile as sf

from tools.i18n.i18n import I18nAuto
import GPT_SoVITS.inference_webui as webui_ui
from GPT_SoVITS.inference_webui import change_gpt_weights, change_sovits_weights, get_tts_wav

i18n = I18nAuto(language=os.environ.get("language", "zh_CN"))


def _read_text_or_file(value: str) -> str:
    if value and os.path.isfile(value):
        with open(value, "r", encoding="utf-8") as file:
            return file.read().strip()
    return value.strip()


def synthesize(
    GPT_model_path,
    SoVITS_model_path,
    ref_audio_path,
    ref_text_path,
    ref_language,
    target_text_path,
    target_language,
    output_path,
    top_k=15,
    top_p=1.0,
    temperature=1.0,
    speed=1.0,
    how_to_cut="凑四句一切",
):
    ref_text = _read_text_or_file(ref_text_path)
    target_text = _read_text_or_file(target_text_path)

    # 加载指定的 GPT 与 SoVITS 权重（注意 change_sovits_weights 为生成器，必须消费完）
    change_gpt_weights(gpt_path=GPT_model_path)
    sovits_ret = change_sovits_weights(sovits_path=SoVITS_model_path)
    if sovits_ret is not None:
        for _ in sovits_ret:
            pass

    synthesis_result = get_tts_wav(
        ref_wav_path=ref_audio_path,
        prompt_text=ref_text,
        prompt_language=i18n(ref_language),
        text=target_text,
        text_language=i18n(target_language),
        how_to_cut=i18n(how_to_cut),
        top_k=top_k,
        top_p=top_p,
        temperature=temperature,
        speed=speed,
    )

    result_list = list(synthesis_result)

    if result_list:
        last_sampling_rate, last_audio_data = result_list[-1]
        if output_path.lower().endswith(".wav"):
            output_wav_path = output_path
            parent_dir = os.path.dirname(os.path.abspath(output_wav_path))
            os.makedirs(parent_dir, exist_ok=True)
        else:
            os.makedirs(output_path, exist_ok=True)
            output_wav_path = os.path.join(output_path, "output.wav")
        sf.write(output_wav_path, last_audio_data, last_sampling_rate)
        print(f"Audio saved to {output_wav_path}")


def main():
    parser = argparse.ArgumentParser(description="GPT-SoVITS 本地权重命令行推理工具")
    parser.add_argument("--gpt_model", required=True, help="GPT 模型权重路径 (.ckpt)")
    parser.add_argument("--sovits_model", required=True, help="SoVITS 模型权重路径 (.pth)")
    parser.add_argument("--ref_audio", required=True, help="参考音频路径 (3~10秒 .wav/.mp3/.flac)")
    parser.add_argument("--ref_text", required=True, help="参考音频文本内容，或包含文本的 .txt 文件路径")
    parser.add_argument(
        "--ref_language",
        default="中文",
        choices=["中文", "英文", "日文", "粤语", "韩文", "中英混合", "日英混合", "粤英混合", "韩英混合", "多语种混合"],
        help="参考音频语种（默认：中文）",
    )
    parser.add_argument("--target_text", required=True, help="待合成目标文本内容，或包含文本的 .txt 文件路径")
    parser.add_argument(
        "--target_language",
        default="中英混合",
        choices=["中文", "英文", "日文", "粤语", "韩文", "中英混合", "日英混合", "粤英混合", "韩英混合", "多语种混合"],
        help="目标文本语种（默认：中英混合）",
    )
    parser.add_argument("--output_path", default="output/cli_infer/output.wav", help="输出 .wav 文件路径或输出目录")
    parser.add_argument("--top_k", type=int, default=15, help="GPT 采样 top_k（默认 15）")
    parser.add_argument("--top_p", type=float, default=1.0, help="GPT 采样 top_p（默认 1.0）")
    parser.add_argument("--temperature", type=float, default=1.0, help="GPT 采样 temperature（默认 1.0）")
    parser.add_argument("--speed", type=float, default=1.0, help="语速倍率（默认 1.0）")
    parser.add_argument(
        "--how_to_cut",
        default="凑四句一切",
        choices=["不切", "凑四句一切", "凑50字一切", "按中文句号。切", "按英文句号.切", "按标点符号切"],
        help="长文本切分方式（默认：凑四句一切）",
    )
    parser.add_argument(
        "--cache_dit",
        default="off",
        choices=["off", "auto", "f4", "f8", "f16"],
        help="cache-dit (DBCache) for the V3/V4/V5dev DiT, off by default",
    )
    parser.add_argument("--dbcache_fn", type=int, default=-1, help="front blocks (default 8)")
    parser.add_argument("--dbcache_threshold", type=float, default=0.02, help="residual-diff threshold")
    parser.add_argument("--dbcache_warmup", type=int, default=8, help="full-compute steps first")
    parser.add_argument("--dbcache_downsample", type=int, default=4, help="residual time downsample")

    args = parser.parse_args()

    webui_ui.update_cache_dit(
        args.cache_dit,
        args.dbcache_fn,
        args.dbcache_threshold,
        args.dbcache_warmup,
        args.dbcache_downsample,
    )

    synthesize(
        args.gpt_model,
        args.sovits_model,
        args.ref_audio,
        args.ref_text,
        args.ref_language,
        args.target_text,
        args.target_language,
        args.output_path,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        speed=args.speed,
        how_to_cut=args.how_to_cut,
    )


if __name__ == "__main__":
    main()
