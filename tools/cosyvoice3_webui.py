"""Local Gradio launcher for Fun-CosyVoice3-0.5B."""

import argparse
import os
from pathlib import Path
import sys


PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"
EXAMPLE_PROMPT = "希望你以后能够做的比我还好呦。"
EXAMPLE_TEXT = "你好，这是在本机运行的语音合成测试。"


def main() -> None:
    parser = argparse.ArgumentParser(description="CosyVoice3 0.5B 本地推理")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, default=7866)
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--smoke-output", type=Path)
    args = parser.parse_args()

    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(args.source), str(args.source / "third_party/Matcha-TTS")]
    import torch
    import soundfile
    from cosyvoice.cli.cosyvoice import CosyVoice3

    use_cuda = torch.cuda.is_available()
    fp16 = use_cuda and not args.fp32
    print(f"正在加载 CosyVoice3 0.5B · {'CUDA' if use_cuda else 'CPU'} · {'FP16' if fp16 else 'FP32'}")
    model = CosyVoice3(model_dir=str(args.model), fp16=fp16)
    example_audio = args.source / "asset/zero_shot_prompt.wav"

    def synthesize(text: str, transcript: str, reference: str):
        if not text.strip() or not transcript.strip() or not reference:
            raise ValueError("请填写合成文本和参考音频逐字稿，并提供参考音频。")
        prompt = transcript.strip()
        if "<|endofprompt|>" not in prompt:
            prompt = PROMPT_PREFIX + prompt
        results = [
            result["tts_speech"]
            for result in model.inference_zero_shot(text.strip(), prompt, reference, stream=False)
        ]
        return model.sample_rate, torch.cat(results, dim=-1).squeeze(0).cpu().numpy()

    if args.smoke_output:
        rate, audio = synthesize(EXAMPLE_TEXT, EXAMPLE_PROMPT, str(example_audio))
        args.smoke_output.parent.mkdir(parents=True, exist_ok=True)
        soundfile.write(args.smoke_output, audio, rate)
        print(f"已合成 {len(audio) / rate:.2f} 秒语音 · {args.smoke_output}")
        return

    import gradio as gr

    def generate(text, transcript, reference):
        try:
            return synthesize(text, transcript, reference)
        except (AssertionError, ValueError) as exc:
            raise gr.Error(str(exc) or "请检查参考音频格式和时长。") from exc

    with gr.Blocks(title="CosyVoice3 0.5B") as app:
        gr.Markdown(f"# CosyVoice3 0.5B\n本地推理 · {'CUDA' if use_cuda else 'CPU'}")
        with gr.Row():
            with gr.Column():
                reference = gr.Audio(
                    label="参考音频（最多 30 秒）", type="filepath", value=str(example_audio), sources=["upload", "microphone"]
                )
                transcript = gr.Textbox(label="参考音频逐字稿", value=EXAMPLE_PROMPT)
                text = gr.Textbox(label="合成文本", value=EXAMPLE_TEXT, lines=4)
                submit = gr.Button("合成语音", variant="primary")
            output = gr.Audio(label="合成结果", interactive=False)
        submit.click(generate, [text, transcript, reference], output, concurrency_limit=1)
    app.queue().launch(server_name=args.server_name, server_port=args.port, share=False)


if __name__ == "__main__":
    main()
