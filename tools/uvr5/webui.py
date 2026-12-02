import logging
import os
import traceback

if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

import gradio as gr

from tools.i18n.i18n import I18nAuto
from tools.my_utils import clean_path

i18n = I18nAuto(language=os.environ.get("language", "zh_CN"))

logger = logging.getLogger(__name__)
import sys

import ffmpeg
import torch
from bsroformer import Roformer_Loader
from mdxnet import MDXNetDereverb
from vr import AudioPre, AudioPreDeEcho

weight_uvr5_root = "tools/uvr5/uvr5_weights"
uvr5_names = []
for name in os.listdir(weight_uvr5_root):
    if name.endswith(".pth") or name.endswith(".ckpt") or "onnx" in name:
        uvr5_names.append(name.replace(".pth", "").replace(".ckpt", ""))

device = sys.argv[1]
is_half = eval(sys.argv[2])
webui_port_uvr5 = int(sys.argv[3])
is_share = str(sys.argv[4]).lower() == "true"


def html_left(text, label="p"):
    return f"""<div style="text-align: left; margin: 0; padding: 0;">
                <{label} style="margin: 0; padding: 0;">{text}</{label}>
                </div>"""


def html_center(text, label="p"):
    return f"""<div style="text-align: center; margin: 100; padding: 50;">
                <{label} style="margin: 0; padding: 0;">{text}</{label}>
                </div>"""


def uvr(model_name, inp_root, save_root_vocal, paths, save_root_ins, agg, format0):
    infos = []
    try:
        inp_root = clean_path(inp_root)
        save_root_vocal = clean_path(save_root_vocal)
        save_root_ins = clean_path(save_root_ins)
        is_hp3 = "HP3" in model_name
        if model_name == "onnx_dereverb_By_FoxJoy":
            pre_fun = MDXNetDereverb(15)
        elif "roformer" in model_name.lower():
            func = Roformer_Loader
            pre_fun = func(
                model_path=os.path.join(weight_uvr5_root, model_name + ".ckpt"),
                config_path=os.path.join(weight_uvr5_root, model_name + ".yaml"),
                device=device,
                is_half=is_half,
            )
            if not os.path.exists(os.path.join(weight_uvr5_root, model_name + ".yaml")):
                infos.append(
                    "Warning: You are using a model without a configuration file. The program will automatically use the default configuration file. However, the default configuration file cannot guarantee that all models will run successfully. You can manually place the model configuration file into 'tools/uvr5/uvr5w_weights' and ensure that the configuration file is named as '<model_name>.yaml' then try it again. (For example, the configuration file corresponding to the model 'bs_roformer_ep_368_sdr_12.9628.ckpt' should be 'bs_roformer_ep_368_sdr_12.9628.yaml'.) Or you can just ignore this warning."
                )
                yield "\n".join(infos)
        else:
            func = AudioPre if "DeEcho" not in model_name else AudioPreDeEcho
            pre_fun = func(
                agg=int(agg),
                model_path=os.path.join(weight_uvr5_root, model_name + ".pth"),
                device=device,
                is_half=is_half,
            )
        if inp_root != "":
            paths = [os.path.join(inp_root, name) for name in os.listdir(inp_root)]
        else:
            paths = [path.name for path in paths]
        for path in paths:
            inp_path = os.path.join(inp_root, path)
            if os.path.isfile(inp_path) == False:
                continue
            need_reformat = 1
            done = 0
            try:
                info = ffmpeg.probe(inp_path, cmd="ffprobe")
                if info["streams"][0]["channels"] == 2 and info["streams"][0]["sample_rate"] == "44100":
                    need_reformat = 0
                    pre_fun._path_audio_(inp_path, save_root_ins, save_root_vocal, format0, is_hp3)
                    done = 1
            except:
                need_reformat = 1
                traceback.print_exc()
            if need_reformat == 1:
                tmp_path = "%s/%s.reformatted.wav" % (
                    os.path.join(os.environ.get("TEMP", "/tmp")),
                    os.path.basename(inp_path),
                )
                os.system(f'ffmpeg -i "{inp_path}" -vn -acodec pcm_s16le -ac 2 -ar 44100 "{tmp_path}" -y')
                inp_path = tmp_path
            try:
                if done == 0:
                    pre_fun._path_audio_(inp_path, save_root_ins, save_root_vocal, format0, is_hp3)
                infos.append("%s->Success" % (os.path.basename(inp_path)))
                yield "\n".join(infos)
            except:
                infos.append("%s->%s" % (os.path.basename(inp_path), traceback.format_exc()))
                yield "\n".join(infos)
    except:
        infos.append(traceback.format_exc())
        yield "\n".join(infos)
    finally:
        try:
            if model_name == "onnx_dereverb_By_FoxJoy":
                del pre_fun.pred.model
                del pre_fun.pred.model_
            else:
                del pre_fun.model
                del pre_fun
        except:
            traceback.print_exc()
        print("clean_empty_cache")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    yield "\n".join(infos)


def _uvr_append_from_drop(incoming, current_queue):
    from tools.uvr5.batch_song_pipeline import stage_uploaded_files

    new_queue, preview = stage_uploaded_files(incoming, current_queue)
    return new_queue, preview, None


def _uvr_append_from_btn(incoming, current_queue):
    from tools.uvr5.batch_song_pipeline import stage_uploaded_files

    return stage_uploaded_files(incoming, current_queue)


def _uvr_remove_last(current_queue):
    from tools.uvr5.batch_song_pipeline import remove_last_staged

    return remove_last_staged(current_queue)


def _uvr_clear_queue(current_queue):
    from tools.uvr5.batch_song_pipeline import clear_staged_queue

    return clear_staged_queue(current_queue)


def run_three_step_batch(
    dir_input,
    staged_queue,
    file_inputs,
    output_dir,
    remove_harmony,
    dereverb,
    format_out,
    agg_val,
    keep_inter,
    skip_exist,
):
    import queue
    import threading
    from tools.uvr5.batch_song_pipeline import run_batch_pipeline

    files_list = []
    for source in (staged_queue, file_inputs):
        if not source:
            continue
        items = source if isinstance(source, (list, tuple)) else [source]
        for f in items:
            p = f if isinstance(f, str) else getattr(f, "name", "")
            if p and p not in files_list:
                files_list.append(p)

    log_q: queue.Queue[str | None] = queue.Queue()
    logs: list[str] = []

    def _worker():
        try:
            run_batch_pipeline(
                input_dir=dir_input or "",
                files=files_list,
                output_dir=output_dir or "private_audio/separated_songs",
                remove_harmony=bool(remove_harmony),
                dereverb=bool(dereverb),
                export_format=format_out,
                agg=int(agg_val),
                keep_intermediate=bool(keep_inter),
                skip_existing=bool(skip_exist),
                device=device,
                is_half=is_half,
                log_fn=lambda m: log_q.put(str(m)),
            )
        except Exception as e:
            log_q.put(f"[错误] {e}\n{traceback.format_exc()}")
        finally:
            log_q.put(None)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    while True:
        item = log_q.get()
        if item is None:
            break
        logs.append(item)
        yield "\n".join(logs[-120:])


with gr.Blocks(title="UVR5 WebUI", analytics_enabled=False) as app:
    gr.Markdown(
        value=i18n("本软件以MIT协议开源, 作者不对软件具备任何控制力, 使用软件者、传播软件导出的声音者自负全责.")
        + "<br>"
        + i18n("如不认可该条款, 则不能使用或引用软件包内任何代码和文件. 详见根目录LICENSE.")
    )
    with gr.Tabs():
        with gr.Tab("一键三步批量歌曲提取（BS-Roformer → HP5 → 去混响）"):
            gr.Markdown(
                "### 批量歌曲一键三步流水线（每步模型整批只加载一次，自动释放显存）\n"
                "1. **第一步（必选）**：`model_bs_roformer_ep_317_sdr_12.9755` → 分离总人声与伴奏（伴奏直接保存至 `<输出目录>/伴奏/` 供后期混音）\n"
                "2. **第二步（可选）**：`HP5_only_main_vocal` → 去和声留主唱（单人清唱无和声时取消勾选以减少音质损耗）\n"
                "3. **第三步（默认开启）**：`onnx_dereverb_By_FoxJoy` → 主唱去混响防电音，输出至 `<输出目录>/主唱干声/`"
            )
            b_queue_state = gr.State([])
            with gr.Row():
                with gr.Column():
                    b_wav_inputs = gr.File(
                        file_count="multiple",
                        type="filepath",
                        height=110,
                        label="拖入或点击上传歌曲（每次拖入后自动追加到下方队列并清空上传框，支持多次单首拖入或 .zip）",
                    )
                    with gr.Row():
                        b_btn_add_dir = gr.UploadButton(
                            "选择整个文件夹追加",
                            file_count="directory",
                            type="filepath",
                        )
                        b_btn_pop = gr.Button("移除最后一首")
                        b_btn_clear = gr.Button("清空队列")
                    b_queue_preview = gr.Textbox(
                        label="待处理歌曲队列（可连续多次拖入累加）",
                        value="暂无已拖入歌曲（可连续多次拖入单首/多首音频或 .zip，也可在下方直接填文件夹路径）",
                        lines=5,
                        interactive=False,
                    )
                    b_dir_input = gr.Textbox(
                        label="或填写待处理歌曲文件夹路径（支持 Windows 路径如 D:\\Songs，可与上方队列合并）",
                        placeholder="private_audio/songs 或 D:\\Music\\todo-songs",
                    )
                    b_out_dir = gr.Textbox(
                        label="输出根目录（自动创建 伴奏/ 与 主唱干声/）",
                        value="private_audio/separated_songs",
                    )
                with gr.Column():
                    b_remove_harmony = gr.Checkbox(
                        label="第二步：去和声，只留主唱（HP5_only_main_vocal，无和声清唱可取消勾选）",
                        value=True,
                    )
                    b_dereverb = gr.Checkbox(
                        label="第三步：去混响防电音（onnx_dereverb_By_FoxJoy）",
                        value=True,
                    )
                    b_format = gr.Radio(
                        label="导出文件格式",
                        choices=["wav", "flac", "mp3", "m4a"],
                        value="wav",
                    )
                    b_agg = gr.Slider(minimum=0, maximum=20, step=1, value=10, label="HP5 去和声强度（默认 10）")
                    with gr.Row():
                        b_skip_exist = gr.Checkbox(label="跳过已处理歌曲", value=True)
                        b_keep_inter = gr.Checkbox(label="保留中间产物", value=False)
                    b_btn_run = gr.Button("开始批量三步提取", variant="primary")
            b_output_log = gr.Textbox(label="批处理进度与结果", lines=14, interactive=False)
            b_wav_inputs.upload(
                _uvr_append_from_drop,
                [b_wav_inputs, b_queue_state],
                [b_queue_state, b_queue_preview, b_wav_inputs],
            )
            b_btn_add_dir.upload(
                _uvr_append_from_btn,
                [b_btn_add_dir, b_queue_state],
                [b_queue_state, b_queue_preview],
            )
            b_btn_pop.click(
                _uvr_remove_last,
                [b_queue_state],
                [b_queue_state, b_queue_preview],
            )
            b_btn_clear.click(
                _uvr_clear_queue,
                [b_queue_state],
                [b_queue_state, b_queue_preview],
            )
            b_btn_run.click(
                run_three_step_batch,
                [
                    b_dir_input,
                    b_queue_state,
                    b_wav_inputs,
                    b_out_dir,
                    b_remove_harmony,
                    b_dereverb,
                    b_format,
                    b_agg,
                    b_keep_inter,
                    b_skip_exist,
                ],
                [b_output_log],
            )

        with gr.Tab("单模型自由分离（原版 UVR5）"):
            with gr.Group():
                gr.Markdown(html_center(i18n("伴奏人声分离&去混响&去回声"), "h2"))
                with gr.Group():
                    gr.Markdown(
                        value=html_left(
                            i18n("人声伴奏分离批量处理， 使用UVR5模型。")
                            + "<br>"
                            + i18n(
                                "合格的文件夹路径格式举例： E:\\codes\\py39\\vits_vc_gpu\\白鹭霜华测试样例(去文件管理器地址栏拷就行了)。"
                            )
                            + "<br>"
                            + i18n("模型分为三类：")
                            + "<br>"
                            + i18n(
                                "1、保留人声：不带和声的音频选这个，对主人声保留比HP5更好。内置HP2和HP3两个模型，HP3可能轻微漏伴奏但对主人声保留比HP2稍微好一丁点；"
                            )
                            + "<br>"
                            + i18n("2、仅保留主人声：带和声的音频选这个，对主人声可能有削弱。内置HP5一个模型；")
                            + "<br>"
                            + i18n("3、去混响、去延迟模型（by FoxJoy）：")
                            + "<br>  "
                            + i18n("(1)MDX-Net(onnx_dereverb):对于双通道混响是最好的选择，不能去除单通道混响；")
                            + "<br>&emsp;"
                            + i18n(
                                "(234)DeEcho:去除延迟效果。Aggressive比Normal去除得更彻底，DeReverb额外去除混响，可去除单声道混响，但是对高频重的板式混响去不干净。"
                            )
                            + "<br>"
                            + i18n("去混响/去延迟，附：")
                            + "<br>"
                            + i18n("1、DeEcho-DeReverb模型的耗时是另外2个DeEcho模型的接近2倍；")
                            + "<br>"
                            + i18n("2、MDX-Net-Dereverb模型挺慢的；")
                            + "<br>"
                            + i18n("3、个人推荐的最干净的配置是先MDX-Net再DeEcho-Aggressive。"),
                            "h4",
                        )
                    )
                    with gr.Row():
                        with gr.Column():
                            model_choose = gr.Dropdown(label=i18n("模型"), choices=uvr5_names)
                            dir_wav_input = gr.Textbox(
                                label=i18n("输入待处理音频文件夹路径"),
                                placeholder="C:\\Users\\Desktop\\todo-songs",
                            )
                            wav_inputs = gr.File(
                                file_count="multiple", label=i18n("也可批量输入音频文件, 二选一, 优先读文件夹")
                            )
                        with gr.Column():
                            agg = gr.Slider(
                                minimum=0,
                                maximum=20,
                                step=1,
                                label=i18n("人声提取激进程度"),
                                value=10,
                                interactive=True,
                                visible=False,  # 先不开放调整
                            )
                            opt_vocal_root = gr.Textbox(label=i18n("指定输出主人声文件夹"), value="output/uvr5_opt")
                            opt_ins_root = gr.Textbox(label=i18n("指定输出非主人声文件夹"), value="output/uvr5_opt")
                            format0 = gr.Radio(
                                label=i18n("导出文件格式"),
                                choices=["wav", "flac", "mp3", "m4a"],
                                value="flac",
                                interactive=True,
                            )
                            with gr.Column():
                                with gr.Row():
                                    but2 = gr.Button(i18n("转换"), variant="primary")
                                with gr.Row():
                                    vc_output4 = gr.Textbox(label=i18n("输出信息"), lines=3)
                        but2.click(
                            uvr,
                            [
                                model_choose,
                                dir_wav_input,
                                opt_vocal_root,
                                wav_inputs,
                                opt_ins_root,
                                agg,
                                format0,
                            ],
                            [vc_output4],
                            api_name="uvr_convert",
                        )
_allowed_paths = [p for p in os.environ.get("GRADIO_ALLOWED_PATHS", "").split(os.pathsep) if p]
if not _allowed_paths and os.path.isdir("/content"):
    _allowed_paths = ["/content"]
app.queue().launch(  # concurrency_count=511, max_size=1022
    server_name="0.0.0.0",
    inbrowser=not is_share and not os.environ.get("COLAB_RELEASE_TAG"),
    share=is_share,
    server_port=webui_port_uvr5,
    allowed_paths=_allowed_paths or None,
    # quiet=True,
)
