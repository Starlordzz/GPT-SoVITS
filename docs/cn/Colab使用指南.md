# GPT-SoVITS Google Colab 网页版中文使用指南（T4 / L4 / A100）

直接从本 GitHub 仓库在 Google Colab 网页版打开即可使用，全流程简体中文界面，**不使用 Google Drive，私有音频绝不上传到 GitHub**。

- **一键打开全流程中文 WebUI（训练 + 推理）**：  
  `https://colab.research.google.com/github/Starlordzz/GPT-SoVITS/blob/main/Colab-WebUI.ipynb`
- **一键打开纯推理中文 WebUI**：  
  `https://colab.research.google.com/github/Starlordzz/GPT-SoVITS/blob/main/Colab-Inference.ipynb`

---

## 1. 本次优化说明

1. **修复 Colab Linux 音频解码与英文 G2P 报错**（`tools/portable_runtime.py`）：移除 Windows 硬编码路径 `runtime/ffmpeg.exe` 与 `runtime/nltk_data`，Linux/Colab 下自动使用 Conda/系统的 `ffmpeg`、`ffprobe` 与 `$PY_PREFIX/nltk_data`。
2. **修复 `install.sh` 在 Colab 非交互终端中断**（`install.sh`）：保护 `tput cuu1 && tput el` 不在无 TTY 环境下触发 `set -eE` 退出，修正 `echo -e"${INFO}` 笔误。
3. **移除强杀内核的 `condacolab` + `Anaconda3`**（`Colab-WebUI.ipynb`、`Colab-Inference.ipynb`）：改用 `/opt/miniforge` 安装轻量级 `Miniforge3`，不重启 Colab 内核，也不受 Anaconda 商业源 ToS 阻断。
4. **全链路 WebUI 默认简体中文（`zh_CN`）**：改造 `tools/i18n/i18n.py`、`webui.py`、`GPT_SoVITS/inference_webui.py`、`GPT_SoVITS/inference_webui_fast.py`、`tools/uvr5/webui.py`、`tools/subfix_webui.py`，主界面与所有子界面在英文系统的 Colab 上均默认中文，同时修复 `is_share` 大小写解析并放行 `/content` 目录读取。
5. **纯本地文件流 + 私有音频防误传**：
   - `.gitignore` 与 `.git/info/exclude` 双重屏蔽 `*.wav`、`*.mp3`、`*.flac`、`*.m4a`、`*.ogg`、`*.aac`、`*.opus`、`*.wma` 及 `private_audio/`、`datasets/`。
   - 新增 `tools/colab_local_bridge.py`：提供带一次性随机密码保护的中文直传面板，支持大音频 `.zip` 上传、本地已有 `.ckpt`/`.pth` 上传以及训练完成后打包下载权重回本地硬盘。

---

## 2. 使用步骤（Colab 网页版）

### 步骤 1：从 GitHub 打开 Notebook 并选择 GPU
1. 在浏览器打开 `https://colab.research.google.com/github/Starlordzz/GPT-SoVITS/blob/main/Colab-WebUI.ipynb`（或在 GitHub 打开 [Colab-WebUI.ipynb](../../Colab-WebUI.ipynb) 后点击顶部的 **Open in Colab** 徽章）。
2. 在 Colab 顶部菜单点击：**代码执行程序（Runtime）** → **更改运行时类型（Change runtime type）** → 选择 **T4 GPU**（免费/付费）、**L4 GPU** 或 **A100 GPU**（付费）→ 保存。

### 步骤 2：运行 Cell 1 和 Cell 2（初始化环境）
1. **Cell 1**：检查分配到的 GPU 型号（T4 / L4 / A100）与推荐 `batch_size`。
2. **Cell 2**：直接点击运行，自动准备本仓库代码、安装 Miniforge3 + Python 3.10 环境 + PyTorch + 依赖 + 预训练底模（默认 `CU126`、`DOWNLOAD_UVR5 = True`，首次约 4~8 分钟，无需手动拉取其他代码）。

### 步骤 3：上传本地私有音频（不经 GitHub、不用 Google Drive）
> 仅做 Zero-Shot 纯推理可跳过本步，直接到步骤 4（Cell 5）在网页内上传参考音频。

- **方式 3A（Colab 原生上传，最简单）**：运行 **Cell 3A**，点击「选择文件」多选本地音频或上传打包好的 `.zip`（自动解压到 `/content/private_audio`）。也可以直接打开 Colab 左侧栏「📁 文件」，把音频拖进 `/content/private_audio`。
- **方式 3B（超大音频包 / 本地已有 `.ckpt` `.pth` 权重）**：运行 **Cell 3B**，打开打印的公网链接并用一次性随机账号密码登录，传完后点击停止 Cell 3B。

### 步骤 4：启动中文 WebUI（Cell 4 或 Cell 5）
- **全流程训练 + 推理**：运行 **Cell 4**，点击输出的 `Running on public URL: https://xxxxxxxxxxxx.gradio.live` 打开全中文主界面。
  - 在「待切分 / UVR5 输入音频目录」中填入：`/content/private_audio`。
  - 在主界面点击「开启人声分离 / 音频标注 / TTS推理 WebUI」后，对应子页面的 `https://yyyyyyyyyyyy.gradio.live` 中文公网链接也会打印在 Cell 4 的输出日志中。
- **纯推理**：运行 **Cell 5** 启动纯推理中文界面。

### 步骤 5：T4 / L4 / A100 训练参数建议

| GPU 型号 | 显存 | v2 / v2Pro 建议 `batch_size` | v3 / v4 / v5 建议 `batch_size` | 显存优化 |
| :--- | :--- | :--- | :--- | :--- |
| **T4** | 16 GB | `4 ~ 8` | `1 ~ 2` | 默认 `is_half=True`；v3/v4/v5 勾选梯度检查点 |
| **L4** | 24 GB | `8 ~ 12` | `2 ~ 4` | 默认 `is_half=True` |
| **A100** | 40 GB / 80 GB | `16 ~ 32` | `4 ~ 8` | 默认 `is_half=True` |

### 步骤 6：训练完成后下载模型回本地电脑（Cell 6）
> Colab 实例关闭后 `/content` 会自动清空，断开前务必下载权重。

- 停止 Cell 4，运行 **Cell 6A** 一键打包 `GPT_weights*` 与 `SoVITS_weights*` 并弹出浏览器下载；若权重体积较大导致浏览器原生下载中断，运行 **Cell 6B** 通过带一次性密码的下载面板稳定下载回本地电脑。

### 步骤 7（进阶）：自动化网格参数微调与一键清理（Cell 7 / Cell 8）
- **Cell 7（自动化网格微调 + 自动打包）**：先在 WebUI 完成数据预处理并至少启动过一次 SoVITS 与 GPT 训练（生成 `TEMP/tmp_s2.json` 和 `TEMP/tmp_s1.yaml`）后停止 WebUI，修改 Cell 7 中的 `param_grid` 即可自动遍历多组 `batch_size` / `epochs`；每轮前仅清理 `logs_s1*` / `logs_s2*` 断点目录（完整保留预处理特征），跑完自动打包全部权重下载。
- **Cell 8（一键清理换新音源）**：更换原始音频重新训练前运行，清空 `/content/private_audio`、`output`、`logs`、`TEMP`、`weight_exports` 及所有历史权重，保留 Conda 环境与预训练底模，免重装即可开始新音源训练。

---

## 3. 常见问题

1. **为什么打开后还是英文？**
   - 确认运行的是 Cell 4 / Cell 5（已注入 `language=zh_CN` 和参数 `zh_CN`），且 `REPO_URL` 指向 `https://github.com/Starlordzz/GPT-SoVITS.git`。
2. **Gradio 报错无法读取 `/content/private_audio`？**
   - 启动命令已配置 `export GRADIO_ALLOWED_PATHS="/content"`；若自定义启动请保留该环境变量。
3. **T4 训练 v3 / v4 / v5 报 CUDA OOM？**
   - 将 `batch_size` 降为 `1` 或 `2`，勾选「开启梯度检查点」，并在训练前关闭「人声分离 / 推理 WebUI」等占显存子进程。
