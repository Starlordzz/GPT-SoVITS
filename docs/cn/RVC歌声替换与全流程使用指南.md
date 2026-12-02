# GPT-SoVITS 全流程 + RVC 歌声替换使用指南（本地 WSL2 / Windows & Google Colab）

本仓库现已集成两套完整音频 AI 工作流，环境彼此完全隔离，互不冲突，且**所有私有音频与训练权重均受 Git 双重屏蔽，绝不上传 GitHub**：

| 模块 | 用途 | 独立环境 | 默认端口 | 本地启动脚本 | Colab 网页版 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPT-SoVITS 完整主界面** | 预处理（UVR5 / 切分 / 降噪 / ASR / 打标）→ 特征提取 → GPT/SoVITS 训练 → TTS 推理 + RVC 入口 | `GPTSoVITS`（Python 3.10） | `9874` | `bash go-webui.sh` / `go-webui.bat` | `Colab-WebUI.ipynb` |
| **GPT-SoVITS 纯推理界面** | 直接加载本地 `.ckpt` + `.pth` 做中文 TTS 合成 | `GPTSoVITS`（Python 3.10） | `9872` | `bash go-infer-webui.sh` / `go-infer-webui.bat` | `Colab-Inference.ipynb` |
| **RVC 歌声替换界面** | 歌曲人声/伴奏分离（PyMSS/MSST）→ 干声预处理 → RMVPE 音高提取 → 歌声训练 → AI 翻唱替换 | `RVC`（Python 3.12） | `7865` | `bash go-rvc-webui.sh` / `go-rvc-webui.bat` | `Colab-RVC.ipynb` |

---

## 一、GPT-SoVITS 本地完整全流程（预处理 → 训练 → 推理）

### 1. 环境准备（含 UVR5 模型）
```bash
conda create -n GPTSoVITS python=3.10 -y
conda activate GPTSoVITS
bash install.sh --device CU126 --source ModelScope --download-uvr5
```

### 2. 一键启动完整中文主 WebUI
- **WSL2 / Linux**：`bash go-webui.sh`（端口 `9874`）
- **Windows**：双击 `go-webui.bat`

### 3. 全流程操作顺序
1. **0a-UVR5 人声分离**（可选，若原始素材带伴奏/混响）：输入原始音频目录（如 `private_audio`），输出纯干人声到 `output/uvr5_opt`。
2. **0a-语音切分**：输入干声目录，切分为 3~10 秒片段输出至 `output/slicer_opt`。
3. **0b-语音降噪**（可选）：对有底噪的切片做降噪。
4. **0c-语音识别（ASR）**：输入 `output/slicer_opt`，生成标注清单 `output/asr_opt/slicer_opt.list`。
5. **0d-语音文本校对标注**：加载 `.list` 校对错别字与静音段。
6. **1A-训练集格式化**：依次完成文本/BERT、HuBERT/wav32k、语义 Token 提取。
7. **1B-微调训练**：先训 SoVITS，再训 GPT（RTX 3060 6GB 建议选 `v2Pro`、`batch_size=2~4`、`is_half=True`）。
8. **1C-推理**：刷新模型路径，选择训好的 `.ckpt` 与 `.pth` 即可合成（或改用轻量脚本 `bash go-infer-webui.sh`）。

---

## 二、RVC 歌声替换全流程（内置 `rvc/`）

### 1. 安装独立 Python 3.12 `RVC` 环境（不影响 `GPTSoVITS`）
```bash
conda create -n RVC python=3.12 -y
conda activate RVC
bash rvc/install_rvc.sh --device CU128 --source HF --download-pymss
```
> 若在国内直连 HuggingFace 较慢，把 `--source HF` 改为 `--source HF-Mirror`。

### 2. 启动中文 RVC 歌声替换界面（两种入口）
- **独立启动（推荐）**：
  - WSL2 / Linux：`bash go-rvc-webui.sh`（默认端口 `7865`）
  - Windows：双击 `go-rvc-webui.bat`
- **从 GPT-SoVITS 主界面启动**：打开 `go-webui.sh` 后切换到顶部标签页 **`2-RVC-歌声替换与变声`**，点击「开启 RVC 歌声替换 WebUI」。

### 3. 歌声替换（AI 翻唱）标准 4 步
1. **伴奏人声分离（PyMSS / MSST 选项卡）**：
   - 将你想翻唱的原曲拆成「纯干人声（去和声、去混响）」与「纯伴奏」。
   - 训练你自己的歌手模型时，建议准备 **5 ~ 15 分钟** 干净无伴奏、无混响的干声放在 `private_audio/`。
2. **训练你的 RVC 歌手模型（训练选项卡）**：
   - 填写实验名、目标采样率（推荐 `48k`）、版本选 `v2`、带音高指导选「是」。
   - 输入干声文件夹路径（如 `/mnt/d/LEARNING/vibeproject/GPT-SoVITS/private_audio`）。
   - 点击「处理数据」→ 音高提取选 `rmvpe` 点击「特征提取」→ 点击「一键训练」（或分别训练模型 + 训练特征索引）。
   - 训练完成后模型自动保存在 `rvc/assets/weights/<模型名>.pth`，索引文件保存在 `rvc/logs/<实验名>/added_*.index`（可复制到 `rvc/assets/indices/`）。
3. **歌声替换推理（模型推理选项卡）**：
   - 顶部刷新并选择你的 `.pth` 模型与对应的 `.index` 索引文件。
   - 输入第 1 步分离出来的「原唱干人声」路径。
   - **变调（半音）**：同性翻唱填 `0`；男唱女歌填 `-12`；女唱男歌填 `+12`。
   - 音高算法选 `rmvpe`，特征检索占比 `0.5 ~ 0.75`，点击「转换」导出替换后的新人声。
4. **混音合轨**：
   - 用 Audacity / Adobe Audition 或 FFmpeg 把「替换后的新人声」与第 1 步的「纯伴奏」合轨即可：
     ```bash
     ffmpeg -i 新人声.wav -i 纯伴奏.wav -filter_complex amix=inputs=2:duration=longest:dropout_transition=0 翻唱成品.wav
     ```

---

## 三、Google Colab 网页版一键入口

- **GPT-SoVITS 全流程**：`https://colab.research.google.com/github/Starlordzz/GPT-SoVITS/blob/main/Colab-WebUI.ipynb`
- **RVC 歌声替换全流程**：`https://colab.research.google.com/github/Starlordzz/GPT-SoVITS/blob/main/Colab-RVC.ipynb`
