# GPT-SoVITS 全流程 + Applio 歌声替换使用指南（本地 WSL2 / Windows & Google Colab）

## 零、统一公共入口（推荐，只记这一个命令）

- **WSL2 / Linux**：
  ```bash
  bash start.sh           # 打开统一中文 Web 控制中心（默认端口 7860）
  bash start.sh --share   # 同时生成 Gradio 公网链接（可绕过本地 TUN 代理）
  ```
- **Windows**：直接双击根目录的 [start.bat](../../start.bat)。
- 控制中心内可一键启停 **GPT-SoVITS 完整全流程（9874）**、**GPT-SoVITS 纯推理（9872）**、**Applio 歌声替换（6969）**，支持网页拖放一键归位本地权重、查看实时日志、一键停止全部服务释放显存，并汇总全部 Google Colab 云端入口。
- 命令行快捷直达子命令：`bash start.sh gsv` / `bash start.sh infer` / `bash start.sh applio` / `bash start.sh import <权重路径>`。

---

本仓库集成了 **完整 GPT-SoVITS（预处理 → 训练 → 推理）** 与 **Applio（RVC-v2 现代版歌声替换 / AI 翻唱）**，两套环境完全隔离互不冲突，且**所有私有音频与训练权重均受 Git 双重屏蔽，绝不上传 GitHub**。

| 模块 | 功能覆盖 | 独立环境 | 默认端口 | 本地一键启动 | Colab 统一总启动 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Voice AI Studio 统一总控台** | 服务管理 + 工作流模式人声提取 + 人声/伴奏一键合轨 + 权重归位 | 统一入口 | `7860` | `bash start.sh` / `start.bat` | `Colab-Studio.ipynb` |
| **GPT-SoVITS 完整主界面** | UVR5 人声分离 → 切分 → 降噪 → ASR 识别 → 打标 → 特征提取 → GPT/SoVITS 训练 → TTS 推理 | `GPTSoVITS`（Python 3.10） | `9874` | 总控台一键启停 | `Colab-Studio.ipynb` |
| **GPT-SoVITS 纯推理界面** | 直接加载本地 `.ckpt` + `.pth` 做中文 TTS 合成 | `GPTSoVITS`（Python 3.10） | `9872` | 总控台一键启停 | `Colab-Studio.ipynb` |
| **Applio 歌声替换界面** | 干声预处理 → RMVPE/FCPE 音高提取 → 歌声模型训练 → 歌声替换推理 → 模型融合与音频分析 | `Applio`（Python 3.12） | `6969` | 总控台一键启停 | `Colab-Studio.ipynb` |

---

## 一、GPT-SoVITS 本地完整全流程（预处理 → 训练 → 推理）

1. **启动完整中文主界面**：
   - WSL2 / Linux：`bash go-webui.sh`（默认端口 `9874`）
   - Windows：双击 `go-webui.bat`
2. **标准操作顺序**：
   - `0a-UVR5 人声分离` → `0a-语音切分` → `0b-降噪`（可选）→ `0c-语音识别（ASR）` → `0d-校对标注` → `1A-特征提取` → `1B-SoVITS/GPT 微调训练` → `1C-推理`。
   - RTX 3060 6GB 本地训练建议选 `v2Pro`、`batch_size=2~4`、`is_half=True`。
   - 已有 Colab 训练权重直接放进 `GPT_weights_v2Pro/` 与 `SoVITS_weights_v2Pro/`（或运行 `bash import-weights.sh <zip路径>`），直接用 `bash go-infer-webui.sh` 推理即可。

---

## 二、Applio 歌声替换全流程（内置 `applio/`）

### 1. 安装独立 Python 3.12 `Applio` 环境（不影响 `GPTSoVITS`）
```bash
conda create -n Applio python=3.12 -y
conda activate Applio
bash applio/install_applio.sh --device CU128 --source HF-Mirror
```
*(若在国外/Colab 环境，将 `--source HF-Mirror` 改为 `--source HF`。)*

### 2. 启动中文 Applio 歌声替换界面（两种入口）
- **独立启动（推荐）**：
  - WSL2 / Linux：`bash go-applio-webui.sh`（默认端口 `6969`；如需穿透 TUN 直接访问可加 `--share`）
  - Windows：双击 `go-applio-webui.bat`
- **从 GPT-SoVITS 主界面启动**：打开 `go-webui.sh` 后切到顶部标签页 **`2-Applio-歌声替换与变声`**，点击「开启 Applio 歌声替换 WebUI」。

### 3. AI 翻唱 / 歌声替换 4 步流程
1. **准备干净干声与原曲伴奏**：
   - 用本仓库 GPT-SoVITS 主界面自带的 **UVR5** 将目标歌曲拆成「纯干人声（无伴奏、去和声/混响）」与「纯伴奏」。
   - 训练你自己的歌手模型时，准备 **5 ~ 15 分钟** 干净干声放到 `private_audio/`。
2. **在 Applio「训练」标签页训练歌手模型**：
   - 填写模型名、目标采样率（推荐 `48k`）、勾选音高提取算法 `rmvpe`（高音表现最稳）。
   - 数据集路径填 `/mnt/d/LEARNING/vibeproject/GPT-SoVITS/private_audio`（Colab 填 `/content/private_audio`）。
   - 依次执行「预处理」→「特征提取」→「训练模型」与「训练索引」。
   - 训练完成后权重自动保存在 `applio/logs/<模型名>/`（包含 `.pth` 与 `.index`）。
3. **在 Applio「推理」标签页执行歌声替换**：
   - 刷新并选中你的 `.pth` 模型与 `.index` 索引文件。
   - 上传第 1 步分离出来的「原唱干人声」。
   - **变调（Pitch）**：同性翻唱填 `0`；男唱女歌填 `-12`；女唱男歌填 `+12`。
   - 音高算法选 `rmvpe`，索引占比 `0.5 ~ 0.75`，点击「转换」导出新人声。
4. **混音合轨**：
   - 本地总控制台（`bash start.sh`）的「3. 人声与伴奏一键合轨」标签页，以及 Colab 统一总启动 [Colab-Studio.ipynb](../../Colab-Studio.ipynb) 均内置一键合轨。
   - 本地终端也可运行以下命令：
   ```bash
   ffmpeg -i 新人声.wav -i 纯伴奏.wav -filter_complex amix=inputs=2:duration=longest:dropout_transition=0 翻唱成品.wav
   ```

---

## 三、Google Colab 网页版统一总启动入口

- **Voice AI Studio 统一总启动（含工作流人声提取、GPT-SoVITS、Applio、一键合轨与 Drive 导入导出）**：`https://colab.research.google.com/github/Starlordzz/GPT-SoVITS/blob/main/Colab-Studio.ipynb`
