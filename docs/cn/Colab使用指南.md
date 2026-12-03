# Voice AI Studio — Google Colab 统一总启动指南（T4 / L4 / A100）

本仓库在 Google Colab 上仅保留唯一的总启动 Notebook：[Colab-Studio.ipynb](../../Colab-Studio.ipynb)。一份文件统一覆盖 **Google Drive 读写**、**统一中文 Web 总控制台**、**人声提取工作流模式（可选步数与每步模型）**、**GPT-SoVITS 训练与纯推理**、**Applio 歌声替换**、**人声与伴奏一键合轨**与**训练权重导出**。

- **Colab 一键打开链接**：`https://colab.research.google.com/github/Starlordzz/GPT-SoVITS/blob/main/Colab-Studio.ipynb`

---

## 1. 使用步骤

### 步骤 1：打开 Notebook 并选择 GPU
1. 在浏览器打开 `https://colab.research.google.com/github/Starlordzz/GPT-SoVITS/blob/main/Colab-Studio.ipynb`（或将本地 [Colab-Studio.ipynb](../../Colab-Studio.ipynb) 上传至 Colab）。
2. 在 Colab 顶部菜单点击 `代码执行程序 (Runtime)` → `更改运行时类型 (Change runtime type)` → 选择 **T4 GPU**、**L4 GPU** 或 **A100 GPU**（仅执行人声与伴奏合轨可使用 CPU）。

### 步骤 2：运行 Cell 1（总控配置、连接 Drive 与按需安装）
1. 保持 `MOUNT_DRIVE = True`，按 Colab 提示完成 Google Drive 授权。
2. 按本次任务选择 `INSTALL_PROFILE`：
   - **仅人声提取与合轨（轻量快装，约 1 分钟）**：仅安装总控制台与 UVR5 / FFmpeg 依赖，不安装 Conda。
   - **GPT-SoVITS 全流程 + 人声提取与合轨**：额外在 `/opt/miniforge` 安装 `GPTSoVITS`（Python 3.10）独立环境与预训练底模。
   - **Applio 歌声替换 + 人声提取与合轨**：额外安装 `Applio`（Python 3.12）独立环境与底模。
   - **全套（GPT-SoVITS + Applio + 人声提取与合轨）**：一次性安装全部隔离环境。

### 步骤 3：运行 Cell 2（一键启动统一中文总控制台）
运行 Cell 2 后，点击输出的 `https://xxxxxxxxxxxx.gradio.live` 公网链接，在同一个界面内使用全部功能：
1. **服务控制台**：一键启停 GPT-SoVITS 全流程、GPT-SoVITS 纯推理、Applio 歌声替换（子页面自动生成 Gradio 公网链接）。
2. **批量人声提取（工作流模式）**：通过滑块选择 `1 ~ 5` 步或填写逗号分隔的自定义工作流，为每一步指定模型（支持 BS-Roformer / Mel-Band Roformer / HP2 / HP3 / HP5 / FoxJoy / VR-DeEchoNormal / VR-DeEchoAggressive / VR-DeEchoDeReverb 及自定义权重），支持缺失内置权重自动下载与断点续传。第 1 步非人声轨保存至 `<输出目录>/伴奏/`，最后一步主轨保存至 `<输出目录>/主唱干声/`。
3. **人声与伴奏一键合轨**：上传或填入本地 / Google Drive 路径，调节人声与伴奏音量权重，一键生成立体声 WAV 并支持试听下载。
4. **权重归位**：上传 `.ckpt` / `.pth` / `.index` / `.yaml` / `.onnx` 或 `.zip`，自动归位至对应目录。

### 步骤 4：快捷直跑单元（无需打开 WebUI）
- **Cell 3（批量人声提取 · 工作流模式）**：直接在 Colab 表单中选择 `WORKFLOW_STEPS`（1~5 步）与 `STEP_1_MODEL` ~ `STEP_5_MODEL`（或填写 `CUSTOM_WORKFLOW`），填写 `DRIVE_INPUT_DIR` 读取 Drive 歌曲或留空浏览器上传，结果默认保存至 `我的云端硬盘/UVR5 批量分离/<JOB_NAME>/results`。
- **Cell 4（人声与伴奏一键合轨）**：填写 `VOCAL_PATH`、`ACCOMPANIMENT_PATH` 与 `OUTPUT_WAV`（均支持 Drive 或 `/content` 路径），运行即生成立体声 WAV。
- **Cell 5A / 5B（Drive 导入与训练权重导出）**：5A 支持把 Drive 中任意文件或文件夹复制到当前运行时；5B 在停止 WebUI 后将 GPT-SoVITS 与 Applio 训练权重统一打包保存到 `我的云端硬盘/VoiceAIStudio/模型导出/` 或下载到电脑。
- **Cell 6（一键清理）**：勾选 `CONFIRM_CLEAN` 后清理临时音频与训练断点，保留已装环境与底模。

---

## 2. T4 / L4 / A100 训练参数建议

| GPU 型号 | 显存 | v2 / v2Pro 建议 `batch_size` | v3 / v4 / v5 建议 `batch_size` | 显存优化 |
| :--- | :--- | :--- | :--- | :--- |
| **T4** | 16 GB | `4 ~ 8` | `1 ~ 2` | 默认 `is_half=True`；v3/v4/v5 勾选梯度检查点 |
| **L4** | 24 GB | `8 ~ 12` | `2 ~ 4` | 默认 `is_half=True` |
| **A100** | 40 GB / 80 GB | `16 ~ 32` | `4 ~ 8` | 默认 `is_half=True` |

---

## 3. 常见问题

1. **为什么上传本地 `Colab-Studio.ipynb` 到 Colab 后，Web 总控制台提示未包含最新工作流标签？**
   - Cell 1 会从 GitHub 仓库拉取 `studio.py`；在本地最新提交尚未推送到 GitHub 前，Cell 3（工作流人声提取）与 Cell 4（一键合轨）自带兼容运行器可直接运行，推送后 Cell 2 总控制台即同步显示全部新标签页。
2. **T4 训练 v3 / v4 / v5 报 CUDA OOM？**
   - 将 `batch_size` 降为 `1` 或 `2`，勾选「开启梯度检查点」，并在训练前在总控制台点击「停止全部服务（释放显存）」释放其他子进程显存。
3. **Gradio 无法读取 `/content` 或 `/content/drive` 目录？**
   - `Colab-Studio.ipynb` 与 `studio.py` 已默认配置 `GRADIO_ALLOWED_PATHS="/content"`，挂载 Drive 后可直接填写 `/content/drive/MyDrive/...` 路径。
