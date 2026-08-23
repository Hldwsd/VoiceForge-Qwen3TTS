# VoiceForge-Qwen3TTS — 一键生成音色并使用

[English](README_EN.md) | 中文

基于 [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 的一站式本地语音工具箱：**按文字描述生成任意音色**、**用样例音频克隆并固定音色反复复用**，并内置 OpenAI 兼容的 TTS API 服务。整合包自带便携版 Python 与全部离线依赖，解压即用，无需安装任何环境。

## 功能特性

- **VoiceDesign（按描述生成音色）**：输入一句话描述目标音色（如“低沉沙哑老年男声，语速缓慢，语气悲伤”），无需任何参考音频即可生成对应音色的语音。
- **声音克隆复用（固定音色）**：上传一段参考音频 + 转录文本，一键“提取并固定音色”，之后可反复合成任意新文本，音色稳定一致。
- **音色保存 / 导出**：固定后的音色可保存至 `voices/` 并写入 `fixed_voice.json`，供 API 服务直接复用。
- **双模型按需切换**：VoiceDesign 与 Base 克隆模型按需自动换载，互不影响。
- **中英文界面**：Web 界面右上角一键切换「中文 / English」，切换时保留你已输入的内容；每个参数带「ⓘ」提示说明作用与警告。
- **OpenAI 兼容 API**：`/v1/audio/speech` 端点可直接对接 AstrBot / OpenAI SDK 等生态工具。

## 目录结构

```
VoiceForge-Qwen3TTS/
├── install-huggingface.bat          # 一键安装（模型从 HuggingFace 下载，自动切换 hf-mirror 镜像）
├── install-modelscope.bat # 一键安装（模型从魔塔 ModelScope 下载）
├── download_models.py     # ModelScope 模型下载脚本
├── download_models_hf.py  # HuggingFace 模型下载脚本
├── runtime/             # 便携版 Python 3.12 与全部依赖（首次运行 install 自动生成）
├── requirements/        # 离线依赖 wheel 与 Python 运行时压缩包
├── app.py               # Gradio Web 界面（VoiceDesign + 克隆复用）
├── api_server.py        # FastAPI 克隆复用服务（OpenAI 兼容）
├── common.py            # 两服务共用的路径 / 配置 / 工具函数
├── i18n.py              # Web 界面全部文案与参数说明（中/英）
├── assets/logo.png      # Web 界面顶部 Logo
├── start.bat            # 一键启动 Web 界面（使用 runtime 内 Python）
├── start_api.bat        # 一键启动 API 服务（使用 runtime 内 Python）
├── model-voiceDesign    # VoiceDesign 模型（install 自动下载，不入库）
├── model-base           # Base 克隆模型（install 自动下载，不入库）
├── voices/              # 保存/导出的固定音色（参考音频）
├── outputs/             # 合成音频输出
└── fixed_voice.json     # 当前“固定音色”配置
```

## 环境要求

- Windows 10/64 位及以上（整合包）；源码方式另支持 Linux / macOS
- 推荐 8GB+ 显存的 NVIDIA GPU（无显卡会显著变慢）
- 可选：`ffmpeg`（用于 mp3/aac/opus 输出与 OpenAI 端点）

## 安装

### 一键安装（推荐）

解压整合包后双击任一脚本，按提示等待完成即可：

| 脚本 | 模型下载路线 | 说明 |
|---|---|---|
| `install-huggingface.bat` | HuggingFace | 自动探测网络，`huggingface.co` 不通时自动切换 `hf-mirror.com` 镜像 |
| `install-modelscope.bat` | 魔塔 ModelScope | 国内速度快；会在线安装 modelscope |

两者都会自动完成：

1. 解压便携版 Python 到 `runtime\`（无需在本机安装 Python）；
2. 从 `requirements\` **离线**安装全部依赖（torch 为 CUDA 12.8 构建，支持 RTX 50 系等新架构）；
3. 下载两个模型到 `model-base` / `model-voiceDesign`（约 8.4 GB，支持断点续传，重复运行自动跳过已下载文件）。

> 唯一需要联网的就是第 2 步的 get-pip 引导、modelscope（仅 ModelScope 路线）与第 3 步的模型下载。

完成后运行 `start.bat` 即可使用。

### 手动下载模型（可选）

模型也可以手动下载后放入对应目录：

| 目录 | 模型 | 魔塔仓库 |
|---|---|---|
| `model-voiceDesign` | Qwen3-TTS-12Hz-1.7B-VoiceDesign | [Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign](https://modelscope.cn/models/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) |
| `model-base` | Qwen3-TTS-12Hz-1.7B-Base | [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://modelscope.cn/models/Qwen/Qwen3-TTS-12Hz-1.7B-Base) |

目录中必须包含 `speech_tokenizer/`、`config.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt`、`model.safetensors` 等文件。

```python
from modelscope import snapshot_download
snapshot_download("Qwen/Qwen3-TTS-12Hz-1.7B-Base", local_dir="model-base")
snapshot_download("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", local_dir="model-voiceDesign")
# 或 huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir model-base
```

### 从源码安装（不用整合包）

```bash
git clone <本仓库地址>
cd VoiceForge-Qwen3TTS
python -m venv venv

# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

# 首次请先装 CUDA 版 torch（示例 CUDA 12.8，兼容 RTX 50 系；老显卡可换 cu121/cu124）
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 使用

### 1. Web 界面（一键生成 / 克隆音色）

```bash
start.bat        # Windows，自动使用项目内 runtime\python.exe
# 或
python app.py
```

打开 http://127.0.0.1:7860 ：

1. **VoiceDesign**：选一个预设或用自然语言填写“音色指令”，输入文字点“生成语音”。
2. **声音克隆**：从 `outputs/` 挑一个样例或上传参考音频，填好转录文本 → 点“提取并固定音色” → 输入新文本点“用固定音色生成”。
3. 点“保存并导出音色”后，即可用 `start_api.bat` 启动 API 直接复用该音色。

### 2. API 服务（固定音色复用）

```bash
start_api.bat            # 标准模式（默认）：忽略 stream 参数，始终返回完整音频，兼容所有客户端
start_api_stream.bat     # 流式模式：长文本按句切分、边合成边推送（等价于设 TTS_STREAM=1）
# 或
python api_server.py
```

启动后访问 http://127.0.0.1:8010/docs 查看接口。

| 端点 | 说明 |
|---|---|
| `POST /api/voice-clone` | 用固定音色合成，返回 WAV。请求体 `{"text": "...", "language": "Chinese", "stream": false, "sample": {...}}` |
| `POST /api/fix-voice` | multipart 上传参考音频 + `ref_text`/`x_vector_only_mode`/`name`，固定并保存音色 |
| `POST /v1/audio/speech` | OpenAI 兼容端点，`{"model":"Qwen3-TTS","input":"...","voice":"myvoice","response_format":"mp3","stream":false}` |
| `GET /v1/models` | 列出模型 |
| `GET /api/status` | 服务与音色状态 |

**curl 示例**

```bash
curl -X POST http://127.0.0.1:8010/api/voice-clone \
  -H "Content-Type: application/json" \
  -d '{"text":"今天天气真好，我们一起去公园走走吧。","language":"Chinese"}' \
  -o out.wav

# OpenAI 兼容
curl -X POST http://127.0.0.1:8010/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3-TTS","input":"你好呀","voice":"XiaoA","response_format":"mp3"}' \
  -o out.mp3
```

**伪流式（长文本边合成边播放，需用 `start_api_stream.bat` 启动）**

模型本身不支持真正的流式生成，流式模式下服务端会把长文本按句切分后**逐句合成、
边合成边推送**（chunked transfer），客户端收到第一句即可开始播放，无需等整段合成完。
实测约 50 秒的整段文本，首包延迟从 ~50s 降到 ~8s。

> 接入不支持流式响应的客户端（部分 OpenAI SDK 封装等）时请用标准模式 `start_api.bat`：
> 即使请求里带了 `"stream": true` 也会被忽略，始终返回完整音频。

```bash
# voice-clone：stream=true 推送 PCM 裸流（s16le 单声道，采样率见响应头 X-Sample-Rate）
curl -N -X POST http://127.0.0.1:8010/api/voice-clone \
  -H "Content-Type: application/json" \
  -d '{"text":"第一句话……第二句话……","stream":true}' --output - | ffplay -

# OpenAI 兼容：stream=true 按 response_format 推送（推荐 pcm 或 mp3）
curl -N -X POST http://127.0.0.1:8010/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3-TTS","input":"第一句话……","voice":"XiaoA","response_format":"mp3","stream":true}' \
  --output - | ffplay -
```

流式响应头：`X-Stream: sentence-chunked; total=N`（切分句数）；PCM 另有
`X-Sample-Rate` / `X-Sample-Format: s16le` / `X-Channels: 1`。

### 环境变量（API 服务）

| 变量 | 默认 | 说明 |
|---|---|---|
| `TTS_DEVICE` | `cuda:0` | 设备，CPU 可用 `cpu` |
| `TTS_DTYPE` | `bfloat16` | 精度，可选 `float16` / `float32` |
| `TTS_ATTN` | `sdpa` | 注意力实现，可换 `eager` |
| `TTS_PORT` | `8010` | 服务端口 |
| `TTS_STREAM` | `0` | 伪流式开关；`1` 时支持 `"stream": true` 逐句推送（标准模式下该参数被忽略） |

## 常见问题

- **sox 找不到 / flash-attn 未安装**：仅性能警告，不影响功能（MP3 编码需 ffmpeg）。
- **显存不足**：精度调为 `float32` 或设备选 `cpu`；两个模型不要同时加载。
- **提示“模型文件不完整”**：确认对应模型目录已含 `speech_tokenizer/` 与 `config.json`；重新运行 `install-huggingface.bat` 可续传补全。
- **安装中断**：直接重新运行同一个 install 脚本，已完成步骤会自动跳过。

## License

[MIT](LICENSE)
