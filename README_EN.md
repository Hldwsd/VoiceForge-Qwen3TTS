# VoiceForge-Qwen3TTS — Generate & Reuse Any Voice in One Click

English | [中文](README.md)

A one-stop local voice toolbox based on [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS): **generate any voice from a text description**, **clone and fix a voice from a reference audio for repeated reuse**, with a built-in OpenAI-compatible TTS API server. The all-in-one pack ships with a portable Python and all offline dependencies — unzip and run, no environment setup needed.

## Features

- **VoiceDesign (voice from description)**: describe the target voice in one sentence (e.g. "hoarse elderly male voice, slow pace, sad tone") and synthesize speech with it — no reference audio needed.
- **Voice clone & reuse (fixed voice)**: upload a reference audio + its transcript, click "extract & fix voice" once, then synthesize any new text with that stable voice.
- **Save / export voices**: fixed voices are stored in `voices/` plus `fixed_voice.json`, ready to be reused by the API server.
- **On-demand dual-model switching**: VoiceDesign and Base clone models are hot-swapped on demand.
- **Bilingual UI**: one-click 中文 / English switch in the top-right corner, keeping your inputs; every parameter has a "ⓘ" tooltip.
- **OpenAI-compatible API**: the `/v1/audio/speech` endpoint works directly with AstrBot / OpenAI SDK ecosystems.

## Directory Layout

```
VoiceForge-Qwen3TTS/
├── install-huggingface.bat            # One-click install (models from HuggingFace, auto hf-mirror fallback)
├── install-modelscope.bat # One-click install (models from ModelScope)
├── download_models.py     # ModelScope download script
├── download_models_hf.py  # HuggingFace download script
├── runtime/               # Portable Python 3.12 + all dependencies (created by install)
├── requirements/          # Offline dependency wheels + Python runtime zip
├── app.py                 # Gradio Web UI (VoiceDesign + clone & reuse)
├── api_server.py          # FastAPI clone-reuse server (OpenAI compatible)
├── common.py              # Shared paths / config / helpers
├── i18n.py                # All UI texts & tooltips (zh/en)
├── assets/logo.png        # Web UI logo
├── start.bat              # Launch Web UI (uses bundled runtime\python.exe)
├── start_api.bat          # Launch API server (uses bundled runtime\python.exe)
├── model-voiceDesign      # VoiceDesign model (auto-downloaded by install)
├── model-base             # Base clone model (auto-downloaded by install)
├── voices/                # Saved/exported fixed voices
├── outputs/               # Synthesized audio output
└── fixed_voice.json       # Current "fixed voice" config
```

## Requirements

- Windows 10 64-bit or later (all-in-one pack); Linux / macOS via the source install
- NVIDIA GPU with 8GB+ VRAM recommended (no GPU → much slower)
- Optional: `ffmpeg` (for mp3/aac/opus output and the OpenAI endpoint)

## Installation

### One-click install (recommended)

After unzipping the pack, double-click either script and wait:

| Script | Model download route | Notes |
|---|---|---|
| `install-huggingface.bat` | HuggingFace | Probes the network and falls back to `hf-mirror.com` automatically when `huggingface.co` is unreachable |
| `install-modelscope.bat` | ModelScope | Fast in mainland China; installs modelscope online |

Both automatically:

1. Unpack portable Python into `runtime\` (no local Python installation needed);
2. Install **all** dependencies offline from `requirements\` (torch is the CUDA 12.8 build, supporting newer GPUs such as RTX 50 series);
3. Download both models into `model-base` / `model-voiceDesign` (~8.4 GB, resumable; re-running skips already-downloaded files).

> The only steps needing network: the get-pip bootstrap, modelscope (ModelScope route only), and the model downloads.

Then run `start.bat`.

### Manual model download (optional)

You can also download the models yourself into the matching directories:

| Directory | Model | ModelScope repo |
|---|---|---|
| `model-voiceDesign` | Qwen3-TTS-12Hz-1.7B-VoiceDesign | [Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign](https://modelscope.cn/models/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) |
| `model-base` | Qwen3-TTS-12Hz-1.7B-Base | [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://modelscope.cn/models/Qwen/Qwen3-TTS-12Hz-1.7B-Base) |

Each directory must contain `speech_tokenizer/`, `config.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `model.safetensors`, etc.

```python
from modelscope import snapshot_download
snapshot_download("Qwen/Qwen3-TTS-12Hz-1.7B-Base", local_dir="model-base")
snapshot_download("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", local_dir="model-voiceDesign")
# or: huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir model-base
```

### Install from source (without the all-in-one pack)

```bash
git clone <this repo url>
cd VoiceForge-Qwen3TTS
python -m venv venv

# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

# First install the CUDA build of torch (example CUDA 12.8, works with RTX 50 series; use cu121/cu124 for older GPUs)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Usage

### 1. Web UI (generate / clone voice in one click)

```bash
start.bat        # Windows, uses the bundled runtime\python.exe automatically
# or
python app.py
```

Open http://127.0.0.1:7860 :

1. **VoiceDesign**: pick a preset or write a natural-language voice instruction, type text, click "Generate speech".
2. **Voice cloning**: pick a sample from `outputs/` or upload a reference audio, fill in the transcript → click "Extract & fix voice" → type new text and click "Generate with fixed voice".
3. After "Save & export voice", run `start_api.bat` to reuse that fixed voice through the API.

### 2. API server (fixed-voice reuse)

```bash
start_api.bat            # Standard mode (default): the stream parameter is ignored, always full audio — compatible with every client
start_api_stream.bat     # Streaming mode: long texts are split by sentence and pushed chunk by chunk (equivalent to TTS_STREAM=1)
# or
python api_server.py
```

Visit http://127.0.0.1:8010/docs for the interactive docs.

| Endpoint | Description |
|---|---|
| `POST /api/voice-clone` | Synthesize with the fixed voice, returns WAV. Body: `{"text": "...", "language": "Chinese", "stream": false, "sample": {...}}` |
| `POST /api/fix-voice` | multipart upload of reference audio + `ref_text`/`x_vector_only_mode`/`name`; fixes and saves the voice |
| `POST /v1/audio/speech` | OpenAI-compatible endpoint: `{"model":"Qwen3-TTS","input":"...","voice":"myvoice","response_format":"mp3","stream":false}` |
| `GET /v1/models` | List models |
| `GET /api/status` | Server & voice status |

**curl examples**

```bash
curl -X POST http://127.0.0.1:8010/api/voice-clone \
  -H "Content-Type: application/json" \
  -d '{"text":"今天天气真好，我们一起去公园走走吧。","language":"Chinese"}' \
  -o out.wav

# OpenAI compatible
curl -X POST http://127.0.0.1:8010/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3-TTS","input":"你好呀","voice":"XiaoA","response_format":"mp3"}' \
  -o out.mp3
```

**Pseudo-streaming (synthesize-and-play long texts; requires `start_api_stream.bat`)**

The model itself has no true streaming generation. In streaming mode the server splits
long text into sentences and **synthesizes them one by one, pushing each chunk as soon as
it is ready** (chunked transfer), so the client can start playback after the first sentence
instead of waiting for the whole text. For a ~50 s full generation, time-to-first-audio
drops from ~50 s to ~8 s.

> When integrating clients that do NOT support streaming responses (some OpenAI SDK
> wrappers etc.), use standard mode via `start_api.bat`: a `"stream": true` in the request
> is simply ignored and the server always returns complete audio.

```bash
# voice-clone: stream=true pushes a raw PCM stream (s16le mono; sample rate in the X-Sample-Rate header)
curl -N -X POST http://127.0.0.1:8010/api/voice-clone \
  -H "Content-Type: application/json" \
  -d '{"text":"第一句话……第二句话……","stream":true}' --output - | ffplay -

# OpenAI-compatible: stream=true pushes chunks encoded per response_format (pcm or mp3 recommended)
curl -N -X POST http://127.0.0.1:8010/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3-TTS","input":"第一句话……","voice":"XiaoA","response_format":"mp3","stream":true}' \
  --output - | ffplay -
```

Streaming response headers: `X-Stream: sentence-chunked; total=N` (number of sentences);
PCM also carries `X-Sample-Rate` / `X-Sample-Format: s16le` / `X-Channels: 1`.

### Environment variables (API server)

| Variable | Default | Description |
|---|---|---|
| `TTS_DEVICE` | `cuda:0` | Device; use `cpu` for CPU-only |
| `TTS_DTYPE` | `bfloat16` | Precision; `float16` / `float32` also available |
| `TTS_ATTN` | `sdpa` | Attention implementation; can be `eager` |
| `TTS_PORT` | `8010` | Server port |
| `TTS_STREAM` | `0` | Pseudo-streaming switch; `1` enables `"stream": true` sentence-chunked push (ignored in standard mode) |

## FAQ

- **sox not found / flash-attn not installed**: performance warnings only, functionality is unaffected (MP3 encoding needs ffmpeg).
- **Out of VRAM**: switch precision to `float32` or device to `cpu`; avoid loading both models at once.
- **"Model files incomplete"**: make sure the model directory contains `speech_tokenizer/` and `config.json`; re-running `install-huggingface.bat` resumes and completes the download.
- **Install interrupted**: just re-run the same install script — finished steps are skipped automatically.

## License

[MIT](LICENSE)
