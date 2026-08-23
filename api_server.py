# -*- coding: utf-8 -*-
"""VoiceForge-Qwen3TTS — 克隆复用 API 服务（FastAPI）。

- 启动时只加载 Base 克隆模型（省显存），读取 fixed_voice.json 固定音色
- 每次请求直接复用音色，无需重新上传/提取
- 用法：POST /api/voice-clone {"text": "...", "language": "Chinese"}
- 兼容 OpenAI：POST /v1/audio/speech（AstrBot / OpenAI SDK 可直接对接）

环境变量：
    TTS_DEVICE=cuda:0|cpu   TTS_DTYPE=bfloat16|float16|float32
    TTS_ATTN=sdpa|eager|flash_attention_2   TTS_PORT=8010

伪流式（默认关闭，设 TTS_STREAM=1 或用 start_api_stream.bat 启动时开启）：
    模型本身不支持真正的流式生成，服务端将长文本按句切分后逐句合成、
    边合成边推送（chunked transfer），客户端收到第一句即可开始播放。
    - POST /api/voice-clone   增加 "stream": true（推送 PCM s16le 裸流）
    - POST /v1/audio/speech   增加 "stream": true（按 response_format 推送，
      推荐 pcm 或 mp3；响应头 X-Sample-Rate/X-Sample-Format/X-Channels 描述 PCM）
    关闭时忽略请求中的 "stream": true，始终返回完整音频——兼容不支持
    流式响应的客户端。
"""
import io
import json
import os
import re
import subprocess
import threading
import time
import traceback
from contextlib import asynccontextmanager
from typing import Optional

import librosa
import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from qwen_tts import Qwen3TTSModel

from common import OUTPUT_DIR, VOICE_DIR, load_fixed_voice, safe_name, save_fixed_voice

CLONE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model-base")

DEVICE = os.environ.get("TTS_DEVICE", "cuda:0")
ATTN = os.environ.get("TTS_ATTN", "sdpa")
PORT = int(os.environ.get("TTS_PORT", "8010"))
STREAM_ENABLED = os.environ.get("TTS_STREAM", "0").strip().lower() not in ("0", "false", "no", "off")
DTYPE = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}.get(os.environ.get("TTS_DTYPE", "bfloat16"), torch.bfloat16)

SAMPLING_DEFAULTS = {
    "do_sample": True,
    "temperature": 0.9,
    "top_p": 1.0,
    "top_k": 50,
    "repetition_penalty": 1.05,
    "subtalker_dosample": True,
    "subtalker_temperature": 0.9,
    "subtalker_top_p": 1.0,
    "subtalker_top_k": 50,
    "max_new_tokens": 2048,
}

model = None
clone_prompt = None
fixed_voice = None
PROMPT_CACHE = {}
INFER_LOCK = threading.Lock()  # 串行化模型推理/提取，防止并发请求挤爆显存


class SampleParams(BaseModel):
    do_sample: Optional[bool] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: Optional[float] = None
    subtalker_dosample: Optional[bool] = None
    subtalker_temperature: Optional[float] = None
    subtalker_top_p: Optional[float] = None
    subtalker_top_k: Optional[int] = None
    max_new_tokens: Optional[int] = None

    def merged(self):
        base = dict(SAMPLING_DEFAULTS)
        base.update(self.model_dump(exclude_none=True))
        return base


class CloneReq(BaseModel):
    text: str
    language: str = "Chinese"
    stream: bool = False
    sample: Optional[SampleParams] = None


class DesignReq(BaseModel):
    text: str
    language: str = "Chinese"
    instruct: str = ""
    sample: Optional[SampleParams] = None


class OpenAISpeechReq(BaseModel):
    model: str = "Qwen3-TTS"
    input: str
    voice: str = "alloy"
    response_format: str = "mp3"
    speed: float = 1.0
    stream: bool = False


def ensure_model():
    global model
    if model is None:
        t0 = time.time()
        model = Qwen3TTSModel.from_pretrained(
            CLONE_DIR, device_map=DEVICE, dtype=DTYPE, attn_implementation=ATTN
        )
        print(f"[api] Clone 模型加载完成 {time.time() - t0:.1f}s (device={DEVICE})")
    return model


def ensure_clone_prompt():
    global clone_prompt
    if clone_prompt is not None:
        return clone_prompt
    if fixed_voice is None:
        return None
    ref = fixed_voice.get("ref")
    if not ref:
        return None
    m = ensure_model()
    t0 = time.time()
    with INFER_LOCK:
        clone_prompt = m.create_voice_clone_prompt(
            ref_audio=ref,
            ref_text=fixed_voice.get("ref_text"),
            x_vector_only_mode=fixed_voice.get("x_vector_only_mode", False),
        )
    print(f"[api] 固定音色「{fixed_voice.get('name', 'unnamed')}」提取完成 {time.time() - t0:.1f}s")
    return clone_prompt


def get_voice_prompt(voice):
    """按 OpenAI voice 名称取音色：优先已保存的 voices/<name>.wav，否则回退固定音色。"""
    name = safe_name(voice)
    if name in PROMPT_CACHE:
        return PROMPT_CACHE[name]
    wavf = os.path.join(VOICE_DIR, f"{name}.wav")
    metaf = os.path.join(VOICE_DIR, f"{name}.meta.json")
    if os.path.exists(wavf) and os.path.exists(metaf):
        return _extract_named_voice(name, metaf, wavf)
    return ensure_clone_prompt()


def _extract_named_voice(name, metaf, wavf):
    with open(metaf, "r", encoding="utf-8") as f:
        meta = json.load(f)
    m = ensure_model()
    t0 = time.time()
    with INFER_LOCK:
        p = m.create_voice_clone_prompt(
            ref_audio=wavf,
            ref_text=(meta.get("ref_text") or "").strip() or None,
            x_vector_only_mode=bool(meta.get("x_vector_only_mode", False)),
        )
    PROMPT_CACHE[name] = p
    print(f"[api] 音色「{name}」提取完成")
    return p


def _synthesize(prompt, text, language, kw):
    m = ensure_model()
    t0 = time.time()
    with INFER_LOCK:
        wavs, sr = m.generate_voice_clone(
            text=text,
            language=language,
            voice_clone_prompt=prompt,
            non_streaming_mode=True,
            **kw,
        )
    wav = np.asarray(wavs[0], dtype=np.float32)
    return wav, sr, time.time() - t0


def encode_audio(wav, sr, response_format="mp3"):
    """按 OpenAI response_format 编码音频字节（mp3/aac/opus 用 ffmpeg，wav/flac/ogg 用 soundfile）。"""
    fmt = (response_format or "mp3").lower()
    if fmt in ("wav", "flac", "ogg"):
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="WAV" if fmt == "wav" else ("FLAC" if fmt == "flac" else "OGG"))
        ctype = {"wav": "audio/wav", "flac": "audio/flac", "ogg": "audio/ogg"}[fmt]
        return buf.getvalue(), ctype
    ffmpeg_fmt = {"mp3": "mp3", "aac": "adts", "opus": "opus", "pcm": "s16le"}.get(fmt, "mp3")
    wav16 = (np.asarray(wav, dtype=np.float32) * 32767).astype(np.int16)
    p = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(sr), "-ac", "1",
         "-i", "pipe:0", "-f", ffmpeg_fmt, "-bitexact", "pipe:1"],
        input=wav16.tobytes(), capture_output=True,
    )
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError(f"ffmpeg 编码 {fmt} 失败: {p.stderr.decode(errors='ignore')}")
    ctype = {"mp3": "audio/mpeg", "aac": "audio/aac", "opus": "audio/ogg", "pcm": "application/octet-stream"}.get(fmt, "audio/mpeg")
    return p.stdout, ctype


def to_wav_response(wav, sr, filename="tts.wav"):
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    return Response(
        content=buf.getvalue(),
        media_type="audio/wav",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


_SENT_RE = re.compile(r"[^。！？；!?;.…]+[。！？；!?;.…]*")


def _split_sentences(text, min_chars=12):
    """把长文本切成适合逐段合成的句子（保留结尾标点，过短片段并入前句）。"""
    sents = []
    for part in _SENT_RE.findall(text or ""):
        part = part.strip()
        if not part:
            continue
        if sents and (len(sents[-1]) < min_chars or len(part) < min_chars):
            sents[-1] += part
        else:
            sents.append(part)
    return sents or ([text.strip()] if (text or "").strip() else [])


def _pcm_bytes(wav):
    wav = np.asarray(wav, dtype=np.float32)
    return (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _apply_speed(wav, sr, speed):
    speed = float(speed) or 1.0
    if 0.25 <= speed <= 4.0 and abs(speed - 1.0) > 0.01:
        return librosa.resample(wav, orig_sr=sr, target_sr=int(sr * speed))
    return wav


def _encode_chunk(wav, sr, fmt):
    if fmt in ("mp3", "aac", "opus"):
        data, _ = encode_audio(wav, sr, fmt)
        return data
    return _pcm_bytes(wav)


def _stream_response(prompt, text, language, kw, fmt="pcm", speed=1.0, tag="stream"):
    """伪流式：先同步合成第一句以确定采样率并尽早返回响应头，
    其余句子在生成器中逐句合成、边合成边推送。"""
    sents = _split_sentences(text)
    if not sents:
        raise HTTPException(status_code=400, detail="文本切分后无可合成内容")
    first_wav, sr, _ = _synthesize(prompt, sents[0], language, kw)

    def gen():
        wav = _apply_speed(first_wav, sr, speed)
        print(f"[api] {tag} 流式 1/{len(sents)}：{sents[0][:20]}")
        yield _encode_chunk(wav, sr, fmt)
        for i, sent in enumerate(sents[1:], 2):
            w, s, elapsed = _synthesize(prompt, sent, language, kw)
            w = _apply_speed(w, s, speed)
            print(f"[api] {tag} 流式 {i}/{len(sents)} ({len(w)/s:.2f}s, 耗时 {elapsed:.2f}s)：{sent[:20]}")
            yield _encode_chunk(w, s, fmt)

    if fmt == "pcm":
        media_type = "application/octet-stream"
        headers = {"X-Sample-Rate": str(sr), "X-Sample-Format": "s16le", "X-Channels": "1"}
    else:
        media_type = {"mp3": "audio/mpeg", "aac": "audio/aac", "opus": "audio/ogg"}[fmt]
        headers = {}
    headers["Cache-Control"] = "no-store"
    headers["X-Stream"] = f"sentence-chunked; total={len(sents)}"
    return StreamingResponse(gen(), media_type=media_type, headers=headers)


@asynccontextmanager
async def lifespan(app):
    global fixed_voice
    fixed_voice = load_fixed_voice()
    if fixed_voice and fixed_voice.get("ref"):
        print(f"[api] 发现固定音色「{fixed_voice.get('name', 'unnamed')}」，启动时提取…")
        try:
            ensure_clone_prompt()
        except Exception:
            traceback.print_exc()
    yield


app = FastAPI(title="VoiceForge-Qwen3TTS 克隆复用 API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/status")
def status():
    return {
        "model_loaded": model is not None,
        "device": DEVICE,
        "dtype": str(DTYPE).replace("torch.", ""),
        "attn": ATTN,
        "fixed_voice": fixed_voice,
        "prompt_ready": clone_prompt is not None,
    }


@app.post("/api/voice-clone")
def voice_clone(req: CloneReq):
    """用固定音色合成语音，返回 WAV 音频字节；stream=true 时逐句推送 PCM 裸流。"""
    try:
        if not req.text.strip():
            raise HTTPException(status_code=400, detail="text 不能为空")
        prompt = ensure_clone_prompt()
        if prompt is None:
            raise HTTPException(status_code=400, detail="尚未固定音色：请先用界面「保存并导出音色」，或用 POST /api/fix-voice 上传参考音频")
        kw = req.sample.merged() if req.sample else SAMPLING_DEFAULTS
        if req.stream and STREAM_ENABLED:
            return _stream_response(prompt, req.text, req.language, kw, fmt="pcm", tag="clone")
        wav, sr, elapsed = _synthesize(prompt, req.text, req.language, kw)
        print(f"[api] clone 生成 {len(wav)/sr:.2f}s 音频，耗时 {elapsed:.2f}s")
        fname = time.strftime("clone_%Y%m%d_%H%M%S.wav")
        sf.write(os.path.join(OUTPUT_DIR, fname), wav, sr)
        return to_wav_response(wav, sr, filename=fname)
    except HTTPException:
        raise
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="克隆合成失败")


@app.post("/api/voice-design")
def voice_design(req: DesignReq):
    """按音色描述生成（需要加载 VoiceDesign 模型，与省显存目标冲突，未启用）。"""
    raise HTTPException(
        status_code=501,
        detail="voice-design 端点需加载 VoiceDesign 模型，与省显存目标冲突，未启用。请在 Gradio 界面使用",
    )


@app.post("/api/fix-voice")
async def fix_voice(
    file: UploadFile = File(...),
    ref_text: str = Form(""),
    x_vector_only_mode: bool = Form(False),
    name: str = Form("myvoice"),
):
    """上传参考音频并固定音色（等价于界面的「提取并固定音色」+「保存并导出」）。"""
    global clone_prompt, fixed_voice
    try:
        data = await file.read()
        name = safe_name(name)
        saved = os.path.join(VOICE_DIR, f"{name}.wav")
        with open(saved, "wb") as f:
            f.write(data)
        ref_text = (ref_text or "").strip()
        m = ensure_model()
        t0 = time.time()
        with INFER_LOCK:
            cp = m.create_voice_clone_prompt(
                ref_audio=saved,
                ref_text=ref_text or None,
                x_vector_only_mode=bool(x_vector_only_mode),
            )
        fixed_voice = {
            "name": name,
            "ref": saved,
            "ref_text": ref_text or None,
            "x_vector_only_mode": bool(x_vector_only_mode),
        }
        save_fixed_voice(fixed_voice)
        with open(os.path.join(VOICE_DIR, f"{name}.meta.json"), "w", encoding="utf-8") as f:
            json.dump({"ref_text": fixed_voice["ref_text"], "x_vector_only_mode": fixed_voice["x_vector_only_mode"]}, f, ensure_ascii=False, indent=2)
        PROMPT_CACHE[name] = cp
        clone_prompt = cp
        return {"ok": True, "fixed_voice": fixed_voice, "extract_seconds": round(time.time() - t0, 2)}
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="固定音色失败")


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": "Qwen3-TTS", "object": "model", "owned_by": "local"}]}


@app.post("/v1/audio/speech")
async def openai_speech(req: OpenAISpeechReq):
    """OpenAI 兼容 TTS 端点。voice 参数选音色，默认回退固定音色；stream=true 时逐句推送。"""
    try:
        text = (req.input or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="input 不能为空")
        prompt = get_voice_prompt(req.voice)
        if prompt is None:
            raise HTTPException(status_code=400, detail="尚未固定音色：请用界面「保存并导出音色」或 POST /api/fix-voice")
        fmt = (req.response_format or "mp3").lower()
        if req.stream and STREAM_ENABLED:
            if fmt not in ("pcm", "mp3", "aac", "opus"):
                raise HTTPException(status_code=400, detail=f"response_format={fmt} 不支持流式，请用 pcm 或 mp3/aac/opus")
            return _stream_response(prompt, text, "Auto", SAMPLING_DEFAULTS, fmt=fmt, speed=req.speed, tag="speech")
        wav, sr, elapsed = _synthesize(prompt, text, "Auto", SAMPLING_DEFAULTS)
        speed = float(req.speed) or 1.0
        if 0.25 <= speed <= 4.0 and abs(speed - 1.0) > 0.01:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=int(sr * speed))
        data, ctype = encode_audio(wav, sr, req.response_format)
        print(f"[api] /v1/audio/speech 生成 {len(wav)/sr:.2f}s 音频，耗时 {elapsed:.2f}s（voice={req.voice}）")
        fname = time.strftime(f"speech_%Y%m%d_%H%M%S.{req.response_format or 'mp3'}")
        with open(os.path.join(OUTPUT_DIR, fname), "wb") as f:
            f.write(data)
        return Response(content=data, media_type=ctype, headers={"Content-Disposition": f"inline; filename={fname}"})
    except HTTPException:
        raise
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="语音合成失败")


if __name__ == "__main__":
    print(f"[api] 服务启动：http://127.0.0.1:{PORT}/  fixed_voice={'已配置「' + (fixed_voice.get('name', '') if fixed_voice else '') + '」' if fixed_voice else '未配置(先用界面保存音色或 /api/fix-voice)'}")
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")