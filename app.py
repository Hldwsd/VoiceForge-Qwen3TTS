# -*- coding: utf-8 -*-
"""VoiceForge-Qwen3TTS — 一键生成音色并使用 · Web 界面（Gradio，中英文可切换）。

- VoiceDesign：按文字描述生成任意音色 + 合成语音
- 声音克隆复用：提取/固定参考音频音色后反复复用，并可保存导出供 API 调用
- 右上角「中文 / English」按钮一键切换界面语言；各参数带 ⓘ 提示（作用与警告）
"""
import json
import os
import shutil
import time
import traceback

import gradio as gr
import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from common import BASE_DIR, MODEL_DIRS, OUTPUT_DIR, VOICE_DIR, save_fixed_voice, safe_name
from i18n import PRESETS, UI, find_preset_id, preset_desc, preset_name

LOGO_PATH = os.path.join(BASE_DIR, "assets", "logo.png")

LANGUAGES = [
    "Auto", "Chinese", "English", "Japanese", "Korean",
    "German", "French", "Russian", "Portuguese", "Spanish", "Italian",
]

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

# 全局状态：当前加载的模型 / 固化的说话人 prompt
model = None
model_which = None
clone_prompt = None
load_info = ""


def _as_path(x):
    """兼容 Gradio 的各种输入类型：原始路径字符串或带 .name/.path 属性的文件对象。"""
    if isinstance(x, str):
        return x
    for attr in ("path", "name", "file_path"):
        if hasattr(x, attr) and getattr(x, attr):
            return getattr(x, attr)
    return None


def _check_model_files(which):
    d = MODEL_DIRS[which]
    return os.path.isdir(os.path.join(d, "speech_tokenizer")) and os.path.exists(os.path.join(d, "config.json"))


def ensure_model(which, device, dtype_name, attn_impl, lang="zh", force=False, progress=gr.Progress()):
    global model, model_which, load_info
    t = UI[lang]
    if model is not None and model_which == which and not force:
        return t["model_loaded"].format(info=load_info)
    if model is not None:
        model = None
        torch.cuda.empty_cache()
    if not _check_model_files(which):
        raise gr.Error(t["err_model_incomplete"].format(path=MODEL_DIRS[which]))
    dtype = DTYPE_MAP[dtype_name]
    if device == "cpu" and dtype in (torch.bfloat16, torch.float16):
        dtype = torch.float32
        dtype_name = "float32 (CPU 自动降级 / CPU downgrade)"
    progress(0.1, desc=t["model_loading"])
    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(
        MODEL_DIRS[which],
        device_map=device,
        dtype=dtype,
        attn_implementation=attn_impl,
    )
    model_which = which
    load_info = f"model={MODEL_DIRS[which]}, device={device}, dtype={dtype_name}, attn={attn_impl}, 耗时 {time.time() - t0:.1f}s"
    return t["model_loaded_ok"].format(info=load_info)


def _save_wav(wav, sr):
    fname = time.strftime("output_%Y%m%d_%H%M%S.wav")
    fpath = os.path.join(OUTPUT_DIR, fname)
    sf.write(fpath, wav, sr)
    return fpath


def _sampling_kwargs(do_sample, temperature, top_p, top_k, repetition_penalty,
                     subtalker_dosample, subtalker_temperature, subtalker_top_p,
                     subtalker_top_k, max_new_tokens, non_streaming):
    """把采样参数统一转换类型后组装成 generate_* 的关键字参数。"""
    return dict(
        non_streaming_mode=bool(non_streaming),
        do_sample=bool(do_sample),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        repetition_penalty=float(repetition_penalty),
        subtalker_dosample=bool(subtalker_dosample),
        subtalker_temperature=float(subtalker_temperature),
        subtalker_top_p=float(subtalker_top_p),
        subtalker_top_k=int(subtalker_top_k),
        max_new_tokens=int(max_new_tokens),
    )


def _build_log(lang, tag, elapsed, wav, sr, fpath, status):
    dur = len(wav) / sr
    return UI[lang]["log_ok"].format(tag=tag, elapsed=elapsed, dur=dur, sr=sr, path=fpath, status=status)


def generate_design(
    text, language, preset, instruct,
    do_sample, temperature, top_p, top_k, repetition_penalty, max_new_tokens,
    subtalker_dosample, subtalker_temperature, subtalker_top_p, subtalker_top_k,
    non_streaming,
    device, dtype_name, attn_impl,
    lang="zh",
    progress=gr.Progress(),
):
    global model, clone_prompt
    t = UI[lang]
    try:
        if not text.strip():
            raise gr.Error(t["err_empty_text"])
        status = ensure_model("design", device, dtype_name, attn_impl, lang=lang, progress=progress)
        progress(0.3, desc=t["generating"])
        t0 = time.time()
        wavs, sr = model.generate_voice_design(
            text=text,
            language=language,
            instruct=instruct.strip(),
            **_sampling_kwargs(
                do_sample, temperature, top_p, top_k, repetition_penalty,
                subtalker_dosample, subtalker_temperature, subtalker_top_p,
                subtalker_top_k, max_new_tokens, non_streaming,
            ),
        )
        wav = np.asarray(wavs[0], dtype=np.float32)
        fpath = _save_wav(wav, sr)
        clone_prompt = None
        return (sr, wav), _build_log(lang, "VoiceDesign", time.time() - t0, wav, sr, fpath, status)
    except gr.Error:
        raise
    except Exception:
        return None, t["log_fail_generate"].format(tb=traceback.format_exc())


def extract_clone_prompt(ref_audio, ref_text, xvec_only, device, dtype_name, attn_impl, lang="zh", progress=gr.Progress()):
    global clone_prompt, model
    t = UI[lang]
    try:
        path = _as_path(ref_audio)
        if not path:
            raise gr.Error(t["err_no_ref"])
        status = ensure_model("clone", device, dtype_name, attn_impl, lang=lang, progress=progress)
        xvec = bool(xvec_only)
        if not xvec and not (ref_text or "").strip():
            raise gr.Error(t["err_no_reftext"])
        progress(0.5, desc=t["extracting"])
        t0 = time.time()
        clone_prompt = model.create_voice_clone_prompt(
            ref_audio=path,
            ref_text=ref_text.strip() if ref_text else None,
            x_vector_only_mode=xvec,
        )
        return t["extract_ok"].format(sec=time.time() - t0, status=status)
    except gr.Error:
        raise
    except Exception:
        return t["log_fail_extract"].format(tb=traceback.format_exc())


def generate_clone(
    text, language, ref_audio, ref_text, xvec_only,
    do_sample, temperature, top_p, top_k, repetition_penalty, max_new_tokens,
    subtalker_dosample, subtalker_temperature, subtalker_top_p, subtalker_top_k,
    non_streaming,
    device, dtype_name, attn_impl,
    lang="zh",
    progress=gr.Progress(),
):
    global model, clone_prompt
    t = UI[lang]
    try:
        if not text.strip():
            raise gr.Error(t["err_empty_text"])
        status = ensure_model("clone", device, dtype_name, attn_impl, lang=lang, progress=progress)
        if clone_prompt is None:
            path = _as_path(ref_audio)
            if not path:
                raise gr.Error(t["err_no_prompt"])
            xvec = bool(xvec_only)
            if not xvec and not (ref_text or "").strip():
                raise gr.Error(t["err_no_reftext"])
            progress(0.4, desc=t["extracting2"])
            clone_prompt = model.create_voice_clone_prompt(
                ref_audio=path,
                ref_text=ref_text.strip() if ref_text else None,
                x_vector_only_mode=xvec,
            )
        progress(0.5, desc=t["generating_fixed"])
        t0 = time.time()
        wavs, sr = model.generate_voice_clone(
            text=text,
            language=language,
            voice_clone_prompt=clone_prompt,
            **_sampling_kwargs(
                do_sample, temperature, top_p, top_k, repetition_penalty,
                subtalker_dosample, subtalker_temperature, subtalker_top_p,
                subtalker_top_k, max_new_tokens, non_streaming,
            ),
        )
        wav = np.asarray(wavs[0], dtype=np.float32)
        fpath = _save_wav(wav, sr)
        return (sr, wav), _build_log(lang, "VoiceClone", time.time() - t0, wav, sr, fpath, status)
    except gr.Error:
        raise
    except Exception:
        return None, t["log_fail_generate"].format(tb=traceback.format_exc())


def apply_preset(preset, lang="zh"):
    pid = find_preset_id(preset)
    return preset_desc(lang, pid) if pid else ""


def list_outputs():
    files = sorted(os.listdir(OUTPUT_DIR), reverse=True)
    return [f for f in files if f.lower().endswith((".wav", ".mp3", ".flac"))]


def pick_output(fname):
    return os.path.join(OUTPUT_DIR, fname) if fname else None


def save_voice_action(ref_audio, ref_text, xvec_only, name, lang="zh"):
    """UI 回调：复制参考音频到 voices/ 并写入 fixed_voice.json（调用 common.save_fixed_voice）。"""
    path = _as_path(ref_audio)
    if not path:
        raise gr.Error(UI[lang]["err_no_audio_save"])
    safe = safe_name(name)
    ext = os.path.splitext(path)[1].lower() or ".wav"
    dst = os.path.join(VOICE_DIR, f"{safe}{ext}")
    shutil.copyfile(path, dst)
    cfg = {
        "name": safe,
        "ref": dst,
        "ref_text": (ref_text or "").strip() or None,
        "x_vector_only_mode": bool(xvec_only),
    }
    save_fixed_voice(cfg)
    with open(os.path.join(VOICE_DIR, f"{safe}.meta.json"), "w", encoding="utf-8") as f:
        json.dump({"ref_text": cfg["ref_text"], "x_vector_only_mode": cfg["x_vector_only_mode"]}, f, ensure_ascii=False, indent=2)
    return UI[lang]["save_ok"].format(dst=dst)


UI_SETTINGS_PATH = os.path.join(BASE_DIR, "ui_settings.json")


def _load_ui_settings():
    try:
        with open(UI_SETTINGS_PATH, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _save_ui_settings(d):
    try:
        with open(UI_SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def persist(lang, text, language, preset, instruct,
            device, dtype_sel, attn,
            clone_text, clone_language, outputs_drop, ref_audio, ref_text,
            xvec_only, voice_name,
            do_sample, non_streaming, max_new_tokens, temperature, top_p, top_k,
            repetition_penalty, subtalker_dosample, subtalker_temperature,
            subtalker_top_p, subtalker_top_k):
    """任一受控组件变化时把全部 UI 设定写入 ui_settings.json，供下次启动恢复。"""
    _save_ui_settings({
        "lang": lang if lang in ("zh", "en") else "zh",
        "text": text or "",
        "language": language if language in LANGUAGES else "Chinese",
        "preset_id": find_preset_id(preset),
        "instruct": instruct or "",
        "device": device, "dtype": dtype_sel, "attn": attn,
        "clone_text": clone_text or "",
        "clone_language": clone_language if clone_language in LANGUAGES else "Chinese",
        "outputs_drop": outputs_drop or "",
        "ref_audio": ref_audio if isinstance(ref_audio, str) else "",
        "ref_text": ref_text or "",
        "xvec_only": bool(xvec_only),
        "voice_name": voice_name or "",
        "do_sample": bool(do_sample),
        "non_streaming": bool(non_streaming),
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
        "subtalker_dosample": bool(subtalker_dosample),
        "subtalker_temperature": subtalker_temperature,
        "subtalker_top_p": subtalker_top_p,
        "subtalker_top_k": subtalker_top_k,
    })
    return gr.update()


css = """
:root { --brand: #4f46e5; --brand-2: #7c3aed; }

body, .gradio-container { background: #f3f4fb !important; }
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; padding: 8px 12px !important; }

/* 横幅标题卡 */
.app-banner {
  background: linear-gradient(135deg, var(--brand), var(--brand-2) 55%, #a855f7);
  border-radius: 12px;
  padding: 8px 14px;
  box-shadow: 0 8px 20px rgba(79, 70, 229, 0.28);
  color: #fff;
}
.app-banner h1 { margin: 0 0 4px; font-size: 18px; font-weight: 700; letter-spacing: 0.5px; color: #fff !important; }
.app-banner p { margin: 0 0 1px; color: rgba(255,255,255,0.92); font-size: 12px; }
.app-banner .sub { color: rgba(255,255,255,0.68); font-size: 11px; }

/* 顶栏行：横幅可收缩，右上角固定不缩 */
#top-row { align-items: stretch !important; gap: 8px !important; }
#banner-html {
  padding: 0 !important; margin: 0 !important;
  flex: 1 1 0 !important; min-width: 0 !important;
  overflow: hidden !important;
}
#banner-html .app-banner {
  width: 100%; box-sizing: border-box; height: 100%;
  overflow: hidden;
}
/* 横幅标题缩短，文字允许换行 */
.app-banner h1 { font-size: 16px !important; white-space: normal !important; }
.app-banner p { white-space: normal !important; }
.app-banner .sub { white-space: normal !important; }

/* 右上角：固定宽度列，logo 与按钮纵排，右缘对齐内容区 */
#top-right {
  flex-grow: 0 !important;
  flex-shrink: 0 !important;
  width: 80px !important;
  min-width: 80px !important;
  max-width: 80px !important;
  padding: 0 !important;
  gap: 4px !important;
}
#lang-btn {
  width: 100% !important;
  font-size: 10px !important;
  padding: 2px 0 !important;
  text-align: center;
}

/* Logo：gr.Image container=False，覆盖裁剪与溢出 */
#app-logo { line-height: 0 !important; overflow: visible !important; }
#app-logo .image-container { overflow: visible !important; width: 64px !important; height: 64px !important; }
#app-logo .gr-image { overflow: visible !important; }
#app-logo img { border-radius: 10px; box-shadow: 0 4px 12px rgba(79,70,229,0.3); width: 64px !important; height: 64px !important; }

/* 语言切换按钮（渐变描边胶囊，不扁平） */
#lang-btn {
  border-radius: 999px !important;
  border: 1px solid rgba(79, 70, 229, 0.5) !important;
  background: linear-gradient(135deg, #fff, #eef2ff) !important;
  color: var(--brand) !important;
  font-weight: 700;
  box-shadow: 0 3px 10px rgba(79, 70, 229, 0.3);
  white-space: nowrap;
  transition: transform .12s, box-shadow .12s;
}
#lang-btn:hover {
  background: linear-gradient(135deg, var(--brand), var(--brand-2)) !important;
  color: #fff !important;
  box-shadow: 0 5px 14px rgba(79, 70, 229, 0.4);
}

/* 面板卡：所有面板统一白底 */
#in-panel1, #out-panel1, #in-panel2, #out-panel2, #audio-panel, #status-panel {
  background: #fff;
  border: 1px solid #e6e8f0;
  border-radius: 10px;
  padding: 10px 12px;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
}
/* Tab2 右栏：语言区推到底部 */
#out-panel2 {
  display: flex;
  flex-direction: column;
}
/* Tab2 按钮垂直对齐：直接控制按钮自身 margin */
#btn-refresh { margin-top: 65px !important; }
#btn-extract { margin-top: 8px !important; }
#btn-save { margin-top: 65px !important; }


/* 常驻设置区（原折叠区改为固定面板）：白底圆角卡片 */
#acc-load, #acc-sample {
  border: 1px solid #e6e8f0 !important;
  border-radius: 8px !important;
  background: #fafbff;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
  padding: 8px 10px !important;
}
#acc-load { margin: 0 0 4px !important; }
#acc-load > div[data-testid="markdown"], #acc-sample > div[data-testid="markdown"] {
  background: transparent !important;
  border-left: none !important;
  border-radius: 0 !important;
  padding: 0 !important;
  margin: 0 0 4px !important;
}
#acc-load h4, #acc-sample h4 {
  font-size: 13px !important;
  font-weight: 700 !important;
  color: #334155 !important;
}
#btn-refresh { width: 100% !important; }

/* 日志区（浅色卡片内等宽字体） */
#log-box textarea {
  font-family: Consolas, Menlo, monospace;
  font-size: 11px !important;
  color: #1e293b !important;
}

/* 主生成按钮 */
#btn-design, #btn-clone {
  background: linear-gradient(135deg, var(--brand), var(--brand-2)) !important;
  border: none !important;
  color: #fff !important;
  font-weight: 600;
  font-size: 13px !important;
  padding: 10px 20px !important;
  box-shadow: 0 4px 12px rgba(79, 70, 229, 0.35);
  min-height: 42px;
}
#btn-design:hover, #btn-clone:hover { filter: brightness(1.08); }

/* 副按钮（渐变描边，加高） */
#btn-load, #btn-extract, #btn-save, #btn-refresh {
  border-radius: 8px !important;
  border: 1px solid rgba(79, 70, 229, 0.4) !important;
  background: linear-gradient(135deg, #eef2ff, #e0e7ff) !important;
  color: var(--brand) !important;
  font-weight: 600;
  font-size: 11px !important;
  padding: 8px 12px !important;
  min-height: 36px;
  box-shadow: 0 2px 6px rgba(79, 70, 229, 0.18);
}
#btn-load:hover, #btn-extract:hover, #btn-save:hover, #btn-refresh:hover {
  background: linear-gradient(135deg, var(--brand), var(--brand-2)) !important;
  color: #fff !important;
}

/* Tabs 卡片化 */
.tabs {
  background: #fff;
  border: 1px solid #e6e8f0;
  border-radius: 10px;
  overflow: hidden;
}
/* Tab1 右栏：按钮推到底部 */
#out-panel1 { display: flex !important; flex-direction: column !important; }
#btn-design { margin-top: auto !important; }
#clone-language, #btn-clone { margin-top: auto !important; }
/* 底部行：禁止换行 + 等高拉伸 */
#bottom-row {
  flex-wrap: nowrap !important;
  align-items: stretch !important;
}
/* 底部两栏：强制等宽 */
#audio-panel, #status-panel {
  flex: 1 1 0% !important;
  min-width: 0 !important;
  max-width: 50% !important;
}
/* 语言/音色预设行底部对齐 */
#lang-preset-row { align-items: flex-end !important; }
#lang-preset-row > .form { padding: 0 !important; margin: 0 !important; border: none !important; background: transparent !important; box-shadow: none !important; }
/* Tab 页签（用 border-bottom 做指示条，不引入定位偏差）*/
button[role="tab"] {
  font-size: 14px !important;
  font-weight: 600 !important;
  padding: 0 20px !important;
  box-sizing: border-box !important;
  border-bottom: 3px solid transparent !important;
  transition: color .15s, border-color .15s;
}
button[role="tab"]:hover:not(.selected) { color: var(--brand) !important; }
button[role="tab"].selected {
  color: var(--brand) !important;
  border-bottom-color: var(--brand) !important;
}

/* ===== 紧凑间距（Gradio 6 真实类名：.row / .column / .block）===== */
.row { gap: 10px !important; }
.column { gap: 6px !important; }
.block {
  margin-top: 4px !important;
  margin-bottom: 4px !important;
  border: none !important;
  box-shadow: none !important;
}
/* 组件包裹盒 .form（svelte-d5xbca）：去上下灰色边框与灰底 */
.form {
  border: none !important;
  box-shadow: none !important;
  background: transparent !important;
}

/* ===== 统一标签与说明字号（中英文切换视觉一致的关键）===== */
.checkbox-container span { font-size: 12.5px !important; font-weight: 500; }
span[data-testid="block-info"] {
  font-size: 12.5px !important;
  font-weight: 600 !important;
  line-height: 1.3 !important;
}
.info-text {
  font-size: 11px !important;
  color: #94a3b8 !important;
  line-height: 1.35 !important;
  margin-top: 2px !important;
}

/* 输入控件文字统一字号 */
input[type="text"], input[type="number"], textarea { font-size: 12.5px !important; }

/* Markdown 提示卡（用 data-testid 精确命中，不碰横幅的 prose）*/
div[data-testid="markdown"] {
  font-size: 11.5px !important;
  line-height: 1.5 !important;
  color: #475569 !important;
  background: #f8fafc;
  border-left: 3px solid var(--brand);
  border-radius: 6px;
  padding: 5px 9px !important;
}
div[data-testid="markdown"] p, div[data-testid="markdown"] ul, div[data-testid="markdown"] ol { margin: 2px 0 !important; }
div[data-testid="markdown"] h3, div[data-testid="markdown"] h4 { font-size: 12px !important; margin: 2px 0 !important; }

footer { display: none !important; }
"""

with gr.Blocks(title="VoiceForge — Qwen3-TTS 语音控制台") as demo:
    settings = _load_ui_settings()
    lang0 = settings.get("lang") if settings.get("lang") in ("zh", "en") else "zh"
    t = UI[lang0]

    def _sv(key, default):
        v = settings.get(key)
        return default if v is None else v

    with gr.Row(elem_id="top-row"):
        banner_html = gr.HTML(t["header"], scale=4, elem_id="banner-html")
        with gr.Column(scale=0, min_width=0, elem_id="top-right"):
            logo_img = gr.Image(
                value=LOGO_PATH, show_label=False, container=False, interactive=False,
                height=64, width=64, min_width=0, scale=0, buttons=[],
                elem_id="app-logo",
            )
            lang_btn = gr.Button(t["lang_btn"], scale=0, size="sm", elem_id="lang-btn")
    lang_state = gr.State(lang0)

    with gr.Tabs():
        with gr.Tab(t["tab1"]) as tab1:
            with gr.Row(elem_id="tab1-row"):
                with gr.Column(scale=3, elem_id="in-panel1") as in_panel1:
                    text = gr.Textbox(
                        label=t["text_label"], info=t["text_info"], lines=3,
                        value=_sv("text", t["text_default"]),
                    )
                    with gr.Row(elem_id="lang-preset-row"):
                        language = gr.Dropdown(
                            label=t["language_label"],
                            choices=LANGUAGES,
                            value=settings.get("language") if settings.get("language") in LANGUAGES else "Chinese",
                            scale=1,
                            allow_custom_value=False, filterable=False,
                        )
                        preset = gr.Dropdown(
                            label=t["preset_label"],
                            choices=[preset_name(lang0, p["id"]) for p in PRESETS],
                            value=preset_name(lang0, settings["preset_id"]) if settings.get("preset_id") else preset_name(lang0, "custom"),
                            scale=2,
                            allow_custom_value=False, filterable=False,
                        )
                    instruct = gr.Textbox(
                        label=t["instruct_label"], info=t["instruct_info"], lines=3,
                        value=_sv("instruct", ""),
                        placeholder=t["instruct_placeholder"],
                    )
                    md_example = gr.Markdown(t["md_example"])
                    md_howto1 = gr.Markdown(t["md_howto1"])
                with gr.Column(scale=1, elem_id="out-panel1") as out_panel1:
                    load_btn = gr.Button(t["load_btn"], elem_id="btn-load")
                    with gr.Column(elem_id="acc-load"):
                        acc_load_title = gr.Markdown(t["acc_load"])
                        device = gr.Dropdown(
                            label=t["device_label"], info=t["device_info"],
                            choices=["cuda:0", "cpu"],
                            value=settings.get("device") if settings.get("device") in ("cuda:0", "cpu") else "cuda:0",
                            allow_custom_value=False, filterable=False,
                        )
                        with gr.Row():
                            dtype_sel = gr.Dropdown(
                                label=t["dtype_label"], info=t["dtype_info"],
                                choices=list(DTYPE_MAP.keys()),
                                value=settings.get("dtype") if settings.get("dtype") in DTYPE_MAP else "bfloat16",
                                scale=1,
                                allow_custom_value=False, filterable=False,
                            )
                            attn = gr.Dropdown(
                                label=t["attn_label"], info=t["attn_info"],
                                choices=["sdpa", "flash_attention_2", "eager"],
                                value=settings.get("attn") if settings.get("attn") in ("sdpa", "flash_attention_2", "eager") else "sdpa",
                                scale=1,
                                allow_custom_value=False, filterable=False,
                            )
                    design_btn = gr.Button(t["design_btn"], variant="primary", elem_id="btn-design")
        with gr.Tab(t["tab2"]) as tab2:
            with gr.Row(elem_id="tab2-row"):
                with gr.Column(scale=3, elem_id="in-panel2") as in_panel2:
                    with gr.Row(elem_id="refresh-row"):
                        outputs_drop = gr.Dropdown(
                            label=t["outputs_drop_label"], info=t["outputs_drop_info"],
                            choices=list_outputs(),
                            value=settings.get("outputs_drop") if settings.get("outputs_drop") in list_outputs() else None,
                            scale=2,
                            allow_custom_value=False, filterable=False,
                        )
                        refresh_btn = gr.Button(t["refresh_btn"], elem_id="btn-refresh", scale=1)
                    ref_audio = gr.Audio(
                        label=t["ref_audio_label"], type="filepath",
                        value=settings.get("ref_audio") if isinstance(settings.get("ref_audio"), str) and os.path.exists(settings["ref_audio"]) else None,
                    )
                    ref_audio_hint = gr.Markdown(t["ref_audio_hint"])
                    ref_text = gr.Textbox(
                        label=t["ref_text_label"], info=t["ref_text_info"], lines=2,
                        value=_sv("ref_text", t["ref_text_default"]), placeholder=t["ref_text_placeholder"],
                    )
                    with gr.Row(elem_id="extract-row"):
                        xvec_only = gr.Checkbox(
                            label=t["xvec_label"], info=t["xvec_info"], value=bool(settings.get("xvec_only", False)), scale=1,
                        )
                        extract_btn = gr.Button(t["extract_btn"], variant="secondary", elem_id="btn-extract", scale=1)
                    md_guide1 = gr.Markdown(t["md_guide"])
                    with gr.Row(elem_id="save-row"):
                        voice_name = gr.Textbox(
                            label=t["voice_name_label"], info=t["voice_name_info"],
                            value=_sv("voice_name", t["voice_name_default"]), scale=2,
                        )
                        save_voice_btn = gr.Button(t["save_voice_btn"], variant="secondary", elem_id="btn-save", scale=1)
                with gr.Column(scale=1, elem_id="out-panel2") as out_panel2:
                    clone_text = gr.Textbox(
                        label=t["clone_text_label"], info=t["clone_text_info"], lines=8,
                        value=_sv("clone_text", t["clone_text_default"]),
                    )
                    clone_language = gr.Dropdown(
                        label=t["clone_language_label"], info=t["clone_language_info"],
                        choices=LANGUAGES, elem_id="clone-language",
                        value=settings.get("clone_language") if settings.get("clone_language") in LANGUAGES else "Chinese",
                        allow_custom_value=False, filterable=False,
                    )
                    clone_btn = gr.Button(t["clone_btn"], variant="primary", elem_id="btn-clone")
                    md_howto2 = gr.Markdown(t["md_howto2"])

    with gr.Row(elem_id="bottom-row"):
        with gr.Column(scale=1, min_width=0, elem_id="audio-panel") as out_panel:
            audio_out = gr.Audio(label=t["audio_label"], type="numpy")
        with gr.Column(scale=1, min_width=0, elem_id="status-panel") as term_panel:
            status = gr.Textbox(label=t["status_label"], lines=6, elem_id="log-box")

    with gr.Column(elem_id="acc-sample"):
        acc_sample_title = gr.Markdown(t["acc_sample"])
        with gr.Row():
            do_sample = gr.Checkbox(label=t["do_sample_label"], info=t["do_sample_info"], value=bool(settings.get("do_sample", True)), scale=1)
            non_streaming = gr.Checkbox(label=t["non_streaming_label"], info=t["non_streaming_info"], value=bool(settings.get("non_streaming", True)), scale=1)
            max_new_tokens = gr.Slider(64, 8192, value=int(_sv("max_new_tokens", 8192)), step=64, label="max_new_tokens", info=t["max_new_tokens_info"], scale=2)
        with gr.Row():
            temperature = gr.Slider(0.1, 2.0, value=float(_sv("temperature", 0.9)), step=0.05, label="temperature", info=t["temperature_info"], scale=1)
            top_p = gr.Slider(0.0, 1.0, value=float(_sv("top_p", 1.0)), step=0.01, label="top_p", info=t["top_p_info"], scale=1)
            top_k = gr.Slider(1, 200, value=int(_sv("top_k", 50)), step=1, label="top_k", info=t["top_k_info"], scale=1)
            repetition_penalty = gr.Slider(0.5, 2.0, value=float(_sv("repetition_penalty", 1.05)), step=0.05, label="repetition_penalty", info=t["repetition_penalty_info"], scale=1)
        with gr.Row():
            subtalker_dosample = gr.Checkbox(label=t["subtalker_dosample_label"], info=t["subtalker_dosample_info"], value=bool(settings.get("subtalker_dosample", True)), scale=1)
            subtalker_temperature = gr.Slider(0.1, 2.0, value=float(_sv("subtalker_temperature", 0.9)), step=0.05, label="subtalker_temperature", info=t["subtalker_temperature_info"], scale=1)
            subtalker_top_p = gr.Slider(0.0, 1.0, value=float(_sv("subtalker_top_p", 1.0)), step=0.01, label="subtalker_top_p", info=t["subtalker_top_p_info"], scale=1)
            subtalker_top_k = gr.Slider(1, 200, value=int(_sv("subtalker_top_k", 50)), step=1, label="subtalker_top_k", info=t["subtalker_top_k_info"], scale=1)

    # (JS injection via gr.HTML doesn't work in Gradio 6 — innerHTML doesn't execute scripts.
    #  All layout fixes are now done purely via CSS in the `css` variable above.)
    gr.HTML("")

    def apply_language(lang, cur_text, cur_instruct, cur_ref_text, cur_voice_name, cur_clone_text, cur_preset):
        """切换界面语言；仅当输入框仍为旧语言默认值时才会替换为对应默认值，否则保留用户内容。"""
        target = "en" if lang == "zh" else "zh"
        t, o = UI[target], UI[lang]
        d = _load_ui_settings()
        d["lang"] = target
        _save_ui_settings(d)

        def keep(cur, key):
            return t[key] if cur == o.get(key) else cur

        pid = find_preset_id(cur_preset)
        preset_val = preset_name(target, pid) if pid else cur_preset
        preset_choices = [preset_name(target, p["id"]) for p in PRESETS]
        return (
            gr.update(value=t["header"]),
            gr.update(value=t["lang_btn"]),
            gr.update(value=t["load_btn"]),
            gr.update(value=t["acc_load"]),
            gr.update(label=t["device_label"], info=t["device_info"]),
            gr.update(label=t["dtype_label"], info=t["dtype_info"]),
            gr.update(label=t["attn_label"], info=t["attn_info"]),
            gr.update(label=t["tab1"]),
            gr.update(label=t["tab2"]),
            gr.update(label=t["text_label"], info=t["text_info"], value=keep(cur_text, "text_default")),
            gr.update(label=t["language_label"]),
            gr.update(label=t["preset_label"], choices=preset_choices, value=preset_val),
            gr.update(label=t["instruct_label"], info=t["instruct_info"], placeholder=t["instruct_placeholder"]),
            gr.update(value=t["design_btn"]),
            gr.update(value=t["md_example"]),
            gr.update(value=t["md_howto1"]),
            gr.update(label=t["outputs_drop_label"], info=t["outputs_drop_info"]),
            gr.update(value=t["refresh_btn"]),
            gr.update(label=t["ref_audio_label"]),
            gr.update(value=t["ref_audio_hint"]),
            gr.update(label=t["ref_text_label"], info=t["ref_text_info"], placeholder=t["ref_text_placeholder"], value=keep(cur_ref_text, "ref_text_default")),
            gr.update(label=t["xvec_label"], info=t["xvec_info"]),
            gr.update(value=t["extract_btn"]),
            gr.update(label=t["voice_name_label"], info=t["voice_name_info"], value=keep(cur_voice_name, "voice_name_default")),
            gr.update(value=t["save_voice_btn"]),
            gr.update(value=t["md_guide"]),
            gr.update(label=t["clone_text_label"], info=t["clone_text_info"], value=keep(cur_clone_text, "clone_text_default")),
            gr.update(label=t["clone_language_label"], info=t["clone_language_info"]),
            gr.update(value=t["clone_btn"]),
            gr.update(value=t["md_howto2"]),
            gr.update(value=t["acc_sample"]),
            gr.update(label=t["do_sample_label"], info=t["do_sample_info"]),
            gr.update(label=t["non_streaming_label"], info=t["non_streaming_info"]),
            gr.update(label="max_new_tokens", info=t["max_new_tokens_info"]),
            gr.update(label="temperature", info=t["temperature_info"]),
            gr.update(label="top_p", info=t["top_p_info"]),
            gr.update(label="top_k", info=t["top_k_info"]),
            gr.update(label="repetition_penalty", info=t["repetition_penalty_info"]),
            gr.update(label=t["subtalker_dosample_label"], info=t["subtalker_dosample_info"]),
            gr.update(label="subtalker_temperature", info=t["subtalker_temperature_info"]),
            gr.update(label="subtalker_top_p", info=t["subtalker_top_p_info"]),
            gr.update(label="subtalker_top_k", info=t["subtalker_top_k_info"]),
            gr.update(label=t["audio_label"]),
            gr.update(label=t["status_label"]),
            gr.update(value=target),
        )

    lang_outputs = [
        banner_html, lang_btn, load_btn, acc_load_title, device, dtype_sel, attn, tab1, tab2,
        text, language, preset, instruct, design_btn, md_example, md_howto1,
        outputs_drop, refresh_btn, ref_audio, ref_audio_hint, ref_text, xvec_only,
        extract_btn, voice_name, save_voice_btn, md_guide1,
        clone_text, clone_language, clone_btn, md_howto2,
        acc_sample_title, do_sample, non_streaming, max_new_tokens, temperature, top_p, top_k,
        repetition_penalty, subtalker_dosample, subtalker_temperature, subtalker_top_p,
        subtalker_top_k, audio_out, status,
    ]

    def _reload_model(d, t, a, lang="zh"):
        return ensure_model(model_which or "design", d, t, a, lang=lang, force=True)

    load_inputs = [device, dtype_sel, attn]
    sample_args = [
        do_sample, temperature, top_p, top_k, repetition_penalty, max_new_tokens,
        subtalker_dosample, subtalker_temperature, subtalker_top_p, subtalker_top_k,
        non_streaming,
    ]
    design_inputs = [text, language, preset, instruct] + sample_args + load_inputs + [lang_state]
    clone_inputs = [clone_text, clone_language, ref_audio, ref_text, xvec_only] + sample_args + load_inputs + [lang_state]
    extract_inputs = [ref_audio, ref_text, xvec_only] + load_inputs + [lang_state]
    save_inputs = [ref_audio, ref_text, xvec_only, voice_name, lang_state]

    lang_btn.click(
        apply_language,
        inputs=[lang_state, text, instruct, ref_text, voice_name, clone_text, preset],
        outputs=lang_outputs + [lang_state],
    )
    load_btn.click(_reload_model, inputs=load_inputs + [lang_state], outputs=[status])
    preset.change(apply_preset, inputs=[preset, lang_state], outputs=[instruct])
    design_btn.click(generate_design, inputs=design_inputs, outputs=[audio_out, status])
    refresh_btn.click(lambda: gr.update(choices=list_outputs()), outputs=[outputs_drop])
    outputs_drop.change(pick_output, inputs=[outputs_drop], outputs=[ref_audio])
    extract_btn.click(extract_clone_prompt, inputs=extract_inputs, outputs=[status])
    save_voice_btn.click(save_voice_action, inputs=save_inputs, outputs=[status])
    clone_btn.click(generate_clone, inputs=clone_inputs, outputs=[audio_out, status])

    persist_fields = [
        lang_state, text, language, preset, instruct,
        device, dtype_sel, attn,
        clone_text, clone_language, outputs_drop, ref_audio, ref_text,
        xvec_only, voice_name,
        do_sample, non_streaming, max_new_tokens, temperature, top_p, top_k,
        repetition_penalty, subtalker_dosample, subtalker_temperature,
        subtalker_top_p, subtalker_top_k,
    ]
    for comp in persist_fields[1:]:
        comp.change(persist, inputs=persist_fields, queue=False)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        inbrowser=True,
        theme=gr.themes.Soft(),
        css=css,
    )