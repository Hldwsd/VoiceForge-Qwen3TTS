# -*- coding: utf-8 -*-
"""Qwen3-TTS「一键生成音色并使用」公共配置与工具函数（Web 界面与 API 服务共用）。"""
import json
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 本地模型目录（体积大，不入库；使用前请按 README 从 HuggingFace 下载）
MODEL_DIRS = {
    "design": os.path.join(BASE_DIR, "model-voiceDesign"),  # Qwen3-TTS-12Hz-1.7B-VoiceDesign
    "clone": os.path.join(BASE_DIR, "model-base"),          # Qwen3-TTS-12Hz-0.6B-Base
}

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")    # 合成音频输出
VOICE_DIR = os.path.join(BASE_DIR, "voices")      # 保存/导出的固定音色（参考音频）
FIXED_VOICE_JSON = os.path.join(BASE_DIR, "fixed_voice.json")  # 当前"固化"音色配置

for _dir in (OUTPUT_DIR, VOICE_DIR):
    os.makedirs(_dir, exist_ok=True)


def safe_name(name):
    """把用户输入的音色名清洗成安全文件名，防止路径穿越与非法字符。"""
    name = re.sub(r"[\\/:*?\"<>|\r\n\t ]+", "_", (name or "myvoice").strip())
    return (name or "myvoice")[:64]


def normalize_ref(ref):
    """将配置里的参考音频路径解析为绝对路径（兼容相对路径与历史绝对路径）。"""
    if not ref:
        return None
    if os.path.isabs(ref):
        return ref if os.path.exists(ref) else None
    return os.path.abspath(os.path.join(BASE_DIR, ref))


def load_fixed_voice():
    """读取 fixed_voice.json 并对 ref 做路径归一化，文件缺失/损坏时返回 None。"""
    if not os.path.exists(FIXED_VOICE_JSON):
        return None
    try:
        with open(FIXED_VOICE_JSON, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        ref = normalize_ref(cfg.get("ref")) or os.path.join(VOICE_DIR, f"{cfg.get('name', 'myvoice')}.wav")
        cfg["ref"] = ref if os.path.exists(ref) else None
        cfg["ref_text"] = (cfg.get("ref_text") or "").strip() or None
        cfg["x_vector_only_mode"] = bool(cfg.get("x_vector_only_mode", False))
        return cfg
    except (OSError, ValueError):
        return None


def save_fixed_voice(cfg):
    """写回 fixed_voice.json，ref 统一存相对路径以便跨机器迁移。"""
    cfg = dict(cfg)
    rel_ref = cfg.get("ref") or ""
    if os.path.isabs(rel_ref) and rel_ref:
        try:
            rel_ref = os.path.relpath(rel_ref, BASE_DIR)
        except ValueError:  # 跨盘符无法计算相对路径时保留原值
            pass
    cfg["ref"] = rel_ref.replace("\\", "/")
    with open(FIXED_VOICE_JSON, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)