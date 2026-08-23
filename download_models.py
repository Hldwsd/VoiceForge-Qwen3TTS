# -*- coding: utf-8 -*-
"""Download Qwen3-TTS models from ModelScope into model-base / model-voiceDesign.

Files already present (and complete) are skipped automatically by snapshot_download,
so this script is safe to re-run.
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS = [
    ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", os.path.join(BASE_DIR, "model-base")),
    ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", os.path.join(BASE_DIR, "model-voiceDesign")),
]


def main():
    try:
        from modelscope import snapshot_download
    except ImportError:
        print("[ERROR] modelscope is not installed. Run install.bat first.")
        return 1

    ok = True
    for repo_id, dest in MODELS:
        print(f"\n=== Downloading {repo_id} -> {dest} ===")
        try:
            snapshot_download(repo_id, local_dir=dest)
        except Exception as e:
            print(f"[ERROR] Download failed for {repo_id}: {e}")
            ok = False
            continue

        cfg = os.path.join(dest, "config.json")
        tok = os.path.join(dest, "speech_tokenizer")
        weights = [f for f in os.listdir(dest) if f.startswith("model") and f.endswith(".safetensors")] if os.path.isdir(dest) else []
        if os.path.exists(cfg) and os.path.isdir(tok):
            print(f"[OK] {repo_id} ready ({len(weights)} safetensors file(s))")
        else:
            print(f"[WARN] {repo_id}: config.json / speech_tokenizer missing - download may be incomplete")

    if not ok:
        return 1
    print("\nAll models are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
