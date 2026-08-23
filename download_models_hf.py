# -*- coding: utf-8 -*-
"""Download Qwen3-TTS models from HuggingFace into model-base / model-voiceDesign.

Tries huggingface.co first and falls back to the hf-mirror.com mirror
automatically (mainland China networks often cannot reach huggingface.co).
Set the HF_ENDPOINT environment variable to force a specific endpoint.
Already-downloaded files are skipped automatically, so this script is safe to re-run.
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS = [
    ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", os.path.join(BASE_DIR, "model-base")),
    ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", os.path.join(BASE_DIR, "model-voiceDesign")),
]


def pick_endpoint():
    import requests

    for ep in ("https://huggingface.co", "https://hf-mirror.com"):
        try:
            requests.head(ep, timeout=5)
            return ep
        except Exception:
            continue
    return None


def main():
    ep = os.environ.get("HF_ENDPOINT") or pick_endpoint()
    if not ep:
        print("[ERROR] Cannot reach huggingface.co or hf-mirror.com. Check your network.")
        return 1
    os.environ["HF_ENDPOINT"] = ep
    print(f"Using endpoint: {ep}")

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[ERROR] huggingface_hub is not installed. Run install.bat first.")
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
