# -*- coding: utf-8 -*-
"""Web 界面中英文文案与参数说明（ⓘ info 提示）集中管理。"""

# 音色预设：id + 中英文显示名与描述
PRESETS = [
    {"id": "custom",
     "zh": ("(自定义)", ""),
     "en": ("(Custom)", "")},
    {"id": "loli",
     "zh": ("撒娇萝莉女声（官方示例）", "体现撒娇稚嫩的萝莉女声，音调偏高且起伏明显，营造出黏人、做作又刻意卖萌的听觉效果。"),
     "en": ("Coquettish loli voice (official example)", "A coquettish, naive loli female voice with a high pitch and obvious ups and downs, creating a clingy, deliberately cute auditory effect.")},
    {"id": "old_man",
     "zh": ("低沉老年男声", "低沉浑厚的老年男声，语速平缓，气息沉稳，带有岁月的沧桑感。"),
     "en": ("Deep elderly male voice", "A deep, mellow elderly male voice; calm pace, steady breath, with the weight of age.")},
    {"id": "boy",
     "zh": ("活力少年音", "清脆明亮的少年音色，语速轻快，情绪饱满，富有青春活力。"),
     "en": ("Energetic teenage boy", "A clear, bright teenage voice; brisk pace, full of emotion and youthful energy.")},
    {"id": "woman",
     "zh": ("温柔知性女声", "温柔知性的成年女声，语气亲切柔和，语速适中，令人放松。"),
     "en": ("Gentle & refined female voice", "A gentle, refined adult female voice; warm and soft, moderate pace, relaxing.")},
    {"id": "husky",
     "zh": ("沙哑烟嗓", "略带沙哑的低沉烟嗓，气声明显，慵懒而性感。"),
     "en": ("Husky smoker voice", "A slightly hoarse, low husky voice with obvious breathiness; lazy and sexy.")},
    {"id": "english_pep",
     "zh": ("英文激情演讲", "Speak with intense passion and energy, like a charismatic public speaker delivering an inspirational speech."),
     "en": ("English passionate speech", "Speak with intense passion and energy, like a charismatic public speaker delivering an inspirational speech.")},
    {"id": "anime",
     "zh": ("日式动漫元气音", "活泼元气、略带夸张的动漫风格少女声线，语调起伏大，充满感染力。"),
     "en": ("Japanese anime girl", "A lively, energetic anime-style girl's voice, slightly exaggerated, with big tonal swings and infectious energy.")},
]


def preset_name(lang, pid):
    for p in PRESETS:
        if p["id"] == pid:
            return p[lang][0]
    return pid


def preset_desc(lang, pid):
    for p in PRESETS:
        if p["id"] == pid:
            return p[lang][1]
    return ""


def find_preset_id(name):
    """按任意语言下的显示名反查预设 id。"""
    for p in PRESETS:
        if name in (p["zh"][0], p["en"][0]):
            return p["id"]
    return None


# ============ 界面文案 / 参数说明 ============
UI = {
    "zh": {
        "header": (
            '<div class="app-banner">'
            "<h1>VoiceForge — Qwen3-TTS 语音控制台</h1>"
            "<p>按文字描述生成任意音色 · 用样例音频克隆并固定音色反复复用 · 内置 OpenAI 兼容 TTS API</p>"
            '<p class="sub">本地模型：model-voiceDesign（VoiceDesign 1.7B） / model-base（Base 克隆 1.7B）</p>'
            "</div>"
        ),
        "lang_btn": "English",
        "acc_load": "#### 模型加载设置",
        "device_label": "设备",
        "device_info": "运行设备。cuda:0 使用 GPU（推荐）；cpu 无需显卡但速度很慢。警告：没有 NVIDIA GPU 或显存不足时请选 cpu，或调低精度。",
        "dtype_label": "精度",
        "dtype_info": "模型加载精度。bfloat16/float16 省显存且速度快；float32 最稳但最占显存。警告：CPU 下 bf16/fp16 会自动降级为 float32。",
        "attn_label": "注意力实现",
        "attn_info": "注意力实现。sdpa 通用推荐；flash_attention_2 更快但需安装 flash-attn；eager 最稳。警告：未装 flash-attn 时选 flash_attention_2 会报错，请先安装或改回 sdpa。",
        "load_btn": "重新加载模型",
        "tab1": "1. VoiceDesign 按描述生成",
        "tab2": "2. 声音克隆复用（固定音色）",
        "text_label": "合成文本",
        "text_default": "哥哥，你回来啦，人家等了你好久好久了，要抱抱！",
        "text_info": "要合成的文本内容，支持多句。警告：为空无法生成。",
        "language_label": "语言",
        "language_info": "输出语言，Auto 自动检测。警告：语言与实际文本不匹配会导致发音怪异。",
        "preset_label": "音色预设",
        "preset_info": "内置音色描述预设，选择后自动填入指令框，可再修改。",
        "instruct_label": "音色/风格指令 (Voice Design)",
        "instruct_placeholder": "用自然语言描述目标音色、情绪、语速等…",
        "instruct_info": "VoiceDesign 的指令。描述越具体（音色/情绪/语速/音调）效果越好。警告：留空时音色随机性较大。",
        "design_btn": "生成语音",
        "md_example": "示例：`低沉沙哑老年男声，语速缓慢，语气悲伤` / `兴奋年轻女声，语速快，音调高`",
        "md_howto1": "**使用步骤**\n1. 输入要合成的文本\n2. 选择预设，或直接用自然语言写音色指令\n3. 点击「生成语音」，稍候即可在下方试听\n\n> 生成的音频会保存到 `outputs/`，可直接挑作克隆参考。",
        "outputs_drop_label": "选择 outputs/ 中的样例",
        "outputs_drop_info": "列出 outputs/ 中的音频文件，选中后自动设为参考音频。",
        "refresh_btn": "刷新列表",
        "ref_audio_label": "或上传参考音频",
        "ref_audio_hint": "ⓘ 参考音频建议 3~10 秒、单人清晰说话。警告：带背景音乐或多人说话会明显降低克隆质量。",
        "ref_text_label": "参考音频的转录文本 (ref_text)",
        "ref_text_default": "哥哥，你回来啦，人家等了你好久好久了，要抱抱！",
        "ref_text_placeholder": "这段样例音频里说的话",
        "ref_text_info": "参考音频中说话内容的转录文本。警告：非 X-vector 模式必填，文本错误会严重降低克隆相似度。",
        "xvec_label": "仅用说话人向量（不用转录文本，质量略降）",
        "xvec_info": "勾选后只提取说话人向量，无需转录文本。警告：会略降质量，通常不勾选。",
        "extract_btn": "提取并固定音色",
        "md_howto2": "**使用步骤**\n1. 从 `outputs/` 挑一个样例或上传参考音频（3~10 秒）\n2. 填写转录文本，点「提取并固定音色」（只需一次）\n3. 右侧输入新文本，点「用固定音色生成」\n\n> 点「保存并导出音色」后可启动 start_api.bat 用 API 复用。",
        "voice_name_label": "音色名称",
        "voice_name_default": "myvoice",
        "voice_name_info": "保存导出后的音色名，将生成 voices/<名称>.wav 与 <名称>.meta.json。",
        "save_voice_btn": "保存并导出音色（供 API 复用）",
        "md_guide": "1. 提取固定 = 本界面内复用；2. 保存导出 = 写入 voices/ 和 fixed_voice.json，再启动 start_api.bat 即可用 API 直接复用此音色。",
        "clone_text_label": "要生成的新文本",
        "clone_text_default": "今天天气真好，我们一起去公园走走吧。",
        "clone_text_info": "用固定音色合成的新文本。警告：为空无法生成。",
        "clone_language_label": "语言",
        "clone_language_info": "输出语言，Auto 自动检测。警告：语言与实际文本不匹配会导致发音怪异。",
        "clone_btn": "用固定音色生成",
        "acc_sample": "#### 采样参数（两种模式共用）",
        "do_sample_label": "temperature 采样开关",
        "do_sample_info": "是否启用随机采样。关闭后使用贪心解码，更稳定但缺少变化。",
        "non_streaming_label": "非流式输入",
        "non_streaming_info": "一次输入全部文本再生成。非流式更稳定；取消勾选为流式，可逐句生成更快出声音。",
        "max_new_tokens_info": "生成的最大 token 数。中文约 1 token≈1~2 字。警告：过大显著变慢且易爆显存。",
        "temperature_info": "随机性温度，越高越富变化。警告：过高会吐字不清。",
        "top_p_info": "核采样概率阈值，配合 temperature 使用。默认 1.0 即可。",
        "top_k_info": "候选 token 数，越小越保守。",
        "repetition_penalty_info": "重复惩罚，>1 抑制重复。警告：过大会吞字。",
        "subtalker_dosample_label": "Sub-Talker 采样",
        "subtalker_dosample_info": "Sub-Talker 采样开关（控制韵律与情绪）。关闭更稳定。",
        "subtalker_temperature_info": "Sub-Talker 采样温度，作用类似 temperature。",
        "subtalker_top_p_info": "Sub-Talker top_p。",
        "subtalker_top_k_info": "Sub-Talker top_k。",
        "audio_label": "生成音频",
        "status_label": "状态 / 日志",
        # 运行态消息
        "err_empty_text": "合成文本不能为空。",
        "err_model_incomplete": "模型文件不完整（{path}），请先补齐 speech_tokenizer/ 权重。",
        "err_no_ref": "请先上传/选择参考音频（样例 wav）。",
        "err_no_reftext": "非 X-vector 模式需要提供参考音频的转录文本(ref_text)。",
        "err_no_prompt": "请先点击“提取并固定音色”，或提供参考音频后直接生成。",
        "err_no_audio_save": "请先上传/选择参考音频后再保存。",
        "model_loaded": "模型已加载：{info}",
        "model_loaded_ok": "模型加载完成：{info}",
        "model_loading": "加载模型中（VoiceDesign / Base 按需自动切换）…",
        "generating": "正在生成…",
        "extracting": "提取说话人特征，固定音色…",
        "extracting2": "提取说话人特征…",
        "generating_fixed": "正在用固定音色生成…",
        "extract_ok": "[OK] 音色已固定！后续“用固定音色生成”将复用此音色（耗时 {sec:.1f}s）\n{status}",
        "save_ok": "[OK] 音色已保存并导出：{dst}\n启动 api 服务后将直接复用此音色（start_api.bat）。",
        "log_ok": "[OK] {tag} 耗时 {elapsed:.2f}s，音频 {dur:.2f}s @ {sr}Hz\n已保存：{path}\n\n{status}",
        "log_fail_generate": "[FAIL] 生成失败：\n{tb}",
        "log_fail_extract": "[FAIL] 提取失败：\n{tb}",
    },
    "en": {
        "header": (
            '<div class="app-banner">'
            "<h1>VoiceForge — Qwen3-TTS Voice Console</h1>"
            "<p>Design any voice from a text description · Clone &amp; lock a voice from a sample for reuse · Built-in OpenAI-compatible TTS API</p>"
            '<p class="sub">Local models: model-voiceDesign (VoiceDesign 1.7B) / model-base (Base clone 1.7B)</p>'
            "</div>"
        ),
        "lang_btn": "中文",
        "acc_load": "#### Model Loading Settings",
        "device_label": "Device",
        "device_info": "Device to run on. cuda:0 uses GPU (recommended); cpu needs no GPU but is very slow. WARNING: choose cpu or lower precision if you don't have an NVIDIA GPU / enough VRAM.",
        "dtype_label": "Precision",
        "dtype_info": "Load precision. bfloat16/float16 save VRAM and are fast; float32 is most stable but heaviest. WARNING: bf16/fp16 auto-downgrade to float32 on CPU.",
        "attn_label": "Attention impl",
        "attn_info": "Attention implementation. sdpa is the safe default; flash_attention_2 is faster but requires flash-attn; eager is most stable. WARNING: picking flash_attention_2 without flash-attn installed errors — install it or use sdpa.",
        "load_btn": "Reload model",
        "tab1": "1. VoiceDesign by description",
        "tab2": "2. Voice Clone (fixed voice)",
        "text_label": "Text to synthesize",
        "text_default": "Honey, you're back! I've waited so long for you. Give me a hug!",
        "text_info": "The text to synthesize (multiple sentences OK). WARNING: empty text cannot be generated.",
        "language_label": "Language",
        "language_info": "Output language; Auto detects automatically. WARNING: mismatched language leads to odd pronunciation.",
        "preset_label": "Voice preset",
        "preset_info": "Built-in voice-description presets; fills the instruction box below, editable afterwards.",
        "instruct_label": "Voice/Style instruction (Voice Design)",
        "instruct_placeholder": "Describe the target voice, emotion, pace in natural language…",
        "instruct_info": "Instruction for VoiceDesign. The more specific (timbre/emotion/pace/pitch), the better. WARNING: leaving it empty gives highly random voices.",
        "design_btn": "Generate speech",
        "md_example": "Examples: `deep husky elderly male, slow pace, sad tone` / `excited young female, fast pace, high pitch`",
        "md_howto1": "**How to use**\n1. Enter the text to synthesize\n2. Pick a preset, or write your own voice instruction in natural language\n3. Click “Generate speech” and listen below\n\n> Generated audio is saved to `outputs/` and can be reused as a clone reference.",
        "outputs_drop_label": "Pick a sample from outputs/",
        "outputs_drop_info": "Lists audio files in outputs/; selecting one sets it as the reference audio.",
        "refresh_btn": "Refresh",
        "ref_audio_label": "Or upload reference audio",
        "ref_audio_hint": "ⓘ Reference audio: 3~10 s, single clear speaker. WARNING: background music or multiple speakers noticeably lower clone quality.",
        "ref_text_label": "Transcript of reference audio (ref_text)",
        "ref_text_default": "Honey, you're back! I've waited so long for you. Give me a hug!",
        "ref_text_placeholder": "What is said in the sample audio",
        "ref_text_info": "Transcript of the speech in the reference audio. WARNING: required unless X-vector mode; wrong text badly hurts cloning similarity.",
        "xvec_label": "Speaker-vector only (no transcript, slightly lower quality)",
        "xvec_info": "When checked, only the speaker vector is used; no transcript needed. WARNING: slightly lower quality — usually leave unchecked.",
        "extract_btn": "Extract & fix voice",
        "md_howto2": "**How to use**\n1. Pick a sample from `outputs/` or upload a reference audio (3~10 s)\n2. Fill in the transcript, click “Extract & fix voice” (once)\n3. Enter new text on the right, click “Generate with fixed voice”\n\n> Click “Save & export voice”, then run start_api.bat to reuse it via the API.",
        "voice_name_label": "Voice name",
        "voice_name_default": "myvoice",
        "voice_name_info": "Name of the saved voice; produces voices/<name>.wav and <name>.meta.json.",
        "save_voice_btn": "Save & export voice (for API reuse)",
        "md_guide": "1. Extract & fix = reuse in this UI; 2. Save & export = writes to voices/ and fixed_voice.json, then start start_api.bat to reuse the voice via the API.",
        "clone_text_label": "New text to synthesize",
        "clone_text_default": "What a lovely day! Let's take a walk in the park together.",
        "clone_text_info": "New text synthesized with the fixed voice. WARNING: empty text cannot be generated.",
        "clone_language_label": "Language",
        "clone_language_info": "Output language; Auto detects automatically. WARNING: mismatched language leads to odd pronunciation.",
        "clone_btn": "Generate with fixed voice",
        "acc_sample": "#### Sampling parameters (shared by both modes)",
        "do_sample_label": "temperature sampling toggle",
        "do_sample_info": "Enable stochastic sampling. Off = greedy decoding: more stable but less variety.",
        "non_streaming_label": "Non-streaming input",
        "non_streaming_info": "Feed the whole text at once. Non-streaming is more stable; unchecked = streaming, emits per sentence sooner.",
        "max_new_tokens_info": "Max tokens to generate. ~1-2 Chinese chars per token. WARNING: too large gets significantly slower and risks OOM.",
        "temperature_info": "Sampling temperature; higher = more varied. WARNING: too high causes slurred speech.",
        "top_p_info": "Nucleus sampling threshold, works with temperature. Keep 1.0 by default.",
        "top_k_info": "Candidate token count; smaller = more conservative.",
        "repetition_penalty_info": "Repetition penalty; >1 suppresses repeats. WARNING: too high eats words.",
        "subtalker_dosample_label": "Sub-Talker sampling",
        "subtalker_dosample_info": "Sub-Talker sampling toggle (controls prosody & emotion). Off is more stable.",
        "subtalker_temperature_info": "Sub-Talker sampling temperature, similar to temperature.",
        "subtalker_top_p_info": "Sub-Talker top_p.",
        "subtalker_top_k_info": "Sub-Talker top_k.",
        "audio_label": "Generated audio",
        "status_label": "Status / Log",
        # runtime messages
        "err_empty_text": "Text to synthesize must not be empty.",
        "err_model_incomplete": "Model files incomplete ({path}), please add the speech_tokenizer/ weights first.",
        "err_no_ref": "Please upload/select a reference audio (sample wav) first.",
        "err_no_reftext": "Non-X-vector mode requires the transcript of the reference audio (ref_text).",
        "err_no_prompt": "Please click “Extract & fix voice” first, or provide a reference audio and generate directly.",
        "err_no_audio_save": "Please upload/select a reference audio before saving.",
        "model_loaded": "Model loaded: {info}",
        "model_loaded_ok": "Model loaded: {info}",
        "model_loading": "Loading model (VoiceDesign / Base swap automatically as needed)…",
        "generating": "Generating…",
        "extracting": "Extracting speaker features, fixing voice…",
        "extracting2": "Extracting speaker features…",
        "generating_fixed": "Generating with the fixed voice…",
        "extract_ok": "[OK] Voice fixed! “Generate with fixed voice” will reuse it (took {sec:.1f}s)\n{status}",
        "save_ok": "[OK] Voice saved & exported: {dst}\nStart start_api.bat to reuse it via the API.",
        "log_ok": "[OK] {tag} took {elapsed:.2f}s, audio {dur:.2f}s @ {sr}Hz\nSaved: {path}\n\n{status}",
        "log_fail_generate": "[FAIL] generation failed:\n{tb}",
        "log_fail_extract": "[FAIL] extraction failed:\n{tb}",
    },
}