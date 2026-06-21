#!/usr/bin/env python3
"""Gradio WebUI for the standalone MLX Ming-omni-tts project."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import traceback
from pathlib import Path
from typing import Any

os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

import gradio as gr
import mlx.core as mx
import numpy as np
import soundfile as sf

from mlx_ming.pipeline import MingMLX
from scripts.mlx_vs_mps_report import create_instruction, load_prompt_waveforms
from scripts.official_demo_full_report import (
    SECTION_TITLES_CN,
    apply_podcast_prompt_texts,
    audio_info,
    decode_params_for_case,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "mlx_models" / "Ming-omni-tts-16.8B-A3B-bf16"
BENCH_ROOT = PROJECT_ROOT / "benchmarks" / "ming-official-demo-listening-report-fixed"
OUTPUT_DIR = PROJECT_ROOT / "output" / "webui"
DEFAULT_PROMPT = "Please generate speech based on the following description.\n"
MUSIC_PROMPT = "Please generate music based on the following description.\n"
TTA_PROMPT = "Please generate audio events based on given text.\n"

_runner: MingMLX | None = None
_runner_lock = threading.Lock()
_generation_lock = threading.Lock()
_model_dir = str(DEFAULT_MODEL_DIR)
_dtype = "auto"


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _case_text(text: str, limit: int = 48) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit] + "..."


def _load_cases() -> list[dict[str, Any]]:
    path = BENCH_ROOT / "results.json"
    if not path.exists():
        return []
    cases = json.loads(path.read_text())
    apply_podcast_prompt_texts(cases, BENCH_ROOT)
    return cases


OFFICIAL_CASES = _load_cases()
CASE_BY_LABEL = {
    f"{case['id']} · {SECTION_TITLES_CN.get(case['section_key'], case['section_key'])} · {_case_text(case['target_text'])}": case
    for case in OFFICIAL_CASES
}
BUILTIN_VOICE_BY_LABEL = {
    f"{case.get('instruction', {}).get('IP', case['id'])} · {case['id']} · {_case_text(case['target_text'], 28)}": case
    for case in OFFICIAL_CASES
    if case.get("section_key") == "ip" and case.get("instruction", {}).get("IP")
}


def get_runner() -> MingMLX:
    global _runner
    with _runner_lock:
        if _runner is None:
            _runner = MingMLX(_model_dir, dtype=_dtype)
        return _runner


def load_user_audio(audio_path: str | None) -> tuple[np.ndarray | None, int | None]:
    if not audio_path:
        return None, None
    wav, sr = sf.read(audio_path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav.astype(np.float32, copy=False), int(sr)


def output_path(prefix: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in prefix)[:48]
    return OUTPUT_DIR / f"{int(time.time())}_{safe or 'ming'}.wav"


def compact_status(path: Path, elapsed: float, params: dict[str, Any]) -> str:
    info = audio_info(path)
    duration = info["duration"] if info else 0.0
    rtf = elapsed / duration if duration else None
    lines = [
        f"生成完成：`{path}`",
        f"音频：{duration:.2f}s / {info['samplerate']}Hz / {info['channels']}ch" if info else "音频：N/A",
        f"耗时：{elapsed:.2f}s" + (f" / RTF {rtf:.4f}" if rtf else ""),
        f"参数：`max_decode_steps={params['max_decode_steps']}`, `cfg={params['cfg']}`, `sigma={params['sigma']}`, `temperature={params['temperature']}`, `steps={params['steps']}`",
    ]
    return "\n\n".join(lines)


def run_generation(
    prompt: str,
    text: str,
    instruction: dict[str, Any] | None,
    prompt_audio: str | None,
    prompt_text: str | None,
    use_zero_spk_emb: bool,
    max_decode_steps: int,
    cfg: float,
    sigma: float,
    temperature: float,
    steps: int,
    seed: int | None,
    prefix: str,
) -> tuple[str | None, str, str]:
    prompt = _clean(prompt) or DEFAULT_PROMPT
    text = _clean(text) or ""
    if not text:
        return None, "缺少生成文本或音频描述。", "{}"

    params = {
        "prompt": prompt,
        "text": text,
        "instruction": instruction,
        "prompt_text": _clean(prompt_text),
        "use_zero_spk_emb": bool(use_zero_spk_emb),
        "max_decode_steps": int(max_decode_steps),
        "cfg": float(cfg),
        "sigma": float(sigma),
        "temperature": float(temperature),
        "steps": int(steps),
        "noise_seed": None if seed is None or int(seed) < 0 else int(seed),
    }

    try:
        runner = get_runner()
        waveform, sample_rate = load_user_audio(prompt_audio)
        out = output_path(prefix)
        started = time.time()
        with _generation_lock:
            wav = runner.generate(
                prompt,
                text,
                instruction=create_instruction(instruction) if instruction else None,
                prompt_waveform=waveform,
                prompt_sample_rate=sample_rate,
                prompt_text=params["prompt_text"],
                use_zero_spk_emb=use_zero_spk_emb,
                max_decode_steps=params["max_decode_steps"],
                cfg=params["cfg"],
                sigma=params["sigma"],
                temperature=params["temperature"],
                steps=params["steps"],
                noise_seed=params["noise_seed"],
            )
            mx.eval()
        elapsed = time.time() - started
        sf.write(out, np.asarray(wav, dtype=np.float32), runner.sample_rate, subtype="PCM_16")
        return str(out), compact_status(out, elapsed, params), json.dumps(params, ensure_ascii=False, indent=2)
    except Exception:
        return None, "生成失败：\n\n```text\n" + traceback.format_exc() + "\n```", json.dumps(params, ensure_ascii=False, indent=2)


def build_speech_instruction(speed, volume, pitch, dialect, emotion, style, ip) -> dict[str, Any] | None:
    data = {
        "语速": _clean(speed),
        "音量": _clean(volume),
        "基频": _clean(pitch),
        "方言": _clean(dialect),
        "情感": _clean(emotion),
        "风格": _clean(style),
        "IP": _clean(ip),
    }
    return {k: v for k, v in data.items() if v is not None} or None


def build_bgm_instruction(genre, mood, instrument, theme, env, snr) -> dict[str, Any]:
    bgm = {
        "Genre": _clean(genre),
        "Mood": _clean(mood),
        "Instrument": _clean(instrument),
        "Theme": _clean(theme),
        "ENV": _clean(env),
        "SNR": float(snr) if snr is not None else None,
    }
    return {"BGM": bgm}


def generate_speech(
    text, ref_audio, prompt_text, speed, volume, pitch, dialect, emotion, style, ip,
    max_decode_steps, cfg, sigma, temperature, steps, seed,
):
    instruction = build_speech_instruction(speed, volume, pitch, dialect, emotion, style, ip)
    return run_generation(
        DEFAULT_PROMPT, text, instruction, ref_audio, prompt_text, False,
        max_decode_steps, cfg, sigma, temperature, steps, seed, "speech",
    )


def generate_voice_design(text, design_type, description, max_decode_steps, cfg, sigma, temperature, steps, seed):
    key = "IP" if design_type == "内置/IP 音色" else "风格"
    instruction = {key: _clean(description)} if _clean(description) else None
    return run_generation(
        DEFAULT_PROMPT, text, instruction, None, None, True,
        max_decode_steps, cfg, sigma, temperature, steps, seed, "voice_design",
    )


def select_builtin_voice(label: str | None):
    if not label or label not in BUILTIN_VOICE_BY_LABEL:
        return "风格音色", "", None, None
    case = BUILTIN_VOICE_BY_LABEL[label]
    voice_name = case.get("instruction", {}).get("IP", "")
    official = BENCH_ROOT / case["official_path"] if case.get("official_path") else None
    official_path = str(official) if official and official.exists() else None
    return "内置/IP 音色", voice_name, official_path, official_path


def generate_audio_mode(
    mode, speech_text, music_desc, ref_audio, genre, mood, instrument, theme, env, snr,
    max_decode_steps, cfg, sigma, temperature, steps, seed,
):
    if mode == "音乐生成":
        return run_generation(
            MUSIC_PROMPT, " " + (_clean(music_desc) or ""), None, None, None, False,
            max_decode_steps, cfg, sigma, temperature, steps, seed, "music",
        )
    if mode == "TTA 音频事件":
        return run_generation(
            TTA_PROMPT, _clean(music_desc) or "", None, None, None, False,
            max_decode_steps, 4.5 if cfg == 2.0 else cfg, 0.3 if sigma == 0.25 else sigma,
            2.5 if temperature == 0 else temperature, steps, seed, "tta",
        )
    if mode == "语音 + 环境音":
        instruction = build_bgm_instruction(None, None, None, None, env, snr)
        return run_generation(
            DEFAULT_PROMPT, speech_text, instruction, ref_audio, None, False,
            max_decode_steps, cfg, sigma, temperature, steps, seed, "speech_sound",
        )
    instruction = build_bgm_instruction(genre, mood, instrument, theme, None, snr)
    return run_generation(
        DEFAULT_PROMPT, speech_text, instruction, ref_audio, None, False,
        max_decode_steps, cfg, sigma, temperature, steps, seed, "speech_music",
    )


def parse_instruction_json(raw: str | None) -> dict[str, Any] | None:
    raw = _clean(raw)
    if not raw:
        return None
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("instruction JSON 必须是对象")
    return data


def generate_expert(
    prompt, text, instruction_json, ref_audio, prompt_text, use_zero_spk_emb,
    max_decode_steps, cfg, sigma, temperature, steps, seed,
):
    try:
        instruction = parse_instruction_json(instruction_json)
    except Exception as exc:
        return None, f"instruction JSON 解析失败：`{exc}`", "{}"
    return run_generation(
        prompt, text, instruction, ref_audio, prompt_text, use_zero_spk_emb,
        max_decode_steps, cfg, sigma, temperature, steps, seed, "expert",
    )


def select_case(label: str | None):
    if not label or label not in CASE_BY_LABEL:
        return "", "", "{}", None, "", None, None
    case = CASE_BY_LABEL[label]
    ref = BENCH_ROOT / case["ref_paths"][0] if case.get("ref_paths") else None
    official = BENCH_ROOT / case["official_path"] if case.get("official_path") else None
    params = decode_params_for_case(case, 200, 400)
    return (
        case.get("prompt") or "",
        case.get("target_text") or "",
        json.dumps(case.get("instruction") or {}, ensure_ascii=False, indent=2),
        str(ref) if ref and ref.exists() else None,
        case.get("prompt_text") or "",
        str(official) if official and official.exists() else None,
        json.dumps(params, ensure_ascii=False, indent=2),
    )


def generate_case(label: str | None, use_case_decode: bool, max_decode_steps, cfg, sigma, temperature, steps, seed):
    if not label or label not in CASE_BY_LABEL:
        return None, "请选择官方案例。", "{}"
    case = CASE_BY_LABEL[label]
    params = decode_params_for_case(case, 200, 400) if use_case_decode else {
        "max_decode_steps": int(max_decode_steps),
        "cfg": float(cfg),
        "sigma": float(sigma),
        "temperature": float(temperature),
        "steps": int(steps),
    }
    params.setdefault("steps", int(steps))
    try:
        runner = get_runner()
        waveform = load_prompt_waveforms(case, BENCH_ROOT, runner.sample_rate) if (case.get("use_spk_emb") or case.get("prompt_text") is not None) else None
        out = output_path(case["id"])
        instruction = create_instruction(case["instruction"]) if case.get("instruction") else None
        started = time.time()
        with _generation_lock:
            wav = runner.generate(
                case["prompt"],
                case["target_text"],
                prompt_waveform=waveform,
                prompt_sample_rate=runner.sample_rate if waveform is not None else None,
                prompt_text=case.get("prompt_text"),
                instruction=instruction,
                use_zero_spk_emb=case.get("use_zero_spk_emb", False),
                noise_seed=None if seed is None or int(seed) < 0 else int(seed),
                **params,
            )
            mx.eval()
        elapsed = time.time() - started
        sf.write(out, np.asarray(wav, dtype=np.float32), runner.sample_rate, subtype="PCM_16")
        debug = {
            "case_id": case["id"],
            "prompt": case["prompt"],
            "text": case["target_text"],
            "instruction": case.get("instruction"),
            "prompt_text": case.get("prompt_text"),
            "decode_params": params,
        }
        return str(out), compact_status(out, elapsed, params), json.dumps(debug, ensure_ascii=False, indent=2)
    except Exception:
        return None, "生成失败：\n\n```text\n" + traceback.format_exc() + "\n```", json.dumps(case, ensure_ascii=False, indent=2)


def advanced_controls():
    with gr.Accordion("高级采样参数", open=False):
        with gr.Row():
            max_decode_steps = gr.Slider(1, 800, value=200, step=1, label="最大 decode steps")
            steps = gr.Slider(1, 30, value=10, step=1, label="Flow ODE steps")
        with gr.Row():
            cfg = gr.Slider(0.0, 8.0, value=2.0, step=0.1, label="CFG")
            sigma = gr.Slider(0.0, 1.0, value=0.25, step=0.01, label="Sigma")
            temperature = gr.Slider(0.0, 4.0, value=0.0, step=0.1, label="Temperature")
            seed = gr.Number(value=-1, precision=0, label="Seed（-1 为随机）")
    return max_decode_steps, cfg, sigma, temperature, steps, seed


CSS = """
:root {
  --page: #f4f6f8;
  --panel: #ffffff;
  --panel-soft: #f8fafb;
  --line: #d9e0e6;
  --line-strong: #b9c6d0;
  --text: #172026;
  --muted: #64727d;
  --accent: #2563eb;
  --accent-2: #0f766e;
  --accent-soft: #eaf1ff;
}
.gradio-container {
  max-width: none !important;
  min-height: 100vh !important;
  background: linear-gradient(180deg, #eef3f7 0%, var(--page) 42%, #f7f9fb 100%) !important;
  color: var(--text) !important;
  padding: 20px 30px 30px !important;
}
.gradio-container * {
  letter-spacing: 0 !important;
}
.contain {
  max-width: 1760px !important;
}
#hero {
  position: relative;
  overflow: hidden;
  border: 1px solid var(--line);
  background: linear-gradient(135deg, #ffffff 0%, #eef5ff 52%, #eefbf8 100%);
  padding: 22px 26px;
  border-radius: 8px;
  box-shadow: 0 12px 32px rgba(34, 52, 67, .10);
}
#hero:after {
  content: "";
  position: absolute;
  left: 0;
  top: 0;
  bottom: 0;
  width: 6px;
  background: linear-gradient(180deg, var(--accent), var(--accent-2));
}
#hero h1 {
  position: relative;
  font-size: 31px;
  line-height: 1.08;
  margin: 0 0 8px;
  color: #101820;
}
#hero p {
  position: relative;
  color: var(--muted);
  margin: 0;
  font-size: 14px;
}
.block, .form, .panel, .tabitem, .input-container, .wrap {
  background: var(--panel) !important;
  border-color: var(--line) !important;
  color: var(--text) !important;
  border-radius: 8px !important;
}
.block {
  box-shadow: 0 8px 24px rgba(31, 42, 55, .07) !important;
}
label, .label-wrap, .label-wrap span, .label-wrap label {
  color: #34414b !important;
  font-weight: 650 !important;
}
textarea, input, select, .token, .secondary-wrap, .dropdown-container, .container, .code_wrap, .cm-editor {
  background: var(--panel-soft) !important;
  color: var(--text) !important;
  border-color: var(--line) !important;
}
textarea::placeholder, input::placeholder {
  color: #8a99a5 !important;
}
textarea:focus, input:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 2px rgba(37, 99, 235, .14) !important;
}
button.primary, .primary {
  background: linear-gradient(135deg, var(--accent), #1d4ed8) !important;
  color: #ffffff !important;
  border: 0 !important;
  font-weight: 800 !important;
  min-height: 44px !important;
  border-radius: 7px !important;
}
button.primary:hover {
  filter: brightness(1.04);
}
.tabs {
  border-bottom: 1px solid var(--line-strong) !important;
}
.tab-nav {
  gap: 4px !important;
}
.tab-nav button {
  background: transparent !important;
  color: var(--muted) !important;
  border: 0 !important;
  padding: 13px 16px !important;
  font-weight: 700 !important;
}
.tab-nav button.selected {
  color: var(--accent) !important;
  border-bottom: 3px solid var(--accent) !important;
  background: var(--accent-soft) !important;
}
.accordion {
  background: var(--panel) !important;
  border: 1px solid var(--line) !important;
  border-radius: 8px !important;
}
.accordion .label-wrap {
  background: #f6f8fa !important;
}
audio {
  filter: none !important;
}
.empty, .upload-container {
  background: var(--panel-soft) !important;
  border-color: var(--line) !important;
  color: var(--muted) !important;
}
.status-box {
  border-left: 4px solid var(--accent-2);
  background: #f8fbfb !important;
  min-height: 92px;
  padding: 14px 16px !important;
  border-radius: 8px;
  color: var(--text) !important;
}
.status-box p {
  color: var(--text) !important;
}
#result-strip {
  margin: 18px 0 10px;
}
#result-strip > .form {
  align-items: stretch;
}
#result-strip .block {
  min-height: 148px;
}
#action-bar {
  margin: 0 0 18px;
  padding: 12px;
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 8px;
  box-shadow: 0 8px 24px rgba(31, 42, 55, .06);
}
#action-bar .form {
  gap: 10px;
}
#action-bar button {
  min-height: 42px !important;
}
.pro-note {
  color: var(--muted);
  font-size: 13px;
  margin-top: 8px;
}
footer {
  opacity: .55;
}
"""


def build_ui():
    theme = gr.themes.Base(
        primary_hue="blue",
        secondary_hue="teal",
        neutral_hue="slate",
        radius_size="sm",
    )
    with gr.Blocks(title="Ming-omni-tts MLX WebUI", css=CSS, theme=theme) as demo:
        gr.HTML(
            "<div id='hero'><h1>Ming-omni-tts MLX 工作台</h1>"
            "<p>bf16 16.8B-A3B · 语音控制 / 音色克隆 / 音乐音效 / 官方案例复现 / 专家参数</p></div>"
        )
        with gr.Row(elem_id="result-strip"):
            out_audio = gr.Audio(label="生成结果", type="filepath")
            with gr.Column():
                status = gr.Markdown("等待生成。", elem_classes=["status-box"])
                with gr.Accordion("参数 JSON", open=False):
                    debug = gr.Code(label="参数", language="json")

        with gr.Row(elem_id="action-bar"):
            speech_btn = gr.Button("生成语音", variant="primary")
            design_btn = gr.Button("生成音色", variant="primary")
            audio_btn = gr.Button("生成音频", variant="primary")
            case_btn = gr.Button("复现案例", variant="primary")
            expert_btn = gr.Button("专家生成", variant="primary")

        with gr.Tabs():
            with gr.Tab("语音控制"):
                speech_text = gr.Textbox(label="文本", lines=4, value="导航开始，全程二十五公里，预计需要十二分钟。")
                with gr.Row():
                    ref_audio = gr.Audio(label="参考音频（可选，用于音色克隆）", type="filepath")
                    prompt_text = gr.Textbox(label="参考音频文本（可选，填入后启用 prompt latent 克隆）", lines=3)
                with gr.Accordion("声音属性", open=True):
                    with gr.Row():
                        speed = gr.Dropdown(["", "慢速", "快速", "慢一点", "快一点"], value="", label="语速", allow_custom_value=True)
                        volume = gr.Dropdown(["", "低音量", "高音量", "小声", "大声"], value="", label="音量", allow_custom_value=True)
                        pitch = gr.Dropdown(["", "低音调", "高音调", "低沉", "尖细"], value="", label="基频", allow_custom_value=True)
                    with gr.Row():
                        dialect = gr.Dropdown(["", "广粤话", "川渝话", "普通话"], value="", label="方言", allow_custom_value=True)
                        emotion = gr.Dropdown(["", "开心", "悲伤", "愤怒", "惊讶", "害怕", "平静"], value="", label="情感", allow_custom_value=True)
                        style = gr.Textbox(label="风格描述")
                        ip = gr.Textbox(label="IP/内置音色")
                speech_adv = advanced_controls()

            with gr.Tab("音色设计"):
                design_text = gr.Textbox(label="文本", lines=4, value="欢迎来到 Ming-omni-tts 的音色设计模式。")
                builtin_voice = gr.Dropdown(
                    list(BUILTIN_VOICE_BY_LABEL.keys()),
                    label="内置音色库（官方示例，可试听/下载）",
                    filterable=True,
                )
                with gr.Row():
                    design_type = gr.Radio(["风格音色", "内置/IP 音色"], value="风格音色", label="类型")
                    description = gr.Textbox(label="音色描述", value="一个温暖、年轻、自然的中文女声")
                with gr.Row():
                    builtin_preview = gr.Audio(label="内置音色官方示例", type="filepath", interactive=False)
                    builtin_download = gr.File(label="下载官方示例音频", interactive=False)
                design_adv = advanced_controls()
                builtin_voice.change(
                    select_builtin_voice,
                    [builtin_voice],
                    [design_type, description, builtin_preview, builtin_download],
                )

            with gr.Tab("音乐 / 音效 / 混合音频"):
                mode = gr.Radio(["音乐生成", "TTA 音频事件", "语音 + 音乐", "语音 + 环境音"], value="音乐生成", label="任务")
                speech_mix_text = gr.Textbox(label="语音文本 / 混合任务文本", lines=3, value="夜色降临，城市的霓虹灯逐渐亮起。")
                music_desc = gr.Textbox(label="音乐或音频事件描述", lines=4, value="Genre: cinematic. Mood: calm. Instrument: piano and strings. Theme: city night. Duration: 6s.")
                mix_ref_audio = gr.Audio(label="语音参考音频（混合任务可选）", type="filepath")
                with gr.Accordion("BGM / 环境音控制", open=True):
                    with gr.Row():
                        genre = gr.Textbox(label="Genre", value="cinematic")
                        mood = gr.Textbox(label="Mood", value="calm")
                        instrument = gr.Textbox(label="Instrument", value="piano and strings")
                        theme = gr.Textbox(label="Theme", value="city night")
                    with gr.Row():
                        env = gr.Textbox(label="ENV", value="light rain and distant traffic")
                        snr = gr.Number(label="SNR", value=10)
                audio_adv = advanced_controls()

            with gr.Tab("官方案例复现"):
                case_label = gr.Dropdown(list(CASE_BY_LABEL.keys()), label="官方 96 cases", filterable=True)
                with gr.Row():
                    case_prompt = gr.Textbox(label="Prompt", lines=2, interactive=False)
                    case_text = gr.Textbox(label="Text", lines=3, interactive=False)
                with gr.Row():
                    case_instruction = gr.Code(label="Instruction", language="json", interactive=False)
                    case_ref = gr.Audio(label="参考音频", type="filepath", interactive=False)
                    official_audio = gr.Audio(label="官方音频", type="filepath", interactive=False)
                case_prompt_text = gr.Textbox(label="Prompt text", lines=3, interactive=False)
                case_params = gr.Code(label="官方 decode 参数", language="json", interactive=False)
                use_case_decode = gr.Checkbox(value=True, label="使用官方案例对应 decode 参数")
                case_adv = advanced_controls()
                case_label.change(
                    select_case,
                    [case_label],
                    [case_prompt, case_text, case_instruction, case_ref, case_prompt_text, official_audio, case_params],
                )

            with gr.Tab("专家模式"):
                expert_prompt = gr.Textbox(label="Prompt", lines=3, value=DEFAULT_PROMPT)
                expert_text = gr.Textbox(label="Text", lines=5, value="请用自然清晰的声音朗读这句话。")
                expert_instruction = gr.Code(label="Instruction JSON（可空）", language="json", value='{\n  "情感": "开心"\n}')
                with gr.Row():
                    expert_ref = gr.Audio(label="参考音频", type="filepath")
                    expert_prompt_text = gr.Textbox(label="Prompt text", lines=3)
                    expert_zero = gr.Checkbox(label="使用 zero speaker embedding", value=False)
                expert_adv = advanced_controls()

        speech_btn.click(
            generate_speech,
            [speech_text, ref_audio, prompt_text, speed, volume, pitch, dialect, emotion, style, ip, *speech_adv],
            [out_audio, status, debug],
        )
        design_btn.click(
            generate_voice_design,
            [design_text, design_type, description, *design_adv],
            [out_audio, status, debug],
        )
        audio_btn.click(
            generate_audio_mode,
            [mode, speech_mix_text, music_desc, mix_ref_audio, genre, mood, instrument, theme, env, snr, *audio_adv],
            [out_audio, status, debug],
        )
        case_btn.click(
            generate_case,
            [case_label, use_case_decode, *case_adv],
            [out_audio, status, debug],
        )
        expert_btn.click(
            generate_expert,
            [expert_prompt, expert_text, expert_instruction, expert_ref, expert_prompt_text, expert_zero, *expert_adv],
            [out_audio, status, debug],
        )
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    global _model_dir, _dtype
    _model_dir = args.model_dir
    _dtype = args.dtype
    demo = build_ui()
    demo.queue(default_concurrency_limit=1).launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
