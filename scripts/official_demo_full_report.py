#!/usr/bin/env python3
import argparse
import math
import json
import re
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
import soundfile as sf
from bs4 import BeautifulSoup


ROOT_URL = "https://xqacmer.github.io/Ming-omni-tts/"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SECTION_KEYS = {
    "Basic attributes control: Speed、Volume and Pitch Control for Voice Generating": "basic",
    "Same Dialect/Cross-Dialect Control: Generating Cantonese and Sichuanese from Mandarin and Native Prompts": "dialect",
    "Same Emotion/Cross-Emotion Control: Cross-Emotion Synthesis Using a Single Neutral Prompt": "emotion",
    "Built-in premium sounds: Over 100 Built-in, High-Quality Timbres": "ip",
    "Zero-Shot Synthesis of Custom Vocal Identities via Natural Language Descriptions": "style",
    "Multi-person conversation": "podcast",
    "Music": "music",
    "Speech/Music Mono Generation: Single-Channel Generation of Speech and Music": "speech_music",
    "TTA": "tta",
    "Speech/Sound Mono Generation: Single-Channel Generation of Speech and Sound": "speech_sound",
}

SECTION_TITLES_CN = {
    "basic": "基础属性控制：语速、音量和音高",
    "dialect": "同方言/跨方言控制：普通话与母语提示生成粤语和四川话",
    "emotion": "同情感/跨情感控制：用单一中性提示完成跨情感合成",
    "ip": "内置高品质音色：100+ 内置音色",
    "style": "零样本音色克隆：通过自然语言描述生成定制声音",
    "podcast": "多人对话",
    "music": "音乐生成",
    "speech_music": "语音/音乐单通道生成：单通道生成语音和音乐",
    "tta": "文本到音频生成",
    "speech_sound": "语音/环境音单通道生成：单通道生成语音和环境音",
}


def text_of(cell):
    return cell.get_text(" ", strip=True)


def slug(s):
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", s).strip("_").lower()
    return s[:80] or "case"


def audio_info(path):
    if not path or not Path(path).exists():
        return None
    info = sf.info(path)
    return {
        "frames": info.frames,
        "samplerate": info.samplerate,
        "duration": float(info.duration),
        "channels": info.channels,
        "bytes": Path(path).stat().st_size,
    }


def format_bytes(value):
    if value is None:
        return "N/A"
    value = float(value)
    units = ["B", "KB", "MB", "GB", "TB"]
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024


class MemorySampler:
    def __init__(self, torch_module, interval=0.05):
        self.torch = torch_module
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.peak_mps_allocated = None
        self.peak_mps_driver = None
        self.peak_rss = None
        self._process = None
        try:
            import psutil
            self._process = psutil.Process()
        except Exception:
            self._process = None

    def _sample_once(self):
        if self.torch.backends.mps.is_available():
            try:
                current = int(self.torch.mps.current_allocated_memory())
                self.peak_mps_allocated = max(self.peak_mps_allocated or 0, current)
            except Exception:
                pass
            try:
                driver = int(self.torch.mps.driver_allocated_memory())
                self.peak_mps_driver = max(self.peak_mps_driver or 0, driver)
            except Exception:
                pass
        if self._process is not None:
            try:
                rss = int(self._process.memory_info().rss)
                self.peak_rss = max(self.peak_rss or 0, rss)
            except Exception:
                pass

    def _run(self):
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval)
        self._sample_once()

    def __enter__(self):
        self._sample_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        self._sample_once()

    def to_dict(self):
        return {
            "mps_allocated_bytes": self.peak_mps_allocated,
            "mps_allocated": format_bytes(self.peak_mps_allocated),
            "mps_driver_bytes": self.peak_mps_driver,
            "mps_driver": format_bytes(self.peak_mps_driver),
            "rss_bytes": self.peak_rss,
            "rss": format_bytes(self.peak_rss),
            "sampling_interval_sec": self.interval,
        }


def parse_bgm(text, env_only=False):
    if env_only:
        return {"ENV": text, "SNR": 10.0, "Genre": None, "Mood": None, "Instrument": None, "Theme": None}
    fields = {"Genre": None, "Mood": None, "Instrument": None, "Theme": None, "SNR": None, "ENV": None}
    for key in ["Genre", "Mood", "Instrument", "Theme"]:
        m = re.search(rf"{key}\s*:\s*([^.;。]+)", text)
        if m:
            fields[key] = m.group(1).strip() + "."
    m = re.search(r"SNR\s*:\s*([0-9.]+)", text)
    if m:
        fields["SNR"] = float(m.group(1))
    return fields


def parse_ip_name(text):
    patterns = [
        r"克隆一下(.+?)的说话腔调",
        r"模仿(.+?)的风格",
        r"麻烦学一下(.+?)的口音",
        r"克隆一下(.+?)。",
    ]
    for pattern in patterns:
        m = re.search(pattern, text)
        if m:
            return m.group(1).strip()
    return text.strip()


def instruction_for(section_key, text):
    text = text.strip()
    if section_key == "basic":
        for key in ["语速", "音量", "基频"]:
            if key in text:
                value = text.split("：", 1)[1].strip() if "：" in text else text.replace(key, "").strip()
                return {key: value or text}
    if section_key == "dialect":
        if "广粤话" in text:
            return {"方言": "广粤话"}
        if "川渝话" in text:
            return {"方言": "川渝话"}
        return {"方言": text}
    if section_key == "emotion":
        return {"情感": text.split(":", 1)[1].strip() if ":" in text else text}
    if section_key == "ip":
        return {"IP": parse_ip_name(text)}
    if section_key == "style":
        return {"风格": text}
    if section_key == "speech_music":
        return {"BGM": parse_bgm(text)}
    if section_key == "speech_sound":
        return {"BGM": parse_bgm(text, env_only=True)}
    return None


def extract_cases(html):
    soup = BeautifulSoup(html, "html.parser")
    cases = []
    for table in soup.find_all("table"):
        heading = table.find_previous("h2")
        section_title = heading.get_text(" ", strip=True) if heading else "Unknown"
        section_key = SECTION_KEYS.get(section_title)
        if not section_key:
            continue
        rows = table.find_all("tr")[1:]
        for row_idx, tr in enumerate(rows, 1):
            cells = tr.find_all(["td", "th"])
            values = [text_of(c) for c in cells]
            audios = [a.get("src") for a in tr.find_all("audio") if a.get("src")]
            if not audios:
                continue
            base = f"{section_key}_{row_idx:02d}"

            def add_case(name, official, refs, target, prompt, instruction=None, prompt_text=None, use_spk=False, zero_spk=False):
                cases.append({
                    "id": f"{len(cases) + 1:03d}_{name}",
                    "section": section_title,
                    "section_key": section_key,
                    "official_src": official,
                    "ref_srcs": refs,
                    "target_text": target,
                    "prompt": prompt,
                    "instruction": instruction,
                    "prompt_text": prompt_text,
                    "use_spk_emb": use_spk,
                    "use_zero_spk_emb": zero_spk,
                })

            if section_key == "basic" and len(audios) >= 3:
                target = values[1]
                ref = [audios[0]]
                add_case(f"{base}_instruction1", audios[1], ref, target, "Please generate speech based on the following description.\n", instruction_for(section_key, values[2]), use_spk=True)
                add_case(f"{base}_instruction2", audios[2], ref, target, "Please generate speech based on the following description.\n", instruction_for(section_key, values[4]), use_spk=True)
            elif section_key in {"dialect", "emotion"} and len(audios) >= 2:
                add_case(base, audios[1], [audios[0]], values[3], "Please generate speech based on the following description.\n", instruction_for(section_key, values[0]), use_spk=True)
            elif section_key == "ip":
                add_case(base, audios[0], [], values[2], "Please generate speech based on the following description.\n", instruction_for(section_key, values[0]), zero_spk=True)
            elif section_key == "style":
                add_case(base, audios[0], [], values[1], "Please generate speech based on the following description.\n", instruction_for(section_key, values[0]), zero_spk=True)
            elif section_key == "podcast" and len(audios) >= 3:
                add_case(base, audios[2], audios[:2], values[2], "Please generate speech based on the following description.\n", prompt_text="", use_spk=True)
            elif section_key == "music":
                add_case(base, audios[0], [], " " + values[0], "Please generate music based on the following description.\n")
            elif section_key == "speech_music" and len(audios) >= 2:
                add_case(base, audios[1], [audios[0]], values[2], "Please generate speech based on the following description.\n", instruction_for(section_key, values[0]), use_spk=True)
            elif section_key == "tta":
                add_case(base, audios[0], [], values[0], "Please generate audio events based on given text.\n")
            elif section_key == "speech_sound" and len(audios) >= 2:
                add_case(base, audios[1], [audios[0]], values[2], "Please generate speech based on the following description.\n", instruction_for(section_key, values[0]), use_spk=True)
    return cases


def download_audio(src, root, subdir):
    url = urljoin(ROOT_URL, src)
    out = root / subdir / src.replace("/", "__")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 0:
        return out
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    out.write_bytes(r.content)
    return out


def music_steps_for_case(case, fallback_steps):
    if fallback_steps > 0:
        return fallback_steps
    duration = None
    if case.get("official_info"):
        duration = case["official_info"].get("duration")
    if duration is None:
        match = re.search(r"Duration\s*:\s*([0-9.]+)\s*s", case.get("target_text") or "")
        if match:
            duration = float(match.group(1))
    if duration is None:
        return 200
    return max(1, int(math.ceil(duration / 0.32)))


def decode_params_for_case(case, max_steps, music_steps):
    if case["section_key"] == "tta":
        return {
            "max_decode_steps": max_steps,
            "cfg": 4.5,
            "sigma": 0.3,
            "temperature": 2.5,
        }
    if case["section_key"] == "music":
        return {
            "max_decode_steps": music_steps_for_case(case, music_steps),
            "cfg": 2.0,
            "sigma": 0.25,
            "temperature": 0.0,
        }
    return {
        "max_decode_steps": max_steps,
        "cfg": 2.0,
        "sigma": 0.25,
        "temperature": 0.0,
    }


def apply_podcast_prompt_texts(cases, root):
    prompt_text_path = root / "podcast_prompt_texts.json"
    if not prompt_text_path.exists():
        return cases
    prompt_texts = json.loads(prompt_text_path.read_text())
    for case in cases:
        if case.get("section_key") == "podcast" and prompt_texts.get(case["id"]):
            case["prompt_text"] = prompt_texts[case["id"]]
    return cases


def generate_local(cases, root, max_steps, music_steps, force_generate=False):
    import torch
    from cookbooks.test import MingAudio, clear_mps_cache

    model = MingAudio(device="mps" if torch.backends.mps.is_available() else None)
    for index, case in enumerate(cases, 1):
        out = root / "local" / f"{case['id']}.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not force_generate and out.exists() and out.stat().st_size > 44:
            case["local_path"] = str(out.relative_to(root))
            case["local_info"] = audio_info(out)
            case["ok"] = bool(case["local_info"] and case["local_info"]["duration"] > 0)
            case["elapsed_sec"] = case.get("elapsed_sec")
            case["rtf"] = case.get("rtf")
            case["decode_params"] = {"source": "existing local file; rerun with --force-generate to refresh"}
            continue
        decode_params = decode_params_for_case(case, max_steps, music_steps)
        kwargs = {
            "prompt": case["prompt"],
            "text": case["target_text"],
            "output_wav_path": str(out),
            **decode_params,
        }
        case["decode_params"] = decode_params
        if case.get("instruction"):
            kwargs["instruction"] = case["instruction"]
        if case.get("use_spk_emb"):
            kwargs["use_spk_emb"] = True
        if case.get("use_zero_spk_emb"):
            kwargs["use_zero_spk_emb"] = True
        ref_paths = case.get("ref_paths") or []
        if ref_paths:
            kwargs["prompt_wav_path"] = [str(root / p) for p in ref_paths] if len(ref_paths) > 1 else str(root / ref_paths[0])
        if case.get("prompt_text") is not None:
            kwargs["prompt_text"] = case["prompt_text"]
        print(json.dumps({"event": "start", "index": index, "total": len(cases), "id": case["id"], "decode_params": decode_params}, ensure_ascii=False), flush=True)
        clear_mps_cache()
        started = time.time()
        try:
            with MemorySampler(torch) as memory:
                model.speech_generation(**kwargs)
            elapsed = time.time() - started
            info = audio_info(out)
            case["local_path"] = str(out.relative_to(root))
            case["local_info"] = info
            case["elapsed_sec"] = elapsed
            case["rtf"] = elapsed / info["duration"] if info and info["duration"] else None
            case["peak_memory"] = memory.to_dict()
            case["ok"] = bool(info and info["duration"] > 0)
        except Exception as exc:
            case["ok"] = False
            case["error"] = repr(exc)
        print(json.dumps({"event": "done", "index": index, "total": len(cases), "id": case["id"], "ok": case.get("ok"), "rtf": case.get("rtf"), "peak_memory": case.get("peak_memory")}, ensure_ascii=False), flush=True)
        (root / "results.partial.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2))
        clear_mps_cache()
    return cases


def attach_existing_local(cases, root, max_steps, music_steps):
    for case in cases:
        out = root / "local" / f"{case['id']}.wav"
        if not out.exists() or out.stat().st_size <= 44:
            continue
        case["local_path"] = str(out.relative_to(root))
        case["local_info"] = audio_info(out)
        case["ok"] = bool(case["local_info"] and case["local_info"]["duration"] > 0)
        case["decode_params"] = {"source": "existing local file; rerun without --skip-generate and with --force-generate to refresh"}
    return cases


def render_report(cases, root, max_steps, music_steps, skip_generate=False):
    ok = sum(1 for c in cases if c.get("ok"))
    rtfs = [c["rtf"] for c in cases if isinstance(c.get("rtf"), (int, float))]
    avg_rtf = sum(rtfs) / len(rtfs) if rtfs else None
    avg_rtf_text = f"{avg_rtf:.4f}" if avg_rtf is not None else "N/A"
    peak_mps_driver = max(
        (c.get("peak_memory", {}).get("mps_driver_bytes") or 0 for c in cases),
        default=0,
    )
    peak_rss = max(
        (c.get("peak_memory", {}).get("rss_bytes") or 0 for c in cases),
        default=0,
    )
    latest_local_mtime = max(
        (
            (root / c["local_path"]).stat().st_mtime
            for c in cases
            if c.get("local_path") and (root / c["local_path"]).exists()
        ),
        default=0,
    )
    asr_path = root / "local_asr_validation.json"
    asr_by_id = {}
    asr_summary = None
    if asr_path.exists() and asr_path.stat().st_mtime >= latest_local_mtime:
        asr_summary = json.loads(asr_path.read_text())
        asr_by_id = {item["id"]: item for item in asr_summary.get("results", [])}
    sections = {}
    for case in cases:
        sections.setdefault(case["section"], []).append(case)
    generation_desc = (
        "skip-generate · using existing local files"
        if skip_generate
        else f"官方 cookbook 参数 · speech max_decode_steps={max_steps} · music max_decode_steps={music_steps} · TTA cfg=4.5 sigma=0.3 temperature=2.5"
    )

    def esc(s):
        import html
        return html.escape("" if s is None else str(s))

    def section_label(case):
        return SECTION_TITLES_CN.get(case["section_key"], case["section"])

    asr_summary_html = (
        f'\n      <span>ASR 平均相似度 {asr_summary["avg_similarity"]:.4f}</span>'
        if asr_summary
        else ""
    )
    css = """:root { color-scheme: dark; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
body { margin: 0; background: #101112; color: #eee; }
header { padding: 34px 24px 24px; text-align: center; border-bottom: 1px solid #2a2c30; }
h1 { margin: 0 0 10px; font-size: 32px; }
.subtitle { color: #cbd0d7; font-size: 16px; }
.summary { display: flex; justify-content: center; flex-wrap: wrap; gap: 12px; margin-top: 18px; }
.summary span { background: #202328; border: 1px solid #31343a; border-radius: 999px; padding: 7px 12px; color: #dfe3ea; }
main { max-width: 1320px; margin: 0 auto; padding: 24px; }
.group-title { margin: 34px 0 8px; padding-top: 12px; font-size: 22px; border-top: 1px solid #2a2c30; }
.case { border: 1px solid #2a2c30; border-radius: 8px; background: #151719; margin: 18px 0; padding: 18px; }
.meta, .stats { display: flex; flex-wrap: wrap; gap: 10px; color: #aeb4bd; font-size: 13px; }
.meta span, .stats span { background: #22252a; border-radius: 999px; padding: 4px 9px; }
h3 { margin: 14px 0 8px; font-size: 19px; }
p { color: #cbd0d7; line-height: 1.45; }
.players { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 18px; margin-top: 16px; }
.player h4 { margin: 0 0 8px; color: #aeb4bd; font-size: 13px; text-transform: uppercase; letter-spacing: .08em; }
audio { width: 100%; }
details { margin-top: 14px; color: #aeb4bd; }
pre { white-space: pre-wrap; background: #0f1012; padding: 12px; border-radius: 6px; color: #d9dde3; }
.fail { border-color: #7f3535; }
"""
    html = [f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Ming-omni-tts 官方 Demo 全量试听对比</title>
  <style>{css}</style>
</head>
<body>
  <header>
    <h1>Ming-omni-tts 官方 Demo 全量试听对比</h1>
    <div class="subtitle">本地模型：16.8B-A3B · 设备：MPS · {generation_desc}</div>
    <div class="summary">
      <span>{len(cases)} 条官方生成 Demo</span>
      <span>本地通过 {ok}/{len(cases)}</span>
      <span>平均 RTF {avg_rtf_text}</span>
      <span>峰值 MPS driver {format_bytes(peak_mps_driver)}</span>
      <span>峰值 RSS {format_bytes(peak_rss)}</span>
      <span>官方音频与参考音频来自 xqacmer.github.io</span>{asr_summary_html}
    </div>
  </header>
  <main>"""]
    for section, items in sections.items():
        html.append(f'<h2 class="group-title">{esc(SECTION_TITLES_CN.get(items[0]["section_key"], section))}</h2>')
        for case in items:
            local = case.get("local_info") or {}
            official = case.get("official_info") or {}
            cls = "case" if case.get("ok") else "case fail"
            html.append(f'<article class="{cls}">')
            html.append('<div class="meta">')
            html.append(f'<span>{esc(case["id"])}</span><span>{esc(section_label(case))}</span>')
            html.append('</div>')
            html.append(f'<h3>{esc(case["target_text"][:80])}</h3>')
            html.append(f'<p>{esc(case["target_text"])}</p>')
            html.append('<div class="stats">')
            if official:
                html.append(f'<span>官方 {official["duration"]:.2f}s</span>')
            if local:
                html.append(f'<span>本地 {local["duration"]:.2f}s</span>')
            if case.get("elapsed_sec") is not None:
                html.append(f'<span>生成耗时 {case["elapsed_sec"]:.2f}s</span>')
            if case.get("rtf") is not None:
                html.append(f'<span>RTF {case["rtf"]:.4f}</span>')
            peak_memory = case.get("peak_memory") or {}
            if peak_memory.get("mps_driver"):
                html.append(f'<span>峰值 MPS driver {esc(peak_memory["mps_driver"])}</span>')
            if peak_memory.get("mps_allocated"):
                html.append(f'<span>峰值 MPS allocated {esc(peak_memory["mps_allocated"])}</span>')
            if peak_memory.get("rss"):
                html.append(f'<span>峰值 RSS {esc(peak_memory["rss"])}</span>')
            asr_item = asr_by_id.get(case["id"])
            if asr_item:
                html.append(f'<span>ASR sim {asr_item["similarity"]:.3f}</span>')
            if case.get("error"):
                html.append(f'<span>错误 {esc(case["error"])}</span>')
            html.append('</div><div class="players">')
            for i, ref in enumerate(case.get("ref_paths") or [], 1):
                html.append(f'<div class="player"><h4>参考音频 {i}</h4><audio controls src="{esc(ref)}"></audio></div>')
            html.append(f'<div class="player"><h4>官方 Demo</h4><audio controls src="{esc(case["official_path"])}"></audio></div>')
            if case.get("local_path"):
                html.append(f'<div class="player"><h4>本地 MPS 生成</h4><audio controls src="{esc(case["local_path"])}"></audio></div>')
            html.append('</div>')
            prompt = {
                "prompt": case.get("prompt"),
                "text": case.get("target_text"),
                "instruction": case.get("instruction"),
                "use_spk_emb": case.get("use_spk_emb"),
                "use_zero_spk_emb": case.get("use_zero_spk_emb"),
                "decode_params": case.get("decode_params"),
            }
            html.append(f'<details><summary>生成参数</summary><pre>{esc(json.dumps(prompt, ensure_ascii=False, indent=2))}</pre></details>')
            if asr_item:
                html.append(f'<details><summary>本地 ASR 转写</summary><pre>{esc(asr_item["asr_text"])}</pre></details>')
            html.append('</article>')
    html.append("</main></body></html>")
    (root / "index.html").write_text("\n".join(html))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="benchmarks/ming-official-demo-listening-report")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--music-steps", type=int, default=400, help="official cookbook music max_decode_steps; use 0 to match official demo duration")
    parser.add_argument("--force-generate", action="store_true")
    parser.add_argument("--skip-generate", action="store_true")
    args = parser.parse_args()

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    html = requests.get(ROOT_URL, timeout=30).text
    (root / "official_page.html").write_text(html)
    cases = extract_cases(html)
    for case in cases:
        official = download_audio(case["official_src"], root, "official")
        case["official_path"] = str(official.relative_to(root))
        case["official_info"] = audio_info(official)
        ref_paths = []
        for ref in case["ref_srcs"]:
            ref_path = download_audio(ref, root, "refs")
            ref_paths.append(str(ref_path.relative_to(root)))
        case["ref_paths"] = ref_paths
    apply_podcast_prompt_texts(cases, root)
    if args.skip_generate:
        cases = attach_existing_local(cases, root, args.max_steps, args.music_steps)
    else:
        cases = generate_local(cases, root, args.max_steps, args.music_steps, args.force_generate)
    (root / "results.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2))
    render_report(cases, root, args.max_steps, args.music_steps, skip_generate=args.skip_generate)
    ok = sum(1 for c in cases if c.get("ok"))
    print(json.dumps({"cases": len(cases), "ok": ok, "report": str(root / "index.html")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
