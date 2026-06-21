#!/usr/bin/env python3
"""Run MLX on the 96 official-demo cases and render an MPS/MLX listening report."""

import argparse
import copy
import html
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlx_ming.pipeline import MingMLX  # noqa: E402
from scripts.official_demo_full_report import (  # noqa: E402
    SECTION_TITLES_CN,
    apply_podcast_prompt_texts,
    audio_info,
    decode_params_for_case,
    extract_cases,
    format_bytes,
)


BASE_CAPTION_TEMPLATE = {
    "audio_sequence": [
        {
            "序号": 1,
            "说话人": "speaker_1",
            "方言": None,
            "风格": None,
            "语速": None,
            "基频": None,
            "音量": None,
            "情感": None,
            "BGM": {
                "Genre": None,
                "Mood": None,
                "Instrument": None,
                "Theme": None,
                "ENV": None,
                "SNR": None,
            },
            "IP": None,
        }
    ]
}


class RSSSampler:
    def __init__(self, interval=0.05):
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.peak_rss = None
        try:
            import psutil

            self._process = psutil.Process()
        except Exception:
            self._process = None

    def _sample_once(self):
        if self._process is None:
            return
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
            "rss_bytes": self.peak_rss,
            "rss": format_bytes(self.peak_rss),
            "sampling_interval_sec": self.interval,
        }


def create_instruction(user_input):
    new_caption = copy.deepcopy(BASE_CAPTION_TEMPLATE)
    target = new_caption["audio_sequence"][0]
    for key, value in user_input.items():
        if key in target:
            target[key] = value
    if target["BGM"].get("SNR") is not None:
        order = ["序号", "说话人", "BGM", "情感", "方言", "风格", "语速", "基频", "音量", "IP"]
        new_caption["audio_sequence"][0] = {k: target[k] for k in order if k in target}
    return json.dumps(new_caption, ensure_ascii=False)


def load_cases(mps_root):
    results_path = mps_root / "results.json"
    if results_path.exists():
        return json.loads(results_path.read_text())
    page_path = mps_root / "official_page.html"
    if not page_path.exists():
        raise FileNotFoundError(f"Missing {results_path} and {page_path}")
    cases = extract_cases(page_path.read_text())
    apply_podcast_prompt_texts(cases, mps_root)
    return cases


def load_prompt_waveforms(case, mps_root, sample_rate):
    ref_paths = case.get("ref_paths") or []
    if not ref_paths:
        return None
    waves = []
    for rel in ref_paths:
        wav, sr = sf.read(mps_root / rel, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != sample_rate:
            try:
                import torchaudio
                import torch

                tensor = torch.from_numpy(wav).unsqueeze(0)
                wav = torchaudio.transforms.Resample(orig_freq=sr, new_freq=sample_rate)(tensor).squeeze(0).numpy()
            except Exception as exc:
                raise RuntimeError(f"Need torchaudio to resample {rel} from {sr} to {sample_rate}") from exc
        waves.append(wav.astype(np.float32, copy=False))
    return np.concatenate(waves)


def generate_mlx(cases, mps_root, out_root, model_dir, max_steps, music_steps, dtype, force=False):
    runner = MingMLX(model_dir, dtype=dtype)
    (out_root / "mlx").mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(cases, 1):
        out = out_root / "mlx" / f"{case['id']}.wav"
        if not force and out.exists() and out.stat().st_size > 44:
            case["mlx_path"] = str(out.relative_to(out_root))
            case["mlx_info"] = audio_info(out)
            case["mlx_ok"] = bool(case["mlx_info"] and case["mlx_info"]["duration"] > 0)
            continue

        decode_params = decode_params_for_case(case, max_steps, music_steps)
        instruction = create_instruction(case["instruction"]) if case.get("instruction") else None
        needs_prompt_waveform = case.get("use_spk_emb") or case.get("prompt_text") is not None
        prompt_waveform = load_prompt_waveforms(case, mps_root, runner.sample_rate) if needs_prompt_waveform else None

        print(json.dumps({
            "event": "mlx_start",
            "index": index,
            "total": len(cases),
            "id": case["id"],
            "decode_params": decode_params,
        }, ensure_ascii=False), flush=True)
        started = time.time()
        try:
            with RSSSampler() as memory:
                wav = runner.generate(
                    case["prompt"],
                    case["target_text"],
                    prompt_waveform=prompt_waveform,
                    prompt_sample_rate=runner.sample_rate,
                    prompt_text=case.get("prompt_text"),
                    instruction=instruction,
                    use_zero_spk_emb=case.get("use_zero_spk_emb", False),
                    **decode_params,
                )
                mx.eval()
            elapsed = time.time() - started
            sf.write(out, np.asarray(wav, dtype=np.float32), runner.sample_rate, subtype="PCM_16")
            info = audio_info(out)
            case["mlx_path"] = str(out.relative_to(out_root))
            case["mlx_info"] = info
            case["mlx_elapsed_sec"] = elapsed
            case["mlx_rtf"] = elapsed / info["duration"] if info and info["duration"] else None
            case["mlx_peak_memory"] = memory.to_dict()
            case["mlx_decode_params"] = decode_params
            case["mlx_ok"] = bool(info and info["duration"] > 0)
        except Exception as exc:
            case["mlx_ok"] = False
            case["mlx_error"] = repr(exc)
            case["mlx_traceback"] = traceback.format_exc()
        print(json.dumps({
            "event": "mlx_done",
            "index": index,
            "total": len(cases),
            "id": case["id"],
            "ok": case.get("mlx_ok"),
            "rtf": case.get("mlx_rtf"),
            "error": case.get("mlx_error"),
        }, ensure_ascii=False), flush=True)
        (out_root / "mlx_results.partial.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2))
    return cases


def relpath_from_report(path):
    return "../" + path


def render_compare(cases, mps_root, out_root, skip_generate=False):
    report_dir = out_root / "mlx-vs-mps"
    report_dir.mkdir(parents=True, exist_ok=True)
    mps_ok = sum(1 for c in cases if c.get("ok"))
    mlx_ok = sum(1 for c in cases if c.get("mlx_ok"))
    mps_rtfs = [c["rtf"] for c in cases if isinstance(c.get("rtf"), (int, float))]
    mlx_rtfs = [c["mlx_rtf"] for c in cases if isinstance(c.get("mlx_rtf"), (int, float))]
    mps_avg = sum(mps_rtfs) / len(mps_rtfs) if mps_rtfs else None
    mlx_avg = sum(mlx_rtfs) / len(mlx_rtfs) if mlx_rtfs else None
    peak_mps_driver = max((c.get("peak_memory", {}).get("mps_driver_bytes") or 0 for c in cases), default=0)
    peak_mlx_rss = max((c.get("mlx_peak_memory", {}).get("rss_bytes") or 0 for c in cases), default=0)
    mps_avg_text = f"{mps_avg:.4f}" if mps_avg is not None else "N/A"
    mlx_avg_text = f"{mlx_avg:.4f}" if mlx_avg is not None else "N/A"
    sections = {}
    for case in cases:
        sections.setdefault(case["section"], []).append(case)

    def esc(value):
        return html.escape("" if value is None else str(value))

    def seconds(info):
        return f'{info["duration"]:.2f}s' if info else "N/A"

    css = """:root{color-scheme:dark;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
body{margin:0;background:#101112;color:#eee}header{padding:30px 24px 22px;text-align:center;border-bottom:1px solid #2a2c30}
h1{margin:0 0 10px;font-size:30px}.subtitle{color:#cbd0d7}.summary{display:flex;justify-content:center;flex-wrap:wrap;gap:10px;margin-top:16px}
.summary span,.stats span,.meta span{background:#22252a;border:1px solid #31343a;border-radius:999px;padding:5px 10px;color:#dfe3ea}
main{max-width:1500px;margin:0 auto;padding:22px}.group-title{margin:32px 0 8px;padding-top:12px;border-top:1px solid #2a2c30}
.case{border:1px solid #2a2c30;border-radius:8px;background:#151719;margin:16px 0;padding:16px}.fail{border-color:#7f3535}
.meta,.stats{display:flex;flex-wrap:wrap;gap:8px;color:#aeb4bd;font-size:13px}h3{margin:12px 0 8px;font-size:18px}p{color:#cbd0d7;line-height:1.45}
.players{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin-top:14px}.player h4{margin:0 0 7px;color:#aeb4bd;font-size:12px;text-transform:uppercase;letter-spacing:.08em}
audio{width:100%}details{margin-top:12px;color:#aeb4bd}pre{white-space:pre-wrap;background:#0f1012;padding:10px;border-radius:6px;color:#d9dde3}
"""
    html_out = [f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ming-omni-tts MLX vs MPS 96 cases 试听对比</title><style>{css}</style></head><body>
<header><h1>Ming-omni-tts MLX vs MPS 96 cases 试听对比</h1>
<div class="subtitle">16.8B-A3B · 官方 Demo / 本地 MPS / 本地 MLX 三方试听 · {'复用已有 MLX 文件' if skip_generate else '本次生成 MLX 文件'}</div>
<div class="summary"><span>Cases {len(cases)}</span><span>MPS 通过 {mps_ok}/{len(cases)}</span><span>MLX 通过 {mlx_ok}/{len(cases)}</span>
<span>MPS 平均 RTF {mps_avg_text}</span><span>MLX 平均 RTF {mlx_avg_text}</span>
<span>MPS 峰值 driver {format_bytes(peak_mps_driver)}</span><span>MLX 峰值 RSS {format_bytes(peak_mlx_rss)}</span></div></header><main>"""]

    for section, items in sections.items():
        title = SECTION_TITLES_CN.get(items[0]["section_key"], section)
        html_out.append(f'<h2 class="group-title">{esc(title)}</h2>')
        for case in items:
            cls = "case" if case.get("ok") and case.get("mlx_ok") else "case fail"
            html_out.append(f'<article class="{cls}"><div class="meta"><span>{esc(case["id"])}</span><span>{esc(title)}</span></div>')
            html_out.append(f'<h3>{esc(case["target_text"][:90])}</h3><p>{esc(case["target_text"])}</p><div class="stats">')
            html_out.append(f'<span>官方 {seconds(case.get("official_info"))}</span>')
            html_out.append(f'<span>MPS {seconds(case.get("local_info"))}</span>')
            html_out.append(f'<span>MLX {seconds(case.get("mlx_info"))}</span>')
            if case.get("rtf") is not None:
                html_out.append(f'<span>MPS RTF {case["rtf"]:.4f}</span>')
            if case.get("mlx_rtf") is not None:
                html_out.append(f'<span>MLX RTF {case["mlx_rtf"]:.4f}</span>')
            if case.get("mlx_peak_memory", {}).get("rss"):
                html_out.append(f'<span>MLX RSS {esc(case["mlx_peak_memory"]["rss"])}</span>')
            if case.get("mlx_error"):
                html_out.append(f'<span>MLX 错误 {esc(case["mlx_error"])}</span>')
            html_out.append('</div><div class="players">')
            for i, ref in enumerate(case.get("ref_paths") or [], 1):
                html_out.append(f'<div class="player"><h4>参考音频 {i}</h4><audio controls src="{esc(relpath_from_report(ref))}"></audio></div>')
            html_out.append(f'<div class="player"><h4>官方 Demo</h4><audio controls src="{esc(relpath_from_report(case["official_path"]))}"></audio></div>')
            if case.get("local_path"):
                html_out.append(f'<div class="player"><h4>本地 MPS</h4><audio controls src="{esc(relpath_from_report(case["local_path"]))}"></audio></div>')
            if case.get("mlx_path"):
                html_out.append(f'<div class="player"><h4>本地 MLX</h4><audio controls src="{esc(relpath_from_report(case["mlx_path"]))}"></audio></div>')
            params = {
                "prompt": case.get("prompt"),
                "text": case.get("target_text"),
                "instruction": case.get("instruction"),
                "mps_decode_params": case.get("decode_params"),
                "mlx_decode_params": case.get("mlx_decode_params"),
            }
            html_out.append(f'</div><details><summary>参数</summary><pre>{esc(json.dumps(params, ensure_ascii=False, indent=2))}</pre></details></article>')
            if case.get("mlx_traceback"):
                html_out.append(f'<details><summary>MLX traceback</summary><pre>{esc(case["mlx_traceback"])}</pre></details>')
    html_out.append("</main></body></html>")
    (report_dir / "index.html").write_text("\n".join(html_out))
    return report_dir / "index.html"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mps-root", default="benchmarks/ming-official-demo-listening-report-fixed")
    parser.add_argument("--out-root", default="benchmarks/ming-official-demo-listening-report-fixed")
    parser.add_argument("--model-dir", default="mlx_models/Ming-omni-tts-16.8B-A3B-bf16")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--music-steps", type=int, default=400)
    parser.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--force-generate", action="store_true")
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="debug: only process the first N cases")
    parser.add_argument("--case-id", default=None, help="debug: only process one case id")
    args = parser.parse_args()

    mps_root = Path(args.mps_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    cases = load_cases(mps_root)
    apply_podcast_prompt_texts(cases, mps_root)
    if args.case_id:
        cases = [case for case in cases if case["id"] == args.case_id]
        if not cases:
            raise SystemExit(f"case id not found: {args.case_id}")
    if args.limit:
        cases = cases[: args.limit]
    if args.skip_generate:
        for case in cases:
            out = out_root / "mlx" / f"{case['id']}.wav"
            if out.exists() and out.stat().st_size > 44:
                case["mlx_path"] = str(out.relative_to(out_root))
                case["mlx_info"] = audio_info(out)
                case["mlx_ok"] = bool(case["mlx_info"] and case["mlx_info"]["duration"] > 0)
    else:
        cases = generate_mlx(cases, mps_root, out_root, args.model_dir, args.max_steps, args.music_steps, args.dtype, force=args.force_generate)
    (out_root / "mlx_results.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2))
    report = render_compare(cases, mps_root, out_root, skip_generate=args.skip_generate)
    print(json.dumps({"cases": len(cases), "mlx_ok": sum(1 for c in cases if c.get("mlx_ok")), "report": str(report)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
