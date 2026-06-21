"""End-to-end MLX text-to-speech pipeline entry point.

Mirrors the relevant parts of cookbooks/test.py: load tokenizer, build the MLX
model, run generation, write a 44.1kHz wav.
"""

import argparse
import json
import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import mlx.core as mx
from transformers import AutoTokenizer

from mlx_ming.config import load_config, get_llm_config
from mlx_ming.models.bailingmm import BailingMM
from mlx_ming.bridge.speaker import SpeakerEmbedder


def resolve_dtype(model_dir, dtype="auto"):
    """Resolve compute/load dtype. MoE defaults to bf16 to fit comfortably."""
    if dtype != "auto":
        return {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}[dtype]
    llm_cfg = get_llm_config(load_config(model_dir))
    return mx.bfloat16 if llm_cfg.get("num_experts") else mx.float32


def dtype_name(dtype):
    return {
        mx.float32: "float32",
        mx.float16: "float16",
        mx.bfloat16: "bfloat16",
    }.get(dtype, str(dtype))


def metadata_path(model_dir):
    return os.path.join(model_dir, "mlx_model_config.json")


def load_mlx_metadata(model_dir):
    path = metadata_path(model_dir)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class MingMLX:
    def __init__(self, model_dir, dtype="auto"):
        self.model_dir = model_dir
        metadata = load_mlx_metadata(model_dir)
        if dtype == "auto" and metadata is not None:
            dtype = metadata.get("dtype", dtype)
        self.dtype = resolve_dtype(model_dir, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.model = BailingMM(model_dir, self.tokenizer)
        if metadata is not None:
            weights_file = metadata.get("weights_file", "mlx_weights.safetensors")
            self.model.load_mlx_weights(os.path.join(model_dir, weights_file))
        else:
            self.model.load_all_weights(dtype=self.dtype)
        self.sample_rate = self.model.atc.get("sample_rate", 44100)
        campplus = os.path.join(model_dir, "campplus.onnx")
        self.speaker = SpeakerEmbedder(campplus) if os.path.exists(campplus) else None

    def _pad_prompt_waveform(self, waveform):
        pad_align = int(1 / 12.5 * self.model.patch_size * self.sample_rate)
        new_len = (waveform.shape[-1] + pad_align - 1) // pad_align * pad_align
        if new_len == waveform.shape[-1]:
            return waveform
        padded = np.zeros((waveform.shape[0], new_len), dtype=np.float32)
        padded[:, : waveform.shape[-1]] = waveform
        return padded

    def _as_mono_waveform(self, prompt_waveform):
        wav = np.asarray(prompt_waveform, dtype=np.float32)
        if wav.ndim == 1:
            wav = wav[None, :]
        elif wav.ndim == 2 and wav.shape[0] != 1:
            wav = wav.mean(axis=0, keepdims=True)
        return wav

    def _resample_torch(self, waveform, orig_sr, target_sr):
        import torch

        tensor = torch.from_numpy(np.asarray(waveform, dtype=np.float32))
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        if orig_sr == target_sr:
            return tensor
        import torchaudio

        return torchaudio.transforms.Resample(orig_freq=orig_sr, new_freq=target_sr)(tensor)

    def generate(self, prompt, text, prompt_waveform=None, prompt_sample_rate=None,
                 prompt_text=None, **kwargs):
        spk_emb = None
        prompt_waveform_mx = None
        if prompt_waveform is not None and self.speaker is not None:
            prompt_sample_rate = prompt_sample_rate or self.sample_rate
            speaker_waveform = self._resample_torch(prompt_waveform, prompt_sample_rate, 16000)
            spk_emb = [self.speaker(speaker_waveform)]

        if prompt_waveform is not None and prompt_text is not None:
            prompt_sample_rate = prompt_sample_rate or self.sample_rate
            if prompt_sample_rate != self.sample_rate:
                model_waveform = self._resample_torch(
                    prompt_waveform, prompt_sample_rate, self.sample_rate
                ).numpy()
            else:
                model_waveform = self._as_mono_waveform(prompt_waveform)
            model_waveform = self._pad_prompt_waveform(model_waveform)
            prompt_waveform_mx = mx.array(model_waveform)

        wav = self.model.generate(
            prompt, text, spk_emb=spk_emb, prompt_waveform=prompt_waveform_mx,
            prompt_text=prompt_text, **kwargs
        )
        return np.asarray(wav, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="inclusionAI/Ming-omni-tts-0.5B")
    ap.add_argument("--prompt", default="Please synthesize the following text.")
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", default="output/mlx_out.wav")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    args = ap.parse_args()

    import soundfile as sf

    ming = MingMLX(args.model_dir, dtype=args.dtype)
    wav = ming.generate(args.prompt, args.text, max_decode_steps=args.max_steps,
                        cfg=args.cfg, noise_seed=args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    sf.write(args.out, wav, ming.sample_rate)
    print(f"wrote {len(wav)} samples @ {ming.sample_rate}Hz -> {args.out}")


if __name__ == "__main__":
    main()
