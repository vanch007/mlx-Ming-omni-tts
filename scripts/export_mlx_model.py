#!/usr/bin/env python3
"""Export Ming-omni-tts checkpoints to directly loadable MLX model folders."""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlx_ming.models.bailingmm import BailingMM  # noqa: E402
from mlx_ming.pipeline import dtype_name, resolve_dtype  # noqa: E402


COPY_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "campplus.onnx",
    "README.md",
]


def copy_runtime_files(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for name in COPY_FILES:
        src_path = src / name
        if src_path.exists():
            shutil.copy2(src_path, dst / name)


def export_model(source_dir, output_dir, dtype="auto", force=False):
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    weights_path = output_dir / "mlx_weights.safetensors"
    metadata_path = output_dir / "mlx_model_config.json"
    if weights_path.exists() and not force:
        raise FileExistsError(f"{weights_path} exists; pass --force to overwrite")

    started = time.time()
    copy_runtime_files(source_dir, output_dir)
    resolved_dtype = resolve_dtype(str(source_dir), dtype)
    tokenizer = AutoTokenizer.from_pretrained(str(source_dir), trust_remote_code=True)
    model = BailingMM(str(source_dir), tokenizer)
    model.load_all_weights(dtype=resolved_dtype)
    mx.eval(model.parameters())

    weights = dict(tree_flatten(model.parameters()))
    tmp_path = output_dir / "mlx_weights.tmp.safetensors"
    if tmp_path.exists():
        tmp_path.unlink()
    mx.save_safetensors(str(tmp_path), weights)
    os.replace(tmp_path, weights_path)

    metadata = {
        "format": "mlx_ming_preconverted_v1",
        "source_dir": str(source_dir),
        "weights_file": weights_path.name,
        "dtype": dtype_name(resolved_dtype),
        "tensor_count": len(weights),
        "created_unix": time.time(),
        "elapsed_sec": time.time() - started,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(json.dumps({
        "output_dir": str(output_dir),
        "weights": str(weights_path),
        "metadata": str(metadata_path),
        "tensor_count": len(weights),
        "elapsed_sec": metadata["elapsed_sec"],
    }, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", default="inclusionAI/Ming-omni-tts-16.8B-A3B")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    export_model(
        args.source_dir,
        args.output_dir,
        dtype=args.dtype,
        force=args.force,
    )


if __name__ == "__main__":
    main()
