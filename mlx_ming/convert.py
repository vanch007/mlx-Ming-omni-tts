"""Offline weight conversion: HF safetensors -> MLX safetensors.

Reads HF weights via safetensors' numpy backend (no torch dependency at runtime)
and remaps key names to the MLX module layout. Conversion is strict: every
target parameter must have exactly one source, and unmapped sources for a
requested component are reported.

Stage 1 covers the dense LLM (model.* prefix). Flow/VAE mappings are used by
the end-to-end orchestrator; MoE conversion covers the 16.8B-A3B LLM.
"""

import argparse
import glob
import json
import os

import mlx.core as mx


def _load_source(model_dir):
    """Load all model weights into a {name: mx.array} dict.

    Uses mx.load, which handles bfloat16 natively (the numpy safetensors backend
    cannot represent bf16). Merges shards when the model is sharded.
    """
    single = os.path.join(model_dir, "model.safetensors")
    if os.path.exists(single):
        return mx.load(single)

    shards = sorted(glob.glob(os.path.join(model_dir, "model-*-of-*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No safetensors found in {model_dir}")
    merged = {}
    for s in shards:
        merged.update(mx.load(s))
    return merged


def llm_key_map(num_layers):
    """Map MLX Qwen2 param names -> HF source key names (dense LLM).

    HF layout nests the trunk under `model.model.*` with `model.lm_head`.
    """
    m = {
        "model.embed_tokens.weight": "model.model.embed_tokens.weight",
        "model.norm.weight": "model.model.norm.weight",
        "lm_head.weight": "model.lm_head.weight",
    }
    for i in range(num_layers):
        src = f"model.model.layers.{i}"
        dst = f"model.layers.{i}"
        for proj in ("q_proj", "k_proj", "v_proj"):
            m[f"{dst}.self_attn.{proj}.weight"] = f"{src}.self_attn.{proj}.weight"
            m[f"{dst}.self_attn.{proj}.bias"] = f"{src}.self_attn.{proj}.bias"
        m[f"{dst}.self_attn.o_proj.weight"] = f"{src}.self_attn.o_proj.weight"
        for proj in ("gate_proj", "up_proj", "down_proj"):
            m[f"{dst}.mlp.{proj}.weight"] = f"{src}.mlp.{proj}.weight"
        m[f"{dst}.input_layernorm.weight"] = f"{src}.input_layernorm.weight"
        m[f"{dst}.post_attention_layernorm.weight"] = f"{src}.post_attention_layernorm.weight"
    return m


def convert_llm(model_dir, num_layers, dtype=mx.float32):
    """Convert dense LLM weights. Returns {mlx_param_name: mx.array}.

    Strict: raises if any mapped source key is missing.
    """
    src = _load_source(model_dir)
    available = set(src.keys())
    key_map = llm_key_map(num_layers)

    missing = [s for s in key_map.values() if s not in available]
    if missing:
        raise KeyError(f"{len(missing)} source keys missing, e.g. {missing[:5]}")

    out = {}
    for dst, s in key_map.items():
        out[dst] = src[s].astype(dtype)
    return out


def convert_by_prefix(model_dir, prefix, mlx_param_names, dtype=mx.float32):
    """Convert weights whose checkpoint names are `{prefix}.{mlx_param_name}`.

    Used for FlowLoss / Aggregator / heads, where the MLX module param names
    match the checkpoint 1:1 under a fixed prefix. mlx_param_names is the set of
    parameter names the MLX module exposes (non-buffer). Strict: every requested
    name must exist in the checkpoint.
    """
    src = _load_source(model_dir)
    available = set(src.keys())
    out = {}
    missing = []
    for name in mlx_param_names:
        key = f"{prefix}.{name}"
        if key not in available:
            missing.append(key)
            continue
        out[name] = src[key].astype(dtype)
    if missing:
        raise KeyError(f"{len(missing)} source keys missing under '{prefix}', e.g. {missing[:5]}")
    return out


def moe_key_map(cfg):
    """Map MLX BailingMoeForCausalLM param names -> HF checkpoint keys.

    HF nests the trunk under `model.model.*` with `model.lm_head`. Routed
    experts are stored per-index in HF and stacked into 3 MLX tensors per layer.
    """
    n_layers = cfg["num_hidden_layers"]
    n_experts = cfg["num_experts"]
    has_shared = bool(cfg.get("num_shared_experts"))
    use_qkv_bias = cfg.get("use_qkv_bias", False)
    use_bias = cfg.get("use_bias", False)

    m = {
        "model.word_embeddings.weight": "model.model.word_embeddings.weight",
        "model.norm.weight": "model.model.norm.weight",
        "lm_head.weight": "model.lm_head.weight",
    }
    for i in range(n_layers):
        src = f"model.model.layers.{i}"
        dst = f"model.layers.{i}"
        m[f"{dst}.input_layernorm.weight"] = f"{src}.input_layernorm.weight"
        m[f"{dst}.post_attention_layernorm.weight"] = f"{src}.post_attention_layernorm.weight"
        m[f"{dst}.attention.query_key_value.weight"] = f"{src}.attention.query_key_value.weight"
        m[f"{dst}.attention.dense.weight"] = f"{src}.attention.dense.weight"
        if use_qkv_bias:
            m[f"{dst}.attention.query_key_value.bias"] = f"{src}.attention.query_key_value.bias"
        if use_bias:
            m[f"{dst}.attention.dense.bias"] = f"{src}.attention.dense.bias"
        m[f"{dst}.mlp.gate.weight"] = f"{src}.mlp.gate.weight"
        m[f"{dst}.mlp.experts_gate_proj_weight"] = [
            f"{src}.mlp.experts.{e}.gate_proj.weight" for e in range(n_experts)
        ]
        m[f"{dst}.mlp.experts_up_proj_weight"] = [
            f"{src}.mlp.experts.{e}.up_proj.weight" for e in range(n_experts)
        ]
        m[f"{dst}.mlp.experts_down_proj_weight"] = [
            f"{src}.mlp.experts.{e}.down_proj.weight" for e in range(n_experts)
        ]
        if has_shared:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                m[f"{dst}.mlp.shared_experts.{proj}.weight"] = f"{src}.mlp.shared_experts.{proj}.weight"
    return m


def convert_moe(model_dir, cfg, dtype=mx.bfloat16):
    """Convert MoE LLM weights. Returns {mlx_param_name: mx.array}. Strict."""
    src = _load_source(model_dir)
    available = set(src.keys())
    key_map = moe_key_map(cfg)
    source_keys = []
    for value in key_map.values():
        source_keys.extend(value if isinstance(value, list) else [value])
    missing = [s for s in source_keys if s not in available]
    if missing:
        raise KeyError(f"{len(missing)} MoE source keys missing, e.g. {missing[:5]}")
    out = {}
    for dst, s in key_map.items():
        if isinstance(s, list):
            out[dst] = mx.stack([src[key].astype(dtype) for key in s], axis=0)
        else:
            out[dst] = src[s].astype(dtype)
    return out


def convert_vae(model_dir, mlx_param_names, dtype=mx.float32):
    """Convert AudioVAE weights (audio.* prefix).

    Names match the checkpoint 1:1 except the ISTFT head linear, which is
    `decoder.head.out.*` in the checkpoint vs `decoder.head_out.*` in MLX (the
    rest of the head is a numpy buffer). Strict on the mapped set.
    """
    src = _load_source(model_dir)
    available = set(src.keys())
    out = {}
    missing = []
    for name in mlx_param_names:
        if name == "decoder.head_out.weight":
            key = "audio.decoder.head.out.weight"
        elif name == "decoder.head_out.bias":
            key = "audio.decoder.head.out.bias"
        else:
            key = f"audio.{name}"
        if key not in available:
            missing.append(key)
            continue
        out[name] = src[key].astype(dtype)
    if missing:
        raise KeyError(f"{len(missing)} VAE source keys missing, e.g. {missing[:5]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--component", default="llm", choices=["llm", "moe"])
    ap.add_argument("--num-layers", type=int, default=24)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    args = ap.parse_args()

    dtype = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}[args.dtype]
    if args.component == "llm":
        weights = convert_llm(args.model_dir, args.num_layers, dtype)
    elif args.component == "moe":
        with open(os.path.join(args.model_dir, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)["llm_config"]
        weights = convert_moe(args.model_dir, cfg, dtype)
    mx.save_safetensors(args.out, weights)
    print(f"saved {len(weights)} tensors -> {args.out}")


if __name__ == "__main__":
    main()
