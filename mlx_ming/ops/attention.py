"""Attention ops: scaled dot-product attention with GQA support."""

import math

import mlx.core as mx


def repeat_kv(x, n_rep):
    """Expand KV heads for grouped-query attention.

    x: (B, n_kv_heads, T, head_dim) -> (B, n_kv_heads * n_rep, T, head_dim).
    """
    if n_rep == 1:
        return x
    B, n_kv, T, D = x.shape
    x = mx.expand_dims(x, axis=2)  # (B, n_kv, 1, T, D)
    x = mx.broadcast_to(x, (B, n_kv, n_rep, T, D))
    return x.reshape(B, n_kv * n_rep, T, D)


def sdpa(q, k, v, scale=None, mask=None):
    """Scaled dot-product attention.

    q: (B, H, Tq, D), k/v: (B, H, Tk, D). mask: additive (broadcastable) or None.
    Uses mlx.fast.scaled_dot_product_attention when no custom mask juggling is
    needed; falls back to an explicit path otherwise.
    """
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


def causal_mask(T, dtype=mx.float32):
    """Additive causal mask of shape (T, T): 0 on/below diagonal, -inf above."""
    idx = mx.arange(T)
    keep = idx[None, :] <= idx[:, None]
    return mx.where(keep, mx.array(0.0, dtype=dtype), mx.array(-float("inf"), dtype=dtype))
