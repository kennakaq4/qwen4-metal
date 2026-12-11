#!/usr/bin/env python3
"""Comprehensive contract & integration test suite for q4engine (Qwen4-35B-A3B Metal engine).

Self-contained (stdlib + numpy only; cross-checks against mlx if installed, and
automatically runs the official oMLX contract fixture if available):
  1. Official oMLX Qwen4 contract fixture (28 tensors across 3 chunks, --ple-ssd & --ple-ram)
  2. Dual checkpoint layout parity: canonical oQ4e-mtp (zero-centered, shards.*) vs
     mlx-lm -4bit-text (ones-centered, stacked block_inject_weight, per-head ngram_embedding.N)
  3. MLX affine quantized kernel parity across 3/4/6/8-bit, mixed-precision, T=1/4/32, PLE SSD
  4. Lightning MTP speculative decoding token-for-token exactness (--mtp vs --no-mtp)
     under both low-acceptance (rollback-heavy) and high-acceptance (multi-token) regimes
  5. Tiered SSD hybrid prefix cache exactness (exact prompt repeat + 64-token block hit)
  6. Native BPE tokenizer + HTTP/1.1 SSE server (/health, /v1/models, /v1/chat/completions, /v1/messages)
  7. Streaming UTF-8 multi-byte buffering (split Japanese/emoji across tokens + EOF flush)
  8. Thinking mode (<think>...</think>) & Tool Calling (<tool_call>...</tool_call>) on OpenAI & Anthropic
  9. CORS preflight & concurrent non-blocking /health + /v1/models during active inference
 10. Sampling fixes (top_k=0 top_p, min_p, repetition/presence/frequency penalties + MTP parity)
 11. config.json top-level root["mtp"] parsing
 12. SSD Prefix Cache LRU capacity cap (--cache-max-gb + mtime touch on hit)
 13. Batched MoE cross-token grouping exact FP32 parity (T=4, T=8 vs T=1 on 4-bit & 8-bit)
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "q4engine"
DEFAULT_OMLX_FIXTURE = Path("./tests/fixtures/omlx_qwen4")

try:
    import mlx.core as mx  # type: ignore

    HAS_MLX = True
except Exception:
    HAS_MLX = False


# ---------------------------------------------------------------------------
# Pure-Python Safetensors writer & MLX-compatible affine quantizer (zero extra deps)
# ---------------------------------------------------------------------------

_NP_TO_ST_DTYPE = {
    np.dtype(np.float32): "F32",
    np.dtype(np.float16): "F16",
    np.dtype(np.int64): "I64",
    np.dtype(np.int32): "I32",
    np.dtype(np.uint32): "U32",
    np.dtype(np.uint16): "U16",
    np.dtype(np.uint8): "U8",
}


def save_safetensors(tensors: dict[str, np.ndarray], path: Path, bf16_keys: set[str] | None = None) -> None:
    bf16_keys = bf16_keys or set()
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for k in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[k])
        if k in bf16_keys:
            assert arr.dtype == np.float32
            u32 = arr.view(np.uint32)
            # round-to-nearest-even FP32 -> BF16
            lsb = (u32 >> 16) & np.uint32(1)
            bf16 = ((u32 + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)
            raw = bf16.tobytes()
            dtype_str = "BF16"
        else:
            raw = arr.tobytes()
            dtype_str = _NP_TO_ST_DTYPE[arr.dtype]
        end = offset + len(raw)
        header[k] = {"dtype": dtype_str, "shape": list(arr.shape), "data_offsets": [offset, end]}
        blobs.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header with spaces to 8-byte alignment (matches HF safetensors)
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def quantize_mlx_affine(w: np.ndarray, bits: int, group_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack FP32 tensor (2D or 3D) into exact MLX LSB-first uint32 affine quantized format.

    Returns (packed_u32, scales_f32, biases_f32, dequantized_f32).
    Uses mlx.core.quantize when available so our engine is verified directly against MLX.
    """
    wf = np.ascontiguousarray(w.astype(np.float32))
    if HAS_MLX:
        qw, sc, bi = mx.quantize(mx.array(wf), group_size=group_size, bits=bits)
        dq = mx.dequantize(qw, sc, bi, group_size=group_size, bits=bits).astype(mx.float32)
        return (
            np.array(qw, dtype=np.uint32),
            np.array(sc.astype(mx.float32)),
            np.array(bi.astype(mx.float32)),
            np.array(dq, dtype=np.float32),
        )

    orig_shape = wf.shape
    K = orig_shape[-1]
    assert K % group_size == 0
    rows = int(np.prod(orig_shape[:-1]))
    ng = K // group_size
    g = wf.reshape(rows, ng, group_size)
    wmin = g.min(axis=-1, keepdims=True)
    wmax = g.max(axis=-1, keepdims=True)
    max_q = float((1 << bits) - 1)
    scale = np.where(wmax > wmin, (wmax - wmin) / max_q, np.float32(1.0)).astype(np.float32)
    bias = wmin.astype(np.float32)
    q = np.clip(np.round((g - bias) / scale), 0, max_q).astype(np.uint32)
    dq = (q.astype(np.float32) * scale + bias).reshape(orig_shape).astype(np.float32)

    q_flat = q.reshape(rows, K)
    packed_cols = (K * bits) // 32
    packed = np.zeros((rows, packed_cols), dtype=np.uint32)
    for k in range(K):
        bit_pos = k * bits
        word_idx = bit_pos >> 5
        bit_off = bit_pos & 31
        packed[:, word_idx] |= (q_flat[:, k] << np.uint32(bit_off))
        if bit_off + bits > 32:
            packed[:, word_idx + 1] |= (q_flat[:, k] >> np.uint32(32 - bit_off))

    out_w_shape = orig_shape[:-1] + (packed_cols,)
    out_sb_shape = orig_shape[:-1] + (ng,)
    return (
        packed.reshape(out_w_shape),
        scale.reshape(out_sb_shape),
        bias.reshape(out_sb_shape),
        dq,
    )


def run_engine(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(BIN), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


# ---------------------------------------------------------------------------
# Synthetic Mini-Qwen4 Model Builder (with PLE, GDN, QSA, MoE, Lightning MTP)
# ---------------------------------------------------------------------------

def make_mini_qwen4_config(vocab_size: int = 64, hidden_size: int = 32) -> dict[str, Any]:
    return {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": hidden_size,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000.0,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 3,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "norm_topk_prob": True,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "rms_norm_eps": 1e-6,
            "vocab_size": vocab_size,
            "max_position_embeddings": 256,
            "hc_count": 2,
            "hc_lowrank": 8,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "qwen_sparse_attention",
                "linear_attention",
            ],
            "full_attention_interval": 4,
            "indexer_n_heads": 2,
            "indexer_head_dim": 8,
            "indexer_compress_ratio": 2,
            "indexer_block_topk": 4,
            "ple_layer_ids": [2],  # 1-indexed -> layer 1
            "ple_embed_dim": 128,  # 4 heads * 32-dim (divisible by gs=32!)
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 40,
            "ple_conv_kernel_size": 3,
            "seed": 42,
            "eos_token_id": 63,
            "tie_word_embeddings": False,
        },
        "mtp": {
            "num_hidden_layers": 1,
            "num_experts": 4,
        },
    }


def build_mini_tokenizer_json(vocab_size: int = 64) -> dict[str, Any]:
    # ASCII printable characters + special Qwen ChatML tokens
    vocab: dict[str, int] = {}
    chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    # Reserve last 4 ids for special tokens (60..63, with eos=63)
    for i in range(vocab_size - 4):
        vocab[chars[i % len(chars)] if i < len(chars) else f"tok{i}"] = i
    # Map space 'Ġ' (U+0120) to token 59 so spaces tokenize cleanly
    vocab["\u0120"] = 59
    added = [
        {"id": 60, "content": "<|im_start|>", "special": True},
        {"id": 61, "content": "<|im_end|>", "special": True},
        {"id": 62, "content": "<think>", "special": True},
        {"id": 63, "content": "<|endoftext|>", "special": True},
    ]
    for item in added:
        vocab[item["content"]] = item["id"]
    return {
        "version": "1.0",
        "added_tokens": added,
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }


def _rand(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def generate_mini_weights(
    cfg: dict[str, Any],
    seed: int = 1234,
    include_mtp: bool = True,
    mtp_mode: str = "random",
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tc = cfg["text_config"]
    D = tc["hidden_size"]
    V = tc["vocab_size"]
    HC = tc["hc_count"]
    LR = tc["hc_lowrank"]
    HC_D = HC * D
    E = tc["num_experts"]
    I_moe = tc["moe_intermediate_size"]
    I_sh = tc["shared_expert_intermediate_size"]

    w: dict[str, np.ndarray] = {}
    w["language_model.model.embed_tokens.weight"] = _rand(rng, (V, D), 0.15)
    w["language_model.lm_head.weight"] = _rand(rng, (V, D), 0.15)

    def add_hc(pfx: str, has_inject: bool) -> None:
        # Zero-centered Qwen4ExpRMSNorm: stored value near 0 -> effective gamma = 1 + w
        w[f"{pfx}.hc_norm.weight"] = _rand(rng, (HC_D,), 0.05)
        w[f"{pfx}.input_mix_weight_down.weight"] = _rand(rng, (LR, HC_D), 0.08)
        w[f"{pfx}.input_mix_weight_up.weight"] = _rand(rng, (HC_D, LR), 0.08)
        if has_inject:
            w[f"{pfx}.block_inject_weight.weight"] = _rand(rng, (HC, HC_D), 0.08)

    def add_moe(pfx: str) -> None:
        w[f"{pfx}.gate.weight"] = _rand(rng, (E, D), 0.12)
        w[f"{pfx}.switch_mlp.gate_proj.weight"] = _rand(rng, (E, I_moe, D), 0.08)
        w[f"{pfx}.switch_mlp.up_proj.weight"] = _rand(rng, (E, I_moe, D), 0.08)
        w[f"{pfx}.switch_mlp.down_proj.weight"] = _rand(rng, (E, D, I_moe), 0.08)
        w[f"{pfx}.shared_expert.gate_proj.weight"] = _rand(rng, (I_sh, D), 0.08)
        w[f"{pfx}.shared_expert.up_proj.weight"] = _rand(rng, (I_sh, D), 0.08)
        w[f"{pfx}.shared_expert.down_proj.weight"] = _rand(rng, (D, I_sh), 0.08)
        w[f"{pfx}.shared_expert_gate.weight"] = _rand(rng, (1, D), 0.08)

    def add_gdn(pfx: str) -> None:
        Hk, Hv = tc["linear_num_key_heads"], tc["linear_num_value_heads"]
        Dk, Dv = tc["linear_key_head_dim"], tc["linear_value_head_dim"]
        conv_dim = 2 * Hk * Dk + Hv * Dv
        val_dim = Hv * Dv
        w[f"{pfx}.in_proj_qkv.weight"] = _rand(rng, (conv_dim, D), 0.08)
        w[f"{pfx}.in_proj_z.weight"] = _rand(rng, (val_dim, D), 0.08)
        w[f"{pfx}.in_proj_b.weight"] = _rand(rng, (Hv, D), 0.08)
        w[f"{pfx}.in_proj_a.weight"] = _rand(rng, (Hv, D), 0.08)
        w[f"{pfx}.out_proj.weight"] = _rand(rng, (D, val_dim), 0.08)
        w[f"{pfx}.conv1d.weight"] = _rand(rng, (conv_dim, 1, tc["linear_conv_kernel_dim"]), 0.15)
        w[f"{pfx}.A_log"] = rng.uniform(-2.0, -0.5, size=(Hv,)).astype(np.float32)
        w[f"{pfx}.dt_bias"] = rng.uniform(-0.2, 0.2, size=(Hv,)).astype(np.float32)
        # Qwen4ExpRMSNormGated is ALWAYS ones-centered!
        w[f"{pfx}.norm.weight"] = (1.0 + _rand(rng, (Dv,), 0.05)).astype(np.float32)

    def add_qsa(pfx: str) -> None:
        Hq, Hkv, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
        ih, idim = tc["indexer_n_heads"], tc["indexer_head_dim"]
        w[f"{pfx}.q_proj.weight"] = _rand(rng, (Hq * hd * 2, D), 0.08)
        w[f"{pfx}.k_proj.weight"] = _rand(rng, (Hkv * hd, D), 0.08)
        w[f"{pfx}.v_proj.weight"] = _rand(rng, (Hkv * hd, D), 0.08)
        w[f"{pfx}.o_proj.weight"] = _rand(rng, (D, Hq * hd), 0.08)
        w[f"{pfx}.q_norm.weight"] = _rand(rng, (hd,), 0.05)
        w[f"{pfx}.k_norm.weight"] = _rand(rng, (hd,), 0.05)
        w[f"{pfx}.indexer.index_qk_proj.weight"] = _rand(rng, ((ih + 1) * idim, D), 0.08)
        w[f"{pfx}.indexer.q_layernorm.weight"] = _rand(rng, (idim,), 0.05)
        w[f"{pfx}.indexer.k_layernorm.weight"] = _rand(rng, (idim,), 0.05)

    for l_idx, ltype in enumerate(tc["layer_types"]):
        lp = f"language_model.model.layers.{l_idx}"
        add_hc(f"{lp}.attn_hyper_connection", True)
        add_hc(f"{lp}.mlp_hyper_connection", True)
        if ltype == "linear_attention":
            add_gdn(f"{lp}.linear_attn")
        else:
            add_qsa(f"{lp}.self_attn")
        add_moe(f"{lp}.mlp")

        if (l_idx + 1) in tc["ple_layer_ids"]:
            pp = f"{lp}.ple"
            P = tc["ple_embed_dim"]
            n_heads = (tc["ngram_size"] - 1) * tc["heads_per_ngram"]
            hd_ple = P // n_heads
            # 4 prime head vocab sizes after 39 -> 41, 43, 47, 53 (total 184 rows)
            vsizes = np.array([41, 43, 47, 53], dtype=np.int64)
            offs = np.array([0, 41, 84, 131], dtype=np.int64)
            w[f"{pp}.ple_embedding.ngram_heads_vocab_sizes"] = vsizes
            w[f"{pp}.ple_embedding.ngram_heads_offsets"] = offs
            w[f"{pp}.ple_embedding.ngram_embedding.weight_scale"] = np.array([0.85], dtype=np.float32)
            # Split 184 rows across 4 shards (46 rows each) -> canonical shards.0..3
            full_table = _rand(rng, (int(vsizes.sum()), hd_ple), 0.12)
            for s in range(4):
                w[f"{pp}.ple_embedding.ngram_embedding.shards.{s}.weight"] = full_table[s * 46 : (s + 1) * 46]
            w[f"{pp}.key_proj.weight"] = _rand(rng, (HC_D, P), 0.08)
            w[f"{pp}.value_proj.weight"] = _rand(rng, (D, P), 0.08)
            w[f"{pp}.norm_key.weight"] = _rand(rng, (HC_D,), 0.05)
            w[f"{pp}.norm_query.weight"] = _rand(rng, (HC_D,), 0.05)
            w[f"{pp}.norm_conv.weight"] = _rand(rng, (HC_D,), 0.05)
            w[f"{pp}.conv1d.weight"] = _rand(rng, (HC_D, 1, tc["ple_conv_kernel_size"]), 0.12)

    add_hc("language_model.model.hyper_connection_mixer", False)

    if include_mtp:
        w["mtp.pre_fc_norm_embedding.weight"] = _rand(rng, (D,), 0.05)
        w["mtp.pre_fc_norm_hidden.weight"] = _rand(rng, (HC_D,), 0.05)
        w["mtp.fc_embedding.weight"] = _rand(rng, (D, D), 0.08)
        w["mtp.fc_hidden.weight"] = _rand(rng, (HC_D, HC_D), 0.08)
        add_hc("mtp.layers.0.attn_hyper_connection", True)
        add_hc("mtp.layers.0.mlp_hyper_connection", True)
        add_qsa("mtp.layers.0.self_attn")
        add_moe("mtp.layers.0.mlp")
        add_hc("mtp.hyper_connection_mixer", False)
        if mtp_mode in ("high", "partial"):
            # Bias lm_head & mixers so Test 4 exercises full-accept (15/15) AND partial-accept (0 < acc < drafted)!
            w["language_model.lm_head.weight"] *= 0.1
            w["language_model.lm_head.weight"][7, :] = 1.5
            w["language_model.lm_head.weight"][63, :] = -2.0  # avoid premature EOS
            w["language_model.model.hyper_connection_mixer.input_mix_weight_up.weight"][:, 0] = 2.0
            w["mtp.hyper_connection_mixer.input_mix_weight_up.weight"][:, 0] = 2.0
            w["language_model.model.hyper_connection_mixer.input_mix_weight_down.weight"][0, :] = 0.5
            w["mtp.hyper_connection_mixer.input_mix_weight_down.weight"][0, :] = 0.5
            w["language_model.model.embed_tokens.weight"][:, :] += 0.5
            if mtp_mode == "partial":
                # Backbone alternates 7 and 8 while MTP consistently drafts 7 -> exact partial acceptance (accepted=1/3)!
                alt = np.where((np.arange(D) % 2) == 0, 1.65, 1.35).astype(np.float32)
                w["language_model.lm_head.weight"][8, :] = alt
                w["language_model.model.embed_tokens.weight"][7, ::2] += 0.9
                w["language_model.model.embed_tokens.weight"][8, 1::2] += 0.9
                # Force MTP head hidden stream to be odd-heavy so it always drafts token 7
                w["mtp.fc_hidden.weight"][:, :] = 0.0
                w["mtp.fc_embedding.weight"][:, :] = 0.0
                w["mtp.fc_embedding.weight"][1::2, :] = 0.25

    return w


def convert_to_mlx_lm_layout(
    cfg: dict[str, Any], canonical_w: dict[str, np.ndarray]
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Convert canonical oQ4e-mtp weights to mlx-lm -4bit-text layout:
    - flat top-level config (no text_config wrapper)
    - model.* and lm_head.* prefixes
    - ones-centered Qwen4ExpRMSNorm weights (+1.0)
    - stacked block_inject_weight appended to input_mix_weight_down
    - per-head ngram_embedding.0..H-1 shards
    """
    tc = dict(cfg["text_config"])
    tc["model_type"] = "qwen4_moe"
    out: dict[str, np.ndarray] = {}

    # Track HC down + inject pairs to stack
    hc_injects: dict[str, np.ndarray] = {}
    ple_shards: list[np.ndarray] = []
    ple_meta_prefix = None

    for k, v in canonical_w.items():
        if k.startswith("mtp."):
            continue
        if ".block_inject_weight.weight" in k:
            hc_injects[k.replace(".block_inject_weight.weight", "")] = v
            continue
        if ".ngram_embedding.shards." in k:
            ple_meta_prefix = k.split(".ngram_embedding.shards.")[0]
            ple_shards.append((int(k.split(".shards.")[1].split(".")[0]), v))
            continue

        nk = k
        if nk.startswith("language_model.model."):
            nk = "model." + nk[len("language_model.model.") :]
        elif nk.startswith("language_model.lm_head."):
            nk = "lm_head." + nk[len("language_model.lm_head.") :]

        # Convert zero-centered norms to ones-centered (exclude GDN norm.weight which is already 1-centered!)
        is_zero_centered_norm = (
            nk.endswith(".hc_norm.weight")
            or nk.endswith(".q_norm.weight")
            or nk.endswith(".k_norm.weight")
            or nk.endswith(".q_layernorm.weight")
            or nk.endswith(".k_layernorm.weight")
            or nk.endswith(".norm_key.weight")
            or nk.endswith(".norm_query.weight")
            or nk.endswith(".norm_conv.weight")
        )
        out[nk] = (v + 1.0).astype(np.float32) if is_zero_centered_norm else v.copy()

    # Stack block_inject_weight onto input_mix_weight_down
    for hc_pfx, inj_w in hc_injects.items():
        down_k = "model." + hc_pfx[len("language_model.model.") :] + ".input_mix_weight_down.weight"
        out[down_k] = np.concatenate([out[down_k], inj_w], axis=0)

    # Re-shard PLE into per-head ngram_embedding.0..3 (matching head_vocab_sizes)
    if ple_shards and ple_meta_prefix is not None:
        ple_shards.sort(key=lambda x: x[0])
        full_table = np.concatenate([x[1] for x in ple_shards], axis=0)
        vsizes = canonical_w[f"{ple_meta_prefix}.ngram_heads_vocab_sizes"]
        mlx_pfx = "model." + ple_meta_prefix[len("language_model.model.") :]
        cur = 0
        for h, vs in enumerate(vsizes):
            out[f"{mlx_pfx}.ngram_embedding.{h}.weight"] = full_table[cur : cur + int(vs)]
            cur += int(vs)

    return tc, out


def quantize_weights_dict(
    cfg: dict[str, Any],
    w_dense: dict[str, np.ndarray],
    default_bits: int,
    gs: int = 32,
    mixed_oq4e: bool = False,
    bf16_scales: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray], set[str]]:
    """Quantize eligible 2D/3D weights, returning (qcfg, q_tensors, dequant_tensors, bf16_keys)."""
    q_tensors: dict[str, np.ndarray] = {}
    d_tensors: dict[str, np.ndarray] = {}
    bf16_keys: set[str] = set()
    skip_pats = (
        "norm",
        "conv1d",
        "A_log",
        "dt_bias",
        "weight_scale",
        "shared_expert_gate",
        "mlp.gate.weight",
        "hc_down",
        "input_mix_weight_up",  # K=8 < 32
        "in_proj_a",
        "in_proj_b",
        "o_proj",  # QSA Q_out=32, GDN val_dim=32 -> fine, keep eligible!
    )
    for k, v in w_dense.items():
        eligible = (
            k.endswith(".weight")
            and v.dtype == np.float32
            and v.ndim in (2, 3)
            and v.shape[-1] % gs == 0
            and not any(s in k for s in skip_pats)
        )
        if eligible:
            bits = default_bits
            if mixed_oq4e:
                # Realistic oQ4e-mtp mixed precision: 8-bit HC/shared/lm_head, 4-bit MoE/attn/PLE
                if any(s in k for s in ("hyper_connection", "shared_expert", "lm_head", "fc_")):
                    bits = 8
                else:
                    bits = 4
            qw, sc, bi, dq = quantize_mlx_affine(v, bits=bits, group_size=gs)
            base_k = k[:-7]
            q_tensors[k] = qw
            q_tensors[base_k + ".scales"] = sc
            q_tensors[base_k + ".biases"] = bi
            if bf16_scales:
                bf16_keys.add(base_k + ".scales")
                bf16_keys.add(base_k + ".biases")
                # Match BF16-rounded scales/biases in reference dequant!
                u_sc = sc.view(np.uint32)
                sc_bf = (((u_sc + np.uint32(0x7FFF) + ((u_sc >> 16) & np.uint32(1))) >> 16) << 16).view(np.float32)
                u_bi = bi.view(np.uint32)
                bi_bf = (((u_bi + np.uint32(0x7FFF) + ((u_bi >> 16) & np.uint32(1))) >> 16) << 16).view(np.float32)
                # Re-dequantize with BF16 scales/biases
                if HAS_MLX:
                    dq = np.array(
                        mx.dequantize(mx.array(qw), mx.array(sc_bf), mx.array(bi_bf), group_size=gs, bits=bits).astype(mx.float32)
                    )
                else:
                    # Reconstruct from exact affine formula
                    rows = int(np.prod(v.shape[:-1]))
                    K = v.shape[-1]
                    ng = K // gs
                    q_int = np.round((dq.reshape(rows, ng, gs) - bi.reshape(rows, ng, 1)) / np.where(sc.reshape(rows, ng, 1) != 0, sc.reshape(rows, ng, 1), 1.0))
                    dq = (q_int * sc_bf.reshape(rows, ng, 1) + bi_bf.reshape(rows, ng, 1)).reshape(v.shape).astype(np.float32)
            d_tensors[k] = dq
        else:
            q_tensors[k] = v
            d_tensors[k] = v

    qcfg = json.loads(json.dumps(cfg))
    qcfg["quantization"] = {"bits": default_bits, "group_size": gs}
    return qcfg, q_tensors, d_tensors, bf16_keys


# ---------------------------------------------------------------------------
# Test 1: Official oMLX Contract Fixture (28 tensors across 3 chunks)
# ---------------------------------------------------------------------------

def test_official_omlx_fixture() -> None:
    fixture_dir = Path(os.environ.get("OMLX_FIXTURE_DIR", str(DEFAULT_OMLX_FIXTURE)))
    if not (fixture_dir / "case.npz").exists():
        print("[SKIP] Test 1 (official oMLX fixture not found; set OMLX_FIXTURE_DIR to enable)")
        return

    case = np.load(fixture_dir / "case.npz")
    meta = json.loads((fixture_dir / "meta.json").read_text())
    chunks = meta["sizes"]
    tokens = meta["ids"]
    stop_layers = int(meta["layers"])
    tok_arg = ",".join(str(int(t)) for t in tokens)
    ch_arg = ",".join(str(int(c)) for c in chunks)

    for ple_flag in ("--ple-ssd", "--ple-ram"):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            run_engine([
                "verify-fixture",
                "--model", str(fixture_dir / "model"),
                "--tokens", tok_arg,
                "--chunks", ch_arg,
                "--stop-layers", str(stop_layers),
                "--out-dir", str(out_dir),
                "--kv-f32",
                ple_flag,
            ])
            checked = 0
            worst = 0.0
            cum_seq = 0
            for ci, csz in enumerate(chunks):
                pfx = "p" if ci == 0 else f"s{ci - 1}"
                prev_seq = cum_seq
                cum_seq += csz

                # Hidden state H after `stop_layers` (present on chunks 1 & 2 as b0:h, b1:h)
                if ci > 0 and f"b{ci - 1}:h" in case.files:
                    ref = case[f"b{ci - 1}:h"]
                    got = np.fromfile(out_dir / f"c{ci}_h.bin", dtype=np.float32).reshape(ref.shape)
                    err = float(np.max(np.abs(got - ref)))
                    worst = max(worst, err)
                    assert err < 1e-4, f"{ple_flag} b{ci - 1}:h max_err={err:.3e}"
                    checked += 1

                # GDN layers 0 & 1 + PLE layer 1
                state_checks = [
                    (f"{pfx}:0.0", f"c{ci}_L0_conv.bin", np.float32),
                    (f"{pfx}:0.1", f"c{ci}_L0_ssm.bin", np.float32),
                    (f"{pfx}:1.0", f"c{ci}_L1_conv.bin", np.float32),
                    (f"{pfx}:1.1", f"c{ci}_L1_ssm.bin", np.float32),
                    (f"{pfx}:1.2", f"c{ci}_L1_ple_conv.bin", np.float32),
                    (f"{pfx}:1.3", f"c{ci}_L1_ple_hist.bin", np.int64),
                ]
                for ref_k, fname, dt in state_checks:
                    ref = case[ref_k]
                    got = np.fromfile(out_dir / fname, dtype=dt).reshape(ref.shape)
                    if np.issubdtype(dt, np.integer):
                        assert np.array_equal(got, ref), f"{ple_flag} {ref_k} mismatch!"
                    else:
                        err = float(np.max(np.abs(got - ref.astype(np.float32))))
                        worst = max(worst, err)
                        assert err < 1e-4, f"{ple_flag} {ref_k} max_err={err:.3e}"
                    checked += 1

                # QSA layer 2 caches (case.npz stores newly appended slice [prev_seq:cum_seq])
                ref_k = case[f"{pfx}:2.k"]
                ref_v = case[f"{pfx}:2.v"]
                ref_ik = case[f"{pfx}:2.ik"]
                ref_ip = case[f"{pfx}:2.ip"]
                Hkv, _, D = ref_k.shape[1], ref_k.shape[2], ref_k.shape[3]
                got_k = np.fromfile(out_dir / f"c{ci}_L2_k.bin", dtype=np.float32).reshape(1, Hkv, cum_seq, D)[:, :, prev_seq:cum_seq, :]
                got_v = np.fromfile(out_dir / f"c{ci}_L2_v.bin", dtype=np.float32).reshape(1, Hkv, cum_seq, D)[:, :, prev_seq:cum_seq, :]
                got_ik = np.fromfile(out_dir / f"c{ci}_L2_ik.bin", dtype=np.float32).reshape(1, cum_seq, ref_ik.shape[-1])[:, prev_seq:cum_seq, :]
                got_ip = np.fromfile(out_dir / f"c{ci}_L2_ip.bin", dtype=np.int32).reshape(1, cum_seq)[:, prev_seq:cum_seq]
                for label, g, r in ((f"{pfx}:2.k", got_k, ref_k), (f"{pfx}:2.v", got_v, ref_v), (f"{pfx}:2.ik", got_ik, ref_ik)):
                    err = float(np.max(np.abs(g - r)))
                    worst = max(worst, err)
                    assert err < 1e-4, f"{ple_flag} {label} max_err={err:.3e}"
                    checked += 1
                assert np.array_equal(got_ip, ref_ip), f"{ple_flag} {pfx}:2.ip mismatch!"
                checked += 1

            print(f"[PASS] Test 1 (official oMLX fixture {ple_flag}): {checked} tensors verified, worst_err={worst:.3e}")


# ---------------------------------------------------------------------------
# Test 2: Dual Layout Parity (oQ4e-mtp vs mlx-lm -4bit-text) + PLE SSD vs RAM
# ---------------------------------------------------------------------------

def test_dual_layout_and_ple_parity() -> None:
    cfg = make_mini_qwen4_config()
    w_canon = generate_mini_weights(cfg, seed=101, include_mtp=False)
    cfg_mlx, w_mlx = convert_to_mlx_lm_layout(cfg, w_canon)

    with tempfile.TemporaryDirectory() as td:
        d_canon = Path(td) / "canon"
        d_mlx = Path(td) / "mlxlm"
        d_canon.mkdir(); d_mlx.mkdir()
        (d_canon / "config.json").write_text(json.dumps(cfg))
        save_safetensors(w_canon, d_canon / "model.safetensors")
        (d_mlx / "config.json").write_text(json.dumps(cfg_mlx))
        save_safetensors(w_mlx, d_mlx / "model.safetensors")

        toks = ",".join(str((i * 11 + 5) % 60) for i in range(18))
        o_ssd = Path(td) / "o_ssd"; o_ram = Path(td) / "o_ram"; o_mlx = Path(td) / "o_mlx"
        for p in (o_ssd, o_ram, o_mlx): p.mkdir()

        for mdir, odir, flag in (
            (d_canon, o_ssd, "--ple-ssd"),
            (d_canon, o_ram, "--ple-ram"),
            (d_mlx, o_mlx, "--ple-ssd"),
        ):
            run_engine([
                "verify-fixture", "--model", str(mdir), "--tokens", toks,
                "--chunks", "7,6,5", "--out-dir", str(odir), "--kv-f32", flag,
            ])

        worst_ram = 0.0
        worst_mlx = 0.0
        for ci in range(3):
            for suf in ("h.bin", "logits.bin"):
                a = np.fromfile(o_ssd / f"c{ci}_{suf}", dtype=np.float32)
                b = np.fromfile(o_ram / f"c{ci}_{suf}", dtype=np.float32)
                c = np.fromfile(o_mlx / f"c{ci}_{suf}", dtype=np.float32)
                worst_ram = max(worst_ram, float(np.max(np.abs(a - b))))
                worst_mlx = max(worst_mlx, float(np.max(np.abs(a - c))))
        assert worst_ram < 1e-6, f"PLE SSD vs RAM diff: {worst_ram}"
        assert worst_mlx < 1e-5, f"oQ4e-mtp vs mlx-lm layout diff: {worst_mlx}"
        print(f"[PASS] Test 2 (layout & PLE SSD/RAM parity): ssd_vs_ram={worst_ram:.3e}, oq4e_vs_mlxlm={worst_mlx:.3e}")


# ---------------------------------------------------------------------------
# Test 3: Quantized MLX Kernels Parity (3/4/6/8-bit + mixed BF16 scales, T=1/4/32)
# ---------------------------------------------------------------------------

def test_quantized_kernels_parity() -> None:
    cfg = make_mini_qwen4_config()
    w_dense = generate_mini_weights(cfg, seed=202, include_mtp=False)

    cases = [
        ("4bit-bf16", 4, False, True, [1, 1, 1], 1e-4),
        ("4bit-bf16-T4", 4, False, True, [4, 4], 1e-4),
        ("4bit-bf16-T32-mma", 4, False, True, [32], 5e-2),  # FP16 MMA tolerance
        ("8bit-bf16", 8, False, True, [1, 1, 1], 1e-4),
        ("8bit-bf16-T4", 8, False, True, [4, 4], 1e-4),
        ("8bit-bf16-T32-mma", 8, False, True, [32], 5e-2),
        ("3bit-generic", 3, False, False, [4, 1], 1e-4),
        ("6bit-generic", 6, False, False, [4, 1], 1e-4),
        ("oQ4e-mixed-4-8bit", 4, True, True, [4, 1, 4], 1e-4),
    ]
    for name, bits, mixed, bf16_sc, chunks, tol in cases:
        qcfg, qt, dt, bf_keys = quantize_weights_dict(cfg, w_dense, bits, gs=32, mixed_oq4e=mixed, bf16_scales=bf16_sc)
        with tempfile.TemporaryDirectory() as td:
            qd = Path(td) / "q"; dd = Path(td) / "d"
            qo = Path(td) / "qo"; do = Path(td) / "do"
            for p in (qd, dd, qo, do): p.mkdir()
            (qd / "config.json").write_text(json.dumps(qcfg))
            save_safetensors(qt, qd / "model.safetensors", bf16_keys=bf_keys)
            (dd / "config.json").write_text(json.dumps(cfg))
            save_safetensors(dt, dd / "model.safetensors")

            toks = ",".join(str((i * 13 + 7) % 60) for i in range(sum(chunks)))
            ch_s = ",".join(str(c) for c in chunks)
            run_engine(["verify-fixture", "--model", str(qd), "--tokens", toks, "--chunks", ch_s, "--out-dir", str(qo), "--kv-f32", "--ple-ssd"])
            run_engine(["verify-fixture", "--model", str(dd), "--tokens", toks, "--chunks", ch_s, "--out-dir", str(do), "--kv-f32", "--ple-ssd"])

            worst = 0.0
            for ci in range(len(chunks)):
                for suf in ("h.bin", "logits.bin"):
                    a = np.fromfile(qo / f"c{ci}_{suf}", dtype=np.float32)
                    b = np.fromfile(do / f"c{ci}_{suf}", dtype=np.float32)
                    worst = max(worst, float(np.max(np.abs(a - b))))
            assert worst < tol, f"{name} failed: max_err={worst:.3e} >= {tol}"
            print(f"[PASS] Test 3 ({name}, chunks={chunks}): max_err={worst:.3e} (mlx_quant={'yes' if HAS_MLX else 'numpy'})")


# ---------------------------------------------------------------------------
# Test 4: Lightning MTP Speculative Decoding Token-for-Token Exactness
# ---------------------------------------------------------------------------

def test_lightning_mtp_exactness() -> None:
    cfg = make_mini_qwen4_config()
    for regime, mode, seed in (
        ("rollback-heavy", "random", 303),
        ("partial-accept", "partial", 355),
        ("high-accept", "high", 404),
    ):
        w_dense = generate_mini_weights(cfg, seed=seed, include_mtp=True, mtp_mode=mode)
        qcfg, qt, _, bf_keys = quantize_weights_dict(cfg, w_dense, 4, gs=32, mixed_oq4e=True, bf16_scales=True)
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "model"
            mdir.mkdir()
            (mdir / "config.json").write_text(json.dumps(qcfg))
            (mdir / "tokenizer.json").write_text(json.dumps(build_mini_tokenizer_json()))
            save_safetensors(qt, mdir / "model.safetensors", bf16_keys=bf_keys)

            toks = ",".join(str((i * 5 + 1) % 58) for i in range(12))
            base = json.loads(
                run_engine([
                    "verify-fixture", "--model", str(mdir), "--tokens", toks,
                    "--gen-tokens", "20", "--no-mtp", "--ple-ssd",
                ]).stdout
            )
            mtp = json.loads(
                run_engine([
                    "verify-fixture", "--model", str(mdir), "--tokens", toks,
                    "--gen-tokens", "20", "--mtp", "--mtp-depth", "3", "--ple-ssd",
                ]).stdout
            )
            assert base["tokens"] == mtp["tokens"], (
                f"MTP token mismatch ({regime})!\nbase={base['tokens']}\nmtp ={mtp['tokens']}"
            )
            assert mtp["mtp_cycles"] > 0 and mtp["mtp_drafted"] > 0
            assert mtp["ple_ssd_reads"] > 0
            if mode == "high":
                assert len(mtp["tokens"]) == 20 and mtp["mtp_accepted"] > 0
            if mode == "partial":
                assert len(mtp["tokens"]) == 20 and 0 < mtp["mtp_accepted"] < mtp["mtp_drafted"], (
                    f"Expected partial acceptance (0 < acc < drafted), got {mtp}"
                )
            print(
                f"[PASS] Test 4 (Lightning MTP {regime}): {len(mtp['tokens'])}/20 exact match, "
                f"cycles={mtp['mtp_cycles']}, accepted={mtp['mtp_accepted']}/{mtp['mtp_drafted']}, "
                f"ple_ssd_reads={mtp['ple_ssd_reads']}"
            )


# ---------------------------------------------------------------------------
# Test 5: Tiered SSD Hybrid Prefix Cache (Exact Repeat + 64-Token Block Hit)
# ---------------------------------------------------------------------------

def test_ssd_prefix_cache() -> None:
    cfg = make_mini_qwen4_config()
    w_dense = generate_mini_weights(cfg, seed=505, include_mtp=True)
    qcfg, qt, _, bf_keys = quantize_weights_dict(cfg, w_dense, 4, gs=32, mixed_oq4e=True, bf16_scales=True)
    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "model"
        cdir = Path(td) / "prefix_cache"
        mdir.mkdir(); cdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(qcfg))
        (mdir / "tokenizer.json").write_text(json.dumps(build_mini_tokenizer_json()))
        save_safetensors(qt, mdir / "model.safetensors", bf16_keys=bf_keys)

        # Prompt A: 72 tokens -> saves block 64 and len-1 (71)
        prompt_a = [(i * 7 + 2) % 58 for i in range(72)]
        # Prompt B: shares first 72 tokens + 12 new tokens (total 84) -> should hit block 64!
        prompt_b = prompt_a + [(i * 3 + 11) % 58 for i in range(12)]

        pa_str = ",".join(str(t) for t in prompt_a)
        pb_str = ",".join(str(t) for t in prompt_b)

        # 1. Cold run on Prompt A (populates SSD cache)
        cold_a = json.loads(
            run_engine(["verify-fixture", "--model", str(mdir), "--tokens", pa_str, "--gen-tokens", "12", "--no-mtp", "--cache-dir", str(cdir)]).stdout
        )
        assert cold_a["cached_prefix_tokens"] == 0

        # 2. Warm repeat on Prompt A -> should hit 71/72 tokens from SSD!
        warm_a = json.loads(
            run_engine(["verify-fixture", "--model", str(mdir), "--tokens", pa_str, "--gen-tokens", "12", "--no-mtp", "--cache-dir", str(cdir)]).stdout
        )
        assert warm_a["cached_prefix_tokens"] == 71, f"Expected 71 cached tokens, got {warm_a['cached_prefix_tokens']}"
        assert warm_a["tokens"] == cold_a["tokens"], f"Warm repeat mismatch: {warm_a['tokens']} != {cold_a['tokens']}"

        # 3. Uncached baseline on Prompt B vs cached Prompt B -> should hit 64/84 tokens from SSD!
        uncached_b = json.loads(
            run_engine(["verify-fixture", "--model", str(mdir), "--tokens", pb_str, "--gen-tokens", "12", "--no-mtp"]).stdout
        )
        cached_b = json.loads(
            run_engine(["verify-fixture", "--model", str(mdir), "--tokens", pb_str, "--gen-tokens", "12", "--no-mtp", "--cache-dir", str(cdir)]).stdout
        )
        assert cached_b["cached_prefix_tokens"] == 64, f"Expected 64 cached tokens, got {cached_b['cached_prefix_tokens']}"
        assert cached_b["tokens"] == uncached_b["tokens"], f"Continuation cache mismatch: {cached_b['tokens']} != {uncached_b['tokens']}"
        print(
            f"[PASS] Test 5 (SSD Prefix Cache): repeat_hit={warm_a['cached_prefix_tokens']}/72, "
            f"block_hit={cached_b['cached_prefix_tokens']}/84, 100% token parity"
        )


# ---------------------------------------------------------------------------
# Test 6: Native BPE Tokenizer + Local HTTP/1.1 OpenAI & Anthropic SSE Server
# ---------------------------------------------------------------------------

def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_req(port: int, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        payload = json.dumps(body) if body is not None else None
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()


def test_http_server_and_tokenizer() -> None:
    cfg = make_mini_qwen4_config()
    w_dense = generate_mini_weights(cfg, seed=606, include_mtp=True)
    qcfg, qt, _, bf_keys = quantize_weights_dict(cfg, w_dense, 4, gs=32, mixed_oq4e=True, bf16_scales=True)

    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "model"
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(qcfg))
        (mdir / "tokenizer.json").write_text(json.dumps(build_mini_tokenizer_json()))
        save_safetensors(qt, mdir / "model.safetensors", bf16_keys=bf_keys)

        port = _pick_free_port()
        proc = subprocess.Popen(
            [
                str(BIN), "serve",
                "--model", str(mdir),
                "--host", "127.0.0.1",
                "--port", str(port),
                "--mtp", "--mtp-depth", "2",
                "--ple-ssd",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            # Wait for /health
            ready = False
            for _ in range(50):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited early: {proc.stderr.read() if proc.stderr else ''}")
                try:
                    st, txt = _http_req(port, "GET", "/health")
                    if st == 200 and '"ok"' in txt:
                        ready = True
                        break
                except OSError:
                    time.sleep(0.1)
            assert ready, "Server did not become ready on /health"

            # GET /v1/models
            st, txt = _http_req(port, "GET", "/v1/models")
            assert st == 200
            models_j = json.loads(txt)
            assert models_j["object"] == "list" and len(models_j["data"]) == 1

            # POST /v1/chat/completions (non-streaming)
            req_oai = {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Hello Qwen4"}],
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": False,
            }
            st, txt = _http_req(port, "POST", "/v1/chat/completions", req_oai)
            assert st == 200, f"OAI non-stream failed: {st} {txt}"
            oai_j = json.loads(txt)
            assert oai_j["choices"][0]["message"]["role"] == "assistant"
            assert oai_j["usage"]["completion_tokens"] > 0

            # POST /v1/chat/completions (SSE streaming)
            req_oai["stream"] = True
            st, sse_txt = _http_req(port, "POST", "/v1/chat/completions", req_oai)
            assert st == 200 and "data: [DONE]" in sse_txt and "chat.completion.chunk" in sse_txt

            # POST /v1/messages (Anthropic non-streaming)
            req_anth = {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Hello Qwen4"}],
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": False,
            }
            st, txt = _http_req(port, "POST", "/v1/messages", req_anth)
            assert st == 200, f"Anthropic non-stream failed: {st} {txt}"
            anth_j = json.loads(txt)
            assert anth_j["type"] == "message" and anth_j["usage"]["output_tokens"] > 0

            # POST /v1/messages (Anthropic SSE streaming)
            req_anth["stream"] = True
            st, sse_anth = _http_req(port, "POST", "/v1/messages", req_anth)
            assert st == 200
            assert "event: message_start" in sse_anth
            assert "event: content_block_delta" in sse_anth
            assert "event: message_stop" in sse_anth
            print("[PASS] Test 6 (BPE Tokenizer + OpenAI/Anthropic HTTP & SSE Server): all 6 endpoints verified")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def _http_req_full(
    port: int, method: str, path: str, body: dict[str, Any] | None = None
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        payload = json.dumps(body) if body is not None else None
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, raw
    finally:
        conn.close()


def _bytes_to_bpe_str(bs: bytes) -> str:
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    tbl: dict[int, str] = {}
    nxt = 256
    for b in range(256):
        if b in direct:
            tbl[b] = chr(b)
        else:
            tbl[b] = chr(nxt)
            nxt += 1
    return "".join(tbl[b] for b in bs)


def _make_markov_weights(
    cfg: dict[str, Any],
    seq_tokens: list[int],
    eos_id: int = 63,
    fixed_logits: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build mini-Qwen4 weights whose layers act as exact identity so lm_head deterministically
    emits `seq_tokens` + `eos_id` (or produces exact `fixed_logits` on every step)."""
    w = generate_mini_weights(cfg, seed=707, include_mtp=False)
    tc = cfg["text_config"]
    D = tc["hidden_size"]
    V = tc["vocab_size"]
    HC = tc["hc_count"]
    HC_D = HC * D

    # Zero all residual branch outputs & PLE conv so H stays equal to tiled embed[prev_tok].
    for k in list(w.keys()):
        if any(
            k.endswith(suf)
            for suf in (
                ".linear_attn.out_proj.weight",
                ".self_attn.o_proj.weight",
                ".switch_mlp.down_proj.weight",
                ".shared_expert.down_proj.weight",
                ".ple.value_proj.weight",
                ".ple.conv1d.weight",
            )
        ):
            w[k] = np.zeros_like(w[k])

    # Final mixer: hc_norm=0 (gamma=1), up=0 (sigmoid(0)=0.5) => mixed = 0.5 * rmsnorm(embed).
    w["language_model.model.hyper_connection_mixer.hc_norm.weight"] = np.zeros((HC_D,), dtype=np.float32)
    w["language_model.model.hyper_connection_mixer.input_mix_weight_up.weight"] = np.zeros_like(
        w["language_model.model.hyper_connection_mixer.input_mix_weight_up.weight"]
    )

    emb = np.zeros((V, D), dtype=np.float32)
    lmh = np.zeros((V, D), dtype=np.float32)
    scale = 0.5 * float(np.sqrt(D))

    if fixed_logits is not None:
        emb[:, 0] = 1.0
        lmh[:, 0] = fixed_logits.astype(np.float32) / scale
    else:
        assert len(seq_tokens) + 1 <= D
        # Default prompt tokens map to basis e_0 -> emit seq_tokens[0].
        emb[:, 0] = 1.0
        lmh[seq_tokens[0], 0] = 10.0 / scale
        for idx, tok in enumerate(seq_tokens):
            emb[tok, :] = 0.0
            emb[tok, idx + 1] = 1.0
            nxt = seq_tokens[idx + 1] if idx + 1 < len(seq_tokens) else eos_id
            lmh[nxt, idx + 1] = 10.0 / scale

    w["language_model.model.embed_tokens.weight"] = emb
    w["language_model.lm_head.weight"] = lmh
    return w


def _wait_server_ready(proc: subprocess.Popen[str], port: int) -> None:
    for _ in range(60):
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early: {proc.stderr.read() if proc.stderr else ''}")
        try:
            st, txt = _http_req(port, "GET", "/health")
            if st == 200 and '"ok"' in txt:
                return
        except OSError:
            time.sleep(0.1)
    raise AssertionError("Server did not become ready on /health")


# ---------------------------------------------------------------------------
# Test 7: Streaming UTF-8 Multi-Byte Buffering (Split Japanese / Emoji + Flush)
# ---------------------------------------------------------------------------

def test_utf8_streaming_buffering() -> None:
    cfg = make_mini_qwen4_config()
    tok_json = build_mini_tokenizer_json()
    # Replace token ids 10..13 with split multi-byte UTF-8 pieces:
    #   'あ' = E3 81 82, '🚀' = F0 9F 9A 80
    #   tok 10: E3 81          (incomplete 3-byte Japanese)
    #   tok 11: 82 F0 9F       (completes 'あ', starts incomplete 4-byte emoji)
    #   tok 12: 9A 80 '!'      (completes '🚀' + ASCII '!')
    #   tok 13: E3 81          (trailing incomplete sequence at stream end)
    vocab = tok_json["model"]["vocab"]
    for k in [k for k, v in vocab.items() if v in (10, 11, 12, 13)]:
        del vocab[k]
    vocab[_bytes_to_bpe_str(b"\xe3\x81")] = 10
    vocab[_bytes_to_bpe_str(b"\x82\xf0\x9f")] = 11
    vocab[_bytes_to_bpe_str(b"\x9a\x80!")] = 12
    vocab[_bytes_to_bpe_str(b"\xe3\x81\x84\xe3\x81")] = 13  # 'い' + dangling E3 81

    with tempfile.TemporaryDirectory() as td:
        # Case A: Complete split multi-byte sequence [10, 11, 12] -> "あ🚀!"
        mdir_a = Path(td) / "model_a"
        mdir_a.mkdir()
        (mdir_a / "config.json").write_text(json.dumps(cfg))
        (mdir_a / "tokenizer.json").write_text(json.dumps(tok_json))
        save_safetensors(_make_markov_weights(cfg, [10, 11, 12]), mdir_a / "model.safetensors")

        res_a = json.loads(
            run_engine([
                "verify-fixture", "--model", str(mdir_a),
                "--tokens", "1,2,3", "--gen-tokens", "8", "--no-mtp",
            ]).stdout
        )
        assert res_a["tokens"] == [10, 11, 12], f"Unexpected tokens: {res_a['tokens']}"
        chunks_a = [bytes.fromhex(h) for h in res_a["stream_chunks_hex"]]
        # Every streamed chunk MUST be strictly valid UTF-8 (never split mid-character)!
        decoded_chunks = [c.decode("utf-8") for c in chunks_a]
        assert decoded_chunks == ["あ", "🚀!"], f"Unexpected UTF-8 stream chunks: {decoded_chunks}"
        assert bytes.fromhex(res_a["text_hex"]).decode("utf-8") == "あ🚀!"

        # Also verify over real SSE streaming on /v1/chat/completions (strict UTF-8 & JSON!).
        port = _pick_free_port()
        proc = subprocess.Popen(
            [str(BIN), "serve", "--model", str(mdir_a), "--host", "127.0.0.1", "--port", str(port), "--no-mtp"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            _wait_server_ready(proc, port)
            st, _, raw_sse = _http_req_full(port, "POST", "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "stream": True,
            })
            assert st == 200
            sse_str = raw_sse.decode("utf-8")  # strict UTF-8!
            sse_pieces = []
            for line in sse_str.splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    ev = json.loads(line[6:])
                    c = ev["choices"][0]["delta"].get("content")
                    if c is not None:
                        sse_pieces.append(c)
            assert sse_pieces == ["あ", "🚀!"], f"Unexpected SSE pieces: {sse_pieces}"
        finally:
            proc.terminate()
            proc.wait(timeout=5)

        # Case B: Incomplete trailing bytes flushed on stream end ([13] -> 'い' + flush E3 81)
        mdir_b = Path(td) / "model_b"
        mdir_b.mkdir()
        (mdir_b / "config.json").write_text(json.dumps(cfg))
        (mdir_b / "tokenizer.json").write_text(json.dumps(tok_json))
        save_safetensors(_make_markov_weights(cfg, [13]), mdir_b / "model.safetensors")

        res_b = json.loads(
            run_engine([
                "verify-fixture", "--model", str(mdir_b),
                "--tokens", "1,2,3", "--gen-tokens", "8", "--no-mtp",
            ]).stdout
        )
        chunks_b = [bytes.fromhex(h) for h in res_b["stream_chunks_hex"]]
        assert chunks_b == ["い".encode("utf-8"), b"\xe3\x81"], f"Expected flush on EOF, got {chunks_b}"
        assert bytes.fromhex(res_b["text_hex"]) == "い".encode("utf-8") + b"\xe3\x81"
        print("[PASS] Test 7 (Streaming UTF-8 multi-byte buffering & EOF flush): Japanese+emoji chunks & SSE verified")


# ---------------------------------------------------------------------------
# Test 8: Thinking Mode (<think>) & Tool Calling (<tool_call>) on OpenAI & Anthropic
# ---------------------------------------------------------------------------

def test_thinking_and_tool_calling() -> None:
    cfg = make_mini_qwen4_config()
    tok_json = build_mini_tokenizer_json()
    vocab = tok_json["model"]["vocab"]
    # Tokens 10..15 split BOTH <think>...</think> AND <tool_call>...</tool_call> mid-tag!
    pieces = {
        10: "<thi",
        11: "nk>plan ",
        12: "step</th",
        13: "ink>Sure!<tool_",
        14: 'call>{"name":"get_weather","arguments":{"city":"Tokyo"}}</tool_',
        15: "call>",
    }
    for k in [k for k, v in vocab.items() if v in pieces]:
        del vocab[k]
    for tid, s in pieces.items():
        vocab[_bytes_to_bpe_str(s.encode("utf-8"))] = tid

    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "model"
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(cfg))
        (mdir / "tokenizer.json").write_text(json.dumps(tok_json))
        save_safetensors(_make_markov_weights(cfg, [10, 11, 12, 13, 14, 15]), mdir / "model.safetensors")

        port = _pick_free_port()
        proc = subprocess.Popen(
            [str(BIN), "serve", "--model", str(mdir), "--host", "127.0.0.1", "--port", str(port), "--no-mtp"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            _wait_server_ready(proc, port)

            # 1. OpenAI Thinking (non-stream via chat_template_kwargs.enable_thinking)
            st, txt = _http_req(port, "POST", "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "weather?"}],
                "chat_template_kwargs": {"enable_thinking": True},
                "max_tokens": 16,
                "stream": False,
            })
            assert st == 200, txt
            j = json.loads(txt)
            msg = j["choices"][0]["message"]
            assert msg["reasoning_content"] == "plan step", msg
            assert msg["content"].startswith("Sure!") and "<think>" not in msg["content"], msg
            prompt_toks_no_tools = j["usage"]["prompt_tokens"]

            # 2. OpenAI Thinking + Tools (non-stream via top-level enable_thinking + tools)
            oai_tools = [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }]
            st, txt = _http_req(port, "POST", "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "weather?"}],
                "enable_thinking": True,
                "tools": oai_tools,
                "max_tokens": 16,
                "stream": False,
            })
            assert st == 200, txt
            j = json.loads(txt)
            assert j["usage"]["prompt_tokens"] > prompt_toks_no_tools, "Tools must be injected into system prompt"
            ch = j["choices"][0]
            assert ch["finish_reason"] == "tool_calls", ch
            assert ch["message"]["reasoning_content"] == "plan step", ch
            assert ch["message"]["content"] == "Sure!", ch
            tcs = ch["message"]["tool_calls"]
            assert len(tcs) == 1 and tcs[0]["type"] == "function"
            assert tcs[0]["function"]["name"] == "get_weather"
            assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "Tokyo"}

            # 3. OpenAI Thinking + Tools (SSE streaming)
            st, sse_txt = _http_req(port, "POST", "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "weather?"}],
                "enable_thinking": True,
                "tools": oai_tools,
                "max_tokens": 16,
                "stream": True,
            })
            assert st == 200
            r_buf, c_buf, tc_ev, fin_reason = "", "", [], None
            for line in sse_txt.splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    ev = json.loads(line[6:])
                    c0 = ev["choices"][0]
                    d = c0["delta"]
                    r_buf += d.get("reasoning_content", "")
                    c_buf += d.get("content", "")
                    if "tool_calls" in d:
                        tc_ev.extend(d["tool_calls"])
                    if c0.get("finish_reason") is not None:
                        fin_reason = c0["finish_reason"]
            assert r_buf == "plan step", f"SSE reasoning={r_buf!r}"
            assert c_buf == "Sure!", f"SSE content={c_buf!r}"
            assert len(tc_ev) == 1 and tc_ev[0]["function"]["name"] == "get_weather"
            assert json.loads(tc_ev[0]["function"]["arguments"]) == {"city": "Tokyo"}
            assert fin_reason == "tool_calls", fin_reason

            # 4. Anthropic Thinking + Tools (non-stream)
            anth_tools = [{
                "name": "get_weather",
                "description": "Get weather for a city",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            }]
            st, txt = _http_req(port, "POST", "/v1/messages", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "weather?"}],
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "tools": anth_tools,
                "max_tokens": 16,
                "stream": False,
            })
            assert st == 200, txt
            aj = json.loads(txt)
            assert aj["stop_reason"] == "tool_use", aj
            blks = {b["type"]: b for b in aj["content"]}
            assert blks["thinking"]["thinking"] == "plan step", aj
            assert blks["text"]["text"] == "Sure!", aj
            assert blks["tool_use"]["name"] == "get_weather" and blks["tool_use"]["input"] == {"city": "Tokyo"}

            # 5. Anthropic Thinking + Tools (SSE streaming)
            st, sse_anth = _http_req(port, "POST", "/v1/messages", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "weather?"}],
                "thinking": {"type": "enabled"},
                "tools": anth_tools,
                "max_tokens": 16,
                "stream": True,
            })
            assert st == 200
            a_think, a_text, a_tool_json, a_tool_name, a_stop = "", "", "", None, None
            for line in sse_anth.splitlines():
                if line.startswith("data: "):
                    ev = json.loads(line[6:])
                    et = ev.get("type")
                    if et == "content_block_start" and ev["content_block"]["type"] == "tool_use":
                        a_tool_name = ev["content_block"]["name"]
                    elif et == "content_block_delta":
                        d = ev["delta"]
                        if d["type"] == "thinking_delta":
                            a_think += d["thinking"]
                        elif d["type"] == "text_delta":
                            a_text += d["text"]
                        elif d["type"] == "input_json_delta":
                            a_tool_json += d["partial_json"]
                    elif et == "message_delta":
                        a_stop = ev["delta"].get("stop_reason")
            assert a_think == "plan step", a_think
            assert a_text == "Sure!", a_text
            assert a_tool_name == "get_weather" and json.loads(a_tool_json) == {"city": "Tokyo"}
            assert a_stop == "tool_use", a_stop
            print("[PASS] Test 8 (Thinking mode + OpenAI/Anthropic Tool Calling): non-stream & SSE verified")
        finally:
            proc.terminate()
            proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# Test 9: CORS Preflight & Concurrent Non-Blocking /health + /v1/models
# ---------------------------------------------------------------------------

def test_cors_and_concurrent_health() -> None:
    cfg = make_mini_qwen4_config()
    # Prevent EOS so generation runs for full max_tokens cleanly during concurrent probe.
    fixed = np.zeros((cfg["text_config"]["vocab_size"],), dtype=np.float32)
    fixed[0] = 5.0
    fixed[63] = -10.0
    w = _make_markov_weights(cfg, [], fixed_logits=fixed)

    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "model"
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(cfg))
        (mdir / "tokenizer.json").write_text(json.dumps(build_mini_tokenizer_json()))
        save_safetensors(w, mdir / "model.safetensors")

        port = _pick_free_port()
        proc = subprocess.Popen(
            [str(BIN), "serve", "--model", str(mdir), "--host", "127.0.0.1", "--port", str(port), "--no-mtp"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            _wait_server_ready(proc, port)

            # 1. OPTIONS CORS preflight
            st, hdrs, _ = _http_req_full(port, "OPTIONS", "/v1/chat/completions")
            assert st == 204, f"OPTIONS status={st}"
            assert hdrs.get("access-control-allow-origin") == "*", hdrs
            assert "POST" in hdrs.get("access-control-allow-methods", ""), hdrs

            # 2. CORS header on regular GET /health
            st, hdrs, _ = _http_req_full(port, "GET", "/health")
            assert st == 200 and hdrs.get("access-control-allow-origin") == "*", hdrs

            # 3. Concurrent /health & /v1/models while a long generation runs on another thread!
            gen_done = threading.Event()
            gen_result: dict[str, Any] = {}

            def run_long_gen() -> None:
                try:
                    s, _, raw = _http_req_full(port, "POST", "/v1/chat/completions", {
                        "model": "qwen4-35b-a3b",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 160,
                        "stream": False,
                    })
                    gen_result["status"] = s
                    gen_result["body"] = json.loads(raw.decode("utf-8"))
                finally:
                    gen_done.set()

            t = threading.Thread(target=run_long_gen)
            t.start()
            time.sleep(0.03)  # let inference acquire engine_mu_

            t0 = time.monotonic()
            st_h, hdr_h, _ = _http_req_full(port, "GET", "/health")
            st_m, hdr_m, _ = _http_req_full(port, "GET", "/v1/models")
            probe_ms = (time.monotonic() - t0) * 1000.0
            finished_before_gen = not gen_done.is_set()

            t.join(timeout=15)
            assert st_h == 200 and hdr_h.get("access-control-allow-origin") == "*"
            assert st_m == 200 and hdr_m.get("access-control-allow-origin") == "*"
            assert probe_ms < 250.0, f"/health blocked during inference ({probe_ms:.1f} ms)"
            assert gen_result.get("status") == 200
            assert gen_result["body"]["usage"]["completion_tokens"] == 160
            print(
                f"[PASS] Test 9 (CORS + non-blocking /health & /v1/models): "
                f"OPTIONS=204, concurrent probe={probe_ms:.1f}ms (overlapped={finished_before_gen})"
            )
        finally:
            proc.terminate()
            proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# Test 10: Sampling Fixes (top_k=0 top_p, min_p, repetition/presence/frequency penalties)
# ---------------------------------------------------------------------------

def test_sampling_and_penalties() -> None:
    cfg = make_mini_qwen4_config()
    V = cfg["text_config"]["vocab_size"]

    with tempfile.TemporaryDirectory() as td:
        # Part A: top_k=0 + top_p AND min_p filtering on exact known logits
        # Logits: tok 0 = 3.0 (e=20.09), tok 1 = 2.9 (e=18.17), tok 2..62 = 0.0 (e=1.0), eos 63 = -20.0
        # Total mass = 20.09 + 18.17 + 61 = 99.26 -> top 2 hold 38.5%, tail holds 61.5%.
        # With top_k=0, top_p=0.35 -> ONLY {0, 1} survive!
        # With top_k=0, top_p=1.0, min_p=0.5 -> p_i >= 0.5*p_max => ONLY {0, 1} survive!
        logits_a = np.zeros((V,), dtype=np.float32)
        logits_a[0] = 3.0
        logits_a[1] = 2.9
        logits_a[63] = -20.0
        mdir_a = Path(td) / "model_a"
        mdir_a.mkdir()
        (mdir_a / "config.json").write_text(json.dumps(cfg))
        (mdir_a / "tokenizer.json").write_text(json.dumps(build_mini_tokenizer_json()))
        save_safetensors(_make_markov_weights(cfg, [], fixed_logits=logits_a), mdir_a / "model.safetensors")

        # 1. top_k=0, top_p=1.0 -> samples from tail (>1) frequently
        unfiltered = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir_a), "--tokens", "5,6",
            "--gen-tokens", "30", "--no-mtp", "--temp", "1.0", "--top-k", "0", "--top-p", "1.0", "--seed", "123",
        ]).stdout)["tokens"]
        assert any(t not in (0, 1) for t in unfiltered), f"Expected tail tokens without top_p: {unfiltered}"

        # 2. top_k=0, top_p=0.35 -> strictly restricted to {0, 1}!
        top_p_only = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir_a), "--tokens", "5,6",
            "--gen-tokens", "30", "--no-mtp", "--temp", "1.0", "--top-k", "0", "--top-p", "0.35", "--seed", "123",
        ]).stdout)["tokens"]
        assert set(top_p_only).issubset({0, 1}), f"top_p failed when top_k=0: {top_p_only}"

        # 3. top_k=0, top_p=1.0, min_p=0.5 -> strictly restricted to {0, 1}!
        min_p_only = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir_a), "--tokens", "5,6",
            "--gen-tokens", "30", "--no-mtp", "--temp", "1.0", "--top-k", "0", "--top-p", "1.0",
            "--min-p", "0.5", "--seed", "123",
        ]).stdout)["tokens"]
        assert set(min_p_only).issubset({0, 1}), f"min_p failed: {min_p_only}"

        # Part B: repetition_penalty, presence_penalty, frequency_penalty (exact deterministic checks!)
        logits_b = np.zeros((V,), dtype=np.float32)
        logits_b[0] = 4.0
        logits_b[1] = 3.0
        logits_b[2] = 2.0
        logits_b[3] = 1.5
        logits_b[63] = -20.0
        mdir_b = Path(td) / "model_b"
        mdir_b.mkdir()
        (mdir_b / "config.json").write_text(json.dumps(cfg))
        (mdir_b / "tokenizer.json").write_text(json.dumps(build_mini_tokenizer_json()))
        save_safetensors(_make_markov_weights(cfg, [], fixed_logits=logits_b), mdir_b / "model.safetensors")

        base = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir_b), "--tokens", "10,11", "--gen-tokens", "4", "--no-mtp",
        ]).stdout)["tokens"]
        assert base == [0, 0, 0, 0], base

        # repetition_penalty=2.0: step0->0(4.0), step1->1(3.0 vs 4/2=2.0)
        rep = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir_b), "--tokens", "10,11", "--gen-tokens", "4", "--no-mtp",
            "--repetition-penalty", "2.0",
        ]).stdout)["tokens"]
        assert rep[:2] == [0, 1], f"repetition_penalty unexpected: {rep}"

        # presence_penalty=3.0: step0->0(4), step1->1(3 vs 1), step2->2(2 vs 1,0), step3->3(1.5 vs 1,0,-1)
        pres = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir_b), "--tokens", "10,11", "--gen-tokens", "4", "--no-mtp",
            "--presence-penalty", "3.0",
        ]).stdout)["tokens"]
        assert pres == [0, 1, 2, 3], f"presence_penalty unexpected: {pres}"

        # frequency_penalty=0.8: step0->0(4.0), step1->0(3.2>3.0), step2->1(3.0>2.4), step3->0(2.4>2.2)
        freq = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir_b), "--tokens", "10,11", "--gen-tokens", "4", "--no-mtp",
            "--frequency-penalty", "0.8",
        ]).stdout)["tokens"]
        assert freq == [0, 0, 1, 0], f"frequency_penalty unexpected: {freq}"

        # Verify MTP parity under active penalties (--mtp vs --no-mtp exact match!)
        w_mtp = generate_mini_weights(cfg, seed=717, include_mtp=True, mtp_mode="partial")
        mdir_m = Path(td) / "model_m"
        mdir_m.mkdir()
        (mdir_m / "config.json").write_text(json.dumps(cfg))
        (mdir_m / "tokenizer.json").write_text(json.dumps(build_mini_tokenizer_json()))
        save_safetensors(w_mtp, mdir_m / "model.safetensors")
        no_mtp_p = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir_m), "--tokens", "1,2,3,4", "--gen-tokens", "12",
            "--no-mtp", "--repetition-penalty", "1.3", "--presence-penalty", "0.5", "--frequency-penalty", "0.2",
        ]).stdout)["tokens"]
        yes_mtp_p = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir_m), "--tokens", "1,2,3,4", "--gen-tokens", "12",
            "--mtp", "--mtp-depth", "3", "--repetition-penalty", "1.3", "--presence-penalty", "0.5", "--frequency-penalty", "0.2",
        ]).stdout)["tokens"]
        assert no_mtp_p == yes_mtp_p, f"MTP penalty mismatch: {no_mtp_p} vs {yes_mtp_p}"
        print("[PASS] Test 10 (Sampling top_k=0 top_p, min_p & repetition/presence/frequency penalties + MTP parity)")


# ---------------------------------------------------------------------------
# Test 11: config.json Top-Level root["mtp"] Parsing
# ---------------------------------------------------------------------------

def test_root_mtp_config_parsing() -> None:
    cfg = make_mini_qwen4_config()
    cfg["mtp"] = {
        "num_hidden_layers": 2,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "rope_theta": 500000.0,
    }
    assert "mtp" not in cfg["text_config"]
    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "model"
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(cfg))
        got = json.loads(run_engine(["verify-fixture", "--model", str(mdir), "--dump-config"]).stdout)
        assert got["mtp_num_hidden_layers"] == 2, got
        assert got["mtp_num_experts"] == 16, got
        assert got["mtp_num_experts_per_tok"] == 4, got
        assert abs(got["mtp_rope_theta"] - 500000.0) < 1e-1, got
        print("[PASS] Test 11 (config.json root['mtp'] parsing): layers=2, experts=16, topk=4, rope_theta=500000")


# ---------------------------------------------------------------------------
# Test 12: SSD Prefix Cache LRU Capacity Cap (--cache-max-gb + mtime touch)
# ---------------------------------------------------------------------------

def test_prefix_cache_lru_eviction() -> None:
    cfg = make_mini_qwen4_config()
    w = generate_mini_weights(cfg, seed=808, include_mtp=False)
    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "model"
        cdir = Path(td) / "cache"
        mdir.mkdir(); cdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(cfg))
        (mdir / "tokenizer.json").write_text(json.dumps(build_mini_tokenizer_json()))
        save_safetensors(w, mdir / "model.safetensors")

        # Three distinct 20-token prompts (each saves exactly 1 .q4state file of identical size S).
        p1 = ",".join(str((i + 1) % 58) for i in range(20))
        p2 = ",".join(str((i + 15) % 58) for i in range(20))
        p3 = ",".join(str((i + 30) % 58) for i in range(20))

        # Populate P1 (unlimited) to measure exact single-file size S.
        r1 = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", p1,
            "--gen-tokens", "2", "--no-mtp", "--cache-dir", str(cdir), "--cache-max-gb", "0",
        ]).stdout)
        assert r1["cached_prefix_tokens"] == 0
        files = list(cdir.glob("*.q4state"))
        assert len(files) == 1
        single_sz = files[0].stat().st_size
        # Capacity = 2.5 * single_sz -> holds at most 2 .q4state files!
        cap_gb = f"{(2.5 * single_sz) / (1024.0 ** 3):.12f}"

        time.sleep(0.02)
        # Save P2 -> 2 files in cache (P1 older, P2 newer).
        r2 = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", p2,
            "--gen-tokens", "2", "--no-mtp", "--cache-dir", str(cdir), "--cache-max-gb", cap_gb,
        ]).stdout)
        assert r2["cached_prefix_tokens"] == 0
        assert len(list(cdir.glob("*.q4state"))) == 2

        time.sleep(0.02)
        # Touch P1 via cache hit -> updates P1 mtime so P2 becomes LRU!
        r1_hit = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", p1,
            "--gen-tokens", "2", "--no-mtp", "--cache-dir", str(cdir), "--cache-max-gb", cap_gb,
        ]).stdout)
        assert r1_hit["cached_prefix_tokens"] == 19, r1_hit

        time.sleep(0.02)
        # Save P3 -> triggers eviction of LRU entry (P2), preserving P1 & P3!
        r3 = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", p3,
            "--gen-tokens", "2", "--no-mtp", "--cache-dir", str(cdir), "--cache-max-gb", cap_gb,
        ]).stdout)
        assert r3["cached_prefix_tokens"] == 0

        remaining = list(cdir.glob("*.q4state"))
        total_sz = sum(f.stat().st_size for f in remaining)
        assert len(remaining) == 2 and total_sz <= int(2.5 * single_sz), (len(remaining), total_sz)

        # Verify P1 and P3 still HIT, while P2 was evicted (MISS)!
        hit_p1 = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", p1,
            "--gen-tokens", "2", "--no-mtp", "--cache-dir", str(cdir), "--cache-max-gb", "0",
        ]).stdout)
        hit_p3 = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", p3,
            "--gen-tokens", "2", "--no-mtp", "--cache-dir", str(cdir), "--cache-max-gb", "0",
        ]).stdout)
        miss_p2 = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", p2,
            "--gen-tokens", "2", "--no-mtp", "--cache-dir", str(cdir), "--cache-max-gb", "0",
        ]).stdout)
        assert hit_p1["cached_prefix_tokens"] == 19, hit_p1
        assert hit_p3["cached_prefix_tokens"] == 19, hit_p3
        assert miss_p2["cached_prefix_tokens"] == 0, miss_p2
        print(f"[PASS] Test 12 (SSD Prefix Cache LRU eviction): cap={int(2.5*single_sz)}B, P1+P3 kept, P2 evicted")


# ---------------------------------------------------------------------------
# Test 13: Batched MoE Cross-Token Grouping Exact FP32 Parity (T=4, T=8 vs T=1)
# ---------------------------------------------------------------------------

def test_batched_moe_parity() -> None:
    cfg = make_mini_qwen4_config()
    w_dense = generate_mini_weights(cfg, seed=909, include_mtp=False)

    for label, bits in (("4bit-bf16", 4), ("8bit-bf16", 8)):
        qcfg, qt, _, bf_keys = quantize_weights_dict(cfg, w_dense, bits, gs=32, bf16_scales=True)
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "model"
            o1 = Path(td) / "o1"
            o4 = Path(td) / "o4"
            o8 = Path(td) / "o8"
            for p in (mdir, o1, o4, o8):
                p.mkdir()
            (mdir / "config.json").write_text(json.dumps(qcfg))
            save_safetensors(qt, mdir / "model.safetensors", bf16_keys=bf_keys)

            # 8 tokens: T=1 (8 chunks of 1, ungrouped) vs T=4 (2 chunks of 4, grouped) vs T=8 (1 chunk of 8, multi-tile grouped!)
            toks = ",".join(str((i * 7 + 3) % 60) for i in range(8))
            run_engine(["verify-fixture", "--model", str(mdir), "--tokens", toks, "--chunks", "1,1,1,1,1,1,1,1", "--out-dir", str(o1), "--kv-f32", "--ple-ram"])
            run_engine(["verify-fixture", "--model", str(mdir), "--tokens", toks, "--chunks", "4,4", "--out-dir", str(o4), "--kv-f32", "--ple-ram"])
            run_engine(["verify-fixture", "--model", str(mdir), "--tokens", toks, "--chunks", "8", "--out-dir", str(o8), "--kv-f32", "--ple-ram"])

            h1 = np.concatenate([np.fromfile(o1 / f"c{i}_h.bin", dtype=np.float32) for i in range(8)])
            l1 = np.concatenate([np.fromfile(o1 / f"c{i}_logits.bin", dtype=np.float32) for i in range(8)])
            h4 = np.concatenate([np.fromfile(o4 / f"c{i}_h.bin", dtype=np.float32) for i in range(2)])
            l4 = np.concatenate([np.fromfile(o4 / f"c{i}_logits.bin", dtype=np.float32) for i in range(2)])
            h8 = np.fromfile(o8 / "c0_h.bin", dtype=np.float32)
            l8 = np.fromfile(o8 / "c0_logits.bin", dtype=np.float32)

            err_t4 = max(float(np.max(np.abs(h4 - h1))), float(np.max(np.abs(l4 - l1))))
            err_t8 = max(float(np.max(np.abs(h8 - h1))), float(np.max(np.abs(l8 - l1))))
            assert err_t4 < 1e-4, f"{label} T=4 vs T=1 max_err={err_t4:.3e}"
            assert err_t8 < 1e-4, f"{label} T=8 vs T=1 max_err={err_t8:.3e}"
            print(f"[PASS] Test 13 (Batched MoE grouping parity {label}): T=4_vs_T=1={err_t4:.3e}, T=8_vs_T=1={err_t8:.3e}")


# ---------------------------------------------------------------------------
# Test 14: Claude Code Anthropic API Compatibility
#   - POST /v1/messages/count_tokens
#   - Transfer-Encoding: chunked request body
#   - thinking: { type: "adaptive" } + signature / signature_delta
#   - message_start.message.usage + stop_reason/stop_sequence + model echo
#   - Anthropic error envelope on /v1/messages errors
# ---------------------------------------------------------------------------

def test_claude_code_anthropic_compat() -> None:
    cfg = make_mini_qwen4_config()
    tok_json = build_mini_tokenizer_json()
    vocab = tok_json["model"]["vocab"]
    pieces = {
        10: "<think>step</think>ok",
    }
    for k in [k for k, v in vocab.items() if v in pieces]:
        del vocab[k]
    for tid, s in pieces.items():
        vocab[_bytes_to_bpe_str(s.encode("utf-8"))] = tid

    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "model"
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(cfg))
        (mdir / "tokenizer.json").write_text(json.dumps(tok_json))
        save_safetensors(_make_markov_weights(cfg, [10]), mdir / "model.safetensors")

        port = _pick_free_port()
        proc = subprocess.Popen(
            [str(BIN), "serve", "--model", str(mdir), "--host", "127.0.0.1", "--port", str(port), "--no-mtp"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            _wait_server_ready(proc, port)

            # 1. POST /v1/messages/count_tokens
            st, txt = _http_req(port, "POST", "/v1/messages/count_tokens", {
                "model": "claude-sonnet-4-5",
                "system": [{"type": "text", "text": "You are Claude Code."}],
                "tools": [{"name": "bash", "description": "Run shell", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "hi"}],
            })
            assert st == 200, f"count_tokens failed: {st} {txt}"
            ct_j = json.loads(txt)
            assert ct_j["input_tokens"] > 0, ct_j

            # 2. Transfer-Encoding: chunked POST to /v1/messages with thinking.type == "adaptive" (non-stream)
            payload_bytes = json.dumps({
                "model": "claude-sonnet-4-5",
                "system": [{"type": "text", "text": "You are Claude Code."}],
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "adaptive"},
                "max_tokens": 8,
                "stream": False,
            }).encode("utf-8")
            # Split payload across 3 HTTP chunks to exercise chunked framing!
            c1, c2, c3 = payload_bytes[:25], payload_bytes[25:70], payload_bytes[70:]
            chunked_body = (
                f"{len(c1):x}\r\n".encode() + c1 + b"\r\n"
                + f"{len(c2):x}\r\n".encode() + c2 + b"\r\n"
                + f"{len(c3):x}\r\n".encode() + c3 + b"\r\n"
                + b"0\r\n\r\n"
            )
            raw_req = (
                b"POST /v1/messages HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"anthropic-version: 2023-06-01\r\n"
                b"anthropic-beta: interleaved-thinking-2025-05-14\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Connection: close\r\n\r\n"
                + chunked_body
            )
            with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
                s.sendall(raw_req)
                raw_resp = b""
                while True:
                    d = s.recv(4096)
                    if not d:
                        break
                    raw_resp += d
            hdr_b, _, body_b = raw_resp.partition(b"\r\n\r\n")
            assert b"200 OK" in hdr_b, raw_resp
            j = json.loads(body_b.decode("utf-8"))
            assert j["model"] == "claude-sonnet-4-5", j
            assert j["stop_sequence"] is None, j
            t_blocks = [b for b in j["content"] if b["type"] == "thinking"]
            assert len(t_blocks) == 1 and t_blocks[0]["thinking"] == "step" and t_blocks[0]["signature"], j

            # 3. SSE streaming with thinking: adaptive -> verify message_start.usage & signature_delta
            st, sse = _http_req(port, "POST", "/v1/messages", {
                "model": "claude-opus-4-6",
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "adaptive"},
                "max_tokens": 8,
                "stream": True,
            })
            assert st == 200, sse
            events = []
            for block in sse.strip().split("\n\n"):
                ev_name, ev_data = None, None
                for line in block.splitlines():
                    if line.startswith("event: "):
                        ev_name = line[7:]
                    elif line.startswith("data: "):
                        ev_data = json.loads(line[6:])
                if ev_name and ev_data:
                    events.append((ev_name, ev_data))
            mstart = [d for n, d in events if n == "message_start"][0]["message"]
            assert mstart["model"] == "claude-opus-4-6", mstart
            assert mstart["usage"]["input_tokens"] > 0 and mstart["usage"]["output_tokens"] == 0, mstart
            assert mstart["stop_reason"] is None and mstart["stop_sequence"] is None, mstart
            sig_deltas = [
                d for n, d in events
                if n == "content_block_delta" and d["delta"].get("type") == "signature_delta"
            ]
            assert len(sig_deltas) == 1 and sig_deltas[0]["delta"]["signature"], events

            # 4. Anthropic error envelope on malformed JSON to /v1/messages
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request("POST", "/v1/messages", body="{bad json", headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                err_j = json.loads(resp.read().decode("utf-8"))
                assert resp.status == 400 and err_j["type"] == "error" and err_j["error"]["type"] == "invalid_request_error", err_j
            finally:
                conn.close()

            print(f"[PASS] Test 14 (Claude Code Anthropic compat): count_tokens={ct_j['input_tokens']}, chunked=OK, adaptive+signature+usage+error=OK")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


# ---------------------------------------------------------------------------
# Test 15: 2-Tier RAM L1 Multi-Turn Prefix Cache + Strided SSD Checkpoints
# ---------------------------------------------------------------------------

def test_ram_l1_and_strided_prefix_cache() -> None:
    cfg = make_mini_qwen4_config()
    cfg["text_config"]["max_position_embeddings"] = 512
    tok_json = build_mini_tokenizer_json()
    w = generate_mini_weights(cfg, seed=1515, include_mtp=True, mtp_mode="high")

    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "model"
        cdir = Path(td) / "ssd_cache"
        mdir.mkdir()
        cdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(cfg))
        (mdir / "tokenizer.json").write_text(json.dumps(tok_json))
        save_safetensors(w, mdir / "model.safetensors")

        # Part A: In-process RAM L1 multi-turn hit (with MTP ON, zero SSD files!)
        port_ram = _pick_free_port()
        proc_ram = subprocess.Popen(
            [str(BIN), "serve", "--model", str(mdir), "--host", "127.0.0.1", "--port", str(port_ram),
             "--ram-cache-mb", "64", "--mtp", "--mtp-depth", "3"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        port_nocache = _pick_free_port()
        proc_nc = subprocess.Popen(
            [str(BIN), "serve", "--model", str(mdir), "--host", "127.0.0.1", "--port", str(port_nocache),
             "--ram-cache-mb", "0", "--no-mtp"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            _wait_server_ready(proc_ram, port_ram)
            _wait_server_ready(proc_nc, port_nocache)

            sys_prompt = "You are a concise coding assistant working on q4engine."
            # Turn 1 (Claude Code adaptive thinking mode): cold miss -> populates RAM L1 with prompt + generated assistant tokens
            st1, body1 = _http_req(port_ram, "POST", "/v1/messages", {
                "model": "qwen4",
                "system": sys_prompt,
                "messages": [{"role": "user", "content": "hello world please explain"}],
                "thinking": {"type": "adaptive"},
                "max_tokens": 6,
                "temperature": 0.0,
                "stream": False,
            })
            assert st1 == 200, (st1, body1)
            j1 = json.loads(body1)
            assert j1["usage"]["cache_read_input_tokens"] == 0, j1["usage"]
            t1_total = j1["usage"]["input_tokens"]
            a1_text = j1["content"][0]["text"]
            assert len(a1_text) > 0, j1

            # Turn 2: multi-turn continuation (same system + Turn 1 user + Turn 1 assistant + new user)
            turn2_req = {
                "model": "qwen4",
                "system": sys_prompt,
                "messages": [
                    {"role": "user", "content": "hello world please explain"},
                    {"role": "assistant", "content": a1_text},
                    {"role": "user", "content": "now optimize it"},
                ],
                "thinking": {"type": "adaptive"},
                "max_tokens": 6,
                "temperature": 0.0,
                "stream": False,
            }
            st2, body2 = _http_req(port_ram, "POST", "/v1/messages", turn2_req)
            assert st2 == 200, (st2, body2)
            j2 = json.loads(body2)
            cached_t2 = j2["usage"]["cache_read_input_tokens"]
            # Must hit PAST Turn 1 prompt into Turn 1's generated assistant response!
            assert cached_t2 > t1_total, f"Expected RAM L1 multi-turn hit > {t1_total}, got {j2['usage']}"

            # Verify exact output parity against uncached --no-mtp reference!
            st_ref, body_ref = _http_req(port_nocache, "POST", "/v1/messages", turn2_req)
            assert st_ref == 200, (st_ref, body_ref)
            j_ref = json.loads(body_ref)
            assert j2["content"] == j_ref["content"], f"RAM L1 parity mismatch: {j2['content']} vs {j_ref['content']}"
            assert j_ref["usage"]["cache_read_input_tokens"] == 0, j_ref["usage"]

            # Non-thinking multi-turn: pre-<think> RAM L1 boundary prevents fallback to 64-token checkpoint!
            st_nt1, body_nt1 = _http_req(port_ram, "POST", "/v1/messages", {
                "model": "qwen4",
                "system": "Different system prompt for non-thinking boundary test in q4engine.",
                "messages": [{"role": "user", "content": "check non thinking prefix boundary"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": False,
            })
            assert st_nt1 == 200, (st_nt1, body_nt1)
            j_nt1 = json.loads(body_nt1)
            st_nt2, body_nt2 = _http_req(port_ram, "POST", "/v1/messages", {
                "model": "qwen4",
                "system": "Different system prompt for non-thinking boundary test in q4engine.",
                "messages": [
                    {"role": "user", "content": "check non thinking prefix boundary"},
                    {"role": "assistant", "content": j_nt1["content"][0]["text"]},
                    {"role": "user", "content": "followup"},
                ],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": False,
            })
            assert st_nt2 == 200, (st_nt2, body_nt2)
            j_nt2 = json.loads(body_nt2)
            cached_nt2 = j_nt2["usage"]["cache_read_input_tokens"]
            assert cached_nt2 > 64, f"Expected pre-<think> RAM boundary hit > 64, got {j_nt2['usage']}"
        finally:
            for p in (proc_ram, proc_nc):
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()

        # Part B: Adaptive strided SSD checkpoints (64..256 stride=64, >256 stride=512)
        p320 = ",".join(str((i * 5 + 1) % 58) for i in range(320))
        r320 = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", p320,
            "--gen-tokens", "2", "--no-mtp", "--cache-dir", str(cdir), "--ram-cache-mb", "0",
        ]).stdout)
        assert r320["cached_prefix_tokens"] == 0, r320
        ssd_files = list(cdir.glob("*.q4state"))
        # Checkpoints at 64, 128, 192, 256, plus prompt_len-1 (319) = exactly 5 files!
        assert len(ssd_files) == 5, f"Expected 5 adaptive strided checkpoints, got {len(ssd_files)}"

        # Branching at token 260 must hit the 256-token checkpoint!
        p_branch = ",".join(
            [str((i * 5 + 1) % 58) for i in range(260)] + [str((i + 7) % 58) for i in range(20)]
        )
        r_br = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", p_branch,
            "--gen-tokens", "2", "--no-mtp", "--cache-dir", str(cdir), "--ram-cache-mb", "0",
        ]).stdout)
        assert r_br["cached_prefix_tokens"] == 256, r_br
        print(f"[PASS] Test 15 (RAM L1 multi-turn + adaptive SSD stride): ram_hit={cached_t2}t (>t1={t1_total}t), ssd_files=5, branch_hit=256")


# ---------------------------------------------------------------------------
# Test 16: 8-bit QSA KV Cache Quantization (--kv-q8) Accuracy & Cache Round-Trip
# ---------------------------------------------------------------------------

def test_kv_q8_quantization_and_cache_roundtrip() -> None:
    cfg = make_mini_qwen4_config()
    cfg["text_config"]["head_dim"] = 32
    cfg["text_config"]["partial_rotary_factor"] = 0.5  # rotary_dim=16, half_rot=8 (non-multiple of 32!)
    w_dense = generate_mini_weights(cfg, seed=1616, include_mtp=True, mtp_mode="high")
    qcfg, qt, _, bf_keys = quantize_weights_dict(cfg, w_dense, 4, gs=32, bf16_scales=True)

    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "model"
        cdir = Path(td) / "cache"
        of32 = Path(td) / "of32"
        obf16 = Path(td) / "obf16"
        oq8 = Path(td) / "oq8"
        for p in (mdir, cdir, of32, obf16, oq8):
            p.mkdir()
        (mdir / "config.json").write_text(json.dumps(qcfg))
        (mdir / "tokenizer.json").write_text(json.dumps(build_mini_tokenizer_json()))
        save_safetensors(qt, mdir / "model.safetensors", bf16_keys=bf_keys)

        # 24 tokens -> complete_cnt=12 > block_topk=4 -> exercises BOTH dense causal & sparse QSA!
        toks24 = ",".join(str((i * 11 + 2) % 58) for i in range(24))
        run_engine(["verify-fixture", "--model", str(mdir), "--tokens", toks24, "--chunks", "16,8", "--out-dir", str(of32), "--kv-f32", "--ple-ram"])
        run_engine(["verify-fixture", "--model", str(mdir), "--tokens", toks24, "--chunks", "16,8", "--out-dir", str(obf16), "--ple-ram"])
        run_engine(["verify-fixture", "--model", str(mdir), "--tokens", toks24, "--chunks", "16,8", "--out-dir", str(oq8), "--kv-q8", "--ple-ram"])

        lg_f32 = np.fromfile(of32 / "c1_logits.bin", dtype=np.float32).reshape(8, -1)
        lg_bf16 = np.fromfile(obf16 / "c1_logits.bin", dtype=np.float32).reshape(8, -1)
        lg_q8 = np.fromfile(oq8 / "c1_logits.bin", dtype=np.float32).reshape(8, -1)

        err_bf16 = float(np.max(np.abs(lg_bf16 - lg_f32)))
        err_q8 = float(np.max(np.abs(lg_q8 - lg_f32)))
        assert err_q8 < 5e-2, f"Q8 KV cache error too high vs F32: {err_q8:.3e}"
        assert int(np.argmax(lg_q8[-1])) == int(np.argmax(lg_f32[-1])), (
            f"Q8 final argmax mismatch: {int(np.argmax(lg_q8[-1]))} vs {int(np.argmax(lg_f32[-1]))}"
        )

        # Verify --kv-q8 + Lightning MTP parity (--mtp vs --no-mtp exact match!)
        gen_q8_nomtp = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", toks24,
            "--gen-tokens", "10", "--no-mtp", "--kv-q8",
        ]).stdout)["tokens"]
        gen_q8_mtp = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", toks24,
            "--gen-tokens", "10", "--mtp", "--mtp-depth", "3", "--kv-q8",
        ]).stdout)["tokens"]
        assert gen_q8_nomtp == gen_q8_mtp, f"Q8 MTP parity mismatch: {gen_q8_nomtp} vs {gen_q8_mtp}"

        # Verify --kv-q8 Prefix Cache export_state (Q8->BF16) -> import_state (BF16->Q8) round-trip!
        r_save = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", toks24,
            "--gen-tokens", "10", "--no-mtp", "--kv-q8", "--cache-dir", str(cdir),
        ]).stdout)
        assert r_save["cached_prefix_tokens"] == 0 and r_save["tokens"] == gen_q8_nomtp, r_save
        r_hit = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", toks24,
            "--gen-tokens", "10", "--no-mtp", "--kv-q8", "--cache-dir", str(cdir),
        ]).stdout)
        assert r_hit["cached_prefix_tokens"] == 23, r_hit
        assert r_hit["tokens"] == gen_q8_nomtp, f"Q8 prefix cache round-trip mismatch: {r_hit['tokens']} vs {gen_q8_nomtp}"
        print(f"[PASS] Test 16 (8-bit QSA KV --kv-q8): max_err_vs_f32={err_q8:.3e} (bf16={err_bf16:.3e}), MTP+Cache parity=OK")


# ---------------------------------------------------------------------------
# Test 17: Fused HC (8-bit K<=256), Chunked Parallel GDN (Dk=128 WY+MMA),
#          and QSA head_dim=256 Vectorized Split-KV FlashDecoding Parity
# ---------------------------------------------------------------------------

def test_hc_fusion_chunked_gdn_and_qsa_split_kv() -> None:
    # Part A: Fused 8-bit HC (hc_down_silu_8bit_t1, hc_up_mix_8bit_t1, hc_up_mix_8bit_small_t)
    #         + Prefill MoE MMA (T=16, 4-bit) + Chunked Parallel GDN (Dk=128, Dv=32)
    cfg_gdn = make_mini_qwen4_config(vocab_size=64, hidden_size=64)
    tc = cfg_gdn["text_config"]
    tc["hc_count"] = 4
    tc["hc_lowrank"] = 64              # multiple of 32 & <=256 -> triggers fused HC kernels!
    tc["linear_num_key_heads"] = 1
    tc["linear_num_value_heads"] = 2
    tc["linear_key_head_dim"] = 128    # exact Dk=128 -> triggers gdn_chunk16_prep + gdn_chunk16_state_mma!
    tc["linear_value_head_dim"] = 32   # multiple of 16!
    tc["head_dim"] = 32
    tc["moe_intermediate_size"] = 64
    tc["shared_expert_intermediate_size"] = 64
    tc["ple_layer_ids"] = []
    tc["max_position_embeddings"] = 512

    w_gdn = generate_mini_weights(cfg_gdn, seed=1717, include_mtp=False)

    with tempfile.TemporaryDirectory() as td:
        # 1. Exact FP32 dense weights: Chunked Parallel GDN (T=20 non-multiple of 16 & T=32) vs T=1 sequential!
        md_dense = Path(td) / "gdn_dense"
        o1, o20, o32 = Path(td) / "o1", Path(td) / "o20", Path(td) / "o32"
        for p in (md_dense, o1, o20, o32):
            p.mkdir()
        (md_dense / "config.json").write_text(json.dumps(cfg_gdn))
        save_safetensors(w_gdn, md_dense / "model.safetensors")

        toks32 = ",".join(str((i * 9 + 5) % 58) for i in range(32))
        run_engine(["verify-fixture", "--model", str(md_dense), "--tokens", toks32,
                    "--chunks", ",".join(["1"] * 32), "--out-dir", str(o1), "--kv-f32", "--ple-ram"])
        run_engine(["verify-fixture", "--model", str(md_dense), "--tokens", toks32,
                    "--chunks", "20,12", "--out-dir", str(o20), "--kv-f32", "--ple-ram"])
        run_engine(["verify-fixture", "--model", str(md_dense), "--tokens", toks32,
                    "--chunks", "32", "--out-dir", str(o32), "--kv-f32", "--ple-ram"])

        lg1 = np.concatenate([np.fromfile(o1 / f"c{i}_logits.bin", dtype=np.float32) for i in range(32)])
        lg20 = np.concatenate([np.fromfile(o20 / "c0_logits.bin", dtype=np.float32),
                               np.fromfile(o20 / "c1_logits.bin", dtype=np.float32)])
        lg32 = np.fromfile(o32 / "c0_logits.bin", dtype=np.float32)
        s1 = np.fromfile(o1 / "c31_L0_ssm.bin", dtype=np.float32)
        s20 = np.fromfile(o20 / "c1_L0_ssm.bin", dtype=np.float32)
        s32 = np.fromfile(o32 / "c0_L0_ssm.bin", dtype=np.float32)

        err_gdn20 = max(float(np.max(np.abs(lg20 - lg1))), float(np.max(np.abs(s20 - s1))))
        err_gdn32 = max(float(np.max(np.abs(lg32 - lg1))), float(np.max(np.abs(s32 - s1))))
        assert err_gdn20 < 1e-4, f"Chunked GDN (20+12) vs T=1 mismatch: {err_gdn20:.3e}"
        assert err_gdn32 < 1e-4, f"Chunked GDN (32) vs T=1 mismatch: {err_gdn32:.3e}"

        # 2. 8-bit HC fusion parity (T=1 hc_down_silu_8bit_t1 + hc_up_mix_8bit_t1 vs T=4 hc_up_mix_8bit_small_t)
        qcfg8, qt8, _, bf8 = quantize_weights_dict(cfg_gdn, w_gdn, 8, gs=32, bf16_scales=True)
        md_q8 = Path(td) / "hc_q8"
        oh1, oh4 = Path(td) / "oh1", Path(td) / "oh4"
        for p in (md_q8, oh1, oh4):
            p.mkdir()
        (md_q8 / "config.json").write_text(json.dumps(qcfg8))
        save_safetensors(qt8, md_q8 / "model.safetensors", bf16_keys=bf8)
        toks8 = ",".join(str((i * 7 + 1) % 58) for i in range(8))
        run_engine(["verify-fixture", "--model", str(md_q8), "--tokens", toks8,
                    "--chunks", "1,1,1,1,1,1,1,1", "--out-dir", str(oh1), "--kv-f32", "--ple-ram"])
        run_engine(["verify-fixture", "--model", str(md_q8), "--tokens", toks8,
                    "--chunks", "4,4", "--out-dir", str(oh4), "--kv-f32", "--ple-ram"])
        lh1 = np.concatenate([np.fromfile(oh1 / f"c{i}_logits.bin", dtype=np.float32) for i in range(8)])
        lh4 = np.concatenate([np.fromfile(oh4 / "c0_logits.bin", dtype=np.float32),
                              np.fromfile(oh4 / "c1_logits.bin", dtype=np.float32)])
        err_hc = float(np.max(np.abs(lh4 - lh1)))
        assert err_hc < 1e-4, f"Fused 8-bit HC T=4 vs T=1 mismatch: {err_hc:.3e}"

        # Part B: QSA head_dim=256 vectorized loads + Split-KV FlashDecoding (T<=4, num_attend>=256)
        cfg_qsa = make_mini_qwen4_config(vocab_size=64, hidden_size=32)
        tcq = cfg_qsa["text_config"]
        tcq["num_hidden_layers"] = 1
        tcq["layer_types"] = ["qwen_sparse_attention"]
        tcq["num_attention_heads"] = 4
        tcq["num_key_value_heads"] = 2
        tcq["head_dim"] = 256              # exact Qwen4 head_dim=256 -> vectorized packed_char4/ushort4/float4!
        tcq["partial_rotary_factor"] = 0.25
        tcq["indexer_compress_ratio"] = 4
        tcq["indexer_block_topk"] = 64     # 64*4 = 256 -> sparse + Split-KV active for seq >= 260!
        tcq["ple_layer_ids"] = []
        tcq["max_position_embeddings"] = 512

        w_qsa = generate_mini_weights(cfg_qsa, seed=1718, include_mtp=False)
        md_qsa = Path(td) / "qsa256"
        osplit, onosplit, oq8_sp = Path(td) / "osplit", Path(td) / "onosplit", Path(td) / "oq8_sp"
        for p in (md_qsa, osplit, onosplit, oq8_sp):
            p.mkdir()
        (md_qsa / "config.json").write_text(json.dumps(cfg_qsa))
        save_safetensors(w_qsa, md_qsa / "model.safetensors")

        # 268 tokens:
        #   - chunks=[260, 4, 4] -> last two chunks (T=4, num_attend>=260) run Split-KV FlashDecoding!
        #   - chunks=[260, 8]    -> last chunk (T=8 > 4) runs single-TG qsa_sparse_gqa_gated!
        toks268 = ",".join(str((i * 13 + 3) % 58) for i in range(268))
        run_engine(["verify-fixture", "--model", str(md_qsa), "--tokens", toks268,
                    "--chunks", "260,4,4", "--out-dir", str(osplit), "--kv-f32", "--ple-ram"])
        run_engine(["verify-fixture", "--model", str(md_qsa), "--tokens", toks268,
                    "--chunks", "260,8", "--out-dir", str(onosplit), "--kv-f32", "--ple-ram"])
        run_engine(["verify-fixture", "--model", str(md_qsa), "--tokens", toks268,
                    "--chunks", "260,4,4", "--out-dir", str(oq8_sp), "--kv-q8", "--ple-ram"])

        ls_sp = np.concatenate([np.fromfile(osplit / "c1_logits.bin", dtype=np.float32),
                                np.fromfile(osplit / "c2_logits.bin", dtype=np.float32)])
        ls_ref = np.fromfile(onosplit / "c1_logits.bin", dtype=np.float32)
        ls_q8 = np.concatenate([np.fromfile(oq8_sp / "c1_logits.bin", dtype=np.float32),
                                np.fromfile(oq8_sp / "c2_logits.bin", dtype=np.float32)])

        err_split = float(np.max(np.abs(ls_sp - ls_ref)))
        err_q8_256 = float(np.max(np.abs(ls_q8 - ls_ref)))
        assert err_split < 1e-4, f"QSA Split-KV vs single-TG mismatch: {err_split:.3e}"
        assert err_q8_256 < 5e-2, f"QSA head_dim=256 Q8 Split-KV error too high: {err_q8_256:.3e}"
        print(f"[PASS] Test 17 (HC fusion + Chunked GDN + QSA256 Split-KV): gdn20={err_gdn20:.3e}, gdn32={err_gdn32:.3e}, hc={err_hc:.3e}, split_kv={err_split:.3e}, q8_256={err_q8_256:.3e}")


# ---------------------------------------------------------------------------
# Test 18: Single-CmdBuf Greedy MTP Drafting + Cache-Hit Suffix MTP Priming
# ---------------------------------------------------------------------------

def test_batched_greedy_mtp_and_cached_priming() -> None:
    cfg = make_mini_qwen4_config()
    w = generate_mini_weights(cfg, seed=1818, include_mtp=True, mtp_mode="high")
    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "model"
        cdir = Path(td) / "cache"
        mdir.mkdir()
        cdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(cfg))
        (mdir / "tokenizer.json").write_text(json.dumps(build_mini_tokenizer_json()))
        save_safetensors(w, mdir / "model.safetensors")

        # Turn 1 populates 64-token SSD prefix checkpoint; Turn 2 hits cache at 64 + prefills 20 new tokens
        # (triggering suffix MTP priming on start_pos=64!) + runs batched greedy MTP drafting.
        p1 = ",".join(str((i * 5 + 2) % 58) for i in range(72))
        p2 = ",".join([str((i * 5 + 2) % 58) for i in range(64)] + [str((i * 3 + 9) % 58) for i in range(20)])

        run_engine(["verify-fixture", "--model", str(mdir), "--tokens", p1,
                    "--gen-tokens", "4", "--no-mtp", "--cache-dir", str(cdir)])
        ref = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", p2,
            "--gen-tokens", "14", "--no-mtp",
        ]).stdout)
        hit_mtp = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", p2,
            "--gen-tokens", "14", "--mtp", "--mtp-depth", "3", "--cache-dir", str(cdir),
        ]).stdout)
        assert hit_mtp["cached_prefix_tokens"] == 64, hit_mtp
        assert hit_mtp["tokens"] == ref["tokens"], f"Cached MTP mismatch: {hit_mtp['tokens']} vs {ref['tokens']}"
        assert hit_mtp["mtp_accepted"] > 0, hit_mtp
        print(f"[PASS] Test 18 (Batched greedy MTP + cache-hit priming): cached=64, 14/14 exact match, accepted={hit_mtp['mtp_accepted']}/{hit_mtp['mtp_drafted']}")


# ---------------------------------------------------------------------------
# Test 19: Optional --gdn-bf16 + Native Q8/BF16 v2 Async Prefix Cache
# ---------------------------------------------------------------------------

def test_gdn_bf16_and_async_q8_cache() -> None:
    cfg = make_mini_qwen4_config()
    cfg["text_config"]["head_dim"] = 32
    cfg["text_config"]["linear_key_head_dim"] = 128
    cfg["text_config"]["linear_value_head_dim"] = 32
    cfg["text_config"]["linear_num_key_heads"] = 1
    cfg["text_config"]["linear_num_value_heads"] = 2
    cfg["text_config"]["ple_layer_ids"] = []
    w = generate_mini_weights(cfg, seed=1919, include_mtp=True, mtp_mode="partial")

    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "model"
        cdir_fp32 = Path(td) / "c_fp32"
        cdir_comp = Path(td) / "c_comp"
        o_fp32, o_bf16 = Path(td) / "o_fp32", Path(td) / "o_bf16"
        for p in (mdir, cdir_fp32, cdir_comp, o_fp32, o_bf16):
            p.mkdir()
        (mdir / "config.json").write_text(json.dumps(cfg))
        (mdir / "tokenizer.json").write_text(json.dumps(build_mini_tokenizer_json()))
        save_safetensors(w, mdir / "model.safetensors")

        # 1. --gdn-bf16 accuracy across chunked GDN (T=20) + recurrence (T=4) vs FP32 GDN
        toks24 = ",".join(str((i * 7 + 4) % 58) for i in range(24))
        run_engine(["verify-fixture", "--model", str(mdir), "--tokens", toks24,
                    "--chunks", "20,4", "--out-dir", str(o_fp32), "--kv-f32", "--ple-ram"])
        run_engine(["verify-fixture", "--model", str(mdir), "--tokens", toks24,
                    "--chunks", "20,4", "--out-dir", str(o_bf16), "--kv-f32", "--gdn-bf16", "--ple-ram"])
        lg_fp32 = np.fromfile(o_fp32 / "c1_logits.bin", dtype=np.float32)
        lg_bf16 = np.fromfile(o_bf16 / "c1_logits.bin", dtype=np.float32)
        err_gdn_bf16 = float(np.max(np.abs(lg_bf16 - lg_fp32)))
        assert err_gdn_bf16 < 2e-2, f"--gdn-bf16 error too high: {err_gdn_bf16:.3e}"

        # 2. --gdn-bf16 + --kv-q8 Lightning MTP rollback exact parity!
        gen_nomtp = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", toks24,
            "--gen-tokens", "12", "--no-mtp", "--kv-q8", "--gdn-bf16",
        ]).stdout)["tokens"]
        gen_mtp = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", toks24,
            "--gen-tokens", "12", "--mtp", "--mtp-depth", "3", "--kv-q8", "--gdn-bf16",
        ]).stdout)["tokens"]
        assert gen_nomtp == gen_mtp, f"--gdn-bf16 --kv-q8 MTP parity mismatch: {gen_nomtp} vs {gen_mtp}"

        # 3. Async SSD Prefix Cache v2: native Q8+BF16 file is strictly smaller & restores with exact parity!
        run_engine(["verify-fixture", "--model", str(mdir), "--tokens", toks24,
                    "--gen-tokens", "4", "--no-mtp", "--cache-dir", str(cdir_fp32)])
        r_save = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", toks24,
            "--gen-tokens", "12", "--no-mtp", "--kv-q8", "--gdn-bf16", "--cache-dir", str(cdir_comp),
        ]).stdout)
        assert r_save["tokens"] == gen_nomtp
        r_hit = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", toks24,
            "--gen-tokens", "12", "--no-mtp", "--kv-q8", "--gdn-bf16", "--cache-dir", str(cdir_comp),
        ]).stdout)
        assert r_hit["cached_prefix_tokens"] == 23 and r_hit["tokens"] == gen_nomtp, r_hit

        sz_fp32 = sum(f.stat().st_size for f in cdir_fp32.glob("*.q4state"))
        sz_comp = sum(f.stat().st_size for f in cdir_comp.glob("*.q4state"))
        assert sz_comp < sz_fp32 * 0.65, f"Expected native Q8+BF16 .q4state to be ~50% smaller: {sz_comp} vs {sz_fp32}"
        print(f"[PASS] Test 19 (--gdn-bf16 + native Q8/BF16 v2 cache): max_err={err_gdn_bf16:.3e}, MTP=OK, q4state={sz_comp}B vs {sz_fp32}B ({sz_comp/sz_fp32:.2f}x)")


# ---------------------------------------------------------------------------
# Test 20: Fast 2-bit & 3-bit SIMD/Grouped Kernels + Mixed oQ2.5e Layout Parity
# ---------------------------------------------------------------------------

def _quantize_custom_mixed_oq25e(
    cfg: dict[str, Any], w_dense: dict[str, np.ndarray], gs: int = 32
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray], set[str]]:
    """Simulate real Qwen4-35B-A3B-oQ2.5e-mtp: 8-bit dense backbone, 2-bit MoE gate/up, 2/3-bit MoE down, BF16 router."""
    q_tensors: dict[str, np.ndarray] = {}
    d_tensors: dict[str, np.ndarray] = {}
    bf16_keys: set[str] = set()
    overrides: dict[str, Any] = {}
    skip_pats = ("norm", "conv1d", "A_log", "dt_bias", "weight_scale", "mlp.gate.weight")

    for k, v in w_dense.items():
        eligible = (
            k.endswith(".weight")
            and v.dtype == np.float32
            and v.ndim in (2, 3)
            and v.shape[-1] % gs == 0
            and not any(s in k for s in skip_pats)
        )
        if not eligible:
            q_tensors[k] = v
            d_tensors[k] = v
            continue

        base_k = k[:-7]
        if "mtp." in k and "switch_mlp" in k:
            bits = 4
        elif "switch_mlp.down_proj" in k and ".layers.1." in k:
            bits = 3
        elif "switch_mlp." in k:
            bits = 2
        elif ".ngram_embedding." in k:
            bits = 4
        else:
            bits = 8

        overrides[base_k] = {"bits": bits, "group_size": gs, "mode": "affine"}
        qw, sc, bi, dq = quantize_mlx_affine(v, bits=bits, group_size=gs)
        q_tensors[k] = qw
        q_tensors[base_k + ".scales"] = sc
        q_tensors[base_k + ".biases"] = bi
        bf16_keys.add(base_k + ".scales")
        bf16_keys.add(base_k + ".biases")

        u_sc = sc.view(np.uint32)
        sc_bf = (((u_sc + np.uint32(0x7FFF) + ((u_sc >> 16) & np.uint32(1))) >> 16) << 16).view(np.float32)
        u_bi = bi.view(np.uint32)
        bi_bf = (((u_bi + np.uint32(0x7FFF) + ((u_bi >> 16) & np.uint32(1))) >> 16) << 16).view(np.float32)
        if HAS_MLX:
            dq = np.array(
                mx.dequantize(mx.array(qw), mx.array(sc_bf), mx.array(bi_bf), group_size=gs, bits=bits).astype(mx.float32)
            )
        else:
            rows = int(np.prod(v.shape[:-1]))
            K = v.shape[-1]
            ng = K // gs
            q_int = np.round((dq.reshape(rows, ng, gs) - bi.reshape(rows, ng, 1)) / np.where(sc.reshape(rows, ng, 1) != 0, sc.reshape(rows, ng, 1), 1.0))
            dq = (q_int * sc_bf.reshape(rows, ng, 1) + bi_bf.reshape(rows, ng, 1)).reshape(v.shape).astype(np.float32)
        d_tensors[k] = dq

    qcfg = json.loads(json.dumps(cfg))
    qcfg["quantization"] = {"bits": 2, "group_size": gs, "mode": "affine", **overrides}
    return qcfg, q_tensors, d_tensors, bf16_keys


def test_lowbit_2bit_3bit_and_mixed_oq25e_parity() -> None:
    cfg = make_mini_qwen4_config(vocab_size=64, hidden_size=64)
    tc = cfg["text_config"]
    tc["hc_lowrank"] = 32
    tc["moe_intermediate_size"] = 64
    tc["shared_expert_intermediate_size"] = 64
    tc["head_dim"] = 32
    tc["linear_key_head_dim"] = 32
    tc["linear_value_head_dim"] = 32
    tc["linear_num_key_heads"] = 1
    tc["linear_num_value_heads"] = 2
    w_dense = generate_mini_weights(cfg, seed=2020, include_mtp=False)

    cases = []
    for label, b in (("2bit-bf16", 2), ("3bit-bf16", 3)):
        cases.append((label, *quantize_weights_dict(cfg, w_dense, b, gs=32, bf16_scales=True)))
    cases.append(("oQ2.5e-mixed", *_quantize_custom_mixed_oq25e(cfg, w_dense, gs=32)))

    toks = ",".join(str((i * 11 + 3) % 58) for i in range(24))
    worst_all = 0.0
    worst_mma = 0.0
    for label, qcfg, qt, dt, bf_keys in cases:
        with tempfile.TemporaryDirectory() as td:
            mq, md, oq1, oqb, oqmma, od = (
                Path(td) / "mq", Path(td) / "md", Path(td) / "oq1",
                Path(td) / "oqb", Path(td) / "oqmma", Path(td) / "od",
            )
            for p in (mq, md, oq1, oqb, oqmma, od):
                p.mkdir()
            (mq / "config.json").write_text(json.dumps(qcfg))
            (md / "config.json").write_text(json.dumps(cfg))
            save_safetensors(qt, mq / "model.safetensors", bf16_keys=bf_keys)
            save_safetensors(dt, md / "model.safetensors")

            # Compare quantized T=1 (24x1), batched grouped (4+8+4+8), AND T=24 hardware MMA against FP32 reference!
            run_engine(["verify-fixture", "--model", str(mq), "--tokens", toks,
                        "--chunks", ",".join(["1"] * 24), "--out-dir", str(oq1), "--kv-f32", "--ple-ram"])
            run_engine(["verify-fixture", "--model", str(mq), "--tokens", toks,
                        "--chunks", "4,8,4,8", "--out-dir", str(oqb), "--kv-f32", "--ple-ram"])
            run_engine(["verify-fixture", "--model", str(mq), "--tokens", toks,
                        "--chunks", "24", "--out-dir", str(oqmma), "--kv-f32", "--ple-ram"])
            run_engine(["verify-fixture", "--model", str(md), "--tokens", toks,
                        "--chunks", "24", "--out-dir", str(od), "--kv-f32", "--ple-ram"])

            lg_q1 = np.concatenate([np.fromfile(oq1 / f"c{i}_logits.bin", dtype=np.float32) for i in range(24)])
            lg_qb = np.concatenate([np.fromfile(oqb / f"c{i}_logits.bin", dtype=np.float32) for i in range(4)])
            lg_qmma = np.fromfile(oqmma / "c0_logits.bin", dtype=np.float32)
            lg_ref = np.fromfile(od / "c0_logits.bin", dtype=np.float32)

            err_t1 = float(np.max(np.abs(lg_q1 - lg_ref)))
            err_b = float(np.max(np.abs(lg_qb - lg_ref)))
            err_mma = float(np.max(np.abs(lg_qmma - lg_ref)))
            assert err_t1 < 1e-4 and err_b < 1e-4, f"{label} mismatch: err_t1={err_t1:.3e}, err_b={err_b:.3e}"
            assert err_mma < 2e-2, f"{label} MMA mismatch: err_mma={err_mma:.3e}"
            worst_all = max(worst_all, err_t1, err_b)
            worst_mma = max(worst_mma, err_mma)
    print(f"[PASS] Test 20 (Fast 2-bit/3-bit/oQ2.5e SIMD+Grouped+MMA parity): fp32_err={worst_all:.3e}, mma_err={worst_mma:.3e}")


# ---------------------------------------------------------------------------
# Test 21: 16GB Hybrid SSD-Streamed MoE (--moe-ssd) & Chunked CmdBuf Bit-Exact Parity
# ---------------------------------------------------------------------------

def test_moe_ssd_streaming_and_cmd_layers_parity() -> None:
    cfg = make_mini_qwen4_config(vocab_size=64, hidden_size=64)
    tc = cfg["text_config"]
    tc["hc_lowrank"] = 32
    tc["moe_intermediate_size"] = 64
    tc["shared_expert_intermediate_size"] = 64
    tc["head_dim"] = 32
    tc["linear_key_head_dim"] = 32
    tc["linear_value_head_dim"] = 32
    tc["linear_num_key_heads"] = 1
    tc["linear_num_value_heads"] = 2
    w_dense = generate_mini_weights(cfg, seed=2121, include_mtp=True, mtp_mode="partial")
    qcfg, qt, _, bf_keys = _quantize_custom_mixed_oq25e(cfg, w_dense, gs=32)

    with tempfile.TemporaryDirectory() as td:
        mdir, oram, ossd = Path(td) / "model", Path(td) / "oram", Path(td) / "ossd"
        for p in (mdir, oram, ossd):
            p.mkdir()
        (mdir / "config.json").write_text(json.dumps(qcfg))
        (mdir / "tokenizer.json").write_text(json.dumps(build_mini_tokenizer_json()))
        save_safetensors(qt, mdir / "model.safetensors", bf16_keys=bf_keys)

        toks = ",".join(str((i * 7 + 2) % 58) for i in range(21))
        run_engine(["verify-fixture", "--model", str(mdir), "--tokens", toks, "--chunks", "1,4,16",
                    "--out-dir", str(oram), "--kv-f32", "--moe-ram"])
        run_engine(["verify-fixture", "--model", str(mdir), "--tokens", toks, "--chunks", "1,4,16",
                    "--out-dir", str(ossd), "--kv-f32", "--moe-ssd", "--moe-cache-mb", "8", "--cmd-layers", "1"])

        max_diff = 0.0
        for ci in range(3):
            for kind in ("h", "logits"):
                a = np.fromfile(oram / f"c{ci}_{kind}.bin", dtype=np.float32)
                b = np.fromfile(ossd / f"c{ci}_{kind}.bin", dtype=np.float32)
                max_diff = max(max_diff, float(np.max(np.abs(a - b))))
        assert max_diff == 0.0, f"Expected 0.000e+00 bit-exact parity for --moe-ssd vs --moe-ram, got {max_diff:.3e}"

        # End-to-end generation parity with hybrid --moe-ssd-layers 2 + Lightning MTP + Expert LRU Cache hits!
        ref_gen = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", toks,
            "--gen-tokens", "14", "--no-mtp", "--moe-ram",
        ]).stdout)
        ssd_gen = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", toks,
            "--gen-tokens", "14", "--mtp", "--mtp-depth", "3",
            "--moe-ssd-layers", "2", "--moe-cache-mb", "16", "--cmd-layers", "1",
        ]).stdout)
        assert ssd_gen["tokens"] == ref_gen["tokens"], f"MoE-SSD MTP generation mismatch: {ssd_gen} vs {ref_gen}"
        assert ssd_gen["moe_ssd_layers"] == 2 and ssd_gen["moe_ssd_reads"] > 0 and ssd_gen["moe_cache_hits"] > 0, ssd_gen
        print(f"[PASS] Test 21 (16GB --moe-ssd + --cmd-layers parity): diff={max_diff:.3e}, reads={ssd_gen['moe_ssd_reads']}, hits={ssd_gen['moe_cache_hits']}")


# ---------------------------------------------------------------------------
# Test 22: SequenceState Reuse Pool + Immediate Client Disconnect Prefill Abort
# ---------------------------------------------------------------------------

def test_sequence_state_pool_and_prefill_abort() -> None:
    cfg = make_mini_qwen4_config()
    cfg["text_config"]["max_position_embeddings"] = 512
    w = generate_mini_weights(cfg, seed=2222, include_mtp=True, mtp_mode="high")

    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "model"
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(cfg))
        (mdir / "tokenizer.json").write_text(json.dumps(build_mini_tokenizer_json()))
        save_safetensors(w, mdir / "model.safetensors")

        # 1. SequenceState reuse pool: 3 back-to-back calls allocate SequenceState ONCE with exact parity!
        p_toks = ",".join(str((i * 5 + 3) % 58) for i in range(40))
        one_shot = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", p_toks,
            "--gen-tokens", "10", "--mtp", "--mtp-depth", "3", "--repeat-gen", "1",
        ]).stdout)
        pooled = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", p_toks,
            "--gen-tokens", "10", "--mtp", "--mtp-depth", "3", "--repeat-gen", "3",
        ]).stdout)
        assert one_shot["state_reused"] is False and one_shot["state_alloc_count"] == 1, one_shot
        assert pooled["state_reused"] is True and pooled["state_alloc_count"] == 1, pooled
        assert pooled["tokens"] == one_shot["tokens"], f"Pooled state leaked across runs: {pooled['tokens']} vs {one_shot['tokens']}"

        # 2. Deterministic mid-prefill abort callback (--abort-after-calls 2 on 6-chunk prefill)
        long_toks = ",".join(str((i * 3 + 1) % 58) for i in range(192))
        aborted = json.loads(run_engine([
            "verify-fixture", "--model", str(mdir), "--tokens", long_toks,
            "--prefill-chunk", "32", "--gen-tokens", "10", "--no-mtp", "--abort-after-calls", "2",
        ]).stdout)
        assert aborted["finish_reason"] == "abort" and aborted["tokens"] == [], aborted

        # 3. Live HTTP server Esc / TCP socket disconnect cancellation + immediate recovery
        port = _pick_free_port()
        proc = subprocess.Popen(
            [str(BIN), "serve", "--model", str(mdir), "--host", "127.0.0.1", "--port", str(port),
             "--prefill-chunk", "16", "--no-mtp"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            _wait_server_ready(proc, port)
            big_body = json.dumps({
                "model": "qwen4",
                "messages": [{"role": "user", "content": "hello world " * 60}],
                "max_tokens": 32,
                "stream": True,
            }).encode("utf-8")
            raw_req = (
                b"POST /v1/messages HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(big_body)}\r\n".encode("utf-8")
                + b"Connection: close\r\n\r\n"
                + big_body
            )
            with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
                s.sendall(raw_req)
                # Close socket immediately (simulating Claude Code Esc cancel during prefill/stream)
            # Server must survive cleanly and answer the next request right away!
            st_next, txt_next = _http_req(port, "POST", "/v1/messages", {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 3,
                "stream": False,
            })
            assert st_next == 200 and json.loads(txt_next)["type"] == "message", (st_next, txt_next)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        print("[PASS] Test 22 (SequenceState reuse pool allocs=1 + prefill/HTTP Esc abort)")


def main() -> int:
    if not BIN.exists():
        print(f"Error: binary not found at {BIN}. Run `make` first.", file=sys.stderr)
        return 1

    test_official_omlx_fixture()
    test_dual_layout_and_ple_parity()
    test_quantized_kernels_parity()
    test_lightning_mtp_exactness()
    test_ssd_prefix_cache()
    test_http_server_and_tokenizer()
    test_utf8_streaming_buffering()
    test_thinking_and_tool_calling()
    test_cors_and_concurrent_health()
    test_sampling_and_penalties()
    test_root_mtp_config_parsing()
    test_prefix_cache_lru_eviction()
    test_batched_moe_parity()
    test_claude_code_anthropic_compat()
    test_ram_l1_and_strided_prefix_cache()
    test_kv_q8_quantization_and_cache_roundtrip()
    test_hc_fusion_chunked_gdn_and_qsa_split_kv()
    test_batched_greedy_mtp_and_cached_priming()
    test_gdn_bf16_and_async_q8_cache()
    test_lowbit_2bit_3bit_and_mixed_oq25e_parity()
    test_moe_ssd_streaming_and_cmd_layers_parity()
    test_sequence_state_pool_and_prefill_abort()
    print("\nALL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
