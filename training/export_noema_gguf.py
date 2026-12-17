#!/usr/bin/env python3
"""
Zero-`llama.cpp` LoRA-Merge -> GGUF v3 (`Q4_0` / `Q8_0`) Exporter for NOEMA!
===========================================================================
Merges a NOEMA-trained PEFT LoRA adapter into a HuggingFace Qwen2 / Llama base model,
vector-quantizes 2D weight matrices to spec-compliant GGML `Q4_0` (or `Q8_0`), and
writes a standalone `.gguf` file runnable directly by `noema chat` and `noema ai-synth`
(with zero Python, zero PyTorch, zero `llama.cpp`, and zero CUDA SDK at inference time!).

Example:
    python training/export_noema_gguf.py \
      --base-model path/to/qwen25_coder_15b \
      --adapter path/to/qwen15b_noema_v2_grpo \
      --out path/to/noema-qwen-1.5b-q4_0.gguf \
      --quant q4_0
"""

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

# GGUF metadata value type tags
GGUF_T_UINT32 = 4
GGUF_T_FLOAT32 = 6
GGUF_T_BOOL = 7
GGUF_T_STRING = 8
GGUF_T_ARRAY = 9

# GGML tensor type tags
GGML_F32 = 0
GGML_Q4_0 = 2
GGML_Q8_0 = 8


def quantize_q4_0_np(mat: np.ndarray) -> bytes:
    """Vectorized spec-compliant GGML Q4_0 (32-elem blocks: f16 scale + 16 split-half bytes)."""
    rows, cols = mat.shape
    assert cols % 32 == 0, f"Q4_0 requires cols % 32 == 0, got {cols}"
    blocks = mat.reshape(rows * (cols // 32), 32).astype(np.float32, copy=False)
    # Scale d = max(|x|) / -8.0 (exact llama.cpp Q4_0 convention)
    idx_max = np.argmax(np.abs(blocks), axis=1)
    max_v = blocks[np.arange(blocks.shape[0]), idx_max]
    d = max_v / -8.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)
    q = np.clip(np.trunc(blocks * inv_d[:, None] + 8.5), 0, 15).astype(np.uint8)
    # Split-half nibble packing: low nibble = 0..15, high nibble = 16..31
    packed = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out = np.concatenate([d_f16, packed], axis=1)
    return out.tobytes()


def quantize_q8_0_np(mat: np.ndarray) -> bytes:
    """Vectorized spec-compliant GGML Q8_0 (32-elem blocks: f16 scale + 32 int8 weights)."""
    rows, cols = mat.shape
    assert cols % 32 == 0, f"Q8_0 requires cols % 32 == 0, got {cols}"
    blocks = mat.reshape(rows * (cols // 32), 32).astype(np.float32, copy=False)
    amax = np.max(np.abs(blocks), axis=1)
    d = amax / 127.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)
    q = np.clip(np.rint(blocks * inv_d[:, None]), -127, 127).astype(np.int8).view(np.uint8)
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out = np.concatenate([d_f16, q], axis=1)
    return out.tobytes()


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv(key: str, vtype: int, val) -> bytes:
    out = bytearray(pack_str(key))
    out += struct.pack("<I", vtype)
    if vtype == GGUF_T_UINT32:
        out += struct.pack("<I", int(val))
    elif vtype == GGUF_T_FLOAT32:
        out += struct.pack("<f", float(val))
    elif vtype == GGUF_T_BOOL:
        out += struct.pack("<B", 1 if val else 0)
    elif vtype == GGUF_T_STRING:
        out += pack_str(str(val))
    elif vtype == GGUF_T_ARRAY:
        elem_ty, items = val
        out += struct.pack("<IQ", elem_ty, len(items))
        if elem_ty == GGUF_T_STRING:
            for item in items:
                out += pack_str(str(item))
        elif elem_ty == GGUF_T_FLOAT32:
            out += struct.pack(f"<{len(items)}f", *[float(x) for x in items])
        elif elem_ty == GGUF_T_UINT32:
            out += struct.pack(f"<{len(items)}I", *[int(x) for x in items])
        else:
            raise ValueError(f"unsupported array elem type {elem_ty}")
    else:
        raise ValueError(f"unsupported GGUF kv type {vtype}")
    return bytes(out)


def load_hf_bpe_vocab_and_merges(base_dir: Path, target_vocab_size: int):
    tok_json = json.loads((base_dir / "tokenizer.json").read_text(encoding="utf-8"))
    model_vocab: dict = tok_json["model"]["vocab"]
    added = tok_json.get("added_tokens", [])

    max_id = max(
        max(model_vocab.values(), default=0),
        max((t["id"] for t in added), default=0),
        target_vocab_size - 1,
    )
    n_tok = max(target_vocab_size, max_id + 1)
    tokens = [""] * n_tok
    for s, idx in model_vocab.items():
        if idx < n_tok:
            tokens[idx] = s
    for t in added:
        idx = t["id"]
        if idx < n_tok:
            tokens[idx] = t["content"]

    raw_merges = tok_json["model"].get("merges", [])
    merges = []
    for m in raw_merges:
        if isinstance(m, list) and len(m) == 2:
            merges.append(f"{m[0]} {m[1]}")
        elif isinstance(m, str):
            merges.append(m)
    return tokens, merges


def main():
    ap = argparse.ArgumentParser(description="Merge PEFT LoRA adapter & export standalone GGUF v3 for NOEMA")
    ap.add_argument("--base-model", required=True, help="Local HF base model directory")
    ap.add_argument("--adapter", default=None, help="Optional PEFT LoRA adapter directory to merge")
    ap.add_argument("--out", required=True, help="Output .gguf file path")
    ap.add_argument("--quant", choices=["q4_0", "q8_0"], default="q4_0")
    args = ap.parse_args()

    t0 = time.perf_counter()
    base_dir = Path(args.base_model)
    cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    arch = cfg.get("model_type", "qwen2")
    if arch not in ("qwen2", "llama"):
        arch = "qwen2"

    print(f"[Export] Loading base model {base_dir} (arch={arch}) on CPU...")
    model = AutoModelForCausalLM.from_pretrained(
        str(base_dir),
        dtype=torch.float32,
        local_files_only=True,
        use_kernels=False,
    )
    if args.adapter:
        print(f"[Export] Merging trained NOEMA LoRA adapter {args.adapter}...")
        model = PeftModel.from_pretrained(model, str(args.adapter), local_files_only=True)
        model = model.merge_and_unload()

    sd = model.state_dict()
    dim = int(cfg["hidden_size"])
    hidden = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
    vocab_size = int(cfg["vocab_size"])
    max_ctx = int(cfg.get("max_position_embeddings", 32768))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    bos_id = int(cfg.get("bos_token_id", 151643))
    eos_id = int(cfg.get("eos_token_id", 151645))

    print(f"[Export] Reading tokenizer vocab ({vocab_size} slots) & BPE merges...")
    tokens, merges = load_hf_bpe_vocab_and_merges(base_dir, vocab_size)

    metadata = [
        ("general.architecture", GGUF_T_STRING, arch),
        ("general.name", GGUF_T_STRING, "noema-qwen2.5-coder-1.5b-rlvr"),
        (f"{arch}.embedding_length", GGUF_T_UINT32, dim),
        (f"{arch}.feed_forward_length", GGUF_T_UINT32, hidden),
        (f"{arch}.block_count", GGUF_T_UINT32, n_layers),
        (f"{arch}.attention.head_count", GGUF_T_UINT32, n_heads),
        (f"{arch}.attention.head_count_kv", GGUF_T_UINT32, n_kv_heads),
        (f"{arch}.context_length", GGUF_T_UINT32, max_ctx),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_T_FLOAT32, rms_eps),
        (f"{arch}.rope.freq_base", GGUF_T_FLOAT32, rope_theta),
        ("tokenizer.ggml.model", GGUF_T_STRING, "gpt2"),
        ("tokenizer.ggml.bos_token_id", GGUF_T_UINT32, bos_id),
        ("tokenizer.ggml.eos_token_id", GGUF_T_UINT32, eos_id),
        ("tokenizer.ggml.add_bos_token", GGUF_T_BOOL, False),
        ("tokenizer.ggml.tokens", GGUF_T_ARRAY, (GGUF_T_STRING, tokens)),
        ("tokenizer.ggml.merges", GGUF_T_ARRAY, (GGUF_T_STRING, merges)),
    ]

    quant_fn = quantize_q4_0_np if args.quant == "q4_0" else quantize_q8_0_np
    quant_ty = GGML_Q4_0 if args.quant == "q4_0" else GGML_Q8_0

    def add_mat(tensors_out, gguf_name: str, hf_key: str, use_q8: bool = False):
        arr = sd[hf_key].detach().cpu().float().numpy()
        rows, cols = arr.shape
        if use_q8:
            raw = quantize_q8_0_np(arr)
            ty = GGML_Q8_0
        else:
            raw = quant_fn(arr)
            ty = quant_ty
        # GGUF dims order is [ne0 = cols, ne1 = rows]
        tensors_out.append((gguf_name, [cols, rows], ty, raw))

    def add_vec(tensors_out, gguf_name: str, hf_key: str):
        arr = sd[hf_key].detach().cpu().float().numpy().reshape(-1)
        tensors_out.append((gguf_name, [arr.shape[0]], GGML_F32, arr.astype("<f4").tobytes()))

    print(f"[Export] Quantizing {n_layers} layers to {args.quant.upper()} (embeddings/LM-head Q8_0 for sharp token accuracy)...")
    tensors = []
    # Keep token_embd / tied lm_head in Q8_0 (still only ~247 MB vs 933 MB F32!) for exact symbol & digit accuracy!
    add_mat(tensors, "token_embd.weight", "model.embed_tokens.weight", use_q8=True)
    for l in range(n_layers):
        p = f"model.layers.{l}"
        add_vec(tensors, f"blk.{l}.attn_norm.weight", f"{p}.input_layernorm.weight")
        add_vec(tensors, f"blk.{l}.ffn_norm.weight", f"{p}.post_attention_layernorm.weight")
        add_mat(tensors, f"blk.{l}.attn_q.weight", f"{p}.self_attn.q_proj.weight")
        add_mat(tensors, f"blk.{l}.attn_k.weight", f"{p}.self_attn.k_proj.weight")
        add_mat(tensors, f"blk.{l}.attn_v.weight", f"{p}.self_attn.v_proj.weight")
        add_mat(tensors, f"blk.{l}.attn_output.weight", f"{p}.self_attn.o_proj.weight")
        if f"{p}.self_attn.q_proj.bias" in sd:
            add_vec(tensors, f"blk.{l}.attn_q.bias", f"{p}.self_attn.q_proj.bias")
        if f"{p}.self_attn.k_proj.bias" in sd:
            add_vec(tensors, f"blk.{l}.attn_k.bias", f"{p}.self_attn.k_proj.bias")
        if f"{p}.self_attn.v_proj.bias" in sd:
            add_vec(tensors, f"blk.{l}.attn_v.bias", f"{p}.self_attn.v_proj.bias")
        add_mat(tensors, f"blk.{l}.ffn_gate.weight", f"{p}.mlp.gate_proj.weight")
        add_mat(tensors, f"blk.{l}.ffn_up.weight", f"{p}.mlp.up_proj.weight")
        add_mat(tensors, f"blk.{l}.ffn_down.weight", f"{p}.mlp.down_proj.weight")

    add_vec(tensors, "output_norm.weight", "model.norm.weight")
    if not cfg.get("tie_word_embeddings", False) and "lm_head.weight" in sd:
        add_mat(tensors, "output.weight", "lm_head.weight", use_q8=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Export] Writing GGUF v3 ({len(tensors)} tensors) -> {out_path}...")
    with out_path.open("wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(metadata)))
        for k, vt, val in metadata:
            f.write(pack_kv(k, vt, val))
        cur_off = 0
        offsets = []
        for name, dims, ty, raw in tensors:
            f.write(pack_str(name))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", ty, cur_off))
            offsets.append(cur_off)
            cur_off = (cur_off + len(raw) + 31) & ~31

        pos = f.tell()
        aligned = (pos + 31) & ~31
        if aligned > pos:
            f.write(b"\x00" * (aligned - pos))
        data_base = aligned
        for (_, _, _, raw), off in zip(tensors, offsets):
            now = f.tell()
            target = data_base + off
            if target > now:
                f.write(b"\x00" * (target - now))
            f.write(raw)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[Export] DONE in {time.perf_counter() - t0:.1f}s -> {out_path} ({size_mb:.1f} MiB)")


if __name__ == "__main__":
    main()
