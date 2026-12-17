# Training Qwen Models Natively on NOEMA (SFT + GRPO RLVR)

This directory turns **NOEMA** into an automated, mathematically grounded **AlphaZero-style training loop** for open-weight LLMs — supporting both **local 12 GB GPUs** (e.g. RTX 4070 Ti with `Qwen2.5-Coder-3B-Instruct`) and **cloud 80 GB GPUs** (`Qwen4-35B-A3B`).

## Why Train an LLM on `NoemaTokenIR` + NOEMA RLVR?

1. **Zero-Noise Formal Reward (Unhackable GRPO):** Every rollout is checked by NOEMA's built-in **64-bit CDCL SAT prover** across all $2^{64k}$ inputs (`+1.0`), optional **SAT `NoSignedOverflow`** bounds checks (`+0.15`), and **real bare-metal native code size** across x86-64/ARM64/Wasm (`+0.35`), with continuous fuzz accuracy (`+0.30`) for smooth early RL gradients.
2. **Exact Counterexample Self-Debugging:** 20% of generated SFT rows are genuine 3-turn trajectories (`contract -> buggy <nma> -> SAT counterexample [exact failing 64-bit input] -> fixed SAT-proved <nma>`).
3. **Dense, Ambiguity-Free Representation:** `NoemaTokenIR` (e.g. `<nma>a3; v0; v1; v2; xor 1 0; andn 2 3; xor 1 4</nma>`) is bijective with `.nma` binary Merkle DAGs and ~2x–4x shorter than equivalent Rust/C++ kernels.

---

## 1. Zero-Dependency Dataset Generation & RLVR Scorer Verification

Requires **only** the compiled `noema` binary and standard Python 3 (zero pip packages):

```bash
# Generate 5,000 Merkle-unique, SAT-verified SFT + multi-turn debug examples
./target/release/noema dataset-gen -n 5000 -o artifacts/noema_sft.jsonl

# Benchmark persistent stdio RLVR scorer directly from Python
PYTHONPATH=python python training/train_qwen_noema.py --dry-run --count 5000
```

---

## 2. Fine-Tuning + GRPO RLVR

Install PyTorch + TRL/PEFT (`pip install torch transformers peft trl datasets bitsandbytes accelerate`):

### Track A — Local RTX 4070 Ti (12 GB VRAM, `Qwen2.5-Coder-3B-Instruct`)
```bash
PYTHONPATH=python python training/train_qwen_noema.py \
  --profile local-12gb --stage sft --count 10000 --out-dir artifacts/qwen3b_noema_sft

PYTHONPATH=python python training/train_qwen_noema.py \
  --profile local-12gb --stage grpo --adapter artifacts/qwen3b_noema_sft --out-dir artifacts/qwen3b_noema_grpo
```

### Track B — Cloud 1× A100/H100 (80 GB VRAM, `Qwen4-35B-A3B`)
```bash
PYTHONPATH=python python training/train_qwen_noema.py \
  --profile qwen4-35b --stage sft --count 50000 --out-dir artifacts/qwen4_35b_noema_sft

PYTHONPATH=python python training/train_qwen_noema.py \
  --profile qwen4-35b --stage grpo --adapter artifacts/qwen4_35b_noema_sft --out-dir artifacts/qwen4_35b_noema_grpo
```

---

## Verified Local PC Validation (`Qwen2.5-Coder-1.5B-Instruct` on RTX 4070 Ti 12 GB)

Evaluated on **50 strictly held-out unseen contracts** (0% Merkle hash overlap and 0% spec overlap with training/GRPO pools), native `bfloat16` LoRA (`r=32, alpha=64`, peak VRAM `5.24 GB`):

| Stage | Valid IR | SAT Proved Pass@1 | SAT Proved Pass@2 (+1 CEX turn) | Mean Reward | Time |
|---|---:|---:|---:|---:|---:|
| Baseline (Untrained) | `0.0%` | `0.0%` (`0/50`) | `0.0%` (`0/50`) | `0.000` | `26.6s` |
| After 2-Epoch LoRA SFT (`3,500` rows) | `96.0%` | `72.0%` (`36/50`) | `74.0%` (`37/50`) | `1.157` | `955.9s` |
| After 40-Step Online GRPO RLVR | `94.0%` | **`78.0%` (`39/50`)** | **`80.0%` (`40/50`)** | **`1.225`** | `143.0s` |

Per-family Pass@1 after GRPO: `bitwise_bmi: 9/9 (100%)`, `branchless_math: 7/7 (100%)`, `fused_pipeline: 7/7 (100%)`, `magic_div_opt: 9/10 (90%)`, `deep_compositional: 7/10 (70%)` (**`39/43 = 90.7%`** across structured families; depth-3 random `procedural_dag: 0/7` at 1.5B scale).

---

## 3. Export Trained LoRA to Standalone GGUF & Run Zero-Python `noema ai-synth`!

Merge your trained LoRA adapter and quantize directly to GGUF v3 (zero `llama.cpp` required!):

```bash
python training/export_noema_gguf.py \
  --base-model path/to/qwen25_coder_15b \
  --adapter artifacts/qwen15b_noema_grpo \
  --out artifacts/noema-qwen-1.5b-q4_0.gguf \
  --quant q4_0

# Run purely in zero-dependency Rust + RTX PTX (187 tok/s, 1.05 GB VRAM, zero Python!)
./target/release/noema ai-synth examples/masked_blend.nmac \
  --model artifacts/noema-qwen-1.5b-q4_0.gguf \
  -o artifacts/ai_blend.nma --wasm artifacts/ai_blend.wasm
```

---

## 4. Serve Your Trained Model with `noema mcp`

Point your trained Qwen model (served via `vLLM`, `SGLang`, or `llama.cpp`) at [`examples/mcp_config.json`](../examples/mcp_config.json) so it can live-verify and compile every generated `<nma>...</nma>` via `noema_score_rlvr` and `noema_compile_target` across x86-64/AVX2, ARM64/NEON, NVIDIA PTX Tensor Cores, Vulkan SPIR-V, and WebAssembly 1.0!
