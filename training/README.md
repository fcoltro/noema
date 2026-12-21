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

## Verified Local PC Validation (`Qwen2.5-Coder-1.5B-Instruct` on RTX 4070 Ti 12 GB — `v0.9.0` Universal 8-Family)

Evaluated on **80 strictly held-out unseen contracts** (`10` per family across all 8 scalar & vector/F32 families; 0% Merkle hash overlap and 0% spec overlap with training/GRPO pools), native `bfloat16` LoRA (`r=32, alpha=64`, peak VRAM `5.43 GB`):

| Stage | Valid IR | Verified Pass@1 | Mean Fuzz Acc | Mean Reward | Time |
|---|---:|---:|---:|---:|---:|
| Baseline (Untrained) | `0.0%` (`0/80`) | `0.0%` (`0/80`) | `0.0%` | `0.000` | `36.7s` |
| After 2-Epoch LoRA SFT (`4,800` 8-family rows) | `100.0%` (`80/80`) | `76.2%` (`61/80`) | `86.7%` | `1.232` | `1501.4s` |
| After 50-Step Online GRPO RLVR | **`100.0%` (`80/80`)** | **`92.5%` (`74/80`)** | **`94.9%`** | **`1.447`** | `171.3s` |

Per-family unseen Pass@1 after Online GRPO (**6/8 families at `100%`**): `bitwise_bmi: 10/10`, `branchless_math: 10/10`, `magic_div_opt: 10/10` *(up from 5/10 before GRPO)*, `fused_pipeline: 10/10`, `array_fold_filter: 10/10`, `array_map_f32_simd: 10/10`, `procedural_dag: 8/10`, `deep_compositional: 6/10`.

---

## 3. One-Command Pretrained Model Pull OR Export Your Own LoRA & Run Zero-Python `noema ai-synth`!

Fetch & cryptographically verify **`noema-qwen-1.5b-v3-q4_0.gguf` (`945.0 MiB`)** straight from GitHub Releases (built-in pure-Rust SHA-256):

```bash
./target/release/noema pull-model

# Synthesize a 4-kernel scalar + SIMD + filter + F32 bundle into .nmam + native DLL/ELF/H/PY + 646 B 4-export .wasm + live CUDA/Vulkan GPU run (zero Python!)
./target/release/noema ai-synth examples/ai_universal_bundle.nmac \
  --module artifacts/ai_bundle.nmam --build artifacts/ai_bundle_lib \
  --wasm-bundle artifacts/all4.wasm --ptx artifacts/ai.ptx --spirv artifacts/ai.spv --run-gpu
```

Or merge and quantize your own trained LoRA adapter directly to GGUF v3 (zero `llama.cpp` required!):

```bash
python training/export_noema_gguf.py \
  --base-model path/to/qwen25_coder_15b \
  --adapter artifacts/qwen15b_noema_grpo \
  --out artifacts/noema-qwen-1.5b-v3-q4_0.gguf \
  --quant q4_0
```

---

## 4. Serve Your Trained Model with `noema mcp`

Point your trained Qwen model (served via `vLLM`, `SGLang`, or `llama.cpp`) at [`examples/mcp_config.json`](../examples/mcp_config.json) so it can live-verify and compile every generated `<nma>...</nma>` via `noema_score_rlvr` and `noema_compile_target` across x86-64/AVX2, ARM64/NEON, NVIDIA PTX Tensor Cores, Vulkan SPIR-V, and WebAssembly 1.0!
