# NOEMA v1.0

[![CI](https://github.com/fcoltro/noema/actions/workflows/ci.yml/badge.svg)](https://github.com/fcoltro/noema/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **NOEMA** (Ancient Greek *νόημα* — pure thought, contrasted with *λόγος* / words) is a **zero-dependency, self-hosting neural-symbolic post-human programming language, 64-bit CDCL SAT prover (equivalence & signed-overflow), E-Graph superoptimizer, LLM SFT + GRPO RLVR training factory, native GGUF Qwen/Llama RTX PTX engine (`noema ai-synth` & `noema chat`), 10-tool MCP server, zero-allocation pipeline compiler, and 5-target bare-metal compiler** lowering a single `.nma` binary Merkle graph directly to **x86-64/AVX2/FMA3**, **ARM64/AArch64+NEON (Linux ELF64 & Apple Silicon Mach-O + `MAP_JIT`)**, **NVIDIA CUDA PTX + `cp.async` Tensor Cores (`mma.sync`) with general `.nma` epilogue fusion**, **Khronos Vulkan SPIR-V 1.0**, and **WebAssembly 1.0 (`.wasm`)**.

---

## The Thesis

Human programming languages have text syntax, variable names, indentation, and parsers for one reason: **humans need to read the intermediate steps**.

Inspired by AlphaZero, **NOEMA** drops human readability inside the implementation and splits software cleanly at a **Boundary Contract (`.nmac`)**:

- **Outside the box (`.nmac` Boundary Contract):** Strict, machine-verifiable input/output semantics, range bounds, and safety invariants.
- **Inside the box (`.nma` Binary Graph & `.nmam` Merkle Modules):** Zero keywords, zero variable names, zero parser—content-addressed 128-bit Merkle DAGs with hardened zero-panic decoding, Merkle-hashed AIG 64-bit CDCL SAT equivalence & signed-overflow proofs, E-Graph superoptimization, automatic multi-stage zero-allocation pipeline deforestation, GPU-parallel evolutionary synthesis (**6/6 SAT PROVED at 2.90B prefix programs/sec**), and simultaneous lowering from the **exact same `.nma` graph** to **5 targets**:
  1. **x86-64 / BMI1 / BMI2 / AVX2 / FMA3** (W^X JIT + zero-linker PE32+ `.dll`, COFF `.obj`, ELF64 `.o`, C `.h`, Python SDK)
  2. **ARM64 / AArch64 + 128-bit NEON SIMD** (real 32-bit AAPCS64 machine code for `Scalar`, `InPlaceTuple`, `ArrayFold`, `DotI8`, and 4-wide NEON `ArrayMapF32`; emits Linux ELF64 `EM_AARCH64` `.o` & Apple Silicon Mach-O 64-bit `.o` + `MAP_JIT`; live ARM64+NEON JIT & ELF64 `.o → .so → ctypes` verified on real ARM64 silicon in CI!)
  3. **NVIDIA CUDA PTX 7.8 + `cp.async` Tensor Cores (`mma.sync.aligned.m16n8k32`) + General `.nma` Epilogue Fusion + 4-bit `W4A8`** (zero CUDA SDK; live via `nvcuda.dll` / `libcuda.so.1`, autonomous hardware GPU auto-tuner, **116.5 TOPS Fused Tensor Cores**, **74.2 TOPS W4A8**, and a **real GGUF `Q4_0`/`Q8_0` pretrained LLM chat engine streaming `SmolLM2-135M-Instruct` at `384.4 tok/s` in `177 MiB` VRAM!**)
  4. **Cross-Vendor Khronos Vulkan SPIR-V 1.0 (`.spv`)** (portable across AMD, Intel, Apple, NVIDIA; live compute execution via zero-dep `vulkan-1.dll` / `libvulkan.so.1` for fused `ArrayMapF32`, 64-bit workgroup-reduction `ArrayFold`, and universal `GemmI8`)
  5. **WebAssembly 1.0 Binary (`.wasm`)** (zero-dependency `\0asm` LEB128 single- and **multi-function bundle** emitter for `Scalar`, `InPlaceTuple`, `ArrayFold`, branchless `ArrayFilter`, `DotI8`, and `ArrayMapF32` + built-in binary Wasm 1.0 stack-machine verifier, portable to every browser, V8/Node.js, Wasmtime, and edge WASI runtime!)
- **AI-Native Interfaces:**
  - **Native 10-Tool MCP Server (`noema mcp`):** Zero-dependency JSON-RPC 2.0 Model Context Protocol (`2024-11-05`) stdio server exposing `noema_hw_info`, `noema_synth`, `noema_verify`, `noema_inspect`, `noema_compile_target` (including `wasm`!), `noema_eval_nma`, `noema_gpu_synth`, `noema_autotune`, `noema_score_rlvr`, and **`noema_ai_synth`** — drop-in config in [`examples/mcp_config.json`](examples/mcp_config.json).
  - **Self-Hosting Neural-Symbolic Compiler (`noema ai-synth` + `training/export_noema_gguf.py`):** Merges our RLVR-trained Qwen2.5 LoRA into a standalone `Q4_0` GGUF (`945 MiB`) and runs it **directly inside `noema` via raw RTX PTX (`187 tok/s`, `1,052 MiB` VRAM, zero Python/PyTorch/`llama.cpp`)** with incremental KV-cached 64-bit SAT counterexample self-repair and automatic E-Graph lowering!
  - **LLM SFT + GRPO RLVR Training Factory (`noema dataset-gen`, `noema score-batch`, `training/train_qwen_noema.py`):** Trains open-weight LLMs (local 12 GB `Qwen2.5-Coder-3B` or cloud 80 GB `Qwen4-35B-A3B`) to emit bijective `NoemaTokenIR` (`<nma>...</nma>`) backed by unhackable 64-bit CDCL SAT proofs, exact counterexample self-debugging, and bare-metal native code-size rewards!
  - **Drop-In Rust Crate + Python SDK (`python/noema/`):** Use `noema::Engine` (content-addressed `MerkleCache` + automatic CPU/GPU/Hybrid routing) in Rust, or `import noema; fn = noema.compile_contract(...)` directly in Python across Windows, Linux, and macOS!

See [SPEC.md](SPEC.md) for the complete `.nma`, `.nmac`, `.nmam`, and `.nmap` format specification.

---

## Real Results — Frontier 0 (v0.7 → v0.9): Universal Self-Hosting Neural-Symbolic Compiler & RLVR Factory (`training/`)

NOEMA serves as a zero-dependency **AlphaZero-style RLVR environment** and **self-hosting zero-Python neural-symbolic compiler** covering **ALL 4 kernel paradigms** (`scalar`, `array_fold` SIMD reductions, memory-safe `array_filter` stream compaction, and `array_map_f32` AVX2/FMA/NEON/PTX/SPIR-V/Wasm float vector kernels):

- **Multi-Core 8-Family Verified Dataset Generator (`noema dataset-gen -n 4800`, live Intel i7-12700K):**
  - **4,800 Merkle-unique verified ChatML rows in `15.3s` → `314 verified examples/sec`** (`3,867` single-turn SFT + `933` genuine 3-turn **SAT/F32 Counterexample Self-Debugging** trajectories across all 8 families; **`1.68x` denser** than 1-line Rust; `101 full 64-bit SAT rollouts/sec` via `noema score-batch`).
- **Live End-to-End Universal 8-Family Validation on NVIDIA GeForce RTX 4070 Ti (`Qwen/Qwen2.5-Coder-1.5B-Instruct`, native `bf16` LoRA `r=32`, peak VRAM `5.43 GB`, 80 strictly held-out unseen contracts — 10 per family, 0% Merkle & 0% spec overlap):**

| Stage (RTX 4070 Ti, `bf16` LoRA) | Valid IR | **Formally Verified Pass@1** | Mean Fuzz Acc | Mean RLVR Reward | Time |
|---|---:|---:|---:|---:|---:|
| **Baseline** (Untrained `Qwen2.5-Coder-1.5B`) | `0.0%` (`0/80`) | `0.0%` (`0/80`) | `0.0%` | `0.000` | `36.7s` |
| **After 2-Epoch LoRA SFT** (`4,800` 8-family rows) | `100.0%` (`80/80`) | `76.2%` (`61/80`) | `86.7%` | `1.232` | `1501.4s` |
| **After 50-Step Live Online GRPO RLVR** (`noema score-batch`) | **`100.0%` (`80/80`)** | **`92.5%` (`74/80`)** *(+16.3 pts!)* | **`94.9%`** | **`1.447`** | `171.3s` |

  - **Per-Family Unseen Pass@1 After Online GRPO (6/8 families hit `100%`!):** **`bitwise_bmi` `10/10`**, **`branchless_math` `10/10`**, **`magic_div_opt` `10/10`** *(up from `5/10` before GRPO!)*, **`fused_pipeline` `10/10`**, **`array_fold_filter` `10/10`**, **`array_map_f32_simd` `10/10`**, **`procedural_dag` `8/10`**, **`deep_compositional` `6/10`**.
- **Self-Hosting Zero-Python Multi-Target & Live GPU Execution (`noema pull-model` + `noema ai-synth` — `v1.0.0`):**
  - Exported our trained `qwen15b_noema_v3_grpo` LoRA via [`training/export_noema_gguf.py`](training/export_noema_gguf.py) in `17.3s` to **`noema-qwen-1.5b-v3-q4_0.gguf` (`945.0 MiB` — fetched & SHA-256-verified in one command via `noema pull-model`!)**.
  - Ran **ONE single `noema ai-synth` command** (`--module --build --wasm-bundle --run-gpu`) purely in zero-dependency Rust + raw RTX 4070 Ti PTX (**`1,051.9 MiB` VRAM, zero Python / zero PyTorch / zero `llama.cpp` / zero external linkers**) on the 4-kernel bundle [`examples/ai_universal_bundle.nmac`](examples/ai_universal_bundle.nmac) (**4/4 solved on Attempt 1/4**), emitting a `391 B` Merkle `.nmam` module, a **`2,560 B` zero-linker Windows x64 PE32+ `.dll` + ELF64 `.o` + C `.h` + Python `.py`**, **ONE `646 B` 4-export WebAssembly 1.0 bundle (`all4.wasm`)**, ARM64 `.o`, CUDA PTX (`sm_89`), and Vulkan SPIR-V 1.0 `.spv` — AND **immediately executing both AI-synthesized vector kernels LIVE on NVIDIA CUDA PTX and Khronos Vulkan SPIR-V 1.0**, plus all 4 exports bit-exact in both Windows `ctypes.CDLL` and Node.js V8:

| Unseen Bundle Kernel (`noema ai-synth --wasm-bundle --run-gpu`) | Formal Gate | Live GPU PTX & Vulkan Verification (RTX 4070 Ti) | Live CPU DLL & 646 B Single-File V8 Wasm Check |
|---|---|---|---|
| **`scalar_div_rot`** (`((a/13)+91) ^ ((a<<11)\|(a>>53))`) | **SAT PROVED ($2^{64}$)** (1/4) | `45 B` `.nma` · `87 B` x86 · `60 B` ARM64 · `225 B` Wasm | DLL & V8 `all4.wasm`: `252848914623` **BIT-EXACT** |
| **`vec_fold_clamp`** (`array_fold(add)`, neural `(x<<2)+x`!) | **SAT PROVED ($2^{192}$)** (1/4) | **CUDA PTX:** `1M` elems `0.007 ms` (`1,253 GB/s` L2-hot) **BIT-EXACT** · **Vulkan SPIR-V:** `65K` elems **BIT-EXACT** | DLL & V8 `all4.wasm`: `17946` **BIT-EXACT** |
| **`vec_filter_mask`** (`array_filter`, `(x>p0)&((x&7)!=0)`) | **SAT PROVED ($2^{128}$)** (1/4) | `35 B` `.nma` · `150 B` branchless x86-64 · `174 B` branchless Wasm | DLL & V8 `all4.wasm`: `79` filtered elems **BIT-EXACT** |
| **`vec_f32_relu_fma`** (`array_map_f32`, OOD const `1.75`!) | **F32 IEEE-754 2K** (1/4) | **CUDA PTX:** `2M` elems `0.011 ms` (`1,514 GB/s` L2-hot) **BIT-EXACT** · **Vulkan SPIR-V:** `65K` elems **BIT-EXACT** | DLL & V8 `all4.wasm`: `[0, 0, 1.75, 3, 6.75, 13, 0, 26.75, 9.875]` **EXACT** |

- **Declarative Multi-Stage Zero-Allocation Pipelines in `.nmac` ([`examples/telemetry_pipeline.nmac`](examples/telemetry_pipeline.nmac)):** `noema synth examples/telemetry_pipeline.nmac` deforests `Map → Filter → Map → Fold` (`3 stages → 0 allocs`, `54 B .nma`) and automatically proves `fusion=ProvedAllInputs`, `overflow=ProvedNoOverflow` over `[-10^9, 10^9]`, and `mem=ProvedZeroOob`!
- **Ready-to-Run Training & Export Recipes:** See [`training/README.md`](training/README.md), [`training/train_qwen_noema.py`](training/train_qwen_noema.py), [`training/export_noema_gguf.py`](training/export_noema_gguf.py), and [`CHANGELOG.md`](CHANGELOG.md).

---

## Real Results — Frontier 1: Zero-Dependency Pretrained GGUF LLM Chat Engine (`noema chat` & `noema llm`)

Zero external crates, zero `llama.cpp`, zero CUDA SDK, zero cuBLAS, zero Python: NOEMA parses standard **GGUF v2/v3** files (supporting `F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), runs built-in **SentencePiece & GPT-2 byte-level BPE tokenizers**, **Grouped-Query Attention (GQA)**, Llama & NeoX split-half RoPE, `temperature`/`top-p` sampling, and **7 native VRAM-resident PTX kernels** (`rmsnorm`, `gemv_q4_0`, `gemv_q8_0`, `gemv_f32`, `rope_kv_gqa`, `attn_gqa`, `swiglu`):

| Model & Engine (Zero External Crates) | Hardware & VRAM | Measured Throughput | Parity / Notes |
|---|---|---:|---|
| **`SmolLM2-135M-Instruct-Q4_0.gguf`** (real HuggingFace GGUF: 30 layers, `dim=576`, `9/3` GQA, `vocab=49,152`, 87.6 MB) — **`noema chat` RTX PTX** | RTX 4070 Ti (`177.0 MiB` VRAM, loaded in **`96.3 ms`**) | **384.4 tok/s** (64 coherent tokens in `0.17s`) | Real pretrained HuggingFace weights; CPU vs GPU GQA `Q4_0`/`Q8_0` exact argmax verified (`max_logit_diff < 5e-3`) |
| **Built-in `stories_15m` `W8A8`** (6 layers, `dim=288`, `vocab=4,096`, 8.34M params) — **`noema llm` RTX PTX** | RTX 4070 Ti (6 fused PTX kernels, 0 PCIe/tok) | **2,087–2,236 tok/s** (**28.5x** vs 12T CPU) | `max_logit_diff = 0.0215` across all 4,096 logits |
| **Built-in `stories_15m` Tensor Core Prefill** (`mma.sync`) | RTX 4070 Ti (256-token batch prefill) | **724,638–820,008 tok/s** | Bit-exact INT8 matmul |
| **Built-in `stories_15m` CPU Multi-Core AVX2** (12T `DotI8` JIT) | Intel i7-12700K (12 threads) | **76.1–78.5 tok/s** | Exact CPU reference |

---

## Real Results — Frontier 2: `.nma` Tensor Core Epilogue Fusion, Autonomous Auto-Tuner & GPU Synthesis v2

### 2A. Autonomous GPU Auto-Tuner (`noema autotune`) + General `.nma` Tensor Core Epilogue Fusion

NOEMA compiles **ANY arbitrary `.nma` `f32` DAG** (e.g. clamped-affine `min(max(x * p0 + p1, 0.0), 6.0)`) straight into the **register-resident epilogue** of its `128×64×64` `cp.async` Tensor Core `mma.sync` kernel—zero extra VRAM pass—and autonomously benchmarks all 5 PTX architectures live via hardware CUDA events, caching the winning plan per GPU in `.noema_cache/autotune_sm_89.plan`:

| Matrix Shape (`M × N × K`) | `dp4a 16×16` | `TC-v1 64×32` | `TC-V2 cp.async` | `W4A8-TC` (4-bit) | **`TC-V2-FusedNMA`** | Auto-Tuner Winner (RTX 4070 Ti) |
|---|---:|---:|---:|---:|---:|---|
| **Small (`256×64×256`)** | 0.02 ms | **0.01 ms** | 0.03 ms | 0.01 ms | 0.03 ms | **`TC-v1-64x32` (1.4 TOPS)** |
| **Medium (`1024×128×1024`)** | 0.07 ms | 0.02 ms | 0.02 ms | 0.02 ms | **0.01 ms** | **`TC-V2-FusedNMA` (20.9 TOPS)** |
| **LLM-4K (`4096×512×4096`, 8.6B MAC)** | 1.99 ms | 0.27 ms | 0.16 ms | 0.25 ms | **0.15 ms** | **`TC-V2-FusedNMA` (116.5 TOPS!!)** |

*Exact numerical parity (`max_err < 1e-4`) verified live on RTX 4070 Ti for non-aligned `M=137, N=77, K=192` fused `.nma` Tensor Core epilogue!*

### 2B. GPU-Parallel `.nma` Synthesis v2 (`noema gpu-synth`) — 6/6 SAT PROVED!

Upgraded with 2-parent elite crossover, targeted single-step operand mutation, and shift-by-1 affinity across 262,144 concurrent GPU threads (**6 prefix programs × 32 64-bit test vectors per thread**):

| Boundary Contract | Verification Gate | Prefix Programs Evaluated | GPU Kernel Time | Measured Throughput | Synthesized `.nma` |
|---|---|---:|---:|---:|---|
| **`clear_lsb`** | **SAT PROVED ($2^{64}$)** | 1,572,864 | **0.57 ms** | **2.74 B/s** | 2 nodes (`45b21e955123ad0a`) |
| **`bit_parity`** | **SAT PROVED ($2^{64}$)** | 1,572,864 | **0.55 ms** | **2.84 B/s** | 4 nodes (`9fc2ef144474333f`) |
| **`hamming_dist`** | **SAT PROVED ($2^{128}$)** | 1,572,864 | **0.60 ms** | **2.64 B/s** | 4 nodes (`6d97a467391f0f12`) |
| **`clamp`** | **SAT PROVED ($2^{192}$)** | 1,572,864 | **0.57 ms** | **2.78 B/s** | 5 nodes (`5419e65f97e9cbc1`) |
| **`masked_blend`** | **SAT PROVED ($2^{192}$)** | 14,155,776 | **4.88 ms** | **2.90 B/s** | 6 nodes (`72f6c074ff312db8`) |
| **`avg_u64` (4-op)** | **SAT PROVED ($2^{128}$)** | 44,040,192 | **15.20 ms** | **2.90 B/s** | 7 nodes (`ebd4c7db05ed6b06`) |

**6/6 Boundary Contracts SAT PROVED** on a single RTX 4070 Ti at up to **2.90 billion prefix programs/sec (92.9 billion 64-bit evaluations/sec)**!

---

## Real Results — Frontier 3 & 4: Zero-Allocation Pipeline Deforestation (`noema pipeline`) & WebAssembly 1.0 (`noema wasm`)

- **Multi-Stage Integer Pipeline (`Map(x*5+7) → Filter(y > p0) → Map(clamp(y, p0, p1)) → Fold(Add)` over 1,000,000 `i64`s):**
  - Deforests **3 intermediate heap buffers → 0 allocations** into a single 14-node `.nma` AVX2 JIT pass running in **`0.785 ms`** (**10.2 GB/s** single-thread, bit-exact with unfused multi-buffer execution).
  - Passes the **Triple Formal Verification Gate**:
    1. **64-bit CDCL SAT Fusion Equivalence Proof:** `ProvedAllInputs` across all $2^{192}$ inputs!
    2. **64-bit CDCL SAT `NoSignedOverflow` Proof:** `SAT PROVED (0 signed overflows in domain)` for `x ∈ [-10^9, 10^9]`, and mathematically finds an exact overflowing `Counterexample(x)` when bounds widen to `[0, i64::MAX / 2]`!
    3. **Static `MemorySafetyContract`:** `ProvedZeroOob`!
- **Multi-Stage Float32 Tensor Pipeline (`Affine → ReLU → ScaleClamp`):**
  - Deforests **4 intermediate buffers → 0 allocations** with **2 hardware `FFma` ops fused** (`max_err = 0.00e0`), lowering simultaneously to x86-64 AVX2/FMA3, ARM64 NEON, NVIDIA PTX, Vulkan SPIR-V, and a **`184-byte` WebAssembly 1.0 `.wasm` binary**!

---

## Real Results — Bare-Metal CPU & Heterogeneous GPU Benchmarks (`noema` & `noema gpu`)

### Heterogeneous CPU + RTX 4070 Ti (`noema gpu`, Intel i7-12700K 12T + RTX 4070 Ti 60 SMs)

| Workload | CPU 1T (AVX2) | CPU 12T (AVX2) | **GPU VRAM (PTX)** | GPU E2E (+PCIe) | **HYBRID (CPU+GPU)** | Measured Hardware Metric & Winner |
|---|---:|---:|---:|---:|---:|---|
| **`div13_mix` (128 MB)** | 12.12 ms | 3.83 ms | **0.29 ms** | 5.81 ms | **3.42 ms** | **HYBRID (35% GPU)** wins Host RAM; **GPU VRAM: 466 GB/s** (`42.1x` vs 1T) |
| **`clamp_affine` (128 MB)** | 5.63 ms | 3.52 ms | **0.29 ms** | 5.79 ms | **3.21 ms** | **HYBRID (35% GPU)** wins Host RAM; **GPU VRAM: 467 GB/s** (`19.6x` vs 1T) |
| **`count_json` (128 MB)** | 5.58 ms | 3.51 ms | **0.30 ms** | 5.80 ms | **3.11 ms** | **HYBRID (35% GPU)** wins Host RAM; **GPU VRAM: 449 GB/s** (`18.7x` vs 1T) |
| **`FusedF32` (128 MB, FMA)** | 6.25 ms | 4.11 ms | **0.32 ms** | 5.63 ms | 4.11 ms | **AVX2 FMA3 / ARM64 NEON / PTX / SPIR-V / Wasm:** **416 GB/s** VRAM (`19.4x` vs 1T) |
| **`TC-V2-FusedNMA` (8.6B MAC)** | 228.28 ms* | 54.15 ms* | **0.15 ms** | — | — | **Double-buffered `cp.async` `128×64×64` + arbitrary `.nma` epilogue:** **`116.5 TOPS INT8` (`365x+` vs 12T CPU!)** |
| **`W4A8-TC` (4-bit W, 8.6B)** | 228.28 ms* | 54.15 ms* | **0.23 ms** | — | — | **Packed 4-bit weights unpacked in-register into Tensor Cores:** **`74.2 TOPS`** |

*\*`4096×512×4096` CPU columns scaled `16x` from verified `537M MAC` AVX2 baseline; all GPU times measured live via hardware CUDA events. Live **Vulkan SPIR-V 1.0** verified bit-exact via `vulkan-1.dll` across `ArrayMapF32`, `ArrayFold`, and `GemmI8`.*

### Bare-Metal CPU (Intel i7-12700K vs. Rust / LLVM 23 `-O3 -C target-cpu=native`)

| Benchmark | Proof Gate | Idiomatic Rust | Expert Rust (LLVM 23) | **NOEMA Bare-Metal** | vs. Idiomatic | vs. Expert | `.nma` Size | Throughput / Density |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`is_ascii` (1 MB UTF-8)** | AVX2 + Fuzz | 0.213 ns | 0.009 ns | **0.005 ns** | **40.58x** | **1.71x** | **17 B** | **190.7 GB/s** |
| **`count_nl` (1 MB CSV/Log)** | AVX2 + Fuzz | 0.070 ns | 0.068 ns | **0.010 ns** | **7.22x** | **7.08x** | **18 B** | **103.8 GB/s** |
| **`count_json` (1 MB Struct)** | AVX2 + Fuzz | 0.616 ns | 0.110 ns | **0.029 ns** | **21.06x** | **3.77x** | **18 B** | **34.2 GB/s** |
| **`dot_i8` (64K Quantized AI)** | AVX2 + Fuzz | 0.130 ns | 0.038 ns | **0.026 ns** | **5.00x** | **1.47x** | **21 B** | **38.6 GMAC/s** |
| `filter_sum` (64K, AVX2) | SAT ($2^{192}$) | 0.095 ns | 0.064 ns | **0.064 ns** | **1.48x** | **1.00x** | **30 B** | 8.0x denser than src |
| `clamp_affine` (64K, AVX2) | SAT ($2^{192}$) | 0.224 ns | 0.227 ns | **0.221 ns** | **1.01x** | **1.03x** | **41 B** | 6.8x denser than src |
| `sort4` / `sort5` / `sort6` | 0-1 Principle | 13.5–26.4 ns | 1.9–4.6 ns | **2.2–4.6 ns** | **5.75–6.58x** | **0.86–0.99x** | **52–100 B** | Branchless CMOV |

---

## Quick Start & CLI Toolchain (Windows x64, Linux x64, Linux/macOS ARM64)

Requirements: Rust toolchain (`cargo` / `rustc`). **Zero external crates.** Optional NVIDIA (`nvcuda.dll` / `libcuda.so.1`) or Vulkan (`vulkan-1.dll` / `libvulkan.so.1`) GPU driver for live GPU acceleration.

```bash
# 1. Run all 35 tests (SAT equivalence & overflow, FIPS 180-4 SHA-256, multi-export Wasm bundles, pipeline_i64, F32/filter RLVR, Qwen2 ChatML, GGUF Q4/Q8 GQA, Tensor Core fusion, 10-tool MCP, ARM64 NEON, Vulkan SPIR-V)
cargo test --release

# 2. Fetch & SHA-256-verify pretrained NOEMA Qwen2.5-1.5B-v3 GGUF (945 MiB) & run zero-Python multi-target synthesis + live GPU verification!
./target/release/noema pull-model
./target/release/noema ai-synth examples/ai_universal_bundle.nmac \
  --module artifacts/ai_bundle.nmam --build artifacts/ai_bundle_lib \
  --wasm-bundle artifacts/all4.wasm --ptx artifacts/ai.ptx --spirv artifacts/ai.spv --run-gpu

# 3. Synthesize & formally prove a declarative zero-allocation multi-stage pipeline from .nmac!
./target/release/noema synth examples/telemetry_pipeline.nmac -o artifacts/telemetry_pipe.nma

# 3. Generate 8-family SAT/F32-verified SFT + multi-turn debug examples, benchmark RLVR scorer & compile Token IR directly!
./target/release/noema dataset-gen -n 5000 -o artifacts/noema_sft.jsonl
./target/release/noema compile-ir "<nma>a3; v0; v1; v2; xor 1 0; andn 2 3; xor 1 4</nma>" -o artifacts/from_ir.nma
PYTHONPATH=python python training/train_qwen_noema.py --dry-run --count 2000

# 4. Chat live with ANY real pretrained GGUF LLM (Llama / SmolLM2 / TinyLlama / Qwen2 Q4_0 / Q8_0 / F16 / F32!)
./target/release/noema chat SmolLM2-135M-Instruct-Q4_0.gguf "Explain quantum physics simply:" --max-tokens 64 --temp 0.0

# 5. Run the autonomous hardware GPU Auto-Tuner & Tensor Core .nma epilogue fusion benchmark
./target/release/noema autotune

# 6. Run GPU-Parallel .nma Synthesis v2 (6/6 SAT PROVED at 2.90B prefix programs/sec!)
./target/release/noema gpu-synth

# 7. Run Zero-Allocation Multi-Stage Pipeline Deforestation + SAT Overflow Prover
./target/release/noema pipeline

# 8. Start the native zero-dependency 10-tool MCP JSON-RPC 2.0 server (see examples/mcp_config.json)
./target/release/noema mcp

# 9. Cross-compile ANY .nma binary to all 5 targets (x86-64 DLL/ELF, ARM64 ELF/Mach-O, PTX, SPIR-V, WebAssembly 1.0!)
./target/release/noema synth examples/masked_blend.nmac -o artifacts/custom_blend.nma
./target/release/noema wasm artifacts/custom_blend.nma -o artifacts/custom_blend.wasm --export blend
./target/release/noema arm64 artifacts/custom_blend.nma --macho -o artifacts/blend_apple_silicon.o
./target/release/noema spirv --gemm -o artifacts/gemm_i8.spv
./target/release/noema ptx --tc sm_89
./target/release/noema build artifacts/custom_blend.nma --out artifacts/custom_lib

# 10. Drop-in Python SDK (Windows DLL, Linux .so, macOS .dylib)
PYTHONPATH=python python -c "import noema; f = noema.compile_contract('contract b\nkind scalar(3)\nspec (a & ~c) | (b & c)\nverify sat\n'); print(hex(f(0xFF00, 0x00FF, 0x0F0F)))"
```

---

## Architecture (Zero External Dependencies)

| Module | Responsibility |
|---|---|
| `src/ai_train.rs`, `python/noema/rlvr.py`, `training/` | Bijective `NoemaTokenIR`, multi-core SAT-verified ChatML dataset generator (`noema dataset-gen`, `249 examples/sec`), parallel persistent RLVR/GRPO reward server (`noema score-batch`, `101 SAT rollouts/sec`), self-hosting `noema ai-synth` engine, LoRA→GGUF exporter (`export_noema_gguf.py`), and `Qwen2.5` / `Qwen4-35B-A3B` SFT + GRPO recipes. |
| `src/gguf.rs` | Zero-dependency **GGUF v2/v3** parser/writer (10 GGML quant types), SentencePiece & Qwen2/GPT-2 byte-level BPE tokenizer (with ChatML special tokens & single-digit splitting), GQA, NeoX/Llama RoPE, fast prefill-only KV path, `top-p` sampler, multi-core CPU & 7 native VRAM-resident PTX kernels (`noema chat` & `noema ai-synth`). |
| `src/autotune.rs` | Autonomous hardware GPU Auto-Tuner benchmarking `dp4a`, `TC-v1`, `TC-V2`, `W4A8`, and `.nma` epilogue-fused Tensor Cores via live CUDA events & persisting plans in `MerkleCache` (`noema autotune`). |
| `src/wasm.rs` | Zero-dependency binary **WebAssembly 1.0 (`.wasm`)** compiler (`Scalar`, `InPlaceTuple`, `ArrayFold`, `DotI8`, `ArrayMapF32`) + built-in binary Wasm 1.0 decoder & stack-machine verifier (`noema wasm`). |
| `src/pipeline.rs` | Multi-stage zero-allocation pipeline deforestation (`MapI64* → FilterI64* → FoldI64`, `MapF32* → FFma`) with Triple Formal Verification Gate (`noema pipeline`). |
| `src/sat.rs` & `src/verifier.rs` | Structural AIG gate-hashed **64-bit CDCL SAT prover** for both full-domain equivalence ($2^{192}$) **and** bounded `NoSignedOverflow` range proofs (`prove_no_signed_overflow`), Knuth 0-1 Principle verifier, and `MemorySafetyContract`. |
| `src/mcp.rs` & `examples/mcp_config.json` | Zero-dependency native JSON-RPC 2.0 **MCP (`2024-11-05`)** stdio server exposing **10 tools** (`noema_hw_info`, `noema_synth`, `noema_verify`, `noema_inspect`, `noema_compile_target`, `noema_eval_nma`, `noema_gpu_synth`, `noema_autotune`, `noema_score_rlvr`, `noema_ai_synth`). |
| `src/gpu_synth.rs` | Warp-coherent GPU-parallel `.nma` bytecode VM & 2-parent crossover evolutionary synthesizer (**6/6 SAT PROVED**, **2.90B** prefix programs/sec on RTX 4070 Ti). |
| `src/cuda_rt.rs` & `src/gpu_ptx.rs` | Zero-dep CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) + PTX 7.8 compiler (`ArrayFold`, `ByteScan`, `DotI8`, `ArrayMapF32`, `dp4a`, `cp.async` Tensor Cores + general `.nma` epilogue fusion, `W4A8`). |
| `src/spirv.rs` & `src/vulkan_rt.rs` | Zero-dep Khronos **Vulkan SPIR-V 1.0** compute shader compiler (`ArrayMapF32`, `ArrayFold`, `GemmI8`) + live `vulkan-1.dll` / `libvulkan.so.1` runtime. |
| `src/arm64.rs` | Native AArch64 / ARM64 + 128-bit NEON SIMD, Linux ELF64 `EM_AARCH64` `.o`, Apple Silicon Mach-O 64-bit `.o`, and bit-exact ISA emulator. |
| `src/x86_64.rs`, `src/jit.rs`, `src/aot.rs` | Bare-metal x86-64/BMI1/BMI2/AVX2/FMA3 emitter + cross-platform W^X JIT + zero-linker PE32+ `.dll`, COFF `.obj`, ELF64 `.o`, C `.h`, Python SDK. |
| `src/ir.rs`, `src/codec.rs`, `src/egraph.rs`, `src/module.rs` | Content-addressed 128-bit Merkle DAG IR, hardened De Bruijn `.nma` codec, Equality Saturation E-Graph superoptimizer, and `.nmam` Merkle modules. |
| `src/transformer.rs`, `src/hetero.rs`, `src/evolution.rs`, `src/library.rs`, `src/policy.rs`, `src/runtime.rs`, `src/cache.rs` | Built-in `W8A8` LLM benchmark (`noema llm`), Hybrid CPU+GPU engine, CEGIS/AlphaDev synthesis, DreamCoder vocabulary compression, REINFORCE `.nmap` policy trainer, and `MerkleCache`. |

---

## License

Licensed under the [MIT License](LICENSE).
