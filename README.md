# NOEMA v0.5

[![CI](https://github.com/fcoltro/noema/actions/workflows/ci.yml/badge.svg)](https://github.com/fcoltro/noema/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **NOEMA** (Ancient Greek *νόημα* — pure thought, contrasted with *λόγος* / words) is a **zero-dependency, post-human programming language, CDCL SAT prover, E-Graph superoptimizer, GPU-parallel program synthesizer, quantized Transformer LLM engine, native MCP server, and multi-target bare-metal compiler** lowering a single `.nma` binary Merkle graph directly to **x86-64/AVX2/FMA3**, **ARM64/AArch64+NEON (Linux ELF64 & Apple Silicon Mach-O + `MAP_JIT`)**, **NVIDIA CUDA PTX + `cp.async` Tensor Cores (`mma.sync`) + 4-bit `W4A8`**, and **cross-vendor Khronos Vulkan SPIR-V 1.0**.

---

## The Thesis

Human programming languages have text syntax, variable names, indentation, and parsers for one reason: **humans need to read the intermediate steps**.

Inspired by AlphaZero, **NOEMA** drops human readability inside the implementation and splits software cleanly at a **Boundary Contract (`.nmac`)**:

- **Outside the box (`.nmac` Boundary Contract):** Strict, machine-verifiable input/output semantics and invariants.
- **Inside the box (`.nma` Binary Graph & `.nmam` Merkle Modules):** Zero keywords, zero variable names, zero parser—content-addressed 128-bit Merkle DAGs with hardened zero-panic decoding, Merkle-hashed AIG CDCL SAT translation validation, E-Graph superoptimization, automatic FMA fusion (`f32`), statically proved zero-bounds-check `ArrayFilter`, GPU-parallel evolutionary synthesis (**2.91 billion prefix programs/sec**), and simultaneous lowering from the **exact same `.nma` graph** to **4 hardware targets**:
  1. **x86-64 / BMI1 / BMI2 / AVX2 / FMA3** (W^X JIT + zero-linker PE32+ `.dll`, COFF `.obj`, ELF64 `.o`, C `.h`, Python SDK)
  2. **ARM64 / AArch64 + 128-bit NEON SIMD** (real 32-bit AAPCS64 machine code for `Scalar`, `InPlaceTuple`, `ArrayFold`, `DotI8`, and 4-wide NEON `ArrayMapF32`; emits Linux ELF64 `EM_AARCH64` `.o` **and** Apple Silicon Mach-O 64-bit `.o` + `MAP_JIT` support; live ARM64 + NEON JIT & ELF64 `.o → .so → ctypes` verified on real ARM64 hardware via `ubuntu-24.04-arm` CI!)
  3. **NVIDIA CUDA PTX 7.8 + `cp.async` Tensor Cores (`mma.sync.aligned.m16n8k32`) + 4-bit `W4A8`** (zero CUDA SDK; live via `nvcuda.dll` / `libcuda.so.1`, simultaneous Hybrid CPU+GPU co-execution, **115.8 TOPS INT8**, **74.2 TOPS W4A8**, and a **100% VRAM-resident quantized Llama-style LLM engine running at 2,087–2,236 tok/s!**)
  4. **Cross-Vendor Khronos Vulkan SPIR-V 1.0 (`.spv`)** (portable across AMD, Intel, Apple, NVIDIA; live compute execution via zero-dep `vulkan-1.dll` / `libvulkan.so.1` for fused `ArrayMapF32`, 64-bit workgroup-reduction `ArrayFold`, and universal `GemmI8`)
- **AI-Native Interfaces:**
  - **Native MCP Server (`noema mcp`):** Zero-dependency JSON-RPC 2.0 Model Context Protocol (`2024-11-05`) stdio server exposing `noema_hw_info`, `noema_synth`, `noema_verify`, `noema_inspect`, and `noema_compile_target` to any AI agent.
  - **Drop-In Rust Crate + Python SDK (`python/noema/`):** Use `noema::Engine` (content-addressed `MerkleCache` + automatic CPU/GPU/Hybrid routing) in Rust, or `import noema; fn = noema.compile_contract(...)` directly in Python across Windows, Linux, and Apple Silicon macOS!

See [SPEC.md](SPEC.md) for the complete `.nma`, `.nmac`, `.nmam`, and `.nmap` format specification.

---

## Real Results — Frontier 1: End-to-End Quantized `W8A8` Transformer LLM in Pure NOEMA (`noema llm`)

A complete Llama-style quantized `W8A8` Transformer (`RMSNorm` → `Q/K/V` → `RoPE` → `KV-Cache` → `Causal Multi-Head Attention` → `SwiGLU` → `LM Head`) built with **zero external crates, zero CUDA SDK, zero cuBLAS, and zero PyTorch**, verified live on **Intel i7-12700K + NVIDIA GeForce RTX 4070 Ti (`stories_15m`: 6 layers, dim=288, hidden=768, 6 heads, vocab=4,096, 8.34M params)**:

| Execution Engine (Zero External Crates) | Workload | Measured Throughput | Parity vs. Reference |
|---|---|---:|---|
| **CPU Multi-Core AVX2** (12T `DotI8` JIT) | 64-token autoregressive decode | **76.1–78.5 tok/s** | Exact baseline |
| **RTX 4070 Ti VRAM-Resident PTX** (6 fused kernels, 0 PCIe copies/token!) | 64-token autoregressive decode | **2,087–2,236 tok/s** (**27.4x–28.5x** vs 12T CPU!) | `max_logit_diff = 0.0215` across all 4,096 logits |
| **RTX 4070 Ti Tensor Core Prefill** (`mma.sync`) | 256-token batch prefill (all 6 layers) | **724,638–820,008 tok/s** | Bit-exact INT8 matmul |

---

## Real Results — Frontier 2: Heterogeneous CPU + RTX 4070 Ti `cp.async` Tensor Cores + 4-Bit `W4A8` (`noema gpu`)

Live measured benchmarks on **Intel Core i7-12700K (12T AVX2) + NVIDIA GeForce RTX 4070 Ti (60 SMs, `sm_89`, 12 GB VRAM)**, every result verified **bit-exact** against x86-64 AVX2 CPU (including non-aligned edge dimensions `137×77×192` and `77×45×128`):

| Workload | CPU 1T (AVX2) | CPU 12T (AVX2) | **GPU VRAM (PTX)** | GPU E2E (+PCIe) | **HYBRID (CPU+GPU)** | Measured Hardware Metric & Winner |
|---|---:|---:|---:|---:|---:|---|
| **`div13_mix` (128 MB)** | 12.12 ms | 3.83 ms | **0.29 ms** | 5.81 ms | **3.42 ms** | **HYBRID (35% GPU)** wins Host RAM; **GPU VRAM: 466 GB/s** (`42.1x` vs 1T) |
| **`clamp_affine` (128 MB)** | 5.63 ms | 3.52 ms | **0.29 ms** | 5.79 ms | **3.21 ms** | **HYBRID (35% GPU)** wins Host RAM; **GPU VRAM: 467 GB/s** (`19.6x` vs 1T) |
| **`count_json` (128 MB)** | 5.58 ms | 3.51 ms | **0.30 ms** | 5.80 ms | **3.11 ms** | **HYBRID (35% GPU)** wins Host RAM; **GPU VRAM: 449 GB/s** (`18.7x` vs 1T) |
| **`FusedF32` (128 MB, FMA)** | 6.25 ms | 4.11 ms | **0.32 ms** | 5.63 ms | 4.11 ms | **AVX2 FMA3 / ARM64 NEON / PTX / Vulkan SPIR-V:** **416 GB/s** VRAM (`19.4x` vs 1T) |
| **`GemmI8` dp4a (537M MAC)** | 14.27 ms | 3.38 ms | **0.13 ms** | 0.61 ms | **0.56 ms** | **16×16 tiled `dp4a.s32.s32`:** `4.04 TMAC/s` (`8.08 TOPS`, `25.5x` vs 12T) |
| **`GemmI8-TC` (537M MAC)** | 14.27 ms | 3.38 ms | **0.04 ms** | **0.51 ms** | 0.51 ms | **Tensor Core v1 (`mma.sync`):** `12.2 TMAC/s` (`24.4 TOPS`, `76.9x` vs 12T) |
| **`LLM-TC` v1 (8.6B MAC)** | 228.28 ms* | 54.15 ms* | **0.25 ms** | — | — | **Tensor Core v1 (`64×32×64`):** `34.8 TMAC/s` (**69.6 TOPS INT8**, `219x` vs 12T) |
| **`TC-V2 cp.async` (8.6B MAC)** | 228.28 ms* | 54.15 ms* | **0.15 ms** | — | — | **Double-buffered `cp.async` `128×64×64` + fused ReLU:** **`57.9 TMAC/s` (115.8 TOPS INT8! `365x` vs 12T CPU!)** |
| **`W4A8-TC` (4-bit W, 8.6B)** | 228.28 ms* | 54.15 ms* | **0.23 ms** | — | — | **Packed 4-bit weights (`8 MB` vs `16 MB` VRAM) unpacked in-register into Tensor Cores:** **`37.1 TMAC/s` (74.2 TOPS!)** |

*\*`4096×512×4096` CPU columns scaled `16x` from verified `537M MAC` AVX2 baseline; all GPU times measured live via hardware CUDA events; zero CUDA SDK, zero cuBLAS.*
*Cross-vendor **Vulkan SPIR-V 1.0** live execution verified bit-exact on `NVIDIA GeForce RTX 4070 Ti` via zero-dep `vulkan-1.dll` across all 3 shaders: `ArrayMapF32` (65,536 elements), 64-bit workgroup-reduction `ArrayFold` (7,777 elements), and universal `GemmI8` (`53×41×64`).*

---

## Real Results — Frontier 3: GPU-Parallel `.nma` Synthesis on RTX 4070 Ti (`noema gpu-synth`)

A warp-coherent, 100% register-resident 64-bit SSA `.nma` bytecode VM compiled directly to NVIDIA PTX evaluates **6 prefix programs × 32 64-bit contract test vectors per thread** across all 60 SMs (zero warp divergence within warps, online REINFORCE policy distillation, and 64-bit CDCL SAT verification):

| Boundary Contract | Verification Gate | Prefix Programs Evaluated | GPU Kernel Time | Measured Throughput | Synthesized `.nma` |
|---|---|---:|---:|---:|---|
| **`clear_lsb`** | **SAT PROVED ($2^{64}$)** | 1,572,864 | **0.60 ms** | **2.64 B/s** | 2 nodes (`45b21e955123ad0a`) |
| **`bit_parity`** | **SAT PROVED ($2^{64}$)** | 1,572,864 | **0.56 ms** | **2.81 B/s** | 4 nodes (`9fc2ef144474333f`) |
| **`hamming_dist`** | **SAT PROVED ($2^{128}$)** | 1,572,864 | **0.55 ms** | **2.84 B/s** | 4 nodes (`6d97a467391f0f12`) |
| **`clamp`** | **SAT PROVED ($2^{192}$)** | 1,572,864 | **0.55 ms** | **2.88 B/s** | 5 nodes (`5419e65f97e9cbc1`) |
| **`masked_blend`** | **SAT PROVED ($2^{192}$)** | 22,020,096 | **7.57 ms** | **2.91 B/s** | 6 nodes (`72f6c074ff312db8`) |
| `avg_u64` (4-op) | 99.6% bits (CPU OE proves in 12 ms) | 100,663,296 | 35.15 ms | 2.86 B/s | 99.6% bit-match |

**Peak GPU `.nma` evaluator rate:** **2.91 billion prefix programs/sec (93.1 billion 64-bit executions/sec)** on a single RTX 4070 Ti!

---

## Real Results — Bare-Metal CPU (Intel i7-12700K vs. Rust / LLVM 23 `-O3 -C target-cpu=native`)

Every benchmark below is verified bit-for-bit against **both Idiomatic Rust and Hand-Tuned Expert Rust** compiled with `rustc --release` (`LLVM 23`, `opt-level = 3`, `lto = "fat"`, `-C target-cpu=native`):

| Benchmark | Proof Gate | Idiomatic Rust | Expert Rust (LLVM 23) | **NOEMA Bare-Metal** | vs. Idiomatic | vs. Expert | `.nma` Size | Throughput / Density |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`is_ascii` (1 MB UTF-8)** | AVX2 + Fuzz | 0.213 ns | 0.009 ns | **0.005 ns** | **40.58x** | **1.71x** | **17 B** | **190.7 GB/s** |
| **`count_nl` (1 MB CSV/Log)** | AVX2 + Fuzz | 0.070 ns | 0.068 ns | **0.010 ns** | **7.22x** | **7.08x** | **18 B** | **103.8 GB/s** |
| **`count_json` (1 MB Struct)** | AVX2 + Fuzz | 0.616 ns | 0.110 ns | **0.029 ns** | **21.06x** | **3.77x** | **18 B** | **34.2 GB/s** |
| **`dot_i8` (64K Quantized AI)** | AVX2 + Fuzz | 0.130 ns | 0.038 ns | **0.026 ns** | **5.00x** | **1.47x** | **21 B** | **38.6 GMAC/s** |
| `filter_sum` (64K, AVX2) | SAT ($2^{192}$) | 0.095 ns | 0.064 ns | **0.064 ns** | **1.48x** | **1.00x** | **30 B** | 8.0x denser than src |
| `clamp_affine` (64K, AVX2) | SAT ($2^{192}$) | 0.224 ns | 0.227 ns | **0.221 ns** | **1.01x** | **1.03x** | **41 B** | 6.8x denser than src |
| `sort4` (in-place) | 0-1 ($2^{256}$) | 13.489 ns | 1.917 ns | **2.228 ns** | **6.05x** | 0.86x | **52 B** | 101 B x86 (0 branches) |
| `sort5` (in-place) | 0-1 ($2^{320}$) | 19.324 ns | 2.783 ns | **2.936 ns** | **6.58x** | 0.95x | **79 B** | 165 B x86 (0 stack ops) |
| `sort6` (in-place) | 0-1 ($2^{384}$) | 26.404 ns | 4.572 ns | **4.596 ns** | **5.75x** | **0.99x** | **100 B** | 217 B x86 |
| `bit_parity` (scalar) | SAT ($2^{64}$) | 24.948 ns | 1.065 ns | **1.498 ns** | **16.65x** | 0.71x | **19 B** | 19 B x86 |
| `is_pow2` (scalar) | SAT ($2^{64}$) | 7.193 ns | 1.080 ns | **1.511 ns** | **4.76x** | 0.72x | **19 B** | 23 B x86 |
| `div13_mix` (64K, AVX2) | E-Graph + Fuzz | 0.435 ns | 0.435 ns | **0.621 ns** | 0.70x | 0.70x | **62 B** | 7.0x E-Graph self-speedup |
| `arx_scan` (64K) | SAT ($2^{192}$) | 1.065 ns | 1.065 ns | **1.277 ns** | 0.83x | 0.83x | **37 B** | 6.8x denser than src |

- **Alien Identity Discovery:** Given only `(a & !m) | (b & m)`, NOEMA autonomously discovered `(a | m) ^ ((~b) & m)` using BMI1 `ANDN` and formally proved it across all $2^{192}$ inputs via its CDCL SAT solver in `14 ms`.
- **DreamCoder Vocabulary Evolution:** Mining recurring Merkle subgraphs invents 6 single-byte opcodes (`0x80..0x85`), cutting synthesis candidates on `inverted_blend` by **15.3x** (`25,878` → `1,692`).
- **Live Python FFI over Zero-Linker PE32+ DLL (`examples/verify_python_ffi.py`):** `380x–469x` faster than pure Python (`filter_sum`, `dot_i8`, `count_json`), plus live x86-64 & ARM64 ELF64 `.o → .so → ctypes` verified on real hardware in CI!

---

## Quick Start & CLI Toolchain (Windows x64, Linux x64, macOS Apple Silicon ARM64)

Requirements: Rust toolchain (`cargo` / `rustc`). **Zero external crates.** Optional NVIDIA (`nvcuda.dll` / `libcuda.so.1`) or Vulkan (`vulkan-1.dll` / `libvulkan.so.1`) GPU driver for live GPU execution.

```bash
# 1. Run all 27 tests (SAT, E-Graph, LLM, Tensor Core V2/W4A8, GPU synth, MCP, ARM64 NEON/Mach-O, Vulkan SPIR-V)
cargo test --release

# 2. Run the native arena (x86-64/AVX2 9-phase arena on Win/Linux; ARM64/NEON+LLM arena on Apple Silicon)
cargo run --release

# 3. Run the pure NOEMA Quantized W8A8 Llama Transformer LLM engine (CPU AVX2/ARM64 + RTX VRAM PTX + TC Prefill)
./target/release/noema llm

# 4. Run the Heterogeneous CPU vs RTX Tensor Core V2 (cp.async 115.8 TOPS) vs W4A8 vs Hybrid benchmark
./target/release/noema gpu

# 5. Run GPU-Parallel .nma Program Synthesis on RTX (2.9B prefix programs/sec + 64-bit CDCL SAT proofs!)
./target/release/noema gpu-synth

# 6. Start the native zero-dependency MCP JSON-RPC 2.0 server over stdio (for Claude/Gemini/Cursor/Codex)
./target/release/noema mcp

# 7. Cross-compile .nma binaries to NVIDIA PTX, ARM64 ELF64 / Apple Silicon Mach-O, or Vulkan SPIR-V 1.0
./target/release/noema ptx --tc sm_89
./target/release/noema ptx --w4a8 sm_89
./target/release/noema arm64 artifacts/masked_blend.nma --macho -o artifacts/blend_apple_silicon.o
./target/release/noema spirv --gemm -o artifacts/gemm_i8.spv

# 8. Synthesize, SAT-verify & zero-linker AOT build from a Boundary Contract (.nmac)
./target/release/noema synth examples/masked_blend.nmac -o artifacts/custom_blend.nma
./target/release/noema verify artifacts/custom_blend.nma --contract examples/masked_blend.nmac
./target/release/noema build artifacts/custom_blend.nma --out artifacts/custom_lib

# 9. Drop-in Python SDK (Windows DLL, Linux .so, and Apple Silicon .dylib!)
PYTHONPATH=python python -c "import noema; f = noema.compile_contract('contract b\nkind scalar(3)\nspec (a & ~c) | (b & c)\nverify sat\n'); print(hex(f(0xFF00, 0x00FF, 0x0F0F)))"
```

---

## Architecture (Zero External Dependencies)

| Module | Responsibility |
|---|---|
| `src/lib.rs`, `src/cache.rs`, `src/runtime.rs` | Reusable library crate, content-addressed `MerkleCache`, and unified `Engine` auto-routing across x86-64/ARM64 CPU, Hybrid CPU+GPU, and RTX Tensor Core GPU. |
| `src/transformer.rs` | End-to-end quantized `W8A8` Llama-style Transformer LLM engine (multi-core CPU AVX2/ARM64 JIT + 6 VRAM-resident PTX kernels + Tensor Core batched prefill). |
| `src/gpu_synth.rs` | Warp-coherent, register-resident GPU-parallel `.nma` bytecode VM & evolutionary synthesizer (`2.91B` prefix programs/sec on RTX 4070 Ti) with CEGIS + CDCL SAT proofs + REINFORCE distillation. |
| `src/mcp.rs` | Zero-dependency native JSON-RPC 2.0 Model Context Protocol (`MCP 2024-11-05`) stdio server exposing 5 NOEMA compiler/verifier tools directly to AI agents. |
| `src/module.rs` | Merkle-linked multi-function modules (`.nmam` binary bundles) with tamper-proof 128-bit `Hash128` call inlining. |
| `src/ir.rs` & `src/codec.rs` | Content-addressed 128-bit Merkle DAG IR (`i64`, `i8`, `f32`/FMA, `ArrayFilter`), hardened zero-panic De Bruijn varint `.nma` codec, and `Graph`/`Program::validate()`. |
| `src/contract_dsl.rs` | Declarative `.nmac` Boundary Contract parser (`scalar`, `sort`, `array_fold`, `array_scan`, `byte_scan`, `dot_i8`). |
| `src/sat.rs` & `src/verifier.rs` | Structural AIG gate-hashed 64-bit CDCL SAT prover (translation-validating E-Graph rewrites over all $2^{192}$ inputs!), Knuth 0-1 Principle verifier, and `MemorySafetyContract` prover. |
| `src/egraph.rs` | Equality saturation E-Graph superoptimizer with algebraic/BMI1 rules, `LEA` fusion, and exact Granlund–Montgomery magic division. |
| `src/x86_64.rs` & `src/jit.rs` | Bare-metal x86-64/BMI1/BMI2/AVX2/FMA3 emitter (128-slot spill-safe framing) + Win64, Linux, and Apple Silicon (`MAP_JIT` + `pthread_jit_write_protect_np`) W^X JIT. |
| `src/arm64.rs` | Native AArch64 / ARM64 + 128-bit NEON SIMD (`ArrayMapF32` `FMLA.4S`/`FSQRT.4S`, `ArrayFold`, `DotI8`, `Scalar`, `InPlaceTuple`), Linux ELF64 `EM_AARCH64` `.o`, Apple Silicon Mach-O 64-bit `.o`, and bit-exact ISA emulator. |
| `src/aot.rs` & `python/noema/` | Zero-linker AOT emitter (PE32+ `.dll`, COFF `.obj`, ELF64 `.o`, C `.h`, Python `.py`) + cross-platform zero-dep Python SDK (`noema.compile_contract`). |
| `src/cuda_rt.rs` & `src/gpu_ptx.rs` | Zero-dep CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`, pinned DMA) + PTX 7.8 compiler for `ArrayFold`, `ByteScan`, `DotI8`, `ArrayMapF32`, tiled `dp4a`, **double-buffered `cp.async` Tensor Core `mma.sync` + fused ReLU**, and **4-bit `W4A8` Tensor Core GEMM**. |
| `src/spirv.rs` & `src/vulkan_rt.rs` | Zero-dep Khronos **Vulkan SPIR-V 1.0** compute shader compiler (`ArrayMapF32`, 64-bit workgroup-reduction `ArrayFold`, universal `GemmI8`) + live `vulkan-1.dll` / `libvulkan.so.1` runtime. |
| `src/hetero.rs`, `src/evolution.rs`, `src/library.rs`, `src/policy.rs` | Heterogeneous CPU/GPU/Hybrid engine, CEGIS + AlphaDev synthesis, DreamCoder concept mining, and REINFORCE self-play RL neural policy trainer (`.nmap`). |

---

## License

Licensed under the [MIT License](LICENSE).
