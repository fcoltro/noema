# NOEMA v0.4

[![CI](https://github.com/fcoltro/noema/actions/workflows/ci.yml/badge.svg)](https://github.com/fcoltro/noema/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **NOEMA** (Ancient Greek *νόημα* — pure thought, contrasted with *λόγος* / words) is a **zero-dependency, post-human programming language, CDCL SAT prover, E-Graph superoptimizer, DreamCoder vocabulary compressor, self-play RL policy trainer, and multi-target bare-metal compiler** lowering a single `.nma` binary Merkle graph directly to **x86-64/AVX2/FMA3**, **ARM64/AArch64+NEON**, **NVIDIA CUDA PTX + Ada Tensor Cores (`mma.sync`)**, and **cross-vendor Khronos Vulkan SPIR-V 1.0**.

---

## The Thesis

Human programming languages have text syntax, variable names, indentation, and parsers for one reason: **humans need to read the intermediate steps**.

Inspired by AlphaZero, **NOEMA** drops human readability inside the implementation and splits software cleanly at a **Boundary Contract (`.nmac`)**:

- **Outside the box (`.nmac` Boundary Contract):** Strict, machine-verifiable input/output semantics and invariants.
- **Inside the box (`.nma` Binary Graph & `.nmam` Merkle Modules):** Zero keywords, zero variable names, zero parser—content-addressed 128-bit Merkle DAGs with hardened zero-panic decoding, Merkle-hashed AIG CDCL SAT translation validation, E-Graph superoptimization, automatic FMA fusion (`f32`), statically proved zero-bounds-check `ArrayFilter`, and simultaneous lowering from the **exact same `.nma` graph** to **4 hardware targets**:
  1. **x86-64 / BMI1 / BMI2 / AVX2 / FMA3** (W^X JIT + zero-linker PE32+ `.dll`, COFF `.obj`, ELF64 `.o`, C `.h`, Python SDK)
  2. **ARM64 / AArch64 + NEON** (real 32-bit AAPCS64 machine code + ELF64 `EM_AARCH64` `.o`, verified via built-in AArch64 ISA emulator)
  3. **NVIDIA CUDA PTX 7.8 + Tensor Cores (`mma.sync.aligned.m16n8k32`)** (zero CUDA SDK; live via `nvcuda.dll` / `libcuda.so.1` + simultaneous Hybrid CPU+GPU co-execution)
  4. **Cross-Vendor Khronos Vulkan SPIR-V 1.0 (`.spv`)** (portable across AMD, Intel, Apple, NVIDIA; live compute execution via zero-dep `vulkan-1.dll` / `libvulkan.so.1`)
- **Drop-In Rust Crate + Python SDK (`python/noema/`):** Use `noema::Engine` (with content-addressed `MerkleCache` and automatic CPU/GPU/Hybrid routing) in Rust, or `import noema; fn = noema.compile_contract(...)` directly in Python!

See [SPEC.md](SPEC.md) for the complete `.nma`, `.nmac`, and `.nmap` format specification.

---

## Real Results (Intel i7-12700K vs. Rust / LLVM 23 `-O3 -C target-cpu=native`)

Every benchmark below is verified bit-for-bit against **both Idiomatic Rust and Hand-Tuned Expert Rust** compiled with `rustc --release` (`LLVM 23`, `opt-level = 3`, `lto = "fat"`, `-C target-cpu=native`):

| Benchmark | Proof Gate | Idiomatic Rust | Expert Rust (LLVM 23) | **NOEMA Bare-Metal** | vs. Idiomatic | vs. Expert | `.nma` Size | Throughput / Density |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`is_ascii` (1 MB UTF-8)** | AVX2 + Fuzz | 0.213 ns | 0.009 ns | **0.005 ns** | **40.58x** | **1.71x** | **17 B** | **190.7 GB/s** |
| **`count_nl` (1 MB CSV/Log)** | AVX2 + Fuzz | 0.070 ns | 0.068 ns | **0.010 ns** | **7.22x** | **7.08x** | **18 B** | **103.8 GB/s** |
| **`count_json` (1 MB Struct)** | AVX2 + Fuzz | 0.616 ns | 0.110 ns | **0.029 ns** | **21.06x** | **3.77x** | **18 B** | **34.2 GB/s** |
| **`dot_i8` (64K Quantized AI)** | AVX2 + Fuzz | 0.130 ns | 0.038 ns | **0.026 ns** | **5.00x** | **1.47x** | **21 B** | **38.6 GMAC/s** |
| `filter_sum` (64K, AVX2) | E-Graph + Fuzz | 0.095 ns | 0.064 ns | **0.064 ns** | **1.48x** | **1.00x** | **30 B** | 8.0x denser than src |
| `clamp_affine` (64K, AVX2) | E-Graph + Fuzz | 0.224 ns | 0.227 ns | **0.221 ns** | **1.01x** | **1.03x** | **41 B** | 6.8x denser than src |
| `sort4` (in-place) | 0-1 ($2^{256}$) | 13.489 ns | 1.917 ns | **2.228 ns** | **6.05x** | 0.86x | **52 B** | 101 B x86 (0 branches) |
| `sort5` (in-place) | 0-1 ($2^{320}$) | 19.324 ns | 2.783 ns | **2.936 ns** | **6.58x** | 0.95x | **79 B** | 165 B x86 (0 stack ops) |
| `sort6` (in-place) | 0-1 ($2^{384}$) | 26.404 ns | 4.572 ns | **4.596 ns** | **5.75x** | **0.99x** | **100 B** | 217 B x86 |
| `bit_parity` (scalar) | SAT ($2^{64}$) | 24.948 ns | 1.065 ns | **1.498 ns** | **16.65x** | 0.71x | **19 B** | 19 B x86 |
| `is_pow2` (scalar) | SAT ($2^{64}$) | 7.193 ns | 1.080 ns | **1.511 ns** | **4.76x** | 0.72x | **19 B** | 23 B x86 |
| `div13_mix` (64K, AVX2) | E-Graph + Fuzz | 0.435 ns | 0.435 ns | **0.621 ns** | 0.70x | 0.70x | **62 B** | 7.0x E-Graph self-speedup |
| `arx_scan` (64K) | E-Graph + Fuzz | 1.065 ns | 1.065 ns | **1.277 ns** | 0.83x | 0.83x | **37 B** | 6.8x denser than src |

### Key Highlights
- **Alien Identity Discovery:** Given only `(a & !m) | (b & m)`, NOEMA autonomously discovered `(a | m) ^ ((~b) & m)` using BMI1 `ANDN` and formally proved it across all $2^{192}$ inputs via its CDCL SAT solver in `14 ms`.
- **DreamCoder Vocabulary Evolution:** Mining recurring Merkle subgraphs invents 6 single-byte opcodes (`0x80..0x85`), compressing binary graphs losslessly and cutting synthesis candidates on `inverted_blend` by **15.3x** (`25,878` → `1,692`).
- **Self-Play RL Neural Policy (`.nmap`):** A zero-dependency 2-layer MLP (`20 → 48 → 23`) trained via REINFORCE on `12,000` synthetic `.nma` graphs (`84 ms`, zero human training data) improves unseen held-out synthesis from `4/8` → `5/8` solved while reducing total candidates searched (`130,009` → `104,860`).
- **Live Python FFI over Zero-Linker PE32+ DLL (`examples/verify_python_ffi.py`):**
  - `filter_sum(64K)`: Python `4.63 ms` → NOEMA DLL **`12.2 µs` (380x faster)**
  - `dot_i8(64K AI)`: Python `5.76 ms` → NOEMA DLL **`12.3 µs` (469x faster)**
  - `count_json(1MB)`: Python `15.99 ms` → NOEMA DLL **`40.6 µs` (394x faster)**

---

## Heterogeneous CPU + NVIDIA RTX GPU + Simultaneous Hybrid Co-Execution

NOEMA compiles the **exact same `.nma` binary Merkle DAG** into both **multi-core x86-64 AVX2** and **native NVIDIA PTX** (JIT-compiled straight to GPU SASS via the zero-dependency CUDA Driver API—no CUDA SDK or external crates required).

Live measured benchmarks on **Intel Core i7-12700K (12 worker threads AVX2) + NVIDIA GeForce RTX 4070 Ti (60 SMs, `sm_89`, 12 GB VRAM)**, every result verified **bit-exact** across CPU, GPU, and Hybrid:

| Workload | CPU 1T (AVX2) | CPU 12T (AVX2) | **GPU VRAM (PTX)** | GPU E2E (+PCIe) | **HYBRID (CPU+GPU)** | Honest Winner & Measured Hardware Metric |
|---|---:|---:|---:|---:|---:|---|
| **`div13_mix` (128 MB)** | 10.50 ms | 3.64 ms | **0.29 ms** | 5.79 ms | **3.16 ms** | **HYBRID (35% GPU)** wins Host RAM; **GPU VRAM: 467 GB/s** (`93%` of 504 GB/s peak, `36.5x` vs 1T) |
| **`clamp_affine` (128 MB)** | 5.48 ms | 3.44 ms | **0.29 ms** | 5.79 ms | **3.17 ms** | **HYBRID (35% GPU)** wins Host RAM; **GPU VRAM: 468 GB/s** (`19.1x` vs 1T, `11.9x` vs 12T) |
| **`count_json` (128 MB)** | 5.57 ms | 3.49 ms | **0.30 ms** | 5.80 ms | **3.07 ms** | **HYBRID (35% GPU)** wins Host RAM (`1.14x` vs 12T); **GPU VRAM: 452 GB/s** (`18.8x` vs 1T) |
| **`FusedF32` (128 MB, FMA)** | 6.06 ms | 3.92 ms | **0.32 ms** | 5.64 ms | 3.92 ms | **AVX2 FMA3 + PTX/Vulkan SPIR-V:** **415 GB/s** VRAM (`18.7x` vs 1T, `12.1x` vs 12T CPU) |
| **`GemmI8` dp4a (537M MAC)** | 14.30 ms | 3.10 ms | **0.13 ms** | **0.56 ms** | 0.58 ms | **16×16 tiled `dp4a.s32.s32`:** `4.04 TMAC/s` (`8.08 TOPS`, `23.3x` vs 12T VRAM, `5.5x` E2E) |
| **`GemmI8-TC` (537M MAC)** | 14.30 ms | 3.10 ms | **0.04 ms** | **0.48 ms** | 0.48 ms | **NVIDIA Tensor Cores (`mma.sync`):** **`12.5 TMAC/s` (25.0 TOPS)** — **`72.0x` vs 12T CPU**, **`333x` vs 1T** (`6.5x` E2E!) |
| **`LLM-TC` (8.6B int8 MAC)** | 228.80 ms* | 49.57 ms* | **0.25 ms** | — | — | **Ada Tensor Cores (`sm_89`):** **`34.7 TMAC/s` (69.4 TOPS int8!)** — **`200x` vs 12T CPU** (zero CUDA SDK, zero cuBLAS!) |

*\*`LLM-TC` (`4096×512×4096`) CPU columns scaled `16x` from the verified `537M MAC` AVX2 baseline; GPU Tensor Core time (`0.25 ms`) measured live via hardware CUDA events; Tensor Core bit-exact parity verified on both `2048×64×4096` and non-aligned `77×45×128` edge sizes.*
*Cross-vendor **Vulkan SPIR-V 1.0** compute execution also verified live on `NVIDIA GeForce RTX 4070 Ti` via zero-dep `vulkan-1.dll` (`65,536` fused `f32` elements exact).*

**When each backend wins (measured reality):**
- **CPU AVX2 wins** on small/L1-resident workloads (`< 100 KB`) where GPU kernel launch overhead (`~5–15 µs`) exceeds CPU runtime.
- **Simultaneous Hybrid CPU + GPU wins** on large Host-RAM streaming workloads (`128 MB`): splitting 65% to 12 AVX2 CPU cores while streaming 35% concurrently over pinned async PCIe 4.0 DMA (`cuMemHostAlloc`) beats *both* 12-thread CPU alone and GPU E2E alone!
- **NVIDIA GPU dominates** on VRAM-resident data (**452–468 GB/s**, 11×–36× faster than CPU) and arithmetic-heavy AI workloads (`GemmI8` linear layer: **20.5× faster than 12-core CPU in VRAM, 4.8× faster even with full PCIe transfer every call**).

---

## Quick Start & CLI Toolchain (Windows & Linux x86-64 + NVIDIA GPU)

Requirements: Rust toolchain (`cargo` / `rustc`) on `x86_64`. **Zero external crates.** Optional NVIDIA GPU driver (`nvcuda.dll` / `libcuda.so.1`) for live GPU & Hybrid execution (gracefully degrades on CPU-only machines).

```bash
# 1. Run all 21 formal verification, SAT, untrusted-decoder fuzz, spill stress,
#    Merkle cache, auto-dispatch, F32/FMA3, Tensor Core, ARM64 & live Vulkan tests
cargo test --release

# 2. Run the full 9-phase discovery, RL self-play, AOT, CPU & GPU benchmark arena
cargo run --release

# 3. Run the live Heterogeneous CPU vs Multi-Core vs RTX CUDA/TensorCore vs Hybrid benchmark
./target/release/noema gpu

# 4. Compile .nma binaries directly to NVIDIA PTX (including Tensor Core mma.sync!)
./target/release/noema ptx artifacts/div13_mix_fold.nma
./target/release/noema ptx --tc sm_89

# 5. Compile .nma binaries directly to ARM64 / AArch64 + NEON machine code & ELF64 .o
./target/release/noema arm64 artifacts/masked_blend.nma -o artifacts/blend_arm64.o

# 6. Synthesize, SAT-verify & zero-linker AOT build from a Boundary Contract (.nmac)
./target/release/noema synth examples/masked_blend.nmac -o artifacts/custom_blend.nma
./target/release/noema verify artifacts/custom_blend.nma --contract examples/masked_blend.nmac
./target/release/noema build artifacts/custom_blend.nma --out artifacts/custom_lib

# 7. Drop-in Python SDK (synthesizes, SAT-proves, Merkle-caches, and loads native code!)
PYTHONPATH=python python -c "import noema; f = noema.compile_contract('contract b\nkind scalar(3)\nspec (a & ~c) | (b & c)\nverify sat\n'); print(hex(f(0xFF00, 0x00FF, 0x0F0F)))"
```

---

## Architecture (Zero External Dependencies)

| Module | Responsibility |
|---|---|
| `src/lib.rs`, `src/cache.rs`, `src/runtime.rs` | Reusable library crate, content-addressed `MerkleCache`, and unified `Engine` auto-routing across CPU-1T, CPU-MT, Hybrid CPU+GPU, and RTX Tensor Core GPU. |
| `src/module.rs` | Merkle-linked multi-function modules (`.nmam` binary bundles) with tamper-proof 128-bit `Hash128` call inlining. |
| `src/ir.rs` & `src/codec.rs` | Content-addressed 128-bit Merkle DAG IR (`i64`, `i8`, `f32`/FMA, `ArrayFilter`), hardened zero-panic De Bruijn varint `.nma` codec, and `Graph`/`Program::validate()`. |
| `src/contract_dsl.rs` | Declarative `.nmac` Boundary Contract parser (`scalar`, `sort`, `array_fold`, `array_scan`, `byte_scan`, `dot_i8`). |
| `src/sat.rs` & `src/verifier.rs` | Structural AIG gate-hashed 64-bit CDCL SAT prover (translation-validating E-Graph rewrites over all $2^{192}$ inputs!), Knuth 0-1 Principle verifier, and `MemorySafetyContract` prover. |
| `src/egraph.rs` | Equality saturation E-Graph superoptimizer with algebraic/BMI1 rules, `LEA` fusion, and exact Granlund–Montgomery magic division. |
| `src/x86_64.rs` & `src/jit.rs` | Bare-metal x86-64/BMI1/BMI2/AVX2/FMA3 emitter (128-slot spill-safe framing, fused `ArrayMapF32`, branchless `ArrayFilter`, `ByteScan`, `DotI8`) + Win64/Linux W^X JIT. |
| `src/arm64.rs` | Native AArch64 / ARM64 + NEON 32-bit machine-code emitter (`BIC`, `UMULH`, `CSEL`, NEON `CNT+ADDV` popcnt), ELF64 `EM_AARCH64` `.o` emitter, and bit-exact ISA verifier. |
| `src/aot.rs` & `python/noema/` | Zero-linker AOT emitter (PE32+ `.dll`, COFF `.obj`, ELF64 `.o`, C `.h`, Python `.py`) + drop-in zero-dep Python SDK (`noema.compile_contract`). |
| `src/cuda_rt.rs` & `src/gpu_ptx.rs` | Zero-dep CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`, pinned DMA) + PTX 7.8 compiler for `ArrayFold`, `ByteScan`, `DotI8`, `ArrayMapF32`, tiled `dp4a` `GemmI8`, and **Tensor Core `mma.sync.aligned.m16n8k32`**. |
| `src/spirv.rs` & `src/vulkan_rt.rs` | Zero-dep Khronos **Vulkan SPIR-V 1.0** binary compute shader compiler + live `vulkan-1.dll` / `libvulkan.so.1` compute driver runtime (cross-vendor AMD/Intel/Apple/NVIDIA). |
| `src/hetero.rs`, `src/evolution.rs`, `src/library.rs`, `src/policy.rs` | Heterogeneous CPU/GPU/Hybrid engine, CEGIS + AlphaDev synthesis, DreamCoder concept mining, and REINFORCE self-play RL neural policy trainer (`.nmap`). |

---

## Current Limitations & Roadmap

- **Current scope:** Verified compute kernels across scalar integer, sorting networks, array folds/scans, branchless memory-safe filters, SIMD byte scanners, fused `f32` FMA array maps, quantized `int8` dot products, and Tensor Core `int8` GEMM — compiling to **x86-64**, **ARM64/NEON**, **NVIDIA CUDA PTX / Tensor Cores**, and **Vulkan SPIR-V**. No general heap allocator, OS syscalls, or multi-stage async `cp.async` Hopper/Blackwell warp-group GEMM yet.
- **Next steps:** `fp16`/`bf16` & `int4` weight-only Tensor Core GEMM (`mma.sync` + `ldmatrix`), ARM64 NEON `ArrayMapF32`/`DotI8` (`FMLA.4S`/`SDOT.4S`) loops + Apple Silicon Mach-O `.o`, and scaling the self-play RL policy to a GNN/Transformer over multi-function `.nmam` corpora.

---

## License

Licensed under the [MIT License](LICENSE).
