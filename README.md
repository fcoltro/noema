# NOEMA v0.2

[![CI](https://github.com/fcoltro/noema/actions/workflows/ci.yml/badge.svg)](https://github.com/fcoltro/noema/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **NOEMA** (Ancient Greek *νόημα* — pure thought, contrasted with *λόγος* / words) is a **zero-dependency, post-human programming language, CDCL SAT prover, E-Graph superoptimizer, DreamCoder vocabulary compressor, self-play RL policy trainer, and bare-metal x86-64/BMI/AVX2 AOT & JIT compiler** built in Rust.

---

## The Thesis

Human programming languages have text syntax, variable names, indentation, and parsers for one reason: **humans need to read the intermediate steps**.

Inspired by AlphaZero, **NOEMA** drops human readability inside the implementation and splits software cleanly at a **Boundary Contract (`.nmac`)**:

- **Outside the box (`.nmac` Boundary Contract):** Strict, machine-verifiable input/output semantics and invariants.
- **Inside the box (`.nma` Binary Graph):** Zero keywords, zero variable names, zero parser—content-addressed 128-bit Merkle DAGs formally proved via CDCL SAT or Knuth's Zero-One Principle, superoptimized in an E-Graph, guided by a self-play RL neural policy, and compiled directly to bare-metal x86-64 / BMI1 / BMI2 / AVX2 machine code.
- **Zero-Linker Native Interop:** Compiles `.nma` graphs straight into standalone **Windows PE32+ `.dll`**, **COFF `.obj`**, **Linux ELF64 `.o`**, **C headers (`.h`)**, and **Python `ctypes` bindings (`.py`)**—callable from Python, C, C++, or Rust at **380x–469x Python speed** with zero external linkers or runtime dependencies.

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

## Quick Start & CLI Toolchain (Windows & Linux x86-64)

Requirements: Rust toolchain (`cargo` / `rustc`) on `x86_64`. **Zero external crates.**

```bash
# 1. Run all 9 formal verification, SAT, E-Graph, AOT, RL policy, and AVX2 JIT tests
cargo test --release

# 2. Run the full 8-phase discovery, RL self-play, AOT build, and benchmark arena
cargo run --release

# 3. Synthesize a verified .nma binary from a user-defined Boundary Contract (.nmac)
./target/release/noema synth examples/masked_blend.nmac -o artifacts/custom_blend.nma

# 4. Independently run the Formal Verification Gate on a .nma binary
./target/release/noema verify artifacts/custom_blend.nma --contract examples/masked_blend.nmac

# 5. AOT-compile .nma binaries into standalone .dll, .obj, .o, .h, and .py FFI bindings
./target/release/noema build artifacts/custom_blend.nma --out artifacts/custom_lib

# 6. Inspect raw binary hex, Merkle root, Human Projection, and x86-64 disassembly
./target/release/noema inspect artifacts/sort4.nma

# 7. (Windows) Call the compiled zero-linker PE32+ DLL directly from Python
python examples/verify_python_ffi.py
```

---

## Architecture (Zero External Dependencies)

| Module | Responsibility |
|---|---|
| `src/ir.rs` & `src/codec.rs` | Content-addressed 128-bit Merkle DAG & RVSDG IR, hash-consing GVN, De Bruijn varint `.nma` wire format, and Human Projection. |
| `src/contract_dsl.rs` | Declarative `.nmac` Boundary Contract parser (`scalar`, `sort`, `array_fold`, `array_scan`, `byte_scan`, `dot_i8`). |
| `src/sat.rs` & `src/verifier.rs` | MiniSat-style 64-bit bit-blasted CDCL SAT prover (2-watched literals, 1-UIP, VSIDS) + Knuth 0-1 Principle verifier. |
| `src/egraph.rs` | Equality saturation E-Graph superoptimizer with algebraic/BMI1 rules, `LEA` fusion, and exact Granlund–Montgomery magic division. |
| `src/x86_64.rs` & `src/jit.rs` | Bare-metal x86-64/BMI1/BMI2/AVX2 machine-code emitter supporting Windows x64 (`VirtualAlloc`) and Linux SysV AMD64 (`mmap`) W^X JIT, plus 32-byte/iter `ByteScan` and overflow-safe `DotI8`. |
| `src/aot.rs` | Zero-linker AOT emitter for standalone Windows PE32+ `.dll`, COFF `.obj`, Linux ELF64 `.o`, C `.h`, and Python `ctypes` `.py`. |
| `src/evolution.rs` & `src/library.rs` | Meet-in-the-Middle OE + CEGIS synthesis, AlphaDev-style sorting evolution, `RDTSC` hardware schedule search, and DreamCoder concept mining. |
| `src/policy.rs` | Zero-dep 2-layer MLP + REINFORCE self-play RL policy trainer over raw synthetic `.nma` Merkle graphs + `.nmap` binary weight persistence. |

---

## Current Limitations & Roadmap

- **Current scope:** Pure scalar kernels, fixed-size sorting networks, bounded array folds/scans, SIMD byte-stream scanners, and quantized `int8` dot products on `x86_64` (Windows & Linux). No general heap allocation, OS syscalls, or ARM64/NEON backend yet.
- **RL policy scale:** The built-in 2-layer MLP trains in `<100 ms` on CPU as a proof-of-concept; scaling to multi-function synthesis requires a deeper graph neural network / Transformer trained over larger self-play curricula.
- **Next steps:** ARM64/NEON backend, quantized `int4` matmul & softmax kernels, multi-threaded fork-join loop schedules, and deeper GNN/Transformer self-play training over `.nma` corpora.

---

## License

Licensed under the [MIT License](LICENSE).
