# NOEMA v0.1

[![CI](https://github.com/fcoltro/noema/actions/workflows/ci.yml/badge.svg)](https://github.com/fcoltro/noema/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **NOEMA** (Ancient Greek *νόημα* — pure thought, contrasted with *λόγος* / words) is a **zero-dependency, post-human programming language, CDCL SAT prover, E-Graph superoptimizer, DreamCoder-style vocabulary compressor, and bare-metal x86-64/BMI/AVX2 JIT compiler** built in Rust.

---

## The Thesis

Human programming languages have text syntax, variable names, indentation, and parsers for one reason: **humans need to read the intermediate steps**.

Inspired by AlphaZero, **NOEMA** tests what happens when you drop human readability completely and split computation at a **Boundary Contract**:

- **Outside the box (Boundary Contract):** Strict, machine-verifiable input/output semantics, resource limits, and safety invariants.
- **Inside the box (Total Post-Human Freedom):** Zero keywords, zero variable names, zero parser. Programs are content-addressed 128-bit Merkle DAGs stored as compact `.nma` binaries, formally proved equivalent across all inputs, superoptimized in an E-Graph, and compiled straight into native x86-64 / BMI1 / BMI2 / AVX2 machine code tuned via live `RDTSC` hardware feedback.
- **Auditability:** A human never writes NOEMA directly; an on-demand *Human Projection* renders any binary graph and its exact x86-64 disassembly for inspection.

---

## Real Discoveries from Pure Contracts (Zero Human Code Given)

### 1. Alien Boolean Identity Auto-Discovered & SAT-Proved over $2^{192}$ Inputs
Given **only** the mathematical contract `masked_blend(a, b, m) = (a & !m) | (b & m)`, NOEMA did not synthesize the human formula. It invented an alternative identity using x86 BMI1 `ANDN` and formally proved bit-exact equivalence across all $2^{192}$ triples via its built-in bit-blasted CDCL SAT solver in **14.1 ms**:

```text
// Human Projection of NOEMA Graph #696e1877fc62c2e0 (25 bytes .nma)
  v0 = arg(0)           // a
  v1 = arg(2)           // m
  v2 = or(v0, v1)       // a | m
  v3 = arg(1)           // b
  v4 = andn(v3, v1)     // (~b) & m   (1-cycle BMI1 ANDN)
  v5 = xor(v2, v4)      // (a | m) ^ ((~b) & m)
  return [v5]
```

### 2. AlphaDev-Style Branchless Sorting Networks Evolved from Scratch
Given **only** the contract *"output must be a sorted permutation"* (no sorting algorithm provided), NOEMA evolves optimal compare-exchange networks in `< 5 ms`, proves them across all $2^{64N}$ inputs via **Knuth's Zero-One Principle**, and compiles them to zero-branch, zero-stack-frame `CMOVG` register networks.

Inspecting `artifacts/sort4.nma` (**52 bytes** of binary graph → **101 bytes** of bare-metal x86-64):

```text
Raw .nma (52B): 4e 4d 41 00 01 02 04 04 0e 01 00 01 01 01 02 01 03 26 04 03 27 05 04 ...

Compiled Native x86-64 (101B, 0 branches, 0 stack ops):
  mov r8,  [rcx + 0]     ; load all 4 elements into volatile registers
  mov r9,  [rcx + 8]
  mov r10, [rcx + 16]
  mov r11, [rcx + 24]
  mov rax, r8            ; 5 fused 4-instruction compare-exchanges:
  cmp r8,  r9            ;   1 CMP + 2 CMOVG (reusing RFLAGS!)
  cmovg r8, r9
  cmovg r9, rax
  ...
  mov [rcx + 0],  r8
  mov [rcx + 8],  r9
  mov [rcx + 16], r10
  mov [rcx + 24], r11
  ret
```

### 3. DreamCoder-Style Vocabulary Evolution (Transfer Learning)
Mining recurring subgraphs across its own Merkle DAG corpus, NOEMA invents **6 single-byte Learned Macro-Opcodes (`0x80..0x85`)**—such as `@M0 = [maxs -> mins]` (clamp) and `@M2 = [or -> andn -> xor]` (its alien blend)—compressing programs losslessly and cutting search effort on a harder 3-arg composite task (`inverted_blend`, SAT-proved over $2^{192}$ inputs) by **12.0x** (`25,878` → `2,164` candidates).

---

## Honest Head-to-Head Benchmarks (NOEMA JIT vs. Rust / LLVM 23 `-O3`)

Measured on an **Intel Core i7-12700K** (Windows x86-64) against **both Idiomatic Rust and Hand-Tuned Expert Rust** compiled with `rustc 1.100.1 --release` (`LLVM 23.1.5`, `opt-level = 3`, `lto = "fat"`, `-C target-cpu=native`), verified bit-for-bit across every test vector:

| Benchmark | Proof Gate | Idiomatic Rust | Expert Rust (LLVM 23) | **NOEMA JIT** | vs. Idiomatic | vs. Expert | `.nma` Size | vs. Rust Src |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `is_pow2` (scalar) | SAT ($2^{64}$) | 6.02 ns | 0.84 ns | **1.25 ns** | **4.81x** | 0.67x | **19 B** | **7.8x** |
| `bit_parity` (scalar) | SAT ($2^{64}$) | 24.51 ns | 0.84 ns | **1.25 ns** | **19.59x** | 0.67x | **19 B** | **7.2x** |
| `sort4` (in-place) | 0-1 ($2^{256}$) | 12.13 ns | 1.72 ns | **2.12 ns** | **5.73x** | 0.81x | **52 B** | **6.2x** |
| `sort5` (in-place) | 0-1 ($2^{320}$) | 18.82 ns | 2.80 ns | **2.91 ns** | **6.46x** | 0.96x | **79 B** | **5.7x** |
| `sort6` (in-place) | 0-1 ($2^{384}$) | 24.14 ns | 3.83 ns | **3.83 ns** | **6.31x** | **1.00x** | **100 B** | **5.6x** |
| `filter_sum` (64K, AVX2) | E-Graph + Fuzz | 0.08 ns | 0.09 ns | **0.07 ns** | **1.13x** | **1.26x** | **30 B** | **8.0x** |
| `clamp_affine` (64K, AVX2) | E-Graph + Fuzz | 0.22 ns | 0.22 ns | **0.22 ns** | 0.99x | **1.01x** | **41 B** | **6.8x** |
| `div13_mix` (64K, AVX2) | E-Graph + Fuzz | 0.42 ns | 0.42 ns | **0.60 ns** | 0.70x | 0.70x | **62 B** | **4.7x** |
| `arx_scan` (64K) | E-Graph + Fuzz | 1.02 ns | 1.02 ns | **1.20 ns** | 0.85x | 0.85x | **37 B** | **6.8x** |

*On `div13_mix_fold`, NOEMA's E-Graph automatically eliminates hardware `DIV`/`REM` via Granlund–Montgomery magic multiplication (`mulhi_u(x, 0x4ec4ec4ec4ec4ec5) >> 2`), speeding up its own execution by **6.93x** (`14.73 → 2.12 cycles/elem`).*

---

## Architecture (Zero External Crates)

| File | Responsibility |
|---|---|
| `src/ir.rs` & `src/codec.rs` | Content-addressed 128-bit Merkle DAG & RVSDG IR, hash-consing GVN, De Bruijn varint `.nma` binary wire format, and on-demand Human Projection. |
| `src/sat.rs` & `src/verifier.rs` | Built-in MiniSat-style CDCL SAT solver (2-watched literals, 1-UIP learning, VSIDS), 64-bit bit-blasting Tseitin circuit builder, CEGIS counterexamples, and Knuth 0-1 Principle verifier. |
| `src/egraph.rs` | Equality saturation E-Graph superoptimizer with algebraic/bitwise/BMI1 rules, branchless `Min/Max/Abs` fusion, `LEA` strength reduction, and exact 64-bit unsigned magic division. |
| `src/x86_64.rs` & `src/jit.rs` | Bare-metal x86-64 machine-code emitter supporting both **Windows x64 (`VirtualAlloc`)** and **Linux/Unix SysV AMD64 (`mmap`)** with W^X protection, zero-callee-save leaf ABI, VEX BMI1/BMI2, and 256-bit AVX2 4×64-bit SIMD (including 4-wide `vpmuludq` 128-bit `MulHiU`). |
| `src/evolution.rs` & `src/library.rs` | Meet-in-the-Middle OE + CEGIS scalar synthesis, simulated-annealing sorting network evolution, `RDTSC` hardware-in-the-loop schedule search, and DreamCoder concept mining. |
| `src/bench.rs` | Fair head-to-head native benchmarks (`#[inline(never)]`, `black_box`, `RDTSC` + median timings). |

---

## Quick Start (Windows x86-64 & Linux x86-64)

Requirements: Rust toolchain (`cargo` / `rustc`) on an `x86_64` CPU. **Zero external crate dependencies.**

```bash
# 1. Run formal SAT prover, magic-div, E-graph, BMI/AVX2 JIT, and binary codec tests
cargo test --release

# 2. Run the full 5-phase discovery, vocabulary evolution, and benchmark arena
cargo run --release

# 3. Inspect any saved binary `.nma` program (raw hex + Human Projection + x86-64)
./target/release/noema inspect artifacts/sort4.nma
./target/release/noema inspect artifacts/is_pow2.nma
./target/release/noema inspect artifacts/filter_sum.nma
```

---

## Current Limitations & Roadmap

NOEMA v0.1 is an early research prototype built to validate the end-to-end post-human loop:

- **Current scope:** Pure scalar kernels, fixed-size in-place tuple networks, and bounded non-aliasing RVSDG array folds/scans on `x86_64` (Windows & Linux). No general heap allocation, syscalls, closures, or ARM64 backend yet.
- **Synthesis scale:** Exact enumerative/MITM CEGIS synthesis currently targets small kernels (up to ~5 ops) and evolutionary search targets sorting networks up to $N \approx 6\text{–}8$.
- **Next directions:**
  - Neural / RL-guided graph mutation over `.nma` Merkle DAGs for larger algorithms
  - Decoupled memory-layout schedules (SoA vs. AoS, cache tiling, multi-threaded fork-join)
  - AOT native object/executable emission and C ABI FFI boundary contracts
  - ARM64 / NEON backend

---

## License

Licensed under the [MIT License](LICENSE).
