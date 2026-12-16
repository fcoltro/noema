# NOEMA v0.1

> **NOEMA** (Greek *nóēma* — pure thought without words) is a prototype **post-human programming language, formal verifier, E-Graph superoptimizer, DreamCoder-style vocabulary compressor, and bare-metal x86-64/BMI/AVX2 JIT compiler** written in zero-dependency Rust.

Instead of forcing an AI to think in 1970s human text syntax, NOEMA splits software cleanly at a **Boundary Contract**:
- **Outside the box (Boundary Contract):** Strict, machine-verifiable input/output semantics and safety invariants.
- **Inside the box (Post-Human Freedom):** Zero keywords, zero variable names, zero parser—programs are content-addressed 128-bit Merkle DAGs encoded in compact binary `.nma` files, formally verified, superoptimized via equality saturation, and compiled directly to native x86-64/AVX2 machine code with live hardware (`RDTSC`) feedback.

---

## Architecture

| Module | Role |
|---|---|
| `src/ir.rs` & `src/codec.rs` | Non-text, content-addressed 128-bit Merkle DAG & RVSDG IR with compact De Bruijn varint `.nma` binary serialization and on-demand *Human Projection* for auditability. |
| `src/sat.rs` & `src/verifier.rs` | Zero-dependency 64-bit bit-blasted CDCL SAT prover (2-watched literals, 1-UIP clause learning) for proving equivalence over all $2^{64k}$ inputs or extracting CEGIS counterexamples, plus Knuth's Zero-One Principle proof for sorting networks. |
| `src/egraph.rs` | Equality saturation E-Graph superoptimizer with algebraic/bitwise/BMI1 rules, branchless `Min/Max/Abs` fusion, `LEA` strength reduction, and exact Granlund–Montgomery magic multiplication eliminating 64-bit hardware `DIV`/`REM`. |
| `src/x86_64.rs` & `src/jit.rs` | Direct Windows x64 bare-metal machine-code emitter (`VirtualAlloc` + W^X `VirtualProtect`) with zero-callee-save leaf ABI, 4-instruction fused `CMOVG` sorting networks, VEX BMI1/BMI2 (`ANDN`, `BLSR`, `RORX`), and 256-bit AVX2 4×64-bit SIMD vectorization (including 4-wide `vpmuludq` 128-bit `MulHiU`). |
| `src/evolution.rs` & `src/library.rs` | CEGIS + Meet-in-the-Middle Observational Equivalence synthesis from pure contracts, AlphaDev-style sorting network evolution, `RDTSC` hardware-in-the-loop schedule search, and DreamCoder-style concept mining into single-byte opcodes (`0x80+`). |
| `src/bench.rs` | Head-to-head native benchmarks comparing NOEMA JIT against both Idiomatic Rust and Hand-Tuned Expert Rust compiled with `rustc --release` (`opt-level=3`, `lto="fat"`, `-C target-cpu=native`). |

---

## Highlights (Measured on Intel i7-12700K vs. Rust / LLVM 23 `-O3 -C target-cpu=native`)

- **Autonomous Discovery & Formal Proof:** From pure mathematical contracts alone, NOEMA discovers bit-kernels (including the non-human BMI1 identity `(a | m) ^ ((~b) & m)` for `masked_blend`), proves equivalence across all $2^{64k}$ inputs via CDCL SAT, and evolves optimal branchless `sort4`/`sort5`/`sort6` networks proved across all $2^{256}$–$2^{384}$ inputs.
- **Vocabulary Evolution (Transfer Learning):** Mining its own Merkle DAGs, NOEMA invents single-byte opcodes (`0x80..0x85`) that compress programs losslessly and cut synthesis search on harder composite tasks by **12x**.
- **Bare-Metal Performance & Density:**
  - `filter_sum` (64K, AVX2-256): **1.26x faster than Expert Rust (LLVM 23 `-O3`)** in a **30-byte** `.nma` binary.
  - `clamp_affine` (64K, AVX2-256): **1.01x vs. Expert Rust (LLVM 23 `-O3`)** in a **41-byte** `.nma` binary.
  - `sort6` (in-place): **6.31x faster than `slice::sort_unstable`**, **1.00x (tied) with hand-tuned Expert Rust** in a **100-byte** `.nma` binary.
  - `bit_parity`: **19.59x faster than idiomatic loop Rust** in **19 bytes** `.nma` / **19 bytes** x86-64 machine code.
  - `.nma` binaries are **4.0x–8.0x smaller** than equivalent Rust source text.

---

## Quick Start (Windows x86-64)

Requirements: Rust toolchain (`cargo` / `rustc`) on Windows x86-64. Zero external crates are used.

```powershell
# Run formal verifier, SAT solver, magic-div, E-graph, BMI/AVX2 JIT & codec tests
cargo test --release

# Run the full 5-phase discovery, vocabulary evolution, and benchmark arena
cargo run --release

# Inspect any compiled non-text binary `.nma` artifact (hex + Human Projection + x86-64)
.\target\release\noema.exe inspect artifacts\sort4.nma
.\target\release\noema.exe inspect artifacts\is_pow2.nma
```

---

## License

Licensed under the [MIT License](LICENSE).

