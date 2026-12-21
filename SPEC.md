# NOEMA Binary Format & Contract Specification (`SPEC.md` v0.8)

This document formally specifies the **`.nma`** non-text binary program wire format, the **128-bit Merkle content addressing** scheme, the **`.nmap`** neural policy weight format, and the **`.nmac`** Boundary Contract DSL.

---

## 1. `.nma` Binary Program Format

A `.nma` file is a self-contained, little-endian binary graph encoding zero text syntax, zero variable names, and zero formatting whitespace.

### 1.1 File Header
| Offset | Size | Value / Description |
|---|---:|---|
| `0x00` | 4 B | Magic bytes: `4E 4D 41 00` (`"NMA\0"`) |
| `0x04` | 1 B | Format version: `0x01` |
| `0x05` | 1 B | Program Kind tag (`0x01`..`0x06`, see §1.2) |
| `0x06` | var | Kind-specific header + Schedule (§1.3) |
| ... | var | Canonical De Bruijn DAG body (§1.4) |

### 1.2 Program Kinds
| Tag | Kind | Kind Header Payload | C ABI Signature |
|---:|---|---|---|
| `0x01` | `Scalar` | *(none)* | `int64_t f(int64_t a0, ...)` |
| `0x02` | `InPlaceTuple` | `len: u8` | `void f(int64_t* ptr)` |
| `0x03` | `ArrayFold` | `init: SLEB128`, `combine: u8`, `Schedule` | `int64_t f(const int64_t* ptr, size_t len, int64_t p0, int64_t p1)` |
| `0x04` | `ArrayScan` | `Schedule` | `int64_t f(const int64_t* ptr, size_t len, int64_t init, int64_t p0)` |
| `0x05` | `ByteScan` | `mode: u8`, `Schedule` | `int64_t f(const uint8_t* ptr, size_t len, uint64_t param)` |
| `0x06` | `DotI8` | `Schedule` | `int64_t f(const int8_t* a, const int8_t* b, size_t len)` |
| `0x07` | `ArrayMapF32` | `Schedule` | `void f(const float* in, float* out, size_t len, float p0)` |
| `0x08` | `ArrayFilter` | `Schedule` | `size_t f(const int64_t* in, int64_t* out, size_t len, int64_t p0)` |

- `CombineOp`: `0=Add`, `1=Xor`, `2=MinS`, `3=MaxS`, `4=BitOr`, `5=BitAnd`.
- `ByteScanKind`: `0=IsAscii`, `1=CountByte`, `2=CountJsonStructural`.

### 1.3 Decoupled Hardware Schedule (`Schedule`)
| Field | Encoding | Meaning |
|---|---|---|
| `unroll` | `u8` | Loop unroll factor (`1, 2, 4, 8`) |
| `accumulators` | `u8` | Independent parallel accumulator lanes (`1..4`) |
| `flags` | `u8` | Bit 0: `use_bmi`, Bit 1: `use_lea`, Bit 2: `vectorize_avx2` |
| `prefetch_dist` | `ULEB128` | Software `PREFETCHT0` lookahead in bytes (`0` = off) |

### 1.4 Canonical De Bruijn DAG Encoding
1. `arity: u8`
2. `node_count: ULEB128`
3. `node_count` topologically sorted nodes (`cur = 0..node_count-1`):
   - `opcode: u8`
   - Operand references are **De Bruijn backward deltas** `ULEB128(cur - child_index)` (`>= 1`).
   - Constants use **ZigZag SLEB128** so small signed values (`-64..63`) occupy 1 byte.
4. `output_count: ULEB128`, followed by backward deltas `ULEB128(node_count - 1 - out_index)`.

### 1.5 Opcode Table
| Range | Category | Opcodes |
|---|---|---|
| `0x01`–`0x02` | Leaves | `0x01 Arg(u8)`, `0x02 Const(sleb128)` |
| `0x03`–`0x0C` | Unary ALU / BMI1 | `0x03 Neg`, `0x04 Not`, `0x05 Abs`, `0x06 PopCnt`, `0x07 Clz`, `0x08 Ctz`, `0x09 Bswap`, `0x0A Blsr`, `0x0B Blsi`, `0x0C Blsmsk` |
| `0x10`–`0x1E` | Binary ALU / Bitwise | `0x10 Add`, `0x11 Sub`, `0x12 Mul`, `0x13 MulHiU`, `0x14 UDiv`, `0x15 URem`, `0x16 And`, `0x17 Or`, `0x18 Xor`, `0x19 AndNot`, `0x1A Shl`, `0x1B ShrU`, `0x1C ShrS`, `0x1D Rol`, `0x1E Ror` |
| `0x20`–`0x29` | Branchless Cmp / Extrema | `0x20 Eq`, `0x21 Ne`, `0x22 LtS`, `0x23 LeS`, `0x24 LtU`, `0x25 LeU`, `0x26 MinS`, `0x27 MaxS`, `0x28 MinU`, `0x29 MaxU` |
| `0x30` | Ternary | `0x30 Select(cond, then, else)` |
| `0x40`–`0x4A` | IEEE-754 `f32` / FMA | `0x40 FConst(u32 LE)`, `0x41 FNeg`, `0x42 FAbs`, `0x43 FSqrt`, `0x44 FAdd`, `0x45 FSub`, `0x46 FMul`, `0x47 FDiv`, `0x48 FMin`, `0x49 FMax`, `0x4A FFma(a, b, c)` |
| `0x80`–`0xFD` | DreamCoder Learned Macros | Single-byte dynamically evolved concept opcodes (`id = byte - 0x80`), followed by `argc: u8` + `argc` De Bruijn deltas |
| `0xFE` | Extended Learned Macro | `0xFE`, `id: ULEB128`, `argc: u8`, `argc` De Bruijn deltas |

All operations have **total, deterministic, UB-free 64-bit semantics** (two's-complement wrapping arithmetic; shifts masked by `& 63`; divide/rem by zero returns `0`).

---

## 2. 128-Bit Merkle Content Addressing
Every DAG node carries a canonical 128-bit structural hash `H(op_tag, payload, child_hashes)`. Commutative binary ops canonicalize child order `(min(a,b), max(a,b))` before insertion, providing automatic Global Value Numbering (hash-consing) across every graph.

---

## 3. `.nmac` Boundary Contract DSL
Humans and upstream AI agents specify **only** the desired behavior in `.nmac` files:

```text
contract masked_blend
kind scalar(3)
spec (a & ~c) | (b & c)
verify sat
```

Supported kinds (single contract or multi-contract `.nmac` bundle):
- `scalar(N)` with `spec <expr>` or `examples` table
- `sort(N)` (verified via Knuth's Zero-One Principle)
- `array_fold(<add|xor|min|max|or|and>, init=<v>)` with `spec <expr>`
- `array_map_f32` with IEEE-754 `f32` `spec <expr>` (float literals + `fma`, `relu`, `fclamp`/`clamp`, `fmin`, `fmax`, `fabs`, `fneg`, `fsqrt`)
- `array_filter` with branchless predicate `spec <expr>` (statically memory-safe stream compaction)
- `pipeline_i64(<add|xor|min|max|or|and>[, init=<v>])` with declarative `stage map <expr>`, `stage filter <expr>`, and `domain [lo, hi]` directives (automatic zero-allocation deforestation + Triple Formal Verification Gate: SAT Fusion + SAT `NoSignedOverflow` + `MemorySafetyContract`)
- `array_scan` with `spec <expr>`
- `byte_scan(<is_ascii|count_byte|count_json>)`
- `dot_i8`

---

## 4. `.nmap` Neural Policy Binary Format
- Magic: `4E 4D 41 50` (`"NMAP"`), `epochs_trained: u32`, followed by little-endian `f32` MLP weights (`W1[48][20]`, `b1[48]`, `W2[23][48]`, `b2[23]`).

---

## 5. Multi-Target Backend Lowering & `.nmam` Merkle Modules
Because `.nma` encodes pure, UB-free mathematical DAGs decoupled from execution schedules, a single `.nma` binary compiles simultaneously to 4 targets:
1. **x86-64 / BMI1 / BMI2 / AVX2 / FMA3** (single-core, multi-core, zero-linker PE32+ `.dll`/`.obj`/`.o`, branchless statically-proved `ArrayFilter`, fused `ArrayMapF32`).
2. **ARM64 / AArch64 + NEON** (`EM_AARCH64 = 183` ELF64 `.o`, native `BIC`, `UMULH`, `CSEL`, NEON `CNT+ADDV` popcount).
3. **NVIDIA PTX 7.8 (`sm_89` / `sm_XY`)** JIT-compiled directly via `nvcuda.dll` / `libcuda.so.1`: `ArrayFold`, SWAR `ByteScan`, `dp4a` `DotI8`, fused `ArrayMapF32` (`fma.rn.f32`), 16×16 tiled `dp4a` `GemmI8`, and **4th-Gen Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`** + Simultaneous Hybrid CPU+GPU Co-Execution.
4. **Cross-Vendor Khronos Vulkan SPIR-V 1.0 (`0x07230203`)** binary `.spv` compute shaders executed live via `vulkan-1.dll` / `libvulkan.so.1` across AMD, Intel, Apple, and NVIDIA GPUs.

### `.nmam` Merkle-Linked Multi-Function Module Format
- Magic: `4E 4D 41 4D` (`"NMAM"`), version `0x01`, `prog_count: u32`, followed by deterministically sorted `(Hash128, byte_len: u32, .nma payload)` entries (tamper-verified on decode) and optional `(alias_utf8, Hash128)` export entries.

---

## 6. Native Agent Protocol (`noema mcp`), WebAssembly 1.0 & Formal Safety Gates (v0.6)

- **Model Context Protocol (`MCP 2024-11-05`):** `noema mcp` serves newline-delimited JSON-RPC 2.0 over stdio with zero external crates, exposing **8 tools**: `noema_hw_info`, `noema_synth`, `noema_verify`, `noema_inspect`, `noema_compile_target` (including `wasm`!), `noema_eval_nma`, `noema_gpu_synth`, and `noema_autotune`. Ready-to-use client configuration is shipped in `examples/mcp_config.json`.
- **5-Target Native & Portable Binary Emission:**
  - Windows x86-64: Zero-linker PE32+ `.dll` and COFF `.obj`
  - Linux x86-64 / ARM64: ELF64 `ET_REL` (`EM_X86_64 = 62`, `EM_AARCH64 = 183`)
  - Apple Silicon macOS ARM64: Mach-O 64-bit `MH_OBJECT` (`MH_MAGIC_64 = 0xFEEDFACF`, `CPU_TYPE_ARM64 = 0x0100000C`, `__TEXT,__text`, `LC_BUILD_VERSION`, `LC_SYMTAB`)
  - NVIDIA GPU: PTX 7.8 (`dp4a.s32.s32`, double-buffered `cp.async.cg.shared.global` `mma.sync.aligned.m16n8k32` with general register-resident `.nma` epilogue fusion, packed 4-bit `W4A8`, native GGUF `Q4_0`/`Q8_0`/`F32` GQA Transformer kernels, and register-resident 64-bit `.nma` synthesis VM)
  - Cross-Vendor GPU: Khronos Vulkan SPIR-V 1.0 (`ArrayMapF32`, 64-bit workgroup-reduction `ArrayFold`, universal `GemmI8`)
  - Portable Web / Edge Runtime: **WebAssembly 1.0 (`.wasm`, `\0asm\x01\0\0\0`)** emitting spec-compliant single- and multi-function bundles (`compile_bundle_wasm`, `--wasm-bundle`) with deduplicated Type/Function/Memory/Export/Code LEB128 sections for `Scalar`, `InPlaceTuple`, `ArrayFold`, branchless `ArrayFilter`, `DotI8`, and `ArrayMapF32`.
- **GGUF v2/v3 Pretrained LLM Ingestion (`src/gguf.rs`):** Supports GGML tensor types `F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, SentencePiece & GPT-2 byte-level BPE vocabularies, Grouped-Query Attention (GQA), Llama & NeoX split-half RoPE, and `temperature`/`top-p` streaming (`noema chat`).
- **Multi-Stage Pipeline Deforestation & SAT Overflow Prover (`src/pipeline.rs`, `src/sat.rs`):** Automatically fuses `MapI64* → FilterI64* → FoldI64` and `MapF32*` chains into single zero-allocation `.nma` kernels gated by 64-bit CDCL SAT equivalence proofs, 64-bit CDCL SAT bounded `NoSignedOverflow` proofs (`prove_no_signed_overflow`), and static `MemorySafetyContract` proofs.

---

## 7. `NoemaTokenIR` & RLVR / GRPO Formal Verification Protocol (v0.7)

- **Bijective `NoemaTokenIR` (`<nma>...</nma>`):** Compact 0-indexed SSA serialization (`a<arity>; v0; ...; <op> <idx...>`) that round-trips losslessly to exact `.nma` 128-bit Merkle root hashes without syntax overhead or variable names.
- **Persistent Batch RLVR Protocol (`noema score-batch`):** Accepts newline-delimited JSON objects or JSON arrays (`[{"contract":"...","candidate":"...","bounds":[[lo,hi]]}]`), evaluates all rollouts in parallel across host CPU cores via `std::thread::scope`, and emits structured JSON rewards combining parse validity (`+0.10`), continuous 64-vector fuzz accuracy (`+0.30`), 64-bit CDCL SAT proof (`+1.00`), SAT `NoSignedOverflow` domain safety (`+0.15`), native x86-64/ARM64/Wasm code-size efficiency (`+0.35`), and exact 64-bit failing counterexamples.
- **9th & 10th MCP Tools (`noema_score_rlvr`, `noema_ai_synth`):** Exposes both the parallel RLVR/GRPO SAT+hardware reward scorer and the zero-Python self-hosting neural-symbolic GGUF synthesizer live to any MCP-connected AI agent.
- **Universal Self-Hosting Neural-Symbolic Synthesis (`noema pull-model` + `noema ai-synth`, v0.8 → v1.0):** `noema pull-model` fetches `noema-qwen-1.5b-v3-q4_0.gguf` into `.noema_cache/models/` with built-in zero-dependency FIPS 180-4 SHA-256 verification. `noema ai-synth` auto-resolves the cached GGUF model, loads it **once** into VRAM via NOEMA's zero-dep PTX kernels, synthesizes single contracts or multi-contract `.nmac` bundles across `scalar`, `array_fold`, `array_filter`, `array_map_f32`, and `pipeline_i64`, verifies via 64-bit CDCL SAT or IEEE-754 F32 differential gating with incremental KV-cached counterexample self-repair & Best-of-N fallback, applies deterministic E-Graph / FMA lowering, emits `.nma`, Merkle `.nmam` modules, zero-linker native AOT bundles (`.dll`/`.obj`/`.o`/`.h`/`.py`), ARM64 ELF64/Mach-O `.o`, NVIDIA PTX, Vulkan SPIR-V 1.0, and single-file multi-export WebAssembly 1.0 bundles (`--wasm-bundle`), and optionally executes synthesized vector kernels LIVE on attached CUDA PTX + Vulkan SPIR-V GPUs (`--run-gpu`).

