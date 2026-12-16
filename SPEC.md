# NOEMA Binary Format & Contract Specification (`SPEC.md` v0.3)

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

Supported kinds:
- `scalar(N)` with `spec <expr>` or `examples` table
- `sort(N)` (verified via Knuth's Zero-One Principle)
- `array_fold(<add|xor|min|max|or|and>, init=<v>)` with `spec <expr>`
- `array_scan` with `spec <expr>`
- `byte_scan(<is_ascii|count_byte|count_json>)`
- `dot_i8`

---

## 4. `.nmap` Neural Policy Binary Format
- Magic: `4E 4D 41 50` (`"NMAP"`), `epochs_trained: u32`, followed by little-endian `f32` MLP weights (`W1[48][20]`, `b1[48]`, `W2[23][48]`, `b2[23]`).

---

## 5. Heterogeneous Multi-Target Lowering (x86-64 AVX2 + NVIDIA PTX GPU)
Because `.nma` encodes pure, UB-free mathematical DAGs decoupled from execution schedules, a single `.nma` binary compiles simultaneously to:
1. **x86-64 / BMI1 / BMI2 / AVX2** (single-core or multi-core via `std::thread::scope`) for low-latency CPU execution and zero-linker `.dll`/`.obj`/`.o` AOT libraries.
2. **NVIDIA PTX 7.8 (`sm_89` / `sm_XY`)** JIT-compiled directly to native GPU SASS by `nvcuda.dll` / `libcuda.so.1` (zero CUDA SDK required):
   - `ArrayFold` → grid-stride parallel threads + unrolled power-of-2 shared-memory tree reduction
   - `ByteScan` → coalesced 32-bit SWAR (`popc.b32`) across warps
   - `DotI8` → `dp4a.s32.s32` with overflow-safe 64-bit widening
   - `GemmI8` → bank-conflict-free 16×16 shared-memory tiled (padded stride-17) `dp4a.s32.s32`
3. **Simultaneous Hybrid CPU + GPU Co-Execution**: associative reductions/scans partition Host-RAM slices across multi-core CPU AVX2 (`[0..split]`) and an async pinned-DMA CUDA stream (`[split..N]`), merging partial results bit-for-bit.
