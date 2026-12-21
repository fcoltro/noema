# Changelog

All notable releases of **NOEMA** — the zero-dependency, self-hosting neural-symbolic post-human programming language, 64-bit CDCL SAT prover, E-Graph superoptimizer, and 5-target bare-metal compiler.

## [1.0.0] — Production Self-Hosting Neural-Symbolic Compiler
- **Zero-Dependency Pretrained Model Fetcher (`noema pull-model`):** Built-in pure-Rust FIPS 180-4 SHA-256 cryptographic verifier + GitHub Releases fetcher caching `noema-qwen-1.5b-v3-q4_0.gguf` (`945.0 MiB`) in `.noema_cache/models/` with automatic `--model` resolution in `noema ai-synth` and MCP `noema_ai_synth`.
- **Multi-Function Single-Module WebAssembly 1.0 Bundles (`--wasm-bundle`) & Branchless `ArrayFilter` Wasm:** Compiles ALL 4 neural-synthesized kernel paradigms (`scalar`, `array_fold`, branchless `array_filter`, `array_map_f32`) into ONE compact multi-export `.wasm` module (`646 bytes` for all 4 functions + shared `memory`, live-verified bit-exact in Node.js V8 and built-in `exec_wasm_export`).
- **Live GPU Hardware Execution & Verification (`noema ai-synth --run-gpu`):** Immediately executes AI-synthesized vector kernels (`ArrayFold`, `ArrayMapF32`) LIVE on attached NVIDIA CUDA PTX (`sm_89`) and Khronos Vulkan SPIR-V 1.0 GPUs, verifying hardware bit-exact / IEEE-754 parity and measuring L2/VRAM throughput.
- **Declarative Multi-Stage Pipeline Contracts (`kind pipeline_i64(...)` in `.nmac`):** Express `stage map` / `stage filter` / `domain [lo, hi]` pipelines directly in `.nmac` files (e.g., `examples/telemetry_pipeline.nmac`), automatically deforesting to 0 allocations and passing the Triple Formal Verification Gate (64-bit SAT Fusion + SAT `NoSignedOverflow` + static `MemorySafetyContract`).
- **35/35 Release Tests & 3-Platform CI Green** (zero external Rust crates, prebuilt Windows/Linux/ARM64/Apple Silicon release binaries + downloadable `945.0 MiB` GGUF weights).

## [0.9.0] — Universal 8-Family Neural-Symbolic Compiler (92.5% GRPO Pass@1)
- Expanded `.nmac` DSL, 8-family `noema dataset-gen` (`314 verified examples/sec`), RLVR scorer, and `noema ai-synth` to cover scalar, SIMD `array_fold`, branchless `array_filter`, IEEE-754 `array_map_f32`, and multi-contract bundles (`--module`, `--build`, `--arm64`, `--ptx`, `--spirv`, `--wasm`).
- Live RTX 4070 Ti SFT + Online GRPO RLVR pushed `Qwen2.5-Coder-1.5B-Instruct` from `0.0% → 76.2% (SFT) → 92.5% Pass@1 (74/80)` across 80 strictly unseen 8-family contracts (`10/10` on 6 of 8 families).
- First public release of standalone `noema-qwen-1.5b-v3-q4_0.gguf` (`945.0 MiB`) directly on GitHub Releases.

## [0.8.0] — Self-Hosting Neural-Symbolic Loop (`noema ai-synth`)
- Upgraded native GGUF v3 + RTX PTX engine for full Qwen2.5-Instruct support (ChatML special tokens, single-digit BPE, Q/K/V biases, NeoX RoPE, prefill-only KV-cache path).
- Added zero-`llama.cpp` PEFT LoRA → GGUF v3 `Q4_0`/`Q8_0` exporter (`training/export_noema_gguf.py`), `noema ai-synth` with incremental VRAM KV-cached SAT counterexample self-repair (`187 tok/s`, `1.05 GB` VRAM, zero Python), and 10th MCP tool `noema_ai_synth`.

## [0.7.0] — AI-Native RLVR / GRPO Training Factory
- Added bijective `NoemaTokenIR` (`<nma>...</nma>`), multi-core SAT-verified ChatML generator (`noema dataset-gen`), parallel persistent RLVR scorer (`noema score-batch`, `101 SAT rollouts/sec`), `noema compile-ir`, Python RLVR bridge (`python/noema/rlvr.py`), and `Qwen2.5` / `Qwen4-35B-A3B` training recipes.

## [0.6.0] — GGUF LLM Chat Engine, Tensor Core Fusion, Wasm 1.0, Pipeline Deforestation & MCP
- Added zero-dep GGUF v2/v3 LLM engine (`SmolLM2-135M-Instruct` at `384.4 tok/s`), `.nma` Tensor Core epilogue fusion (`116.5 TOPS`), autonomous GPU auto-tuner, 6/6 SAT GPU-parallel synthesis (`2.90B/s`), WebAssembly 1.0 emitter + VM, zero-alloc pipeline deforestation + SAT `NoSignedOverflow` prover, Apple Silicon Mach-O ARM64, and native MCP JSON-RPC 2.0 server.

## [0.1.0 – 0.5.0] — Foundations
- Content-addressed `.nma` binary Merkle DAG IR, 64-bit CDCL SAT prover, E-Graph superoptimizer, x86-64/AVX2 W^X JIT & zero-linker PE32+ `.dll`/ELF64 `.o` AOT, ARM64/NEON, NVIDIA CUDA PTX (`dp4a`, `cp.async` Tensor Cores, `W4A8`), Khronos Vulkan SPIR-V 1.0, `.nmam` Merkle modules, `.nmac` contracts, `.nmap` RL policy, and Python SDK.
