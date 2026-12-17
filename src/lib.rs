#![allow(dead_code)]

//! **NOEMA** — Post-Human Content-Addressed Binary Graph Language, CDCL SAT Prover,
//! E-Graph Superoptimizer, DreamCoder Vocabulary Compressor, Self-Play RL Policy Trainer,
//! and Heterogeneous Bare-Metal x86-64/AVX2 + NVIDIA PTX GPU Compiler.

pub mod ai_train;
pub mod aot;
pub mod arm64;
pub mod autotune;
pub mod bench;
pub mod cache;
pub mod codec;
pub mod contract_dsl;
pub mod cuda_rt;
pub mod egraph;
pub mod eval;
pub mod evolution;
pub mod gguf;
pub mod gpu_ptx;
pub mod gpu_synth;
pub mod hetero;
pub mod ir;
pub mod jit;
pub mod library;
pub mod mcp;
pub mod module;
pub mod pipeline;
pub mod policy;
pub mod runtime;
pub mod sat;
pub mod spirv;
pub mod transformer;
pub mod verifier;
pub mod vulkan_rt;
pub mod wasm;
pub mod x86_64;

pub use cache::MerkleCache;
pub use contract_dsl::{ContractSpec, parse_contract_file, parse_contract_str};
pub use ir::{ByteScanKind, CombineOp, Graph, Hash128, LoopSchedule, Op, Program, ProgramKind};
pub use module::NoemaModule;
pub use runtime::{BackendRoute, Engine};
pub use verifier::{Contract, MemorySafetyContract, MemorySafetyProof, ProofStatus, verify_egraph_rewrite};
