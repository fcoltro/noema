//! Zero-Dependency Native Model Context Protocol (MCP `2024-11-05`) JSON-RPC 2.0 Server.
//!
//! Exposes NOEMA directly over stdio (`noema mcp`) so any MCP-capable AI agent
//! (Claude, Gemini, Antigravity, Cursor, Codex, etc.) can invoke NOEMA natively as a
//! post-human binary graph synthesizer, 64-bit CDCL SAT prover, E-Graph superoptimizer,
//! and multi-target bare-metal compiler (x86-64/AVX2, ARM64/Mach-O/ELF64, NVIDIA PTX, Vulkan SPIR-V).

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;

use crate::ai_train::{
    benchmark_synthesized_gpu_kernel, neural_synthesize_bundle, score_rlvr_candidate,
};
use crate::aot::{ExportedKernel, write_aot_bundle};
use crate::arm64::{compile_program_arm64, emit_arm64_elf64_obj, emit_arm64_macho_obj};
use crate::autotune::run_gpu_autotuner;
use crate::cache::MerkleCache;
use crate::codec::{decode_program, encode_program};
use crate::contract_dsl::{ContractSpec, parse_contract_str};
use crate::cuda_rt::CudaRuntime;
use crate::egraph::{CostModel, superoptimize};
use crate::eval::eval_scalar;
use crate::evolution::{synthesize_scalar, synthesize_sort_network};
use crate::gpu_ptx::{
    compile_array_fold_ptx, compile_array_map_f32_ptx, compile_byte_scan_ptx, compile_dot_i8_ptx,
    compile_gemm_i8_tc_v2_ptx, compile_gemm_w4a8_tensorcore_ptx,
};
use crate::gpu_synth::gpu_synthesize_contract;
use crate::ir::{CombineOp, Graph, LoopSchedule, Op, Program, ProgramKind};
use crate::module::NoemaModule;
use crate::spirv::{
    compile_array_fold_spirv, compile_array_map_f32_spirv, compile_gemm_i8_spirv,
    spirv_words_to_bytes,
};
use crate::verifier::ProofStatus;
use crate::vulkan_rt::VulkanComputeRuntime;
use crate::wasm::{compile_bundle_wasm, compile_program_wasm};
use crate::x86_64::{CpuCaps, compile_program};

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
pub const MCP_SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

// =============================================================================
// Minimal Zero-Dependency JSON AST, Parser & Serializer
// =============================================================================

#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn obj(fields: Vec<(&str, JsonValue)>) -> Self {
        JsonValue::Object(fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Int(i) => Some(*i),
            JsonValue::Float(f) => Some(*f as i64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Int(i) => out.push_str(&i.to_string()),
            JsonValue::Float(f) => {
                if f.is_finite() {
                    out.push_str(&f.to_string());
                } else {
                    out.push_str("null");
                }
            }
            JsonValue::Str(s) => write_json_str(s, out),
            JsonValue::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out);
                }
                out.push(']');
            }
            JsonValue::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(k, out);
                    out.push(':');
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self { bytes: input.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek().ok_or("unexpected EOF")? {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::Str),
            b't' => self.expect_lit(b"true").map(|_| JsonValue::Bool(true)),
            b'f' => self.expect_lit(b"false").map(|_| JsonValue::Bool(false)),
            b'n' => self.expect_lit(b"null").map(|_| JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            c => Err(format!("unexpected byte '{}' at {}", c as char, self.pos)),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("expected literal at {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                let esc = *self.bytes.get(self.pos).ok_or("unterminated escape")?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0C'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err("incomplete \\u escape".into());
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|_| "invalid utf8 in \\u")?;
                        self.pos += 4;
                        let code = u32::from_str_radix(hex, 16).map_err(|_| "invalid \\u hex")?;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("invalid escape \\{}", other as char)),
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                // Multi-byte UTF-8 sequence
                let start = self.pos - 1;
                let s = std::str::from_utf8(&self.bytes[start..])
                    .map_err(|_| "invalid utf-8 in JSON string")?;
                let ch = s.chars().next().ok_or("empty utf-8 char")?;
                out.push(ch);
                self.pos = start + ch.len_utf8();
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut is_float = false;
        while let Some(b) = self.peek() {
            match b {
                b'0'..=b'9' => self.pos += 1,
                b'.' | b'e' | b'E' | b'+' | b'-' if self.pos > start => {
                    is_float = true;
                    self.pos += 1;
                }
                _ => break,
            }
        }
        let tok = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "bad num utf8")?;
        if !is_float {
            if let Ok(i) = tok.parse::<i64>() {
                return Ok(JsonValue::Int(i));
            }
        }
        tok.parse::<f64>()
            .map(JsonValue::Float)
            .map_err(|_| format!("invalid number '{tok}'"))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
            }
        }
    }
}

pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut p = JsonParser::new(input);
    let v = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing garbage at byte {}", p.pos));
    }
    Ok(v)
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn hex_decode(hex: &str) -> Result<Vec<u8>, String> {
    let clean: String = hex.chars().filter(|c| !c.is_whitespace()).collect();
    if clean.len() % 2 != 0 {
        return Err("hex string length must be even".into());
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    for i in (0..clean.len()).step_by(2) {
        let byte = u8::from_str_radix(&clean[i..i + 2], 16)
            .map_err(|_| format!("invalid hex byte at offset {i}"))?;
        out.push(byte);
    }
    Ok(out)
}

// =============================================================================
// Preset Boundary Contracts for Agent Ergonomics
// =============================================================================

fn build_preset_contract(preset: &str) -> Result<ContractSpec, String> {
    let src = match preset {
        "clear_lsb" => "contract clear_lsb\nkind scalar(1)\nspec blsr(x)",
        "bit_parity" => "contract bit_parity\nkind scalar(1)\nspec popcnt(x) & 1",
        "is_pow2" => "contract is_pow2\nkind scalar(1)\nspec (x != 0) & ((x & (x - 1)) == 0)",
        "masked_blend" => "contract masked_blend\nkind scalar(3)\nspec (a & ~m) | (b & m)",
        "avg_u64" => "contract avg_u64\nkind scalar(2)\nspec (a & b) + ((a ^ b) >> 1)",
        "clamp" => "contract clamp\nkind scalar(3)\nspec clamp(x, lo, hi)",
        "abs_diff" => "contract abs_diff\nkind scalar(2)\nspec abs(a - b)",
        "sort4" => "contract sort4\nkind sort(4)",
        "sort5" => "contract sort5\nkind sort(5)",
        _ => {
            return Err(format!(
                "unknown preset '{preset}'. Supported: clear_lsb, bit_parity, is_pow2, masked_blend, avg_u64, clamp, abs_diff, sort4, sort5"
            ));
        }
    };
    parse_contract_str(src)
}

fn target_comparators_for_sort(n: usize) -> usize {
    match n {
        2 => 1,
        3 => 3,
        4 => 5,
        5 => 9,
        6 => 12,
        _ => (n * (n - 1)) / 2,
    }
}

fn load_program_from_args(args: &JsonValue) -> Result<Program, String> {
    if let Some(path) = args.get("nma_path").and_then(|v| v.as_str()) {
        let bytes = fs::read(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
        return decode_program(&bytes);
    }
    if let Some(hex) = args.get("nma_hex").and_then(|v| v.as_str()) {
        let bytes = hex_decode(hex)?;
        return decode_program(&bytes);
    }
    if let Some(preset) = args.get("preset").and_then(|v| v.as_str()) {
        let spec = build_preset_contract(preset)?;
        if let Some(prog) = spec.to_seed_program() {
            return Ok(prog);
        }
        if let ContractSpec::ScalarExpr { ref_graph, .. } = spec {
            return Ok(Program::scalar(ref_graph));
        }
        if let ContractSpec::Sort { n, .. } = spec {
            let rep = synthesize_sort_network(n, target_comparators_for_sort(n), 0x2026_0500);
            return Ok(Program::in_place_tuple(n as u8, rep.graph));
        }
    }
    Err("provide one of: 'nma_path', 'nma_hex', or 'preset'".into())
}

// =============================================================================
// MCP Tool Implementations
// =============================================================================

fn tool_hw_info() -> Result<String, String> {
    let caps = CpuCaps::detect();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let cuda_str = match CudaRuntime::try_init() {
        Ok(rt) => format!(
            "{} ({} SMs, {}, {} MiB VRAM)",
            rt.info.name,
            rt.info.sm_count,
            rt.info.sm_target(),
            rt.info.total_vram_mb
        ),
        Err(e) => format!("unavailable ({e})"),
    };
    let vk_str = match VulkanComputeRuntime::try_init() {
        Ok(vk) => format!("{} (Vulkan SPIR-V compute ready)", vk.device_name),
        Err(e) => format!("unavailable ({e})"),
    };
    let arch = std::env::consts::ARCH;
    let os = std::env::consts::OS;
    Ok(format!(
        "NOEMA v{MCP_SERVER_VERSION} Hardware Capabilities\n\
         - Host OS/Arch : {os}/{arch} ({threads} logical threads)\n\
         - x86-64 ISA   : AVX2={} FMA3={} BMI1={} BMI2={} POPCNT={} LZCNT={}\n\
         - NVIDIA CUDA  : {cuda_str}\n\
         - Khronos Vulkan: {vk_str}\n\
         - Compilers    : x86-64/AVX2 JIT+AOT, ARM64/AArch64 (ELF64+Mach-O), NVIDIA PTX (dp4a + Tensor Core cp.async + Epilogue Fusion + W4A8), Vulkan SPIR-V 1.0, WebAssembly 1.0 (.wasm), GGUF Q4_0/Q8_0 LLM",
        caps.avx2, caps.fma3, caps.bmi1, caps.bmi2, caps.popcnt, caps.lzcnt
    ))
}

fn tool_synth(args: &JsonValue) -> Result<String, String> {
    let spec = if let Some(text) = args.get("contract_text").and_then(|v| v.as_str()) {
        parse_contract_str(text)?
    } else if let Some(preset) = args.get("preset").and_then(|v| v.as_str()) {
        build_preset_contract(preset)?
    } else {
        return Err("provide 'contract_text' (NOEMA .nmac syntax) or 'preset'".into());
    };

    let max_ops = args.get("max_ops").and_then(|v| v.as_i64()).unwrap_or(5).clamp(1, 8) as usize;

    let (prog, proof_str, extra) = match &spec {
        ContractSpec::Sort { n, .. } => {
            let rep = synthesize_sort_network(*n, target_comparators_for_sort(*n), 0x2026_0500);
            let p = Program::in_place_tuple(*n as u8, rep.graph.clone());
            (
                p,
                format!("{}", rep.proof),
                format!("sort_n={n}, comparators={}, elapsed_ms={:.2}", rep.comparators.len(), rep.elapsed_ms),
            )
        }
        ContractSpec::ScalarExpr { name, .. } => {
            let contract = spec
                .to_verifier_contract()
                .ok_or("failed to build verifier contract")?;
            let rep = synthesize_scalar(&contract, None, max_ops, 40_000)
                .ok_or_else(|| format!("synthesis did not converge for '{name}' within max_ops={max_ops}"))?;
            let (opt_g, eg_stats) = superoptimize(&rep.graph, CostModel::default());
            let final_proof = contract.verify(&opt_g, false);
            let (chosen_g, chosen_p) = if !matches!(final_proof, ProofStatus::Failed { .. }) {
                (opt_g, final_proof)
            } else {
                (rep.graph, rep.proof)
            };
            (
                Program::scalar(chosen_g),
                format!("{chosen_p}"),
                format!(
                    "cegis_rounds={}, cands={}, egraph_iters={}, elapsed_ms={:.2}",
                    rep.cegis_rounds, rep.candidates_evaluated, eg_stats.iterations, rep.elapsed_ms
                ),
            )
        }
        other => {
            let prog = other
                .to_seed_program()
                .ok_or("unsupported contract kind for direct synthesis")?;
            (prog, "SEEDED (structural contract)".to_string(), "direct lowering".to_string())
        }
    };

    let bytes = encode_program(&prog);
    let hash = prog.root_hash().short_hex();
    let hex = hex_encode(&bytes);
    let mut saved_msg = String::new();
    if let Some(save_path) = args.get("save_path").and_then(|v| v.as_str()) {
        fs::write(Path::new(save_path), &bytes)
            .map_err(|e| format!("failed to write '{save_path}': {e}"))?;
        saved_msg = format!("\n- Saved To     : {save_path}");
    }

    Ok(format!(
        "NOEMA Synthesis Succeeded ({})\n\
         - Merkle Hash  : {hash}\n\
         - Proof Status : {proof_str}\n\
         - Graph Nodes  : {} (arity={})\n\
         - .nma Bytes   : {} bytes\n\
         - Details      : {extra}{saved_msg}\n\
         - .nma Hex     : {hex}",
        spec.name(),
        prog.graph.nodes.len(),
        prog.graph.arity,
        bytes.len()
    ))
}

fn tool_verify(args: &JsonValue) -> Result<String, String> {
    let prog = load_program_from_args(args)?;
    let hash = prog.root_hash().short_hex();
    let mut report = format!(
        "NOEMA Structural & Formal Verification\n\
         - Merkle Hash  : {hash}\n\
         - Program Kind : {:?}\n\
         - Nodes/Arity  : {} nodes, arity={}\n\
         - Structural   : VALID (acyclic SSA DAG, verified Merkle checksum)",
        prog.kind,
        prog.graph.nodes.len(),
        prog.graph.arity
    );

    if let Some(text) = args.get("contract_text").and_then(|v| v.as_str()) {
        let spec = parse_contract_str(text)?;
        if let Some(contract) = spec.to_verifier_contract() {
            let status = contract.verify(&prog.graph, false);
            report.push_str(&format!("\n- Contract     : {}\n- Formal Proof : {}", spec.name(), status));
        }
    } else if let Some(preset) = args.get("preset").and_then(|v| v.as_str()) {
        let spec = build_preset_contract(preset)?;
        if let Some(contract) = spec.to_verifier_contract() {
            let status = contract.verify(&prog.graph, false);
            report.push_str(&format!("\n- Contract     : {preset}\n- Formal Proof : {status}"));
        }
    }
    Ok(report)
}

fn tool_inspect(args: &JsonValue) -> Result<String, String> {
    let prog = load_program_from_args(args)?;
    let bytes = encode_program(&prog);
    let (opt_g, eg_stats) = superoptimize(&prog.graph, CostModel::default());
    let mut nodes_str = String::new();
    for (i, op) in prog.graph.nodes.iter().enumerate() {
        nodes_str.push_str(&format!("  v{i}: {op:?}\n"));
    }
    let x86_bytes = compile_program(&prog, false).map(|j| j.bytes.len()).unwrap_or(0);
    let arm_bytes = compile_program_arm64(&prog, false).map(|a| a.to_bytes().len()).unwrap_or(0);
    let wasm_bytes = compile_program_wasm(&prog, "noema_kernel").map(|w| w.len()).unwrap_or(0);
    Ok(format!(
        "NOEMA Binary Graph Inspection\n\
         - Merkle Hash  : {}\n\
         - Program Kind : {:?}\n\
         - Binary Size  : {} bytes\n\
         - Arity/Outputs: arity={}, outputs={:?}\n\
         - E-Graph Opt  : {} -> {} nodes ({} e-classes, {} iters)\n\
         - Native Sizes : x86-64={} B, ARM64={} B, Wasm={} B\n\
         - SSA DAG:\n{}",
        prog.root_hash().short_hex(),
        prog.kind,
        bytes.len(),
        prog.graph.arity,
        prog.graph.outputs,
        prog.graph.nodes.len(),
        opt_g.nodes.len(),
        eg_stats.total_eclasses,
        eg_stats.iterations,
        x86_bytes,
        arm_bytes,
        wasm_bytes,
        nodes_str.trim_end()
    ))
}

fn tool_compile_target(args: &JsonValue) -> Result<String, String> {
    let target = args
        .get("target")
        .and_then(|v| v.as_str())
        .ok_or("missing required 'target' (x86_64, arm64, arm64-elf, arm64-macho, ptx, ptx-tc-v2, ptx-w4a8, spirv, spirv-gemm, wasm)")?;
    let out_path = args.get("output_path").and_then(|v| v.as_str());

    match target {
        "ptx-tc-v2" => {
            let ptx = compile_gemm_i8_tc_v2_ptx("sm_89");
            if let Some(p) = out_path {
                fs::write(p, &ptx).map_err(|e| format!("write failed: {e}"))?;
            }
            return Ok(format!(
                "Compiled NOEMA Tensor Core V2 (cp.async 128x64x64 + fused ReLU) PTX ({} bytes).\nFirst 20 lines:\n{}",
                ptx.len(),
                ptx.lines().take(20).collect::<Vec<_>>().join("\n")
            ));
        }
        "ptx-w4a8" => {
            let ptx = compile_gemm_w4a8_tensorcore_ptx("sm_89");
            if let Some(p) = out_path {
                fs::write(p, &ptx).map_err(|e| format!("write failed: {e}"))?;
            }
            return Ok(format!(
                "Compiled NOEMA W4A8 (4-bit packed weight Tensor Core) PTX ({} bytes).\nFirst 20 lines:\n{}",
                ptx.len(),
                ptx.lines().take(20).collect::<Vec<_>>().join("\n")
            ));
        }
        _ => {}
    }

    let prog = load_program_from_args(args)?;
    let sym = args.get("symbol").and_then(|v| v.as_str()).unwrap_or("noema_kernel");

    match target {
        "x86_64" => {
            let jit = compile_program(&prog, false)?;
            let code = &jit.bytes;
            if let Some(p) = out_path {
                fs::write(p, code).map_err(|e| format!("write failed: {e}"))?;
            }
            Ok(format!(
                "Compiled NOEMA graph {} to bare-metal x86-64 machine code ({} bytes).\nHex: {}",
                prog.root_hash().short_hex(),
                code.len(),
                hex_encode(code)
            ))
        }
        "arm64" => {
            let asm = compile_program_arm64(&prog, false)?;
            let code = asm.to_bytes();
            if let Some(p) = out_path {
                fs::write(p, &code).map_err(|e| format!("write failed: {e}"))?;
            }
            Ok(format!(
                "Compiled NOEMA graph {} to bare-metal AArch64/ARM64 machine code ({} bytes, {} instructions).\nHex: {}",
                prog.root_hash().short_hex(),
                code.len(),
                asm.words.len(),
                hex_encode(&code)
            ))
        }
        "arm64-elf" => {
            let elf = emit_arm64_elf64_obj(sym, &prog)?;
            if let Some(p) = out_path {
                fs::write(p, &elf).map_err(|e| format!("write failed: {e}"))?;
            }
            Ok(format!(
                "Emitted ARM64 ELF64 relocatable object ({} bytes, symbol='{sym}').",
                elf.len()
            ))
        }
        "arm64-macho" => {
            let macho = emit_arm64_macho_obj(sym, &prog)?;
            if let Some(p) = out_path {
                fs::write(p, &macho).map_err(|e| format!("write failed: {e}"))?;
            }
            Ok(format!(
                "Emitted Apple Silicon Mach-O 64-bit ARM64 object ({} bytes, symbol='_{sym}').",
                macho.len()
            ))
        }
        "spirv-gemm" => {
            let words = compile_gemm_i8_spirv();
            let bytes = spirv_words_to_bytes(&words);
            if let Some(p) = out_path {
                fs::write(p, &bytes).map_err(|e| format!("write failed: {e}"))?;
            }
            Ok(format!(
                "Compiled NOEMA GemmI8 to universal Vulkan SPIR-V 1.0 ({} words / {} bytes, magic=0x{:08X}).",
                words.len(),
                bytes.len(),
                words[0]
            ))
        }
        "ptx" => {
            let ptx = match &prog.kind {
                ProgramKind::ArrayFold { .. } => compile_array_fold_ptx(&prog, "sm_89", 256)?,
                ProgramKind::ArrayMapF32 { .. } => compile_array_map_f32_ptx(&prog, "sm_89")?,
                ProgramKind::ByteScan { mode, .. } => compile_byte_scan_ptx(*mode, "sm_89", 256),
                ProgramKind::DotI8 { .. } => compile_dot_i8_ptx("sm_89", 256),
                _ => {
                    let wrapped = Program::array_fold(
                        0,
                        CombineOp::Add,
                        LoopSchedule::default(),
                        prog.graph.clone(),
                    );
                    compile_array_fold_ptx(&wrapped, "sm_89", 256)?
                }
            };
            if let Some(p) = out_path {
                fs::write(p, &ptx).map_err(|e| format!("write failed: {e}"))?;
            }
            Ok(format!(
                "Compiled NOEMA graph {} to NVIDIA PTX ({} bytes):\n{}",
                prog.root_hash().short_hex(),
                ptx.len(),
                ptx
            ))
        }
        "spirv" => {
            let words = match &prog.kind {
                ProgramKind::ArrayMapF32 { .. } => compile_array_map_f32_spirv(&prog)?,
                ProgramKind::ArrayFold { .. } => compile_array_fold_spirv(&prog)?,
                _ => {
                    let mut g = Graph::new(3);
                    let x = g.arg(0);
                    let a = g.arg(1);
                    let b = g.arg(2);
                    let y = g.add(Op::FFma(x, a, b));
                    g.set_output(y);
                    let spv_prog = Program::array_map_f32(LoopSchedule::default(), g);
                    compile_array_map_f32_spirv(&spv_prog)?
                }
            };
            let bytes = spirv_words_to_bytes(&words);
            if let Some(p) = out_path {
                fs::write(p, &bytes).map_err(|e| format!("write failed: {e}"))?;
            }
            Ok(format!(
                "Compiled NOEMA graph to Khronos Vulkan SPIR-V 1.0 binary ({} words / {} bytes, magic=0x{:08X}).",
                words.len(),
                bytes.len(),
                words[0]
            ))
        }
        "wasm" => {
            let wasm = compile_program_wasm(&prog, sym)?;
            if let Some(p) = out_path {
                fs::write(p, &wasm).map_err(|e| format!("write failed: {e}"))?;
            }
            Ok(format!(
                "Compiled NOEMA graph {} to WebAssembly 1.0 binary (.wasm, {} bytes, export='{sym}', magic=\\0asm).\nHex: {}",
                prog.root_hash().short_hex(),
                wasm.len(),
                hex_encode(&wasm)
            ))
        }
        other => Err(format!(
            "unsupported target '{other}'. Supported: x86_64, arm64, arm64-elf, arm64-macho, ptx, ptx-tc-v2, ptx-w4a8, spirv, spirv-gemm, wasm"
        )),
    }
}

fn tool_eval_nma(args: &JsonValue) -> Result<String, String> {
    let prog = load_program_from_args(args)?;
    let input_vals: Vec<i64> = match args.get("args") {
        Some(JsonValue::Array(items)) => items
            .iter()
            .map(|v| v.as_i64().ok_or_else(|| "all elements in 'args' must be integers".to_string()))
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err("'args' must be a JSON array of 64-bit integers".into()),
        None => vec![0i64; prog.graph.arity as usize],
    };
    if input_vals.len() < prog.graph.arity as usize {
        return Err(format!(
            "graph requires {} arguments, got {}",
            prog.graph.arity,
            input_vals.len()
        ));
    }
    let out = eval_scalar(&prog.graph, &input_vals);
    Ok(format!(
        "NOEMA Concrete Evaluation\n\
         - Merkle Hash : {}\n\
         - Inputs      : {:?}\n\
         - Output i64  : {} (0x{:016x})",
        prog.root_hash().short_hex(),
        &input_vals[..prog.graph.arity as usize],
        out,
        out as u64
    ))
}

fn tool_gpu_synth(args: &JsonValue) -> Result<String, String> {
    let spec = if let Some(text) = args.get("contract_text").and_then(|v| v.as_str()) {
        parse_contract_str(text)?
    } else if let Some(preset) = args.get("preset").and_then(|v| v.as_str()) {
        build_preset_contract(preset)?
    } else {
        return Err("provide 'contract_text' or 'preset'".into());
    };
    let contract = spec
        .to_verifier_contract()
        .ok_or("noema_gpu_synth requires a scalar boundary contract")?;
    let cands_per_gen = args.get("candidates_per_gen").and_then(|v| v.as_i64()).unwrap_or(262_144).clamp(1024, 2_097_152) as u32;
    let max_gens = args.get("max_generations").and_then(|v| v.as_i64()).unwrap_or(24).clamp(1, 200) as usize;

    if let Ok(rt) = CudaRuntime::try_init() {
        let rep = gpu_synthesize_contract(&rt, &contract, None, cands_per_gen, max_gens)?;
        if let Some(g) = rep.graph {
            let prog = Program::scalar(g);
            let bytes = encode_program(&prog);
            return Ok(format!(
                "NOEMA GPU-Parallel Synthesis Succeeded ({} on {})\n\
                 - Merkle Hash  : {}\n\
                 - Proof Status : {}\n\
                 - Throughput   : {:.2}B prefix programs/sec ({} evals in {:.2} ms, {} gens)\n\
                 - Graph Nodes  : {} ({} bytes .nma)\n\
                 - .nma Hex     : {}",
                spec.name(),
                rt.info.name,
                prog.root_hash().short_hex(),
                rep.proof.map(|p| format!("{p}")).unwrap_or_else(|| "UNPROVED".into()),
                rep.prefix_programs_per_sec / 1e9,
                rep.prefix_programs_evaluated,
                rep.total_ms,
                rep.generations,
                prog.graph.nodes.len(),
                bytes.len(),
                hex_encode(&bytes)
            ));
        }
        return Ok(format!(
            "NOEMA GPU-Parallel Synthesis finished ({} gens, {:.2}% best bit accuracy) without exact convergence.",
            rep.generations,
            rep.best_bit_accuracy * 100.0
        ));
    }

    // Graceful CPU CEGIS fallback when no CUDA GPU is attached
    let mut cpu_args = args.clone();
    if let JsonValue::Object(ref mut entries) = cpu_args {
        if !entries.iter().any(|(k, _)| k == "max_ops") {
            entries.push(("max_ops".into(), JsonValue::Int(5)));
        }
    }
    let res = tool_synth(&cpu_args)?;
    Ok(format!("[No NVIDIA CUDA GPU detected — fell back to CPU CEGIS + 64-bit SAT]\n{res}"))
}

fn tool_autotune() -> Result<String, String> {
    match run_gpu_autotuner(None) {
        Ok(plan) => {
            let mut out = String::from("NOEMA Autonomous GPU Auto-Tuner Results\n");
            for r in &plan {
                out.push_str(&format!(
                    "- {:<22} | winner={} ({:.1} TOPS) | dp4a={:.2}ms tc_v1={} tc_v2={} fused_nma={}\n",
                    r.shape_label,
                    r.winner,
                    r.winner_tops,
                    r.dp4a_ms,
                    r.tc_v1_ms.map(|v| format!("{v:.2}ms")).unwrap_or_else(|| "n/a".into()),
                    r.tc_v2_ms.map(|v| format!("{v:.2}ms")).unwrap_or_else(|| "n/a".into()),
                    r.fused_epilogue_ms.map(|v| format!("{v:.2}ms")).unwrap_or_else(|| "n/a".into()),
                ));
            }
            Ok(out.trim_end().to_string())
        }
        Err(e) => Ok(format!("NOEMA GPU Auto-Tuner skipped (no CUDA GPU available: {e})")),
    }
}

fn tool_score_rlvr(args: &JsonValue) -> Result<String, String> {
    let contract_text = args
        .get("contract_text")
        .and_then(|v| v.as_str())
        .ok_or("missing required 'contract_text' (.nmac contract)")?;
    let candidate = args
        .get("candidate_ir")
        .and_then(|v| v.as_str())
        .ok_or("missing required 'candidate_ir' (NOEMA Token IR or <nma>...</nma>)")?;
    let score = score_rlvr_candidate(contract_text, candidate, None);
    Ok(score.to_json().to_json_string())
}

fn tool_ai_synth(args: &JsonValue) -> Result<String, String> {
    let contract_text = args
        .get("contract_text")
        .and_then(|v| v.as_str())
        .ok_or("missing required 'contract_text' (.nmac contract or multi-contract bundle)")?;
    let model_path = match args.get("model_path").and_then(|v| v.as_str()) {
        Some(p) => p.to_string(),
        None => MerkleCache::open_default()
            .find_cached_model()
            .ok_or("missing 'model_path' and no cached model found (run `noema pull-model`)")?
            .display()
            .to_string(),
    };
    let max_retries = args
        .get("max_retries")
        .and_then(|v| v.as_i64())
        .unwrap_or(4)
        .clamp(1, 6) as usize;
    let out_module = args.get("out_module").and_then(|v| v.as_str());
    let out_build = args.get("out_build").and_then(|v| v.as_str());
    let out_wasm_bundle = args.get("out_wasm_bundle").and_then(|v| v.as_str());
    let run_gpu = args.get("run_gpu").and_then(|v| v.as_bool()).unwrap_or(false);

    let reports = neural_synthesize_bundle(Path::new(&model_path), contract_text, max_retries, false)?;
    let mut module = NoemaModule::new();
    let mut aot_kernels: Vec<ExportedKernel> = Vec::new();
    let mut out = format!(
        "NOEMA Universal Self-Hosting Neural-Symbolic Synthesis Succeeded ({} kernel(s) on {})\n",
        reports.len(),
        reports[0].device_label
    );

    for rep in &reports {
        let bytes = encode_program(&rep.program);
        let root = module.insert(Some(&rep.contract_name), rep.program.clone())?;
        if out_build.is_some() {
            aot_kernels.push(ExportedKernel::from_program(format!("noema_{}", rep.contract_name), &rep.program)?);
        }
        out.push_str(&format!(
            "- `{}` ({:?}) | Proof={} (attempts={}/{max_retries}) | Merkle={} | {:.1} ms ({} toks @ {:.1} tok/s)\n  IR: {}\n  Sizes: x86-64={} B, ARM64={} B, Wasm={} B, PTX={} B, SPIR-V={} B\n  .nma Hex: {}\n",
            rep.contract_name,
            rep.program.kind,
            rep.proof_label,
            rep.attempts_used,
            root.short_hex(),
            rep.synth_ms,
            rep.total_tokens_generated,
            rep.decode_tok_per_sec,
            rep.raw_ir,
            rep.x86_bytes,
            rep.arm64_bytes,
            rep.wasm_bytes,
            rep.ptx_bytes,
            rep.spirv_bytes,
            hex_encode(&bytes)
        ));
        if run_gpu
            && matches!(
                rep.program.kind,
                ProgramKind::ArrayFold { .. } | ProgramKind::ArrayMapF32 { .. }
            )
        {
            if let Ok(g) = benchmark_synthesized_gpu_kernel(&rep.program) {
                if let Some(dev) = g.cuda_device {
                    out.push_str(&format!(
                        "  CUDA PTX Live: {} | {} elems in {:.3} ms ({:.1} GB/s VRAM, exact={})\n",
                        dev, g.cuda_elems, g.cuda_ms, g.cuda_gb_per_sec, g.cuda_exact
                    ));
                }
                if let Some(vdev) = g.vulkan_device {
                    out.push_str(&format!(
                        "  Vulkan Live  : {} | {} elems in {:.2} ms (exact={})\n",
                        vdev, g.vulkan_elems, g.vulkan_ms, g.vulkan_exact
                    ));
                }
            }
        }
    }

    if let Some(wb) = out_wasm_bundle {
        let entries: Vec<(&str, &Program)> = reports.iter().map(|r| (r.contract_name.as_str(), &r.program)).collect();
        let wasm = compile_bundle_wasm(&entries)?;
        if let Some(parent) = Path::new(wb).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        fs::write(wb, &wasm).map_err(|e| format!("failed writing '{wb}': {e}"))?;
        out.push_str(&format!("Wasm Multi-Export Bundle: `{wb}` ({} bytes, {} exports)\n", wasm.len(), entries.len()));
    }

    if let Some(mp) = out_module {
        let mb = module.encode_bundle();
        if let Some(parent) = Path::new(mp).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        fs::write(mp, &mb).map_err(|e| format!("failed writing '{mp}': {e}"))?;
        out.push_str(&format!("Merkle Module (.nmam): `{mp}` ({} bytes, {} exports)\n", mb.len(), module.exports.len()));
    }

    if let Some(bp) = out_build {
        let p = Path::new(bp);
        let dir = p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        let base = p.file_name().and_then(|s| s.to_str()).unwrap_or("noema_ai_lib");
        let aot = write_aot_bundle(dir, base, &aot_kernels)?;
        out.push_str(&format!(
            "Native AOT Bundle: DLL=`{}` ({} B), ELF64=`{}`, Header=`{}`, Python=`{}`\n",
            aot.dll_path, aot.dll_bytes, aot.elf_path, aot.header_path, aot.py_path
        ));
    }

    Ok(out.trim_end().to_string())
}

fn tool_definitions() -> JsonValue {
    let str_prop = |desc: &str| {
        JsonValue::obj(vec![
            ("type", JsonValue::Str("string".into())),
            ("description", JsonValue::Str(desc.into())),
        ])
    };
    let int_prop = |desc: &str| {
        JsonValue::obj(vec![
            ("type", JsonValue::Str("integer".into())),
            ("description", JsonValue::Str(desc.into())),
        ])
    };

    JsonValue::Array(vec![
        JsonValue::obj(vec![
            ("name", JsonValue::Str("noema_hw_info".into())),
            (
                "description",
                JsonValue::Str(
                    "Inspect host CPU ISA extensions (AVX2/FMA3/BMI2), NVIDIA CUDA GPU, and Khronos Vulkan SPIR-V capabilities."
                        .into(),
                ),
            ),
            (
                "inputSchema",
                JsonValue::obj(vec![
                    ("type", JsonValue::Str("object".into())),
                    ("properties", JsonValue::obj(vec![])),
                ]),
            ),
        ]),
        JsonValue::obj(vec![
            ("name", JsonValue::Str("noema_synth".into())),
            (
                "description",
                JsonValue::Str(
                    "Autonomously synthesize a NOEMA .nma Merkle DAG from a Boundary Contract (.nmac syntax or preset), prove it across all 2^(64*k) inputs with the 64-bit CDCL SAT prover, and E-Graph superoptimize it."
                        .into(),
                ),
            ),
            (
                "inputSchema",
                JsonValue::obj(vec![
                    ("type", JsonValue::Str("object".into())),
                    (
                        "properties",
                        JsonValue::obj(vec![
                            ("contract_text", str_prop("Inline .nmac boundary contract, e.g. 'contract masked_blend(a, b, m) = (a & ~m) | (b & m)'")),
                            ("preset", str_prop("Built-in preset: clear_lsb, bit_parity, is_pow2, masked_blend, avg_u64, clamp, abs_diff, sort4, sort5")),
                            ("max_ops", int_prop("Maximum synthesis depth (1..8, default 5)")),
                            ("save_path", str_prop("Optional output path to save synthesized .nma binary")),
                        ]),
                    ),
                ]),
            ),
        ]),
        JsonValue::obj(vec![
            ("name", JsonValue::Str("noema_verify".into())),
            (
                "description",
                JsonValue::Str(
                    "Decode and verify a NOEMA .nma binary graph (structural DAG validity, Merkle hash, and optional formal 64-bit CDCL SAT proof against a contract)."
                        .into(),
                ),
            ),
            (
                "inputSchema",
                JsonValue::obj(vec![
                    ("type", JsonValue::Str("object".into())),
                    (
                        "properties",
                        JsonValue::obj(vec![
                            ("nma_path", str_prop("Path to .nma binary file")),
                            ("nma_hex", str_prop("Hex-encoded .nma binary bytes")),
                            ("contract_text", str_prop("Optional .nmac contract to SAT-prove equivalence against")),
                            ("preset", str_prop("Optional preset name to SAT-prove against")),
                        ]),
                    ),
                ]),
            ),
        ]),
        JsonValue::obj(vec![
            ("name", JsonValue::Str("noema_inspect".into())),
            (
                "description",
                JsonValue::Str(
                    "Disassemble a NOEMA .nma graph into its SSA DAG, Merkle hash, E-Graph optimization preview, and x86-64/ARM64 native code sizes."
                        .into(),
                ),
            ),
            (
                "inputSchema",
                JsonValue::obj(vec![
                    ("type", JsonValue::Str("object".into())),
                    (
                        "properties",
                        JsonValue::obj(vec![
                            ("nma_path", str_prop("Path to .nma binary file")),
                            ("nma_hex", str_prop("Hex-encoded .nma binary bytes")),
                            ("preset", str_prop("Built-in preset name")),
                        ]),
                    ),
                ]),
            ),
        ]),
        JsonValue::obj(vec![
            ("name", JsonValue::Str("noema_compile_target".into())),
            (
                "description",
                JsonValue::Str(
                    "Compile a NOEMA .nma graph (or preset) to native bare-metal code: x86_64, arm64, arm64-elf, arm64-macho, ptx, ptx-tc-v2, ptx-w4a8, spirv, spirv-gemm, or wasm (WebAssembly 1.0)."
                        .into(),
                ),
            ),
            (
                "inputSchema",
                JsonValue::obj(vec![
                    ("type", JsonValue::Str("object".into())),
                    (
                        "properties",
                        JsonValue::obj(vec![
                            ("target", str_prop("Target backend: x86_64, arm64, arm64-elf, arm64-macho, ptx, ptx-tc-v2, ptx-w4a8, spirv, spirv-gemm, wasm")),
                            ("nma_path", str_prop("Path to .nma binary file")),
                            ("nma_hex", str_prop("Hex-encoded .nma binary bytes")),
                            ("preset", str_prop("Built-in preset name")),
                            ("symbol", str_prop("Optional exported symbol name (default: noema_kernel)")),
                            ("output_path", str_prop("Optional path to write compiled artifact")),
                        ]),
                    ),
                    ("required", JsonValue::Array(vec![JsonValue::Str("target".into())])),
                ]),
            ),
        ]),
        JsonValue::obj(vec![
            ("name", JsonValue::Str("noema_eval_nma".into())),
            (
                "description",
                JsonValue::Str(
                    "Evaluate a NOEMA .nma binary graph (or preset) on concrete 64-bit integer arguments and return exact output."
                        .into(),
                ),
            ),
            (
                "inputSchema",
                JsonValue::obj(vec![
                    ("type", JsonValue::Str("object".into())),
                    (
                        "properties",
                        JsonValue::obj(vec![
                            ("nma_path", str_prop("Path to .nma binary file")),
                            ("nma_hex", str_prop("Hex-encoded .nma binary bytes")),
                            ("preset", str_prop("Built-in preset name")),
                            (
                                "args",
                                JsonValue::obj(vec![
                                    ("type", JsonValue::Str("array".into())),
                                    ("items", JsonValue::obj(vec![("type", JsonValue::Str("integer".into()))])),
                                    ("description", JsonValue::Str("Array of 64-bit integer inputs".into())),
                                ]),
                            ),
                        ]),
                    ),
                ]),
            ),
        ]),
        JsonValue::obj(vec![
            ("name", JsonValue::Str("noema_gpu_synth".into())),
            (
                "description",
                JsonValue::Str(
                    "Synthesize a NOEMA .nma graph using GPU-parallel PTX evolutionary search on NVIDIA CUDA GPUs (with automatic CPU CEGIS fallback) and prove equivalence via 64-bit CDCL SAT."
                        .into(),
                ),
            ),
            (
                "inputSchema",
                JsonValue::obj(vec![
                    ("type", JsonValue::Str("object".into())),
                    (
                        "properties",
                        JsonValue::obj(vec![
                            ("contract_text", str_prop("Inline .nmac boundary contract")),
                            ("preset", str_prop("Built-in preset: clear_lsb, bit_parity, masked_blend, avg_u64, clamp")),
                            ("candidates_per_gen", int_prop("GPU threads per generation (default 262144)")),
                            ("max_generations", int_prop("Maximum evolutionary generations (default 24)")),
                        ]),
                    ),
                ]),
            ),
        ]),
        JsonValue::obj(vec![
            ("name", JsonValue::Str("noema_autotune".into())),
            (
                "description",
                JsonValue::Str(
                    "Run the autonomous hardware GPU Auto-Tuner across dp4a, Tensor Core v1/v2, W4A8, and fused .nma epilogue kernels, reporting TOPS and optimal dispatch plan."
                        .into(),
                ),
            ),
            (
                "inputSchema",
                JsonValue::obj(vec![
                    ("type", JsonValue::Str("object".into())),
                    ("properties", JsonValue::obj(vec![])),
                ]),
            ),
        ]),
        JsonValue::obj(vec![
            ("name", JsonValue::Str("noema_score_rlvr".into())),
            (
                "description",
                JsonValue::Str(
                    "Score an AI-generated NOEMA Token IR (<nma>...</nma>) candidate against a .nmac Boundary Contract using 64-bit CDCL SAT equivalence, exact counterexample extraction, and bare-metal code-size rewards (RLVR / GRPO)."
                        .into(),
                ),
            ),
            (
                "inputSchema",
                JsonValue::obj(vec![
                    ("type", JsonValue::Str("object".into())),
                    (
                        "properties",
                        JsonValue::obj(vec![
                            ("contract_text", str_prop("Boundary contract (.nmac syntax)")),
                            ("candidate_ir", str_prop("Candidate NOEMA Token IR (e.g. '<nma>a3; v0; v1; v2; xor 1 0; andn 2 3; xor 1 4</nma>')")),
                        ]),
                    ),
                    (
                        "required",
                        JsonValue::Array(vec![
                            JsonValue::Str("contract_text".into()),
                            JsonValue::Str("candidate_ir".into()),
                        ]),
                    ),
                ]),
            ),
        ]),
        JsonValue::obj(vec![
            ("name", JsonValue::Str("noema_ai_synth".into())),
            (
                "description",
                JsonValue::Str(
                    "Self-hosting neural-symbolic synthesis: run a local NOEMA-trained Qwen GGUF model natively on GPU PTX/CPU to synthesize a .nma graph from a .nmac contract, prove equivalence via 64-bit CDCL SAT with automatic KV-cached counterexample repair, and E-Graph superoptimize."
                        .into(),
                ),
            ),
            (
                "inputSchema",
                JsonValue::obj(vec![
                    ("type", JsonValue::Str("object".into())),
                    (
                        "properties",
                        JsonValue::obj(vec![
                            ("contract_text", str_prop("Boundary contract (.nmac syntax, single or multi-contract bundle; supports scalar, array_fold, array_filter, array_map_f32, pipeline_i64)")),
                            ("model_path", str_prop("Optional path to NOEMA-trained Qwen .gguf file (defaults to cached `noema pull-model` path)")),
                            ("max_retries", int_prop("Max SAT/F32 counterexample self-repair & Best-of-N turns (1..6, default 4)")),
                            ("out_module", str_prop("Optional output path to emit a Merkle-linked .nmam module")),
                            ("out_build", str_prop("Optional output path prefix to emit a zero-linker native AOT bundle (.dll/.obj/.o/.h/.py)")),
                            ("out_wasm_bundle", str_prop("Optional output path to emit ONE multi-function WebAssembly 1.0 .wasm module exporting all kernels")),
                            ("run_gpu", JsonValue::obj(vec![("type", JsonValue::Str("boolean".into())), ("description", JsonValue::Str("Execute synthesized vector kernels LIVE on attached NVIDIA CUDA PTX and Vulkan SPIR-V GPUs to measure bandwidth & parity".into()))])),
                        ]),
                    ),
                    (
                        "required",
                        JsonValue::Array(vec![JsonValue::Str("contract_text".into())]),
                    ),
                ]),
            ),
        ]),
    ])
}

fn jsonrpc_ok(id: JsonValue, result: JsonValue) -> String {
    JsonValue::obj(vec![
        ("jsonrpc", JsonValue::Str("2.0".into())),
        ("id", id),
        ("result", result),
    ])
    .to_json_string()
}

fn jsonrpc_err(id: JsonValue, code: i64, msg: &str) -> String {
    JsonValue::obj(vec![
        ("jsonrpc", JsonValue::Str("2.0".into())),
        ("id", id),
        (
            "error",
            JsonValue::obj(vec![
                ("code", JsonValue::Int(code)),
                ("message", JsonValue::Str(msg.into())),
            ]),
        ),
    ])
    .to_json_string()
}

/// Process a single newline-delimited JSON-RPC 2.0 MCP message.
/// Returns `None` for notifications (no `id`) or empty lines, or `Some(json_response)`.
pub fn handle_jsonrpc_line(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let req = match parse_json(trimmed) {
        Ok(v) => v,
        Err(e) => return Some(jsonrpc_err(JsonValue::Null, -32700, &format!("Parse error: {e}"))),
    };
    let id = req.get("id").cloned();
    let method = match req.get("method").and_then(|v| v.as_str()) {
        Some(m) => m,
        None => {
            return id.map(|i| jsonrpc_err(i, -32600, "Invalid Request: missing 'method'"));
        }
    };

    // Notifications (no id) must not emit a response per JSON-RPC 2.0 / MCP spec
    let Some(id) = id else {
        return None;
    };

    match method {
        "initialize" => Some(jsonrpc_ok(
            id,
            JsonValue::obj(vec![
                ("protocolVersion", JsonValue::Str(MCP_PROTOCOL_VERSION.into())),
                ("capabilities", JsonValue::obj(vec![("tools", JsonValue::obj(vec![]))])),
                (
                    "serverInfo",
                    JsonValue::obj(vec![
                        ("name", JsonValue::Str("noema".into())),
                        ("version", JsonValue::Str(MCP_SERVER_VERSION.into())),
                    ]),
                ),
            ]),
        )),
        "ping" => Some(jsonrpc_ok(id, JsonValue::obj(vec![]))),
        "tools/list" => Some(jsonrpc_ok(id, JsonValue::obj(vec![("tools", tool_definitions())]))),
        "tools/call" => {
            let params = req.get("params").cloned().unwrap_or(JsonValue::obj(vec![]));
            let name = match params.get("name").and_then(|v| v.as_str()) {
                Some(n) => n,
                None => return Some(jsonrpc_err(id, -32602, "Invalid params: missing tool 'name'")),
            };
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| JsonValue::obj(vec![]));
            let outcome = match name {
                "noema_hw_info" => tool_hw_info(),
                "noema_synth" => tool_synth(&args),
                "noema_verify" => tool_verify(&args),
                "noema_inspect" => tool_inspect(&args),
                "noema_compile_target" => tool_compile_target(&args),
                "noema_eval_nma" => tool_eval_nma(&args),
                "noema_gpu_synth" => tool_gpu_synth(&args),
                "noema_autotune" => tool_autotune(),
                "noema_score_rlvr" => tool_score_rlvr(&args),
                "noema_ai_synth" => tool_ai_synth(&args),
                other => return Some(jsonrpc_err(id, -32602, &format!("Unknown tool '{other}'"))),
            };
            let (text, is_err) = match outcome {
                Ok(t) => (t, false),
                Err(e) => (format!("Error: {e}"), true),
            };
            Some(jsonrpc_ok(
                id,
                JsonValue::obj(vec![
                    (
                        "content",
                        JsonValue::Array(vec![JsonValue::obj(vec![
                            ("type", JsonValue::Str("text".into())),
                            ("text", JsonValue::Str(text)),
                        ])]),
                    ),
                    ("isError", JsonValue::Bool(is_err)),
                ]),
            ))
        }
        other => Some(jsonrpc_err(id, -32601, &format!("Method not found: '{other}'"))),
    }
}

/// Run the blocking MCP JSON-RPC 2.0 server loop over stdin/stdout (`noema mcp`).
pub fn run_mcp_stdio_server() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    eprintln!(
        "[noema-mcp] NOEMA v{MCP_SERVER_VERSION} MCP server listening on stdio (protocol {MCP_PROTOCOL_VERSION})"
    );
    for line_res in stdin.lock().lines() {
        let line = line_res?;
        if let Some(resp) = handle_jsonrpc_line(&line) {
            writeln!(out, "{resp}")?;
            out.flush()?;
        }
    }
    Ok(())
}
