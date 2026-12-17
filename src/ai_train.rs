//! AI-Native Training, Verified Dataset Synthesis & RLVR/GRPO Reward Engine (`src/ai_train.rs`).
//!
//! Turns NOEMA into a complete zero-dependency training & formal-verification factory for LLMs
//! (such as `Qwen4-35B-A3B` or local `Qwen2.5-Coder-3B/7B`):
//! 1. **`NoemaTokenIR`**: Ultra-compact, lossless, 1-token-per-op SSA graph representation
//!    bijective with `.nma` binary Merkle DAGs (4x–8x denser than C/Rust/CUDA).
//! 2. **`noema dataset-gen`**: Procedurally generates thousands of Merkle-deduplicated,
//!    E-Graph superoptimized, 64-bit CDCL SAT-proved `(Contract -> Optimal NOEMA IR)` examples
//!    plus **multi-turn SAT counterexample self-debugging trajectories** in ChatML JSONL format.
//! 3. **`noema score-batch`**: High-throughput streaming JSONL RLVR/GRPO reward scorer combining
//!    DAG syntax validation, continuous fuzz accuracy, unhackable 64-bit CDCL SAT equivalence
//!    & signed-overflow proofs, exact failing counterexamples, and native code-size rewards.

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use crate::arm64::compile_program_arm64;
use crate::codec::decode_program;
use crate::contract_dsl::{ContractSpec, parse_contract_str};
use crate::egraph::{CostModel, superoptimize};
use crate::eval::eval_scalar;
use crate::ir::{Graph, Hash128, NodeId, Op, Program};
use crate::mcp::{JsonValue, parse_json};
use crate::sat::{EquivalenceProof, OverflowProof, prove_graphs_equivalent, prove_no_signed_overflow};
use crate::verifier::{ADVERSARIAL_VALUES, Rng64};
use crate::wasm::compile_program_wasm;
use crate::x86_64::compile_program;

pub const NOEMA_SYSTEM_PROMPT: &str = "You are a NOEMA bare-metal binary graph compiler. Given a Boundary Contract (.nmac), emit ONLY the minimal, branchless, formally equivalent NOEMA Token IR inside <nma>...</nma> tags. Format: `a<arity>; <op0>; <op1>; ...` where nodes are 0-indexed SSA slots (`v0..vN` args, `c <i64>` consts, `add/sub/mul/mulhiu/udiv/urem/and/or/xor/andn/shl/shru/shrs/rol/ror/eq/ne/lts/les/ltu/leu/mins/maxs/minu/maxu/neg/not/abs/popcnt/clz/ctz/bswap/blsr/blsi/blsmsk/sel`). Output defaults to the last node.";

// =============================================================================
// 1. Bidirectional Lossless `NoemaTokenIR` <-> `Graph`
// =============================================================================

/// Serialize any NOEMA `Graph` into ultra-compact, unambiguous `NoemaTokenIR`.
/// Example: `a3; v0; v1; v2; xor 1 0; andn 2 3; xor 1 4`
pub fn graph_to_token_ir(g: &Graph) -> String {
    let g = g.compact();
    let mut parts: Vec<String> = Vec::with_capacity(g.nodes.len() + 2);
    parts.push(format!("a{}", g.arity));
    for op in &g.nodes {
        let s = match op {
            Op::Arg(k) => format!("v{k}"),
            Op::Const(v) => format!("c {v}"),
            Op::FConst(bits) => format!("fc {}", f32::from_bits(*bits)),
            Op::Neg(a) => format!("neg {a}"),
            Op::Not(a) => format!("not {a}"),
            Op::Abs(a) => format!("abs {a}"),
            Op::PopCnt(a) => format!("popcnt {a}"),
            Op::Clz(a) => format!("clz {a}"),
            Op::Ctz(a) => format!("ctz {a}"),
            Op::Bswap(a) => format!("bswap {a}"),
            Op::Blsr(a) => format!("blsr {a}"),
            Op::Blsi(a) => format!("blsi {a}"),
            Op::Blsmsk(a) => format!("blsmsk {a}"),
            Op::Add(a, b) => format!("add {a} {b}"),
            Op::Sub(a, b) => format!("sub {a} {b}"),
            Op::Mul(a, b) => format!("mul {a} {b}"),
            Op::MulHiU(a, b) => format!("mulhiu {a} {b}"),
            Op::UDiv(a, b) => format!("udiv {a} {b}"),
            Op::URem(a, b) => format!("urem {a} {b}"),
            Op::And(a, b) => format!("and {a} {b}"),
            Op::Or(a, b) => format!("or {a} {b}"),
            Op::Xor(a, b) => format!("xor {a} {b}"),
            Op::AndNot(a, b) => format!("andn {a} {b}"),
            Op::Shl(a, b) => format!("shl {a} {b}"),
            Op::ShrU(a, b) => format!("shru {a} {b}"),
            Op::ShrS(a, b) => format!("shrs {a} {b}"),
            Op::Rol(a, b) => format!("rol {a} {b}"),
            Op::Ror(a, b) => format!("ror {a} {b}"),
            Op::Eq(a, b) => format!("eq {a} {b}"),
            Op::Ne(a, b) => format!("ne {a} {b}"),
            Op::LtS(a, b) => format!("lts {a} {b}"),
            Op::LeS(a, b) => format!("les {a} {b}"),
            Op::LtU(a, b) => format!("ltu {a} {b}"),
            Op::LeU(a, b) => format!("leu {a} {b}"),
            Op::MinS(a, b) => format!("mins {a} {b}"),
            Op::MaxS(a, b) => format!("maxs {a} {b}"),
            Op::MinU(a, b) => format!("minu {a} {b}"),
            Op::MaxU(a, b) => format!("maxu {a} {b}"),
            Op::Select(c, t, e) => format!("sel {c} {t} {e}"),
            Op::FAbs(a) => format!("fabs {a}"),
            Op::FNeg(a) => format!("fneg {a}"),
            Op::FSqrt(a) => format!("fsqrt {a}"),
            Op::FAdd(a, b) => format!("fadd {a} {b}"),
            Op::FSub(a, b) => format!("fsub {a} {b}"),
            Op::FMul(a, b) => format!("fmul {a} {b}"),
            Op::FDiv(a, b) => format!("fdiv {a} {b}"),
            Op::FMin(a, b) => format!("fmin {a} {b}"),
            Op::FMax(a, b) => format!("fmax {a} {b}"),
            Op::FFma(a, b, c) => format!("ffma {a} {b} {c}"),
            Op::Macro { id, args } => {
                let a_str: Vec<String> = args.iter().map(|x| x.to_string()).collect();
                format!("m{id} {}", a_str.join(" "))
            }
        };
        parts.push(s);
    }
    let last = g.nodes.len().saturating_sub(1) as NodeId;
    if g.outputs.len() != 1 || g.outputs[0] != last {
        let outs: Vec<String> = g.outputs.iter().map(|o| o.to_string()).collect();
        parts.push(format!("out {}", outs.join(" ")));
    }
    parts.join("; ")
}

fn extract_nma_block(raw: &str) -> &str {
    if let Some(s) = raw.find("<nma>") {
        let rest = &raw[s + 5..];
        if let Some(e) = rest.find("</nma>") {
            return rest[..e].trim();
        }
        return rest.trim();
    }
    if let Some(s) = raw.find("```noema") {
        let rest = &raw[s + 8..];
        if let Some(e) = rest.find("```") {
            return rest[..e].trim();
        }
    }
    if let Some(s) = raw.find("```") {
        let rest = &raw[s + 3..];
        if let Some(e) = rest.find("```") {
            return rest[..e].trim();
        }
    }
    raw.trim()
}

fn parse_i64_tok(s: &str) -> Result<i64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
            .map(|u| u as i64)
            .map_err(|_| format!("invalid hex literal '{s}'"))
    } else if let Some(hex) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        u64::from_str_radix(hex, 16)
            .map(|u| (u as i64).wrapping_neg())
            .map_err(|_| format!("invalid hex literal '{s}'"))
    } else {
        s.parse::<i64>().map_err(|_| format!("invalid i64 literal '{s}'"))
    }
}

fn hex_decode_nma(hex: &str) -> Result<Vec<u8>, String> {
    let clean: String = hex.chars().filter(|c| !c.is_whitespace()).collect();
    if clean.len() % 2 != 0 {
        return Err("odd hex length".into());
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    for i in (0..clean.len()).step_by(2) {
        let b = u8::from_str_radix(&clean[i..i + 2], 16)
            .map_err(|_| format!("invalid hex at {i}"))?;
        out.push(b);
    }
    Ok(out)
}

/// Strictly parse `NoemaTokenIR` (or `hex:...` binary `.nma`) into a validated NOEMA `Graph`.
pub fn parse_token_ir(raw: &str) -> Result<Graph, String> {
    let block = extract_nma_block(raw);
    if let Some(hex) = block.strip_prefix("hex:") {
        let bytes = hex_decode_nma(hex)?;
        let prog = decode_program(&bytes)?;
        return Ok(prog.graph);
    }

    let stmts: Vec<&str> = block
        .split(|c| c == ';' || c == '\n')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty() && !s.starts_with('#') && !s.starts_with("//"))
        .collect();
    if stmts.is_empty() {
        return Err("empty NOEMA Token IR".into());
    }

    let header = stmts[0];
    let arity: u8 = header
        .strip_prefix('a')
        .ok_or_else(|| format!("expected arity header 'a<N>', got '{header}'"))?
        .trim()
        .parse()
        .map_err(|_| format!("invalid arity in '{header}'"))?;
    if arity == 0 || arity > 16 {
        return Err(format!("arity {arity} out of valid range 1..=16"));
    }

    let mut g = Graph::new(arity);
    // Keep exact slot -> NodeId map because Graph::add deduplicates via hash-consing!
    let mut slot_map: Vec<NodeId> = Vec::with_capacity(stmts.len());
    let mut explicit_outs: Option<Vec<NodeId>> = None;

    for stmt in &stmts[1..] {
        // Optional `nK=` prefix tolerated for LLM robustness
        let body = if let Some(eq) = stmt.find('=') {
            stmt[eq + 1..].trim()
        } else {
            stmt
        };
        let toks: Vec<&str> = body.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        let op_name = toks[0];
        if op_name == "out" {
            if toks.len() < 2 {
                return Err("`out` requires at least 1 slot index".into());
            }
            let mut outs = Vec::with_capacity(toks.len() - 1);
            for t in &toks[1..] {
                let idx: usize = t.parse().map_err(|_| format!("invalid out index '{t}'"))?;
                let nid = *slot_map
                    .get(idx)
                    .ok_or_else(|| format!("out index {idx} >= {}", slot_map.len()))?;
                outs.push(nid);
            }
            explicit_outs = Some(outs);
            continue;
        }

        let get_slot = |tok_i: usize| -> Result<NodeId, String> {
            let t = toks
                .get(tok_i)
                .ok_or_else(|| format!("op '{op_name}' missing operand {tok_i}"))?;
            let clean = t.strip_prefix('n').unwrap_or(t);
            let idx: usize = clean
                .parse()
                .map_err(|_| format!("invalid slot index '{t}' in '{stmt}'"))?;
            slot_map
                .get(idx)
                .copied()
                .ok_or_else(|| format!("slot {idx} out of bounds (cur len {}) in '{stmt}'", slot_map.len()))
        };

        let nid = if let Some(arg_s) = op_name.strip_prefix('v') {
            let k: u8 = arg_s.parse().map_err(|_| format!("invalid arg '{op_name}'"))?;
            if k >= arity {
                return Err(format!("arg v{k} >= arity {arity}"));
            }
            g.arg(k)
        } else {
            match op_name {
                "c" => {
                    let v = parse_i64_tok(toks.get(1).ok_or("`c` missing literal")?)?;
                    g.c(v)
                }
                "fc" => {
                    let v: f32 = toks
                        .get(1)
                        .ok_or("`fc` missing float literal")?
                        .parse()
                        .map_err(|_| "invalid f32 literal".to_string())?;
                    g.fc(v)
                }
                "neg" => { let a = get_slot(1)?; g.add(Op::Neg(a)) }
                "not" => { let a = get_slot(1)?; g.add(Op::Not(a)) }
                "abs" => { let a = get_slot(1)?; g.add(Op::Abs(a)) }
                "popcnt" => { let a = get_slot(1)?; g.add(Op::PopCnt(a)) }
                "clz" => { let a = get_slot(1)?; g.add(Op::Clz(a)) }
                "ctz" => { let a = get_slot(1)?; g.add(Op::Ctz(a)) }
                "bswap" => { let a = get_slot(1)?; g.add(Op::Bswap(a)) }
                "blsr" => { let a = get_slot(1)?; g.add(Op::Blsr(a)) }
                "blsi" => { let a = get_slot(1)?; g.add(Op::Blsi(a)) }
                "blsmsk" => { let a = get_slot(1)?; g.add(Op::Blsmsk(a)) }
                "add" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::Add(a, b)) }
                "sub" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::Sub(a, b)) }
                "mul" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::Mul(a, b)) }
                "mulhiu" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::MulHiU(a, b)) }
                "udiv" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::UDiv(a, b)) }
                "urem" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::URem(a, b)) }
                "and" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::And(a, b)) }
                "or" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::Or(a, b)) }
                "xor" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::Xor(a, b)) }
                "andn" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::AndNot(a, b)) }
                "shl" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::Shl(a, b)) }
                "shru" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::ShrU(a, b)) }
                "shrs" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::ShrS(a, b)) }
                "rol" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::Rol(a, b)) }
                "ror" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::Ror(a, b)) }
                "eq" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::Eq(a, b)) }
                "ne" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::Ne(a, b)) }
                "lts" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::LtS(a, b)) }
                "les" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::LeS(a, b)) }
                "ltu" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::LtU(a, b)) }
                "leu" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::LeU(a, b)) }
                "mins" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::MinS(a, b)) }
                "maxs" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::MaxS(a, b)) }
                "minu" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::MinU(a, b)) }
                "maxu" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::MaxU(a, b)) }
                "sel" => {
                    let (c, t, e) = (get_slot(1)?, get_slot(2)?, get_slot(3)?);
                    g.add(Op::Select(c, t, e))
                }
                "fabs" => { let a = get_slot(1)?; g.add(Op::FAbs(a)) }
                "fneg" => { let a = get_slot(1)?; g.add(Op::FNeg(a)) }
                "fsqrt" => { let a = get_slot(1)?; g.add(Op::FSqrt(a)) }
                "fadd" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::FAdd(a, b)) }
                "fsub" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::FSub(a, b)) }
                "fmul" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::FMul(a, b)) }
                "fdiv" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::FDiv(a, b)) }
                "fmin" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::FMin(a, b)) }
                "fmax" => { let (a, b) = (get_slot(1)?, get_slot(2)?); g.add(Op::FMax(a, b)) }
                "ffma" => {
                    let (a, b, c) = (get_slot(1)?, get_slot(2)?, get_slot(3)?);
                    g.add(Op::FFma(a, b, c))
                }
                other => return Err(format!("unknown NOEMA Token IR op '{other}'")),
            }
        };
        slot_map.push(nid);
    }

    if slot_map.is_empty() {
        return Err("NOEMA Token IR contains 0 nodes".into());
    }
    if let Some(outs) = explicit_outs {
        g.set_outputs(outs);
    } else {
        g.set_output(*slot_map.last().unwrap());
    }
    let compact = g.compact();
    compact.validate(false)?;
    Ok(compact)
}

// =============================================================================
// 2. High-Throughput RLVR / GRPO Formal + Hardware Reward Engine
// =============================================================================

#[derive(Clone, Debug)]
pub struct RlvrScore {
    pub parse_ok: bool,
    pub error: Option<String>,
    pub fuzz_accuracy: f64,
    pub sat_proved: bool,
    pub proof_label: String,
    pub overflow_safe: Option<bool>,
    pub counterexample: Option<Vec<i64>>,
    pub efficiency_bonus: f64,
    pub total_reward: f64,
    pub node_count: usize,
    pub ref_node_count: usize,
    pub x86_bytes: usize,
    pub arm64_bytes: usize,
    pub wasm_bytes: usize,
    pub merkle_hash: String,
    pub elapsed_us: u64,
}

impl RlvrScore {
    pub fn to_json(&self) -> JsonValue {
        let cex_json = match &self.counterexample {
            Some(v) => JsonValue::Array(v.iter().map(|&x| JsonValue::Int(x)).collect()),
            None => JsonValue::Null,
        };
        let ov_json = match self.overflow_safe {
            Some(b) => JsonValue::Bool(b),
            None => JsonValue::Null,
        };
        let err_json = match &self.error {
            Some(s) => JsonValue::Str(s.clone()),
            None => JsonValue::Null,
        };
        JsonValue::obj(vec![
            ("parse_ok", JsonValue::Bool(self.parse_ok)),
            ("error", err_json),
            ("fuzz_accuracy", JsonValue::Float((self.fuzz_accuracy * 10_000.0).round() / 10_000.0)),
            ("sat_proved", JsonValue::Bool(self.sat_proved)),
            ("proof_label", JsonValue::Str(self.proof_label.clone())),
            ("overflow_safe", ov_json),
            ("counterexample", cex_json),
            ("efficiency_bonus", JsonValue::Float((self.efficiency_bonus * 10_000.0).round() / 10_000.0)),
            ("total_reward", JsonValue::Float((self.total_reward * 10_000.0).round() / 10_000.0)),
            ("node_count", JsonValue::Int(self.node_count as i64)),
            ("ref_node_count", JsonValue::Int(self.ref_node_count as i64)),
            ("x86_bytes", JsonValue::Int(self.x86_bytes as i64)),
            ("arm64_bytes", JsonValue::Int(self.arm64_bytes as i64)),
            ("wasm_bytes", JsonValue::Int(self.wasm_bytes as i64)),
            ("merkle_hash", JsonValue::Str(self.merkle_hash.clone())),
            ("elapsed_us", JsonValue::Int(self.elapsed_us as i64)),
        ])
    }
}

/// Score a single LLM-generated NOEMA Token IR (or hex `.nma`) candidate against a `.nmac` contract
/// using shaped fuzz reward, 64-bit CDCL SAT equivalence + signed-overflow proofs, and native code size!
pub fn score_rlvr_candidate(
    contract_text: &str,
    candidate_raw: &str,
    domain_bounds: Option<&[(i64, i64)]>,
) -> RlvrScore {
    let t0 = Instant::now();
    let spec = match parse_contract_str(contract_text) {
        Ok(s) => s,
        Err(e) => {
            return RlvrScore {
                parse_ok: false,
                error: Some(format!("invalid contract: {e}")),
                fuzz_accuracy: 0.0,
                sat_proved: false,
                proof_label: "INVALID_CONTRACT".into(),
                overflow_safe: None,
                counterexample: None,
                efficiency_bonus: 0.0,
                total_reward: 0.0,
                node_count: 0,
                ref_node_count: 0,
                x86_bytes: 0,
                arm64_bytes: 0,
                wasm_bytes: 0,
                merkle_hash: String::new(),
                elapsed_us: t0.elapsed().as_micros() as u64,
            };
        }
    };

    let ref_graph = match &spec {
        ContractSpec::ScalarExpr { ref_graph, .. } => ref_graph.compact(),
        ContractSpec::ArrayFold { element_graph, .. } => element_graph.compact(),
        ContractSpec::ArrayScan { body_graph, .. } => body_graph.compact(),
        _ => {
            return RlvrScore {
                parse_ok: false,
                error: Some("RLVR scorer currently supports scalar / array_fold / array_scan contracts".into()),
                fuzz_accuracy: 0.0,
                sat_proved: false,
                proof_label: "UNSUPPORTED_CONTRACT".into(),
                overflow_safe: None,
                counterexample: None,
                efficiency_bonus: 0.0,
                total_reward: 0.0,
                node_count: 0,
                ref_node_count: 0,
                x86_bytes: 0,
                arm64_bytes: 0,
                wasm_bytes: 0,
                merkle_hash: String::new(),
                elapsed_us: t0.elapsed().as_micros() as u64,
            };
        }
    };

    let cand = match parse_token_ir(candidate_raw) {
        Ok(g) => g,
        Err(e) => {
            return RlvrScore {
                parse_ok: false,
                error: Some(e),
                fuzz_accuracy: 0.0,
                sat_proved: false,
                proof_label: "PARSE_ERROR".into(),
                overflow_safe: None,
                counterexample: None,
                efficiency_bonus: 0.0,
                total_reward: 0.0,
                node_count: 0,
                ref_node_count: ref_graph.nodes.len(),
                x86_bytes: 0,
                arm64_bytes: 0,
                wasm_bytes: 0,
                merkle_hash: String::new(),
                elapsed_us: t0.elapsed().as_micros() as u64,
            };
        }
    };

    if cand.arity != ref_graph.arity {
        return RlvrScore {
            parse_ok: false,
            error: Some(format!(
                "arity mismatch: candidate has arity {}, contract expects {}",
                cand.arity, ref_graph.arity
            )),
            fuzz_accuracy: 0.0,
            sat_proved: false,
            proof_label: "ARITY_MISMATCH".into(),
            overflow_safe: None,
            counterexample: None,
            efficiency_bonus: 0.0,
            total_reward: 0.05,
            node_count: cand.nodes.len(),
            ref_node_count: ref_graph.nodes.len(),
            x86_bytes: 0,
            arm64_bytes: 0,
            wasm_bytes: 0,
            merkle_hash: cand.root_hash().short_hex(),
            elapsed_us: t0.elapsed().as_micros() as u64,
        };
    }

    // 1. Shaped differential fuzzing across 64 adversarial + random 64-bit vectors
    let arity = ref_graph.arity as usize;
    let mut rng = Rng64(0x91FA_2026_0700_BEEF);
    let mut exact_matches = 0usize;
    let mut bit_matches = 0u64;
    let total_vecs = 64usize;
    let mut first_cex: Option<Vec<i64>> = None;
    let mut args = vec![0i64; arity];

    for i in 0..total_vecs {
        for k in 0..arity {
            args[k] = if i < 24 {
                ADVERSARIAL_VALUES[(i * 3 + k * 7) % ADVERSARIAL_VALUES.len()]
            } else if i < 44 {
                rng.next_i64() % 256
            } else {
                rng.next_i64()
            };
        }
        let exp = eval_scalar(&ref_graph, &args);
        let got = eval_scalar(&cand, &args);
        if exp == got {
            exact_matches += 1;
            bit_matches += 64;
        } else {
            if first_cex.is_none() {
                first_cex = Some(args.clone());
            }
            bit_matches += (!(exp ^ got) as u64).count_ones() as u64;
        }
    }
    let exact_frac = exact_matches as f64 / total_vecs as f64;
    let bit_frac = bit_matches as f64 / (total_vecs as f64 * 64.0);
    let fuzz_accuracy = 0.65 * exact_frac + 0.35 * bit_frac;

    // 2. Formal 64-bit CDCL SAT Equivalence Proof (when fuzzing passes 100%)
    let mut sat_proved = false;
    let mut proof_label = if exact_matches == total_vecs {
        "FUZZ_64_PASS".to_string()
    } else {
        format!("FUZZ_FAIL ({exact_matches}/{total_vecs})")
    };
    let mut counterexample = first_cex;

    let mut reward = 0.10 + 0.30 * fuzz_accuracy;

    if exact_matches == total_vecs {
        match prove_graphs_equivalent(&ref_graph, &cand, 25_000) {
            EquivalenceProof::ProvedAllInputs => {
                sat_proved = true;
                proof_label = format!("SAT_PROVED (all 2^{})", 64 * arity);
                reward += 1.00;
            }
            EquivalenceProof::Counterexample(cex) => {
                counterexample = Some(cex);
                proof_label = "SAT_DISPROVED (counterexample found)".into();
            }
            EquivalenceProof::Inconclusive => {
                // Non-linear ops (MulHiU / UDiv / URem): verify with 2,000 extra random vectors!
                let mut ok_2k = true;
                for _ in 0..2_000 {
                    for slot in &mut args {
                        *slot = rng.next_i64();
                    }
                    if eval_scalar(&ref_graph, &args) != eval_scalar(&cand, &args) {
                        ok_2k = false;
                        counterexample = Some(args.clone());
                        break;
                    }
                }
                if ok_2k {
                    sat_proved = true;
                    proof_label = "NONLINEAR_VERIFIED_2K".into();
                    reward += 0.85;
                } else {
                    proof_label = "FUZZ_2K_FAIL".into();
                }
            }
        }
    }

    // 3. Optional 64-bit CDCL SAT `NoSignedOverflow` Domain Proof
    let mut overflow_safe = None;
    if let Some(bounds) = domain_bounds {
        match prove_no_signed_overflow(&cand, bounds, 25_000) {
            OverflowProof::ProvedNoOverflow => {
                overflow_safe = Some(true);
                if sat_proved {
                    reward += 0.15;
                }
            }
            OverflowProof::Counterexample(ov_cex) => {
                overflow_safe = Some(false);
                if counterexample.is_none() {
                    counterexample = Some(ov_cex);
                }
                reward = (reward - 0.15).max(0.0);
            }
            OverflowProof::Inconclusive => {}
        }
    }

    // 4. Bare-metal native codegen size (after deterministic E-Graph lowering, e.g. udiv -> mulhiu!)
    let lowered_cand = if sat_proved {
        superoptimize(&cand, CostModel::default()).0
    } else {
        cand.clone()
    };
    let prog = Program::scalar(lowered_cand);
    let x86_bytes = compile_program(&prog, false).map(|j| j.bytes.len()).unwrap_or(0);
    let arm64_bytes = compile_program_arm64(&prog, false).map(|a| a.to_bytes().len()).unwrap_or(0);
    let wasm_bytes = compile_program_wasm(&prog, "k").map(|w| w.len()).unwrap_or(0);

    let mut efficiency_bonus = 0.0f64;
    if sat_proved {
        let ref_ops = ref_graph.op_count().max(1) as f64;
        let cand_ops = cand.op_count().max(1) as f64;
        let op_ratio = (ref_ops / cand_ops).clamp(0.4, 2.0);
        // Up to +0.25 for beating or matching reference op count
        let op_bonus = ((op_ratio - 0.5) / 1.5).clamp(0.0, 1.0) * 0.25;
        // Up to +0.10 for compact native x86-64 / ARM64 machine code
        let ref_x86 = compile_program(&Program::scalar(ref_graph.clone()), false)
            .map(|j| j.bytes.len())
            .unwrap_or(64)
            .max(1) as f64;
        let code_ratio = if x86_bytes > 0 {
            (ref_x86 / x86_bytes as f64).clamp(0.5, 2.0)
        } else {
            1.0
        };
        let code_bonus = ((code_ratio - 0.5) / 1.5).clamp(0.0, 1.0) * 0.10;
        efficiency_bonus = op_bonus + code_bonus;
        reward += efficiency_bonus;
    }

    RlvrScore {
        parse_ok: true,
        error: None,
        fuzz_accuracy,
        sat_proved,
        proof_label,
        overflow_safe,
        counterexample,
        efficiency_bonus,
        total_reward: reward,
        node_count: cand.nodes.len(),
        ref_node_count: ref_graph.nodes.len(),
        x86_bytes,
        arm64_bytes,
        wasm_bytes,
        merkle_hash: cand.root_hash().short_hex(),
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

fn parse_rlvr_item(v: &JsonValue) -> RlvrScore {
    let contract = v.get("contract").and_then(|x| x.as_str()).unwrap_or("");
    let candidate = v.get("candidate").and_then(|x| x.as_str()).unwrap_or("");
    let bounds: Option<Vec<(i64, i64)>> = v.get("bounds").and_then(|b| match b {
        JsonValue::Array(rows) => {
            let mut out_b = Vec::with_capacity(rows.len());
            for r in rows {
                if let JsonValue::Array(pair) = r {
                    if pair.len() == 2 {
                        if let (Some(lo), Some(hi)) = (pair[0].as_i64(), pair[1].as_i64()) {
                            out_b.push((lo, hi));
                        }
                    }
                }
            }
            if out_b.is_empty() { None } else { Some(out_b) }
        }
        _ => None,
    });
    score_rlvr_candidate(contract, candidate, bounds.as_deref())
}

/// Streaming stdio batch RLVR/GRPO verifier (`noema score-batch`).
/// Accepts EITHER:
/// - a single JSON object: `{"contract":"...","candidate":"...","bounds":[...]}`
/// - a JSON array of objects (scored in PARALLEL across all host CPU cores via `std::thread::scope`!)
pub fn run_score_batch_stdio() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let max_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match parse_json(trimmed) {
            Ok(JsonValue::Array(items)) => {
                let n = items.len();
                let n_threads = max_threads.min(n).max(1);
                if n_threads <= 1 {
                    let scored: Vec<JsonValue> = items.iter().map(|v| parse_rlvr_item(v).to_json()).collect();
                    JsonValue::Array(scored).to_json_string()
                } else {
                    let mut slots: Vec<Option<JsonValue>> = vec![None; n];
                    let chunk_sz = (n + n_threads - 1) / n_threads;
                    std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(n_threads);
                        for (t, chunk) in items.chunks(chunk_sz).enumerate() {
                            let start = t * chunk_sz;
                            handles.push(s.spawn(move || {
                                let res: Vec<(usize, JsonValue)> = chunk
                                    .iter()
                                    .enumerate()
                                    .map(|(j, item)| (start + j, parse_rlvr_item(item).to_json()))
                                    .collect();
                                res
                            }));
                        }
                        for h in handles {
                            for (idx, val) in h.join().unwrap() {
                                slots[idx] = Some(val);
                            }
                        }
                    });
                    let scored: Vec<JsonValue> = slots.into_iter().map(|o| o.unwrap_or(JsonValue::Null)).collect();
                    JsonValue::Array(scored).to_json_string()
                }
            }
            Ok(v) => parse_rlvr_item(&v).to_json().to_json_string(),
            Err(e) => JsonValue::obj(vec![
                ("parse_ok", JsonValue::Bool(false)),
                ("error", JsonValue::Str(format!("invalid JSON request: {e}"))),
                ("total_reward", JsonValue::Float(0.0)),
            ])
            .to_json_string(),
        };
        writeln!(out, "{resp}")?;
        out.flush()?;
    }
    Ok(())
}

// =============================================================================
// 3. Autonomous Verified SFT + Multi-Turn Self-Debugging Dataset Generator
// =============================================================================

#[derive(Clone, Debug)]
pub struct DatasetStats {
    pub total_written: usize,
    pub single_turn_sft: usize,
    pub multi_turn_debug: usize,
    pub sat_proved_count: usize,
    pub nonlinear_verified_count: usize,
    pub avg_rust_chars: f64,
    pub avg_noema_chars: f64,
    pub avg_op_reduction_pct: f64,
    pub elapsed_ms: f64,
}

fn gen_random_expr(rng: &mut Rng64, arity: u8, depth: usize) -> (String, String) {
    let vars = ["a", "b", "c", "d"];
    if depth == 0 {
        if rng.gen_range(4) == 0 {
            let c = (rng.next_u64() % 4093) as i64 + 1;
            return (format!("{c}"), format!("{c}i64"));
        }
        let v = vars[rng.gen_range(arity as usize)];
        return (v.to_string(), v.to_string());
    }
    match rng.gen_range(12) {
        0 => {
            let (l, lr) = gen_random_expr(rng, arity, depth - 1);
            let (r, rr) = gen_random_expr(rng, arity, depth - 1);
            (format!("({l} + {r})"), format!("{lr}.wrapping_add({rr})"))
        }
        1 => {
            let (l, lr) = gen_random_expr(rng, arity, depth - 1);
            let (r, rr) = gen_random_expr(rng, arity, depth - 1);
            (format!("({l} - {r})"), format!("{lr}.wrapping_sub({rr})"))
        }
        2 => {
            let (l, lr) = gen_random_expr(rng, arity, depth - 1);
            let (r, rr) = gen_random_expr(rng, arity, depth - 1);
            (format!("({l} ^ {r})"), format!("({lr} ^ {rr})"))
        }
        3 => {
            let (l, lr) = gen_random_expr(rng, arity, depth - 1);
            let (r, rr) = gen_random_expr(rng, arity, depth - 1);
            (format!("({l} & {r})"), format!("({lr} & {rr})"))
        }
        4 => {
            let (l, lr) = gen_random_expr(rng, arity, depth - 1);
            let (r, rr) = gen_random_expr(rng, arity, depth - 1);
            (format!("({l} | {r})"), format!("({lr} | {rr})"))
        }
        5 => {
            let (l, lr) = gen_random_expr(rng, arity, depth - 1);
            let (r, rr) = gen_random_expr(rng, arity, depth - 1);
            (format!("andn({l}, {r})"), format!("(!({lr}) & {rr})"))
        }
        6 => {
            let (l, lr) = gen_random_expr(rng, arity, depth - 1);
            let (r, rr) = gen_random_expr(rng, arity, depth - 1);
            (format!("min({l}, {r})"), format!("{lr}.min({rr})"))
        }
        7 => {
            let (l, lr) = gen_random_expr(rng, arity, depth - 1);
            let (r, rr) = gen_random_expr(rng, arity, depth - 1);
            (format!("max({l}, {r})"), format!("{lr}.max({rr})"))
        }
        8 => {
            let (l, lr) = gen_random_expr(rng, arity, depth - 1);
            let k = [2i64, 3, 5, 6, 7, 9, 10, 12, 17][rng.gen_range(9)];
            (format!("({l} * {k})"), format!("{lr}.wrapping_mul({k})"))
        }
        9 => {
            let (l, lr) = gen_random_expr(rng, arity, depth - 1);
            let k = (rng.next_u64() % 31) as i64 + 1;
            (format!("rol({l}, {k})"), format!("(({lr} as u64).rotate_left({k}) as i64)"))
        }
        10 => {
            let (l, lr) = gen_random_expr(rng, arity, depth - 1);
            (format!("blsr({l})"), format!("({lr} & {lr}.wrapping_sub(1))"))
        }
        _ => {
            let (c, cr) = gen_random_expr(rng, arity, 0);
            let (t, tr) = gen_random_expr(rng, arity, depth - 1);
            let (e, er) = gen_random_expr(rng, arity, depth - 1);
            (format!("select({c} < {t}, {t}, {e})"), format!("if {cr} < {tr} {{ {tr} }} else {{ {er} }}"))
        }
    }
}

fn gen_procedural_contract(rng: &mut Rng64, idx: usize) -> (String, String, u8, &'static str, u8) {
    // Returns: (contract_text, rust_equivalent_str, arity, family, tier)
    let family_pick = idx % 6;
    let c_rand = |r: &mut Rng64| -> i64 { (r.next_u64() % 1021) as i64 + 1 };
    let shift_consts = [1i64, 2, 3, 4, 5, 7, 8, 11, 13, 16, 17, 21, 24, 29, 31, 32];
    let magic_divs = [3i64, 5, 6, 7, 9, 10, 11, 13, 15, 17, 19, 23, 25, 29, 31, 37, 100];

    match family_pick {
        // Family 0: Bitwise, BMI1 & Rotate Identities (Tiers 1..3)
        0 => {
            let sub = rng.gen_range(8);
            match sub {
                0 => {
                    let k = shift_consts[rng.gen_range(shift_consts.len())];
                    let rk = 64 - k;
                    let mask = c_rand(rng);
                    let spec = format!("((a << {k}) | (a >> {rk})) ^ (b & {mask})");
                    let rust = format!("pub fn f(a: i64, b: i64) -> i64 {{ (((a as u64).rotate_left({k})) as i64) ^ (b & {mask}) }}");
                    (format!("contract bit_rot_{idx}\nkind scalar(2)\nspec {spec}\nverify sat"), rust, 2, "bitwise_bmi", 2)
                }
                1 => {
                    let k = c_rand(rng);
                    let spec = format!("((a & ~c) | (b & c)) ^ {k}");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64) -> i64 {{ ((a & !c) | (b & c)) ^ {k} }}");
                    (format!("contract masked_blend_k_{idx}\nkind scalar(3)\nspec {spec}\nverify sat"), rust, 3, "bitwise_bmi", 2)
                }
                2 => {
                    let c1 = c_rand(rng);
                    let spec = format!("(a & (a - 1)) ^ ((b & -b) + {c1})");
                    let rust = format!("pub fn f(a: i64, b: i64) -> i64 {{ (a & a.wrapping_sub(1)) ^ (b & b.wrapping_neg()).wrapping_add({c1}) }}");
                    (format!("contract bmi_pair_{idx}\nkind scalar(2)\nspec {spec}\nverify sat"), rust, 2, "bitwise_bmi", 2)
                }
                3 => {
                    let c1 = c_rand(rng);
                    let spec = format!("(popcnt(a ^ b) + {c1}) & 63");
                    let rust = format!("pub fn f(a: i64, b: i64) -> i64 {{ (((a ^ b) as u64).count_ones() as i64).wrapping_add({c1}) & 63 }}");
                    (format!("contract hamming_off_{idx}\nkind scalar(2)\nspec {spec}\nverify sat"), rust, 2, "bitwise_bmi", 2)
                }
                4 => {
                    let c1 = c_rand(rng);
                    let spec = format!("(~(~a | ~b) ^ (a & b)) | ((a ^ {c1}) & ~c)");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64) -> i64 {{ ((!(!a | !b)) ^ (a & b)) | ((a ^ {c1}) & !c) }}");
                    (format!("contract demorgan_fold_{idx}\nkind scalar(3)\nspec {spec}\nverify sat"), rust, 3, "bitwise_bmi", 3)
                }
                5 => {
                    let k = shift_consts[rng.gen_range(shift_consts.len())];
                    let c1 = c_rand(rng);
                    let spec = format!("((a != 0) & ((a & (a - 1)) == 0)) ^ ((popcnt(b >> {k}) + {c1}) & 1)");
                    let rust = format!("pub fn f(a: i64, b: i64) -> i64 {{ i64::from(a != 0 && (a & a.wrapping_sub(1)) == 0) ^ (((((b as u64) >> {k}).count_ones() as i64).wrapping_add({c1})) & 1) }}");
                    (format!("contract pow2_parity_{idx}\nkind scalar(2)\nspec {spec}\nverify sat"), rust, 2, "bitwise_bmi", 3)
                }
                6 => {
                    let c1 = c_rand(rng);
                    let spec = format!("(clz(a | {c1}) + ctz(b | 1)) ^ (a & ~b)");
                    let rust = format!("pub fn f(a: i64, b: i64) -> i64 {{ (((a | {c1}).leading_zeros() + (b | 1).trailing_zeros()) as i64) ^ (a & !b) }}");
                    (format!("contract clz_ctz_mix_{idx}\nkind scalar(2)\nspec {spec}\nverify sat"), rust, 2, "bitwise_bmi", 3)
                }
                _ => {
                    let k = shift_consts[rng.gen_range(shift_consts.len())];
                    let c1 = c_rand(rng);
                    let spec = format!("((a ^ b) & c) ^ b ^ ((a >> {k}) + {c1})");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64) -> i64 {{ (((a ^ b) & c) ^ b) ^ (((a as u64) >> {k}) as i64).wrapping_add({c1}) }}");
                    (format!("contract xor_mux_shift_{idx}\nkind scalar(3)\nspec {spec}\nverify sat"), rust, 3, "bitwise_bmi", 2)
                }
            }
        }
        // Family 1: Branchless Extrema, Clamping, Select & Overflow-Free Math (Tiers 2..4)
        1 => {
            let sub = rng.gen_range(6);
            let c1 = c_rand(rng);
            let c2 = c_rand(rng);
            let m = [3i64, 5, 7, 9, 10, 12, 17][rng.gen_range(7)];
            match sub {
                0 => {
                    let spec = format!("clamp(a * {m} + {c2}, b, c)");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64) -> i64 {{ a.wrapping_mul({m}).wrapping_add({c2}).max(b).min(c) }}");
                    (format!("contract clamp_aff_{idx}\nkind scalar(3)\nspec {spec}\nverify sat"), rust, 3, "branchless_math", 3)
                }
                1 => {
                    let spec = format!("((a & b) + ((a ^ b) >> 1)) + {c1}");
                    let rust = format!("pub fn f(a: i64, b: i64) -> i64 {{ ((a & b).wrapping_add((((a ^ b) as u64) >> 1) as i64)).wrapping_add({c1}) }}");
                    (format!("contract avg_off_{idx}\nkind scalar(2)\nspec {spec}\nverify sat"), rust, 2, "branchless_math", 3)
                }
                2 => {
                    let spec = format!("select(a < b, b - a + {c1}, a - b + {c2})");
                    let rust = format!("pub fn f(a: i64, b: i64) -> i64 {{ if a < b {{ b.wrapping_sub(a).wrapping_add({c1}) }} else {{ a.wrapping_sub(b).wrapping_add({c2}) }} }}");
                    (format!("contract asym_diff_{idx}\nkind scalar(2)\nspec {spec}\nverify sat"), rust, 2, "branchless_math", 3)
                }
                3 => {
                    let spec = format!("max(abs(a - b), {c1}) + min(a, c)");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64) -> i64 {{ a.wrapping_sub(b).wrapping_abs().max({c1}).wrapping_add(a.min(c)) }}");
                    (format!("contract abs_extrema_{idx}\nkind scalar(3)\nspec {spec}\nverify sat"), rust, 3, "branchless_math", 3)
                }
                4 => {
                    let spec = format!("select((a + {c1}) > b, a * {m}, b - {c2})");
                    let rust = format!("pub fn f(a: i64, b: i64) -> i64 {{ if a.wrapping_add({c1}) > b {{ a.wrapping_mul({m}) }} else {{ b.wrapping_sub({c2}) }} }}");
                    (format!("contract cond_scale_{idx}\nkind scalar(2)\nspec {spec}\nverify sat"), rust, 2, "branchless_math", 3)
                }
                _ => {
                    let spec = format!("clamp((a + b) - {c1}, -{c2}, c)");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64) -> i64 {{ a.wrapping_add(b).wrapping_sub({c1}).max(-{c2}).min(c) }}");
                    (format!("contract sum_clamp_{idx}\nkind scalar(3)\nspec {spec}\nverify sat"), rust, 3, "branchless_math", 3)
                }
            }
        }
        // Family 2: Algebraic Strength Reduction & Magic Constant Division (Tiers 3..5)
        2 => {
            let sub = rng.gen_range(5);
            match sub {
                0 => {
                    let d = magic_divs[rng.gen_range(magic_divs.len())];
                    let c1 = c_rand(rng);
                    let spec = format!("(a / {d}) + ((a % {d}) * {c1})");
                    let rust = format!("pub fn f(a: i64) -> i64 {{ (((a as u64) / {d}) as i64).wrapping_add((((a as u64) % {d}) as i64).wrapping_mul({c1})) }}");
                    (format!("contract magic_divrem_{idx}\nkind scalar(1)\nspec {spec}\nverify sat"), rust, 1, "magic_div_opt", 4)
                }
                1 => {
                    let d = magic_divs[rng.gen_range(magic_divs.len())];
                    let k = shift_consts[rng.gen_range(shift_consts.len())];
                    let rk = 64 - k;
                    let c1 = c_rand(rng);
                    let spec = format!("((a / {d}) + {c1}) ^ ((a << {k}) | (a >> {rk}))");
                    let rust = format!("pub fn f(a: i64) -> i64 {{ (((a as u64) / {d}) as i64).wrapping_add({c1}) ^ (((a as u64).rotate_left({k})) as i64) }}");
                    (format!("contract div_rot_mix_{idx}\nkind scalar(1)\nspec {spec}\nverify sat"), rust, 1, "magic_div_opt", 4)
                }
                2 => {
                    let m1 = [2i64, 3, 4, 5, 8, 9, 16][rng.gen_range(7)];
                    let c1 = c_rand(rng);
                    let spec = format!("(a * {m1} + a * 0) + (b + b) - {c1}");
                    let rust = format!("pub fn f(a: i64, b: i64) -> i64 {{ a.wrapping_mul({m1}).wrapping_add(b.wrapping_add(b)).wrapping_sub({c1}) }}");
                    (format!("contract strength_red_{idx}\nkind scalar(2)\nspec {spec}\nverify sat"), rust, 2, "magic_div_opt", 3)
                }
                3 => {
                    let c1 = c_rand(rng);
                    let m = [3i64, 5, 6, 7, 9, 10, 12, 17][rng.gen_range(8)];
                    let spec = format!("((a + {c1}) - {c1}) * {m} + (b ^ b) + {c1}");
                    let rust = format!("pub fn f(a: i64, b: i64) -> i64 {{ a.wrapping_add({c1}).wrapping_sub({c1}).wrapping_mul({m}).wrapping_add(b ^ b).wrapping_add({c1}) }}");
                    (format!("contract cancel_id_{idx}\nkind scalar(2)\nspec {spec}\nverify sat"), rust, 2, "magic_div_opt", 2)
                }
                _ => {
                    let d = magic_divs[rng.gen_range(magic_divs.len())];
                    let c1 = c_rand(rng);
                    let spec = format!("((a % {d}) == 0) + (b / {d}) + {c1}");
                    let rust = format!("pub fn f(a: i64, b: i64) -> i64 {{ i64::from((a as u64) % {d} == 0).wrapping_add(((b as u64) / {d}) as i64).wrapping_add({c1}) }}");
                    (format!("contract mod_check_{idx}\nkind scalar(2)\nspec {spec}\nverify sat"), rust, 2, "magic_div_opt", 4)
                }
            }
        }
        // Family 3: Multi-Stage Deforested Filter/Map/Clamp Fold Bodies (Tiers 3..5)
        3 => {
            let sub = rng.gen_range(4);
            let m = [3i64, 5, 7, 9, 10, 12][rng.gen_range(6)];
            let bias = c_rand(rng);
            match sub {
                0 => {
                    let spec = format!("select((a * {m} + {bias}) > b, clamp(a * {m} + {bias}, b, c), 0)");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64) -> i64 {{ let y = a.wrapping_mul({m}).wrapping_add({bias}); if y > b {{ y.max(b).min(c) }} else {{ 0 }} }}");
                    (format!("contract fused_pipe_{idx}\nkind scalar(3)\nspec {spec}\nverify sat"), rust, 3, "fused_pipeline", 4)
                }
                1 => {
                    let spec = format!("select((a & {bias}) != 0, max(a - b, 0), min(a + c, b))");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64) -> i64 {{ if (a & {bias}) != 0 {{ a.wrapping_sub(b).max(0) }} else {{ a.wrapping_add(c).min(b) }} }}");
                    (format!("contract bit_branch_pipe_{idx}\nkind scalar(3)\nspec {spec}\nverify sat"), rust, 3, "fused_pipeline", 4)
                }
                2 => {
                    let k = shift_consts[rng.gen_range(shift_consts.len())];
                    let spec = format!("select(a > b, ((a ^ c) << {k}) + {bias}, 0)");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64) -> i64 {{ if a > b {{ (a ^ c).wrapping_shl({k}).wrapping_add({bias}) }} else {{ 0 }} }}");
                    (format!("contract filter_hash_{idx}\nkind scalar(3)\nspec {spec}\nverify sat"), rust, 3, "fused_pipeline", 4)
                }
                _ => {
                    let spec = format!("select(a >= b, select(a <= c, a * {m} - {bias}, c), 0)");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64) -> i64 {{ if a >= b {{ if a <= c {{ a.wrapping_mul({m}).wrapping_sub({bias}) }} else {{ c }} }} else {{ 0 }} }}");
                    (format!("contract window_map_{idx}\nkind scalar(3)\nspec {spec}\nverify sat"), rust, 3, "fused_pipeline", 4)
                }
            }
        }
        // Family 4: Deeper Compositional 8–16 Node Kernels (Tier 5 — Beyond Brute-Force Search!)
        4 => {
            let k1 = shift_consts[rng.gen_range(shift_consts.len())];
            let k2 = shift_consts[rng.gen_range(shift_consts.len())];
            let c1 = c_rand(rng);
            let c2 = c_rand(rng);
            let sub = rng.gen_range(4);
            match sub {
                0 => {
                    let spec = format!("clamp((rol(a ^ b, {k1}) * 5 + c) ^ (a >> {k2}), -{c1}, {c2})");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64) -> i64 {{ let r = (((a ^ b) as u64).rotate_left({k1})) as i64; (r.wrapping_mul(5).wrapping_add(c) ^ (((a as u64) >> {k2}) as i64)).max(-{c1}).min({c2}) }}");
                    (format!("contract arx_clamp_{idx}\nkind scalar(3)\nspec {spec}\nverify sat"), rust, 3, "deep_compositional", 5)
                }
                1 => {
                    let spec = format!("(max(min(a, b), min(max(a, b), c)) ^ {c1}) + (popcnt(a & b) << 1) + {c2}");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64) -> i64 {{ let med = a.min(b).max(a.max(b).min(c)); (med ^ {c1}).wrapping_add((((a & b) as u64).count_ones() as i64) << 1).wrapping_add({c2}) }}");
                    (format!("contract median3_mix_{idx}\nkind scalar(3)\nspec {spec}\nverify sat"), rust, 3, "deep_compositional", 5)
                }
                2 => {
                    let spec = format!("select(((a >> {k1}) & {c1}) == ((b >> {k2}) & {c1}), (a & ~c) | (b & c), abs(a - b) + {c2})");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64) -> i64 {{ if (((a as u64) >> {k1}) as i64 & {c1}) == (((b as u64) >> {k2}) as i64 & {c1}) {{ (a & !c) | (b & c) }} else {{ a.wrapping_sub(b).wrapping_abs().wrapping_add({c2}) }} }}");
                    (format!("contract bitfield_dispatch_{idx}\nkind scalar(3)\nspec {spec}\nverify sat"), rust, 3, "deep_compositional", 5)
                }
                _ => {
                    let spec = format!("(max(a, b) - min(c, d)) ^ ((a & ~d) | (b & d)) + {c1}");
                    let rust = format!("pub fn f(a: i64, b: i64, c: i64, d: i64) -> i64 {{ (a.max(b).wrapping_sub(c.min(d))) ^ ((a & !d) | (b & d)).wrapping_add({c1}) }}");
                    (format!("contract quad_score_{idx}\nkind scalar(4)\nspec {spec}\nverify sat"), rust, 4, "deep_compositional", 5)
                }
            }
        }
        // Family 5: Procedural Arbitrary-Depth Expression Trees (Unlimited Diversity!)
        _ => {
            let arity = (rng.gen_range(3) + 2) as u8; // 2, 3, or 4 args
            let depth = if rng.gen_range(2) == 0 { 2 } else { 3 };
            let (spec, body_r) = gen_random_expr(rng, arity, depth);
            let sig = match arity {
                2 => "a: i64, b: i64",
                3 => "a: i64, b: i64, c: i64",
                _ => "a: i64, b: i64, c: i64, d: i64",
            };
            let rust = format!("pub fn f({sig}) -> i64 {{ {body_r} }}");
            (format!("contract proc_dag_{idx}\nkind scalar({arity})\nspec {spec}\nverify sat"), rust, arity, "procedural_dag", depth as u8 + 2)
        }
    }
}

/// Introduce a realistic subtle bug into `g` (e.g., off-by-one constant or flipped op) so
/// NOEMA's real 64-bit CDCL SAT prover extracts a genuine counterexample for multi-turn RL/SFT!
fn mutate_for_debug_trajectory(g: &Graph, rng: &mut Rng64) -> Option<Graph> {
    let mut m = g.compact();
    let mut mutated = false;
    for op in &mut m.nodes {
        match op {
            Op::Const(v) if *v != 0 && !mutated => {
                *v = v.wrapping_add(1);
                mutated = true;
            }
            Op::Add(a, b) if !mutated && rng.gen_range(2) == 0 => {
                *op = Op::Sub(*a, *b);
                mutated = true;
            }
            Op::And(a, b) if !mutated && rng.gen_range(2) == 0 => {
                *op = Op::Xor(*a, *b);
                mutated = true;
            }
            Op::MinS(a, b) if !mutated => {
                *op = Op::MaxS(*a, *b);
                mutated = true;
            }
            Op::LtS(a, b) if !mutated => {
                *op = Op::LeS(*a, *b);
                mutated = true;
            }
            _ => {}
        }
    }
    if !mutated {
        // Fallback: XOR output with 1
        let out = m.outputs[0];
        let one = m.c(1);
        let bad = m.add(Op::Xor(out, one));
        m.set_output(bad);
    }
    // Re-hash via rebuild
    let ir = graph_to_token_ir(&m);
    parse_token_ir(&ir).ok()
}

struct GeneratedRow {
    root_h: Hash128,
    json_line: String,
    is_multi_turn: bool,
    is_sat_proved: bool,
    rust_chars: usize,
    noema_chars: usize,
    op_red_pct: f64,
}

fn generate_worker_shard(
    quota: usize,
    seed: u64,
    idx_offset: usize,
) -> Vec<GeneratedRow> {
    let mut rng = Rng64(seed);
    let mut local_seen: HashSet<Hash128> = HashSet::with_capacity(quota * 2);
    let mut out = Vec::with_capacity(quota);
    let max_attempts = quota * 10 + 64;

    for attempt in 0..max_attempts {
        if out.len() >= quota {
            break;
        }
        let global_idx = idx_offset + attempt;
        let (contract_text, rust_equiv, _arity, family, tier) = gen_procedural_contract(&mut rng, global_idx);
        let Ok(spec) = parse_contract_str(&contract_text) else {
            continue;
        };
        let ContractSpec::ScalarExpr { ref_graph, .. } = spec else {
            continue;
        };
        let ref_compact = ref_graph.compact();
        // Clean division of labor: keep semantic `udiv`/`urem` in LLM targets so the neural net
        // generalizes cleanly instead of memorizing 19-digit Granlund-Montgomery magic constants;
        // NOEMA's deterministic E-Graph lowers `udiv`/`urem` -> `mulhiu` automatically at compile time!
        let has_div = ref_compact
            .nodes
            .iter()
            .any(|op| matches!(op, Op::UDiv(_, _) | Op::URem(_, _)));
        let opt_g = if has_div {
            ref_compact.clone()
        } else {
            superoptimize(&ref_compact, CostModel::default()).0.compact()
        };

        let root_h = opt_g.root_hash();
        if !local_seen.insert(root_h) {
            continue;
        }

        let (is_sat_proved, proof_label) = match prove_graphs_equivalent(&ref_compact, &opt_g, 20_000) {
            EquivalenceProof::ProvedAllInputs => {
                (true, format!("SAT_PROVED (2^{})", 64 * opt_g.arity as usize))
            }
            EquivalenceProof::Counterexample(_) => continue,
            EquivalenceProof::Inconclusive => {
                let mut ok = true;
                let mut a = vec![0i64; opt_g.arity as usize];
                for _ in 0..2_000 {
                    for slot in &mut a {
                        *slot = rng.next_i64();
                    }
                    if eval_scalar(&ref_compact, &a) != eval_scalar(&opt_g, &a) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                (false, "EGRAPH_NONLINEAR_VERIFIED_2K".to_string())
            }
        };

        let token_ir = graph_to_token_ir(&opt_g);
        let Ok(rt_g) = parse_token_ir(&token_ir) else {
            continue;
        };
        if rt_g.root_hash() != root_h {
            continue;
        }

        let assistant_good = format!("<nma>{token_ir}</nma>");
        let mut messages = vec![
            JsonValue::obj(vec![
                ("role", JsonValue::Str("system".into())),
                ("content", JsonValue::Str(NOEMA_SYSTEM_PROMPT.into())),
            ]),
            JsonValue::obj(vec![
                ("role", JsonValue::Str("user".into())),
                ("content", JsonValue::Str(contract_text.clone())),
            ]),
        ];

        let mut is_multi_turn = false;
        if out.len() % 5 == 4 {
            if let Some(buggy) = mutate_for_debug_trajectory(&opt_g, &mut rng) {
                let buggy_ir = graph_to_token_ir(&buggy);
                let sc = score_rlvr_candidate(&contract_text, &buggy_ir, None);
                if !sc.sat_proved {
                    if let Some(cex) = sc.counterexample {
                        let exp_y = eval_scalar(&ref_compact, &cex);
                        let got_y = eval_scalar(&buggy, &cex);
                        messages.push(JsonValue::obj(vec![
                            ("role", JsonValue::Str("assistant".into())),
                            ("content", JsonValue::Str(format!("<nma>{buggy_ir}</nma>"))),
                        ]));
                        messages.push(JsonValue::obj(vec![
                            ("role", JsonValue::Str("user".into())),
                            (
                                "content",
                                JsonValue::Str(format!(
                                    "VERIFICATION FAILED ({}): counterexample args={cex:?}, expected={exp_y}, got={got_y}. Fix the NOEMA graph and emit ONLY <nma>...</nma>.",
                                    sc.proof_label
                                )),
                            ),
                        ]));
                        is_multi_turn = true;
                    }
                }
            }
        }

        messages.push(JsonValue::obj(vec![
            ("role", JsonValue::Str("assistant".into())),
            ("content", JsonValue::Str(assistant_good)),
        ]));

        let ref_ops = ref_compact.op_count().max(1);
        let opt_ops = opt_g.op_count().max(1);
        let op_red_pct = ((ref_ops as f64 - opt_ops as f64) / ref_ops as f64) * 100.0;
        let rust_chars = rust_equiv.len();
        let noema_chars = token_ir.len();

        let lowered_for_size = superoptimize(&opt_g, CostModel::default()).0;
        let prog = Program::scalar(lowered_for_size);
        let x86_b = compile_program(&prog, false).map(|j| j.bytes.len()).unwrap_or(0);
        let arm_b = compile_program_arm64(&prog, false).map(|a| a.to_bytes().len()).unwrap_or(0);
        let wasm_b = compile_program_wasm(&prog, "k").map(|b| b.len()).unwrap_or(0);

        let row = JsonValue::obj(vec![
            ("messages", JsonValue::Array(messages)),
            ("contract", JsonValue::Str(contract_text)),
            ("target_ir", JsonValue::Str(token_ir)),
            ("rust_ref", JsonValue::Str(rust_equiv)),
            ("merkle_hash", JsonValue::Str(root_h.short_hex())),
            ("proof", JsonValue::Str(proof_label)),
            ("family", JsonValue::Str(family.into())),
            ("tier", JsonValue::Int(tier as i64)),
            ("multi_turn_debug", JsonValue::Bool(is_multi_turn)),
            ("ref_ops", JsonValue::Int(ref_ops as i64)),
            ("opt_ops", JsonValue::Int(opt_ops as i64)),
            ("x86_bytes", JsonValue::Int(x86_b as i64)),
            ("arm64_bytes", JsonValue::Int(arm_b as i64)),
            ("wasm_bytes", JsonValue::Int(wasm_b as i64)),
        ]);

        out.push(GeneratedRow {
            root_h,
            json_line: row.to_json_string(),
            is_multi_turn,
            is_sat_proved,
            rust_chars,
            noema_chars,
            op_red_pct,
        });
    }
    out
}

/// Generate a Merkle-deduplicated, 64-bit CDCL SAT-verified ChatML JSONL dataset in PARALLEL
/// across all host CPU cores (zero external crates!) ready for fine-tuning `Qwen4-35B-A3B`
/// or local `Qwen2.5-Coder-3B/7B` with SFT + GRPO!
pub fn generate_verified_dataset(
    out_path: &Path,
    target_samples: usize,
    seed: u64,
) -> Result<DatasetStats, String> {
    let t0 = Instant::now();
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
    }
    let f = File::create(out_path).map_err(|e| format!("create {} failed: {e}", out_path.display()))?;
    let mut w = BufWriter::new(f);

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min((target_samples / 8).max(1));

    // Over-provision slightly (+8%) per shard to absorb rare cross-shard Merkle collisions cleanly.
    let over_target = target_samples + (target_samples / 12) + n_threads * 2;
    let per_shard = (over_target + n_threads - 1) / n_threads;

    let mut shards: Vec<Vec<GeneratedRow>> = Vec::with_capacity(n_threads);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let shard_seed = seed.wrapping_add((tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0x517C_C1B7_2722_0A95;
            let idx_offset = tid * 100_000;
            handles.push(s.spawn(move || generate_worker_shard(per_shard, shard_seed, idx_offset)));
        }
        for h in handles {
            shards.push(h.join().unwrap());
        }
    });

    let mut seen_hashes: HashSet<Hash128> = HashSet::with_capacity(target_samples * 2);
    let mut total_written = 0usize;
    let mut single_turn_sft = 0usize;
    let mut multi_turn_debug = 0usize;
    let mut sat_proved_count = 0usize;
    let mut nonlinear_verified_count = 0usize;
    let mut sum_rust_chars = 0usize;
    let mut sum_noema_chars = 0usize;
    let mut sum_op_red = 0.0f64;

    // Interleave across shards for balanced family/tier ordering and exact global Merkle dedup!
    let max_len = shards.iter().map(|v| v.len()).max().unwrap_or(0);
    'outer: for r in 0..max_len {
        for shard in &shards {
            if let Some(row) = shard.get(r) {
                if !seen_hashes.insert(row.root_h) {
                    continue;
                }
                writeln!(w, "{}", row.json_line).map_err(|e| format!("write error: {e}"))?;
                total_written += 1;
                if row.is_multi_turn {
                    multi_turn_debug += 1;
                } else {
                    single_turn_sft += 1;
                }
                if row.is_sat_proved {
                    sat_proved_count += 1;
                } else {
                    nonlinear_verified_count += 1;
                }
                sum_rust_chars += row.rust_chars;
                sum_noema_chars += row.noema_chars;
                sum_op_red += row.op_red_pct;
                if total_written >= target_samples {
                    break 'outer;
                }
            }
        }
    }

    w.flush().map_err(|e| format!("flush error: {e}"))?;
    let denom = total_written.max(1) as f64;
    Ok(DatasetStats {
        total_written,
        single_turn_sft,
        multi_turn_debug,
        sat_proved_count,
        nonlinear_verified_count,
        avg_rust_chars: sum_rust_chars as f64 / denom,
        avg_noema_chars: sum_noema_chars as f64 / denom,
        avg_op_reduction_pct: sum_op_red / denom,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// =============================================================================
// 4. Self-Hosting Neural-Symbolic Compiler (`noema ai-synth`)
//    Zero Python, Zero PyTorch, Zero llama.cpp: runs a NOEMA-trained Qwen GGUF
//    natively on RTX PTX (or CPU), proves output via 64-bit CDCL SAT, performs
//    incremental KV-cached SAT counterexample self-repair, and E-Graph lowers!
// =============================================================================

#[derive(Clone, Debug)]
pub struct AiSynthReport {
    pub program: Program,
    pub raw_ir: String,
    pub proof_label: String,
    pub sat_proved: bool,
    pub attempts_used: usize,
    pub total_tokens_generated: usize,
    pub decode_tok_per_sec: f64,
    pub model_load_ms: f64,
    pub synth_ms: f64,
    pub device_label: String,
    pub x86_bytes: usize,
    pub arm64_bytes: usize,
    pub wasm_bytes: usize,
}

/// Synthesize a verified `.nma` Program from a `.nmac` Boundary Contract using a local
/// NOEMA-trained GGUF model running natively inside NOEMA's zero-dep PTX/CPU engine,
/// gated by 64-bit CDCL SAT equivalence + incremental KV-cached counterexample self-repair!
pub fn neural_synthesize_contract(
    model_path: &Path,
    contract_text: &str,
    max_retries: usize,
    force_cpu: bool,
) -> Result<AiSynthReport, String> {
    use crate::cuda_rt::CudaRuntime;
    use crate::gguf::{CpuGgufRunner, GgufModel, GpuGgufRunner};

    // Validate contract up front before loading the GGUF model
    let _spec = parse_contract_str(contract_text)?;

    let t_load = Instant::now();
    let model = GgufModel::load(model_path, 2048)?;
    let model_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let t_synth = Instant::now();
    let mut rng = Rng64(0xA157_2026_0800_CAFE);
    let retries = max_retries.clamp(1, 5);

    let initial_prompt = format!(
        "<|im_start|>system\n{NOEMA_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
        contract_text.trim()
    );
    let initial_tokens = model.tokenizer.encode(&initial_prompt, false);

    let cuda_rt = if force_cpu { None } else { CudaRuntime::try_init().ok() };
    enum Runner<'a> {
        Gpu(GpuGgufRunner<'a>),
        Cpu(CpuGgufRunner<'a>),
    }

    let (mut runner, device_label) = if let Some(ref rt) = cuda_rt {
        let gpu = GpuGgufRunner::new(rt, &model)?;
        let lbl = format!(
            "{} ({} SMs, {:.1} MiB VRAM)",
            rt.info.name,
            rt.info.sm_count,
            gpu.vram_used_bytes as f64 / (1024.0 * 1024.0)
        );
        (Runner::Gpu(gpu), lbl)
    } else {
        (Runner::Cpu(CpuGgufRunner::new(&model)), "Multi-Core CPU (zero-dep)".to_string())
    };

    let mut cur_pos = 0usize;
    let mut next_prompt_tokens = initial_tokens;
    let mut total_gen_tokens = 0usize;
    let mut total_decode_sec = 0.0f64;
    let mut best_ir = String::new();
    let mut best_score: Option<RlvrScore> = None;

    for attempt in 1..=retries {
        let temp = if attempt == 1 { 0.0 } else { 0.35 };
        let (gen_text, n_tok, new_pos, dt_sec) = match &mut runner {
            Runner::Gpu(g) => g.generate_from_tokens(
                &next_prompt_tokens,
                cur_pos,
                160,
                temp,
                0.95,
                Some("</nma>"),
                &mut rng,
            )?,
            Runner::Cpu(c) => c.generate_from_tokens(
                &next_prompt_tokens,
                cur_pos,
                160,
                temp,
                0.95,
                Some("</nma>"),
                &mut rng,
            )?,
        };
        cur_pos = new_pos;
        total_gen_tokens += n_tok;
        total_decode_sec += dt_sec;

        let sc = score_rlvr_candidate(contract_text, &gen_text, None);
        let better = best_score
            .as_ref()
            .map_or(true, |prev| sc.total_reward > prev.total_reward);
        if better {
            best_ir = gen_text.clone();
            best_score = Some(sc.clone());
        }

        if sc.sat_proved {
            let parsed = parse_token_ir(&gen_text)?;
            // Deterministic E-Graph superoptimization (lowers udiv/urem -> mulhiu, fuses BMI1/rol!)
            let lowered = superoptimize(&parsed, CostModel::default()).0.compact();
            let prog = Program::scalar(lowered);
            let x86_b = compile_program(&prog, false).map(|j| j.bytes.len()).unwrap_or(0);
            let arm_b = compile_program_arm64(&prog, false).map(|a| a.to_bytes().len()).unwrap_or(0);
            let wasm_b = compile_program_wasm(&prog, "noema_kernel").map(|w| w.len()).unwrap_or(0);
            return Ok(AiSynthReport {
                program: prog,
                raw_ir: gen_text.trim().to_string(),
                proof_label: sc.proof_label,
                sat_proved: true,
                attempts_used: attempt,
                total_tokens_generated: total_gen_tokens,
                decode_tok_per_sec: (total_gen_tokens as f64) / total_decode_sec.max(1e-6),
                model_load_ms,
                synth_ms: t_synth.elapsed().as_secs_f64() * 1000.0,
                device_label,
                x86_bytes: x86_b,
                arm64_bytes: arm_b,
                wasm_bytes: wasm_b,
            });
        }

        // Incremental KV-cached SAT counterexample self-repair turn!
        if attempt < retries {
            let fb = if let Some(ref cex) = sc.counterexample {
                format!(
                    "VERIFICATION FAILED ({}): counterexample args={cex:?}. Fix the NOEMA graph and emit ONLY <nma>...</nma>.",
                    sc.proof_label
                )
            } else {
                format!(
                    "VERIFICATION FAILED ({}: {}). Fix the NOEMA Token IR syntax and emit ONLY <nma>...</nma>.",
                    sc.proof_label,
                    sc.error.as_deref().unwrap_or("invalid")
                )
            };
            let delta = format!("<|im_end|>\n<|im_start|>user\n{fb}<|im_end|>\n<|im_start|>assistant\n");
            next_prompt_tokens = model.tokenizer.encode(&delta, false);
        }
    }

    let last = best_score.unwrap();
    Err(format!(
        "neural synthesis did not reach SAT proof after {retries} attempts (best={}, reward={:.3}, raw=`{}`)",
        last.proof_label,
        last.total_reward,
        best_ir.trim()
    ))
}
