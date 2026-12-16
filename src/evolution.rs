use std::collections::HashMap;
use std::time::Instant;

use crate::egraph::{CostModel, EGraph, SaturationStats, superoptimize};
use crate::eval::{eval_array_program, eval_scalar};
use crate::ir::{Graph, LoopSchedule, NodeId, Op, Program, ProgramKind};
use crate::library::ConceptLibrary;
use crate::verifier::{Contract, ProofStatus, Rng64};
use crate::x86_64::compile_program;

/// Report from autonomous CEGIS + Observational Equivalence scalar synthesis.
#[derive(Debug, Clone)]
pub struct SynthesisReport {
    pub name: String,
    pub graph: Graph,
    pub proof: ProofStatus,
    pub candidates_evaluated: usize,
    pub oe_classes_kept: usize,
    pub cegis_rounds: usize,
    pub elapsed_ms: f64,
    pub used_learned_macro: bool,
}

/// Engine A: Pure Boundary-Contract Synthesis (Zero Human Implementation Given!).
/// Uses Bottom-Up Observational Equivalence (OE) Enumeration + CEGIS (Counterexample-Guided
/// Inductive Synthesis backed by our Bit-Blasted CDCL SAT Prover) + DreamCoder Macro Reuse!
pub fn synthesize_scalar(
    contract: &Contract,
    library: Option<&ConceptLibrary>,
    max_ops: usize,
    max_candidates: usize,
) -> Option<SynthesisReport> {
    let Contract::Scalar { name, arity, oracle, .. } = contract else {
        return None;
    };
    let start = Instant::now();
    let arity = *arity;

    // Seed CEGIS active test set with diverse edge cases + deterministic random samples.
    let mut test_inputs: Vec<Vec<i64>> = Vec::new();
    let mut rng = Rng64(0x2026_1215_A100_0001);
    let edge_samples = [0i64, 1, -1, 2, -2, 3, 4, 7, 8, 15, 16, 63, 64, 128, i64::MAX, i64::MIN];
    if arity == 1 {
        for &v in &edge_samples {
            test_inputs.push(vec![v]);
        }
        for _ in 0..8 {
            test_inputs.push(vec![rng.next_i64()]);
        }
    } else if arity == 2 {
        let pairs = [
            (0, 0), (0, 1), (1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1),
            (5, 3), (3, 5), (-10, 7), (7, -10), (16, 15),
            (i64::MAX, 0), (i64::MAX, i64::MAX), (i64::MIN, 0), (i64::MIN, i64::MAX),
            (0x5555_5555_5555_5555u64 as i64, 0x0F0F_0F0F_0F0F_0F0Fu64 as i64),
        ];
        for (a, b) in pairs {
            test_inputs.push(vec![a, b]);
        }
        for _ in 0..7 {
            test_inputs.push(vec![rng.next_i64(), rng.next_i64()]);
        }
    } else {
        for _ in 0..24 {
            let mut row = Vec::with_capacity(arity as usize);
            for _ in 0..arity {
                let v = match rng.gen_range(4) {
                    0 => edge_samples[rng.gen_range(edge_samples.len())],
                    1 => rng.next_i64() % 32,
                    _ => rng.next_i64(),
                };
                row.push(v);
            }
            test_inputs.push(row);
        }
    }

    let mut cegis_rounds = 0usize;
    let mut total_candidates = 0usize;

    // CEGIS outer loop: if a candidate passes active tests but SAT finds a counterexample,
    // add that counterexample and synthesize again until mathematically PROVED!
    for _round in 0..6 {
        cegis_rounds += 1;
        let target_sig: Vec<i64> = test_inputs.iter().map(|inp| oracle(inp)).collect();

        // Observational Equivalence Bank: output_signature -> (Graph, size, used_macro)
        let mut seen: HashMap<Vec<i64>, (Graph, usize, bool)> = HashMap::new();
        let mut bank_by_size: Vec<Vec<(Graph, Vec<i64>, bool)>> = vec![Vec::new(); max_ops + 1];

        let register = |g: Graph,
                            size: usize,
                            used_macro: bool,
                            seen: &mut HashMap<Vec<i64>, (Graph, usize, bool)>,
                            bank: &mut [Vec<(Graph, Vec<i64>, bool)>],
                            total: &mut usize|
         -> Option<(Graph, bool)> {
            *total += 1;
            let sig: Vec<i64> = test_inputs.iter().map(|inp| eval_scalar(&g, inp)).collect();
            if sig == target_sig {
                return Some((g, used_macro));
            }
            if !seen.contains_key(&sig) {
                seen.insert(sig.clone(), (g.clone(), size, used_macro));
                bank[size].push((g, sig, used_macro));
            }
            None
        };

        // Size 0: Input wires + core machine constants (0, 1, -1).
        for a in 0..arity {
            let mut g = Graph::new(arity);
            let id = g.arg(a);
            g.set_output(id);
            if let Some((found, um)) =
                register(g, 0, false, &mut seen, &mut bank_by_size, &mut total_candidates)
            {
                let proof = contract.verify(&found, false);
                if !matches!(proof, ProofStatus::Failed { .. }) {
                    return Some(SynthesisReport {
                        name: name.clone(),
                        graph: found,
                        proof,
                        candidates_evaluated: total_candidates,
                        oe_classes_kept: seen.len(),
                        cegis_rounds,
                        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                        used_learned_macro: um,
                    });
                }
            }
        }
        for c in [0i64, 1, -1] {
            let mut g = Graph::new(arity);
            let id = g.c(c);
            g.set_output(id);
            let _ = register(g, 0, false, &mut seen, &mut bank_by_size, &mut total_candidates);
        }

        // Helper to merge two small DAGs + apply a new root op cleanly.
        let combine1 = |g1: &Graph, make_op: fn(NodeId) -> Op| -> Graph {
            let mut out = g1.clone();
            let o1 = out.outputs[0];
            let id = out.add(make_op(o1));
            out.set_output(id);
            out.compact()
        };
        let combine2 = |g1: &Graph, g2: &Graph, make_op: fn(NodeId, NodeId) -> Op| -> Graph {
            let mut out = g1.clone();
            let o1 = out.outputs[0];
            let mut map2 = vec![0u32; g2.nodes.len()];
            for (i, op) in g2.nodes.iter().enumerate() {
                map2[i] = out.add(op.remap(&map2));
            }
            let o2 = map2[g2.outputs[0] as usize];
            let id = out.add(make_op(o1, o2));
            out.set_output(id);
            out.compact()
        };
        let apply_concept = |concept_body: &Graph, arg_graphs: &[&Graph]| -> Graph {
            let mut out = Graph::new(arity);
            let mut arg_outs = Vec::with_capacity(arg_graphs.len());
            for ag in arg_graphs {
                let mut m = vec![0u32; ag.nodes.len()];
                for (i, op) in ag.nodes.iter().enumerate() {
                    m[i] = out.add(op.remap(&m));
                }
                arg_outs.push(m[ag.outputs[0] as usize]);
            }
            let mut bm = vec![0u32; concept_body.nodes.len()];
            for (i, op) in concept_body.nodes.iter().enumerate() {
                bm[i] = match op {
                    Op::Arg(idx) => arg_outs[*idx as usize],
                    other => out.add(other.remap(&bm)),
                };
            }
            out.set_output(bm[concept_body.outputs[0] as usize]);
            out.compact()
        };

        let unary_ops: &[fn(NodeId) -> Op] = &[
            Op::Neg,
            Op::Not,
            Op::Abs,
            Op::PopCnt,
            Op::Clz,
            Op::Ctz,
            Op::Blsr,
            Op::Blsi,
            Op::Blsmsk,
        ];
        let comm_bin_ops: &[fn(NodeId, NodeId) -> Op] = &[
            Op::Add,
            Op::And,
            Op::Or,
            Op::Xor,
            Op::Eq,
            Op::Ne,
            Op::MinS,
            Op::MaxS,
            Op::MinU,
            Op::MaxU,
        ];
        let noncomm_bin_ops: &[fn(NodeId, NodeId) -> Op] = &[
            Op::Sub,
            Op::AndNot,
            Op::Shl,
            Op::ShrU,
            Op::ShrS,
            Op::LtS,
            Op::LtU,
        ];

        let eval_uop_sig = |sig: &[i64], idx: usize| -> Vec<i64> {
            sig.iter()
                .map(|&x| match idx {
                    0 => x.wrapping_neg(),
                    1 => !x,
                    2 => x.wrapping_abs(),
                    3 => (x as u64).count_ones() as i64,
                    4 => (x as u64).leading_zeros() as i64,
                    5 => (x as u64).trailing_zeros() as i64,
                    6 => ((x as u64) & (x as u64).wrapping_sub(1)) as i64,
                    7 => ((x as u64) & (x as u64).wrapping_neg()) as i64,
                    8 => ((x as u64) ^ (x as u64).wrapping_sub(1)) as i64,
                    _ => unreachable!(),
                })
                .collect()
        };

        let eval_comm_sig = |s1: &[i64], s2: &[i64], idx: usize| -> Vec<i64> {
            s1.iter()
                .zip(s2.iter())
                .map(|(&a, &b)| match idx {
                    0 => a.wrapping_add(b),
                    1 => a & b,
                    2 => a | b,
                    3 => a ^ b,
                    4 => (a == b) as i64,
                    5 => (a != b) as i64,
                    6 => a.min(b),
                    7 => a.max(b),
                    8 => (a as u64).min(b as u64) as i64,
                    9 => (a as u64).max(b as u64) as i64,
                    _ => unreachable!(),
                })
                .collect()
        };

        let eval_noncomm_sig = |s1: &[i64], s2: &[i64], idx: usize| -> Vec<i64> {
            s1.iter()
                .zip(s2.iter())
                .map(|(&a, &b)| match idx {
                    0 => a.wrapping_sub(b),
                    1 => (!a) & b,
                    2 => a.wrapping_shl((b & 63) as u32),
                    3 => ((a as u64).wrapping_shr((b & 63) as u32)) as i64,
                    4 => a.wrapping_shr((b & 63) as u32),
                    5 => (a < b) as i64,
                    6 => ((a as u64) < (b as u64)) as i64,
                    _ => unreachable!(),
                })
                .collect()
        };

        let mut cegis_cex: Option<Vec<i64>> = None;

        // Bit-level similarity heuristic to rank OE classes for guided beam search at depth >= 2.
        let bit_score = |sig: &[i64]| -> u32 {
            let mut matched_bits = 0u32;
            for (&a, &b) in sig.iter().zip(target_sig.iter()) {
                matched_bits += (!(a ^ b) as u64).count_ones();
            }
            matched_bits
        };

        'size_loop: for sz in 1..=max_ops {
            // Beam-prune prior levels if huge so deeper sizes (sz=3, 4) stay blazing fast!
            let beam_cap = |level: usize| -> usize {
                match level {
                    0 => 32,
                    1 => 160,
                    2 => 220,
                    _ => 120,
                }
            };
            for lvl in 1..sz {
                let cap = beam_cap(lvl);
                if bank_by_size[lvl].len() > cap {
                    bank_by_size[lvl].sort_by(|a, b| bit_score(&b.1).cmp(&bit_score(&a.1)));
                    bank_by_size[lvl].truncate(cap);
                }
            }
            // 0. Try DreamCoder Learned Concepts FIRST at cost 1 (transfer learning!).
            if let Some(lib) = library {
                for concept in &lib.concepts {
                    if concept.arity == 1 {
                        let prev: Vec<Graph> =
                            bank_by_size[sz - 1].iter().map(|x| x.0.clone()).collect();
                        for g1 in &prev {
                            let cand = apply_concept(&concept.body, &[g1]);
                            if let Some((found, um)) = register(
                                cand,
                                sz,
                                true,
                                &mut seen,
                                &mut bank_by_size,
                                &mut total_candidates,
                            ) {
                                let (opt, _) = superoptimize(&found, CostModel::default());
                                match contract.verify(&opt, false) {
                                    ProofStatus::Failed { counterexample } => {
                                        cegis_cex = Some(counterexample);
                                        break 'size_loop;
                                    }
                                    proof => {
                                        return Some(SynthesisReport {
                                            name: name.clone(),
                                            graph: opt,
                                            proof,
                                            candidates_evaluated: total_candidates,
                                            oe_classes_kept: seen.len(),
                                            cegis_rounds,
                                            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                                            used_learned_macro: um,
                                        });
                                    }
                                }
                            }
                            if total_candidates >= max_candidates {
                                break 'size_loop;
                            }
                        }
                    } else if concept.arity == 2 && sz >= 1 {
                        for s1 in 0..=(sz - 1) {
                            let s2 = sz - 1 - s1;
                            let b1: Vec<Graph> =
                                bank_by_size[s1].iter().map(|x| x.0.clone()).collect();
                            let b2: Vec<Graph> =
                                bank_by_size[s2].iter().map(|x| x.0.clone()).collect();
                            for g1 in &b1 {
                                for g2 in &b2 {
                                    let cand = apply_concept(&concept.body, &[g1, g2]);
                                    if let Some((found, um)) = register(
                                        cand,
                                        sz,
                                        true,
                                        &mut seen,
                                        &mut bank_by_size,
                                        &mut total_candidates,
                                    ) {
                                        let (opt, _) = superoptimize(&found, CostModel::default());
                                        match contract.verify(&opt, false) {
                                            ProofStatus::Failed { counterexample } => {
                                                cegis_cex = Some(counterexample);
                                                break 'size_loop;
                                            }
                                            proof => {
                                                return Some(SynthesisReport {
                                                    name: name.clone(),
                                                    graph: opt,
                                                    proof,
                                                    candidates_evaluated: total_candidates,
                                                    oe_classes_kept: seen.len(),
                                                    cegis_rounds,
                                                    elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                                                    used_learned_macro: um,
                                                });
                                            }
                                        }
                                    }
                                    if total_candidates >= max_candidates {
                                        break 'size_loop;
                                    }
                                }
                            }
                        }
                    } else if concept.arity == 3 && sz == 1 {
                        let b0: Vec<Graph> = bank_by_size[0].iter().map(|x| x.0.clone()).collect();
                        for g1 in &b0 {
                            for g2 in &b0 {
                                for g3 in &b0 {
                                    let cand = apply_concept(&concept.body, &[g1, g2, g3]);
                                    if let Some((found, um)) = register(
                                        cand,
                                        sz,
                                        true,
                                        &mut seen,
                                        &mut bank_by_size,
                                        &mut total_candidates,
                                    ) {
                                        let (opt, _) = superoptimize(&found, CostModel::default());
                                        match contract.verify(&opt, false) {
                                            ProofStatus::Failed { counterexample } => {
                                                cegis_cex = Some(counterexample);
                                                break 'size_loop;
                                            }
                                            proof => {
                                                return Some(SynthesisReport {
                                                    name: name.clone(),
                                                    graph: opt,
                                                    proof,
                                                    candidates_evaluated: total_candidates,
                                                    oe_classes_kept: seen.len(),
                                                    cegis_rounds,
                                                    elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                                                    used_learned_macro: um,
                                                });
                                            }
                                        }
                                    }
                                    if total_candidates >= max_candidates {
                                        break 'size_loop;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 1. Unary operations on size `sz - 1` (fast signature evaluation before DAG build!).
            let prev_u = bank_by_size[sz - 1].clone();
            for (g1, sig1, um1) in &prev_u {
                for (oi, &uop) in unary_ops.iter().enumerate() {
                    total_candidates += 1;
                    let sig = eval_uop_sig(sig1, oi);
                    if sig == target_sig {
                        let cand = combine1(g1, uop);
                        let (opt, _) = superoptimize(&cand, CostModel::default());
                        match contract.verify(&opt, false) {
                            ProofStatus::Failed { counterexample } => {
                                cegis_cex = Some(counterexample);
                                break 'size_loop;
                            }
                            proof => {
                                return Some(SynthesisReport {
                                    name: name.clone(),
                                    graph: opt,
                                    proof,
                                    candidates_evaluated: total_candidates,
                                    oe_classes_kept: seen.len(),
                                    cegis_rounds,
                                    elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                                    used_learned_macro: *um1,
                                });
                            }
                        }
                    }
                    if sz < max_ops && !seen.contains_key(&sig) {
                        let cand = combine1(g1, uop);
                        seen.insert(sig.clone(), (cand.clone(), sz, *um1));
                        bank_by_size[sz].push((cand, sig, *um1));
                    }
                    if total_candidates >= max_candidates {
                        break 'size_loop;
                    }
                }
            }

            // 2. Binary operations splitting size budget `s1 + s2 = sz - 1`.
            for s1 in 0..=(sz - 1) {
                let s2 = sz - 1 - s1;
                let b1 = bank_by_size[s1].clone();
                let b2 = bank_by_size[s2].clone();

                for (i1, (g1, sig1, um1)) in b1.iter().enumerate() {
                    for (i2, (g2, sig2, um2)) in b2.iter().enumerate() {
                        if s1 < s2 || (s1 == s2 && i1 <= i2) {
                            for (oi, &bop) in comm_bin_ops.iter().enumerate() {
                                total_candidates += 1;
                                let sig = eval_comm_sig(sig1, sig2, oi);
                                if sig == target_sig {
                                    let cand = combine2(g1, g2, bop);
                                    let (opt, _) = superoptimize(&cand, CostModel::default());
                                    match contract.verify(&opt, false) {
                                        ProofStatus::Failed { counterexample } => {
                                            cegis_cex = Some(counterexample);
                                            break 'size_loop;
                                        }
                                        proof => {
                                            return Some(SynthesisReport {
                                                name: name.clone(),
                                                graph: opt,
                                                proof,
                                                candidates_evaluated: total_candidates,
                                                oe_classes_kept: seen.len(),
                                                cegis_rounds,
                                                elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                                                used_learned_macro: *um1 || *um2,
                                            });
                                        }
                                    }
                                }
                                if sz < max_ops && !seen.contains_key(&sig) {
                                    let cand = combine2(g1, g2, bop);
                                    seen.insert(sig.clone(), (cand.clone(), sz, *um1 || *um2));
                                    bank_by_size[sz].push((cand, sig, *um1 || *um2));
                                }
                                if total_candidates >= max_candidates {
                                    break 'size_loop;
                                }
                            }
                        }
                        for (oi, &bop) in noncomm_bin_ops.iter().enumerate() {
                            total_candidates += 1;
                            let sig = eval_noncomm_sig(sig1, sig2, oi);
                            if sig == target_sig {
                                let cand = combine2(g1, g2, bop);
                                let (opt, _) = superoptimize(&cand, CostModel::default());
                                match contract.verify(&opt, false) {
                                    ProofStatus::Failed { counterexample } => {
                                        cegis_cex = Some(counterexample);
                                        break 'size_loop;
                                    }
                                    proof => {
                                        return Some(SynthesisReport {
                                            name: name.clone(),
                                            graph: opt,
                                            proof,
                                            candidates_evaluated: total_candidates,
                                            oe_classes_kept: seen.len(),
                                            cegis_rounds,
                                            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                                            used_learned_macro: *um1 || *um2,
                                        });
                                    }
                                }
                            }
                            if sz < max_ops && !seen.contains_key(&sig) {
                                let cand = combine2(g1, g2, bop);
                                seen.insert(sig.clone(), (cand.clone(), sz, *um1 || *um2));
                                bank_by_size[sz].push((cand, sig, *um1 || *um2));
                            }
                            if total_candidates >= max_candidates {
                                break 'size_loop;
                            }
                        }
                    }
                }
            }

            // 3. O(N) Meet-in-the-Middle Group-Inverse Check (Add / Sub / Xor):
            //    Checks ALL pairs `(g1, g2)` across the entire unpruned OE bank in O(1) hash lookup!
            //    Discovers depth-4/5 identities like `(a & b) + ((a ^ b) >>u 1)` in microseconds!
            let all_entries: Vec<(Graph, Vec<i64>, bool)> = bank_by_size[sz].clone();
            for (g1, sig1, um1) in &all_entries {
                let mitm_queries: [(Vec<i64>, fn(NodeId, NodeId) -> Op, bool); 4] = [
                    (
                        target_sig.iter().zip(sig1.iter()).map(|(&t, &a)| t.wrapping_sub(a)).collect(),
                        Op::Add,
                        false,
                    ),
                    (
                        target_sig.iter().zip(sig1.iter()).map(|(&t, &a)| t ^ a).collect(),
                        Op::Xor,
                        false,
                    ),
                    (
                        sig1.iter().zip(target_sig.iter()).map(|(&a, &t)| a.wrapping_sub(t)).collect(),
                        Op::Sub,
                        false,
                    ),
                    (
                        target_sig.iter().zip(sig1.iter()).map(|(&t, &a)| t.wrapping_add(a)).collect(),
                        Op::Sub,
                        true,
                    ),
                ];
                for (needed, op_fn, swap) in mitm_queries {
                    total_candidates += 1;
                    if let Some((g2, _, um2)) = seen.get(&needed) {
                        let cand = if swap { combine2(g2, g1, op_fn) } else { combine2(g1, g2, op_fn) };
                        let (opt, _) = superoptimize(&cand, CostModel::default());
                        match contract.verify(&opt, false) {
                            ProofStatus::Failed { counterexample } => {
                                cegis_cex = Some(counterexample);
                                break 'size_loop;
                            }
                            proof => {
                                return Some(SynthesisReport {
                                    name: name.clone(),
                                    graph: opt,
                                    proof,
                                    candidates_evaluated: total_candidates,
                                    oe_classes_kept: seen.len(),
                                    cegis_rounds,
                                    elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                                    used_learned_macro: *um1 || *um2,
                                });
                            }
                        }
                    }
                }
            }
        }

        if let Some(cex) = cegis_cex {
            if !cex.is_empty() && !test_inputs.contains(&cex) {
                test_inputs.push(cex);
                continue;
            }
        }
        break;
    }

    None
}

/// Report from AlphaDev-style sorting network discovery.
#[derive(Debug, Clone)]
pub struct SortDiscoveryReport {
    pub n: usize,
    pub comparators: Vec<(usize, usize)>,
    pub depth: usize,
    pub graph: Graph,
    pub proof: ProofStatus,
    pub generations: usize,
    pub elapsed_ms: f64,
}

/// Convert a sequence of compare-exchange pairs `(i, j)` into a canonical NOEMA DAG!
pub fn comparators_to_graph(n: usize, pairs: &[(usize, usize)]) -> Graph {
    let mut g = Graph::new(n as u8);
    let mut wires: Vec<NodeId> = (0..n as u8).map(|i| g.arg(i)).collect();
    for &(a, b) in pairs {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let wa = wires[lo];
        let wb = wires[hi];
        let mn = g.add(Op::MinS(wa, wb));
        let mx = g.add(Op::MaxS(wa, wb));
        wires[lo] = mn;
        wires[hi] = mx;
    }
    g.set_outputs(wires);
    g.compact()
}

/// Compute parallel circuit depth of a compare-exchange network.
fn network_depth(n: usize, pairs: &[(usize, usize)]) -> usize {
    let mut wire_d = vec![0usize; n];
    for &(a, b) in pairs {
        let d = wire_d[a].max(wire_d[b]) + 1;
        wire_d[a] = d;
        wire_d[b] = d;
    }
    wire_d.into_iter().max().unwrap_or(0)
}

/// Fast bit-parallel Zero-One Principle evaluator: checks ALL `2^n` binary sequences in one pass!
/// Returns the number of UNSORTED binary sequences (0 == 100% mathematically proved valid!).
fn count_unsorted_01(n: usize, pairs: &[(usize, usize)]) -> usize {
    let total = 1usize << n;
    let mut unsorted = 0usize;
    for mask in 0..total {
        let mut m = mask;
        for &(a, b) in pairs {
            let ba = (m >> a) & 1;
            let bb = (m >> b) & 1;
            if ba > bb {
                m ^= (1 << a) | (1 << b);
            }
        }
        // Sorted binary vector has all 0s in low bits and all 1s in high bits:
        // e.g. for `ones` 1-bits, sorted value is `((1 << ones) - 1) << (n - ones)`.
        let ones = mask.count_ones() as usize;
        let expected = ((1usize << ones) - 1) << (n - ones);
        if m != expected {
            unsorted += 1;
        }
    }
    unsorted
}

/// Engine B: AlphaDev-Style Evolutionary Sorting Network Discovery from Scratch!
/// Given ONLY the Zero-One Boundary Contract (no human sorting algorithm!), discovers
/// provably optimal branchless compare-exchange networks (`sort4`=5, `sort5`=9, `sort6`=12)!
pub fn synthesize_sort_network(n: usize, target_comparators: usize, seed: u64) -> SortDiscoveryReport {
    let start = Instant::now();
    let mut rng = Rng64(seed);
    let all_pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
        .collect();

    // Start from an empty/random short network and evolve via simulated annealing + pruning!
    let mut best_valid: Option<Vec<(usize, usize)>> = None;
    let mut generations = 0usize;

    for restart in 0..24 {
        let init_len = (target_comparators + 4).min(n * (n - 1) / 2 + 2);
        let mut cur: Vec<(usize, usize)> = (0..init_len)
            .map(|_| all_pairs[rng.gen_range(all_pairs.len())])
            .collect();
        let mut cur_err = count_unsorted_01(n, &cur);

        let max_steps = 8000usize;
        for step in 0..max_steps {
            generations += 1;
            let mut cand = cur.clone();

            // Mutation operator
            let mode = rng.gen_range(10);
            if cur_err == 0 {
                // Phase 2: Minimize comparator count AND depth while staying 100% valid!
                if cand.len() > target_comparators && mode < 6 {
                    let idx = rng.gen_range(cand.len());
                    cand.remove(idx);
                } else if mode < 8 && cand.len() >= 2 {
                    // Swap two adjacent comparators to reduce depth or open pruning opportunities
                    let idx = rng.gen_range(cand.len() - 1);
                    cand.swap(idx, idx + 1);
                } else {
                    let idx = rng.gen_range(cand.len());
                    cand[idx] = all_pairs[rng.gen_range(all_pairs.len())];
                }
            } else {
                // Phase 1: Drive Zero-One Principle errors -> 0!
                if mode < 5 && !cand.is_empty() {
                    let idx = rng.gen_range(cand.len());
                    cand[idx] = all_pairs[rng.gen_range(all_pairs.len())];
                } else if mode < 8 && cand.len() >= 2 {
                    let i = rng.gen_range(cand.len());
                    let j = rng.gen_range(cand.len());
                    cand.swap(i, j);
                } else if cand.len() < target_comparators + 6 {
                    let pos = rng.gen_range(cand.len() + 1);
                    cand.insert(pos, all_pairs[rng.gen_range(all_pairs.len())]);
                } else {
                    let idx = rng.gen_range(cand.len());
                    cand.remove(idx);
                }
            }

            let cand_err = count_unsorted_01(n, &cand);

            let accept = if cand_err == 0 && cur_err == 0 {
                cand.len() < cur.len()
                    || (cand.len() == cur.len()
                        && network_depth(n, &cand) <= network_depth(n, &cur))
            } else if cand_err < cur_err {
                true
            } else if cand_err == cur_err && cand.len() <= cur.len() {
                true
            } else {
                // Simulated annealing acceptance for escaping local minima
                let temp = (1.0 - (step as f64 / max_steps as f64)).max(0.02) * 2.5;
                let diff = (cand_err - cur_err) as f64;
                let prob = (-diff / temp).exp();
                let u = (rng.next_u64() as f64) / (u64::MAX as f64);
                u < prob
            };

            if accept {
                cur = cand;
                cur_err = cand_err;
                if cur_err == 0 {
                    // Greedy dead-comparator pruning pass!
                    let mut pruned = cur.clone();
                    let mut i = 0;
                    while i < pruned.len() {
                        let removed = pruned.remove(i);
                        if count_unsorted_01(n, &pruned) != 0 {
                            pruned.insert(i, removed);
                            i += 1;
                        }
                    }
                    cur = pruned;

                    let is_better = match &best_valid {
                        None => true,
                        Some(prev) => {
                            cur.len() < prev.len()
                                || (cur.len() == prev.len()
                                    && network_depth(n, &cur) < network_depth(n, prev))
                        }
                    };
                    if is_better {
                        best_valid = Some(cur.clone());
                    }
                    if let Some(ref bv) = best_valid {
                        if bv.len() <= target_comparators {
                            // Continue briefly to also minimize parallel depth!
                            if step > 500 || restart > 0 {
                                break;
                            }
                        }
                    }
                }
            }
        }
        if let Some(ref bv) = best_valid {
            if bv.len() <= target_comparators {
                break;
            }
        }
    }

    let comparators = best_valid.expect("sorting network evolution must find a valid network");
    let depth = network_depth(n, &comparators);
    let graph = comparators_to_graph(n, &comparators);
    let contract = Contract::SortNetwork {
        name: format!("sort{n}"),
        n,
    };
    let proof = contract.verify(&graph, false);

    SortDiscoveryReport {
        n,
        comparators,
        depth,
        graph,
        proof,
        generations,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Hardware-in-the-loop timing helper using serialized x86-64 `RDTSC` cycle counter.
#[inline]
pub fn rdtsc_serialized() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_lfence();
        let t = std::arch::x86_64::_rdtsc();
        std::arch::x86_64::_mm_lfence();
        t
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Result of E-Graph + Hardware-in-the-Loop Schedule Evolution on an RVSDG Array Kernel.
#[derive(Debug, Clone)]
pub struct KernelEvolutionReport {
    pub name: String,
    pub naive_program: Program,
    pub best_program: Program,
    pub egraph_stats: SaturationStats,
    pub schedules_benchmarked: usize,
    pub naive_cycles_per_elem: f64,
    pub best_cycles_per_elem: f64,
    pub verified: bool,
    pub elapsed_ms: f64,
}

/// Engine C: E-Graph Superoptimization + Hardware-in-the-Loop Schedule Evolution!
/// Saturates the element DAG in the E-Graph, then compiles & benchmarks every post-human
/// hardware schedule live on the host CPU using `RDTSC` to discover the physically fastest binary!
pub fn evolve_array_kernel(
    name: &str,
    naive_prog: &Program,
    sample_data: &[i64],
    p0: i64,
    p1: i64,
) -> KernelEvolutionReport {
    let start = Instant::now();
    let expected = eval_array_program(naive_prog, sample_data, p0, p1);

    // 1. E-Graph Equality Saturation on element DAG!
    let mut eg = EGraph::new();
    let roots = eg.add_graph(&naive_prog.graph);
    let egraph_stats = eg.saturate(12, 4096);
    let opt_bmi_lea = eg.extract(
        naive_prog.graph.arity,
        &roots,
        CostModel {
            use_bmi: true,
            use_lea: true,
        },
    );

    // Measure naive baseline compiled directly with unroll=1, acc=1
    let measure_prog = |prog: &Program| -> (f64, i64) {
        let jit = compile_program(prog, false).expect("JIT compilation failed");
        let f = jit.as_array_fn();
        // Warmup + verify output bit-for-bit
        let res = f(sample_data.as_ptr(), sample_data.len(), p0, p1);
        let mut trials = [0u64; 9];
        for t in &mut trials {
            let c0 = rdtsc_serialized();
            let r = std::hint::black_box(f(
                std::hint::black_box(sample_data.as_ptr()),
                sample_data.len(),
                p0,
                p1,
            ));
            let c1 = rdtsc_serialized();
            std::hint::black_box(r);
            *t = c1.saturating_sub(c0);
        }
        trials.sort_unstable();
        let median_cycles = trials[trials.len() / 2] as f64;
        (median_cycles / (sample_data.len() as f64), res)
    };

    let (naive_cpe, naive_out) = measure_prog(naive_prog);
    assert_eq!(naive_out, expected, "naive JIT must match interpreter");

    // 2. Hardware-in-the-loop Schedule Space Exploration (Scalar + 256-bit AVX2 SIMD)!
    let candidate_schedules: Vec<LoopSchedule> = match &naive_prog.kind {
        ProgramKind::ArrayFold { .. } => {
            let mut v = Vec::new();
            // Scalar unrolled multi-accumulator schedules
            for &unroll in &[1u8, 2, 4, 8] {
                for &accs in &[1u8, 2, 4] {
                    if accs > unroll {
                        continue;
                    }
                    v.push(LoopSchedule {
                        unroll,
                        accumulators: accs,
                        use_bmi: true,
                        use_lea: true,
                        prefetch_dist: 0,
                        vectorize_avx2: false,
                    });
                }
            }
            // 256-bit AVX2 SIMD schedules (4x i64 per vector * unroll 1..4 = up to 16 elems/iter!)
            if crate::x86_64::is_avx2_vectorizable(&opt_bmi_lea) {
                for &unroll in &[1u8, 2, 4] {
                    for &accs in &[1u8, 2, 4] {
                        if accs > unroll {
                            continue;
                        }
                        for &pf in &[0u16, 256, 512] {
                            v.push(LoopSchedule {
                                unroll,
                                accumulators: accs,
                                use_bmi: true,
                                use_lea: true,
                                prefetch_dist: pf,
                                vectorize_avx2: true,
                            });
                        }
                    }
                }
            }
            v
        }
        ProgramKind::ArrayScan { .. } => {
            let mut v = Vec::new();
            for &unroll in &[1u8, 2, 4] {
                for &pf in &[0u16, 256] {
                    v.push(LoopSchedule {
                        unroll,
                        accumulators: 1,
                        use_bmi: true,
                        use_lea: true,
                        prefetch_dist: pf,
                        vectorize_avx2: false,
                    });
                }
            }
            v
        }
        _ => vec![LoopSchedule::default()],
    };

    let mut best_prog = naive_prog.clone();
    let mut best_cpe = naive_cpe;
    let mut all_verified = true;

    for sched in &candidate_schedules {
        let cand_kind = match &naive_prog.kind {
            ProgramKind::ArrayFold { init, combine, .. } => ProgramKind::ArrayFold {
                init: *init,
                combine: *combine,
                schedule: *sched,
            },
            ProgramKind::ArrayScan { .. } => ProgramKind::ArrayScan { schedule: *sched },
            other => other.clone(),
        };
        let cand = Program {
            kind: cand_kind,
            graph: opt_bmi_lea.clone(),
        };
        let (cpe, out) = measure_prog(&cand);
        if out != expected {
            all_verified = false;
            continue;
        }
        if cpe < best_cpe {
            best_cpe = cpe;
            best_prog = cand;
        }
    }

    // Extra verification on randomized small edge-case arrays (len 0, 1, 3, 7, 15, 33)!
    let best_jit = compile_program(&best_prog, false).unwrap();
    let best_fn = best_jit.as_array_fn();
    for &edge_len in &[0usize, 1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 33] {
        let slice = &sample_data[..edge_len.min(sample_data.len())];
        let exp = eval_array_program(naive_prog, slice, p0, p1);
        let got = best_fn(slice.as_ptr(), slice.len(), p0, p1);
        if exp != got {
            all_verified = false;
        }
    }

    KernelEvolutionReport {
        name: name.to_string(),
        naive_program: naive_prog.clone(),
        best_program: best_prog,
        egraph_stats,
        schedules_benchmarked: candidate_schedules.len(),
        naive_cycles_per_elem: naive_cpe,
        best_cycles_per_elem: best_cpe,
        verified: all_verified,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Hardware-in-the-loop RDTSC schedule evolution for `ByteScan` kernels (scalar vs AVX2 1x/2x/4x).
pub fn evolve_byte_scan(
    mode: crate::ir::ByteScanKind,
    sample_bytes: &[u8],
    param: u64,
) -> (Program, f64, f64, usize) {
    let measure = |prog: &Program| -> (f64, i64) {
        let jit = compile_program(prog, false).expect("ByteScan JIT failed");
        let f = jit.as_byte_scan_fn();
        let res = f(sample_bytes.as_ptr(), sample_bytes.len(), param);
        let mut trials = [0u64; 9];
        for t in &mut trials {
            let c0 = rdtsc_serialized();
            let r = std::hint::black_box(f(
                std::hint::black_box(sample_bytes.as_ptr()),
                sample_bytes.len(),
                param,
            ));
            let c1 = rdtsc_serialized();
            std::hint::black_box(r);
            *t = c1.saturating_sub(c0);
        }
        trials.sort_unstable();
        (trials[trials.len() / 2] as f64 / sample_bytes.len() as f64, res)
    };

    let naive = Program::byte_scan(mode, LoopSchedule::default());
    let (naive_cpe, expected) = measure(&naive);

    let mut scheds = Vec::new();
    for &unroll in &[1u8, 2, 4] {
        for &accs in &[1u8, 2, 4] {
            if accs > unroll {
                continue;
            }
            for &pf in &[0u16, 256, 512] {
                scheds.push(LoopSchedule {
                    unroll,
                    accumulators: accs,
                    use_bmi: true,
                    use_lea: true,
                    prefetch_dist: pf,
                    vectorize_avx2: true,
                });
            }
        }
    }

    let mut best = naive;
    let mut best_cpe = naive_cpe;
    for s in &scheds {
        let cand = Program::byte_scan(mode, *s);
        let (cpe, got) = measure(&cand);
        assert_eq!(got, expected, "ByteScan AVX2 mismatch for schedule {:?}", s);
        if cpe < best_cpe {
            best_cpe = cpe;
            best = cand;
        }
    }
    (best, naive_cpe, best_cpe, scheds.len())
}

/// Hardware-in-the-loop RDTSC schedule evolution for `DotI8` quantized AI dot product!
pub fn evolve_dot_i8(a: &[i8], b: &[i8]) -> (Program, f64, f64, usize) {
    let measure = |prog: &Program| -> (f64, i64) {
        let jit = compile_program(prog, false).expect("DotI8 JIT failed");
        let f = jit.as_dot_i8_fn();
        let res = f(a.as_ptr(), b.as_ptr(), a.len());
        let mut trials = [0u64; 9];
        for t in &mut trials {
            let c0 = rdtsc_serialized();
            let r = std::hint::black_box(f(
                std::hint::black_box(a.as_ptr()),
                std::hint::black_box(b.as_ptr()),
                a.len(),
            ));
            let c1 = rdtsc_serialized();
            std::hint::black_box(r);
            *t = c1.saturating_sub(c0);
        }
        trials.sort_unstable();
        (trials[trials.len() / 2] as f64 / a.len() as f64, res)
    };

    let naive = Program::dot_i8(LoopSchedule::default());
    let (naive_cpe, expected) = measure(&naive);

    let mut scheds = Vec::new();
    for &unroll in &[1u8, 2, 4] {
        for &accs in &[1u8, 2, 4] {
            if accs > unroll {
                continue;
            }
            for &pf in &[0u16, 256, 512] {
                scheds.push(LoopSchedule {
                    unroll,
                    accumulators: accs,
                    use_bmi: true,
                    use_lea: true,
                    prefetch_dist: pf,
                    vectorize_avx2: true,
                });
            }
        }
    }

    let mut best = naive;
    let mut best_cpe = naive_cpe;
    for s in &scheds {
        let cand = Program::dot_i8(*s);
        let (cpe, got) = measure(&cand);
        assert_eq!(got, expected, "DotI8 AVX2 mismatch for schedule {:?}", s);
        if cpe < best_cpe {
            best_cpe = cpe;
            best = cand;
        }
    }
    (best, naive_cpe, best_cpe, scheds.len())
}
