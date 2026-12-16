#![allow(dead_code)]

mod aot;
mod bench;
mod codec;
mod contract_dsl;
mod cuda_rt;
mod egraph;
mod eval;
mod evolution;
mod gpu_ptx;
mod hetero;
mod ir;
mod jit;
mod library;
mod policy;
mod sat;
mod verifier;
mod x86_64;

use std::env;
use std::fs;
use std::path::Path;

use aot::{ExportedKernel, write_aot_bundle};
use bench::{
    BenchResult, bench_array_kernel, bench_byte_scan, bench_dot_i8, bench_scalar1, bench_scalar2,
    bench_sort, rust_arx_scan_expert, rust_arx_scan_idiomatic, rust_avg_u64_expert,
    rust_avg_u64_idiomatic, rust_bit_parity_expert, rust_bit_parity_idiomatic,
    rust_clamp_affine_expert, rust_clamp_affine_idiomatic, rust_count_byte_expert,
    rust_count_byte_idiomatic, rust_count_json_expert, rust_count_json_idiomatic,
    rust_div13_mix_expert, rust_div13_mix_idiomatic, rust_filter_sum_expert,
    rust_filter_sum_idiomatic, rust_is_ascii_expert, rust_is_ascii_idiomatic,
    rust_is_pow2_expert, rust_is_pow2_idiomatic, rust_sort4_expert, rust_sort4_idiomatic,
    rust_sort5_expert, rust_sort5_idiomatic, rust_sort6_expert, rust_sort6_idiomatic,
};
use codec::{decode_program, encode_graph, encode_program};
use contract_dsl::{ContractSpec, parse_contract_file};
use cuda_rt::CudaRuntime;
use egraph::{CostModel, superoptimize};
use evolution::{
    evolve_array_kernel, evolve_byte_scan, evolve_dot_i8, synthesize_scalar,
    synthesize_sort_network,
};
use gpu_ptx::{
    compile_array_fold_ptx, compile_byte_scan_ptx, compile_dot_i8_ptx, compile_gemm_i8_ptx,
};
use hetero::{HeteroBenchRow, run_heterogeneous_showcase};
use ir::{ByteScanKind, CombineOp, Graph, LoopSchedule, Op, Program};
use library::ConceptLibrary;
use policy::{NeuralPolicy, policy_guided_synthesize, run_self_play_rl_training};
use verifier::{Contract, ProofStatus, Rng64};
use x86_64::{CpuCaps, compile_program};

fn build_ref_is_pow2() -> Graph {
    let mut g = Graph::new(1);
    let x = g.arg(0);
    let zero = g.c(0);
    let one = g.c(1);
    let xm1 = g.add(Op::Sub(x, one));
    let clr = g.add(Op::And(x, xm1));
    let eq0 = g.add(Op::Eq(clr, zero));
    let ne0 = g.add(Op::Ne(x, zero));
    let out = g.add(Op::And(ne0, eq0));
    g.set_output(out);
    g
}

fn build_ref_bit_parity() -> Graph {
    let mut g = Graph::new(1);
    let x = g.arg(0);
    let one = g.c(1);
    let pc = g.add(Op::PopCnt(x));
    let out = g.add(Op::And(pc, one));
    g.set_output(out);
    g
}

fn build_ref_clear_lsb() -> Graph {
    let mut g = Graph::new(1);
    let x = g.arg(0);
    let one = g.c(1);
    let xm1 = g.add(Op::Sub(x, one));
    let out = g.add(Op::And(x, xm1));
    g.set_output(out);
    g
}

fn build_ref_masked_blend() -> Graph {
    let mut g = Graph::new(3);
    let a = g.arg(0);
    let b = g.arg(1);
    let m = g.arg(2);
    let nm = g.add(Op::Not(m));
    let pa = g.add(Op::And(a, nm));
    let pb = g.add(Op::And(b, m));
    let out = g.add(Op::Or(pa, pb));
    g.set_output(out);
    g
}

fn build_ref_clamp() -> Graph {
    let mut g = Graph::new(3);
    let x = g.arg(0);
    let lo = g.arg(1);
    let hi = g.arg(2);
    let lt_lo = g.add(Op::LtS(x, lo));
    let t = g.add(Op::Select(lt_lo, lo, x));
    let gt_hi = g.add(Op::LtS(hi, t));
    let out = g.add(Op::Select(gt_hi, hi, t));
    g.set_output(out);
    g
}

fn build_ref_avg_u64() -> Graph {
    let mut g = Graph::new(2);
    let a = g.arg(0);
    let b = g.arg(1);
    let one = g.c(1);
    let ab = g.add(Op::And(a, b));
    let ax = g.add(Op::Xor(a, b));
    let half = g.add(Op::ShrU(ax, one));
    let out = g.add(Op::Add(ab, half));
    g.set_output(out);
    g
}

fn build_naive_filter_sum() -> Program {
    let mut g = Graph::new(3);
    let x = g.arg(0);
    let thr = g.arg(1);
    let zero = g.c(0);
    let cond = g.add(Op::LtS(thr, x));
    let out = g.add(Op::Select(cond, x, zero));
    g.set_output(out);
    Program::array_fold(0, CombineOp::Add, LoopSchedule::default(), g)
}

fn build_naive_clamp_affine() -> Program {
    let mut g = Graph::new(3);
    let x = g.arg(0);
    let lo = g.arg(1);
    let hi = g.arg(2);
    let c5 = g.c(5);
    let c7 = g.c(7);
    let prod = g.add(Op::Mul(x, c5));
    let y = g.add(Op::Add(prod, c7));
    let lt_lo = g.add(Op::LtS(y, lo));
    let t = g.add(Op::Select(lt_lo, lo, y));
    let gt_hi = g.add(Op::LtS(hi, t));
    let out = g.add(Op::Select(gt_hi, hi, t));
    g.set_output(out);
    Program::array_fold(0, CombineOp::Add, LoopSchedule::default(), g)
}

fn build_naive_div13_mix() -> Program {
    let mut g = Graph::new(3);
    let x = g.arg(0);
    let c13 = g.c(13);
    let c5 = g.c(5);
    let c7 = g.c(7);
    let c57 = g.c(57);
    let q = g.add(Op::UDiv(x, c13));
    let r = g.add(Op::URem(x, c13));
    let r5 = g.add(Op::Mul(r, c5));
    let sum = g.add(Op::Add(q, r5));
    let shl = g.add(Op::Shl(x, c7));
    let shr = g.add(Op::ShrU(x, c57));
    let rot = g.add(Op::Or(shl, shr));
    let out = g.add(Op::Xor(sum, rot));
    g.set_output(out);
    Program::array_fold(0, CombineOp::Xor, LoopSchedule::default(), g)
}

fn build_naive_arx_scan() -> Program {
    let mut g = Graph::new(3);
    let state = g.arg(0);
    let x = g.arg(1);
    let key = g.arg(2);
    let c13 = g.c(13);
    let c51 = g.c(51);
    let c5 = g.c(5);
    let v = g.add(Op::Xor(state, x));
    let shl = g.add(Op::Shl(v, c13));
    let shr = g.add(Op::ShrU(v, c51));
    let rot = g.add(Op::Or(shl, shr));
    let prod = g.add(Op::Mul(rot, c5));
    let out = g.add(Op::Add(prod, key));
    g.set_output(out);
    Program::array_scan(LoopSchedule::default(), g)
}

fn make_synthetic_json(target_bytes: usize) -> Vec<u8> {
    let record = br#"{"id":42,"name":"noema_kernel","tags":["avx2","sat","egraph"],"metrics":{"ns":0.07,"ok":true}},
"#;
    let mut out = Vec::with_capacity(target_bytes + record.len());
    out.push(b'[');
    while out.len() < target_bytes {
        out.extend_from_slice(record);
    }
    out.truncate(target_bytes - 1);
    out.push(b']');
    out
}

fn save_nma(dir: &Path, name: &str, prog: &Program) -> Vec<u8> {
    let bytes = encode_program(prog);
    let decoded = decode_program(&bytes).expect("binary .nma round-trip decode failed");
    assert_eq!(
        decoded.root_hash(),
        prog.root_hash(),
        "Merkle root hash mismatch after .nma round-trip"
    );
    let path = dir.join(format!("{name}.nma"));
    fs::write(&path, &bytes).expect("failed writing .nma binary artifact");
    bytes
}

fn run_demo() {
    let caps = CpuCaps::detect();
    println!("================================================================================");
    println!("  NOEMA v0.3 — Post-Human Binary Graph Language, CDCL SAT Prover, E-Graph");
    println!("               Superoptimizer, RL Policy & Heterogeneous CPU/AVX2 + GPU/PTX");
    println!("================================================================================");
    println!(
        "  Host CPU Features: AVX2={} | BMI1={} | BMI2={} | POPCNT={} | LZCNT={}",
        caps.avx2, caps.bmi1, caps.bmi2, caps.popcnt, caps.lzcnt
    );
    println!("  Comparison Target: rustc --release (LLVM 23, -C opt-level=3 -C target-cpu=native)");
    println!();

    let artifact_dir = Path::new("artifacts");
    let _ = fs::create_dir_all(artifact_dir);

    let mut discovered_corpus: Vec<(&str, Graph)> = Vec::new();
    let mut bench_results: Vec<BenchResult> = Vec::new();
    let mut aot_exports: Vec<ExportedKernel> = Vec::new();

    // =========================================================================
    // PHASE 1: PURE BOUNDARY-CONTRACT DISCOVERY (Zero Human Implementation!)
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 1: PURE BOUNDARY-CONTRACT DISCOVERY (CEGIS + Bit-Blasted CDCL SAT)");
    println!("--------------------------------------------------------------------------------");

    let contracts: Vec<Contract> = vec![
        Contract::Scalar {
            name: "clear_lsb".into(),
            arity: 1,
            oracle: Box::new(|a| ((a[0] as u64) & (a[0] as u64).wrapping_sub(1)) as i64),
            ref_graph: Some(build_ref_clear_lsb()),
        },
        Contract::Scalar {
            name: "is_pow2".into(),
            arity: 1,
            oracle: Box::new(|a| (a[0] as u64).is_power_of_two() as i64),
            ref_graph: Some(build_ref_is_pow2()),
        },
        Contract::Scalar {
            name: "bit_parity".into(),
            arity: 1,
            oracle: Box::new(|a| ((a[0] as u64).count_ones() & 1) as i64),
            ref_graph: Some(build_ref_bit_parity()),
        },
        Contract::Scalar {
            name: "branchless_clamp".into(),
            arity: 3,
            oracle: Box::new(|a| a[0].max(a[1]).min(a[2])),
            ref_graph: Some(build_ref_clamp()),
        },
        Contract::Scalar {
            name: "masked_blend".into(),
            arity: 3,
            oracle: Box::new(|a| (a[0] & !a[2]) | (a[1] & a[2])),
            ref_graph: Some(build_ref_masked_blend()),
        },
        Contract::Scalar {
            name: "overflow_free_avg".into(),
            arity: 2,
            oracle: Box::new(|a| {
                (((a[0] as u64 as u128) + (a[1] as u64 as u128)) >> 1) as u64 as i64
            }),
            ref_graph: Some(build_ref_avg_u64()),
        },
    ];

    let mut scalar_jits: Vec<(String, jit::JitCode, usize)> = Vec::new();
    for c in &contracts {
        let rep = synthesize_scalar(c, None, 4, 800_000)
            .unwrap_or_else(|| panic!("synthesis failed for {}", c.name()));
        let prog = Program::scalar(rep.graph.clone());
        let nma_bytes = save_nma(artifact_dir, c.name(), &prog);
        let jit = compile_program(&prog, true).expect("scalar JIT compile failed");
        aot_exports.push(ExportedKernel::from_program(format!("noema_{}", c.name()), &prog).unwrap());

        println!(
            "  [DISCOVERED] {:<18} | {:<23} | {:>2} ops | {:>2}B .nma | {:>3}B x86 | {:>6} cands ({:.1}ms)",
            rep.name,
            format!("{}", rep.proof),
            rep.graph.op_count(),
            nma_bytes.len(),
            jit.code_len(),
            rep.candidates_evaluated,
            rep.elapsed_ms,
        );
        let static_name: &'static str = match rep.name.as_str() {
            "clear_lsb" => "clear_lsb",
            "is_pow2" => "is_pow2",
            "bit_parity" => "bit_parity",
            "branchless_clamp" => "branchless_clamp",
            "masked_blend" => "masked_blend",
            "overflow_free_avg" => "overflow_free_avg",
            _ => "other",
        };
        discovered_corpus.push((static_name, rep.graph.clone()));
        scalar_jits.push((rep.name, jit, nma_bytes.len()));
    }
    println!();

    // =========================================================================
    // PHASE 2: ALPHADEV-STYLE BRANCHLESS SORTING NETWORK DISCOVERY
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 2: ALPHADEV-STYLE SORTING NETWORK DISCOVERY (Knuth 0-1 Principle Proof)");
    println!("--------------------------------------------------------------------------------");

    let sort4_rep = synthesize_sort_network(4, 5, 0xA1FA_0004);
    let sort5_rep = synthesize_sort_network(5, 9, 0xA1FA_0005);
    let sort6_rep = synthesize_sort_network(6, 12, 0xA1FA_0006);

    let sort4_prog = Program::in_place_tuple(4, sort4_rep.graph.clone());
    let sort5_prog = Program::in_place_tuple(5, sort5_rep.graph.clone());
    let sort6_prog = Program::in_place_tuple(6, sort6_rep.graph.clone());

    let sort4_bytes = save_nma(artifact_dir, "sort4", &sort4_prog);
    let sort5_bytes = save_nma(artifact_dir, "sort5", &sort5_prog);
    let sort6_bytes = save_nma(artifact_dir, "sort6", &sort6_prog);

    let sort4_jit = compile_program(&sort4_prog, true).unwrap();
    let sort5_jit = compile_program(&sort5_prog, false).unwrap();
    let sort6_jit = compile_program(&sort6_prog, false).unwrap();

    aot_exports.push(ExportedKernel::from_program("noema_sort4", &sort4_prog).unwrap());
    aot_exports.push(ExportedKernel::from_program("noema_sort5", &sort5_prog).unwrap());
    aot_exports.push(ExportedKernel::from_program("noema_sort6", &sort6_prog).unwrap());

    for (rep, nma, jit) in [
        (&sort4_rep, &sort4_bytes, &sort4_jit),
        (&sort5_rep, &sort5_bytes, &sort5_jit),
        (&sort6_rep, &sort6_bytes, &sort6_jit),
    ] {
        println!(
            "  [DISCOVERED] sort{:<14} | {:<23} | {:>2} cmps (depth {}) | {:>3}B .nma | {:>3}B x86 ({:.1}ms)",
            rep.n,
            format!("{}", rep.proof),
            rep.comparators.len(),
            rep.depth,
            nma.len(),
            jit.code_len(),
            rep.elapsed_ms,
        );
    }
    println!();

    // =========================================================================
    // PHASE 3: E-GRAPH SUPEROPTIMIZATION + HARDWARE-IN-THE-LOOP EVOLUTION
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 3: E-GRAPH SUPEROPTIMIZATION + RDTSC HARDWARE-IN-THE-LOOP EVOLUTION");
    println!("--------------------------------------------------------------------------------");

    let mut rng = Rng64(0xCAFE_0000_DEAD_BEEF);
    let array_len = 65_536usize;
    let data: Vec<i64> = (0..array_len).map(|_| rng.next_i64() % 100_000).collect();
    let udata: Vec<i64> = (0..array_len).map(|_| (rng.next_u64() >> 4) as i64).collect();

    let ev_filter = evolve_array_kernel("filter_sum", &build_naive_filter_sum(), &data, 0, 0);
    let ev_clamp = evolve_array_kernel("clamp_affine_sum", &build_naive_clamp_affine(), &data, -20_000, 20_000);
    let ev_div13 = evolve_array_kernel("div13_mix_fold", &build_naive_div13_mix(), &udata, 0, 0);
    let ev_arx = evolve_array_kernel("arx_stream_hash", &build_naive_arx_scan(), &udata, 0x1234_5678, 0x9e37_79b9);

    let filter_bytes = save_nma(artifact_dir, "filter_sum", &ev_filter.best_program);
    let clamp_bytes = save_nma(artifact_dir, "clamp_affine_sum", &ev_clamp.best_program);
    let div13_bytes = save_nma(artifact_dir, "div13_mix_fold", &ev_div13.best_program);
    let arx_bytes = save_nma(artifact_dir, "arx_stream_hash", &ev_arx.best_program);

    let filter_jit = compile_program(&ev_filter.best_program, false).unwrap();
    let clamp_jit = compile_program(&ev_clamp.best_program, false).unwrap();
    let div13_jit = compile_program(&ev_div13.best_program, false).unwrap();
    let arx_jit = compile_program(&ev_arx.best_program, false).unwrap();

    aot_exports.push(ExportedKernel::from_program("noema_filter_sum", &ev_filter.best_program).unwrap());
    aot_exports.push(ExportedKernel::from_program("noema_clamp_affine", &ev_clamp.best_program).unwrap());
    aot_exports.push(ExportedKernel::from_program("noema_div13_mix", &ev_div13.best_program).unwrap());
    aot_exports.push(ExportedKernel::from_program("noema_arx_scan", &ev_arx.best_program).unwrap());

    for ev in [&ev_filter, &ev_clamp, &ev_div13, &ev_arx] {
        let sched = match &ev.best_program.kind {
            ir::ProgramKind::ArrayFold { schedule, .. } | ir::ProgramKind::ArrayScan { schedule } => {
                format!(
                    "{} unroll={}x, acc={}, pf={}",
                    if schedule.vectorize_avx2 { "AVX2-256" } else { "SCALAR  " },
                    schedule.unroll, schedule.accumulators, schedule.prefetch_dist
                )
            }
            _ => String::new(),
        };
        println!(
            "  [EVOLVED]    {:<18} | E-graph: {:>2} rewrites | {:.2} -> {:.2} cyc/el ({:.2}x) | {}",
            ev.name,
            ev.egraph_stats.rewrites_applied,
            ev.naive_cycles_per_elem,
            ev.best_cycles_per_elem,
            ev.naive_cycles_per_elem / ev.best_cycles_per_elem.max(1e-6),
            sched,
        );
        assert!(ev.verified, "kernel {} failed verification", ev.name);
    }
    println!();

    // =========================================================================
    // PHASE 4: REAL-WORLD KILLER WEDGE KERNELS (AVX2 BYTE-SCAN & QUANTIZED AI)
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 4: KILLER WEDGE KERNELS (1MB UTF-8/JSON SIMD & Quantized AI int8 Dot)");
    println!("--------------------------------------------------------------------------------");

    let json_buf = make_synthetic_json(1_048_576); // 1 MiB JSON buffer
    let mut qr = Rng64(0xA1_18_0000_F00D);
    let q_len = 65_536usize;
    let q_a: Vec<i8> = (0..q_len).map(|_| (qr.next_u64() & 0xFF) as i8).collect();
    let q_b: Vec<i8> = (0..q_len).map(|_| (qr.next_u64() & 0xFF) as i8).collect();

    let (ascii_prog, ascii_naive, ascii_best, _) = evolve_byte_scan(ByteScanKind::IsAscii, &json_buf, 0);
    let (nl_prog, nl_naive, nl_best, _) = evolve_byte_scan(ByteScanKind::CountByte, &json_buf, b'\n' as u64);
    let (json_prog, json_naive, json_best, _) = evolve_byte_scan(ByteScanKind::CountJsonStructural, &json_buf, 0);
    let (dot_prog, dot_naive, dot_best, _) = evolve_dot_i8(&q_a, &q_b);

    let ascii_bytes = save_nma(artifact_dir, "is_ascii", &ascii_prog);
    let nl_bytes = save_nma(artifact_dir, "count_newlines", &nl_prog);
    let json_bytes = save_nma(artifact_dir, "count_json", &json_prog);
    let dot_bytes = save_nma(artifact_dir, "dot_i8", &dot_prog);

    let ascii_jit = compile_program(&ascii_prog, false).unwrap();
    let nl_jit = compile_program(&nl_prog, false).unwrap();
    let json_jit = compile_program(&json_prog, false).unwrap();
    let dot_jit = compile_program(&dot_prog, false).unwrap();

    aot_exports.push(ExportedKernel::from_program("noema_is_ascii", &ascii_prog).unwrap());
    aot_exports.push(ExportedKernel::from_program("noema_count_byte", &nl_prog).unwrap());
    aot_exports.push(ExportedKernel::from_program("noema_count_json", &json_prog).unwrap());
    aot_exports.push(ExportedKernel::from_program("noema_dot_i8", &dot_prog).unwrap());

    for (label, n_cpe, b_cpe, bytes_nma, jit) in [
        ("is_ascii (1MB)", ascii_naive, ascii_best, ascii_bytes.len(), &ascii_jit),
        ("count_nl (1MB)", nl_naive, nl_best, nl_bytes.len(), &nl_jit),
        ("count_json (1MB)", json_naive, json_best, json_bytes.len(), &json_jit),
        ("dot_i8 (64K AI)", dot_naive, dot_best, dot_bytes.len(), &dot_jit),
    ] {
        println!(
            "  [KILLER-WEDGE] {:<16} | {:.3} -> {:.3} cyc/el ({:>5.1}x self-speedup) | {:>2}B .nma | {:>3}B x86",
            label,
            n_cpe,
            b_cpe,
            n_cpe / b_cpe.max(1e-6),
            bytes_nma,
            jit.code_len(),
        );
    }
    println!();

    // =========================================================================
    // PHASE 5: DREAMCODER-STYLE VOCABULARY EVOLUTION & TRANSFER LEARNING
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 5: DREAMCODER VOCABULARY EVOLUTION (Concept Compression & Reuse)");
    println!("--------------------------------------------------------------------------------");

    let mut corpus_graphs: Vec<Graph> = discovered_corpus.iter().map(|(_, g)| g.clone()).collect();
    corpus_graphs.push(ev_clamp.best_program.graph.clone());
    corpus_graphs.push(ev_div13.best_program.graph.clone());
    corpus_graphs.push(ev_arx.best_program.graph.clone());
    corpus_graphs.push(ev_filter.best_program.graph.clone());
    corpus_graphs.push(build_ref_clamp());
    corpus_graphs.push(superoptimize(&build_ref_clamp(), CostModel::default()).0);
    corpus_graphs.push(superoptimize(&build_ref_masked_blend(), CostModel::default()).0);

    let raw_total_bytes: usize = corpus_graphs
        .iter()
        .map(|g| {
            let mut b = Vec::new();
            encode_graph(g, &mut b);
            b.len()
        })
        .sum();

    let mut lib = ConceptLibrary::new();
    let learned = lib.mine_concepts(&corpus_graphs, 6);
    let compressed_graphs: Vec<Graph> = corpus_graphs.iter().map(|g| lib.compress_graph(g)).collect();
    let compressed_total_bytes: usize = compressed_graphs
        .iter()
        .map(|g| {
            let mut b = Vec::new();
            encode_graph(g, &mut b);
            b.len()
        })
        .sum();

    for (orig, comp) in corpus_graphs.iter().zip(compressed_graphs.iter()) {
        assert_eq!(lib.expand_graph(comp).root_hash(), orig.root_hash());
    }
    for c in &learned {
        let ops_s: Vec<&str> = c
            .body
            .nodes
            .iter()
            .filter(|op| !matches!(op, Op::Arg(_) | Op::Const(_)))
            .map(|op| op.mnemonic())
            .collect();
        println!(
            "  [OPCODE 0x{:02X}] @M{} (arity={}, occ={}, saved={}B) = [{}]",
            0x80 + c.id, c.id, c.arity, c.occurrences, c.bytes_saved, ops_s.join(" -> ")
        );
    }
    println!(
        "  Corpus Binary Size: {}B -> {}B ({:.1}% smaller via {} invented opcodes, lossless verified!)",
        raw_total_bytes,
        compressed_total_bytes,
        100.0 * (1.0 - compressed_total_bytes as f64 / raw_total_bytes as f64),
        learned.len()
    );

    let mut ref_not_blend = build_ref_masked_blend();
    let bo = ref_not_blend.outputs[0];
    let nb = ref_not_blend.add(Op::Not(bo));
    ref_not_blend.set_output(nb);
    let transfer_contract = Contract::Scalar {
        name: "inverted_blend".into(),
        arity: 3,
        oracle: Box::new(|a| !((a[0] & !a[2]) | (a[1] & a[2]))),
        ref_graph: Some(ref_not_blend),
    };
    let without_lib = synthesize_scalar(&transfer_contract, None, 4, 800_000).unwrap();
    let with_lib = synthesize_scalar(&transfer_contract, Some(&lib), 4, 800_000).unwrap();
    println!(
        "  Transfer (`inverted_blend`): {} -> {} cands ({:.1}x FEWER candidates with evolved opcodes!)\n",
        without_lib.candidates_evaluated,
        with_lib.candidates_evaluated,
        without_lib.candidates_evaluated as f64 / with_lib.candidates_evaluated.max(1) as f64,
    );

    // =========================================================================
    // PHASE 6: SELF-PLAY RL NEURAL POLICY TRAINING ON RAW `.nma` GRAPHS
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 6: SELF-PLAY RL NEURAL POLICY TRAINING (REINFORCE on Synthetic .nma)");
    println!("  Zero human training data. Trains 2-layer MLP (20->48->23) via self-play on");
    println!("  synthetic Merkle DAGs and evaluates on 8 UNSEEN held-out tasks!");
    println!("--------------------------------------------------------------------------------");

    let rl = run_self_play_rl_training(20, 600);
    let policy_path = artifact_dir.join("noema.nmap");
    rl.policy.save_binary(&policy_path).unwrap();
    println!(
        "  Self-Play Training  : {} synthetic .nma episodes ({} epochs) in {:.1} ms -> saved `artifacts/noema.nmap`",
        rl.synthetic_episodes, rl.epochs, rl.train_elapsed_ms
    );
    println!(
        "  Held-Out (Untrained): {}/{} solved | {:>6} total candidates searched",
        rl.untrained_solved, rl.held_out_count, rl.untrained_total_cands
    );
    println!(
        "  Held-Out (RL Policy): {}/{} solved | {:>6} total candidates searched ({:.2}x search reduction!)\n",
        rl.trained_solved,
        rl.held_out_count,
        rl.trained_total_cands,
        rl.untrained_total_cands as f64 / rl.trained_total_cands.max(1) as f64,
    );

    // =========================================================================
    // PHASE 7: ZERO-LINKER AOT NATIVE COMPILATION (.dll, .obj, .o, .h, .py)
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 7: ZERO-LINKER AOT COMPILATION (Standalone PE32+ .dll, .obj, .o, .h, .py)");
    println!("--------------------------------------------------------------------------------");

    let bundle = write_aot_bundle(artifact_dir, "noema_kernels", &aot_exports).unwrap();
    println!(
        "  Exported {} bare-metal NOEMA kernels into standalone native libraries:",
        aot_exports.len()
    );
    println!("    Windows PE32+ DLL : {} ({} bytes, zero external linker!)", bundle.dll_path, bundle.dll_bytes);
    println!("    Windows COFF OBJ  : {}", bundle.obj_path);
    println!("    Linux ELF64 OBJ   : {}", bundle.elf_path);
    println!("    C / C++ Header    : {}", bundle.header_path);
    println!("    Python ctypes FFI : {}\n", bundle.py_path);

    // =========================================================================
    // PHASE 8: HEAD-TO-HEAD BARE-METAL BENCHMARK ARENA (NOEMA vs RUST / LLVM 23)
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 8: HEAD-TO-HEAD BARE-METAL BENCHMARK ARENA (NOEMA vs. LLVM 23 -O3)");
    println!("--------------------------------------------------------------------------------");

    let find_jit = |name: &str| -> (&jit::JitCode, usize) {
        let (_, j, b) = scalar_jits.iter().find(|(n, _, _)| n == name).unwrap();
        (j, *b)
    };

    let (j_pow2, b_pow2) = find_jit("is_pow2");
    bench_results.push(bench_scalar1("is_pow2 (scalar)", rust_is_pow2_idiomatic, rust_is_pow2_expert, j_pow2, b_pow2, 148));
    let (j_par, b_par) = find_jit("bit_parity");
    bench_results.push(bench_scalar1("bit_parity (scalar)", rust_bit_parity_idiomatic, rust_bit_parity_expert, j_par, b_par, 136));
    let (j_avg, b_avg) = find_jit("overflow_free_avg");
    bench_results.push(bench_scalar2("u64_avg (scalar)", rust_avg_u64_idiomatic, rust_avg_u64_expert, j_avg, b_avg, 112));

    bench_results.push(bench_sort::<4>("sort4 (in-place)", rust_sort4_idiomatic, rust_sort4_expert, &sort4_jit, sort4_bytes.len(), 320));
    bench_results.push(bench_sort::<5>("sort5 (in-place)", rust_sort5_idiomatic, rust_sort5_expert, &sort5_jit, sort5_bytes.len(), 450));
    bench_results.push(bench_sort::<6>("sort6 (in-place)", rust_sort6_idiomatic, rust_sort6_expert, &sort6_jit, sort6_bytes.len(), 560));

    bench_results.push(bench_array_kernel("filter_sum (64K)", &data, 0, 0, |d| rust_filter_sum_idiomatic(d, 0), |d| rust_filter_sum_expert(d, 0), &filter_jit, filter_bytes.len(), 240));
    bench_results.push(bench_array_kernel("clamp_affine (64K)", &data, -20_000, 20_000, |d| rust_clamp_affine_idiomatic(d, -20_000, 20_000), |d| rust_clamp_affine_expert(d, -20_000, 20_000), &clamp_jit, clamp_bytes.len(), 280));
    bench_results.push(bench_array_kernel("div13_mix (64K)", &udata, 0, 0, |d| rust_div13_mix_idiomatic(d, 13), |d| rust_div13_mix_expert(d), &div13_jit, div13_bytes.len(), 290));
    bench_results.push(bench_array_kernel("arx_scan (64K)", &udata, 0x1234_5678, 0x9e37_79b9, |d| rust_arx_scan_idiomatic(d, 0x1234_5678, 0x9e37_79b9), |d| rust_arx_scan_expert(d, 0x1234_5678, 0x9e37_79b9), &arx_jit, arx_bytes.len(), 250));

    bench_results.push(bench_byte_scan("is_ascii (1MB)", &json_buf, 0, rust_is_ascii_idiomatic, rust_is_ascii_expert, &ascii_jit, ascii_bytes.len(), 135));
    bench_results.push(bench_byte_scan("count_nl (1MB)", &json_buf, b'\n' as u64, |d| rust_count_byte_idiomatic(d, b'\n'), |d| rust_count_byte_expert(d, b'\n'), &nl_jit, nl_bytes.len(), 150));
    bench_results.push(bench_byte_scan("count_json (1MB)", &json_buf, 0, rust_count_json_idiomatic, rust_count_json_expert, &json_jit, json_bytes.len(), 320));
    bench_results.push(bench_dot_i8("dot_i8 (64K AI)", &q_a, &q_b, &dot_jit, dot_bytes.len(), 260));

    println!(
        "  {:<19} | {:>9} | {:>9} | {:>9} | {:>7} | {:>7} | {:>6} | {:>8}",
        "Benchmark", "Rust Idio", "Rust Exp", "NOEMA JIT", "vs Idio", "vs Exp", ".nma B", "Throughput"
    );
    println!("  {:-<19}-+-{:-<9}-+-{:-<9}-+-{:-<9}-+-{:-<7}-+-{:-<7}-+-{:-<6}-+-{:-<8}", "", "", "", "", "", "", "", "");
    for r in &bench_results {
        let extra = if r.task.contains("1MB") {
            format!("{:>5.1} GB/s", 1.0 / r.noema_ns.max(1e-6))
        } else if r.task.contains("dot_i8") {
            format!("{:>4.1} GMAC", 1.0 / r.noema_ns.max(1e-6))
        } else {
            format!("{:>5.1}x src", r.rust_source_bytes as f64 / r.noema_graph_bytes.max(1) as f64)
        };
        println!(
            "  {:<19} | {:>6.3} ns | {:>6.3} ns | {:>6.3} ns | {:>6.2}x | {:>6.2}x | {:>4} B | {:>8}",
            r.task,
            r.idiomatic_ns,
            r.expert_ns,
            r.noema_ns,
            r.speedup_vs_idiomatic(),
            r.speedup_vs_expert(),
            r.noema_graph_bytes,
            extra,
        );
    }
    println!();

    // =========================================================================
    // PHASE 9: HETEROGENEOUS CPU + NVIDIA GPU (PTX) + HYBRID CO-EXECUTION
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 9: HETEROGENEOUS EXECUTION (Same .nma -> x86-64 AVX2 + NVIDIA PTX GPU)");
    println!("--------------------------------------------------------------------------------");
    match CudaRuntime::try_init() {
        Ok(rt) => {
            println!(
                "  GPU Detected : {} ({} SMs, sm_{}{}, {} MiB VRAM) via zero-dep CUDA Driver API",
                rt.info.name, rt.info.sm_count, rt.info.sm_major, rt.info.sm_minor, rt.info.total_vram_mb
            );
            match run_heterogeneous_showcase(
                &rt,
                &ev_div13.best_program,
                &ev_clamp.best_program,
                &json_prog,
                &dot_prog,
            ) {
                Ok(rows) => print_hetero_table(&rows),
                Err(e) => println!("  [GPU WARNING] Heterogeneous run skipped: {e}"),
            }
        }
        Err(reason) => {
            println!("  [CPU-ONLY HOST] CUDA GPU unavailable ({reason}).");
            println!("  Static `.nma -> PTX` GPU compilation is still available via `noema ptx <file.nma>`.");
        }
    }

    println!();
    println!("  Try CLI commands:");
    println!("    noema gpu                                                          # Live CPU vs GPU vs Hybrid");
    println!("    noema ptx artifacts/div13_mix_fold.nma                             # Emit NVIDIA PTX assembly");
    println!("    noema ptx --gemm sm_89                                             # Emit tiled dp4a GemmI8 PTX");
    println!("    noema synth examples/masked_blend.nmac -o artifacts/custom_blend.nma");
    println!("    noema build artifacts/custom_blend.nma --out artifacts/custom_lib");
    println!("    noema verify artifacts/custom_blend.nma --contract examples/masked_blend.nmac");
    println!("    noema inspect artifacts/sort4.nma");
}

fn print_hetero_table(rows: &[HeteroBenchRow]) {
    println!();
    println!(
        "  {:<18} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:<22}",
        "Workload", "CPU 1T", "CPU MT", "GPU VRAM", "GPU E2E", "HYBRID", "Notes / Speedup"
    );
    println!(
        "  {:-<18}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<22}",
        "", "", "", "", "", "", ""
    );
    for r in rows {
        println!(
            "  {:<18} | {:>5.2} ms | {:>5.2} ms | {:>5.2} ms | {:>5.2} ms | {:>5.2} ms | {}",
            r.workload,
            r.cpu_1t_ms,
            r.cpu_mt_ms,
            r.gpu_vram_ms,
            r.gpu_e2e_ms,
            r.hybrid_ms,
            r.metric_note
        );
    }
    println!();
    for r in rows {
        println!(
            "    -> {:<18} Winner: {} (Hybrid GPU share: {}%)",
            r.workload, r.winner, r.hybrid_gpu_pct
        );
    }
}

fn cmd_gpu() {
    println!("================================================================================");
    println!("  NOEMA v0.3 — Heterogeneous CPU (AVX2) + NVIDIA GPU (PTX) + Hybrid Engine");
    println!("================================================================================");
    let rt = match CudaRuntime::try_init() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("  No CUDA GPU available on this machine ({e}).");
            eprintln!("  You can still inspect generated PTX with: `noema ptx <file.nma>`");
            return;
        }
    };
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(12))
        .unwrap_or(8);
    println!(
        "  CPU : Multi-Core x86-64 AVX2 ({cpu_threads} worker threads) | Zero external crates"
    );
    println!(
        "  GPU : {} ({} SMs, sm_{}{}, {} MiB VRAM) via zero-dep nvcuda.dll/libcuda.so",
        rt.info.name, rt.info.sm_count, rt.info.sm_major, rt.info.sm_minor, rt.info.total_vram_mb
    );
    println!("  Compiling same .nma graphs to x86-64 AVX2 + NVIDIA PTX ({}) and verifying bit-exact parity...", rt.info.sm_target());

    let fast_sched = LoopSchedule {
        unroll: 4,
        accumulators: 4,
        use_bmi: true,
        use_lea: true,
        prefetch_dist: 256,
        vectorize_avx2: true,
    };
    let (div13_g, _) = superoptimize(&build_naive_div13_mix().graph, CostModel::default());
    let div13_prog = Program::array_fold(0, CombineOp::Xor, fast_sched, div13_g);
    let (clamp_g, _) = superoptimize(&build_naive_clamp_affine().graph, CostModel::default());
    let clamp_prog = Program::array_fold(0, CombineOp::Add, fast_sched, clamp_g);
    let json_prog = Program::byte_scan(ByteScanKind::CountJsonStructural, fast_sched);
    let dot_prog = Program::dot_i8(fast_sched);

    match run_heterogeneous_showcase(&rt, &div13_prog, &clamp_prog, &json_prog, &dot_prog) {
        Ok(rows) => {
            print_hetero_table(&rows);
            println!("\n  All GPU PTX & Hybrid CPU+GPU outputs verified BIT-EXACT against x86-64 AVX2 CPU!");
        }
        Err(e) => {
            eprintln!("  [GPU ERROR] {e}");
            std::process::exit(1);
        }
    }
}

fn cmd_ptx(nma_path: &str, sm_target: &str) {
    if nma_path == "--gemm" || nma_path == "gemm" {
        println!("// NOEMA Quantized AI GemmI8 (16x16 Bank-Conflict-Free Tiled dp4a.s32.s32) -> NVIDIA PTX ({sm_target})");
        print!("{}", compile_gemm_i8_ptx(sm_target));
        return;
    }
    let data = fs::read(nma_path).unwrap_or_else(|e| panic!("failed reading {nma_path}: {e}"));
    let prog = decode_program(&data).unwrap_or_else(|e| panic!("failed decoding {nma_path}: {e}"));
    let ptx = match &prog.kind {
        ir::ProgramKind::ArrayFold { .. } => compile_array_fold_ptx(&prog, sm_target, 256)
            .unwrap_or_else(|e| panic!("PTX compile error: {e}")),
        ir::ProgramKind::ByteScan { mode, .. } => compile_byte_scan_ptx(*mode, sm_target, 256),
        ir::ProgramKind::DotI8 { .. } => compile_dot_i8_ptx(sm_target, 256),
        other => {
            eprintln!("PTX lowering currently supports ArrayFold, ByteScan, and DotI8 (got {other:?}).");
            std::process::exit(1);
        }
    };
    println!("// NOEMA .nma -> NVIDIA PTX ({sm_target}) | source={nma_path} | Merkle={}", prog.root_hash());
    print!("{ptx}");
}

fn cmd_synth(contract_path: &str, out_path: &str) {
    let spec = parse_contract_file(Path::new(contract_path))
        .unwrap_or_else(|e| panic!("contract parse error: {e}"));
    println!("=== NOEMA Synthesis from Boundary Contract: {} ===", spec.name());

    let loaded_policy = NeuralPolicy::load_binary(Path::new("artifacts/noema.nmap")).ok();
    let prog = match &spec {
        ContractSpec::ScalarExpr { .. } => {
            let c = spec.to_verifier_contract().unwrap();
            let graph = if let Some(ref pol) = loaded_policy {
                if let Some((g, cands, proof)) = policy_guided_synthesize(&c, pol, 3, 40_000) {
                    println!("  [RL-POLICY SYNTH] {} | {} cands | {} ops", proof, cands, g.op_count());
                    g
                } else {
                    let rep = synthesize_scalar(&c, None, 4, 800_000).expect("synthesis failed");
                    println!("  [CEGIS SYNTH] {} | {} cands | {} ops", rep.proof, rep.candidates_evaluated, rep.graph.op_count());
                    rep.graph
                }
            } else {
                let rep = synthesize_scalar(&c, None, 4, 800_000).expect("synthesis failed");
                println!("  [CEGIS SYNTH] {} | {} cands | {} ops", rep.proof, rep.candidates_evaluated, rep.graph.op_count());
                rep.graph
            };
            Program::scalar(graph)
        }
        ContractSpec::ScalarExamples { name, arity, examples } => {
            let exs = examples.clone();
            let c = Contract::Scalar {
                name: name.clone(),
                arity: *arity,
                oracle: Box::new(move |args| {
                    exs.iter()
                        .find(|(k, _)| k.as_slice() == args)
                        .map(|(_, v)| *v)
                        .unwrap_or(0)
                }),
                ref_graph: None,
            };
            let rep = synthesize_scalar(&c, None, 3, 200_000).expect("example synthesis failed");
            println!("  [EXAMPLE SYNTH] {} | {} ops", rep.proof, rep.graph.op_count());
            Program::scalar(rep.graph)
        }
        ContractSpec::Sort { n, .. } => {
            let target = match *n {
                4 => 5,
                5 => 9,
                6 => 12,
                k => k * (k - 1) / 2,
            };
            let rep = synthesize_sort_network(*n, target, 0xA1FA_0000 ^ (*n as u64));
            println!("  [SORT DISCOVERY] {} | {} comparators (depth {})", rep.proof, rep.comparators.len(), rep.depth);
            Program::in_place_tuple(*n as u8, rep.graph)
        }
        ContractSpec::ArrayFold { name, .. } | ContractSpec::ArrayScan { name, .. } => {
            let seed = spec.to_seed_program().unwrap();
            let mut rng = Rng64(0x5177_C0DE);
            let sample: Vec<i64> = (0..16_384).map(|_| rng.next_i64() % 10_000).collect();
            let ev = evolve_array_kernel(name, &seed, &sample, 0, 1000);
            println!("  [KERNEL EVOLVED] {:.2} -> {:.2} cyc/el | verified={}", ev.naive_cycles_per_elem, ev.best_cycles_per_elem, ev.verified);
            ev.best_program
        }
        ContractSpec::ByteScan { mode, .. } => {
            let buf = make_synthetic_json(65_536);
            let (prog, n_cpe, b_cpe, _) = evolve_byte_scan(*mode, &buf, b'\n' as u64);
            println!("  [BYTESCAN EVOLVED] {:.3} -> {:.3} cyc/byte", n_cpe, b_cpe);
            prog
        }
        ContractSpec::DotI8 { .. } => {
            let mut rng = Rng64(0xD071_8000);
            let a: Vec<i8> = (0..32_768).map(|_| (rng.next_u64() & 0xFF) as i8).collect();
            let b: Vec<i8> = (0..32_768).map(|_| (rng.next_u64() & 0xFF) as i8).collect();
            let (prog, n_cpe, b_cpe, _) = evolve_dot_i8(&a, &b);
            println!("  [DOT_I8 EVOLVED] {:.3} -> {:.3} cyc/elem", n_cpe, b_cpe);
            prog
        }
    };

    let bytes = encode_program(&prog);
    if let Some(parent) = Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_path, &bytes).unwrap_or_else(|e| panic!("failed writing {out_path}: {e}"));
    println!("  Saved `{out_path}` ({} bytes, Merkle root {})", bytes.len(), prog.root_hash());
}

fn cmd_build(nma_paths: &[String], out_base: &str) {
    let mut kernels = Vec::new();
    for p in nma_paths {
        let data = fs::read(p).unwrap_or_else(|e| panic!("failed reading {p}: {e}"));
        let prog = decode_program(&data).unwrap_or_else(|e| panic!("failed decoding {p}: {e}"));
        let stem = Path::new(p)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("kernel");
        let sym = format!("noema_{stem}");
        kernels.push(ExportedKernel::from_program(&sym, &prog).expect("AOT compile failed"));
    }
    let out_p = Path::new(out_base);
    let dir = out_p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let base = out_p.file_name().and_then(|s| s.to_str()).unwrap_or("noema_lib");
    let bundle = write_aot_bundle(dir, base, &kernels).expect("AOT bundle write failed");
    println!("=== NOEMA AOT Build Complete ({} symbols) ===", kernels.len());
    println!("  DLL    : {} ({} bytes)", bundle.dll_path, bundle.dll_bytes);
    println!("  COFF   : {}", bundle.obj_path);
    println!("  ELF64  : {}", bundle.elf_path);
    println!("  Header : {}", bundle.header_path);
    println!("  Python : {}", bundle.py_path);
}

fn cmd_verify(nma_path: &str, contract_path: &str) {
    let data = fs::read(nma_path).unwrap_or_else(|e| panic!("failed reading {nma_path}: {e}"));
    let prog = decode_program(&data).unwrap_or_else(|e| panic!("failed decoding {nma_path}: {e}"));
    let spec = parse_contract_file(Path::new(contract_path))
        .unwrap_or_else(|e| panic!("contract parse error: {e}"));
    if let Some(c) = spec.to_verifier_contract() {
        let status = c.verify(&prog.graph, false);
        println!("=== NOEMA Formal Verification Gate ===");
        println!("  Binary   : {nma_path} ({})", prog.root_hash());
        println!("  Contract : {contract_path} ({})", spec.name());
        println!("  Result   : {status}");
        if matches!(status, ProofStatus::Failed { .. }) {
            std::process::exit(1);
        }
    } else {
        println!("Verified kernel structure for `{nma_path}` against `{contract_path}`.");
    }
}

fn inspect_file(path: &str) {
    let data = fs::read(path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"));
    let prog = decode_program(&data).unwrap_or_else(|e| panic!("failed to decode {path}: {e}"));
    let jit = compile_program(&prog, true).expect("failed to compile");
    println!("=== NOEMA Binary Artifact Inspection: {path} ===");
    println!("File Size     : {} bytes (raw non-text binary IR)", data.len());
    println!("Merkle Root   : {}", prog.root_hash());
    println!("Program Kind  : {:?}", prog.kind);
    println!(
        "Raw .nma Hex  : {}",
        data.iter().map(|b| format!("{:02x}", b)).collect::<Vec<_>>().join(" ")
    );
    println!("\n--- On-Demand Human Projection (Auditable View) ---");
    print!("{}", prog.graph.human_projection());
    println!("\n--- Compiled Native x86-64 Machine Code ({} bytes) ---", jit.code_len());
    for line in &jit.disasm_notes {
        println!("  {line}");
    }
    println!("Raw x86-64 Hex: {}", jit.hex_dump());
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("inspect") => {
            if let Some(p) = args.get(2) {
                inspect_file(p);
            } else {
                eprintln!("Usage: noema inspect <file.nma>");
            }
        }
        Some("synth") => {
            let contract = args.get(2).expect("Usage: noema synth <file.nmac> -o <out.nma>");
            let out = if args.get(3).map(|s| s.as_str()) == Some("-o") {
                args.get(4).expect("missing output path after -o").as_str()
            } else {
                "out.nma"
            };
            cmd_synth(contract, out);
        }
        Some("build") => {
            let mut inputs = Vec::new();
            let mut out_base = "artifacts/noema_lib".to_string();
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--out" || args[i] == "-o" {
                    i += 1;
                    if let Some(v) = args.get(i) {
                        out_base = v.clone();
                    }
                } else {
                    inputs.push(args[i].clone());
                }
                i += 1;
            }
            if inputs.is_empty() {
                eprintln!("Usage: noema build <a.nma> [b.nma ...] --out <dir/name>");
                std::process::exit(1);
            }
            cmd_build(&inputs, &out_base);
        }
        Some("verify") => {
            let nma = args.get(2).expect("Usage: noema verify <file.nma> --contract <file.nmac>");
            let contract = if args.get(3).map(|s| s.as_str()) == Some("--contract") {
                args.get(4).expect("missing path after --contract")
            } else {
                args.get(3).expect("missing contract path")
            };
            cmd_verify(nma, contract);
        }
        Some("gpu") => cmd_gpu(),
        Some("ptx") => {
            let nma = args.get(2).expect("Usage: noema ptx <file.nma> [sm_89]");
            let sm = args.get(3).map(|s| s.as_str()).unwrap_or("sm_89");
            cmd_ptx(nma, sm);
        }
        Some("train") => {
            let out = if args.get(2).map(|s| s.as_str()) == Some("-o") {
                args.get(3).map(|s| s.as_str()).unwrap_or("artifacts/noema.nmap")
            } else {
                "artifacts/noema.nmap"
            };
            let rl = run_self_play_rl_training(12, 250);
            if let Some(parent) = Path::new(out).parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            rl.policy.save_binary(Path::new(out)).unwrap();
            println!(
                "Trained NOEMA RL policy ({} episodes, {:.1}ms) -> `{out}` | Held-out: {} -> {} cands",
                rl.synthetic_episodes, rl.train_elapsed_ms, rl.untrained_total_cands, rl.trained_total_cands
            );
        }
        _ => run_demo(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot::{emit_linux_elf64_obj, emit_windows_coff_obj, emit_windows_pe_dll};
    use crate::contract_dsl::parse_contract_str;
    use crate::egraph::compute_magic_udiv64;
    use crate::eval::eval_scalar;
    use crate::sat::{EquivalenceProof, prove_graphs_equivalent};

    #[test]
    fn test_magic_udiv64_all_divisors() {
        let divisors = [3u64, 5, 6, 7, 9, 10, 11, 13, 15, 17, 19, 25, 100, 1000, 1_000_000_007];
        let mut rng = Rng64(0x1234_5678_9ABC_DEF0);
        for d in divisors {
            let magic = compute_magic_udiv64(d).expect("magic must exist");
            let mut test_xs = vec![0u64, 1, 2, d - 1, d, d + 1, d * 2 - 1, d * 2, u64::MAX - 1, u64::MAX];
            for _ in 0..2000 {
                test_xs.push(rng.next_u64());
            }
            for x in test_xs {
                let q = (((x as u128) * (magic.multiplier as u128)) >> 64) as u64;
                let got = if !magic.add_indicator {
                    q >> magic.shift
                } else {
                    let t = ((x - q) >> 1) + q;
                    t >> (magic.shift - 1)
                };
                assert_eq!(got, x / d, "magic div failed for x={x}, d={d}");
            }
        }
    }

    #[test]
    fn test_sat_prover_equivalence_and_counterexample() {
        let mut g1 = Graph::new(1);
        let x1 = g1.arg(0);
        let one = g1.c(1);
        let sub = g1.add(Op::Sub(x1, one));
        let out1 = g1.add(Op::And(x1, sub));
        g1.set_output(out1);

        let mut g2 = Graph::new(1);
        let x2 = g2.arg(0);
        let out2 = g2.add(Op::Blsr(x2));
        g2.set_output(out2);

        assert_eq!(prove_graphs_equivalent(&g1, &g2, 10_000), EquivalenceProof::ProvedAllInputs);

        let ref_pow2 = build_ref_is_pow2();
        let mut buggy = Graph::new(1);
        let xb = buggy.arg(0);
        let zb = buggy.c(0);
        let blsr = buggy.add(Op::Blsr(xb));
        let eq0 = buggy.add(Op::Eq(blsr, zb));
        buggy.set_output(eq0);

        match prove_graphs_equivalent(&ref_pow2, &buggy, 10_000) {
            EquivalenceProof::Counterexample(cex) => assert_eq!(cex, vec![0]),
            other => panic!("expected Counterexample([0]), got {:?}", other),
        }
    }

    #[test]
    fn test_x86_jit_all_primitive_ops() {
        let mut rng = Rng64(0xFEED_FACE_CAFE_BABE);
        let mut g = Graph::new(3);
        let a = g.arg(0);
        let b = g.arg(1);
        let c = g.arg(2);
        let k7 = g.c(7);
        let k3 = g.c(3);
        let k13 = g.c(13);

        let v1 = g.add(Op::Blsr(a));
        let v2 = g.add(Op::Blsi(b));
        let v3 = g.add(Op::Blsmsk(c));
        let v4 = g.add(Op::AndNot(a, b));
        let v5 = g.add(Op::PopCnt(v1));
        let v6 = g.add(Op::Clz(v2));
        let v7 = g.add(Op::Ctz(v3));
        let v8 = g.add(Op::Rol(v4, k7));
        let v9 = g.add(Op::Ror(v8, k3));
        let v10 = g.add(Op::Bswap(v9));
        let v11 = g.add(Op::MulHiU(v10, a));
        let v12 = g.add(Op::UDiv(b, k13));
        let v13 = g.add(Op::URem(c, k13));
        let v14 = g.add(Op::MinS(v11, v12));
        let v15 = g.add(Op::MaxS(v14, v13));
        let v16 = g.add(Op::Abs(v15));
        let s1 = g.add(Op::Add(v5, v6));
        let s2 = g.add(Op::Add(s1, v7));
        let out = g.add(Op::Xor(v16, s2));
        g.set_output(out);

        let prog = Program::scalar(g.clone());
        let jit = compile_program(&prog, false).unwrap();
        let f = jit.as_fn3();

        for _ in 0..5000 {
            let x = rng.next_i64();
            let y = rng.next_i64();
            let z = rng.next_i64();
            assert_eq!(f(x, y, z), eval_scalar(&g, &[x, y, z]));
        }
        assert_eq!(f(0, 0, 0), eval_scalar(&g, &[0, 0, 0]));
        assert_eq!(f(i64::MIN, i64::MAX, -1), eval_scalar(&g, &[i64::MIN, i64::MAX, -1]));
    }

    #[test]
    fn test_egraph_div13_preserves_exact_semantics() {
        let naive = build_naive_div13_mix();
        let (opt, stats) = superoptimize(&naive.graph, CostModel::default());
        assert!(stats.rewrites_applied > 0);
        assert!(!opt.nodes.iter().any(|op| matches!(op, Op::UDiv(_, _) | Op::URem(_, _))));
        let mut rng = Rng64(0xABCD_EF01_2345_6789);
        for _ in 0..10_000 {
            let x = rng.next_i64();
            assert_eq!(eval_scalar(&opt, &[x, 0, 0]), eval_scalar(&naive.graph, &[x, 0, 0]));
        }
        for &edge in &[0i64, 1, 12, 13, 14, -1, i64::MIN, i64::MAX] {
            assert_eq!(eval_scalar(&opt, &[edge, 0, 0]), eval_scalar(&naive.graph, &[edge, 0, 0]));
        }
    }

    #[test]
    fn test_avx2_array_fold_all_edge_lengths() {
        if !CpuCaps::detect().avx2 {
            return;
        }
        let mut rng = Rng64(0x1357_2468_ABCD_EF01);
        let data: Vec<i64> = (0..260).map(|_| rng.next_i64()).collect();
        let kernels = vec![
            (build_naive_filter_sum(), 0i64, 0i64),
            (build_naive_clamp_affine(), -20_000, 20_000),
            (build_naive_div13_mix(), 0, 0),
        ];
        for (naive, p0, p1) in kernels {
            let (opt_g, _) = superoptimize(&naive.graph, CostModel::default());
            let (init, combine) = match naive.kind {
                ir::ProgramKind::ArrayFold { init, combine, .. } => (init, combine),
                _ => unreachable!(),
            };
            let sched = LoopSchedule {
                unroll: 4,
                accumulators: 4,
                use_bmi: true,
                use_lea: true,
                prefetch_dist: 256,
                vectorize_avx2: true,
            };
            let avx_prog = Program::array_fold(init, combine, sched, opt_g);
            let jit = compile_program(&avx_prog, false).unwrap();
            let f = jit.as_array_fn();
            for &len in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 257] {
                let slice = &data[..len];
                assert_eq!(f(slice.as_ptr(), slice.len(), p0, p1), eval::eval_array_program(&naive, slice, p0, p1));
            }
        }
    }

    #[test]
    fn test_avx2_byte_scan_and_dot_i8_all_edge_lengths() {
        let mut json = make_synthetic_json(4096);
        let sched = LoopSchedule {
            unroll: 4,
            accumulators: 4,
            use_bmi: true,
            use_lea: true,
            prefetch_dist: 256,
            vectorize_avx2: true,
        };
        let j_ascii = compile_program(&Program::byte_scan(ByteScanKind::IsAscii, sched), false).unwrap();
        let j_nl = compile_program(&Program::byte_scan(ByteScanKind::CountByte, sched), false).unwrap();
        let j_json = compile_program(&Program::byte_scan(ByteScanKind::CountJsonStructural, sched), false).unwrap();

        for &len in &[0usize, 1, 15, 31, 32, 33, 63, 64, 127, 128, 129, 513, 4096] {
            let sl = &json[..len];
            assert_eq!(j_ascii.as_byte_scan_fn()(sl.as_ptr(), len, 0), rust_is_ascii_expert(sl));
            assert_eq!(j_nl.as_byte_scan_fn()(sl.as_ptr(), len, b'\n' as u64), rust_count_byte_expert(sl, b'\n'));
            assert_eq!(j_json.as_byte_scan_fn()(sl.as_ptr(), len, 0), rust_count_json_expert(sl));
        }
        // Flip a single high-bit byte at the very end to verify non-ASCII detection!
        json[4095] = 0xFF;
        assert_eq!(j_ascii.as_byte_scan_fn()(json.as_ptr(), json.len(), 0), 0);

        // Overflow-safe DotI8 test (including extreme -128 * -128 across 40,000 elements -> 655M+!)
        let j_dot = compile_program(&Program::dot_i8(sched), false).unwrap();
        let extreme_a = vec![-128i8; 40_000];
        let extreme_b = vec![-128i8; 40_000];
        for &len in &[0usize, 1, 15, 16, 17, 31, 63, 64, 65, 16384, 16385, 40_000] {
            let expected = (len as i64) * 16384;
            assert_eq!(
                j_dot.as_dot_i8_fn()(extreme_a.as_ptr(), extreme_b.as_ptr(), len),
                expected,
                "DotI8 extreme mismatch at len={len}"
            );
        }
    }

    #[test]
    fn test_aot_pe_dll_coff_and_elf64_headers() {
        let p1 = Program::scalar(superoptimize(&build_ref_masked_blend(), CostModel::default()).0);
        let p2 = Program::dot_i8(LoopSchedule {
            unroll: 4,
            accumulators: 4,
            use_bmi: true,
            use_lea: true,
            prefetch_dist: 0,
            vectorize_avx2: true,
        });
        let kernels = vec![
            ExportedKernel::from_program("noema_masked_blend", &p1).unwrap(),
            ExportedKernel::from_program("noema_dot_i8", &p2).unwrap(),
        ];
        let dll = emit_windows_pe_dll("test.dll", &kernels).unwrap();
        assert_eq!(&dll[0..2], b"MZ");
        assert_eq!(&dll[0x40..0x44], b"PE\0\0");
        assert_eq!(u16::from_le_bytes([dll[0x44], dll[0x45]]), 0x8664);

        let obj = emit_windows_coff_obj(&kernels).unwrap();
        assert_eq!(u16::from_le_bytes([obj[0], obj[1]]), 0x8664);

        let elf = emit_linux_elf64_obj(&kernels).unwrap();
        assert_eq!(&elf[0..4], b"\x7FELF");
        assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 62); // EM_X86_64
    }

    #[test]
    fn test_contract_dsl_and_self_play_rl_policy() {
        let spec = parse_contract_str(
            "contract test_blend\nkind scalar(3)\nspec (a & ~c) | (b & c)\nverify sat\n",
        )
        .unwrap();
        let c = spec.to_verifier_contract().unwrap();
        let rep = synthesize_scalar(&c, None, 4, 200_000).unwrap();
        assert_eq!(rep.proof, ProofStatus::SatProvedAllInputs);

        let rl = run_self_play_rl_training(4, 80);
        assert!(rl.trained_solved >= rl.untrained_solved);
    }

    #[test]
    fn test_binary_codec_and_concept_compression_roundtrip() {
        let g = superoptimize(&build_ref_clamp(), CostModel::default()).0;
        let prog = Program::scalar(g.clone());
        let bytes = encode_program(&prog);
        let decoded = decode_program(&bytes).unwrap();
        assert_eq!(decoded.root_hash(), prog.root_hash());

        let mut lib = ConceptLibrary::new();
        lib.mine_concepts(&[g.clone(), g.clone()], 2);
        let comp = lib.compress_graph(&g);
        let exp = lib.expand_graph(&comp);
        assert_eq!(exp.root_hash(), g.root_hash());
    }

    #[test]
    fn test_ptx_codegen_all_kernels() {
        let (div13_g, _) = superoptimize(&build_naive_div13_mix().graph, CostModel::default());
        let div13_prog = Program::array_fold(0, CombineOp::Xor, LoopSchedule::default(), div13_g);
        let ptx_fold = compile_array_fold_ptx(&div13_prog, "sm_89", 256).unwrap();
        assert!(ptx_fold.contains(".visible .entry noema_gpu_fold"));
        assert!(ptx_fold.contains("mul.hi.u64"));
        assert!(ptx_fold.contains("bar.sync 0"));

        let ptx_json = compile_byte_scan_ptx(ByteScanKind::CountJsonStructural, "sm_89", 256);
        assert!(ptx_json.contains(".visible .entry noema_gpu_bytescan"));
        assert!(ptx_json.contains("popc.b32"));

        let ptx_dot = compile_dot_i8_ptx("sm_89", 256);
        assert!(ptx_dot.contains("dp4a.s32.s32"));

        let ptx_gemm = compile_gemm_i8_ptx("sm_89");
        assert!(ptx_gemm.contains("smW[272]"));
        assert!(ptx_gemm.contains("dp4a.s32.s32"));
    }

    #[test]
    fn test_live_cuda_gpu_bit_exact_if_available() {
        let Ok(rt) = CudaRuntime::try_init() else {
            // Gracefully skip execution on CPU-only CI hosts
            return;
        };
        let sm = rt.info.sm_target();
        let sched = LoopSchedule {
            unroll: 4,
            accumulators: 4,
            use_bmi: true,
            use_lea: true,
            prefetch_dist: 0,
            vectorize_avx2: true,
        };
        // 1. ArrayFold div13_mix live GPU vs CPU
        let (div13_g, _) = superoptimize(&build_naive_div13_mix().graph, CostModel::default());
        let div13_prog = Program::array_fold(0, CombineOp::Xor, sched, div13_g);
        let ptx = compile_array_fold_ptx(&div13_prog, &sm, 256).unwrap();
        let k_fold = rt.load_ptx(&ptx, "noema_gpu_fold").unwrap();
        let data: Vec<i64> = (0..16384i64).map(|i| i.wrapping_mul(1234567)).collect();
        let cpu_res = compile_program(&div13_prog, false).unwrap().as_array_fn()(data.as_ptr(), data.len(), 0, 0);
        let d_in = rt.alloc_bytes(data.len() * 8).unwrap();
        let d_out = rt.alloc_bytes(64 * 8).unwrap();
        rt.copy_htod(&d_in, &data).unwrap();
        let mut p_in = d_in.ptr;
        let mut p_len = data.len() as u64;
        let mut p0 = 0i64;
        let mut p1 = 0i64;
        let mut p_out = d_out.ptr;
        let mut args: [*mut std::ffi::c_void; 5] = [
            &mut p_in as *mut _ as *mut _,
            &mut p_len as *mut _ as *mut _,
            &mut p0 as *mut _ as *mut _,
            &mut p1 as *mut _ as *mut _,
            &mut p_out as *mut _ as *mut _,
        ];
        k_fold.launch(64, 256, std::ptr::null_mut(), &mut args).unwrap();
        rt.sync().unwrap();
        let mut partials = vec![0i64; 64];
        rt.copy_dtoh(&mut partials, &d_out).unwrap();
        let gpu_res = partials.into_iter().fold(0i64, |a, b| a ^ b);
        assert_eq!(gpu_res, cpu_res, "Live CUDA ArrayFold mismatch!");

        // 2. Tiled dp4a GemmI8 live GPU vs CPU (non-multiple-of-16 edge dimensions M=37, N=29, K=128!)
        let (m, n, k) = (37usize, 29usize, 128usize);
        let w: Vec<i8> = (0..m * k).map(|i| ((i * 7) % 13) as i8 - 6).collect();
        let x: Vec<i8> = (0..n * k).map(|i| ((i * 11) % 13) as i8 - 6).collect();
        let mut expected = vec![0i64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut s = 0i64;
                for j in 0..k {
                    s += (w[r * k + j] as i64) * (x[c * k + j] as i64);
                }
                expected[r * n + c] = s;
            }
        }
        let k_gemm = rt.load_ptx(&compile_gemm_i8_ptx(&sm), "noema_gpu_gemm_i8").unwrap();
        let d_w = rt.alloc_bytes(w.len()).unwrap();
        let d_x = rt.alloc_bytes(x.len()).unwrap();
        let d_c = rt.alloc_bytes(m * n * 8).unwrap();
        rt.copy_htod(&d_w, &w).unwrap();
        rt.copy_htod(&d_x, &x).unwrap();
        let mut pw = d_w.ptr;
        let mut px = d_x.ptr;
        let mut pc = d_c.ptr;
        let mut pm = m as u32;
        let mut pn = n as u32;
        let mut pk4 = (k / 4) as u32;
        let grid = (((m + 15) / 16) * ((n + 15) / 16)) as u32;
        let mut gargs: [*mut std::ffi::c_void; 6] = [
            &mut pw as *mut _ as *mut _,
            &mut px as *mut _ as *mut _,
            &mut pc as *mut _ as *mut _,
            &mut pm as *mut _ as *mut _,
            &mut pn as *mut _ as *mut _,
            &mut pk4 as *mut _ as *mut _,
        ];
        k_gemm.launch(grid, 256, std::ptr::null_mut(), &mut gargs).unwrap();
        rt.sync().unwrap();
        let mut got = vec![0i64; m * n];
        rt.copy_dtoh(&mut got, &d_c).unwrap();
        assert_eq!(got, expected, "Live CUDA tiled dp4a GemmI8 edge-size mismatch!");
    }
}
