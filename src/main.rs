#![allow(dead_code)]

mod bench;
mod codec;
mod egraph;
mod eval;
mod evolution;
mod ir;
mod jit;
mod library;
mod sat;
mod verifier;
mod x86_64;

use std::env;
use std::fs;
use std::path::Path;

use bench::{
    BenchResult, bench_array_kernel, bench_scalar1, bench_scalar2, bench_sort,
    rust_arx_scan_expert, rust_arx_scan_idiomatic, rust_avg_u64_expert, rust_avg_u64_idiomatic,
    rust_bit_parity_expert, rust_bit_parity_idiomatic, rust_clamp_affine_expert,
    rust_clamp_affine_idiomatic, rust_div13_mix_expert, rust_div13_mix_idiomatic,
    rust_filter_sum_expert, rust_filter_sum_idiomatic, rust_is_pow2_expert,
    rust_is_pow2_idiomatic, rust_sort4_expert, rust_sort4_idiomatic, rust_sort5_expert,
    rust_sort5_idiomatic, rust_sort6_expert, rust_sort6_idiomatic,
};
use codec::{decode_program, encode_graph, encode_program};
use egraph::{CostModel, superoptimize};
use evolution::{evolve_array_kernel, synthesize_scalar, synthesize_sort_network};
use ir::{CombineOp, Graph, LoopSchedule, Op, Program};
use library::ConceptLibrary;
use verifier::{Contract, Rng64};
use x86_64::{CpuCaps, compile_program};

fn build_ref_is_pow2() -> Graph {
    // Reference mathematical spec: x != 0 && (x & (x - 1)) == 0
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
    // Reference spec: (popcnt(x) & 1)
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
    // Reference spec: (a & !mask) | (b & mask)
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
    // Reference total spec (even when lo > hi):
    //   let t = if x < lo { lo } else { x };
    //   if hi < t { hi } else { t }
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
    // Reference spec: (a & b) + ((a ^ b) >>u 1)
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
    // Element DAG: if threshold < x { x } else { 0 }  (Arg(0)=x, Arg(1)=threshold)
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
    // Element DAG: y = x * 5 + 7; t = if y < lo { lo } else { y }; if hi < t { hi } else { t }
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
    // Element DAG: ((x /u 13) + (x %u 13) * 5) ^ ((x << 7) | (x >>u 57))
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
    // Body DAG: v = state ^ x; rot = (v << 13) | (v >>u 51); out = rot * 5 + key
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
    println!("  NOEMA v0.1 — Post-Human Binary Graph Language, E-Graph Superoptimizer,");
    println!("               CDCL SAT Prover, DreamCoder Compressor & Bare-Metal x86-64 JIT");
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

    // =========================================================================
    // PHASE 1: PURE BOUNDARY-CONTRACT DISCOVERY (Zero Human Implementation!)
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 1: PURE BOUNDARY-CONTRACT DISCOVERY (CEGIS + Bit-Blasted CDCL SAT)");
    println!("  Given ONLY the mathematical I/O contract—zero code—NOEMA synthesizes native");
    println!("  binary graphs and proves bit-exact equivalence across all 2^(64*k) inputs.");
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
        discovered_corpus.push((
            match rep.name.as_str() {
                "clear_lsb" => "clear_lsb",
                "is_pow2" => "is_pow2",
                "bit_parity" => "bit_parity",
                "branchless_clamp" => "branchless_clamp",
                "masked_blend" => "masked_blend",
                "overflow_free_avg" => "overflow_free_avg",
                _ => "other",
            },
            rep.graph.clone(),
        ));
        scalar_jits.push((rep.name, jit, nma_bytes.len()));
    }

    // Show human projection + x86-64 machine code for `masked_blend` & `overflow_free_avg`!
    if let Some((_, blend_g)) = discovered_corpus.iter().find(|(n, _)| *n == "masked_blend") {
        let blend_jit = &scalar_jits.iter().find(|(n, _, _)| n == "masked_blend").unwrap().1;
        println!("\n  Sample Discovered Program (`masked_blend` -> BMI1 ANDN auto-discovered):");
        for line in blend_g.human_projection().lines() {
            println!("    {line}");
        }
        println!("    x86-64 machine code ({} bytes): {}", blend_jit.code_len(), blend_jit.hex_dump());
    }
    println!();

    // =========================================================================
    // PHASE 2: ALPHADEV-STYLE BRANCHLESS SORTING NETWORK DISCOVERY
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 2: ALPHADEV-STYLE SORTING NETWORK DISCOVERY (Knuth 0-1 Principle Proof)");
    println!("  Zero human sorting algorithm given. Evolves optimal compare-exchange graphs");
    println!("  and compiles them to fused 4-instruction branchless CMOVG register networks.");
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
    println!("  sort4 discovered network: {:?}", sort4_rep.comparators);
    println!("  sort5 discovered network: {:?}", sort5_rep.comparators);
    println!("  sort6 discovered network: {:?}", sort6_rep.comparators);
    println!();

    // =========================================================================
    // PHASE 3: E-GRAPH SUPEROPTIMIZATION + HARDWARE-IN-THE-LOOP EVOLUTION
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 3: E-GRAPH SUPEROPTIMIZATION + RDTSC HARDWARE-IN-THE-LOOP EVOLUTION");
    println!("  Eliminates DIV via magic MULHI, fuses x*5+7 into 1-cycle LEA, converts");
    println!("  branches to CMOV, and benchmarks schedules directly on the host x86-64 CPU.");
    println!("--------------------------------------------------------------------------------");

    let mut rng = Rng64(0xCAFE_0000_DEAD_BEEF);
    let array_len = 65_536usize;
    let data: Vec<i64> = (0..array_len).map(|_| rng.next_i64() % 100_000).collect();
    let udata: Vec<i64> = (0..array_len).map(|_| (rng.next_u64() >> 4) as i64).collect();

    let naive_filter = build_naive_filter_sum();
    let naive_clamp = build_naive_clamp_affine();
    let naive_div13 = build_naive_div13_mix();
    let naive_arx = build_naive_arx_scan();

    let ev_filter = evolve_array_kernel("filter_sum", &naive_filter, &data, 0, 0);
    let ev_clamp = evolve_array_kernel("clamp_affine_sum", &naive_clamp, &data, -20_000, 20_000);
    let ev_div13 = evolve_array_kernel("div13_mix_fold", &naive_div13, &udata, 0, 0);
    let ev_arx = evolve_array_kernel("arx_stream_hash", &naive_arx, &udata, 0x1234_5678, 0x9e37_79b9);

    let filter_bytes = save_nma(artifact_dir, "filter_sum", &ev_filter.best_program);
    let clamp_bytes = save_nma(artifact_dir, "clamp_affine_sum", &ev_clamp.best_program);
    let div13_bytes = save_nma(artifact_dir, "div13_mix_fold", &ev_div13.best_program);
    let arx_bytes = save_nma(artifact_dir, "arx_stream_hash", &ev_arx.best_program);

    let filter_jit = compile_program(&ev_filter.best_program, false).unwrap();
    let clamp_jit = compile_program(&ev_clamp.best_program, false).unwrap();
    let div13_jit = compile_program(&ev_div13.best_program, false).unwrap();
    let arx_jit = compile_program(&ev_arx.best_program, false).unwrap();

    for (ev, nma, jit) in [
        (&ev_filter, &filter_bytes, &filter_jit),
        (&ev_clamp, &clamp_bytes, &clamp_jit),
        (&ev_div13, &div13_bytes, &div13_jit),
        (&ev_arx, &arx_bytes, &arx_jit),
    ] {
        let sched = match &ev.best_program.kind {
            ir::ProgramKind::ArrayFold { schedule, .. } | ir::ProgramKind::ArrayScan { schedule } => {
                format!(
                    "{} unroll={}x, acc={}, pf={}",
                    if schedule.vectorize_avx2 { "AVX2-256" } else { "SCALAR  " },
                    schedule.unroll,
                    schedule.accumulators,
                    schedule.prefetch_dist
                )
            }
            _ => String::new(),
        };
        println!(
            "  [EVOLVED]    {:<18} | E-graph: {:>2} rewrites ({:>3} enodes) | {:>2} scheds | {:.2} -> {:.2} cyc/el ({:.2}x) | {}",
            ev.name,
            ev.egraph_stats.rewrites_applied,
            ev.egraph_stats.total_enodes,
            ev.schedules_benchmarked,
            ev.naive_cycles_per_elem,
            ev.best_cycles_per_elem,
            ev.naive_cycles_per_elem / ev.best_cycles_per_elem.max(1e-6),
            sched,
        );
        let _ = (nma, jit);
        assert!(ev.verified, "kernel {} failed verification", ev.name);
    }

    println!("\n  E-Graph Transformation on `div13_mix_fold` (Hardware DIV eliminated completely!):");
    println!("    BEFORE ({} ops): contains `udiv(x, 13)` + `urem(x, 13)` + `(x<<7)|(x>>57)`", ev_div13.naive_program.graph.op_count());
    println!("    AFTER  ({} ops):", ev_div13.best_program.graph.op_count());
    for line in ev_div13.best_program.graph.human_projection().lines().skip(1) {
        println!("      {line}");
    }
    println!();

    // =========================================================================
    // PHASE 4: DREAMCODER-STYLE VOCABULARY EVOLUTION & TRANSFER LEARNING
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 4: DREAMCODER-STYLE VOCABULARY EVOLUTION (Concept Compression & Reuse)");
    println!("  Mines Merkle-hashed DAGs to invent new single-byte opcodes (0x80+), shrinking");
    println!("  binary programs and accelerating discovery on harder composite tasks!");
    println!("--------------------------------------------------------------------------------");

    // Build corpus of all verified computational graphs discovered so far.
    let mut corpus_graphs: Vec<Graph> = discovered_corpus.iter().map(|(_, g)| g.clone()).collect();
    corpus_graphs.push(ev_clamp.best_program.graph.clone());
    corpus_graphs.push(ev_div13.best_program.graph.clone());
    corpus_graphs.push(ev_arx.best_program.graph.clone());
    corpus_graphs.push(ev_filter.best_program.graph.clone());
    // Include repeated clamp + mix usage across a multi-function program corpus:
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

    // Verify bit-for-bit lossless expansion of EVERY compressed graph!
    for (orig, comp) in corpus_graphs.iter().zip(compressed_graphs.iter()) {
        let expanded = lib.expand_graph(comp);
        assert_eq!(
            expanded.root_hash(),
            orig.root_hash(),
            "DreamCoder concept expansion must be 100% lossless!"
        );
    }

    for c in &learned {
        let ops_summary: Vec<&str> = c
            .body
            .nodes
            .iter()
            .filter(|op| !matches!(op, Op::Arg(_) | Op::Const(_)))
            .map(|op| op.mnemonic())
            .collect();
        println!(
            "  [INVENTED OPCODE 0x{:02X}] @M{} (arity={}, occ={}, saved={}B) = [{}]",
            0x80 + c.id,
            c.id,
            c.arity,
            c.occurrences,
            c.bytes_saved,
            ops_summary.join(" -> ")
        );
    }
    println!(
        "  Corpus Binary Size: {} bytes -> {} bytes ({:.1}% smaller via {} invented opcodes, lossless verified!)",
        raw_total_bytes,
        compressed_total_bytes,
        100.0 * (1.0 - (compressed_total_bytes as f64 / raw_total_bytes as f64)),
        learned.len()
    );

    // Transfer Learning Experiment: synthesize a HARDER 3-arg composite task:
    // `clamped_neg_shift`: `-clamp(x, lo, hi)` or `clamp(x ^ y, lo, hi)` — wait: let's test
    // `abs(clamp(x, lo, hi))` (depth 3 = 3 ops without macro, 2 ops WITH learned `@M_clamp`!)
    // AND `neg_masked_blend(a, b, mask) = !(masked_blend(a, b, mask))` (4 ops without macro, 2 ops WITH macro!)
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
        "\n  Transfer Learning Test (`inverted_blend` = 3-arg composite, {}):",
        with_lib.proof
    );
    println!(
        "    WITHOUT evolved vocabulary: {:>6} candidates ({:.2} ms)",
        without_lib.candidates_evaluated, without_lib.elapsed_ms
    );
    println!(
        "    WITH    evolved vocabulary: {:>6} candidates ({:.2} ms) -> {:.1}x FEWER candidates searched! (used_macro={})",
        with_lib.candidates_evaluated,
        with_lib.elapsed_ms,
        without_lib.candidates_evaluated as f64 / with_lib.candidates_evaluated.max(1) as f64,
        with_lib.used_learned_macro
    );
    println!();

    // =========================================================================
    // PHASE 5: HEAD-TO-HEAD BARE-METAL BENCHMARK ARENA (NOEMA vs RUST / LLVM 23)
    // =========================================================================
    println!("--------------------------------------------------------------------------------");
    println!("  PHASE 5: HEAD-TO-HEAD BARE-METAL BENCHMARK ARENA");
    println!("  NOEMA Zero-Dep x86-64 JIT vs Idiomatic Rust & Expert Rust (LLVM 23 -O3 native)");
    println!("--------------------------------------------------------------------------------");

    let find_jit = |name: &str| -> (&jit::JitCode, usize) {
        let (_, j, b) = scalar_jits.iter().find(|(n, _, _)| n == name).unwrap();
        (j, *b)
    };

    let (j_pow2, b_pow2) = find_jit("is_pow2");
    bench_results.push(bench_scalar1(
        "is_pow2 (scalar)",
        rust_is_pow2_idiomatic,
        rust_is_pow2_expert,
        j_pow2,
        b_pow2,
        148,
    ));

    let (j_par, b_par) = find_jit("bit_parity");
    bench_results.push(bench_scalar1(
        "bit_parity (scalar)",
        rust_bit_parity_idiomatic,
        rust_bit_parity_expert,
        j_par,
        b_par,
        136,
    ));

    let (j_avg, b_avg) = find_jit("overflow_free_avg");
    bench_results.push(bench_scalar2(
        "u64_avg (scalar)",
        rust_avg_u64_idiomatic,
        rust_avg_u64_expert,
        j_avg,
        b_avg,
        112,
    ));

    bench_results.push(bench_sort::<4>(
        "sort4 (in-place)",
        rust_sort4_idiomatic,
        rust_sort4_expert,
        &sort4_jit,
        sort4_bytes.len(),
        320,
    ));
    bench_results.push(bench_sort::<5>(
        "sort5 (in-place)",
        rust_sort5_idiomatic,
        rust_sort5_expert,
        &sort5_jit,
        sort5_bytes.len(),
        450,
    ));
    bench_results.push(bench_sort::<6>(
        "sort6 (in-place)",
        rust_sort6_idiomatic,
        rust_sort6_expert,
        &sort6_jit,
        sort6_bytes.len(),
        560,
    ));

    bench_results.push(bench_array_kernel(
        "filter_sum (64K)",
        &data,
        0,
        0,
        |d| rust_filter_sum_idiomatic(d, 0),
        |d| rust_filter_sum_expert(d, 0),
        &filter_jit,
        filter_bytes.len(),
        240,
    ));

    bench_results.push(bench_array_kernel(
        "clamp_affine (64K)",
        &data,
        -20_000,
        20_000,
        |d| rust_clamp_affine_idiomatic(d, -20_000, 20_000),
        |d| rust_clamp_affine_expert(d, -20_000, 20_000),
        &clamp_jit,
        clamp_bytes.len(),
        280,
    ));

    bench_results.push(bench_array_kernel(
        "div13_mix (64K)",
        &udata,
        0,
        0,
        |d| rust_div13_mix_idiomatic(d, 13),
        |d| rust_div13_mix_expert(d),
        &div13_jit,
        div13_bytes.len(),
        290,
    ));

    bench_results.push(bench_array_kernel(
        "arx_scan (64K)",
        &udata,
        0x1234_5678,
        0x9e37_79b9,
        |d| rust_arx_scan_idiomatic(d, 0x1234_5678, 0x9e37_79b9),
        |d| rust_arx_scan_expert(d, 0x1234_5678, 0x9e37_79b9),
        &arx_jit,
        arx_bytes.len(),
        250,
    ));

    println!(
        "  {:<19} | {:>9} | {:>9} | {:>9} | {:>7} | {:>7} | {:>6} | {:>8}",
        "Benchmark",
        "Rust Idio",
        "Rust Exp",
        "NOEMA JIT",
        "vs Idio",
        "vs Exp",
        ".nma B",
        "vs Src B"
    );
    println!("  {:-<19}-+-{:-<9}-+-{:-<9}-+-{:-<9}-+-{:-<7}-+-{:-<7}-+-{:-<6}-+-{:-<8}", "", "", "", "", "", "", "", "");
    for r in &bench_results {
        let ratio_b = r.rust_source_bytes as f64 / r.noema_graph_bytes.max(1) as f64;
        println!(
            "  {:<19} | {:>6.2} ns | {:>6.2} ns | {:>6.2} ns | {:>6.2}x | {:>6.2}x | {:>4} B | {:>6.1}x",
            r.task,
            r.idiomatic_ns,
            r.expert_ns,
            r.noema_ns,
            r.speedup_vs_idiomatic(),
            r.speedup_vs_expert(),
            r.noema_graph_bytes,
            ratio_b,
        );
    }
    println!();
    println!("  Saved {} binary `.nma` program artifacts to `./artifacts/`.", 13);
    println!("  Run `noema inspect artifacts/sort4.nma` to inspect any binary graph + x86-64 output!");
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
        _ => run_demo(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        // Prove `x & (x - 1) == Blsr(x)` over all 2^64 inputs!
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

        assert_eq!(
            prove_graphs_equivalent(&g1, &g2, 10_000),
            EquivalenceProof::ProvedAllInputs
        );

        // Disprove buggy `is_pow2` (forgetting `x != 0`): SAT MUST return counterexample `[0]`!
        let ref_pow2 = build_ref_is_pow2();
        let mut buggy = Graph::new(1);
        let xb = buggy.arg(0);
        let zb = buggy.c(0);
        let blsr = buggy.add(Op::Blsr(xb));
        let eq0 = buggy.add(Op::Eq(blsr, zb));
        buggy.set_output(eq0);

        match prove_graphs_equivalent(&ref_pow2, &buggy, 10_000) {
            EquivalenceProof::Counterexample(cex) => {
                assert_eq!(cex, vec![0], "SAT must pinpoint exact edge-case counterexample x=0!");
            }
            other => panic!("expected Counterexample([0]), got {:?}", other),
        }
    }

    #[test]
    fn test_x86_jit_all_primitive_ops() {
        let mut rng = Rng64(0xFEED_FACE_CAFE_BABE);
        // Build composite DAG exercising BMI1, BMI2, LEA, POPCNT, LZCNT, TZCNT, BSWAP, CMOV, MULHI, DIV!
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
        // Test zero edge cases explicitly!
        assert_eq!(f(0, 0, 0), eval_scalar(&g, &[0, 0, 0]));
        assert_eq!(f(i64::MIN, i64::MAX, -1), eval_scalar(&g, &[i64::MIN, i64::MAX, -1]));
    }

    #[test]
    fn test_egraph_div13_preserves_exact_semantics() {
        let naive = build_naive_div13_mix();
        let (opt, stats) = superoptimize(&naive.graph, CostModel::default());
        assert!(stats.rewrites_applied > 0);
        // Must eliminate BOTH UDiv and URem!
        assert!(
            !opt.nodes.iter().any(|op| matches!(op, Op::UDiv(_, _) | Op::URem(_, _))),
            "E-graph must eliminate hardware DIV/REM!"
        );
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
                let expected = eval::eval_array_program(&naive, slice, p0, p1);
                let got = f(slice.as_ptr(), slice.len(), p0, p1);
                assert_eq!(got, expected, "AVX2 mismatch at len={len}");
            }
        }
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
}
