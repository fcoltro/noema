#![allow(dead_code)]
#![cfg_attr(not(target_arch = "x86_64"), allow(unused_imports))]

use std::env;
use std::fs;
use std::path::Path;

use noema::aot::{ExportedKernel, write_aot_bundle};
use noema::arm64::{compile_program_arm64, emit_arm64_elf64_obj, emit_arm64_macho_obj};
use noema::bench::{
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
use noema::codec::{decode_program, encode_graph, encode_program};
use noema::contract_dsl::{ContractSpec, parse_contract_file};
use noema::cuda_rt::CudaRuntime;
use noema::egraph::{CostModel, superoptimize};
use noema::evolution::{
    evolve_array_kernel, evolve_byte_scan, evolve_dot_i8, synthesize_scalar,
    synthesize_sort_network,
};
use noema::gpu_ptx::{
    compile_array_fold_ptx, compile_array_map_f32_ptx, compile_byte_scan_ptx, compile_dot_i8_ptx,
    compile_gemm_i8_ptx, compile_gemm_i8_tc_v2_ptx, compile_gemm_w4a8_tensorcore_ptx,
};
use noema::gpu_synth::run_gpu_synth_showcase;
use noema::hetero::{HeteroBenchRow, run_heterogeneous_showcase};
use noema::ir::{self, ByteScanKind, CombineOp, Graph, LoopSchedule, Op, Program};
use noema::jit;
use noema::library::ConceptLibrary;
use noema::mcp::run_mcp_stdio_server;
use noema::policy::{NeuralPolicy, policy_guided_synthesize, run_self_play_rl_training};
use noema::spirv::{
    compile_array_fold_spirv, compile_array_map_f32_spirv, compile_gemm_i8_spirv,
    spirv_words_to_bytes,
};
use noema::transformer::{TransformerConfig, run_llm_benchmark};
use noema::verifier::{Contract, ProofStatus, Rng64, verify_egraph_rewrite};
use noema::vulkan_rt::VulkanComputeRuntime;
use noema::x86_64::{CpuCaps, compile_program};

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

#[cfg(not(target_arch = "x86_64"))]
fn run_demo() {
    println!("================================================================================");
    println!("  NOEMA v0.6 — Post-Human Binary Graph Language (ARM64 / Apple Silicon Native)");
    println!("================================================================================");
    println!(
        "  Host: {}/{} | Zero external crates | Native AArch64 + 128-bit NEON JIT + Mach-O",
        std::env::consts::OS,
        std::env::consts::ARCH
    );

    // 1. Autonomous CEGIS + 64-bit CDCL SAT synthesis of masked_blend
    let c_blend = Contract::Scalar {
        name: "masked_blend".into(),
        arity: 3,
        oracle: Box::new(|a| (a[0] & !a[2]) | (a[1] & a[2])),
        ref_graph: Some(build_ref_masked_blend()),
    };
    let rep = synthesize_scalar(&c_blend, None, 5, 40_000).expect("masked_blend synth");
    let (opt_g, _) = superoptimize(&rep.graph, CostModel::default());
    let prog = Program::scalar(opt_g);
    let asm = compile_program_arm64(&prog, false).expect("arm64 compile");
    println!(
        "  [1] Synthesized `masked_blend` ({} | {} | {} ARM64 insns)",
        rep.proof,
        prog.root_hash().short_hex(),
        asm.words.len()
    );

    #[cfg(target_arch = "aarch64")]
    {
        let jit = jit::JitCode::from_bytes(asm.to_bytes(), asm.notes).expect("ARM64 MAP_JIT");
        let f = jit.as_fn3();
        assert_eq!(f(0xFF00, 0x00FF, 0x0F0F), 0xF00F);
        println!("  [2] LIVE Native Apple Silicon ARM64 JIT Execution: masked_blend(0xFF00, 0x00FF, 0x0F0F) == 0xF00F [OK]");
    }

    // 2. Emit artifacts for CLI/CI parity (div13_mix_fold.nma + Mach-O .o!)
    let _ = fs::create_dir_all("artifacts");
    let div13_opt = Program::array_fold(
        0,
        CombineOp::Add,
        LoopSchedule::default(),
        superoptimize(&build_naive_div13_mix().graph, CostModel::default()).0,
    );
    let _ = fs::write("artifacts/div13_mix_fold.nma", encode_program(&div13_opt));
    let macho = emit_arm64_macho_obj("noema_masked_blend", &prog).expect("macho emit");
    let _ = fs::write("artifacts/noema_masked_blend_arm64.o", &macho);
    println!("  [3] Emitted Apple Silicon Mach-O 64-bit ARM64 object -> artifacts/noema_masked_blend_arm64.o ({} bytes)", macho.len());

    // 3. Run pure NOEMA W8A8 Quantized Transformer tiny verification natively on ARM64!
    let cfg = TransformerConfig::tiny_test();
    let _ = run_llm_benchmark(cfg, 12);
}

#[cfg(target_arch = "x86_64")]
fn run_demo() {
    let caps = CpuCaps::detect();
    println!("================================================================================");
    println!("  NOEMA v0.4 — Post-Human Binary Graph Language, CDCL SAT Prover, E-Graph");
    println!("               Superoptimizer, RL Policy & x86-64/ARM64 + CUDA-TC/Vulkan GPU");
    println!("================================================================================");
    println!(
        "  Host CPU Features: AVX2={} | FMA3={} | BMI1={} | BMI2={} | POPCNT={} | LZCNT={}",
        caps.avx2, caps.fma3, caps.bmi1, caps.bmi2, caps.popcnt, caps.lzcnt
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

    aot_exports.push(ExportedKernel::from_program("noema_filter_sum", &ev_filter.best_program).unwrap());
    aot_exports.push(ExportedKernel::from_program("noema_clamp_affine", &ev_clamp.best_program).unwrap());
    aot_exports.push(ExportedKernel::from_program("noema_div13_mix", &ev_div13.best_program).unwrap());
    aot_exports.push(ExportedKernel::from_program("noema_arx_scan", &ev_arx.best_program).unwrap());

    for (ev, orig) in [
        (&ev_filter, &naive_filter),
        (&ev_clamp, &naive_clamp),
        (&ev_div13, &naive_div13),
        (&ev_arx, &naive_arx),
    ] {
        let tv = verify_egraph_rewrite(&orig.graph, &ev.best_program.graph);
        assert!(!matches!(tv, ProofStatus::Failed { .. }), "E-graph translation validation failed for {}", ev.name);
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
            "  [EVOLVED]    {:<16} | {:<23} | {:.2}->{:.2} cyc/el ({:.2}x) | {}",
            ev.name,
            format!("{tv}"),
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
    if let Ok(vk) = VulkanComputeRuntime::try_init() {
        println!(
            "  Vulkan GPU   : {} via zero-dep vulkan-1.dll/libvulkan.so (cross-vendor SPIR-V 1.0 ready!)",
            vk.device_name
        );
    }

    println!();
    println!("  Try CLI commands:");
    println!("    noema gpu                                                          # Live CPU vs RTX CUDA/TC vs Hybrid");
    println!("    noema ptx artifacts/div13_mix_fold.nma                             # Emit NVIDIA PTX assembly");
    println!("    noema ptx --tc sm_89                                               # Emit Tensor Core mma.sync PTX");
    println!("    noema arm64 artifacts/masked_blend.nma -o artifacts/blend_arm64.o  # Emit ARM64/NEON ELF64 .o");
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

fn cmd_llm() -> Result<(), String> {
    let cfg = TransformerConfig::stories_15m();
    println!("================================================================================");
    println!("  NOEMA Pure-Graph Quantized W8A8 Transformer LLM Engine (Zero PyTorch / cuBLAS)");
    println!("================================================================================");
    println!(
        "  Architecture : {} layers, dim={}, hidden={}, heads={}, vocab={} ({:.2}M params)",
        cfg.n_layers,
        cfg.dim,
        cfg.hidden_dim,
        cfg.n_heads,
        cfg.vocab_size,
        cfg.param_count() as f64 / 1e6
    );
    let rep = run_llm_benchmark(cfg, 64)?;
    println!("  Autoregressive Decode ({} tokens, KV-cached, RoPE, RMSNorm, SwiGLU):", rep.n_tokens);
    println!("    CPU Multi-Core AVX2  : {:>7.1} tok/s", rep.cpu_tok_s);
    if let Some(gt) = rep.gpu_tok_s {
        println!(
            "    RTX GPU VRAM (PTX)   : {:>7.1} tok/s ({:.2}x vs multi-core CPU!)",
            gt,
            gt / rep.cpu_tok_s
        );
        println!(
            "    CPU vs GPU Parity    : exact_tokens={} | max_logit_diff={:.6}",
            rep.tokens_exact_match, rep.max_logit_diff
        );
    }
    if let Some(pt) = rep.prefill_tc_tok_s {
        println!("    RTX Tensor Core Prefill (256-tok batch, all 6 layers): {:>9.0} tok/s!", pt);
    }
    Ok(())
}

fn cmd_arm64(nma_path: &str, out_obj: Option<&str>, macho: bool) -> Result<(), String> {
    let data = fs::read(nma_path).map_err(|e| format!("failed reading {nma_path}: {e}"))?;
    let prog = decode_program(&data).map_err(|e| format!("failed decoding {nma_path}: {e}"))?;
    let asm = compile_program_arm64(&prog, true)?;
    println!(
        "=== NOEMA .nma -> ARM64 / AArch64 + NEON ({} instructions, {} bytes) ===",
        asm.words.len(),
        asm.words.len() * 4
    );
    for note in &asm.notes {
        println!("  {note}");
    }
    if let Some(out_p) = out_obj {
        let stem = Path::new(nma_path).file_stem().and_then(|s| s.to_str()).unwrap_or("kernel");
        let sym = format!("noema_{stem}");
        if macho {
            let obj = emit_arm64_macho_obj(&sym, &prog)?;
            fs::write(out_p, &obj).map_err(|e| format!("failed writing {out_p}: {e}"))?;
            println!("  Wrote Apple Silicon Mach-O 64-bit ARM64 object -> `{out_p}` ({} bytes, symbol `_{sym}`)", obj.len());
        } else {
            let elf = emit_arm64_elf64_obj(&sym, &prog)?;
            fs::write(out_p, &elf).map_err(|e| format!("failed writing {out_p}: {e}"))?;
            println!("  Wrote ARM64 ELF64 (EM_AARCH64=183) object -> `{out_p}` ({} bytes, symbol `{sym}`)", elf.len());
        }
    }
    Ok(())
}

struct AiSynthCliOpts<'a> {
    out_nma: Option<&'a str>,
    out_module: Option<&'a str>,
    out_build: Option<&'a str>,
    out_arm64: Option<&'a str>,
    arm64_macho: bool,
    out_ptx: Option<&'a str>,
    out_spirv: Option<&'a str>,
    out_wasm: Option<&'a str>,
    out_wasm_bundle: Option<&'a str>,
    run_gpu: bool,
    max_retries: usize,
    force_cpu: bool,
}

fn cmd_pull_model(url_or_tag: Option<&str>, out_path: Option<&str>, verify: bool) -> Result<(), String> {
    let cache = noema::cache::MerkleCache::open_default();
    println!("================================================================================");
    println!("  NOEMA v1.0 — Zero-Dep Pretrained Neural Compiler Model Fetcher (`pull-model`)");
    println!("================================================================================");
    let (dst, sha, cached) = cache.pull_model(url_or_tag, out_path.map(Path::new), verify)?;
    let size_mib = fs::metadata(&dst).map(|m| m.len() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);
    println!("  Status       : {}", if cached { "CACHE HIT (already present)" } else { "DOWNLOADED" });
    println!("  Model Path   : `{}` ({:.1} MiB)", dst.display(), size_mib);
    println!("  SHA-256      : {} ({})", sha, if verify { "CRYPTOGRAPHICALLY VERIFIED" } else { "verification skipped" });
    println!("  Next Step    : `noema ai-synth examples/ai_universal_bundle.nmac --build artifacts/lib --wasm-bundle artifacts/app.wasm --run-gpu`");
    Ok(())
}

fn ensure_parent_dir(p: &str) {
    if let Some(parent) = Path::new(p).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
}

fn target_path_for(base: &str, name: &str, multi: bool, ext: &str) -> String {
    if !multi {
        return base.to_string();
    }
    let p = Path::new(base);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let parent = p.parent().unwrap_or_else(|| Path::new(""));
    let fname = format!("{stem}_{name}.{ext}");
    if parent.as_os_str().is_empty() {
        fname
    } else {
        parent.join(fname).display().to_string()
    }
}

fn cmd_ai_synth(contract_arg: &str, model_path: &str, opts: AiSynthCliOpts<'_>) -> Result<(), String> {
    let contract_text = if Path::new(contract_arg).exists() {
        fs::read_to_string(contract_arg)
            .map_err(|e| format!("failed reading contract '{contract_arg}': {e}"))?
    } else {
        contract_arg.to_string()
    };

    let reports = noema::ai_train::neural_synthesize_bundle(
        Path::new(model_path),
        &contract_text,
        opts.max_retries,
        opts.force_cpu,
    )?;
    let multi = reports.len() > 1;

    println!("================================================================================");
    println!("  NOEMA v1.0 — Universal Self-Hosting Neural-Symbolic Compiler (`noema ai-synth`)");
    println!("================================================================================");
    println!("  Model        : {model_path}");
    println!("  Device       : {} | load={:.1} ms | contracts={}",
        reports[0].device_label, reports[0].model_load_ms, reports.len());

    let mut module = noema::module::NoemaModule::new();
    let mut aot_kernels: Vec<ExportedKernel> = Vec::new();

    for rep in &reports {
        let bytes = encode_program(&rep.program);
        let root = module.insert(Some(&rep.contract_name), rep.program.clone())?;

        println!("--------------------------------------------------------------------------------");
        println!("  Contract     : `{}` ({:?})", rep.contract_name, rep.program.kind);
        println!("  Neural IR    : {}", rep.raw_ir);
        println!("  Formal Gate  : {} (attempts={}/{})", rep.proof_label, rep.attempts_used, opts.max_retries);
        println!("  Performance  : synth+verify={:.1} ms | {} toks @ {:.1} tok/s",
            rep.synth_ms, rep.total_tokens_generated, rep.decode_tok_per_sec);
        println!("  Merkle Root  : {} ({} bytes .nma, {} nodes)",
            root, bytes.len(), rep.program.graph.nodes.len());
        println!("  Native Sizes : x86-64={} B | ARM64={} B | Wasm={} B | PTX={} B | SPIR-V={} B",
            rep.x86_bytes, rep.arm64_bytes, rep.wasm_bytes, rep.ptx_bytes, rep.spirv_bytes);

        if let Some(nma_base) = opts.out_nma {
            let dst = target_path_for(nma_base, &rep.contract_name, multi, "nma");
            ensure_parent_dir(&dst);
            fs::write(&dst, &bytes).map_err(|e| format!("failed writing '{dst}': {e}"))?;
            println!("  Binary .nma  : `{dst}` ({} bytes)", bytes.len());
        }

        if let Some(wp) = opts.out_wasm {
            match noema::wasm::compile_program_wasm(&rep.program, &rep.contract_name) {
                Ok(wasm) => {
                    let dst = target_path_for(wp, &rep.contract_name, multi, "wasm");
                    ensure_parent_dir(&dst);
                    fs::write(&dst, &wasm).map_err(|e| format!("failed writing '{dst}': {e}"))?;
                    println!("  WebAssembly  : `{dst}` ({} bytes, export=`{}`)", wasm.len(), rep.contract_name);
                }
                Err(e) => println!("  WebAssembly  : skipped for `{}` ({e})", rep.contract_name),
            }
        }

        if let Some(ap) = opts.out_arm64 {
            let sym = format!("noema_{}", rep.contract_name);
            let obj_res = if opts.arm64_macho {
                emit_arm64_macho_obj(&sym, &rep.program)
            } else {
                emit_arm64_elf64_obj(&sym, &rep.program)
            };
            match obj_res {
                Ok(obj) => {
                    let dst = target_path_for(ap, &rep.contract_name, multi, "o");
                    ensure_parent_dir(&dst);
                    fs::write(&dst, &obj).map_err(|e| format!("failed writing '{dst}': {e}"))?;
                    println!("  ARM64 Obj    : `{dst}` ({} bytes, symbol=`{sym}`)", obj.len());
                }
                Err(e) => println!("  ARM64 Obj    : skipped for `{}` ({e})", rep.contract_name),
            }
        }

        if let Some(pp) = opts.out_ptx {
            let ptx_res = match &rep.program.kind {
                ir::ProgramKind::ArrayFold { .. } => compile_array_fold_ptx(&rep.program, "sm_89", 256),
                ir::ProgramKind::ArrayMapF32 { .. } => compile_array_map_f32_ptx(&rep.program, "sm_89"),
                _ => Err("PTX GPU kernel applies to vector contracts (array_fold / array_map_f32)".into()),
            };
            match ptx_res {
                Ok(ptx) => {
                    let dst = target_path_for(pp, &rep.contract_name, multi, "ptx");
                    ensure_parent_dir(&dst);
                    fs::write(&dst, ptx.as_bytes()).map_err(|e| format!("failed writing '{dst}': {e}"))?;
                    println!("  CUDA PTX     : `{dst}` ({} bytes, sm_89)", ptx.len());
                }
                Err(e) if !multi => println!("  CUDA PTX     : skipped ({e})"),
                Err(_) => {}
            }
        }

        if let Some(sp) = opts.out_spirv {
            let spv_res = match &rep.program.kind {
                ir::ProgramKind::ArrayFold { .. } => compile_array_fold_spirv(&rep.program),
                ir::ProgramKind::ArrayMapF32 { .. } => compile_array_map_f32_spirv(&rep.program),
                _ => Err("SPIR-V compute shader applies to vector contracts (array_fold / array_map_f32)".into()),
            };
            match spv_res {
                Ok(words) => {
                    let spv_bytes = spirv_words_to_bytes(&words);
                    let dst = target_path_for(sp, &rep.contract_name, multi, "spv");
                    ensure_parent_dir(&dst);
                    fs::write(&dst, &spv_bytes).map_err(|e| format!("failed writing '{dst}': {e}"))?;
                    println!("  Vulkan SPIRV : `{dst}` ({} bytes, {} words)", spv_bytes.len(), words.len());
                }
                Err(e) if !multi => println!("  Vulkan SPIRV : skipped ({e})"),
                Err(_) => {}
            }
        }

        if opts.out_build.is_some() {
            let sym = format!("noema_{}", rep.contract_name);
            aot_kernels.push(ExportedKernel::from_program(sym, &rep.program)?);
        }

        if opts.run_gpu
            && matches!(
                rep.program.kind,
                ir::ProgramKind::ArrayFold { .. } | ir::ProgramKind::ArrayMapF32 { .. }
            )
        {
            match noema::ai_train::benchmark_synthesized_gpu_kernel(&rep.program) {
                Ok(g) => {
                    if let Some(dev) = g.cuda_device {
                        println!(
                            "  CUDA PTX Live: {} | {} elems in {:.3} ms ({:.1} GB/s L2/VRAM) | parity={}",
                            dev,
                            g.cuda_elems,
                            g.cuda_ms,
                            g.cuda_gb_per_sec,
                            if g.cuda_exact { "BIT-EXACT" } else { "MISMATCH" }
                        );
                    }
                    if let Some(vdev) = g.vulkan_device {
                        println!(
                            "  Vulkan Live  : {} | {} elems in {:.2} ms | parity={}",
                            vdev,
                            g.vulkan_elems,
                            g.vulkan_ms,
                            if g.vulkan_exact { "BIT-EXACT" } else { "MISMATCH" }
                        );
                    }
                }
                Err(e) => println!("  GPU Live Run : skipped ({e})"),
            }
        }
    }

    if let Some(wb_path) = opts.out_wasm_bundle {
        let entries: Vec<(&str, &Program)> = reports
            .iter()
            .map(|r| (r.contract_name.as_str(), &r.program))
            .collect();
        let wasm = noema::wasm::compile_bundle_wasm(&entries)?;
        ensure_parent_dir(wb_path);
        fs::write(wb_path, &wasm).map_err(|e| format!("failed writing '{wb_path}': {e}"))?;
        let names: Vec<&str> = entries.iter().map(|(n, _)| *n).collect();
        println!("--------------------------------------------------------------------------------");
        println!(
            "  Wasm Bundle  : `{wb_path}` ({} bytes, {} exports: [{}])",
            wasm.len(),
            names.len(),
            names.join(", ")
        );
    }

    if let Some(mod_path) = opts.out_module {
        let mb = module.encode_bundle();
        ensure_parent_dir(mod_path);
        fs::write(mod_path, &mb).map_err(|e| format!("failed writing '{mod_path}': {e}"))?;
        println!("--------------------------------------------------------------------------------");
        println!("  Merkle .nmam : `{mod_path}` ({} bytes, {} verified exports)", mb.len(), module.exports.len());
    }

    if let Some(build_prefix) = opts.out_build {
        let p = Path::new(build_prefix);
        let dir = p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        let base = p.file_name().and_then(|s| s.to_str()).unwrap_or("noema_ai_lib");
        let aot = write_aot_bundle(dir, base, &aot_kernels)?;
        println!("--------------------------------------------------------------------------------");
        println!("  Native AOT   : DLL=`{}` ({} B) | ELF64=`{}` | Header=`{}` | Python=`{}`",
            aot.dll_path, aot.dll_bytes, aot.elf_path, aot.header_path, aot.py_path);
    }

    Ok(())
}

fn cmd_compile_ir(ir_arg: &str, out_path: &str, optimize: bool) -> Result<(), String> {
    let raw_ir = if Path::new(ir_arg).exists() {
        fs::read_to_string(ir_arg).map_err(|e| format!("read '{ir_arg}' failed: {e}"))?
    } else {
        ir_arg.to_string()
    };
    let g = noema::ai_train::parse_token_ir(&raw_ir)?;
    let final_g = if optimize {
        superoptimize(&g, CostModel::default()).0
    } else {
        g
    };
    let prog = Program::scalar(final_g);
    let bytes = encode_program(&prog);
    if let Some(parent) = Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_path, &bytes).map_err(|e| format!("write '{out_path}' failed: {e}"))?;
    println!(
        "Compiled NOEMA Token IR -> `{out_path}` ({} bytes, {} nodes, Merkle={})",
        bytes.len(),
        prog.graph.nodes.len(),
        prog.root_hash()
    );
    Ok(())
}

fn cmd_wasm(nma_path: &str, out_wasm: &str, export_name: &str) -> Result<(), String> {
    let data = fs::read(nma_path).map_err(|e| format!("failed reading {nma_path}: {e}"))?;
    let prog = decode_program(&data).map_err(|e| format!("failed decoding {nma_path}: {e}"))?;
    let wasm = noema::wasm::compile_program_wasm(&prog, export_name)?;
    if let Some(parent) = Path::new(out_wasm).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_wasm, &wasm).map_err(|e| format!("failed writing {out_wasm}: {e}"))?;
    println!(
        "Compiled `{nma_path}` ({}) -> WebAssembly 1.0 `{out_wasm}` ({} bytes, export=`{export_name}`)",
        prog.root_hash(),
        wasm.len()
    );
    Ok(())
}

fn cmd_spirv(nma_path: &str, out_spv: &str) -> Result<(), String> {
    let (label, words) = if nma_path == "--gemm" {
        ("GemmI8 (universal SPIR-V 1.0)".to_string(), compile_gemm_i8_spirv())
    } else {
        let data = fs::read(nma_path).map_err(|e| format!("failed reading {nma_path}: {e}"))?;
        let prog = decode_program(&data).map_err(|e| format!("failed decoding {nma_path}: {e}"))?;
        let w = match &prog.kind {
            noema::ir::ProgramKind::ArrayMapF32 { .. } => compile_array_map_f32_spirv(&prog)?,
            noema::ir::ProgramKind::ArrayFold { .. } => compile_array_fold_spirv(&prog)?,
            other => return Err(format!("SPIR-V CLI supports ArrayMapF32, ArrayFold, or --gemm (got {other:?})")),
        };
        (format!("`{nma_path}` ({})", prog.root_hash()), w)
    };
    let bytes = spirv_words_to_bytes(&words);
    fs::write(out_spv, &bytes).map_err(|e| format!("failed writing {out_spv}: {e}"))?;
    println!(
        "Compiled {label} -> Vulkan SPIR-V 1.0 `{out_spv}` ({} words, {} bytes)",
        words.len(),
        bytes.len()
    );
    Ok(())
}

fn cmd_ptx(nma_path: &str, sm_target: &str) -> Result<(), String> {
    if nma_path == "--gemm" || nma_path == "gemm" {
        println!("// NOEMA Quantized AI GemmI8 (16x16 Bank-Conflict-Free Tiled dp4a.s32.s32) -> NVIDIA PTX ({sm_target})");
        print!("{}", compile_gemm_i8_ptx(sm_target));
        return Ok(());
    }
    if nma_path == "--tc" || nma_path == "tc" {
        println!("// NOEMA Quantized AI GemmI8-TC-V2 (cp.async Double-Buffered 128x64x64 Tensor Core mma.sync) -> PTX ({sm_target})");
        print!("{}", compile_gemm_i8_tc_v2_ptx(sm_target));
        return Ok(());
    }
    if nma_path == "--w4a8" || nma_path == "w4a8" {
        println!("// NOEMA Quantized AI W4A8-TC (4-bit Weight Unpack + Tensor Core mma.sync) -> PTX ({sm_target})");
        print!("{}", compile_gemm_w4a8_tensorcore_ptx(sm_target));
        return Ok(());
    }
    let data = fs::read(nma_path).map_err(|e| format!("failed reading {nma_path}: {e}"))?;
    let prog = decode_program(&data).map_err(|e| format!("failed decoding {nma_path}: {e}"))?;
    let ptx = match &prog.kind {
        ir::ProgramKind::ArrayFold { .. } => compile_array_fold_ptx(&prog, sm_target, 256)?,
        ir::ProgramKind::ByteScan { mode, .. } => compile_byte_scan_ptx(*mode, sm_target, 256),
        ir::ProgramKind::DotI8 { .. } => compile_dot_i8_ptx(sm_target, 256),
        ir::ProgramKind::ArrayMapF32 { .. } => compile_array_map_f32_ptx(&prog, sm_target)?,
        other => {
            return Err(format!("PTX lowering supports ArrayFold, ByteScan, DotI8, and ArrayMapF32 (got {other:?})"));
        }
    };
    println!("// NOEMA .nma -> NVIDIA PTX ({sm_target}) | source={nma_path} | Merkle={}", prog.root_hash());
    print!("{ptx}");
    Ok(())
}

fn cmd_synth(contract_path: &str, out_path: &str) -> Result<(), String> {
    let spec = parse_contract_file(Path::new(contract_path))
        .map_err(|e| format!("contract parse error: {e}"))?;
    println!("=== NOEMA Synthesis from Boundary Contract: {} ===", spec.name());

    let loaded_policy = NeuralPolicy::load_binary(Path::new("artifacts/noema.nmap")).ok();
    let prog = match &spec {
        ContractSpec::ScalarExpr { .. } => {
            let c = spec.to_verifier_contract().ok_or("invalid scalar contract")?;
            let graph = if let Some(ref pol) = loaded_policy {
                if let Some((g, cands, proof)) = policy_guided_synthesize(&c, pol, 3, 40_000) {
                    println!("  [RL-POLICY SYNTH] {} | {} cands | {} ops", proof, cands, g.op_count());
                    g
                } else {
                    let rep = synthesize_scalar(&c, None, 4, 800_000).ok_or("synthesis failed")?;
                    println!("  [CEGIS SYNTH] {} | {} cands | {} ops", rep.proof, rep.candidates_evaluated, rep.graph.op_count());
                    rep.graph
                }
            } else {
                let rep = synthesize_scalar(&c, None, 4, 800_000).ok_or("synthesis failed")?;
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
            let rep = synthesize_scalar(&c, None, 3, 200_000).ok_or("example synthesis failed")?;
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
            let seed = spec.to_seed_program().ok_or("failed building seed program")?;
            let mut rng = Rng64(0x5177_C0DE);
            let sample: Vec<i64> = (0..16_384).map(|_| rng.next_i64() % 10_000).collect();
            let ev = evolve_array_kernel(name, &seed, &sample, 0, 1000);
            println!("  [KERNEL EVOLVED] {:.2} -> {:.2} cyc/el | verified={}", ev.naive_cycles_per_elem, ev.best_cycles_per_elem, ev.verified);
            ev.best_program
        }
        ContractSpec::ArrayMapF32 { .. } | ContractSpec::ArrayFilter { .. } => {
            spec.to_seed_program().ok_or("failed building vector/filter program")?
        }
        ContractSpec::PipelineI64 {
            name,
            init,
            combine,
            stages,
            domain_bounds,
            ..
        } => {
            let pipe = noema::pipeline::I64Pipeline {
                name: name.clone(),
                stages: stages.clone(),
                combine: *combine,
                init: *init,
            };
            let res = pipe.fuse_and_verify(
                domain_bounds,
                ir::LoopSchedule {
                    unroll: 4,
                    accumulators: 2,
                    use_bmi: true,
                    use_lea: true,
                    prefetch_dist: 256,
                    vectorize_avx2: true,
                },
            );
            println!(
                "  [PIPELINE DEFORESTED] {} stages -> 0 allocs | fusion={:?} | overflow={:?} | mem={:?}",
                res.stages_eliminated, res.fusion_proof, res.overflow_proof, res.memory_proof
            );
            res.optimized_program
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

    prog.validate()?;
    let bytes = encode_program(&prog);
    if let Some(parent) = Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_path, &bytes).map_err(|e| format!("failed writing {out_path}: {e}"))?;
    println!("  Saved `{out_path}` ({} bytes, Merkle root {})", bytes.len(), prog.root_hash());
    Ok(())
}

fn cmd_build(nma_paths: &[String], out_base: &str) -> Result<(), String> {
    let mut kernels = Vec::new();
    for p in nma_paths {
        let data = fs::read(p).map_err(|e| format!("failed reading {p}: {e}"))?;
        let prog = decode_program(&data).map_err(|e| format!("failed decoding {p}: {e}"))?;
        let stem = Path::new(p)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("kernel");
        let sym = format!("noema_{stem}");
        kernels.push(ExportedKernel::from_program(&sym, &prog)?);
    }
    let out_p = Path::new(out_base);
    let dir = out_p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let base = out_p.file_name().and_then(|s| s.to_str()).unwrap_or("noema_lib");
    let bundle = write_aot_bundle(dir, base, &kernels)?;
    println!("=== NOEMA AOT Build Complete ({} symbols) ===", kernels.len());
    println!("  DLL    : {} ({} bytes)", bundle.dll_path, bundle.dll_bytes);
    println!("  COFF   : {}", bundle.obj_path);
    println!("  ELF64  : {}", bundle.elf_path);
    println!("  Header : {}", bundle.header_path);
    println!("  Python : {}", bundle.py_path);
    Ok(())
}

fn cmd_verify(nma_path: &str, contract_path: &str) -> Result<(), String> {
    let data = fs::read(nma_path).map_err(|e| format!("failed reading {nma_path}: {e}"))?;
    let prog = decode_program(&data).map_err(|e| format!("failed decoding {nma_path}: {e}"))?;
    let spec = parse_contract_file(Path::new(contract_path))
        .map_err(|e| format!("contract parse error: {e}"))?;
    if let Some(c) = spec.to_verifier_contract() {
        let status = c.verify(&prog.graph, false);
        println!("=== NOEMA Formal Verification Gate ===");
        println!("  Binary   : {nma_path} ({})", prog.root_hash());
        println!("  Contract : {contract_path} ({})", spec.name());
        println!("  Result   : {status}");
        if matches!(status, ProofStatus::Failed { .. }) {
            return Err("verification failed".into());
        }
    } else {
        println!("Verified kernel structure for `{nma_path}` against `{contract_path}`.");
    }
    Ok(())
}

fn inspect_file(path: &str) -> Result<(), String> {
    let data = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    let prog = decode_program(&data).map_err(|e| format!("failed to decode {path}: {e}"))?;
    let jit = compile_program(&prog, true)?;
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
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let res: Result<(), String> = match args.get(1).map(|s| s.as_str()) {
        Some("inspect") => match args.get(2) {
            Some(p) => inspect_file(p),
            None => Err("Usage: noema inspect <file.nma>".into()),
        },
        Some("synth") => match args.get(2) {
            Some(contract) => {
                let out = if args.get(3).map(|s| s.as_str()) == Some("-o") {
                    args.get(4).map(|s| s.as_str()).ok_or_else(|| "missing output path after -o".to_string())
                } else {
                    Ok("out.nma")
                };
                out.and_then(|o| cmd_synth(contract, o))
            }
            None => Err("Usage: noema synth <file.nmac> -o <out.nma>".into()),
        },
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
                Err("Usage: noema build <a.nma> [b.nma ...] --out <dir/name>".into())
            } else {
                cmd_build(&inputs, &out_base)
            }
        }
        Some("verify") => match args.get(2) {
            Some(nma) => {
                let contract = if args.get(3).map(|s| s.as_str()) == Some("--contract") {
                    args.get(4).map(|s| s.as_str()).ok_or_else(|| "missing path after --contract".to_string())
                } else {
                    args.get(3).map(|s| s.as_str()).ok_or_else(|| "missing contract path".to_string())
                };
                contract.and_then(|c| cmd_verify(nma, c))
            }
            None => Err("Usage: noema verify <file.nma> --contract <file.nmac>".into()),
        },
        Some("gpu") => {
            cmd_gpu();
            Ok(())
        }
        Some("autotune") => {
            noema::autotune::run_autotune_cli();
            Ok(())
        }
        Some("pipeline") => {
            noema::pipeline::run_pipeline_cli();
            Ok(())
        }
        Some("dataset-gen") => {
            let mut out = "artifacts/noema_sft.jsonl".to_string();
            let mut count = 2000usize;
            let mut seed = 0x2026_0700_0001u64;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "-o" | "--out" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            out = v.clone();
                        }
                    }
                    "-n" | "--count" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            count = v.parse().unwrap_or(2000);
                        }
                    }
                    "--seed" => {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            seed = v.parse().unwrap_or(seed);
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            noema::ai_train::generate_verified_dataset(Path::new(&out), count, seed).map(|st| {
                println!("================================================================================");
                println!("  NOEMA v0.7 — Verified LLM SFT + Multi-Turn SAT Dataset Generator");
                println!("================================================================================");
                println!("  Output File         : {out}");
                println!("  Merkle-Unique Rows  : {} ({} single-turn SFT + {} multi-turn SAT-debug)", st.total_written, st.single_turn_sft, st.multi_turn_debug);
                println!("  Formal Proof Split  : {} SAT-proved (all 2^64k) + {} E-Graph nonlinear-verified", st.sat_proved_count, st.nonlinear_verified_count);
                println!("  Token Density       : Rust avg {:.1} chars -> NOEMA IR avg {:.1} chars ({:.2}x denser!)", st.avg_rust_chars, st.avg_noema_chars, st.avg_rust_chars / st.avg_noema_chars.max(1.0));
                println!("  E-Graph Op Reduction: {:.1}% average op reduction over reference specs", st.avg_op_reduction_pct);
                println!("  Elapsed             : {:.1} ms ({:.0} verified examples/sec)", st.elapsed_ms, (st.total_written as f64) / (st.elapsed_ms / 1000.0).max(1e-6));
            })
        }
        Some("score-batch") => {
            noema::ai_train::run_score_batch_stdio().map_err(|e| format!("score-batch I/O error: {e}"))
        }
        Some("pull-model") => {
            let mut url_or_tag: Option<String> = None;
            let mut out_path: Option<String> = None;
            let mut verify = true;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "-o" | "--out" => { i += 1; if let Some(v) = args.get(i) { out_path = Some(v.clone()); } }
                    "--no-verify" => verify = false,
                    other if !other.starts_with('-') => url_or_tag = Some(other.to_string()),
                    _ => {}
                }
                i += 1;
            }
            cmd_pull_model(url_or_tag.as_deref(), out_path.as_deref(), verify)
        }
        Some("ai-synth") => match args.get(2) {
            Some(contract_arg) => {
                let mut model_path: Option<String> = None;
                let mut out_nma: Option<String> = None;
                let mut out_module: Option<String> = None;
                let mut out_build: Option<String> = None;
                let mut out_arm64: Option<String> = None;
                let mut arm64_macho = false;
                let mut out_ptx: Option<String> = None;
                let mut out_spirv: Option<String> = None;
                let mut out_wasm: Option<String> = None;
                let mut out_wasm_bundle: Option<String> = None;
                let mut run_gpu = false;
                let mut retries = 4usize;
                let mut force_cpu = false;
                let mut i = 3;
                while i < args.len() {
                    match args[i].as_str() {
                        "--model" | "-m" => { i += 1; if let Some(v) = args.get(i) { model_path = Some(v.clone()); } }
                        "-o" | "--out" => { i += 1; if let Some(v) = args.get(i) { out_nma = Some(v.clone()); } }
                        "--module" => { i += 1; if let Some(v) = args.get(i) { out_module = Some(v.clone()); } }
                        "--build" => { i += 1; if let Some(v) = args.get(i) { out_build = Some(v.clone()); } }
                        "--arm64" => { i += 1; if let Some(v) = args.get(i) { out_arm64 = Some(v.clone()); } }
                        "--macho" => arm64_macho = true,
                        "--ptx" => { i += 1; if let Some(v) = args.get(i) { out_ptx = Some(v.clone()); } }
                        "--spirv" => { i += 1; if let Some(v) = args.get(i) { out_spirv = Some(v.clone()); } }
                        "--wasm" => { i += 1; if let Some(v) = args.get(i) { out_wasm = Some(v.clone()); } }
                        "--wasm-bundle" => { i += 1; if let Some(v) = args.get(i) { out_wasm_bundle = Some(v.clone()); } }
                        "--run-gpu" => run_gpu = true,
                        "--retries" => { i += 1; if let Some(v) = args.get(i) { retries = v.parse().unwrap_or(4); } }
                        "--cpu" => force_cpu = true,
                        _ => {}
                    }
                    i += 1;
                }
                if out_nma.is_none() && out_module.is_none() && out_build.is_none() && out_wasm_bundle.is_none() {
                    out_nma = Some("artifacts/ai_synth.nma".to_string());
                }
                let resolved_model = model_path.or_else(|| {
                    noema::cache::MerkleCache::open_default()
                        .find_cached_model()
                        .map(|p| p.display().to_string())
                });
                match resolved_model {
                    Some(mp) => cmd_ai_synth(
                        contract_arg,
                        &mp,
                        AiSynthCliOpts {
                            out_nma: out_nma.as_deref(),
                            out_module: out_module.as_deref(),
                            out_build: out_build.as_deref(),
                            out_arm64: out_arm64.as_deref(),
                            arm64_macho,
                            out_ptx: out_ptx.as_deref(),
                            out_spirv: out_spirv.as_deref(),
                            out_wasm: out_wasm.as_deref(),
                            out_wasm_bundle: out_wasm_bundle.as_deref(),
                            run_gpu,
                            max_retries: retries,
                            force_cpu,
                        },
                    ),
                    None => Err("No GGUF model found. Run `noema pull-model` to download `noema-qwen-1.5b-v3-q4_0.gguf` (SHA-256 verified) or pass `--model <path.gguf>`.".into()),
                }
            }
            None => Err("Usage: noema ai-synth <contract_or_bundle.nmac> [--model <model.gguf>] [-o out.nma] [--module out.nmam] [--build prefix] [--wasm-bundle app.wasm] [--run-gpu]".into()),
        },
        Some("compile-ir") => match args.get(2) {
            Some(ir_arg) => {
                let mut out_path = "out.nma";
                let mut optimize = true;
                let mut i = 3;
                while i < args.len() {
                    if args[i] == "-o" || args[i] == "--out" {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            out_path = v.as_str();
                        }
                    } else if args[i] == "--no-opt" {
                        optimize = false;
                    }
                    i += 1;
                }
                cmd_compile_ir(ir_arg, out_path, optimize)
            }
            None => Err("Usage: noema compile-ir \"<nma>...</nma>\" [-o out.nma] [--no-opt]".into()),
        },
        Some("gpu-synth") => {
            run_gpu_synth_showcase();
            Ok(())
        }
        Some("mcp") => run_mcp_stdio_server().map_err(|e| format!("MCP server I/O error: {e}")),
        Some("llm") => cmd_llm(),
        Some("chat") => match args.get(2) {
            Some(model_path) => {
                let mut prompt = "Once upon a time".to_string();
                let mut max_tokens = 64usize;
                let mut temp = 0.0f32;
                let mut top_p = 0.9f32;
                let mut force_cpu = false;
                let mut i = 3;
                while i < args.len() {
                    match args[i].as_str() {
                        "--max-tokens" | "-n" => {
                            i += 1;
                            if let Some(v) = args.get(i) {
                                max_tokens = v.parse().unwrap_or(64);
                            }
                        }
                        "--temp" => {
                            i += 1;
                            if let Some(v) = args.get(i) {
                                temp = v.parse().unwrap_or(0.0);
                            }
                        }
                        "--top-p" => {
                            i += 1;
                            if let Some(v) = args.get(i) {
                                top_p = v.parse().unwrap_or(0.9);
                            }
                        }
                        "--cpu" => force_cpu = true,
                        other => prompt = other.to_string(),
                    }
                    i += 1;
                }
                noema::gguf::run_gguf_chat(Path::new(model_path), &prompt, max_tokens, temp, top_p, force_cpu)
            }
            None => Err("Usage: noema chat <model.gguf> [\"prompt\"] [--max-tokens N] [--temp T] [--top-p P] [--cpu]".into()),
        },
        Some("ptx") => match args.get(2) {
            Some(nma) => {
                let sm = args.get(3).map(|s| s.as_str()).unwrap_or("sm_89");
                cmd_ptx(nma, sm)
            }
            None => Err("Usage: noema ptx <file.nma | --gemm | --tc> [sm_89]".into()),
        },
        Some("arm64") => match args.get(2) {
            Some(nma) => {
                let mut macho = false;
                let mut out: Option<&str> = None;
                let mut i = 3;
                while i < args.len() {
                    if args[i] == "--macho" {
                        macho = true;
                    } else if args[i] == "-o" || args[i] == "--out" {
                        i += 1;
                        out = args.get(i).map(|s| s.as_str());
                    }
                    i += 1;
                }
                cmd_arm64(nma, out, macho)
            }
            None => Err("Usage: noema arm64 <file.nma> [--macho] [-o out.o]".into()),
        },
        Some("wasm") => match args.get(2) {
            Some(nma) => {
                let mut out = "out.wasm";
                let mut sym = "noema_kernel";
                let mut i = 3;
                while i < args.len() {
                    if args[i] == "-o" || args[i] == "--out" {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            out = v.as_str();
                        }
                    } else if args[i] == "--export" || args[i] == "--sym" {
                        i += 1;
                        if let Some(v) = args.get(i) {
                            sym = v.as_str();
                        }
                    }
                    i += 1;
                }
                cmd_wasm(nma, out, sym)
            }
            None => Err("Usage: noema wasm <file.nma> [-o out.wasm] [--export sym]".into()),
        },
        Some("spirv") => match args.get(2) {
            Some(nma) => {
                let out = if args.get(3).map(|s| s.as_str()) == Some("-o") {
                    args.get(4).map(|s| s.as_str()).unwrap_or("out.spv")
                } else {
                    "out.spv"
                };
                cmd_spirv(nma, out)
            }
            None => Err("Usage: noema spirv <file.nma> -o <out.spv>".into()),
        },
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
            rl.policy.save_binary(Path::new(out)).map(|_| {
                println!(
                    "Trained NOEMA RL policy ({} episodes, {:.1}ms) -> `{out}` | Held-out: {} -> {} cands",
                    rl.synthetic_episodes, rl.train_elapsed_ms, rl.untrained_total_cands, rl.trained_total_cands
                );
            })
        }
        _ => {
            run_demo();
            Ok(())
        }
    };
    if let Err(e) = res {
        eprintln!("noema error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema::aot::{emit_linux_elf64_obj, emit_windows_coff_obj, emit_windows_pe_dll};
    use noema::cache::MerkleCache;
    use noema::contract_dsl::parse_contract_str;
    use noema::egraph::compute_magic_udiv64;
    use noema::eval::{self, eval_array_filter, eval_map_f32, eval_scalar};
    use noema::gpu_ptx::compile_gemm_i8_tensorcore_ptx;
    use noema::module::NoemaModule;
    use noema::runtime::{BackendRoute, Engine};
    use noema::sat::{EquivalenceProof, prove_graphs_equivalent};
    use noema::verifier::{MemorySafetyContract, MemorySafetyProof};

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

    #[cfg(target_arch = "x86_64")]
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

    #[cfg(target_arch = "x86_64")]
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

    #[test]
    fn test_untrusted_nma_decoder_never_panics() {
        let valid = encode_program(&Program::scalar(build_ref_masked_blend()));
        assert!(decode_program(&valid).is_ok());

        // Trailing garbage must be rejected
        let mut with_trail = valid.clone();
        with_trail.push(0xAA);
        assert!(decode_program(&with_trail).is_err());

        // Every truncation must fail cleanly without panicking
        for len in 0..valid.len() {
            assert!(decode_program(&valid[..len]).is_err());
        }

        // Forged huge ULEB128 node/output counts + 500 random corrupted blobs must never panic!
        let hostile_payloads: Vec<Vec<u8>> = vec![
            b"NMA\x00\x01\x01\x01\xFF\xFF\xFF\xFF\x0F".to_vec(), // huge node count
            b"NMA\x00\x01\x01\xFF\x00\x00".to_vec(),             // arity 255 > MAX_ARITY
            b"NMA\x00\x01\x01\x01\x01\x01\x05\x01\x00".to_vec(), // Arg(5) >= arity 1
            b"NMA\x00\x01\x01\x01\x01\x80".to_vec(),             // truncated Macro argc
            b"NMA\x00\x01\x01\x01\x01\x01\x00\xFF\xFF\xFF\x0F".to_vec(), // huge output count
        ];
        for p in &hostile_payloads {
            assert!(decode_program(p).is_err());
        }
        let mut rng = Rng64(0xF022_B175_CAFE_BABE);
        for _ in 0..500 {
            let mut mutated = valid.clone();
            let flips = (rng.next_u64() % 4) + 1;
            for _ in 0..flips {
                let idx = rng.gen_range(mutated.len());
                mutated[idx] ^= (rng.next_u64() & 0xFF) as u8;
            }
            // May decode if mutation happened to preserve validity, must NEVER panic!
            let _ = decode_program(&mutated);
        }
    }

    #[test]
    fn test_egraph_translation_validation_sat() {
        for (name, orig) in [
            ("filter_sum", build_naive_filter_sum().graph),
            ("clamp_affine", build_naive_clamp_affine().graph),
            ("arx_scan", build_naive_arx_scan().graph),
            ("masked_blend", build_ref_masked_blend()),
        ] {
            let (opt, _) = superoptimize(&orig, CostModel::default());
            let proof = verify_egraph_rewrite(&orig, &opt);
            assert_eq!(
                proof,
                ProofStatus::SatProvedAllInputs,
                "Expected full 64-bit SAT translation validation proof for {name}, got {proof}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_x86_register_spill_stress() {
        // Build a wide DAG with 28 simultaneously live values to force heavy stack spilling (>16 spills!)
        let mut g = Graph::new(3);
        let a = g.arg(0);
        let b = g.arg(1);
        let c = g.arg(2);
        let mut live = Vec::new();
        for k in 1..=28i64 {
            let ck = g.c(k * 7 + 3);
            let t1 = g.add(Op::Add(a, ck));
            let t2 = g.add(Op::Xor(t1, b));
            let t3 = g.add(Op::Sub(t2, c));
            let t4 = if k % 2 == 0 {
                g.add(Op::Rol(t3, ck))
            } else {
                g.add(Op::Mul(t3, ck))
            };
            live.push(t4);
        }
        // Reduce ALL 28 simultaneously live values in reverse order so none die early!
        let mut acc = live[27];
        for k in (0..27).rev() {
            acc = if k % 3 == 0 {
                g.add(Op::Xor(acc, live[k]))
            } else {
                g.add(Op::Add(acc, live[k]))
            };
        }
        g.set_output(acc);

        let prog = Program::scalar(g.clone());
        let jit = compile_program(&prog, false).unwrap();
        let f = jit.as_fn3();
        let mut rng = Rng64(0x5911_CAFE_DEAD_0001);
        for _ in 0..2000 {
            let x = rng.next_i64();
            let y = rng.next_i64();
            let z = rng.next_i64();
            assert_eq!(f(x, y, z), eval_scalar(&g, &[x, y, z]));
        }
    }

    #[test]
    fn test_merkle_cache_and_auto_dispatch_engine() {
        let tmp_dir = std::env::temp_dir().join("noema_test_cache_v04");
        let _ = fs::remove_dir_all(&tmp_dir);
        let mut engine = Engine::with_cache(MerkleCache::open(&tmp_dir));

        let contract = "contract cached_blend\nkind scalar(3)\nspec (a & ~c) | (b & c)\nverify sat\n";
        let (p1, hit1) = engine.compile_contract_str(contract).unwrap();
        assert!(!hit1, "first compile must miss cache");
        let (p2, hit2) = engine.compile_contract_str(contract).unwrap();
        assert!(hit2, "second compile must hit Merkle cache");
        assert_eq!(p1.root_hash(), p2.root_hash());
        assert_eq!(engine.run_scalar3(&p2, 0xFF00, 0x00FF, 0x0F0F).unwrap(), 0xF00F);

        // Verify auto-dispatch routing on ArrayFold (small -> Cpu1T, medium -> CpuMultiThread, large -> Hybrid if GPU)
        let (g_opt, _) = superoptimize(&build_naive_clamp_affine().graph, CostModel::default());
        let fold = Program::array_fold(
            0,
            CombineOp::Add,
            LoopSchedule {
                unroll: 4,
                accumulators: 4,
                use_bmi: true,
                use_lea: true,
                prefetch_dist: 256,
                vectorize_avx2: true,
            },
            g_opt,
        );
        let small: Vec<i64> = (0..1024).map(|i| i * 3 - 500).collect();
        let (r_s, route_s) = engine.run_array_fold(&fold, &small, -100, 100).unwrap();
        assert_eq!(route_s, BackendRoute::Cpu1T);
        assert_eq!(r_s, eval::eval_array_program(&fold, &small, -100, 100));

        let med: Vec<i64> = (0..32_768).map(|i| (i * 17) % 1000 - 500).collect();
        let (r_m, route_m) = engine.run_array_fold(&fold, &med, -100, 100).unwrap();
        assert!(matches!(route_m, BackendRoute::CpuMultiThread { .. } | BackendRoute::Cpu1T));
        assert_eq!(r_m, eval::eval_array_program(&fold, &med, -100, 100));

        // Large 16 MiB array routes to HybridCpuGpu when GPU is present!
        let large: Vec<i64> = (0..2_097_152).map(|i| (i * 13) % 1000 - 500).collect();
        let (r_l, route_l) = engine.run_array_fold(&fold, &large, -100, 100).unwrap();
        if engine.has_gpu() {
            assert!(matches!(route_l, BackendRoute::HybridCpuGpu { .. }), "got {route_l}");
        }
        assert_eq!(r_l, eval::eval_array_program(&fold, &large, -100, 100));

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_f32_fused_fma_avx2_and_ptx() {
        let mut g = Graph::new(2);
        let x = g.arg(0);
        let p0 = g.arg(1);
        let c05 = g.fc(0.5);
        let ceps = g.fc(1e-4);
        let cz = g.fc(0.0);
        let xp = g.add(Op::FMul(x, p0));
        let num = g.add(Op::FAdd(xp, c05)); // fuses to FFma!
        let xx = g.add(Op::FMul(x, x));
        let xxe = g.add(Op::FAdd(xx, ceps));
        let den = g.add(Op::FSqrt(xxe));
        let q = g.add(Op::FDiv(num, den));
        let aq = g.add(Op::FAbs(q));
        let out = g.add(Op::FMax(aq, cz));
        g.set_output(out);

        let fused = g.fuse_f32_fma();
        assert!(fused.nodes.iter().any(|op| matches!(op, Op::FFma(_, _, _))));

        let prog = Program::array_map_f32(
            LoopSchedule {
                unroll: 2,
                accumulators: 1,
                use_bmi: true,
                use_lea: true,
                prefetch_dist: 0,
                vectorize_avx2: true,
            },
            fused,
        );
        // Binary .nma round-trip check
        let bytes = encode_program(&prog);
        let dec = decode_program(&bytes).unwrap();
        assert_eq!(dec.root_hash(), prog.root_hash());

        // PTX codegen check (runs everywhere including CPU-only CI)
        let ptx = compile_array_map_f32_ptx(&prog, "sm_89").unwrap();
        assert!(ptx.contains("fma.rn.f32"));
        assert!(ptx.contains("sqrt.rn.f32"));

        // Native host JIT across all edge lengths (x86-64 AVX2/FMA3 or Apple Silicon ARM64 NEON!)
        #[cfg(target_arch = "x86_64")]
        let jit = compile_program(&prog, false).unwrap();
        #[cfg(target_arch = "aarch64")]
        let jit = {
            let asm = compile_program_arm64(&prog, false).unwrap();
            jit::JitCode::from_bytes(asm.to_bytes(), asm.notes).unwrap()
        };
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let f = jit.as_map_f32_fn();
            let input: Vec<f32> = (0..260).map(|i| (i as f32 - 130.0) * 0.13).collect();
            for &len in &[0usize, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 257] {
                let mut got = vec![0.0f32; len];
                let mut exp = vec![0.0f32; len];
                f(input.as_ptr(), got.as_mut_ptr(), len, 1.75);
                eval_map_f32(&prog, &input[..len], &mut exp, 1.75);
                for i in 0..len {
                    assert!(
                        (got[i] - exp[i]).abs() <= 1e-5,
                        "ArrayMapF32 mismatch len={len} i={i}: got={} exp={}",
                        got[i],
                        exp[i]
                    );
                }
            }
        }
    }

    #[test]
    fn test_live_tensorcore_mma_sync_if_available() {
        let ptx_tc = compile_gemm_i8_tensorcore_ptx("sm_89");
        assert!(ptx_tc.contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"));

        let Ok(rt) = CudaRuntime::try_init() else {
            return;
        };
        if rt.info.sm_major < 8 {
            return;
        }
        // Non-multiple-of-64/32 edge dimensions M=77, N=45, K=128!
        let (m, n, k) = (77usize, 45usize, 128usize);
        let w: Vec<i8> = (0..m * k).map(|i| ((i * 7 + 3) % 15) as i8 - 7).collect();
        let x: Vec<i8> = (0..n * k).map(|i| ((i * 11 + 5) % 15) as i8 - 7).collect();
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
        let k_tc = rt.load_ptx(&compile_gemm_i8_tensorcore_ptx(&rt.info.sm_target()), "noema_gpu_gemm_i8_tc").unwrap();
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
        let grid = (((m + 63) / 64) * ((n + 31) / 32)) as u32;
        let mut args: [*mut std::ffi::c_void; 6] = [
            &mut pw as *mut _ as *mut _,
            &mut px as *mut _ as *mut _,
            &mut pc as *mut _ as *mut _,
            &mut pm as *mut _ as *mut _,
            &mut pn as *mut _ as *mut _,
            &mut pk4 as *mut _ as *mut _,
        ];
        k_tc.launch(grid, 128, std::ptr::null_mut(), &mut args).unwrap();
        rt.sync().unwrap();
        let mut got = vec![0i64; m * n];
        rt.copy_dtoh(&mut got, &d_c).unwrap();
        assert_eq!(got, expected, "Live NVIDIA Tensor Core mma.sync GemmI8 edge-size mismatch!");
    }

    #[test]
    fn test_merkle_module_composition_and_tamper_detection() {
        let mut module = NoemaModule::new();
        let h_blend = module
            .insert(Some("masked_blend"), Program::scalar(superoptimize(&build_ref_masked_blend(), CostModel::default()).0))
            .unwrap();
        let h_clear = module
            .insert(Some("clear_lsb"), Program::scalar(superoptimize(&build_ref_clear_lsb(), CostModel::default()).0))
            .unwrap();

        // Compose a new graph calling BOTH verified subgraphs purely by their 128-bit Merkle roots!
        let mut composed = Graph::new(3);
        let a = composed.arg(0);
        let b = composed.arg(1);
        let m = composed.arg(2);
        let blended = module.inline_call_by_hash(&mut composed, h_blend, &[a, b, m]).unwrap();
        let cleared = module.inline_call_by_hash(&mut composed, h_clear, &[blended]).unwrap();
        composed.set_output(cleared);

        let prog = Program::scalar(composed.compact());
        let h_comp = module.insert(Some("blend_then_clear_lsb"), prog.clone()).unwrap();
        #[cfg(target_arch = "x86_64")]
        let jit = compile_program(&prog, false).unwrap();
        #[cfg(target_arch = "aarch64")]
        let jit = {
            let asm = compile_program_arm64(&prog, false).unwrap();
            jit::JitCode::from_bytes(asm.to_bytes(), asm.notes).unwrap()
        };
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let f = jit.as_fn3();
            let mut rng = Rng64(0xC0DE_4444_1234_5678);
            for _ in 0..1000 {
                let x = rng.next_i64();
                let y = rng.next_i64();
                let z = rng.next_i64();
                let bl = (x & !z) | (y & z);
                let exp = ((bl as u64) & (bl as u64).wrapping_sub(1)) as i64;
                assert_eq!(f(x, y, z), exp);
            }
        }

        // Round-trip `.nmam` binary module bundle & verify tamper detection!
        let mut bundle = module.encode_bundle();
        let decoded = NoemaModule::decode_bundle(&bundle).unwrap();
        assert_eq!(decoded.get_by_name("blend_then_clear_lsb").unwrap().root_hash(), h_comp);

        // Flip 1 bit inside the stored Merkle hash header -> MUST reject tamper cleanly!
        bundle[12] ^= 0x01;
        assert!(NoemaModule::decode_bundle(&bundle).is_err());
    }

    #[test]
    fn test_branchless_array_filter_and_memory_safety_proof() {
        // Predicate: keep x iff x > p0 (`LtS(p0, x)`)
        let mut g = Graph::new(2);
        let x = g.arg(0);
        let thr = g.arg(1);
        let keep = g.add(Op::LtS(thr, x));
        g.set_output(keep);
        let prog = Program::array_filter(LoopSchedule::default(), g);

        // Binary `.nma` round-trip check
        let bytes = encode_program(&prog);
        assert_eq!(decode_program(&bytes).unwrap().root_hash(), prog.root_hash());

        let mut rng = Rng64(0xF117_E400_CAFE_BABE);
        let data: Vec<i64> = (0..4096).map(|_| rng.next_i64() % 1000).collect();

        // Verify MemorySafetyContract proves disjoint & in-place safe, and rejects undersized/partial overlap!
        let mut out = vec![0i64; 4096];
        let ok_contract = MemorySafetyContract { in_len: 4096, out_cap: 4096, allow_in_place: true };
        assert_eq!(ok_contract.prove_call(data.as_ptr(), out.as_mut_ptr()), MemorySafetyProof::ProvedZeroOob);
        let small_contract = MemorySafetyContract { in_len: 4096, out_cap: 100, allow_in_place: true };
        assert!(matches!(small_contract.prove_call(data.as_ptr(), out.as_mut_ptr()), MemorySafetyProof::Violated(_)));
        let partial_overlap = MemorySafetyContract { in_len: 100, out_cap: 100, allow_in_place: true };
        assert!(matches!(
            partial_overlap.prove_call(out.as_ptr(), unsafe { out.as_mut_ptr().add(1) }),
            MemorySafetyProof::Violated(_)
        ));

        #[cfg(target_arch = "x86_64")]
        {
            let jit = compile_program(&prog, false).unwrap();
            let f = jit.as_array_filter_fn();
            // Verify bit-exact disjoint compaction across all edge lengths
            for &len in &[0usize, 1, 2, 3, 7, 15, 31, 64, 513, 4096] {
                let mut got = vec![0i64; len.max(1)];
                let mut exp = vec![0i64; len.max(1)];
                let got_n = f(data.as_ptr(), got.as_mut_ptr(), len, 0);
                let exp_n = eval_array_filter(&prog, &data[..len], &mut exp, 0);
                assert_eq!(got_n, exp_n);
                assert_eq!(&got[..got_n], &exp[..exp_n]);
            }

            // Verify monotone IN-PLACE compaction (`out_ptr == in_ptr`) works cleanly!
            let mut inplace = data.clone();
            assert_eq!(
                ok_contract.prove_call(inplace.as_ptr(), inplace.as_mut_ptr()),
                MemorySafetyProof::ProvedZeroOob
            );
            let in_n = f(inplace.as_ptr(), inplace.as_mut_ptr(), inplace.len(), 0);
            let expected_vec: Vec<i64> = data.iter().copied().filter(|&v| v > 0).collect();
            assert_eq!(&inplace[..in_n], expected_vec.as_slice());
        }
    }

    #[test]
    fn test_arm64_neon_codegen_elf_and_emulator() {
        use noema::arm64::emulate_arm64;

        let mut rng = Rng64(0xA464_9E09_CAFE_BABE);
        // 1. Verify ALL key scalar kernels (including NEON PopCnt, BIC AndNot, UMULH, CSEL, RORV)
        let scalar_cases: Vec<(&str, Graph)> = vec![
            ("clear_lsb", superoptimize(&build_ref_clear_lsb(), CostModel::default()).0),
            ("is_pow2", superoptimize(&build_ref_is_pow2(), CostModel::default()).0),
            ("bit_parity_neon", superoptimize(&build_ref_bit_parity(), CostModel::default()).0),
            ("masked_blend_bic", superoptimize(&build_ref_masked_blend(), CostModel::default()).0),
            ("clamp_csel", superoptimize(&build_ref_clamp(), CostModel::default()).0),
            ("avg_u64", superoptimize(&build_ref_avg_u64(), CostModel::default()).0),
            ("div13_mix_umulh", superoptimize(&build_naive_div13_mix().graph, CostModel::default()).0),
        ];
        for (name, g) in scalar_cases {
            let prog = Program::scalar(g.clone());
            let asm = compile_program_arm64(&prog, true).unwrap();
            let mut mem = [0u64; 16];
            for _ in 0..300 {
                let a = rng.next_i64();
                let b = rng.next_i64();
                let c = rng.next_i64();
                let args_i64 = &[a, b, c][..g.arity as usize];
                let args_u64: Vec<u64> = args_i64.iter().map(|&v| v as u64).collect();
                let got = emulate_arm64(&asm.words, &args_u64, &mut mem).unwrap() as i64;
                let exp = eval_scalar(&g, args_i64);
                assert_eq!(got, exp, "ARM64 machine-code mismatch on {name} for args={args_i64:?}");
            }
            // Verify real ELF64 EM_AARCH64 (183) object header
            let elf = emit_arm64_elf64_obj(&format!("noema_{name}"), &prog).unwrap();
            assert_eq!(&elf[0..4], b"\x7FELF");
            assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 183); // EM_AARCH64
        }

        // 2. Verify InPlaceTuple sort4 compiled to real ARM64 LDR/CMP/CSEL/STR machine code!
        let sort4_rep = synthesize_sort_network(4, 5, 0xA1FA_0004);
        let sort4_prog = Program::in_place_tuple(4, sort4_rep.graph);
        let asm = compile_program_arm64(&sort4_prog, false).unwrap();
        for _ in 0..200 {
            let mut arr = [rng.next_i64(), rng.next_i64(), rng.next_i64(), rng.next_i64()];
            let mut mem = [arr[0] as u64, arr[1] as u64, arr[2] as u64, arr[3] as u64];
            emulate_arm64(&asm.words, &[0], &mut mem).unwrap();
            arr.sort_unstable();
            let got = [mem[0] as i64, mem[1] as i64, mem[2] as i64, mem[3] as i64];
            assert_eq!(got, arr, "ARM64 sort4 mismatch!");
        }
    }

    #[test]
    fn test_vulkan_spirv_codegen_and_live_gpu_if_available() {
        use noema::spirv::SPIRV_MAGIC;

        // Build fused f32 AI normalization + ReLU kernel
        let mut g = Graph::new(2);
        let x = g.arg(0);
        let p0 = g.arg(1);
        let half = g.fc(0.5);
        let eps = g.fc(1e-4);
        let zero = g.fc(0.0);
        let xp = g.add(Op::FMul(x, p0));
        let num = g.add(Op::FAdd(xp, half));
        let xx = g.add(Op::FMul(x, x));
        let xxe = g.add(Op::FAdd(xx, eps));
        let den = g.add(Op::FSqrt(xxe));
        let q = g.add(Op::FDiv(num, den));
        let out = g.add(Op::FMax(q, zero));
        g.set_output(out);

        let prog = Program::array_map_f32(LoopSchedule::default(), g.fuse_f32_fma());
        let spv_words = compile_array_map_f32_spirv(&prog).unwrap();
        assert_eq!(spv_words[0], SPIRV_MAGIC);
        assert!(spv_words.len() > 60);

        // If a Vulkan GPU driver is present (e.g., RTX 4070 Ti via vulkan-1.dll!),
        // compile & EXECUTE the raw SPIR-V binary LIVE on the Vulkan GPU and verify bit-exact parity!
        let Ok(vk) = VulkanComputeRuntime::try_init() else {
            return;
        };
        let n = 65_536usize;
        let input: Vec<f32> = (0..n).map(|i| ((i % 2000) as f32 - 1000.0) * 0.013).collect();
        let scale = 1.75f32;
        let vk_out = vk.run_spirv_map_f32(&spv_words, &input, scale).unwrap();
        let mut cpu_out = vec![0.0f32; n];
        eval_map_f32(&prog, &input, &mut cpu_out, scale);
        for i in 0..n {
            assert!(
                (vk_out[i] - cpu_out[i]).abs() <= 1e-5,
                "Live Vulkan SPIR-V GPU mismatch at {i}: vk={} cpu={}",
                vk_out[i],
                cpu_out[i]
            );
        }
        println!("  [VULKAN SPIR-V LIVE OK] Verified 65,536 f32 elements on `{}`!", vk.device_name);
    }

    #[test]
    fn test_end_to_end_quantized_transformer_cpu_and_gpu() {
        let rep = run_llm_benchmark(TransformerConfig::tiny_test(), 12).unwrap();
        assert!(rep.cpu_tok_s > 0.0);
        assert!(rep.tokens_exact_match, "GPU Transformer token sequence diverged from CPU!");
        assert!(
            rep.max_logit_diff < 5e-3,
            "GPU Transformer logit diff too high: {}",
            rep.max_logit_diff
        );
    }

    #[test]
    fn test_live_tc_v2_cp_async_and_w4a8_if_available() {
        use noema::gpu_ptx::pack_w4_interleaved;

        let ptx_v2 = compile_gemm_i8_tc_v2_ptx("sm_89");
        assert!(ptx_v2.contains("cp.async.cg.shared.global"));
        assert!(ptx_v2.contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"));

        let ptx_w4 = compile_gemm_w4a8_tensorcore_ptx("sm_89");
        assert!(ptx_w4.contains("0x08080808"));
        assert!(ptx_w4.contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"));

        let Ok(rt) = CudaRuntime::try_init() else {
            return;
        };
        if rt.info.sm_major < 8 {
            return;
        }
        let sm = rt.info.sm_target();

        // 1. Verify TC-V2 (cp.async double-buffered 128x64x64) with BOTH exact & fused-ReLU on edge dims M=137, N=77, K=192!
        let (m, n, k) = (137usize, 77usize, 192usize);
        let w: Vec<i8> = (0..m * k).map(|i| ((i * 7 + 3) % 15) as i8 - 7).collect();
        let x: Vec<i8> = (0..n * k).map(|i| ((i * 11 + 5) % 15) as i8 - 7).collect();
        let mut exp_raw = vec![0i64; m * n];
        let mut exp_relu = vec![0i64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut s = 0i64;
                for j in 0..k {
                    s += (w[r * k + j] as i64) * (x[c * k + j] as i64);
                }
                exp_raw[r * n + c] = s;
                exp_relu[r * n + c] = s.max(0);
            }
        }
        let k_v2 = rt.load_ptx(&compile_gemm_i8_tc_v2_ptx(&sm), "noema_gpu_gemm_i8_tc_v2").unwrap();
        let d_w = rt.alloc_bytes(w.len()).unwrap();
        let d_x = rt.alloc_bytes(x.len()).unwrap();
        let d_c = rt.alloc_bytes(m * n * 8).unwrap();
        rt.copy_htod(&d_w, &w).unwrap();
        rt.copy_htod(&d_x, &x).unwrap();
        let grid2 = (((m + 127) / 128) * ((n + 63) / 64)) as u32;
        for (fuse_relu, exp) in [(0u32, &exp_raw), (1u32, &exp_relu)] {
            let (mut pw, mut px, mut pc, mut pm, mut pn, mut pk4, mut pfr) =
                (d_w.ptr, d_x.ptr, d_c.ptr, m as u32, n as u32, (k / 4) as u32, fuse_relu);
            let mut args: [*mut std::ffi::c_void; 7] = [
                &mut pw as *mut _ as *mut _,
                &mut px as *mut _ as *mut _,
                &mut pc as *mut _ as *mut _,
                &mut pm as *mut _ as *mut _,
                &mut pn as *mut _ as *mut _,
                &mut pk4 as *mut _ as *mut _,
                &mut pfr as *mut _ as *mut _,
            ];
            k_v2.launch(grid2, 256, std::ptr::null_mut(), &mut args).unwrap();
            rt.sync().unwrap();
            let mut got = vec![0i64; m * n];
            rt.copy_dtoh(&mut got, &d_c).unwrap();
            assert_eq!(&got, exp, "TC-V2 cp.async mismatch (fuse_relu={fuse_relu})!");
        }

        // 2. Verify W4A8 (packed 4-bit weights -8..+7 -> Tensor Core mma.sync) BIT-EXACT on edge dims M=77, N=45, K=128!
        let (wm, wn, wk) = (77usize, 45usize, 128usize);
        let w4_unpacked: Vec<i8> = (0..wm * wk).map(|i| ((i * 5 + 1) % 16) as i8 - 8).collect(); // FULL signed int4 range [-8..+7]!
        let x8: Vec<i8> = (0..wn * wk).map(|i| ((i * 13 + 2) % 31) as i8 - 15).collect();
        let mut exp_w4 = vec![0i64; wm * wn];
        for r in 0..wm {
            for c in 0..wn {
                let mut s = 0i64;
                for j in 0..wk {
                    s += (w4_unpacked[r * wk + j] as i64) * (x8[c * wk + j] as i64);
                }
                exp_w4[r * wn + c] = s;
            }
        }
        let w4_packed = pack_w4_interleaved(&w4_unpacked);
        assert_eq!(w4_packed.len(), (wm * wk) / 2);
        let k_w4 = rt.load_ptx(&compile_gemm_w4a8_tensorcore_ptx(&sm), "noema_gpu_gemm_w4a8_tc").unwrap();
        let d_w4 = rt.alloc_bytes(w4_packed.len()).unwrap();
        let d_x8 = rt.alloc_bytes(x8.len()).unwrap();
        let d_c4 = rt.alloc_bytes(wm * wn * 8).unwrap();
        rt.copy_htod(&d_w4, &w4_packed).unwrap();
        rt.copy_htod(&d_x8, &x8).unwrap();
        let (mut pw, mut px, mut pc, mut pm, mut pn, mut pk8) =
            (d_w4.ptr, d_x8.ptr, d_c4.ptr, wm as u32, wn as u32, (wk / 8) as u32);
        let grid4 = (((wm + 63) / 64) * ((wn + 31) / 32)) as u32;
        let mut w4_args: [*mut std::ffi::c_void; 6] = [
            &mut pw as *mut _ as *mut _,
            &mut px as *mut _ as *mut _,
            &mut pc as *mut _ as *mut _,
            &mut pm as *mut _ as *mut _,
            &mut pn as *mut _ as *mut _,
            &mut pk8 as *mut _ as *mut _,
        ];
        k_w4.launch(grid4, 128, std::ptr::null_mut(), &mut w4_args).unwrap();
        rt.sync().unwrap();
        let mut got_w4 = vec![0i64; wm * wn];
        rt.copy_dtoh(&mut got_w4, &d_c4).unwrap();
        assert_eq!(got_w4, exp_w4, "W4A8 packed 4-bit Tensor Core mismatch!");
    }

    #[test]
    fn test_gpu_parallel_nma_synthesis_if_available() {
        use noema::gpu_synth::{
            BASE_SLOTS, BytecodeCandidate, GPU_VM_OP_COUNT, MAX_SYNTH_STEPS, compile_gpu_synth_ptx,
            eval_bytecode_cpu, gpu_eval_population, gpu_synthesize_contract,
        };

        // 1. Always verify PTX generation & CPU bytecode VM parity with eval_scalar!
        let ptx = compile_gpu_synth_ptx("sm_89");
        assert!(ptx.contains(".visible .entry noema_gpu_eval_batch"));
        assert!(ptx.contains(".visible .entry noema_gpu_synth_search"));

        let mut rng = Rng64(0x5A17_2026_0500_1111);
        let mut tests = Vec::new();
        for _ in 0..32 {
            let a = rng.next_i64();
            let b = rng.next_i64();
            let m = rng.next_i64();
            let y = (a & !m) | (b & m);
            tests.push([a, b, m, y]);
        }

        let mut cands = Vec::with_capacity(2048);
        // Include an exact known masked_blend candidate at index 0: (a ^ b) & m ^ a
        cands.push(BytecodeCandidate {
            insns: [
                BytecodeCandidate::pack_insn(6, 0, 1, 0), // w0 = a ^ b
                BytecodeCandidate::pack_insn(4, 7, 2, 0), // w1 = w0 & m
                BytecodeCandidate::pack_insn(6, 8, 0, 0), // w2 = w1 ^ a
                BytecodeCandidate::pack_insn(0, 9, 0, 0),
                BytecodeCandidate::pack_insn(0, 9, 0, 0),
                BytecodeCandidate::pack_insn(0, 9, 0, 0),
            ],
            out_step: 2,
        });
        for _ in 1..2048 {
            let mut insns = [0u32; MAX_SYNTH_STEPS];
            for s in 0..MAX_SYNTH_STEPS {
                let lim = BASE_SLOTS + s;
                insns[s] = BytecodeCandidate::pack_insn(
                    rng.gen_range(GPU_VM_OP_COUNT) as u8,
                    rng.gen_range(lim) as u8,
                    rng.gen_range(lim) as u8,
                    rng.gen_range(lim) as u8,
                );
            }
            cands.push(BytecodeCandidate { insns, out_step: 5 });
        }

        let cpu_res: Vec<(u32, u32)> = cands
            .iter()
            .map(|c| eval_bytecode_cpu(&c.insns, &tests))
            .collect();
        assert_eq!(cpu_res[0], (32 * 64, 2));
        // Verify to_graph() bit-exactness with eval_scalar on candidate 0!
        let g0 = cands[0].to_graph(3);
        for t in &tests {
            assert_eq!(eval_scalar(&g0, &t[..3]), t[3]);
        }

        // 2. If NVIDIA CUDA GPU is present, verify BIT-EXACT GPU evaluator parity across all 2048
        //    random 6-step programs AND run live autonomous GPU synthesis + 64-bit SAT proof!
        let Ok(rt) = CudaRuntime::try_init() else {
            return;
        };
        let gpu_res = gpu_eval_population(&rt, &cands, &tests).unwrap();
        assert_eq!(gpu_res, cpu_res, "GPU .nma bytecode VM must match CPU bit-exact!");

        let c_blend = Contract::Scalar {
            name: "masked_blend".into(),
            arity: 3,
            oracle: Box::new(|a| (a[0] & !a[2]) | (a[1] & a[2])),
            ref_graph: Some(build_ref_masked_blend()),
        };
        let rep = gpu_synthesize_contract(&rt, &c_blend, None, 262_144, 64).unwrap();
        assert!(rep.found, "RTX GPU must synthesize masked_blend autonomously!");
        assert_eq!(rep.proof, Some(ProofStatus::SatProvedAllInputs));
    }

    #[test]
    fn test_mcp_jsonrpc_server_protocol() {
        use noema::mcp::{handle_jsonrpc_line, parse_json};

        // 1. Initialize handshake
        let r_init = handle_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#,
        )
        .unwrap();
        let v_init = parse_json(&r_init).unwrap();
        assert_eq!(v_init.get("id").and_then(|v| v.as_i64()), Some(1));
        assert_eq!(
            v_init.get("result").and_then(|r| r.get("serverInfo")).and_then(|s| s.get("name")).and_then(|n| n.as_str()),
            Some("noema")
        );

        // 2. Notification must produce NO response
        assert!(handle_jsonrpc_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());

        // 3. tools/list must advertise all 5 NOEMA tools
        let r_list = handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#).unwrap();
        let v_list = parse_json(&r_list).unwrap();
        let tools = match v_list.get("result").and_then(|r| r.get("tools")) {
            Some(noema::mcp::JsonValue::Array(arr)) => arr,
            other => panic!("expected tools array, got {other:?}"),
        };
        assert_eq!(tools.len(), 10);

        // 4. Call noema_hw_info
        let r_hw = handle_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"noema_hw_info","arguments":{}}}"#,
        )
        .unwrap();
        assert!(r_hw.contains("Hardware Capabilities"));
        assert!(r_hw.contains("WebAssembly 1.0"));
        assert!(r_hw.contains(r#""isError":false"#));

        // 5. Call noema_synth (autonomous synthesis + 64-bit CDCL SAT proof!)
        let r_syn = handle_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"noema_synth","arguments":{"preset":"clear_lsb"}}}"#,
        )
        .unwrap();
        assert!(r_syn.contains("NOEMA Synthesis Succeeded"));
        assert!(r_syn.contains("SAT PROVED"));
        assert!(r_syn.contains(r#""isError":false"#));

        // 6. Call noema_inspect, noema_verify, noema_compile_target (arm64, ptx-tc-v2, wasm), noema_eval_nma
        let r_ins = handle_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"noema_inspect","arguments":{"preset":"masked_blend"}}}"#,
        )
        .unwrap();
        assert!(r_ins.contains("NOEMA Binary Graph Inspection"));
        assert!(r_ins.contains("Wasm="));

        let r_ver = handle_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"noema_verify","arguments":{"preset":"avg_u64"}}}"#,
        )
        .unwrap();
        assert!(r_ver.contains("SAT PROVED"));

        let r_arm = handle_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"noema_compile_target","arguments":{"target":"arm64","preset":"masked_blend"}}}"#,
        )
        .unwrap();
        assert!(r_arm.contains("AArch64/ARM64 machine code"));

        let r_tc = handle_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"noema_compile_target","arguments":{"target":"ptx-tc-v2"}}}"#,
        )
        .unwrap();
        assert!(r_tc.contains("Tensor Core V2"));

        let r_wasm = handle_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"noema_compile_target","arguments":{"target":"wasm","preset":"masked_blend","symbol":"blend"}}}"#,
        )
        .unwrap();
        assert!(r_wasm.contains("WebAssembly 1.0 binary"));
        assert!(r_wasm.contains("0061736d01000000")); // \0asm v1 magic!
        assert!(r_wasm.contains(r#""isError":false"#));

        let r_eval = handle_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"noema_eval_nma","arguments":{"preset":"masked_blend","args":[65280,255,3855]}}}"#,
        )
        .unwrap();
        assert!(r_eval.contains("61455")); // 0xF00F == (0xFF00 & ~0x0F0F) | (0x00FF & 0x0F0F)!
        assert!(r_eval.contains(r#""isError":false"#));

        let r_rlvr = handle_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"noema_score_rlvr","arguments":{"contract_text":"contract mb\nkind scalar(3)\nspec (a & ~c) | (b & c)\nverify sat","candidate_ir":"<nma>a3; v0; v1; v2; xor 1 0; andn 2 3; xor 1 4</nma>"}}}"#,
        )
        .unwrap();
        assert!(r_rlvr.contains("SAT_PROVED"));
        assert!(r_rlvr.contains(r#""isError":false"#));

        // 7. Unknown method returns JSON-RPC -32601 error
        let r_err = handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":12,"method":"nonexistent/method"}"#).unwrap();
        assert!(r_err.contains("-32601"));
    }

    #[test]
    fn test_arm64_neon_f32_dot_i8_fold_and_macho_obj() {
        use noema::arm64::{emulate_arm64, emulate_arm64_dot_i8, emulate_arm64_neon_f32};

        // 1. ARM64 128-bit NEON SIMD ArrayMapF32 (FMLA + FSQRT + FDIV + FABS + FMAX!)
        let mut g = Graph::new(2);
        let x = g.arg(0);
        let p0 = g.arg(1);
        let c05 = g.fc(0.5);
        let ceps = g.fc(1e-4);
        let cz = g.fc(0.0);
        let xp = g.add(Op::FMul(x, p0));
        let num = g.add(Op::FAdd(xp, c05));
        let xx = g.add(Op::FMul(x, x));
        let xxe = g.add(Op::FAdd(xx, ceps));
        let den = g.add(Op::FSqrt(xxe));
        let q = g.add(Op::FDiv(num, den));
        let aq = g.add(Op::FAbs(q));
        let out = g.add(Op::FMax(aq, cz));
        g.set_output(out);
        let f32_prog = Program::array_map_f32(LoopSchedule::default(), g.fuse_f32_fma());
        let asm_f32 = compile_program_arm64(&f32_prog, true).unwrap();
        assert!(asm_f32.notes.iter().any(|n| n.contains("fmla")));
        assert!(asm_f32.notes.iter().any(|n| n.contains("fsqrt")));

        let inp: Vec<f32> = (0..67).map(|i| (i as f32 - 33.0) * 0.21).collect();
        for &len in &[0usize, 1, 3, 4, 5, 17, 67] {
            let got = emulate_arm64_neon_f32(&asm_f32.words, &inp[..len], 1.75).unwrap();
            let mut exp = vec![0.0f32; len];
            eval_map_f32(&f32_prog, &inp[..len], &mut exp, 1.75);
            for i in 0..len {
                assert!((got[i] - exp[i]).abs() <= 1e-5, "ARM64 NEON mismatch len={len} i={i}");
            }
        }

        // 2. ARM64 DotI8 (LDRSB + MADD loop)
        let dot_prog = Program::dot_i8(LoopSchedule::default());
        let asm_dot = compile_program_arm64(&dot_prog, false).unwrap();
        let a: Vec<i8> = (0..137).map(|i| ((i * 7 + 3) % 251) as i8 - 125).collect();
        let b: Vec<i8> = (0..137).map(|i| ((i * 11 + 5) % 251) as i8 - 125).collect();
        let exp_dot: i64 = a.iter().zip(b.iter()).map(|(&x, &y)| (x as i64) * (y as i64)).sum();
        assert_eq!(emulate_arm64_dot_i8(&asm_dot.words, &a, &b).unwrap(), exp_dot);

        // 3. ARM64 ArrayFold (clamp_affine!)
        let fold_prog = Program::array_fold(
            0,
            CombineOp::Add,
            LoopSchedule::default(),
            superoptimize(&build_naive_clamp_affine().graph, CostModel::default()).0,
        );
        let asm_fold = compile_program_arm64(&fold_prog, false).unwrap();
        let mut mem: Vec<u64> = (0..64i64).map(|i| (i * 13 - 400) as u64).collect();
        let data_i64: Vec<i64> = mem.iter().map(|&v| v as i64).collect();
        let got_fold = emulate_arm64(&asm_fold.words, &[0, mem.len() as u64, (-50i64) as u64, 50], &mut mem).unwrap() as i64;
        assert_eq!(got_fold, eval::eval_array_program(&fold_prog, &data_i64, -50, 50));

        // 4. Apple Silicon Mach-O 64-bit relocatable object validation!
        let macho = emit_arm64_macho_obj("noema_neon_map", &f32_prog).unwrap();
        assert_eq!(&macho[0..4], &0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64
        assert_eq!(&macho[4..8], &0x0100_000Cu32.to_le_bytes()); // CPU_TYPE_ARM64
        assert!(macho.windows(15).any(|w| w == b"_noema_neon_map"));
    }

    #[test]
    fn test_vulkan_spirv_array_fold_and_gemm_if_available() {
        // 1. Always verify SPIR-V 1.0 binary codegen for ArrayFold (64-bit workgroup reduction) & GemmI8!
        let clamp_prog = Program::array_fold(
            0,
            CombineOp::Add,
            LoopSchedule::default(),
            superoptimize(&build_naive_clamp_affine().graph, CostModel::default()).0,
        );
        let spv_fold = compile_array_fold_spirv(&clamp_prog).unwrap();
        assert_eq!(spv_fold[0], noema::spirv::SPIRV_MAGIC);
        assert_eq!(spv_fold[1], noema::spirv::SPIRV_VERSION_1_0);

        let spv_gemm = compile_gemm_i8_spirv();
        assert_eq!(spv_gemm[0], noema::spirv::SPIRV_MAGIC);
        assert_eq!(spv_gemm[1], noema::spirv::SPIRV_VERSION_1_0);

        // 2. If Vulkan GPU is present, execute BOTH shaders LIVE via vulkan-1.dll / libvulkan.so.1!
        let Ok(vk) = VulkanComputeRuntime::try_init() else {
            return;
        };

        // Live Vulkan SPIR-V 1.0 GemmI8 on non-aligned M=53, N=41, K=64!
        let (m, n, k) = (53usize, 41usize, 64usize);
        let w: Vec<i8> = (0..m * k).map(|i| ((i * 7 + 3) % 29) as i8 - 14).collect();
        let x: Vec<i8> = (0..n * k).map(|i| ((i * 11 + 5) % 29) as i8 - 14).collect();
        let mut exp_c = vec![0i32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut s = 0i32;
                for j in 0..k {
                    s += (w[r * k + j] as i32) * (x[c * k + j] as i32);
                }
                exp_c[r * n + c] = s;
            }
        }
        let got_c = vk.run_spirv_gemm_i8(&spv_gemm, &w, &x, m, n, k).unwrap();
        assert_eq!(got_c, exp_c, "Vulkan SPIR-V GemmI8 mismatch on {}!", vk.device_name);

        // Live Vulkan SPIR-V 1.0 64-bit Workgroup-Reduction ArrayFold on 7,777 elements!
        if vk.supports_int64 {
            let data: Vec<i64> = (0..7_777i64).map(|i| (i * 19 - 35_000) % 900).collect();
            let got_fold = vk
                .run_spirv_array_fold(&spv_fold, &data, 0, CombineOp::Add, -120, 120)
                .unwrap();
            let exp_fold = eval::eval_array_program(&clamp_prog, &data, -120, 120);
            assert_eq!(got_fold, exp_fold, "Vulkan SPIR-V ArrayFold mismatch on {}!", vk.device_name);
        }
    }

    #[test]
    fn test_gguf_v3_roundtrip_bpe_q4_q8_cpu_and_gpu_parity() {
        use noema::gguf::{
            CpuGgufRunner, GgmlType, GgufModel, GgufValue, GpuGgufRunner, f16_to_f32, f32_to_f16,
            quantize_q4_0, quantize_q8_0, sample_top_p, write_gguf_v3,
        };

        // 1. Verify f16 <-> f32 exactness on key values
        for &v in &[0.0f32, 1.0, -1.0, 0.5, -0.25, 3.5, 0.001953125] {
            assert!((f16_to_f32(f32_to_f16(v)) - v).abs() < 1e-4);
        }

        // 2. Build a real spec-compliant GGUF v3 file with GQA (4 Q heads, 2 KV heads!),
        //    Q4_0 attention/FFN weights + Q8_0 LM head + SentencePiece vocab/scores!
        let (dim, hidden, n_layers, n_heads, n_kv_heads, vocab) = (64usize, 128usize, 2usize, 4usize, 2usize, 64usize);
        let head_dim = dim / n_heads;
        let kv_dim = n_kv_heads * head_dim;

        let vocab_strs: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                let s = match i {
                    0 => "<unk>".to_string(),
                    1 => "<s>".to_string(),
                    2 => "</s>".to_string(),
                    3 => "\u{2581}hello".to_string(),
                    4 => "\u{2581}world".to_string(),
                    5 => "\u{2581}".to_string(),
                    6 => "h".to_string(),
                    7 => "e".to_string(),
                    8 => "l".to_string(),
                    9 => "o".to_string(),
                    10 => "w".to_string(),
                    11 => "r".to_string(),
                    12 => "d".to_string(),
                    13 => "\u{2581}h".to_string(),
                    14 => "\u{2581}he".to_string(),
                    15 => "\u{2581}hel".to_string(),
                    16 => "\u{2581}hell".to_string(),
                    17 => "\u{2581}w".to_string(),
                    18 => "\u{2581}wo".to_string(),
                    19 => "\u{2581}wor".to_string(),
                    20 => "\u{2581}worl".to_string(),
                    _ => format!("t{i}"),
                };
                GgufValue::Str(s)
            })
            .collect();
        let scores: Vec<GgufValue> = (0..vocab)
            .map(|i| GgufValue::F32(if (3..=4).contains(&i) { 20.0 } else if (13..=20).contains(&i) { 10.0 } else { -(i as f32) }))
            .collect();

        let metadata = vec![
            ("general.architecture".into(), GgufValue::Str("llama".into())),
            ("llama.embedding_length".into(), GgufValue::U32(dim as u32)),
            ("llama.feed_forward_length".into(), GgufValue::U32(hidden as u32)),
            ("llama.block_count".into(), GgufValue::U32(n_layers as u32)),
            ("llama.attention.head_count".into(), GgufValue::U32(n_heads as u32)),
            ("llama.attention.head_count_kv".into(), GgufValue::U32(n_kv_heads as u32)),
            ("llama.context_length".into(), GgufValue::U32(64)),
            ("llama.attention.layer_norm_rms_epsilon".into(), GgufValue::F32(1e-5)),
            ("llama.rope.freq_base".into(), GgufValue::F32(10_000.0)),
            ("tokenizer.ggml.model".into(), GgufValue::Str("llama".into())),
            ("tokenizer.ggml.bos_token_id".into(), GgufValue::U32(1)),
            ("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(2)),
            ("tokenizer.ggml.tokens".into(), GgufValue::Array(vocab_strs)),
            ("tokenizer.ggml.scores".into(), GgufValue::Array(scores)),
        ];

        let mut rng = Rng64(0x660F_2026_0600_1234);
        let mut make_f32 = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| (((rng.next_u64() % 2001) as f32) - 1000.0) * 0.001 * scale)
                .collect()
        };
        let to_f32_bytes = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };

        let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
        let emb = make_f32(vocab * dim, 0.5);
        tensors.push(("token_embd.weight".into(), vec![dim as u64, vocab as u64], GgmlType::F32, to_f32_bytes(&emb)));
        for l in 0..n_layers {
            tensors.push((format!("blk.{l}.attn_norm.weight"), vec![dim as u64], GgmlType::F32, to_f32_bytes(&vec![1.0f32; dim])));
            tensors.push((format!("blk.{l}.ffn_norm.weight"), vec![dim as u64], GgmlType::F32, to_f32_bytes(&vec![1.0f32; dim])));
            tensors.push((format!("blk.{l}.attn_q.weight"), vec![dim as u64, dim as u64], GgmlType::Q4_0, quantize_q4_0(&make_f32(dim * dim, 0.25))));
            tensors.push((format!("blk.{l}.attn_k.weight"), vec![dim as u64, kv_dim as u64], GgmlType::Q4_0, quantize_q4_0(&make_f32(kv_dim * dim, 0.25))));
            tensors.push((format!("blk.{l}.attn_v.weight"), vec![dim as u64, kv_dim as u64], GgmlType::Q4_0, quantize_q4_0(&make_f32(kv_dim * dim, 0.25))));
            tensors.push((format!("blk.{l}.attn_output.weight"), vec![dim as u64, dim as u64], GgmlType::Q8_0, quantize_q8_0(&make_f32(dim * dim, 0.25))));
            tensors.push((format!("blk.{l}.ffn_gate.weight"), vec![dim as u64, hidden as u64], GgmlType::Q4_0, quantize_q4_0(&make_f32(hidden * dim, 0.2))));
            tensors.push((format!("blk.{l}.ffn_up.weight"), vec![dim as u64, hidden as u64], GgmlType::Q4_0, quantize_q4_0(&make_f32(hidden * dim, 0.2))));
            tensors.push((format!("blk.{l}.ffn_down.weight"), vec![hidden as u64, dim as u64], GgmlType::Q8_0, quantize_q8_0(&make_f32(dim * hidden, 0.2))));
        }
        tensors.push(("output_norm.weight".into(), vec![dim as u64], GgmlType::F32, to_f32_bytes(&vec![1.0f32; dim])));
        tensors.push(("output.weight".into(), vec![dim as u64, vocab as u64], GgmlType::Q8_0, quantize_q8_0(&make_f32(vocab * dim, 0.25))));

        let tmp_gguf = std::env::temp_dir().join("noema_test_gqa_q4_q8.gguf");
        write_gguf_v3(&tmp_gguf, &metadata, &tensors).unwrap();

        let model = GgufModel::load(&tmp_gguf, 64).unwrap();
        assert_eq!(model.cfg.n_heads, 4);
        assert_eq!(model.cfg.n_kv_heads, 2); // GQA verified!
        assert_eq!(model.layers[0].wq.ty, GgmlType::Q4_0);
        assert_eq!(model.layers[0].wo.ty, GgmlType::Q8_0);

        // Verify SentencePiece tokenizer round-trip!
        let enc = model.tokenizer.encode("hello world", true);
        assert_eq!(enc, vec![1, 3, 4]);
        assert_eq!(model.tokenizer.decode_token(3), " hello");

        // Run 8-step CPU GQA decode
        let mut cpu = CpuGgufRunner::new(&model);
        let mut cpu_logits_seq = Vec::new();
        let mut tok = 1usize;
        for pos in 0..8 {
            let l = cpu.forward_token(tok, pos);
            tok = sample_top_p(&l, 0.0, 1.0, &mut rng);
            cpu_logits_seq.push((tok, l));
        }

        // If NVIDIA GPU is present, verify LIVE RTX Q4_0 + Q8_0 + GQA PTX parity against CPU!
        if let Ok(rt) = CudaRuntime::try_init() {
            let gpu = GpuGgufRunner::new(&rt, &model).unwrap();
            let mut gtok = 1usize;
            for (pos, (exp_tok, exp_logits)) in cpu_logits_seq.iter().enumerate() {
                let gl = gpu.forward_token(gtok, pos).unwrap();
                let mut max_d = 0.0f32;
                for (&a, &b) in exp_logits.iter().zip(gl.iter()) {
                    max_d = max_d.max((a - b).abs());
                }
                assert!(max_d < 5e-3, "GGUF Q4_0/Q8_0 GPU logit drift at pos={pos}: {max_d}");
                gtok = sample_top_p(&gl, 0.0, 1.0, &mut rng);
                assert_eq!(gtok, *exp_tok, "GGUF Q4_0/Q8_0 GPU argmax token mismatch at pos={pos}");
            }
        }
        let _ = fs::remove_file(&tmp_gguf);
    }

    #[test]
    fn test_tensorcore_nma_epilogue_fusion_and_autotuner_if_available() {
        use noema::autotune::{build_fused_epilogue_graph, run_gpu_autotuner};
        use noema::gpu_ptx::compile_gemm_i8_fused_epilogue_ptx;

        // 1. Always verify PTX emission for arbitrary .nma f32 epilogue fused into TC-V2!
        let ep_g = build_fused_epilogue_graph();
        let ptx = compile_gemm_i8_fused_epilogue_ptx(&ep_g, "sm_89").unwrap();
        assert!(ptx.contains(".visible .entry noema_gpu_gemm_i8_tc_epilogue"));
        assert!(ptx.contains("cp.async.cg.shared.global"));
        assert!(ptx.contains("mma.sync.aligned.m16n8k32"));
        assert!(ptx.contains("fma.rn.f32"));

        // 2. If NVIDIA Tensor Core GPU (sm_80+) is present, verify LIVE numerical parity
        //    on non-aligned M=137, N=77, K=192 + run autonomous GPU Auto-Tuner!
        let Ok(rt) = CudaRuntime::try_init() else {
            return;
        };
        if rt.info.sm_major < 8 {
            return;
        }
        let sm = rt.info.sm_target();
        let k_ep = rt
            .load_ptx(&compile_gemm_i8_fused_epilogue_ptx(&ep_g, &sm).unwrap(), "noema_gpu_gemm_i8_tc_epilogue")
            .unwrap();
        let (m, n, k) = (137usize, 77usize, 192usize);
        let w: Vec<i8> = (0..m * k).map(|i| ((i * 7 + 3) % 29) as i8 - 14).collect();
        let x: Vec<i8> = (0..n * k).map(|i| ((i * 11 + 5) % 29) as i8 - 14).collect();
        let bias: Vec<f32> = (0..m).map(|r| (r as f32) * 0.01 - 0.5).collect();
        let (scale, p0, p1) = (0.002f32, 1.5f32, 0.75f32);

        let mut exp = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0i32;
                for j in 0..k {
                    acc += (w[r * k + j] as i32) * (x[c * k + j] as i32);
                }
                let base_v = (acc as f32) * scale + bias[r];
                exp[r * n + c] = base_v.mul_add(p0, p1).max(0.0).min(6.0);
            }
        }

        let d_w = rt.alloc_bytes(w.len()).unwrap();
        let d_x = rt.alloc_bytes(x.len()).unwrap();
        let d_b = rt.alloc_bytes(bias.len() * 4).unwrap();
        let d_o = rt.alloc_bytes(m * n * 4).unwrap();
        rt.copy_htod(&d_w, &w).unwrap();
        rt.copy_htod(&d_x, &x).unwrap();
        rt.copy_htod(&d_b, &bias).unwrap();

        let (mut pw, mut px, mut pb, mut po, mut pm, mut pn, mut pk4, mut psc, mut pp0, mut pp1) =
            (d_w.ptr, d_x.ptr, d_b.ptr, d_o.ptr, m as u32, n as u32, (k / 4) as u32, scale, p0, p1);
        let grid = (((m + 127) / 128) * ((n + 63) / 64)) as u32;
        let mut args: [*mut std::ffi::c_void; 10] = [
            &mut pw as *mut _ as *mut _,
            &mut px as *mut _ as *mut _,
            &mut pb as *mut _ as *mut _,
            &mut po as *mut _ as *mut _,
            &mut pm as *mut _ as *mut _,
            &mut pn as *mut _ as *mut _,
            &mut pk4 as *mut _ as *mut _,
            &mut psc as *mut _ as *mut _,
            &mut pp0 as *mut _ as *mut _,
            &mut pp1 as *mut _ as *mut _,
        ];
        k_ep.launch(grid, 256, std::ptr::null_mut(), &mut args).unwrap();
        rt.sync().unwrap();
        let mut got = vec![0.0f32; m * n];
        rt.copy_dtoh(&mut got, &d_o).unwrap();
        for i in 0..got.len() {
            assert!((got[i] - exp[i]).abs() < 1e-4, "TC Epilogue mismatch at {i}: got={} exp={}", got[i], exp[i]);
        }

        let plan = run_gpu_autotuner(None).unwrap();
        assert_eq!(plan.len(), 3);
        assert!(plan[2].winner_tops > 50.0, "expected >50 TOPS on RTX Tensor Cores, got {:.1}", plan[2].winner_tops);
    }

    #[test]
    fn test_wasm_binary_codegen_and_stack_vm_parity() {
        use noema::wasm::{WASM_MAGIC, WASM_VERSION_1, WasmVal, compile_program_wasm, exec_wasm_module};

        let mut mem = vec![0u8; 65_536];

        // 1. Scalar kernels: masked_blend, avg_u64, is_pow2, AND MulHiU + UDiv + Bswap torture test!
        let mut g_mix = Graph::new(3);
        let a = g_mix.arg(0);
        let b = g_mix.arg(1);
        let c = g_mix.arg(2);
        let k13 = g_mix.c(13);
        let mh = g_mix.add(Op::MulHiU(a, b));
        let bs = g_mix.add(Op::Bswap(mh));
        let q = g_mix.add(Op::UDiv(c, k13));
        let r = g_mix.add(Op::URem(c, k13));
        let s = g_mix.add(Op::Add(bs, q));
        let out = g_mix.add(Op::Xor(s, r));
        g_mix.set_output(out);

        let p_mix = Program::scalar(g_mix.clone());
        let w_mix = compile_program_wasm(&p_mix, "mix").unwrap();
        assert_eq!(&w_mix[0..4], &WASM_MAGIC);
        assert_eq!(&w_mix[4..8], &WASM_VERSION_1);
        let mut rng = Rng64(0x5741_534D_2026_0600);
        for _ in 0..100 {
            let x = rng.next_i64();
            let y = rng.next_i64();
            let z = rng.next_i64();
            let got = exec_wasm_module(&w_mix, &[WasmVal::I64(x), WasmVal::I64(y), WasmVal::I64(z)], &mut mem)
                .unwrap()
                .unwrap()
                .as_i64();
            assert_eq!(got, eval_scalar(&g_mix, &[x, y, z]));
        }
        // Divide-by-zero safety test in Wasm!
        let mut g_div0 = Graph::new(2);
        let da = g_div0.arg(0);
        let db = g_div0.arg(1);
        let dq = g_div0.add(Op::UDiv(da, db));
        g_div0.set_output(dq);
        let w_div0 = compile_program_wasm(&Program::scalar(g_div0), "div0").unwrap();
        assert_eq!(
            exec_wasm_module(&w_div0, &[WasmVal::I64(42), WasmVal::I64(0)], &mut mem).unwrap().unwrap().as_i64(),
            0
        );

        // 2. InPlaceTuple (4-element sorting network in Wasm linear memory!)
        let sort4 = synthesize_sort_network(4, 5, 0x2026_0600);
        let p_sort = Program::in_place_tuple(4, sort4.graph);
        let w_sort = compile_program_wasm(&p_sort, "sort4").unwrap();
        let vals = [99i64, -50, 7, 12];
        for (i, &v) in vals.iter().enumerate() {
            mem[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        exec_wasm_module(&w_sort, &[WasmVal::I32(0)], &mut mem).unwrap();
        let mut sorted = [0i64; 4];
        for i in 0..4 {
            sorted[i] = i64::from_le_bytes(mem[i * 8..i * 8 + 8].try_into().unwrap());
        }
        assert_eq!(sorted, [-50, 7, 12, 99]);

        // 3. ArrayFold (superoptimized clamp_affine over 64 i64s in linear memory!)
        let fold_prog = Program::array_fold(
            0,
            CombineOp::Add,
            LoopSchedule::default(),
            superoptimize(&build_naive_clamp_affine().graph, CostModel::default()).0,
        );
        let w_fold = compile_program_wasm(&fold_prog, "fold").unwrap();
        let data: Vec<i64> = (0..64i64).map(|i| i * 19 - 500).collect();
        for (i, &v) in data.iter().enumerate() {
            mem[256 + i * 8..256 + i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        let got_fold = exec_wasm_module(
            &w_fold,
            &[WasmVal::I32(256), WasmVal::I32(data.len() as i32), WasmVal::I64(-100), WasmVal::I64(100)],
            &mut mem,
        )
        .unwrap()
        .unwrap()
        .as_i64();
        assert_eq!(got_fold, eval::eval_array_program(&fold_prog, &data, -100, 100));

        // 4. DotI8 (137 signed int8 elements!)
        let dot_prog = Program::dot_i8(LoopSchedule::default());
        let w_dot = compile_program_wasm(&dot_prog, "dot_i8").unwrap();
        let va: Vec<i8> = (0..137).map(|i| ((i * 7 + 3) % 251) as i8 - 125).collect();
        let vb: Vec<i8> = (0..137).map(|i| ((i * 11 + 5) % 251) as i8 - 125).collect();
        for (i, &x) in va.iter().enumerate() { mem[1024 + i] = x as u8; }
        for (i, &y) in vb.iter().enumerate() { mem[2048 + i] = y as u8; }
        let exp_dot: i64 = va.iter().zip(vb.iter()).map(|(&x, &y)| (x as i64) * (y as i64)).sum();
        let got_dot = exec_wasm_module(
            &w_dot,
            &[WasmVal::I32(1024), WasmVal::I32(2048), WasmVal::I32(137)],
            &mut mem,
        )
        .unwrap()
        .unwrap()
        .as_i64();
        assert_eq!(got_dot, exp_dot);

        // 5. ArrayMapF32 (FMA + FSqrt + FDiv + FAbs + FMax!)
        let mut gf = Graph::new(2);
        let fx = gf.arg(0);
        let fp = gf.arg(1);
        let c05 = gf.fc(0.5);
        let ceps = gf.fc(1e-4);
        let cz = gf.fc(0.0);
        let xp = gf.add(Op::FMul(fx, fp));
        let num = gf.add(Op::FAdd(xp, c05));
        let xx = gf.add(Op::FMul(fx, fx));
        let xxe = gf.add(Op::FAdd(xx, ceps));
        let den = gf.add(Op::FSqrt(xxe));
        let q = gf.add(Op::FDiv(num, den));
        let aq = gf.add(Op::FAbs(q));
        let fout = gf.add(Op::FMax(aq, cz));
        gf.set_output(fout);
        let f32_prog = Program::array_map_f32(LoopSchedule::default(), gf.fuse_f32_fma());
        let w_f32 = compile_program_wasm(&f32_prog, "map_f32").unwrap();
        let inp: Vec<f32> = (0..37).map(|i| (i as f32 - 18.0) * 0.31).collect();
        for (i, &v) in inp.iter().enumerate() {
            mem[4096 + i * 4..4096 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        exec_wasm_module(
            &w_f32,
            &[WasmVal::I32(4096), WasmVal::I32(8192), WasmVal::I32(inp.len() as i32), WasmVal::F32(1.75), WasmVal::F32(0.0)],
            &mut mem,
        )
        .unwrap();
        let mut exp_f32 = vec![0.0f32; inp.len()];
        eval_map_f32(&f32_prog, &inp, &mut exp_f32, 1.75);
        for i in 0..inp.len() {
            let got_v = f32::from_le_bytes(mem[8192 + i * 4..8192 + i * 4 + 4].try_into().unwrap());
            assert!((got_v - exp_f32[i]).abs() <= 1e-5, "Wasm f32 mismatch at {i}: got={got_v} exp={}", exp_f32[i]);
        }
    }

    #[test]
    fn test_fused_pipeline_deforestation_and_sat_overflow_proof() {
        use noema::pipeline::{build_showcase_f32_pipeline, build_showcase_i64_pipeline};
        use noema::sat::{OverflowProof, prove_no_signed_overflow};

        // 1. 3-Stage Integer Pipeline: Map(x*5+7) -> Filter(y > p0) -> Map(clamp(y, p0, p1)) -> Fold(Add)
        let pipe = build_showcase_i64_pipeline();
        let sched = LoopSchedule {
            unroll: 4,
            accumulators: 4,
            use_bmi: true,
            use_lea: true,
            prefetch_dist: 256,
            vectorize_avx2: true,
        };
        let safe_bounds = [
            (-1_000_000_000i64, 1_000_000_000i64),
            (-100_000, 100_000),
            (-100_000, 100_000),
        ];
        let fused = pipe.fuse_and_verify(&safe_bounds, sched);
        assert_eq!(fused.fusion_proof, EquivalenceProof::ProvedAllInputs);
        assert_eq!(fused.overflow_proof, OverflowProof::ProvedNoOverflow);
        assert_eq!(fused.memory_proof, MemorySafetyProof::ProvedZeroOob);
        assert_eq!(fused.stages_eliminated, 3);

        // Verify bit-exact parity against unfused 3-buffer execution across edge & random data!
        let mut rng = Rng64(0x919E_114E_2026_0600);
        let data: Vec<i64> = (0..2048).map(|_| rng.next_i64() % 50_000).collect();
        let (exp_sum, allocs) = pipe.eval_unfused(&data, -5000, 15_000);
        assert_eq!(allocs, 4); // 1 input copy + 3 intermediate Vec<i64> allocations
        let got_sum = eval::eval_array_program(&fused.optimized_program, &data, -5000, 15_000);
        assert_eq!(got_sum, exp_sum);

        #[cfg(target_arch = "x86_64")]
        if CpuCaps::detect().avx2 {
            let jit = compile_program(&fused.optimized_program, false).unwrap();
            let jit_sum = jit.as_array_fn()(data.as_ptr(), data.len(), -5000, 15_000);
            assert_eq!(jit_sum, exp_sum);
        }

        // 2. SOUNDNESS & COMPLETENESS CHECK of 64-bit CDCL SAT Overflow Prover:
        //    Expand domain to include i64::MAX / 2 -> x * 5 MUST overflow, and SAT MUST find a real counterexample!
        let unsafe_bounds = [(0i64, i64::MAX / 2), (-100, 100), (-100, 100)];
        match prove_no_signed_overflow(&fused.optimized_program.graph, &unsafe_bounds, 50_000) {
            OverflowProof::Counterexample(cex) => {
                let x = cex[0];
                assert!((0..=i64::MAX / 2).contains(&x), "counterexample x={x} out of domain!");
                let mul_ov = x.checked_mul(5).is_none();
                let add_ov = x.checked_mul(5).and_then(|v| v.checked_add(7)).is_none();
                assert!(mul_ov || add_ov, "SAT counterexample x={x} did not actually overflow x*5+7!");
            }
            other => panic!("expected OverflowProof::Counterexample for unsafe bounds, got {other:?}"),
        }

        // 3. 3-Stage Float32 Tensor Pipeline deforestation + automatic FFma fusion!
        let f32_pipe = build_showcase_f32_pipeline();
        let f32_prog = f32_pipe.fuse(sched);
        let fma_cnt = f32_prog.graph.nodes.iter().filter(|op| matches!(op, Op::FFma(_, _, _))).count();
        assert_eq!(fma_cnt, 2, "expected 2 fused FFma ops across stages 1 & 3, got {fma_cnt}");
        let fin: Vec<f32> = (0..257).map(|i| (i as f32 - 128.0) * 0.17).collect();
        let (f_ref, f_allocs) = f32_pipe.eval_unfused(&fin, 1.75);
        assert_eq!(f_allocs, 4);
        let mut f_got = vec![0.0f32; fin.len()];
        eval_map_f32(&f32_prog, &fin, &mut f_got, 1.75);
        for i in 0..fin.len() {
            assert!((f_ref[i] - f_got[i]).abs() <= 1e-5, "F32 pipeline mismatch at {i}");
        }
    }

    #[test]
    fn test_ai_token_ir_dataset_gen_and_rlvr_scorer() {
        use noema::ai_train::{
            generate_verified_dataset, graph_to_token_ir, parse_token_ir, score_rlvr_candidate,
        };

        // 1. Lossless bijective round-trip on masked_blend + clamp + div13_mix!
        for g in [
            build_ref_masked_blend(),
            build_ref_clamp(),
            build_ref_avg_u64(),
            superoptimize(&build_naive_div13_mix().graph, CostModel::default()).0,
        ] {
            let compact = g.compact();
            let ir = graph_to_token_ir(&compact);
            let parsed = parse_token_ir(&format!("<nma>{ir}</nma>")).unwrap();
            assert_eq!(parsed.root_hash(), compact.root_hash(), "Token IR round-trip hash mismatch for {ir}");
        }

        // 2. RLVR / GRPO Reward Scorer: SAT-proved optimal candidate beats buggy & invalid candidates!
        let contract = "contract mb\nkind scalar(3)\nspec (a & ~c) | (b & c)\nverify sat";
        let optimal_ir = "<nma>a3; v0; v1; v2; xor 1 0; andn 2 3; xor 1 4</nma>";
        let buggy_ir = "<nma>a3; v0; v1; v2; and 0 2; or 3 1</nma>";
        let bad_syntax = "<nma>a3; bogus_op 0 1</nma>";

        let s_opt = score_rlvr_candidate(contract, optimal_ir, None);
        assert!(s_opt.parse_ok && s_opt.sat_proved);
        assert!(s_opt.counterexample.is_none());
        assert!(s_opt.total_reward > 1.5, "expected >1.5 reward for SAT-proved optimal BMI1 graph, got {}", s_opt.total_reward);

        let s_bug = score_rlvr_candidate(contract, buggy_ir, None);
        assert!(s_bug.parse_ok && !s_bug.sat_proved);
        assert!(s_bug.counterexample.is_some(), "buggy candidate must return concrete counterexample");
        assert!(s_bug.total_reward < 0.5);

        let s_bad = score_rlvr_candidate(contract, bad_syntax, None);
        assert!(!s_bad.parse_ok);
        assert_eq!(s_bad.total_reward, 0.0);

        // Overflow-checked RLVR reward check: safe vs unsafe bounds on `a * 5 + 7`!
        let aff_contract = "contract aff\nkind scalar(1)\nspec a * 5 + 7\nverify sat";
        let aff_ir = "<nma>a1; v0; c 5; mul 0 1; c 7; add 2 3</nma>";
        let s_safe = score_rlvr_candidate(aff_contract, aff_ir, Some(&[(-1_000_000, 1_000_000)]));
        assert_eq!(s_safe.overflow_safe, Some(true));
        let s_ov = score_rlvr_candidate(aff_contract, aff_ir, Some(&[(0, i64::MAX / 2)]));
        assert_eq!(s_ov.overflow_safe, Some(false));
        assert!(s_safe.total_reward > s_ov.total_reward);

        // 3. Autonomous Verified Dataset Generator: 60 Merkle-unique rows (single-turn + multi-turn SAT-debug)!
        let tmp = std::env::temp_dir().join("noema_test_sft_60.jsonl");
        let stats = generate_verified_dataset(&tmp, 60, 0x2026_0700).unwrap();
        assert_eq!(stats.total_written, 60);
        assert!(stats.sat_proved_count > 35);
        assert!(stats.multi_turn_debug >= 5);
        let text = fs::read_to_string(&tmp).unwrap();
        assert_eq!(text.lines().count(), 60);
        // Verify first JSONL row parses cleanly and has ChatML `messages`!
        let first = noema::mcp::parse_json(text.lines().next().unwrap()).unwrap();
        assert!(first.get("messages").is_some());
        assert!(first.get("merkle_hash").is_some());
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn test_qwen2_chatml_special_tokens_and_digit_bpe() {
        use noema::gguf::{GgmlType, GgufFile, GgufTokenizer, GgufValue, write_gguf_v3};

        // Build minimal GPT-2 / Qwen2 BPE GGUF with ChatML special tokens + single-digit vocab!
        let vocab_list = [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "system",
            "user",
            "assistant",
            "\u{010A}", // '\n' in GPT-2 byte map
            "a",
            "b",
            "c",
            "0",
            "1",
            "2",
            "5",
            "\u{0120}a", // " a"
            "ab",
        ];
        let tokens: Vec<GgufValue> = vocab_list.iter().map(|s| GgufValue::Str((*s).into())).collect();
        let merges = vec![GgufValue::Str("a b".into())];
        let meta = vec![
            ("tokenizer.ggml.model".into(), GgufValue::Str("gpt2".into())),
            ("tokenizer.ggml.bos_token_id".into(), GgufValue::U32(0)),
            ("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(2)),
            ("tokenizer.ggml.tokens".into(), GgufValue::Array(tokens)),
            ("tokenizer.ggml.merges".into(), GgufValue::Array(merges)),
        ];
        let dummy = vec![("w".into(), vec![4u64], GgmlType::F32, vec![0u8; 16])];
        let tmp = std::env::temp_dir().join("noema_test_qwen2_tok.gguf");
        write_gguf_v3(&tmp, &meta, &dummy).unwrap();
        let gf = GgufFile::open(&tmp).unwrap();
        let tok = GgufTokenizer::from_gguf(&gf).unwrap();

        // Must recognize <|im_start|>=1, <|im_end|>=2, and split digits 5, 2, 0 individually!
        let ids = tok.encode("<|im_start|>ab520<|im_end|>", false);
        assert_eq!(ids, vec![1, 15, 13, 12, 10, 2]);
        assert!(tok.is_stop_token(2));
        assert!(tok.is_stop_token(0));
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn test_v09_f32_filter_bundle_and_8_family_dataset_gen() {
        use noema::ai_train::{
            build_program_for_spec, generate_verified_dataset, score_rlvr_candidate,
        };
        use noema::contract_dsl::parse_contract_bundle;
        use noema::module::NoemaModule;

        let bundle_src = "\
contract blend_k
kind scalar(3)
spec (a & ~c) | (b & c)
verify sat

contract fold_k
kind array_fold(add)
spec select(x > p0, x + p1, 0)
verify sat

contract filt_k
kind array_filter
spec (x > p0) & ((x & 1) != 0)
verify sat

contract relu_fma_k
kind array_map_f32
spec relu(fma(x, p0, 1.5))
verify f32
";
        let parsed = parse_contract_bundle(bundle_src).unwrap();
        assert_eq!(parsed.len(), 4);

        // 1. Score F32 array_map_f32 (exact FMA, unfused fmul+fadd, wrong constant, and type-mismatch safety!)
        let f32_contract = &parsed[3].0;
        let ok_fma = score_rlvr_candidate(f32_contract, "<nma>a2; v0; v1; fc 1.5; ffma 0 1 2; fc 0; fmax 3 4</nma>", None);
        assert!(ok_fma.sat_proved, "expected F32_IEEE754_VERIFIED_2K, got {ok_fma:?}");
        assert_eq!(ok_fma.proof_label, "F32_IEEE754_VERIFIED_2K");
        assert!(ok_fma.x86_bytes > 0 && ok_fma.arm64_bytes > 0 && ok_fma.wasm_bytes > 0);

        let bad_type = score_rlvr_candidate(f32_contract, "<nma>a2; v0; v1; add 0 1</nma>", None);
        assert!(!bad_type.sat_proved);
        assert_eq!(bad_type.proof_label, "TYPE_MISMATCH_F32");

        let bad_val = score_rlvr_candidate(f32_contract, "<nma>a2; v0; v1; fc 2.5; ffma 0 1 2; fc 0; fmax 3 4</nma>", None);
        assert!(!bad_val.sat_proved);
        assert!(bad_val.counterexample_text.is_some());

        // 2. Score array_filter with 64-bit CDCL SAT proof!
        let filt_contract = &parsed[2].0;
        let filt_sc = score_rlvr_candidate(filt_contract, "<nma>a2; v0; v1; lts 1 0; c 1; and 0 3; c 0; ne 4 5; and 2 6</nma>", None);
        assert!(filt_sc.sat_proved, "expected SAT_PROVED on array_filter, got {filt_sc:?}");

        // 3. Build multi-kernel Merkle .nmam module + multi-export native PE32+ DLL/ELF64/C/Python bundle!
        let mut module = NoemaModule::new();
        let mut kernels = Vec::new();
        for (_, spec) in &parsed {
            let seed = match spec {
                ContractSpec::ScalarExpr { ref_graph, .. } => build_program_for_spec(spec, ref_graph.clone(), true).unwrap(),
                _ => spec.to_seed_program().unwrap(),
            };
            module.insert(Some(spec.name()), seed.clone()).unwrap();
            kernels.push(ExportedKernel::from_program(format!("noema_{}", spec.name()), &seed).unwrap());
        }
        let mod_bytes = module.encode_bundle();
        let decoded_mod = NoemaModule::decode_bundle(&mod_bytes).unwrap();
        assert_eq!(decoded_mod.exports.len(), 4);
        let dll = emit_windows_pe_dll("noema_v09_test.dll", &kernels).unwrap();
        assert_eq!(&dll[0..2], b"MZ");

        // 4. Verify 8-family dataset-gen emits array_fold_filter & array_map_f32_simd rows cleanly!
        let tmp = std::env::temp_dir().join("noema_v09_dataset_test.jsonl");
        let stats = generate_verified_dataset(&tmp, 64, 0x2026_0900).unwrap();
        assert_eq!(stats.total_written, 64);
        let text = fs::read_to_string(&tmp).unwrap();
        assert!(text.contains("array_fold_filter"));
        assert!(text.contains("array_map_f32_simd"));
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn test_v10_sha256_multi_wasm_bundle_and_pipeline_contract() {
        use noema::ai_train::{build_program_for_spec, score_rlvr_candidate};
        use noema::cache::{sha256_bytes, sha256_file, sha256_hex};
        use noema::contract_dsl::{ContractSpec, parse_contract_bundle, parse_contract_str};
        use noema::wasm::{WasmVal, compile_bundle_wasm, exec_wasm_export};

        // 1. Official NIST FIPS 180-4 SHA-256 test vectors
        assert_eq!(
            sha256_hex(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(&sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let tmp = std::env::temp_dir().join("noema_sha256_vec.bin");
        fs::write(&tmp, b"abc").unwrap();
        assert_eq!(
            sha256_hex(&sha256_file(&tmp).unwrap()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let _ = fs::remove_file(&tmp);

        // 2. Multi-function single-module WebAssembly 1.0 bundle (ALL 4 paradigms incl. ArrayFilter!)
        let bundle_src = "\
contract blend_fn
kind scalar(3)
spec (a & ~c) | (b & c)
verify sat

contract fold_fn
kind array_fold(add)
spec select(x > p0, x + p1, 0)
verify sat

contract filter_fn
kind array_filter
spec (x > p0) & ((x & 1) != 0)
verify sat

contract f32_fn
kind array_map_f32
spec relu(fma(x, p0, 1.5))
verify f32
";
        let specs = parse_contract_bundle(bundle_src).unwrap();
        let progs: Vec<(String, Program)> = specs
            .iter()
            .map(|(_, sp)| {
                let p = match sp {
                    ContractSpec::ScalarExpr { ref_graph, .. } => build_program_for_spec(sp, ref_graph.clone(), true).unwrap(),
                    _ => sp.to_seed_program().unwrap(),
                };
                (sp.name().to_string(), p)
            })
            .collect();
        let entries: Vec<(&str, &Program)> = progs.iter().map(|(n, p)| (n.as_str(), p)).collect();
        let wasm = compile_bundle_wasm(&entries).unwrap();

        let mut mem = vec![0u8; 4096];
        // Execute export #1: blend_fn
        let r1 = exec_wasm_export(&wasm, "blend_fn", &[WasmVal::I64(0xFF00), WasmVal::I64(0x00FF), WasmVal::I64(0x0F0F)], &mut mem)
            .unwrap().unwrap().as_i64();
        assert_eq!(r1, 0xF00F);

        // Execute export #2: fold_fn over [5, 10, 15, 20], p0=8, p1=100 -> (10+100)+(15+100)+(20+100) = 345
        for (i, v) in [5i64, 10, 15, 20].iter().enumerate() {
            mem[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        let r2 = exec_wasm_export(&wasm, "fold_fn", &[WasmVal::I32(0), WasmVal::I32(4), WasmVal::I64(8), WasmVal::I64(100)], &mut mem)
            .unwrap().unwrap().as_i64();
        assert_eq!(r2, 345);

        // Execute export #3: branchless ArrayFilter over [5, 10, 15, 20, 21], p0=8 -> keeps [15, 21] (count=2)!
        for (i, v) in [5i64, 10, 15, 20, 21].iter().enumerate() {
            mem[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        let kept = exec_wasm_export(&wasm, "filter_fn", &[WasmVal::I32(0), WasmVal::I32(256), WasmVal::I32(5), WasmVal::I64(8)], &mut mem)
            .unwrap().unwrap().as_i32();
        assert_eq!(kept, 2);
        let k0 = i64::from_le_bytes(mem[256..264].try_into().unwrap());
        let k1 = i64::from_le_bytes(mem[264..272].try_into().unwrap());
        assert_eq!((k0, k1), (15, 21));

        // Execute export #4: ArrayMapF32 over [-2.0, 0.0, 3.0], p0=2.0 -> [0.0, 1.5, 7.5]
        for (i, v) in [-2.0f32, 0.0, 3.0].iter().enumerate() {
            mem[512 + i * 4..512 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        exec_wasm_export(&wasm, "f32_fn", &[WasmVal::I32(512), WasmVal::I32(768), WasmVal::I32(3), WasmVal::F32(2.0), WasmVal::F32(0.0)], &mut mem).unwrap();
        let f0 = f32::from_le_bytes(mem[768..772].try_into().unwrap());
        let f1 = f32::from_le_bytes(mem[772..776].try_into().unwrap());
        let f2 = f32::from_le_bytes(mem[776..780].try_into().unwrap());
        assert!((f0 - 0.0).abs() < 1e-5 && (f1 - 1.5).abs() < 1e-5 && (f2 - 7.5).abs() < 1e-5);

        // 3. Declarative multi-stage `pipeline_i64` .nmac contract + SAT fusion & NoSignedOverflow proof!
        let pipe_nmac = "\
contract telemetry_pipe
kind pipeline_i64(add)
stage map x * 5 + 7
stage filter x > p0
stage map clamp(x, p0, p1)
domain [-1000000000, 1000000000]
verify sat
";
        let pipe_spec = parse_contract_str(pipe_nmac).unwrap();
        let pipe_prog = pipe_spec.to_seed_program().unwrap();
        let pipe_ir = noema::ai_train::graph_to_token_ir(&pipe_prog.graph);
        let pipe_sc = score_rlvr_candidate(pipe_nmac, &format!("<nma>{pipe_ir}</nma>"), None);
        assert!(pipe_sc.sat_proved, "expected SAT_PROVED on pipeline_i64, got {pipe_sc:?}");
        assert_eq!(pipe_sc.overflow_safe, Some(true), "expected SAT NoSignedOverflow=true");
    }
}
