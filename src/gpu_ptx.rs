use crate::ir::{ByteScanKind, CombineOp, Graph, Op, Program, ProgramKind};

/// GPU execution schedule decoupled from `.nma` semantics (tuned live on RTX GPU via cuEvent!).
#[derive(Clone, Copy, Debug)]
pub struct GpuSchedule {
    pub grid_blocks: u32,
    pub block_threads: u32, // power of 2: 128, 256, 512
    pub coarsen: u32,       // elements processed per thread per stride (1, 2, 4)
}

impl Default for GpuSchedule {
    fn default() -> Self {
        Self {
            grid_blocks: 256,
            block_threads: 256,
            coarsen: 4,
        }
    }
}

/// Emit PTX instructions for ANY pure NOEMA DAG (body only; registers declared at function top).
fn emit_ptx_dag_body(g: &Graph, arg_regs: &[&str], out: &mut String) -> usize {
    for (i, op) in g.nodes.iter().enumerate() {
        let d = format!("%v{i}");
        match *op {
            Op::Arg(idx) => {
                out.push_str(&format!("    mov.b64 {d}, {};\n", arg_regs[idx as usize]));
            }
            Op::Const(v) => {
                out.push_str(&format!("    mov.b64 {d}, 0x{:016x};\n", v as u64));
            }
            Op::Neg(a) => out.push_str(&format!("    neg.s64 {d}, %v{a};\n")),
            Op::Not(a) => out.push_str(&format!("    not.b64 {d}, %v{a};\n")),
            Op::Abs(a) => out.push_str(&format!("    abs.s64 {d}, %v{a};\n")),
            Op::PopCnt(a) => {
                out.push_str(&format!("    popc.b64 %u0, %v{a};\n    cvt.u64.u32 {d}, %u0;\n"));
            }
            Op::Clz(a) => {
                out.push_str(&format!("    clz.b64 %u0, %v{a};\n    cvt.u64.u32 {d}, %u0;\n"));
            }
            Op::Ctz(a) => {
                out.push_str(&format!(
                    "    brev.b64 %t0, %v{a};\n    clz.b64 %u0, %t0;\n    cvt.u64.u32 {d}, %u0;\n"
                ));
            }
            Op::Bswap(a) => {
                // 64-bit byte swap using two 32-bit prmt.b32 instructions!
                out.push_str(&format!(
                    "    mov.b64 {{%u0, %u1}}, %v{a};\n\
                     prmt.b32 %u0, %u0, 0, 0x0123;\n\
                     prmt.b32 %u1, %u1, 0, 0x0123;\n\
                     mov.b64 {d}, {{%u1, %u0}};\n"
                ));
            }
            Op::Blsr(a) => {
                out.push_str(&format!("    sub.u64 %t0, %v{a}, 1;\n    and.b64 {d}, %v{a}, %t0;\n"));
            }
            Op::Blsi(a) => {
                out.push_str(&format!("    neg.s64 %t0, %v{a};\n    and.b64 {d}, %v{a}, %t0;\n"));
            }
            Op::Blsmsk(a) => {
                out.push_str(&format!("    sub.u64 %t0, %v{a}, 1;\n    xor.b64 {d}, %v{a}, %t0;\n"));
            }
            Op::Add(a, b) => out.push_str(&format!("    add.s64 {d}, %v{a}, %v{b};\n")),
            Op::Sub(a, b) => out.push_str(&format!("    sub.s64 {d}, %v{a}, %v{b};\n")),
            Op::Mul(a, b) => out.push_str(&format!("    mul.lo.u64 {d}, %v{a}, %v{b};\n")),
            Op::MulHiU(a, b) => out.push_str(&format!("    mul.hi.u64 {d}, %v{a}, %v{b};\n")),
            Op::UDiv(a, b) => {
                out.push_str(&format!(
                    "    setp.eq.u64 %p0, %v{b}, 0;\n\
                     selp.b64 %t0, 1, %v{b}, %p0;\n\
                     div.u64 %t1, %v{a}, %t0;\n\
                     selp.b64 {d}, 0, %t1, %p0;\n"
                ));
            }
            Op::URem(a, b) => {
                out.push_str(&format!(
                    "    setp.eq.u64 %p0, %v{b}, 0;\n\
                     selp.b64 %t0, 1, %v{b}, %p0;\n\
                     rem.u64 %t1, %v{a}, %t0;\n\
                     selp.b64 {d}, 0, %t1, %p0;\n"
                ));
            }
            Op::And(a, b) => out.push_str(&format!("    and.b64 {d}, %v{a}, %v{b};\n")),
            Op::Or(a, b) => out.push_str(&format!("    or.b64 {d}, %v{a}, %v{b};\n")),
            Op::Xor(a, b) => out.push_str(&format!("    xor.b64 {d}, %v{a}, %v{b};\n")),
            Op::AndNot(a, b) => {
                out.push_str(&format!("    not.b64 %t0, %v{a};\n    and.b64 {d}, %t0, %v{b};\n"));
            }
            Op::Shl(a, b) => {
                if let Op::Const(k) = g.nodes[b as usize] {
                    out.push_str(&format!("    shl.b64 {d}, %v{a}, {};\n", k & 63));
                } else {
                    out.push_str(&format!(
                        "    cvt.u32.u64 %u0, %v{b};\n    and.b32 %u0, %u0, 63;\n    shl.b64 {d}, %v{a}, %u0;\n"
                    ));
                }
            }
            Op::ShrU(a, b) => {
                if let Op::Const(k) = g.nodes[b as usize] {
                    out.push_str(&format!("    shr.u64 {d}, %v{a}, {};\n", k & 63));
                } else {
                    out.push_str(&format!(
                        "    cvt.u32.u64 %u0, %v{b};\n    and.b32 %u0, %u0, 63;\n    shr.u64 {d}, %v{a}, %u0;\n"
                    ));
                }
            }
            Op::ShrS(a, b) => {
                if let Op::Const(k) = g.nodes[b as usize] {
                    out.push_str(&format!("    shr.s64 {d}, %v{a}, {};\n", k & 63));
                } else {
                    out.push_str(&format!(
                        "    cvt.u32.u64 %u0, %v{b};\n    and.b32 %u0, %u0, 63;\n    shr.s64 {d}, %v{a}, %u0;\n"
                    ));
                }
            }
            Op::Rol(a, b) => {
                if let Op::Const(k) = g.nodes[b as usize] {
                    let s = k & 63;
                    if s == 0 {
                        out.push_str(&format!("    mov.b64 {d}, %v{a};\n"));
                    } else {
                        out.push_str(&format!(
                            "    shl.b64 %t0, %v{a}, {s};\n    shr.u64 %t1, %v{a}, {};\n    or.b64 {d}, %t0, %t1;\n",
                            64 - s
                        ));
                    }
                } else {
                    out.push_str(&format!(
                        "    cvt.u32.u64 %u0, %v{b};\n    and.b32 %u0, %u0, 63;\n\
                         sub.u32 %u1, 64, %u0;\n    and.b32 %u1, %u1, 63;\n\
                         shl.b64 %t0, %v{a}, %u0;\n    shr.u64 %t1, %v{a}, %u1;\n\
                         or.b64 {d}, %t0, %t1;\n"
                    ));
                }
            }
            Op::Ror(a, b) => {
                if let Op::Const(k) = g.nodes[b as usize] {
                    let s = k & 63;
                    if s == 0 {
                        out.push_str(&format!("    mov.b64 {d}, %v{a};\n"));
                    } else {
                        out.push_str(&format!(
                            "    shr.u64 %t0, %v{a}, {s};\n    shl.b64 %t1, %v{a}, {};\n    or.b64 {d}, %t0, %t1;\n",
                            64 - s
                        ));
                    }
                } else {
                    out.push_str(&format!(
                        "    cvt.u32.u64 %u0, %v{b};\n    and.b32 %u0, %u0, 63;\n\
                         sub.u32 %u1, 64, %u0;\n    and.b32 %u1, %u1, 63;\n\
                         shr.u64 %t0, %v{a}, %u0;\n    shl.b64 %t1, %v{a}, %u1;\n\
                         or.b64 {d}, %t0, %t1;\n"
                    ));
                }
            }
            Op::Eq(a, b) => out.push_str(&format!("    setp.eq.u64 %p0, %v{a}, %v{b};\n    selp.b64 {d}, 1, 0, %p0;\n")),
            Op::Ne(a, b) => out.push_str(&format!("    setp.ne.u64 %p0, %v{a}, %v{b};\n    selp.b64 {d}, 1, 0, %p0;\n")),
            Op::LtS(a, b) => out.push_str(&format!("    setp.lt.s64 %p0, %v{a}, %v{b};\n    selp.b64 {d}, 1, 0, %p0;\n")),
            Op::LeS(a, b) => out.push_str(&format!("    setp.le.s64 %p0, %v{a}, %v{b};\n    selp.b64 {d}, 1, 0, %p0;\n")),
            Op::LtU(a, b) => out.push_str(&format!("    setp.lt.u64 %p0, %v{a}, %v{b};\n    selp.b64 {d}, 1, 0, %p0;\n")),
            Op::LeU(a, b) => out.push_str(&format!("    setp.le.u64 %p0, %v{a}, %v{b};\n    selp.b64 {d}, 1, 0, %p0;\n")),
            Op::MinS(a, b) => out.push_str(&format!("    min.s64 {d}, %v{a}, %v{b};\n")),
            Op::MaxS(a, b) => out.push_str(&format!("    max.s64 {d}, %v{a}, %v{b};\n")),
            Op::MinU(a, b) => out.push_str(&format!("    min.u64 {d}, %v{a}, %v{b};\n")),
            Op::MaxU(a, b) => out.push_str(&format!("    max.u64 {d}, %v{a}, %v{b};\n")),
            Op::Select(c, a, b) => {
                out.push_str(&format!("    setp.ne.u64 %p0, %v{c}, 0;\n    selp.b64 {d}, %v{a}, %v{b}, %p0;\n"));
            }
            Op::Macro { .. } => panic!("expand macros before PTX compilation"),
        }
    }
    g.outputs[0] as usize
}

fn ptx_combine_inst(op: CombineOp, dst: &str, a: &str, b: &str) -> String {
    match op {
        CombineOp::Add => format!("    add.s64 {dst}, {a}, {b};\n"),
        CombineOp::Xor => format!("    xor.b64 {dst}, {a}, {b};\n"),
        CombineOp::MinS => format!("    min.s64 {dst}, {a}, {b};\n"),
        CombineOp::MaxS => format!("    max.s64 {dst}, {a}, {b};\n"),
        CombineOp::BitOr => format!("    or.b64 {dst}, {a}, {b};\n"),
        CombineOp::BitAnd => format!("    and.b64 {dst}, {a}, {b};\n"),
    }
}

/// Compile ANY NOEMA `ArrayFold` `.nma` program straight into native NVIDIA PTX!
/// Uses grid-stride parallelism + shared-memory tree reduction across all GPU SMs!
pub fn compile_array_fold_ptx(prog: &Program, sm_target: &str, block_threads: u32) -> Result<String, String> {
    let ProgramKind::ArrayFold { combine, .. } = &prog.kind else {
        return Err("expected ArrayFold program".into());
    };
    let g = prog.graph.compact();
    let id_val = combine.identity() as u64;

    let n_nodes = g.nodes.len();
    let mut ptx = format!(
        ".version 7.8\n\
         .target {sm_target}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_fold(\n\
             .param .u64 p_data,\n\
             .param .u64 p_len,\n\
             .param .u64 p_p0,\n\
             .param .u64 p_p1,\n\
             .param .u64 p_out\n\
         )\n\
         {{\n\
             .shared .align 8 .b64 smem[{block_threads}];\n\
             .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_nctaid, %stride32, %sstep, %sidx, %u0, %u1;\n\
             .reg .u64 %ptr, %len, %arg_p0, %arg_p1, %out_ptr, %idx, %stride, %addr, %sm_base, %sm_off, %sm_addr, %sm_addr2;\n\
             .reg .b64 %elem, %acc, %other, %t0, %t1, %v<{n_v}>;\n\
             .reg .pred %ploop, %psred, %pt0, %p0;\n\n\
             ld.param.u64 %ptr, [p_data];\n\
             ld.param.u64 %len, [p_len];\n\
             ld.param.u64 %arg_p0, [p_p0];\n\
             ld.param.u64 %arg_p1, [p_p1];\n\
             ld.param.u64 %out_ptr, [p_out];\n\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             mov.u32 %r_ntid, %ntid.x;\n\
             mov.u32 %r_nctaid, %nctaid.x;\n\
             mad.lo.u32 %sidx, %r_ctaid, %r_ntid, %r_tid;\n\
             mul.lo.u32 %stride32, %r_ntid, %r_nctaid;\n\
             cvt.u64.u32 %idx, %sidx;\n\
             cvt.u64.u32 %stride, %stride32;\n\
             mov.b64 %acc, 0x{id_val:016x};\n\n\
         L_LOOP:\n\
             setp.ge.u64 %ploop, %idx, %len;\n\
             @%ploop bra L_DONE_LOOP;\n\
             shl.b64 %addr, %idx, 3;\n\
             add.u64 %addr, %ptr, %addr;\n\
             ld.global.b64 %elem, [%addr];\n",
        n_v = n_nodes + 1
    );

    let out_node = emit_ptx_dag_body(&g, &["%elem", "%arg_p0", "%arg_p1"], &mut ptx);
    ptx.push_str(&ptx_combine_inst(*combine, "%acc", "%acc", &format!("%v{out_node}")));
    ptx.push_str(
        "    add.u64 %idx, %idx, %stride;\n\
             bra L_LOOP;\n\
         L_DONE_LOOP:\n\
             mov.u64 %sm_base, smem;\n\
             cvt.u64.u32 %sm_off, %r_tid;\n\
             shl.b64 %sm_off, %sm_off, 3;\n\
             add.u64 %sm_addr, %sm_base, %sm_off;\n\
             st.shared.b64 [%sm_addr], %acc;\n\
             bar.sync 0;\n",
    );

    // Unrolled shared-memory power-of-2 tree reduction
    let mut step = block_threads / 2;
    while step > 0 {
        ptx.push_str(&format!(
            "    setp.lt.u32 %psred, %r_tid, {step};\n\
             @!%psred bra L_RED_{step};\n\
             add.u32 %sstep, %r_tid, {step};\n\
             cvt.u64.u32 %sm_off, %sstep;\n\
             shl.b64 %sm_off, %sm_off, 3;\n\
             add.u64 %sm_addr2, %sm_base, %sm_off;\n\
             ld.shared.b64 %other, [%sm_addr2];\n"
        ));
        ptx.push_str(&ptx_combine_inst(*combine, "%acc", "%acc", "%other"));
        ptx.push_str(&format!(
            "    st.shared.b64 [%sm_addr], %acc;\n\
         L_RED_{step}:\n\
             bar.sync 0;\n"
        ));
        step /= 2;
    }

    ptx.push_str(
        "    setp.eq.u32 %pt0, %r_tid, 0;\n\
             @!%pt0 bra L_EXIT;\n\
             cvt.u64.u32 %addr, %r_ctaid;\n\
             shl.b64 %addr, %addr, 3;\n\
             add.u64 %addr, %out_ptr, %addr;\n\
             st.global.b64 [%addr], %acc;\n\
         L_EXIT:\n\
             ret;\n\
         }\n",
    );
    Ok(ptx)
}

/// Compile NOEMA `ByteScan` (`IsAscii`, `CountByte`, `CountJsonStructural`) into coalesced
/// 32-bit SWAR NVIDIA PTX (4 bytes per thread = 128 bytes per warp instruction!).
pub fn compile_byte_scan_ptx(mode: ByteScanKind, sm_target: &str, block_threads: u32) -> String {
    let mut ptx = format!(
        ".version 7.8\n\
         .target {sm_target}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_bytescan(\n\
             .param .u64 p_data,\n\
             .param .u64 p_len,\n\
             .param .u64 p_param,\n\
             .param .u64 p_out\n\
         )\n\
         {{\n\
             .shared .align 8 .b64 smem[{block_threads}];\n\
             .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_nctaid, %stride32, %sidx, %sstep, %w, %t0, %t1, %mask, %pop, %bcast;\n\
             .reg .u64 %ptr, %len, %words, %param, %out_ptr, %idx, %stride, %addr, %sm_base, %sm_off, %sm_addr, %sm_addr2, %tmp64;\n\
             .reg .b64 %acc, %other;\n\
             .reg .pred %ploop, %psred, %pt0;\n\n\
             ld.param.u64 %ptr, [p_data];\n\
             ld.param.u64 %len, [p_len];\n\
             ld.param.u64 %param, [p_param];\n\
             ld.param.u64 %out_ptr, [p_out];\n\n\
             shr.u64 %words, %len, 2;\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             mov.u32 %r_ntid, %ntid.x;\n\
             mov.u32 %r_nctaid, %nctaid.x;\n\
             mad.lo.u32 %sidx, %r_ctaid, %r_ntid, %r_tid;\n\
             mul.lo.u32 %stride32, %r_ntid, %r_nctaid;\n\
             cvt.u64.u32 %idx, %sidx;\n\
             cvt.u64.u32 %stride, %stride32;\n\
             mov.u64 %acc, 0;\n"
    );

    if mode == ByteScanKind::CountByte {
        ptx.push_str(
            "    cvt.u32.u64 %bcast, %param;\n\
             and.b32 %bcast, %bcast, 0xFF;\n\
             mul.lo.u32 %bcast, %bcast, 0x01010101;\n",
        );
    }

    ptx.push_str(
        "L_LOOP:\n\
             setp.ge.u64 %ploop, %idx, %words;\n\
             @%ploop bra L_DONE_LOOP;\n\
             shl.b64 %addr, %idx, 2;\n\
             add.u64 %addr, %ptr, %addr;\n\
             ld.global.u32 %w, [%addr];\n",
    );

    match mode {
        ByteScanKind::IsAscii => {
            ptx.push_str(
                "    and.b32 %t0, %w, 0x80808080;\n\
                 cvt.u64.u32 %tmp64, %t0;\n\
                 or.b64 %acc, %acc, %tmp64;\n",
            );
        }
        ByteScanKind::CountByte => {
            // SWAR exact zero-byte detect on (w ^ bcast): ((v - 0x01010101) & ~v & 0x80808080)
            ptx.push_str(
                "    xor.b32 %t0, %w, %bcast;\n\
                 sub.u32 %t1, %t0, 0x01010101;\n\
                 not.b32 %t0, %t0;\n\
                 and.b32 %t1, %t1, %t0;\n\
                 and.b32 %mask, %t1, 0x80808080;\n\
                 popc.b32 %pop, %mask;\n\
                 cvt.u64.u32 %tmp64, %pop;\n\
                 add.u64 %acc, %acc, %tmp64;\n",
            );
        }
        ByteScanKind::CountJsonStructural => {
            // SWAR match all 6 JSON structural tokens: { } [ ] : ,
            ptx.push_str("    mov.u32 %mask, 0;\n");
            for &b in &[b'{', b'}', b'[', b']', b':', b','] {
                let pat = (b as u32) * 0x0101_0101;
                ptx.push_str(&format!(
                    "    xor.b32 %t0, %w, 0x{pat:08x};\n\
                     sub.u32 %t1, %t0, 0x01010101;\n\
                     not.b32 %t0, %t0;\n\
                     and.b32 %t1, %t1, %t0;\n\
                     and.b32 %t1, %t1, 0x80808080;\n\
                     or.b32 %mask, %mask, %t1;\n"
                ));
            }
            ptx.push_str(
                "    popc.b32 %pop, %mask;\n\
                 cvt.u64.u32 %tmp64, %pop;\n\
                 add.u64 %acc, %acc, %tmp64;\n",
            );
        }
    }

    let combine = if mode == ByteScanKind::IsAscii {
        CombineOp::BitOr
    } else {
        CombineOp::Add
    };
    ptx.push_str(
        "    add.u64 %idx, %idx, %stride;\n\
             bra L_LOOP;\n\
         L_DONE_LOOP:\n\
             mov.u64 %sm_base, smem;\n\
             cvt.u64.u32 %sm_off, %r_tid;\n\
             shl.b64 %sm_off, %sm_off, 3;\n\
             add.u64 %sm_addr, %sm_base, %sm_off;\n\
             st.shared.b64 [%sm_addr], %acc;\n\
             bar.sync 0;\n",
    );
    let mut step = block_threads / 2;
    while step > 0 {
        ptx.push_str(&format!(
            "    setp.lt.u32 %psred, %r_tid, {step};\n\
             @!%psred bra L_RED_{step};\n\
             add.u32 %sstep, %r_tid, {step};\n\
             cvt.u64.u32 %sm_off, %sstep;\n\
             shl.b64 %sm_off, %sm_off, 3;\n\
             add.u64 %sm_addr2, %sm_base, %sm_off;\n\
             ld.shared.b64 %other, [%sm_addr2];\n"
        ));
        ptx.push_str(&ptx_combine_inst(combine, "%acc", "%acc", "%other"));
        ptx.push_str(&format!(
            "    st.shared.b64 [%sm_addr], %acc;\n\
         L_RED_{step}:\n\
             bar.sync 0;\n"
        ));
        step /= 2;
    }
    ptx.push_str(
        "    setp.eq.u32 %pt0, %r_tid, 0;\n\
             @!%pt0 bra L_EXIT;\n\
             cvt.u64.u32 %addr, %r_ctaid;\n\
             shl.b64 %addr, %addr, 3;\n\
             add.u64 %addr, %out_ptr, %addr;\n\
             st.global.b64 [%addr], %acc;\n\
         L_EXIT:\n\
             ret;\n\
         }\n",
    );
    ptx
}

/// Compile NOEMA `DotI8` into native NVIDIA Ada Lovelace **`dp4a.s32.s32`** PTX!
/// Computes 4 signed `int8` multiply-accumulates per SINGLE clock cycle per CUDA core,
/// with overflow-safe 64-bit widening reduction!
pub fn compile_dot_i8_ptx(sm_target: &str, block_threads: u32) -> String {
    let mut ptx = format!(
        ".version 7.8\n\
         .target {sm_target}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_dot_i8(\n\
             .param .u64 p_a,\n\
             .param .u64 p_b,\n\
             .param .u64 p_len,\n\
             .param .u64 p_out\n\
         )\n\
         {{\n\
             .shared .align 8 .b64 smem[{block_threads}];\n\
             .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_nctaid, %stride32, %sidx, %sstep;\n\
             .reg .s32 %wa, %wb, %acc32, %chunk_cnt;\n\
             .reg .u64 %pa, %pb, %len, %words, %out_ptr, %idx, %stride, %addr_a, %addr_b, %sm_base, %sm_off, %sm_addr, %sm_addr2;\n\
             .reg .s64 %acc64, %ext64, %other;\n\
             .reg .pred %ploop, %pwiden, %psred, %pt0;\n\n\
             ld.param.u64 %pa, [p_a];\n\
             ld.param.u64 %pb, [p_b];\n\
             ld.param.u64 %len, [p_len];\n\
             ld.param.u64 %out_ptr, [p_out];\n\n\
             shr.u64 %words, %len, 2;\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             mov.u32 %r_ntid, %ntid.x;\n\
             mov.u32 %r_nctaid, %nctaid.x;\n\
             mad.lo.u32 %sidx, %r_ctaid, %r_ntid, %r_tid;\n\
             mul.lo.u32 %stride32, %r_ntid, %r_nctaid;\n\
             cvt.u64.u32 %idx, %sidx;\n\
             cvt.u64.u32 %stride, %stride32;\n\
             mov.s32 %acc32, 0;\n\
             mov.s32 %chunk_cnt, 0;\n\
             mov.s64 %acc64, 0;\n\n\
         L_LOOP:\n\
             setp.ge.u64 %ploop, %idx, %words;\n\
             @%ploop bra L_DONE_LOOP;\n\
             shl.b64 %addr_a, %idx, 2;\n\
             add.u64 %addr_b, %pb, %addr_a;\n\
             add.u64 %addr_a, %pa, %addr_a;\n\
             ld.global.s32 %wa, [%addr_a];\n\
             ld.global.s32 %wb, [%addr_b];\n\
             dp4a.s32.s32 %acc32, %wa, %wb, %acc32;\n\
             add.s32 %chunk_cnt, %chunk_cnt, 1;\n\
             setp.eq.s32 %pwiden, %chunk_cnt, 8192;\n\
             @!%pwiden bra L_NEXT;\n\
             cvt.s64.s32 %ext64, %acc32;\n\
             add.s64 %acc64, %acc64, %ext64;\n\
             mov.s32 %acc32, 0;\n\
             mov.s32 %chunk_cnt, 0;\n\
         L_NEXT:\n\
             add.u64 %idx, %idx, %stride;\n\
             bra L_LOOP;\n\
         L_DONE_LOOP:\n\
             cvt.s64.s32 %ext64, %acc32;\n\
             add.s64 %acc64, %acc64, %ext64;\n\
             mov.u64 %sm_base, smem;\n\
             cvt.u64.u32 %sm_off, %r_tid;\n\
             shl.b64 %sm_off, %sm_off, 3;\n\
             add.u64 %sm_addr, %sm_base, %sm_off;\n\
             st.shared.s64 [%sm_addr], %acc64;\n\
             bar.sync 0;\n"
    );
    let mut step = block_threads / 2;
    while step > 0 {
        ptx.push_str(&format!(
            "    setp.lt.u32 %psred, %r_tid, {step};\n\
             @!%psred bra L_RED_{step};\n\
             add.u32 %sstep, %r_tid, {step};\n\
             cvt.u64.u32 %sm_off, %sstep;\n\
             shl.b64 %sm_off, %sm_off, 3;\n\
             add.u64 %sm_addr2, %sm_base, %sm_off;\n\
             ld.shared.s64 %other, [%sm_addr2];\n\
             add.s64 %acc64, %acc64, %other;\n\
             st.shared.s64 [%sm_addr], %acc64;\n\
         L_RED_{step}:\n\
             bar.sync 0;\n"
        ));
        step /= 2;
    }
    ptx.push_str(
        "    setp.eq.u32 %pt0, %r_tid, 0;\n\
             @!%pt0 bra L_EXIT;\n\
             cvt.u64.u32 %addr_a, %r_ctaid;\n\
             shl.b64 %addr_a, %addr_a, 3;\n\
             add.u64 %addr_a, %out_ptr, %addr_a;\n\
             st.global.s64 [%addr_a], %acc64;\n\
         L_EXIT:\n\
             ret;\n\
         }\n",
    );
    ptx
}

/// Compile a real Quantized AI Linear Layer Projection (`GemmI8`: `C[M, N] = W[M, K] * X[N, K]^T`)
/// into a bank-conflict-free **16x16 Shared-Memory Tiled `dp4a.s32.s32`** NVIDIA PTX kernel!
/// - Coalesced global loads for both W and X (16x global traffic reduction + L2 reuse)
/// - Padded stride-17 shared memory tiles (zero shared-memory bank conflicts!)
/// - Full 16x unrolled `dp4a.s32.s32` inner loop (64 int8 MACs per thread per K-tile!)
pub fn compile_gemm_i8_ptx(sm_target: &str) -> String {
    let mut ptx = format!(
        ".version 7.8\n\
         .target {sm_target}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_gemm_i8(\n\
             .param .u64 p_w,\n\
             .param .u64 p_x,\n\
             .param .u64 p_out,\n\
             .param .u32 p_m,\n\
             .param .u32 p_n,\n\
             .param .u32 p_k4\n\
         )\n\
         {{\n\
             .shared .align 4 .s32 smW[272];\n\
             .shared .align 4 .s32 smX[272];\n\
             .reg .u32 %r_tid, %r_ctaid, %tx, %ty, %m, %n, %k4, %grid_n, %bx, %by, %row, %col_ld, %col_out, %kt, %kidx, %sm_idx;\n\
             .reg .s32 %wv, %xv, %acc0, %acc1;\n\
             .reg .u64 %pw, %px, %pout, %smW_base, %smX_base, %smW_st, %smX_st, %smW_row, %smX_col, %g_off, %g_addr, %tmp64;\n\
             .reg .s64 %sum64;\n\
             .reg .pred %p_kt, %p_w1, %p_w2, %p_w_ok, %p_x1, %p_x_ok, %p_o1, %p_o2, %p_o_ok;\n\n\
             ld.param.u64 %pw, [p_w];\n\
             ld.param.u64 %px, [p_x];\n\
             ld.param.u64 %pout, [p_out];\n\
             ld.param.u32 %m, [p_m];\n\
             ld.param.u32 %n, [p_n];\n\
             ld.param.u32 %k4, [p_k4];\n\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             and.b32 %tx, %r_tid, 15;\n\
             shr.u32 %ty, %r_tid, 4;\n\n\
             add.u32 %grid_n, %n, 15;\n\
             shr.u32 %grid_n, %grid_n, 4;\n\
             div.u32 %by, %r_ctaid, %grid_n;\n\
             rem.u32 %bx, %r_ctaid, %grid_n;\n\
             shl.b32 %row, %by, 4;\n\
             add.u32 %row, %row, %ty;\n\
             shl.b32 %col_ld, %bx, 4;\n\
             add.u32 %col_out, %col_ld, %tx;\n\
             add.u32 %col_ld, %col_ld, %ty;\n\n\
             mov.u64 %smW_base, smW;\n\
             mov.u64 %smX_base, smX;\n\
             mad.lo.u32 %sm_idx, %ty, 17, %tx;\n\
             cvt.u64.u32 %tmp64, %sm_idx;\n\
             shl.b64 %tmp64, %tmp64, 2;\n\
             add.u64 %smW_st, %smW_base, %tmp64;\n\
             add.u64 %smX_st, %smX_base, %tmp64;\n\n\
             mul.lo.u32 %sm_idx, %ty, 17;\n\
             cvt.u64.u32 %tmp64, %sm_idx;\n\
             shl.b64 %tmp64, %tmp64, 2;\n\
             add.u64 %smW_row, %smW_base, %tmp64;\n\n\
             mul.lo.u32 %sm_idx, %tx, 17;\n\
             cvt.u64.u32 %tmp64, %sm_idx;\n\
             shl.b64 %tmp64, %tmp64, 2;\n\
             add.u64 %smX_col, %smX_base, %tmp64;\n\n\
             setp.lt.u32 %p_w1, %row, %m;\n\
             setp.lt.u32 %p_x1, %col_ld, %n;\n\
             mov.s32 %acc0, 0;\n\
             mov.s32 %acc1, 0;\n\
             mov.u32 %kt, 0;\n\n\
         L_KT:\n\
             setp.ge.u32 %p_kt, %kt, %k4;\n\
             @%p_kt bra L_DONE;\n\
             add.u32 %kidx, %kt, %tx;\n\
             setp.lt.u32 %p_w2, %kidx, %k4;\n\
             and.pred %p_w_ok, %p_w1, %p_w2;\n\
             mov.s32 %wv, 0;\n\
             @!%p_w_ok bra L_SKIP_W;\n\
             mul.wide.u32 %g_off, %row, %k4;\n\
             cvt.u64.u32 %tmp64, %kidx;\n\
             add.u64 %g_off, %g_off, %tmp64;\n\
             shl.b64 %g_off, %g_off, 2;\n\
             add.u64 %g_addr, %pw, %g_off;\n\
             ld.global.s32 %wv, [%g_addr];\n\
         L_SKIP_W:\n\
             st.shared.s32 [%smW_st], %wv;\n\n\
             and.pred %p_x_ok, %p_x1, %p_w2;\n\
             mov.s32 %xv, 0;\n\
             @!%p_x_ok bra L_SKIP_X;\n\
             mul.wide.u32 %g_off, %col_ld, %k4;\n\
             cvt.u64.u32 %tmp64, %kidx;\n\
             add.u64 %g_off, %g_off, %tmp64;\n\
             shl.b64 %g_off, %g_off, 2;\n\
             add.u64 %g_addr, %px, %g_off;\n\
             ld.global.s32 %xv, [%g_addr];\n\
         L_SKIP_X:\n\
             st.shared.s32 [%smX_st], %xv;\n\
             bar.sync 0;\n"
    );

    // Fully unrolled 16-step dp4a inner product from bank-conflict-free shared tiles!
    for j in 0..16u32 {
        let off = j * 4;
        let acc = if j & 1 == 0 { "%acc0" } else { "%acc1" };
        ptx.push_str(&format!(
            "    ld.shared.s32 %wv, [%smW_row+{off}];\n\
                 ld.shared.s32 %xv, [%smX_col+{off}];\n\
                 dp4a.s32.s32 {acc}, %wv, %xv, {acc};\n"
        ));
    }

    ptx.push_str(
        "    bar.sync 0;\n\
             add.u32 %kt, %kt, 16;\n\
             bra L_KT;\n\n\
         L_DONE:\n\
             setp.lt.u32 %p_o1, %row, %m;\n\
             setp.lt.u32 %p_o2, %col_out, %n;\n\
             and.pred %p_o_ok, %p_o1, %p_o2;\n\
             @!%p_o_ok bra L_EXIT;\n\
             add.s32 %acc0, %acc0, %acc1;\n\
             cvt.s64.s32 %sum64, %acc0;\n\
             mul.wide.u32 %g_off, %row, %n;\n\
             cvt.u64.u32 %tmp64, %col_out;\n\
             add.u64 %g_off, %g_off, %tmp64;\n\
             shl.b64 %g_off, %g_off, 3;\n\
             add.u64 %g_addr, %pout, %g_off;\n\
             st.global.s64 [%g_addr], %sum64;\n\
         L_EXIT:\n\
             ret;\n\
         }\n",
    );
    ptx
}
