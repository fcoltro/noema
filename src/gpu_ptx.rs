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
            _ => panic!("float op encountered in integer PTX emit_ptx_dag_body"),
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
    prog.validate()?;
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

/// Compile ANY fused `ArrayMapF32` `.nma` binary graph straight into native NVIDIA PTX (`fma.rn.f32`)!
pub fn compile_array_map_f32_ptx(prog: &Program, sm_target: &str) -> Result<String, String> {
    prog.validate()?;
    let ProgramKind::ArrayMapF32 { .. } = &prog.kind else {
        return Err("expected ArrayMapF32 program".into());
    };
    let g = prog.graph.compact();
    let n_v = g.nodes.len() + 1;

    let mut ptx = format!(
        ".version 7.8\n\
         .target {sm_target}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_map_f32(\n\
             .param .u64 p_in,\n\
             .param .u64 p_out,\n\
             .param .u64 p_len,\n\
             .param .f32 p_p0\n\
         )\n\
         {{\n\
             .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_nctaid, %sidx, %stride32;\n\
             .reg .u64 %pin, %pout, %len, %idx, %stride, %off, %ain, %aout;\n\
             .reg .f32 %elem, %arg_p0, %fv<{n_v}>;\n\
             .reg .pred %ploop;\n\n\
             ld.param.u64 %pin, [p_in];\n\
             ld.param.u64 %pout, [p_out];\n\
             ld.param.u64 %len, [p_len];\n\
             ld.param.f32 %arg_p0, [p_p0];\n\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             mov.u32 %r_ntid, %ntid.x;\n\
             mov.u32 %r_nctaid, %nctaid.x;\n\
             mad.lo.u32 %sidx, %r_ctaid, %r_ntid, %r_tid;\n\
             mul.lo.u32 %stride32, %r_ntid, %r_nctaid;\n\
             cvt.u64.u32 %idx, %sidx;\n\
             cvt.u64.u32 %stride, %stride32;\n\n\
         L_LOOP:\n\
             setp.ge.u64 %ploop, %idx, %len;\n\
             @%ploop bra L_EXIT;\n\
             shl.b64 %off, %idx, 2;\n\
             add.u64 %ain, %pin, %off;\n\
             add.u64 %aout, %pout, %off;\n\
             ld.global.f32 %elem, [%ain];\n"
    );

    for (i, op) in g.nodes.iter().enumerate() {
        let d = format!("%fv{i}");
        match *op {
            Op::Arg(0) => ptx.push_str(&format!("    mov.f32 {d}, %elem;\n")),
            Op::Arg(1) => ptx.push_str(&format!("    mov.f32 {d}, %arg_p0;\n")),
            Op::FConst(bits) => ptx.push_str(&format!("    mov.b32 {d}, 0x{bits:08x};\n")),
            Op::FNeg(a) => ptx.push_str(&format!("    neg.f32 {d}, %fv{a};\n")),
            Op::FAbs(a) => ptx.push_str(&format!("    abs.f32 {d}, %fv{a};\n")),
            Op::FSqrt(a) => ptx.push_str(&format!("    sqrt.rn.f32 {d}, %fv{a};\n")),
            Op::FAdd(a, b) => ptx.push_str(&format!("    add.f32 {d}, %fv{a}, %fv{b};\n")),
            Op::FSub(a, b) => ptx.push_str(&format!("    sub.f32 {d}, %fv{a}, %fv{b};\n")),
            Op::FMul(a, b) => ptx.push_str(&format!("    mul.f32 {d}, %fv{a}, %fv{b};\n")),
            Op::FDiv(a, b) => ptx.push_str(&format!("    div.rn.f32 {d}, %fv{a}, %fv{b};\n")),
            Op::FMin(a, b) => ptx.push_str(&format!("    min.f32 {d}, %fv{a}, %fv{b};\n")),
            Op::FMax(a, b) => ptx.push_str(&format!("    max.f32 {d}, %fv{a}, %fv{b};\n")),
            Op::FFma(a, b, c) => {
                ptx.push_str(&format!("    fma.rn.f32 {d}, %fv{a}, %fv{b}, %fv{c};\n"));
            }
            _ => return Err(format!("unsupported op {:?} in ArrayMapF32 PTX", op)),
        }
    }
    let out_node = g.outputs[0] as usize;
    ptx.push_str(&format!(
        "    st.global.f32 [%aout], %fv{out_node};\n\
             add.u64 %idx, %idx, %stride;\n\
             bra L_LOOP;\n\
         L_EXIT:\n\
             ret;\n\
         }}\n"
    ));
    Ok(ptx)
}

/// Compile Quantized AI Linear Layer Projection (`GemmI8`: `C[M, N] = W[M, K] * X[N, K]^T`)
/// directly onto **NVIDIA Ampere/Ada Tensor Cores** using warp-level
/// **`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`** PTX instructions!
/// - Block = 4 warps (128 threads) computing a 64x32 output tile
/// - Each warp executes 4 Tensor Core MMAs per K=32 tile (16,384 int8 MACs/warp/step!)
/// - Bank-conflict-free stride-9 shared memory staging (`smW[576]`, `smX[288]`)
/// - Arbitrary M, N, K4 edge-safe (zero external crates, zero CUDA SDK!)
pub fn compile_gemm_i8_tensorcore_ptx(sm_target: &str) -> String {
    let mut ptx = format!(
        ".version 7.8\n\
         .target {sm_target}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_gemm_i8_tc(\n\
             .param .u64 p_w,\n\
             .param .u64 p_x,\n\
             .param .u64 p_out,\n\
             .param .u32 p_m,\n\
             .param .u32 p_n,\n\
             .param .u32 p_k4\n\
         )\n\
         {{\n\
             .shared .align 4 .b32 smW[576];\n\
             .shared .align 4 .b32 smX[288];\n\
             .reg .u32 %r_tid, %r_ctaid, %m, %n, %k4, %grid_n, %bx, %by, %bm, %bn;\n\
             .reg .u32 %warp_id, %lane, %wy, %wx, %gid, %tg, %ld_tx, %ld_ty, %kt, %kidx, %rc, %sm_i;\n\
             .reg .u32 %wm0, %wn0, %out_r, %out_c;\n\
             .reg .b32 %tmp_ld, %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7, %b0, %b1, %b2, %b3;\n\
             .reg .s32 %c00_0, %c00_1, %c00_2, %c00_3, %c01_0, %c01_1, %c01_2, %c01_3;\n\
             .reg .s32 %c10_0, %c10_1, %c10_2, %c10_3, %c11_0, %c11_1, %c11_2, %c11_3;\n\
             .reg .u64 %pw, %px, %pout, %smW_base, %smX_base, %smW_ld, %smX_ld, %smW_frag, %smX_frag, %g_off, %g_addr, %tmp64;\n\
             .reg .s64 %sum64;\n\
             .reg .pred %p_kt, %p_k, %p_rc, %p_ok, %p_r, %p_c;\n\n\
             ld.param.u64 %pw, [p_w];\n\
             ld.param.u64 %px, [p_x];\n\
             ld.param.u64 %pout, [p_out];\n\
             ld.param.u32 %m, [p_m];\n\
             ld.param.u32 %n, [p_n];\n\
             ld.param.u32 %k4, [p_k4];\n\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             add.u32 %grid_n, %n, 31;\n\
             shr.u32 %grid_n, %grid_n, 5;\n\
             div.u32 %by, %r_ctaid, %grid_n;\n\
             rem.u32 %bx, %r_ctaid, %grid_n;\n\
             shl.b32 %bm, %by, 6;\n\
             shl.b32 %bn, %bx, 5;\n\n\
             and.b32 %ld_tx, %r_tid, 7;\n\
             shr.u32 %ld_ty, %r_tid, 3;\n\
             shr.u32 %warp_id, %r_tid, 5;\n\
             and.b32 %lane, %r_tid, 31;\n\
             shr.u32 %wy, %warp_id, 1;\n\
             and.b32 %wx, %warp_id, 1;\n\
             shr.u32 %gid, %lane, 2;\n\
             and.b32 %tg, %lane, 3;\n\n\
             mov.u64 %smW_base, smW;\n\
             mov.u64 %smX_base, smX;\n\
             mad.lo.u32 %sm_i, %ld_ty, 9, %ld_tx;\n\
             cvt.u64.u32 %tmp64, %sm_i;\n\
             shl.b64 %tmp64, %tmp64, 2;\n\
             add.u64 %smW_ld, %smW_base, %tmp64;\n\
             add.u64 %smX_ld, %smX_base, %tmp64;\n\n\
             shl.b32 %wm0, %wy, 5;\n\
             add.u32 %sm_i, %wm0, %gid;\n\
             mad.lo.u32 %sm_i, %sm_i, 9, %tg;\n\
             cvt.u64.u32 %tmp64, %sm_i;\n\
             shl.b64 %tmp64, %tmp64, 2;\n\
             add.u64 %smW_frag, %smW_base, %tmp64;\n\n\
             shl.b32 %wn0, %wx, 4;\n\
             add.u32 %sm_i, %wn0, %gid;\n\
             mad.lo.u32 %sm_i, %sm_i, 9, %tg;\n\
             cvt.u64.u32 %tmp64, %sm_i;\n\
             shl.b64 %tmp64, %tmp64, 2;\n\
             add.u64 %smX_frag, %smX_base, %tmp64;\n\n\
             mov.s32 %c00_0, 0; mov.s32 %c00_1, 0; mov.s32 %c00_2, 0; mov.s32 %c00_3, 0;\n\
             mov.s32 %c01_0, 0; mov.s32 %c01_1, 0; mov.s32 %c01_2, 0; mov.s32 %c01_3, 0;\n\
             mov.s32 %c10_0, 0; mov.s32 %c10_1, 0; mov.s32 %c10_2, 0; mov.s32 %c10_3, 0;\n\
             mov.s32 %c11_0, 0; mov.s32 %c11_1, 0; mov.s32 %c11_2, 0; mov.s32 %c11_3, 0;\n\
             mov.u32 %kt, 0;\n\n\
         L_KT:\n\
             setp.ge.u32 %p_kt, %kt, %k4;\n\
             @%p_kt bra L_DONE;\n\
             add.u32 %kidx, %kt, %ld_tx;\n\
             setp.lt.u32 %p_k, %kidx, %k4;\n"
    );

    // 4 unrolled coalesced loads into smW (64 rows x 8 int32 words = 64 x 32 int8)
    for (idx, r_off) in [0u32, 16, 32, 48].iter().enumerate() {
        let sm_byte = r_off * 9 * 4;
        ptx.push_str(&format!(
            "    add.u32 %rc, %bm, %ld_ty;\n\
                 add.u32 %rc, %rc, {r_off};\n\
                 setp.lt.u32 %p_rc, %rc, %m;\n\
                 and.pred %p_ok, %p_rc, %p_k;\n\
                 mov.b32 %tmp_ld, 0;\n\
                 @!%p_ok bra L_SW{idx};\n\
                 mul.wide.u32 %g_off, %rc, %k4;\n\
                 cvt.u64.u32 %tmp64, %kidx;\n\
                 add.u64 %g_off, %g_off, %tmp64;\n\
                 shl.b64 %g_off, %g_off, 2;\n\
                 add.u64 %g_addr, %pw, %g_off;\n\
                 ld.global.b32 %tmp_ld, [%g_addr];\n\
             L_SW{idx}:\n\
                 st.shared.b32 [%smW_ld+{sm_byte}], %tmp_ld;\n"
        ));
    }

    // 2 unrolled coalesced loads into smX (32 cols x 8 int32 words = 32 x 32 int8)
    for (idx, c_off) in [0u32, 16].iter().enumerate() {
        let sm_byte = c_off * 9 * 4;
        ptx.push_str(&format!(
            "    add.u32 %rc, %bn, %ld_ty;\n\
                 add.u32 %rc, %rc, {c_off};\n\
                 setp.lt.u32 %p_rc, %rc, %n;\n\
                 and.pred %p_ok, %p_rc, %p_k;\n\
                 mov.b32 %tmp_ld, 0;\n\
                 @!%p_ok bra L_SX{idx};\n\
                 mul.wide.u32 %g_off, %rc, %k4;\n\
                 cvt.u64.u32 %tmp64, %kidx;\n\
                 add.u64 %g_off, %g_off, %tmp64;\n\
                 shl.b64 %g_off, %g_off, 2;\n\
                 add.u64 %g_addr, %px, %g_off;\n\
                 ld.global.b32 %tmp_ld, [%g_addr];\n\
             L_SX{idx}:\n\
                 st.shared.b32 [%smX_ld+{sm_byte}], %tmp_ld;\n"
        ));
    }

    // Tensor Core warp-level MMA: 12 shared loads -> 4x mma.sync.aligned.m16n8k32 (16,384 int8 MACs/warp!)
    ptx.push_str(
        "    bar.sync 0;\n\
             ld.shared.b32 %a0, [%smW_frag+0];\n\
             ld.shared.b32 %a1, [%smW_frag+288];\n\
             ld.shared.b32 %a2, [%smW_frag+16];\n\
             ld.shared.b32 %a3, [%smW_frag+304];\n\
             ld.shared.b32 %a4, [%smW_frag+576];\n\
             ld.shared.b32 %a5, [%smW_frag+864];\n\
             ld.shared.b32 %a6, [%smW_frag+592];\n\
             ld.shared.b32 %a7, [%smW_frag+880];\n\
             ld.shared.b32 %b0, [%smX_frag+0];\n\
             ld.shared.b32 %b1, [%smX_frag+16];\n\
             ld.shared.b32 %b2, [%smX_frag+288];\n\
             ld.shared.b32 %b3, [%smX_frag+304];\n\
             mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c00_0,%c00_1,%c00_2,%c00_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c00_0,%c00_1,%c00_2,%c00_3};\n\
             mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c01_0,%c01_1,%c01_2,%c01_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%c01_0,%c01_1,%c01_2,%c01_3};\n\
             mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c10_0,%c10_1,%c10_2,%c10_3}, {%a4,%a5,%a6,%a7}, {%b0,%b1}, {%c10_0,%c10_1,%c10_2,%c10_3};\n\
             mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c11_0,%c11_1,%c11_2,%c11_3}, {%a4,%a5,%a6,%a7}, {%b2,%b3}, {%c11_0,%c11_1,%c11_2,%c11_3};\n\
             bar.sync 0;\n\
             add.u32 %kt, %kt, 8;\n\
             bra L_KT;\n\n\
         L_DONE:\n",
    );

    // Emit bounds-guarded global s64 stores for all 16 output accumulators per thread!
    let quads = [
        (0u32, 0u32, ["%c00_0", "%c00_1", "%c00_2", "%c00_3"]),
        (0u32, 8u32, ["%c01_0", "%c01_1", "%c01_2", "%c01_3"]),
        (16u32, 0u32, ["%c10_0", "%c10_1", "%c10_2", "%c10_3"]),
        (16u32, 8u32, ["%c11_0", "%c11_1", "%c11_2", "%c11_3"]),
    ];
    let mut lbl = 0u32;
    for (m_off, n_off, regs) in quads {
        let entries = [
            (m_off, n_off, regs[0], 0u32),
            (m_off, n_off, regs[1], 1u32),
            (m_off + 8, n_off, regs[2], 0u32),
            (m_off + 8, n_off, regs[3], 1u32),
        ];
        for (ro, no, reg, col_add) in entries {
            lbl += 1;
            ptx.push_str(&format!(
                "    add.u32 %out_r, %bm, %wm0;\n\
                     add.u32 %out_r, %out_r, %gid;\n\
                     add.u32 %out_r, %out_r, {ro};\n\
                     shl.b32 %out_c, %tg, 1;\n\
                     add.u32 %out_c, %out_c, %bn;\n\
                     add.u32 %out_c, %out_c, %wn0;\n\
                     add.u32 %out_c, %out_c, {};\n\
                     setp.lt.u32 %p_r, %out_r, %m;\n\
                     setp.lt.u32 %p_c, %out_c, %n;\n\
                     and.pred %p_ok, %p_r, %p_c;\n\
                     @!%p_ok bra L_ST_{lbl};\n\
                     cvt.s64.s32 %sum64, {reg};\n\
                     mul.wide.u32 %g_off, %out_r, %n;\n\
                     cvt.u64.u32 %tmp64, %out_c;\n\
                     add.u64 %g_off, %g_off, %tmp64;\n\
                     shl.b64 %g_off, %g_off, 3;\n\
                     add.u64 %g_addr, %pout, %g_off;\n\
                     st.global.s64 [%g_addr], %sum64;\n\
                 L_ST_{lbl}:\n",
                no + col_add
            ));
        }
    }
    ptx.push_str("    ret;\n}\n");
    ptx
}

/// High-Occupancy **Ada Lovelace `cp.async` Double-Buffered `128x64x64` Tensor Core GEMM**
/// with optional **Fused ReLU Epilogue** (`p_fuse_relu = 0` for exact i64, `1` for fused `max(0, c)`):
/// - Block = 8 warps (256 threads) in a 4x2 warp layout computing a **128x64** output tile
/// - Each warp computes **32x32** = **16 Tensor Core `mma.sync.aligned.m16n8k32` ops per K=64 tile** (65,536 MACs/warp/tile!)
/// - **Asynchronous L2->SMEM hardware DMA (`cp.async.cg.shared.global`, 16 bytes/inst)** overlapped
///   with double-buffered shared memory (`stage 0 / stage 1`) — only 3 `cp.async` per thread per tile!
/// - Zero CUDA SDK, zero cuBLAS, zero external crates!
pub fn compile_gemm_i8_tc_v2_ptx(sm_target: &str) -> String {
    // Shared memory per stage:
    //   smW: 128 rows x 20 int32 (80 bytes/row, 16-byte aligned!) = 10,240 B/stage -> 20,480 B total (5,120 b32)
    //   smX:  64 rows x 20 int32 (80 bytes/row, 16-byte aligned!) =  5,120 B/stage -> 10,240 B total (2,560 b32)
    let mut ptx = format!(
        ".version 7.8\n\
         .target {sm_target}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_gemm_i8_tc_v2(\n\
             .param .u64 p_w,\n\
             .param .u64 p_x,\n\
             .param .u64 p_out,\n\
             .param .u32 p_m,\n\
             .param .u32 p_n,\n\
             .param .u32 p_k4,\n\
             .param .u32 p_fuse_relu\n\
         )\n\
         {{\n\
             .shared .align 16 .b32 smW[5120];\n\
             .shared .align 16 .b32 smX[2560];\n\
             .reg .u32 %r_tid, %r_ctaid, %m, %n, %k4, %fuse_relu, %grid_n, %bx, %by, %bm, %bn;\n\
             .reg .u32 %warp_id, %lane, %wy, %wx, %gid, %tg, %tx4, %ty4, %wm0, %wn0;\n\
             .reg .u32 %kt, %kt_next, %kidx, %rc, %sz, %stage, %next_stage, %sm_i, %out_r, %out_c;\n\
             .reg .b32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7;\n\
             .reg .b32 %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7;\n\
             .reg .s32 %c00_0, %c00_1, %c00_2, %c00_3, %c01_0, %c01_1, %c01_2, %c01_3;\n\
             .reg .s32 %c02_0, %c02_1, %c02_2, %c02_3, %c03_0, %c03_1, %c03_2, %c03_3;\n\
             .reg .s32 %c10_0, %c10_1, %c10_2, %c10_3, %c11_0, %c11_1, %c11_2, %c11_3;\n\
             .reg .s32 %c12_0, %c12_1, %c12_2, %c12_3, %c13_0, %c13_1, %c13_2, %c13_3;\n\
             .reg .s32 %val_out;\n\
             .reg .u64 %pw, %px, %pout, %smW_base, %smX_base, %smW_ld0, %smX_ld0, %smW_f0, %smX_f0;\n\
             .reg .u64 %smW_ld, %smX_ld, %smW_f, %smX_f, %st_off_w, %st_off_x, %g_off, %g_addr, %safe_g, %tmp64;\n\
             .reg .s64 %sum64;\n\
             .reg .pred %p_loop, %p_has_next, %p_k, %p_rc, %p_ok, %p_r, %p_c, %p_relu;\n\n\
             ld.param.u64 %pw, [p_w];\n\
             ld.param.u64 %px, [p_x];\n\
             ld.param.u64 %pout, [p_out];\n\
             ld.param.u32 %m, [p_m];\n\
             ld.param.u32 %n, [p_n];\n\
             ld.param.u32 %k4, [p_k4];\n\
             ld.param.u32 %fuse_relu, [p_fuse_relu];\n\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             add.u32 %grid_n, %n, 63;\n\
             shr.u32 %grid_n, %grid_n, 6;\n\
             div.u32 %by, %r_ctaid, %grid_n;\n\
             rem.u32 %bx, %r_ctaid, %grid_n;\n\
             shl.b32 %bm, %by, 7;\n\
             shl.b32 %bn, %bx, 6;\n\n\
             // 256 threads -> 64 rows x 4 (16-byte) chunks along K=64!\n\
             and.b32 %tx4, %r_tid, 3;\n\
             shr.u32 %ty4, %r_tid, 2;\n\
             shr.u32 %warp_id, %r_tid, 5;\n\
             and.b32 %lane, %r_tid, 31;\n\
             shr.u32 %wy, %warp_id, 1;\n\
             and.b32 %wx, %warp_id, 1;\n\
             shr.u32 %gid, %lane, 2;\n\
             and.b32 %tg, %lane, 3;\n\n\
             mov.u64 %smW_base, smW;\n\
             mov.u64 %smX_base, smX;\n\
             // Stage-0 load offsets: row = ty4 (stride 80B), chunk = tx4 * 16B\n\
             mul.lo.u32 %sm_i, %ty4, 80;\n\
             mad.lo.u32 %sm_i, %tx4, 16, %sm_i;\n\
             cvt.u64.u32 %tmp64, %sm_i;\n\
             add.u64 %smW_ld0, %smW_base, %tmp64;\n\
             add.u64 %smX_ld0, %smX_base, %tmp64;\n\n\
             // Stage-0 warp MMA fragment offsets: stride 20 words = 80 bytes/row\n\
             shl.b32 %wm0, %wy, 5;\n\
             add.u32 %sm_i, %wm0, %gid;\n\
             mul.lo.u32 %sm_i, %sm_i, 80;\n\
             mad.lo.u32 %sm_i, %tg, 4, %sm_i;\n\
             cvt.u64.u32 %tmp64, %sm_i;\n\
             add.u64 %smW_f0, %smW_base, %tmp64;\n\n\
             shl.b32 %wn0, %wx, 5;\n\
             add.u32 %sm_i, %wn0, %gid;\n\
             mul.lo.u32 %sm_i, %sm_i, 80;\n\
             mad.lo.u32 %sm_i, %tg, 4, %sm_i;\n\
             cvt.u64.u32 %tmp64, %sm_i;\n\
             add.u64 %smX_f0, %smX_base, %tmp64;\n\n\
             mov.s32 %c00_0, 0; mov.s32 %c00_1, 0; mov.s32 %c00_2, 0; mov.s32 %c00_3, 0;\n\
             mov.s32 %c01_0, 0; mov.s32 %c01_1, 0; mov.s32 %c01_2, 0; mov.s32 %c01_3, 0;\n\
             mov.s32 %c02_0, 0; mov.s32 %c02_1, 0; mov.s32 %c02_2, 0; mov.s32 %c02_3, 0;\n\
             mov.s32 %c03_0, 0; mov.s32 %c03_1, 0; mov.s32 %c03_2, 0; mov.s32 %c03_3, 0;\n\
             mov.s32 %c10_0, 0; mov.s32 %c10_1, 0; mov.s32 %c10_2, 0; mov.s32 %c10_3, 0;\n\
             mov.s32 %c11_0, 0; mov.s32 %c11_1, 0; mov.s32 %c11_2, 0; mov.s32 %c11_3, 0;\n\
             mov.s32 %c12_0, 0; mov.s32 %c12_1, 0; mov.s32 %c12_2, 0; mov.s32 %c12_3, 0;\n\
             mov.s32 %c13_0, 0; mov.s32 %c13_1, 0; mov.s32 %c13_2, 0; mov.s32 %c13_3, 0;\n\n"
    );

    // Helper closure to emit 3 async 16-byte `cp.async.cg.shared.global` loads for tile at `kt_reg` into `stage_reg`!
    let emit_async_tile_load = |ptx: &mut String, kt_reg: &str, smw_reg: &str, smx_reg: &str| {
        ptx.push_str(&format!(
            "    shl.b32 %kidx, %tx4, 2;\n\
                 add.u32 %kidx, {kt_reg}, %kidx;\n\
                 setp.lt.u32 %p_k, %kidx, %k4;\n\
                 // Async 16B load W rows [0..63]\n\
                 add.u32 %rc, %bm, %ty4;\n\
                 setp.lt.u32 %p_rc, %rc, %m;\n\
                 and.pred %p_ok, %p_rc, %p_k;\n\
                 selp.u32 %sz, 16, 0, %p_ok;\n\
                 mul.wide.u32 %g_off, %rc, %k4;\n\
                 cvt.u64.u32 %tmp64, %kidx;\n\
                 add.u64 %g_off, %g_off, %tmp64;\n\
                 shl.b64 %g_off, %g_off, 2;\n\
                 add.u64 %g_addr, %pw, %g_off;\n\
                 selp.u64 %safe_g, %g_addr, %pw, %p_ok;\n\
                 cp.async.cg.shared.global [{smw_reg}+0], [%safe_g], 16, %sz;\n\
                 // Async 16B load W rows [64..127] (+64*80 = +5120B)\n\
                 add.u32 %rc, %rc, 64;\n\
                 setp.lt.u32 %p_rc, %rc, %m;\n\
                 and.pred %p_ok, %p_rc, %p_k;\n\
                 selp.u32 %sz, 16, 0, %p_ok;\n\
                 mul.wide.u32 %g_off, %rc, %k4;\n\
                 cvt.u64.u32 %tmp64, %kidx;\n\
                 add.u64 %g_off, %g_off, %tmp64;\n\
                 shl.b64 %g_off, %g_off, 2;\n\
                 add.u64 %g_addr, %pw, %g_off;\n\
                 selp.u64 %safe_g, %g_addr, %pw, %p_ok;\n\
                 cp.async.cg.shared.global [{smw_reg}+5120], [%safe_g], 16, %sz;\n\
                 // Async 16B load X cols [0..63]\n\
                 add.u32 %rc, %bn, %ty4;\n\
                 setp.lt.u32 %p_rc, %rc, %n;\n\
                 and.pred %p_ok, %p_rc, %p_k;\n\
                 selp.u32 %sz, 16, 0, %p_ok;\n\
                 mul.wide.u32 %g_off, %rc, %k4;\n\
                 cvt.u64.u32 %tmp64, %kidx;\n\
                 add.u64 %g_off, %g_off, %tmp64;\n\
                 shl.b64 %g_off, %g_off, 2;\n\
                 add.u64 %g_addr, %px, %g_off;\n\
                 selp.u64 %safe_g, %g_addr, %px, %p_ok;\n\
                 cp.async.cg.shared.global [{smx_reg}+0], [%safe_g], 16, %sz;\n\
                 cp.async.commit_group;\n"
        ));
    };

    // PROLOGUE: prefetch tile 0 asynchronously into stage 0!
    ptx.push_str(
        "    mov.u32 %kt, 0;\n\
             mov.u32 %stage, 0;\n\
             setp.ge.u32 %p_loop, %kt, %k4;\n\
             @%p_loop bra L_DONE;\n",
    );
    emit_async_tile_load(&mut ptx, "%kt", "%smW_ld0", "%smX_ld0");

    // MAIN DOUBLE-BUFFERED PIPELINE LOOP (stride 16 words = 64 int8 per tile!)
    ptx.push_str(
        "L_KT:\n\
             add.u32 %kt_next, %kt, 16;\n\
             setp.lt.u32 %p_has_next, %kt_next, %k4;\n\
             xor.b32 %next_stage, %stage, 1;\n\
             @!%p_has_next bra L_WAIT_LAST;\n\
             // Kick off NEXT tile into `next_stage` BEFORE waiting on current tile!\n\
             mul.wide.u32 %st_off_w, %next_stage, 10240;\n\
             mul.wide.u32 %st_off_x, %next_stage, 5120;\n\
             add.u64 %smW_ld, %smW_ld0, %st_off_w;\n\
             add.u64 %smX_ld, %smX_ld0, %st_off_x;\n",
    );
    emit_async_tile_load(&mut ptx, "%kt_next", "%smW_ld", "%smX_ld");
    ptx.push_str(
        "    cp.async.wait_group 1;\n\
             bra L_COMP;\n\
         L_WAIT_LAST:\n\
             cp.async.wait_group 0;\n\
         L_COMP:\n\
             bar.sync 0;\n\
             mul.wide.u32 %st_off_w, %stage, 10240;\n\
             mul.wide.u32 %st_off_x, %stage, 5120;\n\
             add.u64 %smW_f, %smW_f0, %st_off_w;\n\
             add.u64 %smX_f, %smX_f0, %st_off_x;\n",
    );

    // 2 K-substeps (k_off = 0 and +32 bytes) x 8 Tensor Core MMAs = 16 MMAs = 65,536 MACs/warp!
    for k_byte in [0u32, 32u32] {
        ptx.push_str(&format!(
            "    ld.shared.b32 %a0, [%smW_f+{}];\n\
                 ld.shared.b32 %a1, [%smW_f+{}];\n\
                 ld.shared.b32 %a2, [%smW_f+{}];\n\
                 ld.shared.b32 %a3, [%smW_f+{}];\n\
                 ld.shared.b32 %a4, [%smW_f+{}];\n\
                 ld.shared.b32 %a5, [%smW_f+{}];\n\
                 ld.shared.b32 %a6, [%smW_f+{}];\n\
                 ld.shared.b32 %a7, [%smW_f+{}];\n\
                 ld.shared.b32 %b0, [%smX_f+{}];\n\
                 ld.shared.b32 %b1, [%smX_f+{}];\n\
                 ld.shared.b32 %b2, [%smX_f+{}];\n\
                 ld.shared.b32 %b3, [%smX_f+{}];\n\
                 ld.shared.b32 %b4, [%smX_f+{}];\n\
                 ld.shared.b32 %b5, [%smX_f+{}];\n\
                 ld.shared.b32 %b6, [%smX_f+{}];\n\
                 ld.shared.b32 %b7, [%smX_f+{}];\n\
                 mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%c00_0,%c00_1,%c00_2,%c00_3}}, {{%a0,%a1,%a2,%a3}}, {{%b0,%b1}}, {{%c00_0,%c00_1,%c00_2,%c00_3}};\n\
                 mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%c01_0,%c01_1,%c01_2,%c01_3}}, {{%a0,%a1,%a2,%a3}}, {{%b2,%b3}}, {{%c01_0,%c01_1,%c01_2,%c01_3}};\n\
                 mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%c02_0,%c02_1,%c02_2,%c02_3}}, {{%a0,%a1,%a2,%a3}}, {{%b4,%b5}}, {{%c02_0,%c02_1,%c02_2,%c02_3}};\n\
                 mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%c03_0,%c03_1,%c03_2,%c03_3}}, {{%a0,%a1,%a2,%a3}}, {{%b6,%b7}}, {{%c03_0,%c03_1,%c03_2,%c03_3}};\n\
                 mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%c10_0,%c10_1,%c10_2,%c10_3}}, {{%a4,%a5,%a6,%a7}}, {{%b0,%b1}}, {{%c10_0,%c10_1,%c10_2,%c10_3}};\n\
                 mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%c11_0,%c11_1,%c11_2,%c11_3}}, {{%a4,%a5,%a6,%a7}}, {{%b2,%b3}}, {{%c11_0,%c11_1,%c11_2,%c11_3}};\n\
                 mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%c12_0,%c12_1,%c12_2,%c12_3}}, {{%a4,%a5,%a6,%a7}}, {{%b4,%b5}}, {{%c12_0,%c12_1,%c12_2,%c12_3}};\n\
                 mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%c13_0,%c13_1,%c13_2,%c13_3}}, {{%a4,%a5,%a6,%a7}}, {{%b6,%b7}}, {{%c13_0,%c13_1,%c13_2,%c13_3}};\n",
            k_byte, k_byte + 640, k_byte + 16, k_byte + 656,
            k_byte + 1280, k_byte + 1920, k_byte + 1296, k_byte + 1936,
            k_byte, k_byte + 16, k_byte + 640, k_byte + 656,
            k_byte + 1280, k_byte + 1296, k_byte + 1920, k_byte + 1936,
        ));
    }

    ptx.push_str(
        "    bar.sync 0;\n\
             mov.u32 %kt, %kt_next;\n\
             mov.u32 %stage, %next_stage;\n\
             @%p_has_next bra L_KT;\n\n\
         L_DONE:\n\
             setp.ne.u32 %p_relu, %fuse_relu, 0;\n",
    );

    // Epilogue: store all 32 register outputs (with optional in-register fused ReLU!)
    let quads = [
        (0u32, 0u32, ["%c00_0", "%c00_1", "%c00_2", "%c00_3"]),
        (0u32, 8u32, ["%c01_0", "%c01_1", "%c01_2", "%c01_3"]),
        (0u32, 16u32, ["%c02_0", "%c02_1", "%c02_2", "%c02_3"]),
        (0u32, 24u32, ["%c03_0", "%c03_1", "%c03_2", "%c03_3"]),
        (16u32, 0u32, ["%c10_0", "%c10_1", "%c10_2", "%c10_3"]),
        (16u32, 8u32, ["%c11_0", "%c11_1", "%c11_2", "%c11_3"]),
        (16u32, 16u32, ["%c12_0", "%c12_1", "%c12_2", "%c12_3"]),
        (16u32, 24u32, ["%c13_0", "%c13_1", "%c13_2", "%c13_3"]),
    ];
    let mut lbl = 0u32;
    for (m_off, n_off, regs) in quads {
        let entries = [
            (m_off, n_off, regs[0], 0u32),
            (m_off, n_off, regs[1], 1u32),
            (m_off + 8, n_off, regs[2], 0u32),
            (m_off + 8, n_off, regs[3], 1u32),
        ];
        for (ro, no, reg, col_add) in entries {
            lbl += 1;
            ptx.push_str(&format!(
                "    add.u32 %out_r, %bm, %wm0;\n\
                     add.u32 %out_r, %out_r, %gid;\n\
                     add.u32 %out_r, %out_r, {ro};\n\
                     shl.b32 %out_c, %tg, 1;\n\
                     add.u32 %out_c, %out_c, %bn;\n\
                     add.u32 %out_c, %out_c, %wn0;\n\
                     add.u32 %out_c, %out_c, {};\n\
                     setp.lt.u32 %p_r, %out_r, %m;\n\
                     setp.lt.u32 %p_c, %out_c, %n;\n\
                     and.pred %p_ok, %p_r, %p_c;\n\
                     @!%p_ok bra L_ST2_{lbl};\n\
                     mov.s32 %val_out, {reg};\n\
                     @%p_relu max.s32 %val_out, %val_out, 0;\n\
                     cvt.s64.s32 %sum64, %val_out;\n\
                     mul.wide.u32 %g_off, %out_r, %n;\n\
                     cvt.u64.u32 %tmp64, %out_c;\n\
                     add.u64 %g_off, %g_off, %tmp64;\n\
                     shl.b64 %g_off, %g_off, 3;\n\
                     add.u64 %g_addr, %pout, %g_off;\n\
                     st.global.s64 [%g_addr], %sum64;\n\
                 L_ST2_{lbl}:\n",
                no + col_add
            ));
        }
    }
    ptx.push_str("    ret;\n}\n");
    ptx
}

/// Pack signed 4-bit weights (`-8..+7`) into NOEMA's zero-borrow nibble-interleaved `W4` layout!
/// Every 8 consecutive weights `[w0..w7]` pack into 4 bytes (`1 u32`):
/// byte `b` (`0..3`) holds `w_b` in bits `0..3` and `w_{b+4}` in bits `4..7` -> **2x less VRAM!**
pub fn pack_w4_interleaved(weights_i4: &[i8]) -> Vec<u8> {
    assert!(weights_i4.len() % 8 == 0, "W4 length must be a multiple of 8");
    let mut out = Vec::with_capacity(weights_i4.len() / 2);
    for ch in weights_i4.chunks_exact(8) {
        for b in 0..4 {
            let lo = (ch[b] & 0x0F) as u8;
            let hi = (ch[b + 4] & 0x0F) as u8;
            out.push(lo | (hi << 4));
        }
    }
    out
}

/// Compile **Packed 4-Bit Weight (`W4A8`: `int4` weights x `int8` activations)** NVIDIA Tensor Core PTX!
/// Loads 2x compressed `int4` weights from VRAM, unpacks 4 signed `int4 -> int8` in parallel per
/// register via zero-borrow algebraic bit-twiddling (`(p & 0x08080808)*31 | (p & 0x07070707)`),
/// and feeds directly into **`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`**!
pub fn compile_gemm_w4a8_tensorcore_ptx(sm_target: &str) -> String {
    // 64x32 output tile, K_TILE = 32 int8s (W_packed = 4 b32 words/row -> stride 5; X = 8 b32 words/row -> stride 9)
    let mut ptx = format!(
        ".version 7.8\n\
         .target {sm_target}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_gemm_w4a8_tc(\n\
             .param .u64 p_w4,\n\
             .param .u64 p_x,\n\
             .param .u64 p_out,\n\
             .param .u32 p_m,\n\
             .param .u32 p_n,\n\
             .param .u32 p_k8\n\
         )\n\
         {{\n\
             .shared .align 4 .b32 smW4[320];\n\
             .shared .align 4 .b32 smX[288];\n\
             .reg .u32 %r_tid, %r_ctaid, %m, %n, %k8, %k4, %grid_n, %bx, %by, %bm, %bn;\n\
             .reg .u32 %warp_id, %lane, %wy, %wx, %gid, %tg, %ld_tx, %ld_ty, %kt8, %kidx, %rc, %sm_i;\n\
             .reg .u32 %wm0, %wn0, %out_r, %out_c;\n\
             .reg .b32 %tmp_ld, %p0, %p1, %p2, %p3, %u_s, %u_v, %u_hi;\n\
             .reg .b32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7, %b0, %b1, %b2, %b3;\n\
             .reg .s32 %c00_0, %c00_1, %c00_2, %c00_3, %c01_0, %c01_1, %c01_2, %c01_3;\n\
             .reg .s32 %c10_0, %c10_1, %c10_2, %c10_3, %c11_0, %c11_1, %c11_2, %c11_3;\n\
             .reg .u64 %pw, %px, %pout, %smW_base, %smX_base, %smW_ld, %smX_ld, %smW_frag, %smX_frag, %g_off, %g_addr, %tmp64;\n\
             .reg .s64 %sum64;\n\
             .reg .pred %p_kt, %p_k, %p_rc, %p_ok, %p_r, %p_c;\n\n\
             ld.param.u64 %pw, [p_w4];\n\
             ld.param.u64 %px, [p_x];\n\
             ld.param.u64 %pout, [p_out];\n\
             ld.param.u32 %m, [p_m];\n\
             ld.param.u32 %n, [p_n];\n\
             ld.param.u32 %k8, [p_k8];\n\
             shl.b32 %k4, %k8, 1;\n\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             add.u32 %grid_n, %n, 31;\n\
             shr.u32 %grid_n, %grid_n, 5;\n\
             div.u32 %by, %r_ctaid, %grid_n;\n\
             rem.u32 %bx, %r_ctaid, %grid_n;\n\
             shl.b32 %bm, %by, 6;\n\
             shl.b32 %bn, %bx, 5;\n\n\
             and.b32 %ld_tx, %r_tid, 7;\n\
             shr.u32 %ld_ty, %r_tid, 3;\n\
             shr.u32 %warp_id, %r_tid, 5;\n\
             and.b32 %lane, %r_tid, 31;\n\
             shr.u32 %wy, %warp_id, 1;\n\
             and.b32 %wx, %warp_id, 1;\n\
             shr.u32 %gid, %lane, 2;\n\
             and.b32 %tg, %lane, 3;\n\n\
             mov.u64 %smW_base, smW4;\n\
             mov.u64 %smX_base, smX;\n\
             // Load X (32x8 b32, stride 9)\n\
             mad.lo.u32 %sm_i, %ld_ty, 9, %ld_tx;\n\
             cvt.u64.u32 %tmp64, %sm_i;\n\
             shl.b64 %tmp64, %tmp64, 2;\n\
             add.u64 %smX_ld, %smX_base, %tmp64;\n\
             // Load W4 (64x4 b32, stride 5): 128 threads -> 32 rows x 4 words (2 loads per thread!)\n\
             shr.u32 %sm_i, %r_tid, 2;\n\
             and.b32 %rc, %r_tid, 3;\n\
             mad.lo.u32 %sm_i, %sm_i, 5, %rc;\n\
             cvt.u64.u32 %tmp64, %sm_i;\n\
             shl.b64 %tmp64, %tmp64, 2;\n\
             add.u64 %smW_ld, %smW_base, %tmp64;\n\n\
             // Warp W4 fragment offset: each thread needs 4 packed b32 words -> unpacked into 8 b32!\n\
             // Wait: thread (gid, tg) needs k4 = tg (low 4B) and k4 = tg+4 (high 4B) -> SAME packed word index `tg`!\n\
             // Because pack_w4_interleaved puts byte `b` in low nibble of word `w` and byte `b+4` in high nibble of word `w`!\n\
             // Wait: pack_w4_interleaved packs 8 consecutive elements into 1 word, so word `0` has [0..3 | 4..7], word `1` has [8..11 | 12..15],\n\
             // word `2` has [16..19 | 20..23], word `3` has [24..27 | 28..31].\n\
             // So for tg=0..3: k4=tg is at word (tg>>1) nibble (tg&1), and k4=tg+4 is at word ((tg>>1)+2) nibble (tg&1)!\n\
             shl.b32 %wm0, %wy, 5;\n\
             add.u32 %sm_i, %wm0, %gid;\n\
             mul.lo.u32 %sm_i, %sm_i, 5;\n\
             shr.u32 %rc, %tg, 1;\n\
             add.u32 %sm_i, %sm_i, %rc;\n\
             cvt.u64.u32 %tmp64, %sm_i;\n\
             shl.b64 %tmp64, %tmp64, 2;\n\
             add.u64 %smW_frag, %smW_base, %tmp64;\n\n\
             shl.b32 %wn0, %wx, 4;\n\
             add.u32 %sm_i, %wn0, %gid;\n\
             mad.lo.u32 %sm_i, %sm_i, 9, %tg;\n\
             cvt.u64.u32 %tmp64, %sm_i;\n\
             shl.b64 %tmp64, %tmp64, 2;\n\
             add.u64 %smX_frag, %smX_base, %tmp64;\n\n\
             mov.s32 %c00_0, 0; mov.s32 %c00_1, 0; mov.s32 %c00_2, 0; mov.s32 %c00_3, 0;\n\
             mov.s32 %c01_0, 0; mov.s32 %c01_1, 0; mov.s32 %c01_2, 0; mov.s32 %c01_3, 0;\n\
             mov.s32 %c10_0, 0; mov.s32 %c10_1, 0; mov.s32 %c10_2, 0; mov.s32 %c10_3, 0;\n\
             mov.s32 %c11_0, 0; mov.s32 %c11_1, 0; mov.s32 %c11_2, 0; mov.s32 %c11_3, 0;\n\
             mov.u32 %kt8, 0;\n\n\
         L_KT:\n\
             setp.ge.u32 %p_kt, %kt8, %k8;\n\
             @%p_kt bra L_DONE;\n"
    );

    // Load 64 rows x 4 packed W4 words (ONLY 2 global loads per thread -> 2x less VRAM traffic!)
    for (idx, r_off) in [0u32, 32].iter().enumerate() {
        let sm_byte = r_off * 5 * 4;
        ptx.push_str(&format!(
            "    and.b32 %kidx, %r_tid, 3;\n\
                 add.u32 %kidx, %kt8, %kidx;\n\
                 setp.lt.u32 %p_k, %kidx, %k8;\n\
                 shr.u32 %rc, %r_tid, 2;\n\
                 add.u32 %rc, %bm, %rc;\n\
                 add.u32 %rc, %rc, {r_off};\n\
                 setp.lt.u32 %p_rc, %rc, %m;\n\
                 and.pred %p_ok, %p_rc, %p_k;\n\
                 mov.b32 %tmp_ld, 0;\n\
                 @!%p_ok bra L_W4_{idx};\n\
                 mul.wide.u32 %g_off, %rc, %k8;\n\
                 cvt.u64.u32 %tmp64, %kidx;\n\
                 add.u64 %g_off, %g_off, %tmp64;\n\
                 shl.b64 %g_off, %g_off, 2;\n\
                 add.u64 %g_addr, %pw, %g_off;\n\
                 ld.global.b32 %tmp_ld, [%g_addr];\n\
             L_W4_{idx}:\n\
                 st.shared.b32 [%smW_ld+{sm_byte}], %tmp_ld;\n"
        ));
    }

    // Load 32 cols x 8 int8 X words
    for (idx, c_off) in [0u32, 16].iter().enumerate() {
        let sm_byte = c_off * 9 * 4;
        ptx.push_str(&format!(
            "    shl.b32 %kidx, %kt8, 1;\n\
                 add.u32 %kidx, %kidx, %ld_tx;\n\
                 setp.lt.u32 %p_k, %kidx, %k4;\n\
                 add.u32 %rc, %bn, %ld_ty;\n\
                 add.u32 %rc, %rc, {c_off};\n\
                 setp.lt.u32 %p_rc, %rc, %n;\n\
                 and.pred %p_ok, %p_rc, %p_k;\n\
                 mov.b32 %tmp_ld, 0;\n\
                 @!%p_ok bra L_X4_{idx};\n\
                 mul.wide.u32 %g_off, %rc, %k4;\n\
                 cvt.u64.u32 %tmp64, %kidx;\n\
                 add.u64 %g_off, %g_off, %tmp64;\n\
                 shl.b64 %g_off, %g_off, 2;\n\
                 add.u64 %g_addr, %px, %g_off;\n\
                 ld.global.b32 %tmp_ld, [%g_addr];\n\
             L_X4_{idx}:\n\
                 st.shared.b32 [%smX_ld+{sm_byte}], %tmp_ld;\n"
        ));
    }

    // Unpack int4 -> int8 in-register (zero-borrow `(p & 0x08080808)*31 | (p & 0x07070707)`) + 4x Tensor Core MMA!
    // Note: if (tg & 1) == 1 we shift right by 4 first to select the high nibble!
    ptx.push_str(
        "    bar.sync 0;\n\
             and.b32 %rc, %tg, 1;\n\
             shl.b32 %rc, %rc, 2;\n", // %rc = 0 if tg even, 4 if tg odd!
    );
    let unpack_one = |ptx: &mut String, dst: &str, sm_off: u32| {
        ptx.push_str(&format!(
            "    ld.shared.b32 %p0, [%smW_frag+{sm_off}];\n\
                 shr.u32 %p0, %p0, %rc;\n\
                 and.b32 %u_s, %p0, 0x08080808;\n\
                 and.b32 %u_v, %p0, 0x07070707;\n\
                 mul.lo.u32 %u_s, %u_s, 31;\n\
                 or.b32 {dst}, %u_s, %u_v;\n"
        ));
    };
    // Stride = 5 words = 20 bytes/row -> +8 rows = 160B, +16 rows = 320B, +24 rows = 480B; +2 words = +8B!
    unpack_one(&mut ptx, "%a0", 0);
    unpack_one(&mut ptx, "%a1", 160);
    unpack_one(&mut ptx, "%a2", 8);
    unpack_one(&mut ptx, "%a3", 168);
    unpack_one(&mut ptx, "%a4", 320);
    unpack_one(&mut ptx, "%a5", 480);
    unpack_one(&mut ptx, "%a6", 328);
    unpack_one(&mut ptx, "%a7", 488);

    ptx.push_str(
        "    ld.shared.b32 %b0, [%smX_frag+0];\n\
             ld.shared.b32 %b1, [%smX_frag+16];\n\
             ld.shared.b32 %b2, [%smX_frag+288];\n\
             ld.shared.b32 %b3, [%smX_frag+304];\n\
             mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c00_0,%c00_1,%c00_2,%c00_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c00_0,%c00_1,%c00_2,%c00_3};\n\
             mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c01_0,%c01_1,%c01_2,%c01_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%c01_0,%c01_1,%c01_2,%c01_3};\n\
             mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c10_0,%c10_1,%c10_2,%c10_3}, {%a4,%a5,%a6,%a7}, {%b0,%b1}, {%c10_0,%c10_1,%c10_2,%c10_3};\n\
             mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c11_0,%c11_1,%c11_2,%c11_3}, {%a4,%a5,%a6,%a7}, {%b2,%b3}, {%c11_0,%c11_1,%c11_2,%c11_3};\n\
             bar.sync 0;\n\
             add.u32 %kt8, %kt8, 4;\n\
             bra L_KT;\n\n\
         L_DONE:\n",
    );

    let quads = [
        (0u32, 0u32, ["%c00_0", "%c00_1", "%c00_2", "%c00_3"]),
        (0u32, 8u32, ["%c01_0", "%c01_1", "%c01_2", "%c01_3"]),
        (16u32, 0u32, ["%c10_0", "%c10_1", "%c10_2", "%c10_3"]),
        (16u32, 8u32, ["%c11_0", "%c11_1", "%c11_2", "%c11_3"]),
    ];
    let mut lbl = 0u32;
    for (m_off, n_off, regs) in quads {
        let entries = [
            (m_off, n_off, regs[0], 0u32),
            (m_off, n_off, regs[1], 1u32),
            (m_off + 8, n_off, regs[2], 0u32),
            (m_off + 8, n_off, regs[3], 1u32),
        ];
        for (ro, no, reg, col_add) in entries {
            lbl += 1;
            ptx.push_str(&format!(
                "    add.u32 %out_r, %bm, %wm0;\n\
                     add.u32 %out_r, %out_r, %gid;\n\
                     add.u32 %out_r, %out_r, {ro};\n\
                     shl.b32 %out_c, %tg, 1;\n\
                     add.u32 %out_c, %out_c, %bn;\n\
                     add.u32 %out_c, %out_c, %wn0;\n\
                     add.u32 %out_c, %out_c, {};\n\
                     setp.lt.u32 %p_r, %out_r, %m;\n\
                     setp.lt.u32 %p_c, %out_c, %n;\n\
                     and.pred %p_ok, %p_r, %p_c;\n\
                     @!%p_ok bra L_ST4_{lbl};\n\
                     cvt.s64.s32 %sum64, {reg};\n\
                     mul.wide.u32 %g_off, %out_r, %n;\n\
                     cvt.u64.u32 %tmp64, %out_c;\n\
                     add.u64 %g_off, %g_off, %tmp64;\n\
                     shl.b64 %g_off, %g_off, 3;\n\
                     add.u64 %g_addr, %pout, %g_off;\n\
                     st.global.s64 [%g_addr], %sum64;\n\
                 L_ST4_{lbl}:\n",
                no + col_add
            ));
        }
    }
    ptx.push_str("    ret;\n}\n");
    ptx
}

/// Compile **General `.nma` Epilogue-Fused Tensor Core GEMM** (`128x64x64` double-buffered `cp.async`
/// + `mma.sync.aligned.m16n8k32` + arbitrary `.nma` `f32` activation/post-op `Graph` in registers!).
///
/// Converts each `s32` Tensor Core accumulator directly in registers via `acc * scale + bias[row]`,
/// evaluates ANY `.nma` `f32` DAG (`ReLU`, `HardSwish`, `Clamp`, `Fma`, `Sqrt`, `Abs`, etc.)
/// with ZERO extra VRAM passes, and writes `f32` directly to `p_out_f32`!
pub fn compile_gemm_i8_fused_epilogue_ptx(
    epilogue: &Graph,
    sm_target: &str,
) -> Result<String, String> {
    let g = epilogue.compact();
    if g.outputs.is_empty() {
        return Err("epilogue graph has no output".into());
    }
    for op in &g.nodes {
        match op {
            Op::Arg(0..=2)
            | Op::FConst(_)
            | Op::FAdd(_, _)
            | Op::FSub(_, _)
            | Op::FMul(_, _)
            | Op::FDiv(_, _)
            | Op::FFma(_, _, _)
            | Op::FNeg(_)
            | Op::FAbs(_)
            | Op::FSqrt(_)
            | Op::FMin(_, _)
            | Op::FMax(_, _) => {}
            other => {
                return Err(format!(
                    "unsupported op {other:?} in Tensor Core .nma epilogue graph"
                ));
            }
        }
    }

    let base = compile_gemm_i8_tc_v2_ptx(sm_target);
    let split_marker = "L_DONE:\n";
    let body_idx = base
        .find(split_marker)
        .ok_or("internal error: missing L_DONE marker in TC-V2 PTX")?;
    let mut header_and_loop = base[..body_idx].to_string();

    header_and_loop = header_and_loop.replace(
        ".visible .entry noema_gpu_gemm_i8_tc_v2(\n\
             .param .u64 p_w,\n\
             .param .u64 p_x,\n\
             .param .u64 p_out,\n\
             .param .u32 p_m,\n\
             .param .u32 p_n,\n\
             .param .u32 p_k4,\n\
             .param .u32 p_fuse_relu\n\
         )",
        ".visible .entry noema_gpu_gemm_i8_tc_epilogue(\n\
             .param .u64 p_w,\n\
             .param .u64 p_x,\n\
             .param .u64 p_bias,\n\
             .param .u64 p_out,\n\
             .param .u32 p_m,\n\
             .param .u32 p_n,\n\
             .param .u32 p_k4,\n\
             .param .f32 p_scale,\n\
             .param .f32 p_p0,\n\
             .param .f32 p_p1\n\
         )",
    );

    let n_nodes = g.nodes.len().max(1);
    header_and_loop = header_and_loop.replace(
        ".reg .s64 %sum64;\n",
        &format!(
            ".reg .u64 %pbias;\n\
             .reg .f32 %f_scale, %f_p0, %f_p1, %f_bias, %ef<{n_nodes}>;\n\
             .reg .pred %p_has_bias;\n"
        ),
    );
    header_and_loop = header_and_loop.replace(
        "ld.param.u32 %fuse_relu, [p_fuse_relu];\n",
        "ld.param.u64 %pbias, [p_bias];\n\
             ld.param.f32 %f_scale, [p_scale];\n\
             ld.param.f32 %f_p0, [p_p0];\n\
             ld.param.f32 %f_p1, [p_p1];\n",
    );

    let mut ptx = header_and_loop;
    ptx.push_str(
        "L_DONE:\n\
         setp.ne.u64 %p_has_bias, %pbias, 0;\n",
    );

    let quads = [
        (0u32, 0u32, ["%c00_0", "%c00_1", "%c00_2", "%c00_3"]),
        (0u32, 8u32, ["%c01_0", "%c01_1", "%c01_2", "%c01_3"]),
        (0u32, 16u32, ["%c02_0", "%c02_1", "%c02_2", "%c02_3"]),
        (0u32, 24u32, ["%c03_0", "%c03_1", "%c03_2", "%c03_3"]),
        (16u32, 0u32, ["%c10_0", "%c10_1", "%c10_2", "%c10_3"]),
        (16u32, 8u32, ["%c11_0", "%c11_1", "%c11_2", "%c11_3"]),
        (16u32, 16u32, ["%c12_0", "%c12_1", "%c12_2", "%c12_3"]),
        (16u32, 24u32, ["%c13_0", "%c13_1", "%c13_2", "%c13_3"]),
    ];
    let out_node = g.outputs[0] as usize;
    let mut lbl = 0u32;
    for (m_off, n_off, regs) in quads {
        let entries = [
            (m_off, n_off, regs[0], 0u32),
            (m_off, n_off, regs[1], 1u32),
            (m_off + 8, n_off, regs[2], 0u32),
            (m_off + 8, n_off, regs[3], 1u32),
        ];
        for (ro, no, reg, col_add) in entries {
            lbl += 1;
            ptx.push_str(&format!(
                "    add.u32 %out_r, %bm, %wm0;\n\
                     add.u32 %out_r, %out_r, %gid;\n\
                     add.u32 %out_r, %out_r, {ro};\n\
                     shl.b32 %out_c, %tg, 1;\n\
                     add.u32 %out_c, %out_c, %bn;\n\
                     add.u32 %out_c, %out_c, %wn0;\n\
                     add.u32 %out_c, %out_c, {};\n\
                     setp.lt.u32 %p_r, %out_r, %m;\n\
                     setp.lt.u32 %p_c, %out_c, %n;\n\
                     and.pred %p_ok, %p_r, %p_c;\n\
                     @!%p_ok bra L_EP_{lbl};\n\
                     cvt.rn.f32.s32 %f_bias, {reg};\n\
                     mul.f32 %f_bias, %f_bias, %f_scale;\n\
                     @!%p_has_bias bra L_EP_NB_{lbl};\n\
                     mul.wide.u32 %g_off, %out_r, 4;\n\
                     add.u64 %g_addr, %pbias, %g_off;\n\
                     ld.global.f32 %ef0, [%g_addr];\n\
                     add.f32 %f_bias, %f_bias, %ef0;\n\
                 L_EP_NB_{lbl}:\n",
                no + col_add
            ));
            for (ni, op) in g.nodes.iter().enumerate() {
                match *op {
                    Op::Arg(0) => ptx.push_str(&format!("    mov.f32 %ef{ni}, %f_bias;\n")),
                    Op::Arg(1) => ptx.push_str(&format!("    mov.f32 %ef{ni}, %f_p0;\n")),
                    Op::Arg(2) => ptx.push_str(&format!("    mov.f32 %ef{ni}, %f_p1;\n")),
                    Op::FConst(bits) => ptx.push_str(&format!("    mov.f32 %ef{ni}, 0f{bits:08x};\n")),
                    Op::FAdd(a, b) => ptx.push_str(&format!("    add.f32 %ef{ni}, %ef{a}, %ef{b};\n")),
                    Op::FSub(a, b) => ptx.push_str(&format!("    sub.f32 %ef{ni}, %ef{a}, %ef{b};\n")),
                    Op::FMul(a, b) => ptx.push_str(&format!("    mul.f32 %ef{ni}, %ef{a}, %ef{b};\n")),
                    Op::FDiv(a, b) => ptx.push_str(&format!("    div.rn.f32 %ef{ni}, %ef{a}, %ef{b};\n")),
                    Op::FFma(a, b, c) => ptx.push_str(&format!("    fma.rn.f32 %ef{ni}, %ef{a}, %ef{b}, %ef{c};\n")),
                    Op::FNeg(a) => ptx.push_str(&format!("    neg.f32 %ef{ni}, %ef{a};\n")),
                    Op::FAbs(a) => ptx.push_str(&format!("    abs.f32 %ef{ni}, %ef{a};\n")),
                    Op::FSqrt(a) => ptx.push_str(&format!("    sqrt.rn.f32 %ef{ni}, %ef{a};\n")),
                    Op::FMin(a, b) => ptx.push_str(&format!("    min.f32 %ef{ni}, %ef{a}, %ef{b};\n")),
                    Op::FMax(a, b) => ptx.push_str(&format!("    max.f32 %ef{ni}, %ef{a}, %ef{b};\n")),
                    _ => unreachable!(),
                }
            }
            ptx.push_str(&format!(
                "    mul.wide.u32 %g_off, %out_r, %n;\n\
                     cvt.u64.u32 %tmp64, %out_c;\n\
                     add.u64 %g_off, %g_off, %tmp64;\n\
                     shl.b64 %g_off, %g_off, 2;\n\
                     add.u64 %g_addr, %pout, %g_off;\n\
                     st.global.f32 [%g_addr], %ef{out_node};\n\
                 L_EP_{lbl}:\n"
            ));
        }
    }
    ptx.push_str("    ret;\n}\n");
    Ok(ptx)
}
