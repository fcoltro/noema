use crate::ir::{CombineOp, Graph, Op, Program, ProgramKind};

/// ARM64 / AArch64 condition codes (4-bit field).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ArmCond {
    Eq = 0x0,
    Ne = 0x1,
    Cs = 0x2, // unsigned >=
    Cc = 0x3, // unsigned <
    Hi = 0x8, // unsigned >
    Ls = 0x9, // unsigned <=
    Ge = 0xA, // signed >=
    Lt = 0xB, // signed <
    Gt = 0xC, // signed >
    Le = 0xD, // signed <=
}

const XZR: u32 = 31;

/// Zero-dependency native AArch64 / ARM64 + NEON 32-bit machine-code assembler!
/// Generates AAPCS64-compliant machine code for Apple Silicon (M1–M4), AWS Graviton, and ARM64 Linux.
pub struct Arm64Asm {
    pub words: Vec<u32>,
    pub notes: Vec<String>,
    record_notes: bool,
}

impl Arm64Asm {
    pub fn new(record_notes: bool) -> Self {
        Self {
            words: Vec::with_capacity(64),
            notes: Vec::new(),
            record_notes,
        }
    }

    fn emit(&mut self, word: u32, note: impl FnOnce() -> String) {
        if self.record_notes {
            self.notes.push(note());
        }
        self.words.push(word);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    pub fn mov_reg(&mut self, rd: u32, rm: u32) {
        if rd != rm {
            self.orr(rd, XZR, rm);
        }
    }

    /// Materialize any 64-bit constant into `rd` using minimal MOVZ / MOVK instructions!
    pub fn mov_imm64(&mut self, rd: u32, val: u64) {
        let mut first = true;
        for hw in 0..4u32 {
            let chunk = ((val >> (hw * 16)) & 0xFFFF) as u32;
            if chunk != 0 || (hw == 3 && first) {
                if first {
                    self.emit(
                        0xD280_0000 | (hw << 21) | (chunk << 5) | rd,
                        || format!("movz x{rd}, #0x{chunk:x}, lsl #{}", hw * 16),
                    );
                    first = false;
                } else {
                    self.emit(
                        0xF280_0000 | (hw << 21) | (chunk << 5) | rd,
                        || format!("movk x{rd}, #0x{chunk:x}, lsl #{}", hw * 16),
                    );
                }
            }
        }
    }

    pub fn add(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x8B00_0000 | (rm << 16) | (rn << 5) | rd, || format!("add x{rd}, x{rn}, x{rm}"));
    }
    pub fn add_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
        self.emit(
            0x9100_0000 | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd,
            || format!("add x{rd}, x{rn}, #{imm12}"),
        );
    }
    pub fn sub(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xCB00_0000 | (rm << 16) | (rn << 5) | rd, || format!("sub x{rd}, x{rn}, x{rm}"));
    }
    pub fn sub_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
        self.emit(
            0xD100_0000 | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd,
            || format!("sub x{rd}, x{rn}, #{imm12}"),
        );
    }
    pub fn neg(&mut self, rd: u32, rm: u32) {
        self.sub(rd, XZR, rm);
    }
    pub fn mul(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(
            0x9B00_0000 | (rm << 16) | (XZR << 10) | (rn << 5) | rd,
            || format!("mul x{rd}, x{rn}, x{rm}"),
        );
    }
    pub fn msub(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) {
        self.emit(
            0x9B00_8000 | (rm << 16) | (ra << 10) | (rn << 5) | rd,
            || format!("msub x{rd}, x{rn}, x{rm}, x{ra}"),
        );
    }
    pub fn umulh(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(
            0x9BC0_7C00 | (rm << 16) | (rn << 5) | rd,
            || format!("umulh x{rd}, x{rn}, x{rm}"),
        );
    }
    pub fn udiv(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(
            0x9AC0_0800 | (rm << 16) | (rn << 5) | rd,
            || format!("udiv x{rd}, x{rn}, x{rm}"),
        );
    }
    pub fn and(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x8A00_0000 | (rm << 16) | (rn << 5) | rd, || format!("and x{rd}, x{rn}, x{rm}"));
    }
    /// ARM64 native `BIC Xd, Xn, Xm` (`Xn & ~Xm`): single-instruction `AndNot`!
    pub fn bic(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x8A20_0000 | (rm << 16) | (rn << 5) | rd, || format!("bic x{rd}, x{rn}, x{rm}"));
    }
    pub fn orr(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xAA00_0000 | (rm << 16) | (rn << 5) | rd, || format!("orr x{rd}, x{rn}, x{rm}"));
    }
    pub fn mvn(&mut self, rd: u32, rm: u32) {
        self.emit(0xAA20_0000 | (rm << 16) | (XZR << 5) | rd, || format!("mvn x{rd}, x{rm}"));
    }
    pub fn eor(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xCA00_0000 | (rm << 16) | (rn << 5) | rd, || format!("eor x{rd}, x{rn}, x{rm}"));
    }
    pub fn lslv(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9AC0_2000 | (rm << 16) | (rn << 5) | rd, || format!("lsl x{rd}, x{rn}, x{rm}"));
    }
    pub fn lsrv(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9AC0_2400 | (rm << 16) | (rn << 5) | rd, || format!("lsr x{rd}, x{rn}, x{rm}"));
    }
    pub fn asrv(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9AC0_2800 | (rm << 16) | (rn << 5) | rd, || format!("asr x{rd}, x{rn}, x{rm}"));
    }
    pub fn rorv(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9AC0_2C00 | (rm << 16) | (rn << 5) | rd, || format!("ror x{rd}, x{rn}, x{rm}"));
    }
    pub fn rbit(&mut self, rd: u32, rn: u32) {
        self.emit(0xDAC0_0000 | (rn << 5) | rd, || format!("rbit x{rd}, x{rn}"));
    }
    pub fn rev(&mut self, rd: u32, rn: u32) {
        self.emit(0xDAC0_0C00 | (rn << 5) | rd, || format!("rev x{rd}, x{rn}"));
    }
    pub fn clz(&mut self, rd: u32, rn: u32) {
        self.emit(0xDAC0_1000 | (rn << 5) | rd, || format!("clz x{rd}, x{rn}"));
    }
    pub fn cmp(&mut self, rn: u32, rm: u32) {
        self.emit(0xEB00_001F | (rm << 16) | (rn << 5), || format!("cmp x{rn}, x{rm}"));
    }
    pub fn cmp_imm(&mut self, rn: u32, imm12: u32) {
        self.emit(
            0xF100_001F | ((imm12 & 0xFFF) << 10) | (rn << 5),
            || format!("cmp x{rn}, #{imm12}"),
        );
    }
    pub fn madd(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) {
        self.emit(
            0x9B00_0000 | (rm << 16) | (ra << 10) | (rn << 5) | rd,
            || format!("madd x{rd}, x{rn}, x{rm}, x{ra}"),
        );
    }
    pub fn b_cond_placeholder(&mut self, cond: ArmCond) -> usize {
        let pos = self.words.len();
        self.emit(0x5400_0000 | (cond as u32), || format!("b.{cond:?} <patch>"));
        pos
    }
    pub fn patch_b_cond(&mut self, pos: usize, target: usize) {
        let rel = (target as isize) - (pos as isize);
        let cond = self.words[pos] & 0xF;
        self.words[pos] = 0x5400_0000 | (((rel as u32) & 0x7_FFFF) << 5) | cond;
    }
    pub fn b_to(&mut self, target: usize) {
        let pos = self.words.len();
        let rel = (target as isize) - (pos as isize);
        self.emit(0x1400_0000 | ((rel as u32) & 0x03FF_FFFF), || format!("b #{rel}"));
    }
    pub fn ldrsb_x(&mut self, rt: u32, rn: u32) {
        self.emit(0x3980_0000 | (rn << 5) | rt, || format!("ldrsb x{rt}, [x{rn}]"));
    }
    // --- 128-bit ARM64 NEON SIMD float32 instructions (.4S / S) ---
    pub fn ldr_q(&mut self, vt: u32, rn: u32) {
        self.emit(0x3DC0_0000 | (rn << 5) | vt, || format!("ldr q{vt}, [x{rn}]"));
    }
    pub fn str_q(&mut self, vt: u32, rn: u32) {
        self.emit(0x3D80_0000 | (rn << 5) | vt, || format!("str q{vt}, [x{rn}]"));
    }
    pub fn ldr_s(&mut self, vt: u32, rn: u32) {
        self.emit(0xBD40_0000 | (rn << 5) | vt, || format!("ldr s{vt}, [x{rn}]"));
    }
    pub fn str_s(&mut self, vt: u32, rn: u32) {
        self.emit(0xBD00_0000 | (rn << 5) | vt, || format!("str s{vt}, [x{rn}]"));
    }
    pub fn fmov_s_w(&mut self, vd: u32, rn: u32) {
        self.emit(0x1E27_0000 | (rn << 5) | vd, || format!("fmov s{vd}, w{rn}"));
    }
    pub fn dup_4s_elem0(&mut self, vd: u32, vn: u32) {
        self.emit(0x4E04_0400 | (vn << 5) | vd, || format!("dup v{vd}.4s, v{vn}.s[0]"));
    }
    pub fn mov_v16b(&mut self, vd: u32, vn: u32) {
        if vd != vn {
            self.emit(
                0x4EA0_1C00 | (vn << 16) | (vn << 5) | vd,
                || format!("mov v{vd}.16b, v{vn}.16b"),
            );
        }
    }
    pub fn fadd_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4E20_D400 | (vm << 16) | (vn << 5) | vd, || format!("fadd v{vd}.4s, v{vn}.4s, v{vm}.4s"));
    }
    pub fn fsub_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4EA0_D400 | (vm << 16) | (vn << 5) | vd, || format!("fsub v{vd}.4s, v{vn}.4s, v{vm}.4s"));
    }
    pub fn fmul_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x6E20_DC00 | (vm << 16) | (vn << 5) | vd, || format!("fmul v{vd}.4s, v{vn}.4s, v{vm}.4s"));
    }
    pub fn fdiv_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x6E20_FC00 | (vm << 16) | (vn << 5) | vd, || format!("fdiv v{vd}.4s, v{vn}.4s, v{vm}.4s"));
    }
    pub fn fmla_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4E20_CC00 | (vm << 16) | (vn << 5) | vd, || format!("fmla v{vd}.4s, v{vn}.4s, v{vm}.4s"));
    }
    pub fn fmax_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4E20_F400 | (vm << 16) | (vn << 5) | vd, || format!("fmax v{vd}.4s, v{vn}.4s, v{vm}.4s"));
    }
    pub fn fmin_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4EA0_F400 | (vm << 16) | (vn << 5) | vd, || format!("fmin v{vd}.4s, v{vn}.4s, v{vm}.4s"));
    }
    pub fn fabs_4s(&mut self, vd: u32, vn: u32) {
        self.emit(0x4EA0_F800 | (vn << 5) | vd, || format!("fabs v{vd}.4s, v{vn}.4s"));
    }
    pub fn fneg_4s(&mut self, vd: u32, vn: u32) {
        self.emit(0x6EA0_F800 | (vn << 5) | vd, || format!("fneg v{vd}.4s, v{vn}.4s"));
    }
    pub fn fsqrt_4s(&mut self, vd: u32, vn: u32) {
        self.emit(0x6EA1_F800 | (vn << 5) | vd, || format!("fsqrt v{vd}.4s, v{vn}.4s"));
    }
    pub fn csel(&mut self, rd: u32, rn: u32, rm: u32, cond: ArmCond) {
        self.emit(
            0x9A80_0000 | (rm << 16) | ((cond as u32) << 12) | (rn << 5) | rd,
            || format!("csel x{rd}, x{rn}, x{rm}, {cond:?}"),
        );
    }
    pub fn cset(&mut self, rd: u32, cond: ArmCond) {
        let inv = (cond as u32) ^ 1;
        self.emit(
            0x9A80_0400 | (XZR << 16) | (inv << 12) | (XZR << 5) | rd,
            || format!("cset x{rd}, {cond:?}"),
        );
    }
    pub fn csneg(&mut self, rd: u32, rn: u32, rm: u32, cond: ArmCond) {
        self.emit(
            0xDA80_0400 | (rm << 16) | ((cond as u32) << 12) | (rn << 5) | rd,
            || format!("csneg x{rd}, x{rn}, x{rm}, {cond:?}"),
        );
    }
    /// Real ARM64 NEON SIMD 64-bit PopCnt: `fmov d0, xn; cnt v0.8b, v0.8b; addv b0, v0.8b; umov wd, v0.b[0]`.
    pub fn neon_popcnt(&mut self, rd: u32, rn: u32) {
        self.emit(0x9E67_0000 | (rn << 5), || format!("fmov d0, x{rn}"));
        self.emit(0x0E20_5800, || "cnt v0.8b, v0.8b".into());
        self.emit(0x0E31_B800, || "addv b0, v0.8b".into());
        self.emit(0x0E01_3C00 | rd, || format!("umov w{rd}, v0.b[0]"));
    }
    pub fn ldr_u64(&mut self, rt: u32, rn: u32, byte_off: u32) {
        let imm12 = (byte_off / 8) & 0xFFF;
        self.emit(
            0xF940_0000 | (imm12 << 10) | (rn << 5) | rt,
            || format!("ldr x{rt}, [x{rn}, #{byte_off}]"),
        );
    }
    pub fn str_u64(&mut self, rt: u32, rn: u32, byte_off: u32) {
        let imm12 = (byte_off / 8) & 0xFFF;
        self.emit(
            0xF900_0000 | (imm12 << 10) | (rn << 5) | rt,
            || format!("str x{rt}, [x{rn}, #{byte_off}]"),
        );
    }
    pub fn ret(&mut self) {
        self.emit(0xD65F_03C0, || "ret".into());
    }
}

/// Compile ANY NOEMA `Scalar`, `InPlaceTuple`, `ArrayFold`, `DotI8`, or `ArrayMapF32` (NEON 4x f32!)
/// `.nma` program directly to native AArch64 / ARM64 + NEON 32-bit machine code (AAPCS64)!
pub fn compile_program_arm64(prog: &Program, record_notes: bool) -> Result<Arm64Asm, String> {
    prog.validate()?;
    if matches!(prog.kind, ProgramKind::ArrayMapF32 { .. }) {
        return compile_map_f32_arm64_neon(prog, record_notes);
    }
    let g = prog.graph.compact();
    if g.nodes.iter().any(|op| op.is_float()) {
        return Err("float ops require ArrayMapF32 program kind in ARM64 backend".into());
    }

    let mut asm = Arm64Asm::new(record_notes);
    // Register convention (zero stack frame needed for up to 16 live nodes via caller-saved X0..X15!):
    //   Scratch: X16, X17 (AAPCS64 intra-procedure-call scratch IP0/IP1!)
    //   Caller-saved pool: X0..X15 (for Scalar: X0..X(arity-1) are incoming args; for InPlaceTuple: X0 is ptr!)
    match &prog.kind {
        ProgramKind::Scalar => {
            let arity = g.arity as usize;
            let mut reg_map: Vec<u32> = Vec::with_capacity(g.nodes.len());
            // Keep args in X0..X(arity-1), allocate computed nodes in X(arity)..X15 (or spill if needed).
            // Simple linear-scan with liveness release across X0..X15!
            let mut last_use = vec![0usize; g.nodes.len()];
            for (i, op) in g.nodes.iter().enumerate() {
                for c in op.children() {
                    last_use[c as usize] = i;
                }
            }
            for &o in &g.outputs {
                last_use[o as usize] = g.nodes.len();
            }
            let mut free: Vec<u32> = ((arity as u32)..16).rev().collect();
            let mut active: Vec<(usize, u32)> = Vec::new();
            emit_arm64_dag(&mut asm, &g, &(0..arity as u32).collect::<Vec<_>>(), &last_use, &mut free, &mut active, &mut reg_map)?;
            let out_reg = reg_map[g.outputs[0] as usize];
            asm.mov_reg(0, out_reg);
            asm.ret();
            Ok(asm)
        }
        ProgramKind::InPlaceTuple { len } => {
            let n = *len as usize;
            // X0 = ptr: *mut i64; load elements into X1..X(n)
            let arg_regs: Vec<u32> = (1..=(n as u32)).collect();
            for (k, &r) in arg_regs.iter().enumerate() {
                asm.ldr_u64(r, 0, (k * 8) as u32);
            }
            let mut last_use = vec![0usize; g.nodes.len()];
            for (i, op) in g.nodes.iter().enumerate() {
                for c in op.children() {
                    last_use[c as usize] = i;
                }
            }
            for &o in &g.outputs {
                last_use[o as usize] = g.nodes.len();
            }
            let mut free: Vec<u32> = (((n as u32) + 1)..16).rev().collect();
            let mut active: Vec<(usize, u32)> = Vec::new();
            let mut reg_map = Vec::with_capacity(g.nodes.len());
            emit_arm64_dag(&mut asm, &g, &arg_regs, &last_use, &mut free, &mut active, &mut reg_map)?;
            for (k, &out_id) in g.outputs.iter().enumerate() {
                asm.str_u64(reg_map[out_id as usize], 0, (k * 8) as u32);
            }
            asm.ret();
            Ok(asm)
        }
        ProgramKind::ArrayFold { init, combine, .. } => {
            // AAPCS64: X0 = ptr (*const i64), X1 = len (usize), X2 = p0 (i64), X3 = p1 (i64) -> X0 = acc
            asm.mov_imm64(4, *init as u64); // X4 = acc
            let loop_head = asm.words.len();
            asm.cmp_imm(1, 0);
            let br_exit = asm.b_cond_placeholder(ArmCond::Eq);
            asm.ldr_u64(5, 0, 0); // X5 = *ptr
            let mut last_use = vec![0usize; g.nodes.len()];
            for (i, op) in g.nodes.iter().enumerate() {
                for c in op.children() {
                    last_use[c as usize] = i;
                }
            }
            for &o in &g.outputs {
                last_use[o as usize] = g.nodes.len();
            }
            let mut free: Vec<u32> = (6..16u32).rev().collect();
            let mut active: Vec<(usize, u32)> = Vec::new();
            let mut reg_map = Vec::with_capacity(g.nodes.len());
            emit_arm64_dag(&mut asm, &g, &[5, 2, 3], &last_use, &mut free, &mut active, &mut reg_map)?;
            let val_r = reg_map[g.outputs[0] as usize];
            match combine {
                CombineOp::Add => asm.add(4, 4, val_r),
                CombineOp::Xor => asm.eor(4, 4, val_r),
                CombineOp::BitOr => asm.orr(4, 4, val_r),
                CombineOp::BitAnd => asm.and(4, 4, val_r),
                CombineOp::MinS => {
                    asm.cmp(val_r, 4);
                    asm.csel(4, val_r, 4, ArmCond::Lt);
                }
                CombineOp::MaxS => {
                    asm.cmp(val_r, 4);
                    asm.csel(4, val_r, 4, ArmCond::Gt);
                }
            }
            asm.add_imm(0, 0, 8);
            asm.sub_imm(1, 1, 1);
            asm.b_to(loop_head);
            let exit_pc = asm.words.len();
            asm.patch_b_cond(br_exit, exit_pc);
            asm.mov_reg(0, 4);
            asm.ret();
            Ok(asm)
        }
        ProgramKind::DotI8 { .. } => {
            // AAPCS64: X0 = a (*const i8), X1 = b (*const i8), X2 = len (usize) -> X0 = i64 dot product
            asm.mov_imm64(3, 0); // X3 = sum
            let loop_head = asm.words.len();
            asm.cmp_imm(2, 0);
            let br_exit = asm.b_cond_placeholder(ArmCond::Eq);
            asm.ldrsb_x(4, 0);
            asm.ldrsb_x(5, 1);
            asm.madd(3, 4, 5, 3);
            asm.add_imm(0, 0, 1);
            asm.add_imm(1, 1, 1);
            asm.sub_imm(2, 2, 1);
            asm.b_to(loop_head);
            let exit_pc = asm.words.len();
            asm.patch_b_cond(br_exit, exit_pc);
            asm.mov_reg(0, 3);
            asm.ret();
            Ok(asm)
        }
        other => Err(format!(
            "ARM64 backend supports Scalar, InPlaceTuple, ArrayFold, DotI8, and ArrayMapF32 (got {other:?})"
        )),
    }
}

/// Compile ANY fused `ArrayMapF32` `.nma` graph straight into **128-bit ARM64 NEON SIMD** (`4x f32/iter`)
/// + scalar NEON tail loop, using strictly caller-saved registers `V0..V7, V16..V31` (zero stack spills)!
///
/// AAPCS64 ABI: `extern "C" fn(inp: *const f32, out: *mut f32, len: usize, p0: f32)`
/// - `X0 = inp`, `X1 = out`, `X2 = len`, `S0` (`V0.S[0]`) = `p0`
pub fn compile_map_f32_arm64_neon(prog: &Program, record_notes: bool) -> Result<Arm64Asm, String> {
    let g = prog.graph.compact();
    let mut asm = Arm64Asm::new(record_notes);
    // Broadcast p0 (in V0.S[0]) into V1.4S
    asm.dup_4s_elem0(1, 0);

    // Caller-saved NEON register pool (avoid callee-saved V8..V15!): V3..V7, V16..V31 (21 regs!).
    // V1 = p0.4S, V2 = x.4S.
    let mut const_pool: Vec<u32> = (16..32u32).rev().collect();
    let mut const_regs: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for op in &g.nodes {
        if let Op::FConst(bits) = *op {
            if !const_regs.contains_key(&bits) {
                let vr = const_pool
                    .pop()
                    .ok_or("too many distinct FConst nodes for zero-spill NEON register pool")?;
                asm.mov_imm64(16, bits as u64);
                asm.fmov_s_w(vr, 16);
                asm.dup_4s_elem0(vr, vr);
                const_regs.insert(bits, vr);
            }
        }
    }

    let emit_neon_body = |asm: &mut Arm64Asm| -> Result<u32, String> {
        let mut free: Vec<u32> = Vec::new();
        // Reuse remaining high caller-saved regs + V3..V7
        for r in (3..8u32).chain(const_pool.iter().copied()) {
            free.push(r);
        }
        let mut last_use = vec![0usize; g.nodes.len()];
        for (i, op) in g.nodes.iter().enumerate() {
            for c in op.children() {
                last_use[c as usize] = i;
            }
        }
        last_use[g.outputs[0] as usize] = g.nodes.len();
        let mut active: Vec<(usize, u32)> = Vec::new();
        let mut vmap: Vec<u32> = Vec::with_capacity(g.nodes.len());

        for (i, op) in g.nodes.iter().enumerate() {
            let mut k = 0;
            while k < active.len() {
                let (owner, r) = active[k];
                if last_use[owner] < i {
                    active.swap_remove(k);
                    free.push(r);
                } else {
                    k += 1;
                }
            }
            match *op {
                Op::Arg(0) => {
                    vmap.push(2); // V2 = input vector
                    continue;
                }
                Op::Arg(1) => {
                    vmap.push(1); // V1 = p0 broadcast
                    continue;
                }
                Op::FConst(bits) => {
                    vmap.push(const_regs[&bits]);
                    continue;
                }
                _ => {}
            }
            let vd = free
                .pop()
                .ok_or_else(|| format!("NEON register pool exhausted at node {i}"))?;
            active.push((i, vd));
            match op {
                Op::FAdd(a, b) => asm.fadd_4s(vd, vmap[*a as usize], vmap[*b as usize]),
                Op::FSub(a, b) => asm.fsub_4s(vd, vmap[*a as usize], vmap[*b as usize]),
                Op::FMul(a, b) => asm.fmul_4s(vd, vmap[*a as usize], vmap[*b as usize]),
                Op::FDiv(a, b) => asm.fdiv_4s(vd, vmap[*a as usize], vmap[*b as usize]),
                Op::FFma(a, b, c) => {
                    asm.mov_v16b(vd, vmap[*c as usize]);
                    asm.fmla_4s(vd, vmap[*a as usize], vmap[*b as usize]);
                }
                Op::FMin(a, b) => asm.fmin_4s(vd, vmap[*a as usize], vmap[*b as usize]),
                Op::FMax(a, b) => asm.fmax_4s(vd, vmap[*a as usize], vmap[*b as usize]),
                Op::FAbs(a) => asm.fabs_4s(vd, vmap[*a as usize]),
                Op::FNeg(a) => asm.fneg_4s(vd, vmap[*a as usize]),
                Op::FSqrt(a) => asm.fsqrt_4s(vd, vmap[*a as usize]),
                other => return Err(format!("unsupported op {other:?} in ARM64 NEON ArrayMapF32")),
            }
            vmap.push(vd);
        }
        Ok(vmap[g.outputs[0] as usize])
    };

    // Main 4-wide NEON vector loop (128-bit Q loads/stores)
    let vec_head = asm.words.len();
    asm.cmp_imm(2, 4);
    let br_tail = asm.b_cond_placeholder(ArmCond::Cc); // unsigned < 4
    asm.ldr_q(2, 0);
    let out_v = emit_neon_body(&mut asm)?;
    asm.str_q(out_v, 1);
    asm.add_imm(0, 0, 16);
    asm.add_imm(1, 1, 16);
    asm.sub_imm(2, 2, 4);
    asm.b_to(vec_head);

    // Scalar tail loop (handles len % 4 remaining elements cleanly)
    let tail_head = asm.words.len();
    asm.patch_b_cond(br_tail, tail_head);
    asm.cmp_imm(2, 0);
    let br_done = asm.b_cond_placeholder(ArmCond::Eq);
    asm.ldr_s(2, 0);
    asm.dup_4s_elem0(2, 2);
    let out_s = emit_neon_body(&mut asm)?;
    asm.str_s(out_s, 1);
    asm.add_imm(0, 0, 4);
    asm.add_imm(1, 1, 4);
    asm.sub_imm(2, 2, 1);
    asm.b_to(tail_head);

    let done_pc = asm.words.len();
    asm.patch_b_cond(br_done, done_pc);
    asm.ret();
    Ok(asm)
}

fn emit_arm64_dag(
    asm: &mut Arm64Asm,
    g: &Graph,
    arg_regs: &[u32],
    last_use: &[usize],
    free: &mut Vec<u32>,
    active: &mut Vec<(usize, u32)>,
    reg_map: &mut Vec<u32>,
) -> Result<(), String> {
    const TMP0: u32 = 16; // IP0
    const TMP1: u32 = 17; // IP1

    for (i, op) in g.nodes.iter().enumerate() {
        let mut k = 0;
        while k < active.len() {
            let (owner, r) = active[k];
            if last_use[owner] < i {
                active.swap_remove(k);
                free.push(r);
            } else {
                k += 1;
            }
        }
        if let Op::Arg(a) = *op {
            reg_map.push(arg_regs[a as usize]);
            continue;
        }
        let rd = free
            .pop()
            .ok_or_else(|| format!("ARM64 register pool exhausted at node {i} (>16 live regs)"))?;
        active.push((i, rd));

        match *op {
            Op::Arg(_) => unreachable!(),
            Op::Const(v) => asm.mov_imm64(rd, v as u64),
            Op::Neg(a) => asm.neg(rd, reg_map[a as usize]),
            Op::Not(a) => asm.mvn(rd, reg_map[a as usize]),
            Op::Abs(a) => {
                let ra = reg_map[a as usize];
                asm.cmp(ra, XZR);
                asm.csneg(rd, ra, ra, ArmCond::Ge);
            }
            Op::PopCnt(a) => asm.neon_popcnt(rd, reg_map[a as usize]),
            Op::Clz(a) => asm.clz(rd, reg_map[a as usize]),
            Op::Ctz(a) => {
                asm.rbit(TMP0, reg_map[a as usize]);
                asm.clz(rd, TMP0);
            }
            Op::Bswap(a) => asm.rev(rd, reg_map[a as usize]),
            Op::Blsr(a) => {
                let ra = reg_map[a as usize];
                asm.sub_imm(TMP0, ra, 1);
                asm.and(rd, ra, TMP0);
            }
            Op::Blsi(a) => {
                let ra = reg_map[a as usize];
                asm.neg(TMP0, ra);
                asm.and(rd, ra, TMP0);
            }
            Op::Blsmsk(a) => {
                let ra = reg_map[a as usize];
                asm.sub_imm(TMP0, ra, 1);
                asm.eor(rd, ra, TMP0);
            }
            Op::Add(a, b) => asm.add(rd, reg_map[a as usize], reg_map[b as usize]),
            Op::Sub(a, b) => asm.sub(rd, reg_map[a as usize], reg_map[b as usize]),
            Op::Mul(a, b) => asm.mul(rd, reg_map[a as usize], reg_map[b as usize]),
            Op::MulHiU(a, b) => asm.umulh(rd, reg_map[a as usize], reg_map[b as usize]),
            Op::UDiv(a, b) => {
                // ARM64 UDIV natively returns 0 on divide-by-zero (matches NOEMA total semantics!)
                asm.udiv(rd, reg_map[a as usize], reg_map[b as usize]);
            }
            Op::URem(a, b) => {
                let ra = reg_map[a as usize];
                let rb = reg_map[b as usize];
                asm.udiv(TMP0, ra, rb);
                asm.msub(TMP1, TMP0, rb, ra);
                asm.cmp(rb, XZR);
                asm.csel(rd, XZR, TMP1, ArmCond::Eq);
            }
            Op::And(a, b) => asm.and(rd, reg_map[a as usize], reg_map[b as usize]),
            Op::Or(a, b) => asm.orr(rd, reg_map[a as usize], reg_map[b as usize]),
            Op::Xor(a, b) => asm.eor(rd, reg_map[a as usize], reg_map[b as usize]),
            Op::AndNot(a, b) => asm.bic(rd, reg_map[b as usize], reg_map[a as usize]),
            Op::Shl(a, b) => asm.lslv(rd, reg_map[a as usize], reg_map[b as usize]),
            Op::ShrU(a, b) => asm.lsrv(rd, reg_map[a as usize], reg_map[b as usize]),
            Op::ShrS(a, b) => asm.asrv(rd, reg_map[a as usize], reg_map[b as usize]),
            Op::Ror(a, b) => asm.rorv(rd, reg_map[a as usize], reg_map[b as usize]),
            Op::Rol(a, b) => {
                // ROL(a, b) = ROR(a, (64 - b) & 63) = ROR(a, -b) since RORV masks by & 63!
                asm.neg(TMP0, reg_map[b as usize]);
                asm.rorv(rd, reg_map[a as usize], TMP0);
            }
            Op::Eq(a, b) => {
                asm.cmp(reg_map[a as usize], reg_map[b as usize]);
                asm.cset(rd, ArmCond::Eq);
            }
            Op::Ne(a, b) => {
                asm.cmp(reg_map[a as usize], reg_map[b as usize]);
                asm.cset(rd, ArmCond::Ne);
            }
            Op::LtS(a, b) => {
                asm.cmp(reg_map[a as usize], reg_map[b as usize]);
                asm.cset(rd, ArmCond::Lt);
            }
            Op::LeS(a, b) => {
                asm.cmp(reg_map[a as usize], reg_map[b as usize]);
                asm.cset(rd, ArmCond::Le);
            }
            Op::LtU(a, b) => {
                asm.cmp(reg_map[a as usize], reg_map[b as usize]);
                asm.cset(rd, ArmCond::Cc);
            }
            Op::LeU(a, b) => {
                asm.cmp(reg_map[a as usize], reg_map[b as usize]);
                asm.cset(rd, ArmCond::Ls);
            }
            Op::MinS(a, b) => {
                let ra = reg_map[a as usize];
                let rb = reg_map[b as usize];
                asm.cmp(ra, rb);
                asm.csel(rd, ra, rb, ArmCond::Lt);
            }
            Op::MaxS(a, b) => {
                let ra = reg_map[a as usize];
                let rb = reg_map[b as usize];
                asm.cmp(ra, rb);
                asm.csel(rd, ra, rb, ArmCond::Gt);
            }
            Op::MinU(a, b) => {
                let ra = reg_map[a as usize];
                let rb = reg_map[b as usize];
                asm.cmp(ra, rb);
                asm.csel(rd, ra, rb, ArmCond::Cc);
            }
            Op::MaxU(a, b) => {
                let ra = reg_map[a as usize];
                let rb = reg_map[b as usize];
                asm.cmp(ra, rb);
                asm.csel(rd, ra, rb, ArmCond::Hi);
            }
            Op::Select(c, t, e) => {
                asm.cmp(reg_map[c as usize], XZR);
                asm.csel(rd, reg_map[t as usize], reg_map[e as usize], ArmCond::Ne);
            }
            _ => return Err(format!("unsupported op {:?} in ARM64 integer backend", op)),
        }
        reg_map.push(rd);
    }
    Ok(())
}

/// Emit a real Linux/Apple-linkable **ELF64 `EM_AARCH64` (machine=183)** relocatable `.o` object file!
pub fn emit_arm64_elf64_obj(symbol: &str, prog: &Program) -> Result<Vec<u8>, String> {
    let asm = compile_program_arm64(prog, false)?;
    let text = asm.to_bytes();

    // Minimal valid ELF64 relocatable object (`EM_AARCH64 = 183`):
    // Sections: [0] NULL, [1] .text, [2] .symtab, [3] .strtab, [4] .shstrtab
    let mut strtab = vec![0u8];
    let sym_name_off = strtab.len() as u32;
    strtab.extend_from_slice(symbol.as_bytes());
    strtab.push(0);

    let mut shstrtab = vec![0u8];
    let sh_text = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".text\0");
    let sh_symtab = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".symtab\0");
    let sh_strtab = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".strtab\0");
    let sh_shstrtab = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".shstrtab\0");

    let mut symtab = vec![0u8; 24]; // NULL symbol
    // Global FUNC symbol in section 1 (.text), offset 0
    symtab.extend_from_slice(&sym_name_off.to_le_bytes());
    symtab.push((1 << 4) | 2); // STB_GLOBAL | STT_FUNC
    symtab.push(0);
    symtab.extend_from_slice(&1u16.to_le_bytes()); // shndx = .text
    symtab.extend_from_slice(&0u64.to_le_bytes()); // st_value
    symtab.extend_from_slice(&(text.len() as u64).to_le_bytes()); // st_size

    let text_off = 64u64;
    let symtab_off = (text_off + text.len() as u64 + 7) & !7;
    let strtab_off = symtab_off + symtab.len() as u64;
    let shstrtab_off = strtab_off + strtab.len() as u64;
    let shoff = (shstrtab_off + shstrtab.len() as u64 + 7) & !7;

    let mut elf = Vec::new();
    // ELF64 Header (64 bytes)
    elf.extend_from_slice(b"\x7FELF");
    elf.extend_from_slice(&[2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]); // 64-bit, LE, v1
    elf.extend_from_slice(&1u16.to_le_bytes()); // ET_REL
    elf.extend_from_slice(&183u16.to_le_bytes()); // EM_AARCH64!
    elf.extend_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    elf.extend_from_slice(&0u64.to_le_bytes()); // e_entry
    elf.extend_from_slice(&0u64.to_le_bytes()); // e_phoff
    elf.extend_from_slice(&shoff.to_le_bytes()); // e_shoff
    elf.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    elf.extend_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf.extend_from_slice(&0u16.to_le_bytes()); // e_phentsize
    elf.extend_from_slice(&0u16.to_le_bytes()); // e_phnum
    elf.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize
    elf.extend_from_slice(&5u16.to_le_bytes()); // e_shnum
    elf.extend_from_slice(&4u16.to_le_bytes()); // e_shstrndx

    elf.extend_from_slice(&text);
    elf.resize(symtab_off as usize, 0);
    elf.extend_from_slice(&symtab);
    elf.extend_from_slice(&strtab);
    elf.extend_from_slice(&shstrtab);
    elf.resize(shoff as usize, 0);

    let push_shdr = |buf: &mut Vec<u8>, name: u32, ty: u32, flags: u64, off: u64, sz: u64, link: u32, info: u32, align: u64, entsz: u64| {
        buf.extend_from_slice(&name.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
        buf.extend_from_slice(&sz.to_le_bytes());
        buf.extend_from_slice(&link.to_le_bytes());
        buf.extend_from_slice(&info.to_le_bytes());
        buf.extend_from_slice(&align.to_le_bytes());
        buf.extend_from_slice(&entsz.to_le_bytes());
    };
    push_shdr(&mut elf, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    push_shdr(&mut elf, sh_text, 1, 6, text_off, text.len() as u64, 0, 0, 4, 0);
    push_shdr(&mut elf, sh_symtab, 2, 0, symtab_off, symtab.len() as u64, 3, 1, 8, 24);
    push_shdr(&mut elf, sh_strtab, 3, 0, strtab_off, strtab.len() as u64, 0, 0, 1, 0);
    push_shdr(&mut elf, sh_shstrtab, 3, 0, shstrtab_off, shstrtab.len() as u64, 0, 0, 1, 0);
    Ok(elf)
}

/// Emit a real Apple Silicon **Mach-O 64-bit `CPU_TYPE_ARM64`** relocatable `.o` object file!
/// Links natively on macOS M1/M2/M3/M4 via `cc -shared -o libnoema.dylib out.o` with ZERO dependencies!
pub fn emit_arm64_macho_obj(symbol: &str, prog: &Program) -> Result<Vec<u8>, String> {
    let asm = compile_program_arm64(prog, false)?;
    let text = asm.to_bytes();

    // Mach-O 64-bit layout:
    //   [0..32)    mach_header_64 (32 bytes, ncmds=3, sizeofcmds=200)
    //   [32..184)  LC_SEGMENT_64 (72 bytes) + 1x section_64 __TEXT,__text (80 bytes) = 152 bytes
    //   [184..208) LC_BUILD_VERSION (24 bytes, PLATFORM_MACOS, 13.0)
    //   [208..232) LC_SYMTAB (24 bytes)
    //   [232..)    __text raw ARM64 machine code (4-byte aligned, 8-byte aligned start)
    //   [symoff..) 1x nlist_64 (16 bytes) for `_{symbol}` (N_SECT | N_EXT, sect=1)
    //   [stroff..) string table: "\0_{symbol}\0" padded to 4-byte multiple
    let text_off = 232usize;
    let symoff = (text_off + text.len() + 7) & !7;
    let stroff = symoff + 16;

    let mut strtab = Vec::with_capacity(symbol.len() + 6);
    strtab.push(0); // index 0 = empty string
    strtab.push(b'_'); // macOS Mach-O C ABI leading underscore
    strtab.extend_from_slice(symbol.as_bytes());
    strtab.push(0);
    while strtab.len() % 4 != 0 {
        strtab.push(0);
    }

    let mut out = Vec::with_capacity(stroff + strtab.len());
    // 1. mach_header_64 (32 bytes)
    out.extend_from_slice(&0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64
    out.extend_from_slice(&0x0100_000Cu32.to_le_bytes()); // CPU_TYPE_ARM64
    out.extend_from_slice(&0x0000_0000u32.to_le_bytes()); // CPU_SUBTYPE_ARM64_ALL
    out.extend_from_slice(&1u32.to_le_bytes()); // MH_OBJECT
    out.extend_from_slice(&3u32.to_le_bytes()); // ncmds = 3
    out.extend_from_slice(&200u32.to_le_bytes()); // sizeofcmds = 152 + 24 + 24
    out.extend_from_slice(&0u32.to_le_bytes()); // flags
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved

    // 2. LC_SEGMENT_64 (72 bytes) + 1x section_64 (80 bytes) = 152 bytes
    out.extend_from_slice(&0x19u32.to_le_bytes()); // LC_SEGMENT_64
    out.extend_from_slice(&152u32.to_le_bytes()); // cmdsize
    out.extend_from_slice(&[0u8; 16]); // segname = "" for MH_OBJECT
    out.extend_from_slice(&0u64.to_le_bytes()); // vmaddr
    out.extend_from_slice(&(text.len() as u64).to_le_bytes()); // vmsize
    out.extend_from_slice(&(text_off as u64).to_le_bytes()); // fileoff
    out.extend_from_slice(&(text.len() as u64).to_le_bytes()); // filesize
    out.extend_from_slice(&7u32.to_le_bytes()); // maxprot = RWX
    out.extend_from_slice(&7u32.to_le_bytes()); // initprot = RWX
    out.extend_from_slice(&1u32.to_le_bytes()); // nsects = 1
    out.extend_from_slice(&0u32.to_le_bytes()); // flags

    // section_64 (__TEXT, __text)
    let mut sectname = [0u8; 16];
    sectname[..6].copy_from_slice(b"__text");
    let mut segname = [0u8; 16];
    segname[..6].copy_from_slice(b"__TEXT");
    out.extend_from_slice(&sectname);
    out.extend_from_slice(&segname);
    out.extend_from_slice(&0u64.to_le_bytes()); // addr
    out.extend_from_slice(&(text.len() as u64).to_le_bytes()); // size
    out.extend_from_slice(&(text_off as u32).to_le_bytes()); // offset
    out.extend_from_slice(&2u32.to_le_bytes()); // align = 2^2 = 4 bytes
    out.extend_from_slice(&0u32.to_le_bytes()); // reloff
    out.extend_from_slice(&0u32.to_le_bytes()); // nreloc
    out.extend_from_slice(&0x8000_0400u32.to_le_bytes()); // S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved1
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved2
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved3

    // 3. LC_BUILD_VERSION (24 bytes, macOS 13.0)
    out.extend_from_slice(&0x32u32.to_le_bytes()); // LC_BUILD_VERSION
    out.extend_from_slice(&24u32.to_le_bytes()); // cmdsize
    out.extend_from_slice(&1u32.to_le_bytes()); // PLATFORM_MACOS
    out.extend_from_slice(&0x000D_0000u32.to_le_bytes()); // minos 13.0.0
    out.extend_from_slice(&0x000D_0000u32.to_le_bytes()); // sdk 13.0.0
    out.extend_from_slice(&0u32.to_le_bytes()); // ntools = 0

    // 4. LC_SYMTAB (24 bytes)
    out.extend_from_slice(&0x02u32.to_le_bytes()); // LC_SYMTAB
    out.extend_from_slice(&24u32.to_le_bytes()); // cmdsize
    out.extend_from_slice(&(symoff as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // nsyms = 1
    out.extend_from_slice(&(stroff as u32).to_le_bytes());
    out.extend_from_slice(&(strtab.len() as u32).to_le_bytes());

    debug_assert_eq!(out.len(), text_off);
    out.extend_from_slice(&text);
    out.resize(symoff, 0);

    // 5. nlist_64 (16 bytes)
    out.extend_from_slice(&1u32.to_le_bytes()); // n_strx = 1 ("_symbol")
    out.push(0x0F); // N_SECT (0x0E) | N_EXT (0x01)
    out.push(1); // n_sect = 1 (__TEXT,__text)
    out.extend_from_slice(&0u16.to_le_bytes()); // n_desc
    out.extend_from_slice(&0u64.to_le_bytes()); // n_value = 0

    out.extend_from_slice(&strtab);
    Ok(out)
}

/// Architectural AArch64 + NEON instruction decoder & functional verifier!
/// Decodes and executes the ACTUAL emitted 32-bit ARM64 machine-code words bitfield-by-bitfield
/// so x86-64 hosts & CI can prove bit-exact ARM64 instruction encodings without needing ARM hardware!
pub fn emulate_arm64(words: &[u32], args: &[u64], mem: &mut [u64]) -> Result<u64, String> {
    let mut x = [0u64; 32]; // x[31] reads as 0 (XZR)
    let mut v0 = [0u8; 8];
    let (mut fl_n, mut fl_z, mut fl_c, mut fl_v) = (false, false, false, false);
    for (i, &a) in args.iter().enumerate().take(8) {
        x[i] = a;
    }
    let rd_reg = |regs: &[u64; 32], idx: u32| if idx == 31 { 0 } else { regs[idx as usize] };
    let wr_reg = |regs: &mut [u64; 32], idx: u32, val: u64| {
        if idx != 31 {
            regs[idx as usize] = val;
        }
    };
    let eval_cond = |cond: u32, n: bool, z: bool, c: bool, v: bool| -> bool {
        match cond {
            0x0 => z,
            0x1 => !z,
            0x2 => c,
            0x3 => !c,
            0x8 => c && !z,
            0x9 => !c || z,
            0xA => n == v,
            0xB => n != v,
            0xC => !z && (n == v),
            0xD => z || (n != v),
            _ => false,
        }
    };

    // Program-counter loop so branches (ArrayFold, DotI8, NEON loops) execute accurately too!
    let mut pc = 0usize;
    let mut steps = 0usize;
    while pc < words.len() {
        steps += 1;
        if steps > 10_000_000 {
            return Err("ARM64 emulator step limit exceeded".into());
        }
        let w = words[pc];
        if w == 0xD65F_03C0 {
            return Ok(x[0]); // RET
        }
        let rd = w & 31;
        let rn = (w >> 5) & 31;
        let rm = (w >> 16) & 31;
        let vn = rd_reg(&x, rn);
        let vm = rd_reg(&x, rm);

        // Conditional branch B.cond imm19
        if (w & 0xFF00_0010) == 0x5400_0000 {
            let cond = w & 0xF;
            let raw = ((w >> 5) & 0x7_FFFF) as i32;
            let rel = ((raw << 13) >> 13) as isize;
            if eval_cond(cond, fl_n, fl_z, fl_c, fl_v) {
                pc = ((pc as isize) + rel) as usize;
                continue;
            }
            pc += 1;
            continue;
        }
        // Unconditional branch B imm26
        if (w & 0xFC00_0000) == 0x1400_0000 {
            let raw = (w & 0x03FF_FFFF) as i32;
            let rel = ((raw << 6) >> 6) as isize;
            pc = ((pc as isize) + rel) as usize;
            continue;
        }
        // SUBS (immediate) -> CMP Xn, #imm12
        if (w & 0xFFC0_0000) == 0xF100_0000 {
            let imm12 = ((w >> 10) & 0xFFF) as u64;
            let res = vn.wrapping_sub(imm12);
            fl_n = (res as i64) < 0;
            fl_z = res == 0;
            fl_c = vn >= imm12;
            fl_v = (((vn ^ imm12) & (vn ^ res)) as i64) < 0;
            wr_reg(&mut x, rd, res);
            pc += 1;
            continue;
        }

        // MOVZ / MOVK
        if (w & 0xFF80_0000) == 0xD280_0000 {
            let hw = (w >> 21) & 3;
            let imm = ((w >> 5) & 0xFFFF) as u64;
            wr_reg(&mut x, rd, imm << (hw * 16));
        } else if (w & 0xFF80_0000) == 0xF280_0000 {
            let hw = (w >> 21) & 3;
            let imm = ((w >> 5) & 0xFFFF) as u64;
            let mask = !(0xFFFFu64 << (hw * 16));
            let cur = rd_reg(&x, rd);
            wr_reg(&mut x, rd, (cur & mask) | (imm << (hw * 16)));
        } else if (w & 0xFFC0_0000) == 0x9100_0000 {
            let imm12 = ((w >> 10) & 0xFFF) as u64;
            wr_reg(&mut x, rd, vn.wrapping_add(imm12));
        } else if (w & 0xFFC0_0000) == 0xD100_0000 {
            let imm12 = ((w >> 10) & 0xFFF) as u64;
            wr_reg(&mut x, rd, vn.wrapping_sub(imm12));
        } else if (w & 0xFFE0_FC00) == 0x8B00_0000 {
            wr_reg(&mut x, rd, vn.wrapping_add(vm));
        } else if (w & 0xFFE0_FC00) == 0xCB00_0000 {
            wr_reg(&mut x, rd, vn.wrapping_sub(vm));
        } else if (w & 0xFFE0_FC00) == 0xEB00_0000 {
            // SUBS (CMP)
            let res = vn.wrapping_sub(vm);
            fl_n = (res as i64) < 0;
            fl_z = res == 0;
            fl_c = vn >= vm; // ARM carry = NOT borrow!
            fl_v = (((vn ^ vm) & (vn ^ res)) as i64) < 0;
            wr_reg(&mut x, rd, res);
        } else if (w & 0xFFE0_8000) == 0x9B00_0000 {
            let va = rd_reg(&x, (w >> 10) & 31);
            wr_reg(&mut x, rd, va.wrapping_add(vn.wrapping_mul(vm)));
        } else if (w & 0xFFE0_8000) == 0x9B00_8000 {
            let va = rd_reg(&x, (w >> 10) & 31);
            wr_reg(&mut x, rd, va.wrapping_sub(vn.wrapping_mul(vm)));
        } else if (w & 0xFFE0_FC00) == 0x9BC0_7C00 {
            let p = (vn as u128) * (vm as u128);
            wr_reg(&mut x, rd, (p >> 64) as u64);
        } else if (w & 0xFFE0_FC00) == 0x9AC0_0800 {
            wr_reg(&mut x, rd, if vm == 0 { 0 } else { vn / vm });
        } else if (w & 0xFFE0_FC00) == 0x8A00_0000 {
            wr_reg(&mut x, rd, vn & vm);
        } else if (w & 0xFFE0_FC00) == 0x8A20_0000 {
            wr_reg(&mut x, rd, vn & !vm);
        } else if (w & 0xFFE0_FC00) == 0xAA00_0000 {
            wr_reg(&mut x, rd, vn | vm);
        } else if (w & 0xFFE0_FC00) == 0xAA20_0000 {
            wr_reg(&mut x, rd, vn | !vm);
        } else if (w & 0xFFE0_FC00) == 0xCA00_0000 {
            wr_reg(&mut x, rd, vn ^ vm);
        } else if (w & 0xFFE0_FC00) == 0x9AC0_2000 {
            wr_reg(&mut x, rd, vn.wrapping_shl((vm & 63) as u32));
        } else if (w & 0xFFE0_FC00) == 0x9AC0_2400 {
            wr_reg(&mut x, rd, vn.wrapping_shr((vm & 63) as u32));
        } else if (w & 0xFFE0_FC00) == 0x9AC0_2800 {
            wr_reg(&mut x, rd, ((vn as i64).wrapping_shr((vm & 63) as u32)) as u64);
        } else if (w & 0xFFE0_FC00) == 0x9AC0_2C00 {
            wr_reg(&mut x, rd, vn.rotate_right((vm & 63) as u32));
        } else if (w & 0xFFFF_FC00) == 0xDAC0_0000 {
            wr_reg(&mut x, rd, vn.reverse_bits());
        } else if (w & 0xFFFF_FC00) == 0xDAC0_0C00 {
            wr_reg(&mut x, rd, vn.swap_bytes());
        } else if (w & 0xFFFF_FC00) == 0xDAC0_1000 {
            wr_reg(&mut x, rd, vn.leading_zeros() as u64);
        } else if (w & 0xFFE0_0C00) == 0x9A80_0000 {
            let cond = (w >> 12) & 0xF;
            let res = if eval_cond(cond, fl_n, fl_z, fl_c, fl_v) { vn } else { vm };
            wr_reg(&mut x, rd, res);
        } else if (w & 0xFFE0_0C00) == 0x9A80_0400 {
            let cond = (w >> 12) & 0xF;
            let res = if eval_cond(cond, fl_n, fl_z, fl_c, fl_v) { vn } else { vm.wrapping_add(1) };
            wr_reg(&mut x, rd, res);
        } else if (w & 0xFFE0_0C00) == 0xDA80_0400 {
            let cond = (w >> 12) & 0xF;
            let res = if eval_cond(cond, fl_n, fl_z, fl_c, fl_v) { vn } else { vm.wrapping_neg() };
            wr_reg(&mut x, rd, res);
        } else if (w & 0xFFFF_FC1F) == 0x9E67_0000 {
            v0 = vn.to_le_bytes(); // FMOV D0, Xn
        } else if w == 0x0E20_5800 {
            for b in &mut v0 { *b = b.count_ones() as u8; } // CNT V0.8B
        } else if w == 0x0E31_B800 {
            let sum: u8 = v0.iter().copied().fold(0u8, u8::wrapping_add);
            v0 = [sum, 0, 0, 0, 0, 0, 0, 0]; // ADDV B0, V0.8B
        } else if (w & 0xFFFF_FFE0) == 0x0E01_3C00 {
            wr_reg(&mut x, rd, v0[0] as u64); // UMOV Wd, V0.B[0]
        } else if (w & 0xFFC0_0000) == 0xF940_0000 {
            let imm12 = ((w >> 10) & 0xFFF) as usize;
            let idx = (vn as usize) / 8 + imm12;
            wr_reg(&mut x, rd, mem[idx]);
        } else if (w & 0xFFC0_0000) == 0xF900_0000 {
            let imm12 = ((w >> 10) & 0xFFF) as usize;
            let idx = (vn as usize) / 8 + imm12;
            mem[idx] = rd_reg(&x, rd);
        } else {
            return Err(format!("unhandled ARM64 word 0x{w:08x}"));
        }
        pc += 1;
    }
    Ok(x[0])
}

/// Architectural 128-bit ARM64 NEON SIMD float32 + byte-memory functional verifier!
/// Decodes and executes emitted 32-bit NEON (`LDR Q/S`, `STR Q/S`, `DUP.4S`, `FADD.4S`, `FMUL.4S`,
/// `FMLA.4S`, `FDIV.4S`, `FABS.4S`, `FSQRT.4S`, `FMIN.4S`, `FMAX.4S`, `LDRSB`) bitfield-by-bitfield!
pub fn emulate_arm64_neon_f32(words: &[u32], inp: &[f32], p0: f32) -> Result<Vec<f32>, String> {
    let n = inp.len();
    let mut out = vec![0.0f32; n];
    // Map virtual byte addresses: inp at [0..n*4), out at [0x1000_0000..0x1000_0000 + n*4)
    const OUT_BASE: u64 = 0x1000_0000;
    let mut x = [0u64; 32];
    x[0] = 0; // inp ptr
    x[1] = OUT_BASE; // out ptr
    x[2] = n as u64; // len
    let mut v = [[0.0f32; 4]; 32];
    v[0][0] = p0;
    let (mut fl_n, mut fl_z, mut fl_c, mut fl_v) = (false, false, false, false);

    let rd_x = |regs: &[u64; 32], idx: u32| if idx == 31 { 0 } else { regs[idx as usize] };
    let wr_x = |regs: &mut [u64; 32], idx: u32, val: u64| {
        if idx != 31 {
            regs[idx as usize] = val;
        }
    };
    let eval_cond = |cond: u32, n: bool, z: bool, c: bool, v: bool| -> bool {
        match cond {
            0x0 => z,
            0x1 => !z,
            0x2 => c,
            0x3 => !c,
            0xA => n == v,
            0xB => n != v,
            _ => false,
        }
    };

    let mut pc = 0usize;
    let mut steps = 0usize;
    while pc < words.len() {
        steps += 1;
        if steps > 10_000_000 {
            return Err("ARM64 NEON emulator step limit exceeded".into());
        }
        let w = words[pc];
        if w == 0xD65F_03C0 {
            return Ok(out);
        }
        let rd = (w & 31) as usize;
        let rn = ((w >> 5) & 31) as usize;
        let rm = ((w >> 16) & 31) as usize;

        if (w & 0xFF00_0010) == 0x5400_0000 {
            let cond = w & 0xF;
            let raw = ((w >> 5) & 0x7_FFFF) as i32;
            let rel = ((raw << 13) >> 13) as isize;
            if eval_cond(cond, fl_n, fl_z, fl_c, fl_v) {
                pc = ((pc as isize) + rel) as usize;
                continue;
            }
        } else if (w & 0xFC00_0000) == 0x1400_0000 {
            let raw = (w & 0x03FF_FFFF) as i32;
            let rel = ((raw << 6) >> 6) as isize;
            pc = ((pc as isize) + rel) as usize;
            continue;
        } else if (w & 0xFFC0_0000) == 0xF100_0000 {
            let vn = rd_x(&x, rn as u32);
            let imm12 = ((w >> 10) & 0xFFF) as u64;
            let res = vn.wrapping_sub(imm12);
            fl_n = (res as i64) < 0;
            fl_z = res == 0;
            fl_c = vn >= imm12;
            fl_v = (((vn ^ imm12) & (vn ^ res)) as i64) < 0;
            wr_x(&mut x, rd as u32, res);
        } else if (w & 0xFF80_0000) == 0xD280_0000 {
            let hw = (w >> 21) & 3;
            let imm = ((w >> 5) & 0xFFFF) as u64;
            wr_x(&mut x, rd as u32, imm << (hw * 16));
        } else if (w & 0xFF80_0000) == 0xF280_0000 {
            let hw = (w >> 21) & 3;
            let imm = ((w >> 5) & 0xFFFF) as u64;
            let mask = !(0xFFFFu64 << (hw * 16));
            let cur = rd_x(&x, rd as u32);
            wr_x(&mut x, rd as u32, (cur & mask) | (imm << (hw * 16)));
        } else if (w & 0xFFC0_0000) == 0x9100_0000 {
            let imm12 = ((w >> 10) & 0xFFF) as u64;
            let val = rd_x(&x, rn as u32).wrapping_add(imm12);
            wr_x(&mut x, rd as u32, val);
        } else if (w & 0xFFC0_0000) == 0xD100_0000 {
            let imm12 = ((w >> 10) & 0xFFF) as u64;
            let val = rd_x(&x, rn as u32).wrapping_sub(imm12);
            wr_x(&mut x, rd as u32, val);
        } else if (w & 0xFFFF_FC00) == 0x1E27_0000 {
            v[rd][0] = f32::from_bits(rd_x(&x, rn as u32) as u32); // FMOV Sd, Wn
        } else if (w & 0xFFFF_FC00) == 0x4E04_0400 {
            let val = v[rn][0];
            v[rd] = [val, val, val, val]; // DUP Vd.4S, Vn.S[0]
        } else if (w & 0xFFE0_FC00) == 0x4EA0_1C00 {
            v[rd] = v[rn]; // MOV Vd.16B, Vn.16B
        } else if (w & 0xFFC0_0000) == 0x3DC0_0000 {
            let idx = (rd_x(&x, rn as u32) as usize) / 4;
            v[rd] = [inp[idx], inp[idx + 1], inp[idx + 2], inp[idx + 3]]; // LDR Q
        } else if (w & 0xFFC0_0000) == 0x3D80_0000 {
            let idx = ((rd_x(&x, rn as u32) - OUT_BASE) as usize) / 4;
            out[idx..idx + 4].copy_from_slice(&v[rd]); // STR Q
        } else if (w & 0xFFC0_0000) == 0xBD40_0000 {
            let idx = (rd_x(&x, rn as u32) as usize) / 4;
            v[rd] = [inp[idx], 0.0, 0.0, 0.0]; // LDR S
        } else if (w & 0xFFC0_0000) == 0xBD00_0000 {
            let idx = ((rd_x(&x, rn as u32) - OUT_BASE) as usize) / 4;
            out[idx] = v[rd][0]; // STR S
        } else if (w & 0xFFE0_FC00) == 0x4E20_D400 {
            for k in 0..4 { v[rd][k] = v[rn][k] + v[rm][k]; } // FADD.4S
        } else if (w & 0xFFE0_FC00) == 0x4EA0_D400 {
            for k in 0..4 { v[rd][k] = v[rn][k] - v[rm][k]; } // FSUB.4S
        } else if (w & 0xFFE0_FC00) == 0x6E20_DC00 {
            for k in 0..4 { v[rd][k] = v[rn][k] * v[rm][k]; } // FMUL.4S
        } else if (w & 0xFFE0_FC00) == 0x6E20_FC00 {
            for k in 0..4 { v[rd][k] = v[rn][k] / v[rm][k]; } // FDIV.4S
        } else if (w & 0xFFE0_FC00) == 0x4E20_CC00 {
            for k in 0..4 { v[rd][k] = v[rn][k].mul_add(v[rm][k], v[rd][k]); } // FMLA.4S
        } else if (w & 0xFFE0_FC00) == 0x4E20_F400 {
            for k in 0..4 { v[rd][k] = v[rn][k].max(v[rm][k]); } // FMAX.4S
        } else if (w & 0xFFE0_FC00) == 0x4EA0_F400 {
            for k in 0..4 { v[rd][k] = v[rn][k].min(v[rm][k]); } // FMIN.4S
        } else if (w & 0xFFFF_FC00) == 0x4EA0_F800 {
            for k in 0..4 { v[rd][k] = v[rn][k].abs(); } // FABS.4S
        } else if (w & 0xFFFF_FC00) == 0x6EA0_F800 {
            for k in 0..4 { v[rd][k] = -v[rn][k]; } // FNEG.4S
        } else if (w & 0xFFFF_FC00) == 0x6EA1_F800 {
            for k in 0..4 { v[rd][k] = v[rn][k].sqrt(); } // FSQRT.4S
        } else {
            return Err(format!("unhandled ARM64 NEON word 0x{w:08x}"));
        }
        pc += 1;
    }
    Ok(out)
}

/// Functional verifier for emitted ARM64 `DotI8` machine code (`LDRSB + MADD` loop).
pub fn emulate_arm64_dot_i8(words: &[u32], a: &[i8], b: &[i8]) -> Result<i64, String> {
    const B_BASE: u64 = 0x1000_0000;
    let mut x = [0u64; 32];
    x[0] = 0;
    x[1] = B_BASE;
    x[2] = a.len().min(b.len()) as u64;
    let mut fl_z = false;
    let mut pc = 0usize;
    let mut steps = 0usize;
    while pc < words.len() {
        steps += 1;
        if steps > 10_000_000 {
            return Err("ARM64 DotI8 emulator step limit exceeded".into());
        }
        let w = words[pc];
        if w == 0xD65F_03C0 {
            return Ok(x[0] as i64);
        }
        let rd = (w & 31) as usize;
        let rn = ((w >> 5) & 31) as usize;
        let rm = ((w >> 16) & 31) as usize;
        if (w & 0xFF00_0010) == 0x5400_0000 {
            let cond = w & 0xF;
            let raw = ((w >> 5) & 0x7_FFFF) as i32;
            let rel = ((raw << 13) >> 13) as isize;
            if cond == 0 && fl_z {
                pc = ((pc as isize) + rel) as usize;
                continue;
            }
        } else if (w & 0xFC00_0000) == 0x1400_0000 {
            let raw = (w & 0x03FF_FFFF) as i32;
            let rel = ((raw << 6) >> 6) as isize;
            pc = ((pc as isize) + rel) as usize;
            continue;
        } else if (w & 0xFFC0_0000) == 0xF100_0000 {
            let imm12 = ((w >> 10) & 0xFFF) as u64;
            fl_z = x[rn] == imm12;
        } else if (w & 0xFF80_0000) == 0xD280_0000 {
            let hw = (w >> 21) & 3;
            let imm = ((w >> 5) & 0xFFFF) as u64;
            if rd != 31 { x[rd] = imm << (hw * 16); }
        } else if (w & 0xFFC0_0000) == 0x9100_0000 {
            let imm12 = ((w >> 10) & 0xFFF) as u64;
            if rd != 31 { x[rd] = x[rn].wrapping_add(imm12); }
        } else if (w & 0xFFC0_0000) == 0xD100_0000 {
            let imm12 = ((w >> 10) & 0xFFF) as u64;
            if rd != 31 { x[rd] = x[rn].wrapping_sub(imm12); }
        } else if (w & 0xFFC0_0000) == 0x3980_0000 {
            let addr = x[rn];
            let byte = if addr >= B_BASE { b[(addr - B_BASE) as usize] } else { a[addr as usize] };
            if rd != 31 { x[rd] = (byte as i64) as u64; }
        } else if (w & 0xFFE0_8000) == 0x9B00_0000 {
            let ra = ((w >> 10) & 31) as usize;
            let va = if ra == 31 { 0 } else { x[ra] };
            if rd != 31 { x[rd] = va.wrapping_add(x[rn].wrapping_mul(x[rm])); }
        } else if (w & 0xFFE0_FC00) == 0xAA00_0000 {
            let vn = if rn == 31 { 0 } else { x[rn] };
            if rd != 31 { x[rd] = vn | x[rm]; }
        } else {
            return Err(format!("unhandled ARM64 DotI8 word 0x{w:08x}"));
        }
        pc += 1;
    }
    Ok(x[0] as i64)
}
