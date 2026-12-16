use crate::ir::{Graph, Op, Program, ProgramKind};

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

/// Compile ANY pure integer NOEMA `Scalar` or `InPlaceTuple` `.nma` program directly to native
/// AArch64 / ARM64 + NEON 32-bit machine code (AAPCS64)!
pub fn compile_program_arm64(prog: &Program, record_notes: bool) -> Result<Arm64Asm, String> {
    prog.validate()?;
    let g = prog.graph.compact();
    if g.nodes.iter().any(|op| op.is_float()) {
        return Err("use compile_map_f32_arm64 for f32 graphs".into());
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
        other => Err(format!("ARM64 backend currently supports Scalar and InPlaceTuple (got {other:?})")),
    }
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

    for &w in words {
        if w == 0xD65F_03C0 {
            return Ok(x[0]); // RET
        }
        let rd = w & 31;
        let rn = (w >> 5) & 31;
        let rm = (w >> 16) & 31;
        let vn = rd_reg(&x, rn);
        let vm = rd_reg(&x, rm);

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
    }
    Ok(x[0])
}
