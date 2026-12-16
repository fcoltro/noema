use std::collections::{HashMap, HashSet};

use crate::ir::{ByteScanKind, CombineOp, Graph, LoopSchedule, NodeId, Op, Program, ProgramKind};
use crate::jit::JitCode;

/// Physical x86-64 64-bit general-purpose registers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg {
    #[inline]
    fn idx(self) -> u8 {
        self as u8
    }
    #[inline]
    fn low3(self) -> u8 {
        (self as u8) & 7
    }
    #[inline]
    fn hi(self) -> u8 {
        ((self as u8) >> 3) & 1
    }
    fn name(self) -> &'static str {
        match self {
            Reg::Rax => "rax",
            Reg::Rcx => "rcx",
            Reg::Rdx => "rdx",
            Reg::Rbx => "rbx",
            Reg::Rsp => "rsp",
            Reg::Rbp => "rbp",
            Reg::Rsi => "rsi",
            Reg::Rdi => "rdi",
            Reg::R8 => "r8",
            Reg::R9 => "r9",
            Reg::R10 => "r10",
            Reg::R11 => "r11",
            Reg::R12 => "r12",
            Reg::R13 => "r13",
            Reg::R14 => "r14",
            Reg::R15 => "r15",
        }
    }
}

/// Physical 256-bit AVX2 SIMD vector registers (`YMM0..YMM15`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Ymm(pub u8);

impl Ymm {
    #[inline]
    fn idx(self) -> u8 {
        self.0
    }
    #[inline]
    fn hi(self) -> u8 {
        (self.0 >> 3) & 1
    }
}

/// x86-64 condition codes for `CMOVcc`, `SETcc`, `Jcc`.
#[derive(Clone, Copy, Debug)]
#[repr(u8)]
pub enum Cond {
    B = 0x2,  // unsigned <
    Ae = 0x3, // unsigned >=
    E = 0x4,  // ==
    Ne = 0x5, // !=
    Be = 0x6, // unsigned <=
    A = 0x7,  // unsigned >
    L = 0xC,  // signed <
    Ge = 0xD, // signed >=
    Le = 0xE, // signed <=
    G = 0xF,  // signed >
}

impl Cond {
    fn suffix(self) -> &'static str {
        match self {
            Cond::B => "b",
            Cond::Ae => "ae",
            Cond::E => "e",
            Cond::Ne => "ne",
            Cond::Be => "be",
            Cond::A => "a",
            Cond::L => "l",
            Cond::Ge => "ge",
            Cond::Le => "le",
            Cond::G => "g",
        }
    }
}

/// Host CPU feature capabilities detected via CPUID.
#[derive(Clone, Copy, Debug)]
pub struct CpuCaps {
    pub bmi1: bool,
    pub bmi2: bool,
    pub avx2: bool,
    pub fma3: bool,
    pub popcnt: bool,
    pub lzcnt: bool,
}

impl CpuCaps {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                bmi1: std::arch::is_x86_feature_detected!("bmi1"),
                bmi2: std::arch::is_x86_feature_detected!("bmi2"),
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma3: std::arch::is_x86_feature_detected!("fma"),
                popcnt: std::arch::is_x86_feature_detected!("popcnt"),
                lzcnt: std::arch::is_x86_feature_detected!("lzcnt"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                bmi1: false,
                bmi2: false,
                avx2: false,
                fma3: false,
                popcnt: false,
                lzcnt: false,
            }
        }
    }
}

/// Low-level x86-64 + BMI1/BMI2 + AVX2 native machine-code assembler.
pub struct Asm {
    pub code: Vec<u8>,
    pub notes: Vec<String>,
    pub record_notes: bool,
}

impl Asm {
    pub fn new(record_notes: bool) -> Self {
        Self {
            code: Vec::with_capacity(256),
            notes: Vec::new(),
            record_notes,
        }
    }

    fn note(&mut self, s: impl FnOnce() -> String) {
        if self.record_notes {
            self.notes.push(s());
        }
    }

    #[inline]
    fn rex(&mut self, w: u8, r: u8, x: u8, b: u8) {
        self.code.push(0x40 | (w << 3) | (r << 2) | (x << 1) | b);
    }

    #[inline]
    fn rex_w_rr(&mut self, reg: Reg, rm: Reg) {
        self.rex(1, reg.hi(), 0, rm.hi());
    }

    #[inline]
    fn modrm_rr(&mut self, reg: u8, rm: u8) {
        self.code.push(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }

    /// Emit ModRM (+ optional SIB and disp) for `[base + disp]`.
    fn emit_mem_disp(&mut self, reg_field: u8, base: Reg, disp: i32) {
        let r = reg_field & 7;
        let b = base.low3();
        let need_sib = b == 4; // RSP or R12
        if disp == 0 && b != 5 {
            self.code.push((0b00 << 6) | (r << 3) | b);
            if need_sib {
                self.code.push(0x24);
            }
        } else if (-128..=127).contains(&disp) {
            self.code.push((0b01 << 6) | (r << 3) | b);
            if need_sib {
                self.code.push(0x24);
            }
            self.code.push(disp as i8 as u8);
        } else {
            self.code.push((0b10 << 6) | (r << 3) | b);
            if need_sib {
                self.code.push(0x24);
            }
            self.code.extend_from_slice(&disp.to_le_bytes());
        }
    }

    pub fn push(&mut self, r: Reg) {
        self.note(|| format!("push {}", r.name()));
        if r.hi() != 0 {
            self.code.push(0x41);
        }
        self.code.push(0x50 + r.low3());
    }

    pub fn pop(&mut self, r: Reg) {
        self.note(|| format!("pop {}", r.name()));
        if r.hi() != 0 {
            self.code.push(0x41);
        }
        self.code.push(0x58 + r.low3());
    }

    pub fn ret(&mut self) {
        self.note(|| "ret".into());
        self.code.push(0xC3);
    }

    pub fn mov_rr(&mut self, dst: Reg, src: Reg) {
        if dst == src {
            return;
        }
        self.note(|| format!("mov {}, {}", dst.name(), src.name()));
        self.rex_w_rr(src, dst);
        self.code.push(0x89);
        self.modrm_rr(src.idx(), dst.idx());
    }

    pub fn mov_ri(&mut self, dst: Reg, imm: i64) {
        if imm == 0 {
            self.note(|| format!("xor {}, {}", dst.name(), dst.name()));
            if dst.hi() != 0 {
                self.rex(0, 1, 0, 1);
            }
            self.code.push(0x31);
            self.modrm_rr(dst.idx(), dst.idx());
        } else if imm > 0 && imm <= u32::MAX as i64 {
            self.note(|| format!("mov {}, {}", dst.name(), imm));
            if dst.hi() != 0 {
                self.code.push(0x41);
            }
            self.code.push(0xB8 + dst.low3());
            self.code.extend_from_slice(&(imm as u32).to_le_bytes());
        } else if imm >= i32::MIN as i64 && imm < 0 {
            self.note(|| format!("mov {}, {}", dst.name(), imm));
            self.rex(1, 0, 0, dst.hi());
            self.code.push(0xC7);
            self.modrm_rr(0, dst.idx());
            self.code.extend_from_slice(&(imm as i32).to_le_bytes());
        } else {
            self.note(|| format!("movabs {}, 0x{:016x}", dst.name(), imm as u64));
            self.rex(1, 0, 0, dst.hi());
            self.code.push(0xB8 + dst.low3());
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn load64(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.note(|| format!("mov {}, [{} + {}]", dst.name(), base.name(), disp));
        self.rex_w_rr(dst, base);
        self.code.push(0x8B);
        self.emit_mem_disp(dst.idx(), base, disp);
    }

    pub fn load_u8_zext(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.note(|| format!("movzx {}, byte [{} + {}]", dst.name(), base.name(), disp));
        self.rex_w_rr(dst, base);
        self.code.push(0x0F);
        self.code.push(0xB6);
        self.emit_mem_disp(dst.idx(), base, disp);
    }

    pub fn load_i8_sext(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.note(|| format!("movsx {}, byte [{} + {}]", dst.name(), base.name(), disp));
        self.rex_w_rr(dst, base);
        self.code.push(0x0F);
        self.code.push(0xBE);
        self.emit_mem_disp(dst.idx(), base, disp);
    }

    pub fn store64(&mut self, base: Reg, disp: i32, src: Reg) {
        self.note(|| format!("mov [{} + {}], {}", base.name(), disp, src.name()));
        self.rex_w_rr(src, base);
        self.code.push(0x89);
        self.emit_mem_disp(src.idx(), base, disp);
    }

    pub fn prefetcht0(&mut self, base: Reg, disp: i32) {
        self.note(|| format!("prefetcht0 [{} + {}]", base.name(), disp));
        if base.hi() != 0 {
            self.code.push(0x41);
        }
        self.code.push(0x0F);
        self.code.push(0x18);
        self.emit_mem_disp(1, base, disp);
    }

    /// 3-operand 1-cycle `lea dst, [base + index*scale + disp]` (scale in {1, 2, 4, 8}).
    pub fn lea_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        debug_assert!(index != Reg::Rsp, "RSP cannot be SIB index");
        let scale_bits = match scale {
            1 => 0u8,
            2 => 1,
            4 => 2,
            8 => 3,
            _ => panic!("invalid LEA scale {}", scale),
        };
        self.note(|| {
            if disp == 0 {
                format!("lea {}, [{} + {}*{}]", dst.name(), base.name(), index.name(), scale)
            } else {
                format!(
                    "lea {}, [{} + {}*{} + {}]",
                    dst.name(),
                    base.name(),
                    index.name(),
                    scale,
                    disp
                )
            }
        });
        self.rex(1, dst.hi(), index.hi(), base.hi());
        self.code.push(0x8D);
        let b = base.low3();
        let sib = (scale_bits << 6) | (index.low3() << 3) | b;
        if disp == 0 && b != 5 {
            self.code.push((0b00 << 6) | (dst.low3() << 3) | 4);
            self.code.push(sib);
        } else if (-128..=127).contains(&disp) {
            self.code.push((0b01 << 6) | (dst.low3() << 3) | 4);
            self.code.push(sib);
            self.code.push(disp as i8 as u8);
        } else {
            self.code.push((0b10 << 6) | (dst.low3() << 3) | 4);
            self.code.push(sib);
            self.code.extend_from_slice(&disp.to_le_bytes());
        }
    }

    pub fn lea_disp(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.note(|| format!("lea {}, [{} + {}]", dst.name(), base.name(), disp));
        self.rex_w_rr(dst, base);
        self.code.push(0x8D);
        self.emit_mem_disp(dst.idx(), base, disp);
    }

    pub fn add_rr(&mut self, dst: Reg, src: Reg) {
        self.note(|| format!("add {}, {}", dst.name(), src.name()));
        self.rex_w_rr(src, dst);
        self.code.push(0x01);
        self.modrm_rr(src.idx(), dst.idx());
    }

    pub fn add_ri(&mut self, dst: Reg, imm: i32) {
        if imm == 0 {
            return;
        }
        self.note(|| format!("add {}, {}", dst.name(), imm));
        self.rex(1, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.modrm_rr(0, dst.idx());
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.modrm_rr(0, dst.idx());
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn sub_rr(&mut self, dst: Reg, src: Reg) {
        self.note(|| format!("sub {}, {}", dst.name(), src.name()));
        self.rex_w_rr(src, dst);
        self.code.push(0x29);
        self.modrm_rr(src.idx(), dst.idx());
    }

    pub fn sub_ri(&mut self, dst: Reg, imm: i32) {
        if imm == 0 {
            return;
        }
        self.note(|| format!("sub {}, {}", dst.name(), imm));
        self.rex(1, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.modrm_rr(5, dst.idx());
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.modrm_rr(5, dst.idx());
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn and_rr(&mut self, dst: Reg, src: Reg) {
        self.note(|| format!("and {}, {}", dst.name(), src.name()));
        self.rex_w_rr(src, dst);
        self.code.push(0x21);
        self.modrm_rr(src.idx(), dst.idx());
    }

    pub fn and_ri(&mut self, dst: Reg, imm: i32) {
        self.note(|| format!("and {}, {}", dst.name(), imm));
        self.rex(1, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.modrm_rr(4, dst.idx());
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.modrm_rr(4, dst.idx());
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn or_rr(&mut self, dst: Reg, src: Reg) {
        self.note(|| format!("or {}, {}", dst.name(), src.name()));
        self.rex_w_rr(src, dst);
        self.code.push(0x09);
        self.modrm_rr(src.idx(), dst.idx());
    }

    pub fn xor_rr(&mut self, dst: Reg, src: Reg) {
        self.note(|| format!("xor {}, {}", dst.name(), src.name()));
        self.rex_w_rr(src, dst);
        self.code.push(0x31);
        self.modrm_rr(src.idx(), dst.idx());
    }

    pub fn neg(&mut self, dst: Reg) {
        self.note(|| format!("neg {}", dst.name()));
        self.rex(1, 0, 0, dst.hi());
        self.code.push(0xF7);
        self.modrm_rr(3, dst.idx());
    }

    pub fn not(&mut self, dst: Reg) {
        self.note(|| format!("not {}", dst.name()));
        self.rex(1, 0, 0, dst.hi());
        self.code.push(0xF7);
        self.modrm_rr(2, dst.idx());
    }

    pub fn imul_rr(&mut self, dst: Reg, src: Reg) {
        self.note(|| format!("imul {}, {}", dst.name(), src.name()));
        self.rex_w_rr(dst, src);
        self.code.push(0x0F);
        self.code.push(0xAF);
        self.modrm_rr(dst.idx(), src.idx());
    }

    pub fn imul_rri(&mut self, dst: Reg, src: Reg, imm: i32) {
        self.note(|| format!("imul {}, {}, {}", dst.name(), src.name(), imm));
        self.rex_w_rr(dst, src);
        if (-128..=127).contains(&imm) {
            self.code.push(0x6B);
            self.modrm_rr(dst.idx(), src.idx());
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x69);
            self.modrm_rr(dst.idx(), src.idx());
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn mul_r(&mut self, src: Reg) {
        self.note(|| format!("mul {}", src.name()));
        self.rex(1, 0, 0, src.hi());
        self.code.push(0xF7);
        self.modrm_rr(4, src.idx());
    }

    pub fn div_r(&mut self, src: Reg) {
        self.note(|| format!("div {}", src.name()));
        self.rex(1, 0, 0, src.hi());
        self.code.push(0xF7);
        self.modrm_rr(6, src.idx());
    }

    pub fn shift_imm(&mut self, ext: u8, name: &str, dst: Reg, imm: u8) {
        let amt = imm & 63;
        if amt == 0 {
            return;
        }
        self.note(|| format!("{} {}, {}", name, dst.name(), amt));
        self.rex(1, 0, 0, dst.hi());
        self.code.push(0xC1);
        self.modrm_rr(ext, dst.idx());
        self.code.push(amt);
    }

    pub fn shift_cl(&mut self, ext: u8, name: &str, dst: Reg) {
        self.note(|| format!("{} {}, cl", name, dst.name()));
        self.rex(1, 0, 0, dst.hi());
        self.code.push(0xD3);
        self.modrm_rr(ext, dst.idx());
    }

    pub fn cmp_rr(&mut self, a: Reg, b: Reg) {
        self.note(|| format!("cmp {}, {}", a.name(), b.name()));
        self.rex_w_rr(b, a);
        self.code.push(0x39);
        self.modrm_rr(b.idx(), a.idx());
    }

    pub fn cmp_ri(&mut self, a: Reg, imm: i32) {
        self.note(|| format!("cmp {}, {}", a.name(), imm));
        self.rex(1, 0, 0, a.hi());
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.modrm_rr(7, a.idx());
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.modrm_rr(7, a.idx());
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn test_rr(&mut self, a: Reg, b: Reg) {
        self.note(|| format!("test {}, {}", a.name(), b.name()));
        self.rex_w_rr(b, a);
        self.code.push(0x85);
        self.modrm_rr(b.idx(), a.idx());
    }

    pub fn cmov(&mut self, cc: Cond, dst: Reg, src: Reg) {
        self.note(|| format!("cmov{} {}, {}", cc.suffix(), dst.name(), src.name()));
        self.rex_w_rr(dst, src);
        self.code.push(0x0F);
        self.code.push(0x40 + (cc as u8));
        self.modrm_rr(dst.idx(), src.idx());
    }

    pub fn setcc_zext(&mut self, cc: Cond, dst: Reg) {
        self.note(|| format!("set{} {1}b; movzx {1}, {1}b", cc.suffix(), dst.name()));
        if dst.idx() >= 4 {
            self.rex(0, 0, 0, dst.hi());
        }
        self.code.push(0x0F);
        self.code.push(0x90 + (cc as u8));
        self.modrm_rr(0, dst.idx());
        self.rex_w_rr(dst, dst);
        self.code.push(0x0F);
        self.code.push(0xB6);
        self.modrm_rr(dst.idx(), dst.idx());
    }

    pub fn bswap(&mut self, dst: Reg) {
        self.note(|| format!("bswap {}", dst.name()));
        self.rex(1, 0, 0, dst.hi());
        self.code.push(0x0F);
        self.code.push(0xC8 + dst.low3());
    }

    pub fn popcnt(&mut self, dst: Reg, src: Reg) {
        self.note(|| format!("popcnt {}, {}", dst.name(), src.name()));
        self.code.push(0xF3);
        self.rex_w_rr(dst, src);
        self.code.push(0x0F);
        self.code.push(0xB8);
        self.modrm_rr(dst.idx(), src.idx());
    }

    pub fn lzcnt(&mut self, dst: Reg, src: Reg) {
        self.note(|| format!("lzcnt {}, {}", dst.name(), src.name()));
        self.code.push(0xF3);
        self.rex_w_rr(dst, src);
        self.code.push(0x0F);
        self.code.push(0xBD);
        self.modrm_rr(dst.idx(), src.idx());
    }

    pub fn tzcnt(&mut self, dst: Reg, src: Reg) {
        self.note(|| format!("tzcnt {}, {}", dst.name(), src.name()));
        self.code.push(0xF3);
        self.rex_w_rr(dst, src);
        self.code.push(0x0F);
        self.code.push(0xBC);
        self.modrm_rr(dst.idx(), src.idx());
    }

    // --- 3-byte VEX helper (BMI1 / BMI2 / AVX2) ---

    fn vex3_l(&mut self, r: u8, x: u8, b: u8, mmmmm: u8, w: u8, vvvv: u8, l: u8, pp: u8) {
        self.code.push(0xC4);
        let b1 = (((!r) & 1) << 7) | (((!x) & 1) << 6) | (((!b) & 1) << 5) | (mmmmm & 0x1F);
        let b2 = ((w & 1) << 7) | (((!vvvv) & 0x0F) << 3) | ((l & 1) << 2) | (pp & 3);
        self.code.push(b1);
        self.code.push(b2);
    }

    fn vex3(&mut self, r: u8, x: u8, b: u8, mmmmm: u8, w: u8, vvvv: u8, pp: u8) {
        self.vex3_l(r, x, b, mmmmm, w, vvvv, 0, pp);
    }

    // --- BMI1 / BMI2 ---

    pub fn andn(&mut self, dst: Reg, src1: Reg, src2: Reg) {
        self.note(|| format!("andn {}, {}, {}", dst.name(), src1.name(), src2.name()));
        self.vex3(dst.hi(), 0, src2.hi(), 0x02, 1, src1.idx(), 0);
        self.code.push(0xF2);
        self.modrm_rr(dst.idx(), src2.idx());
    }

    pub fn blsr(&mut self, dst: Reg, src: Reg) {
        self.note(|| format!("blsr {}, {}", dst.name(), src.name()));
        self.vex3(0, 0, src.hi(), 0x02, 1, dst.idx(), 0);
        self.code.push(0xF3);
        self.modrm_rr(1, src.idx());
    }

    pub fn blsmsk(&mut self, dst: Reg, src: Reg) {
        self.note(|| format!("blsmsk {}, {}", dst.name(), src.name()));
        self.vex3(0, 0, src.hi(), 0x02, 1, dst.idx(), 0);
        self.code.push(0xF3);
        self.modrm_rr(2, src.idx());
    }

    pub fn blsi(&mut self, dst: Reg, src: Reg) {
        self.note(|| format!("blsi {}, {}", dst.name(), src.name()));
        self.vex3(0, 0, src.hi(), 0x02, 1, dst.idx(), 0);
        self.code.push(0xF3);
        self.modrm_rr(3, src.idx());
    }

    pub fn rorx(&mut self, dst: Reg, src: Reg, imm: u8) {
        let amt = imm & 63;
        self.note(|| format!("rorx {}, {}, {}", dst.name(), src.name(), amt));
        self.vex3(dst.hi(), 0, src.hi(), 0x03, 1, 0, 3);
        self.code.push(0xF0);
        self.modrm_rr(dst.idx(), src.idx());
        self.code.push(amt);
    }

    pub fn shlx(&mut self, dst: Reg, src: Reg, amt: Reg) {
        self.note(|| format!("shlx {}, {}, {}", dst.name(), src.name(), amt.name()));
        self.vex3(dst.hi(), 0, src.hi(), 0x02, 1, amt.idx(), 1);
        self.code.push(0xF7);
        self.modrm_rr(dst.idx(), src.idx());
    }

    pub fn shrx(&mut self, dst: Reg, src: Reg, amt: Reg) {
        self.note(|| format!("shrx {}, {}, {}", dst.name(), src.name(), amt.name()));
        self.vex3(dst.hi(), 0, src.hi(), 0x02, 1, amt.idx(), 3);
        self.code.push(0xF7);
        self.modrm_rr(dst.idx(), src.idx());
    }

    pub fn sarx(&mut self, dst: Reg, src: Reg, amt: Reg) {
        self.note(|| format!("sarx {}, {}, {}", dst.name(), src.name(), amt.name()));
        self.vex3(dst.hi(), 0, src.hi(), 0x02, 1, amt.idx(), 2);
        self.code.push(0xF7);
        self.modrm_rr(dst.idx(), src.idx());
    }

    // --- 256-bit AVX2 SIMD (4x64-bit Vector Instructions!) ---

    pub fn vzeroupper(&mut self) {
        self.note(|| "vzeroupper".into());
        self.code.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }

    pub fn vmovdqu_load_xmm(&mut self, dst: Ymm, base: Reg, disp: i32) {
        self.note(|| format!("vmovdqu xmm{}, [{} + {}]", dst.idx(), base.name(), disp));
        self.vex3_l(dst.hi(), 0, base.hi(), 0x01, 0, 0, 0, 2);
        self.code.push(0x6F);
        self.emit_mem_disp(dst.idx(), base, disp);
    }

    pub fn vmovdqu_store_xmm(&mut self, base: Reg, disp: i32, src: Ymm) {
        self.note(|| format!("vmovdqu [{} + {}], xmm{}", base.name(), disp, src.idx()));
        self.vex3_l(src.hi(), 0, base.hi(), 0x01, 0, 0, 0, 2);
        self.code.push(0x7F);
        self.emit_mem_disp(src.idx(), base, disp);
    }

    pub fn vmovdqu_load_ymm(&mut self, dst: Ymm, base: Reg, disp: i32) {
        self.note(|| format!("vmovdqu ymm{}, [{} + {}]", dst.idx(), base.name(), disp));
        self.vex3_l(dst.hi(), 0, base.hi(), 0x01, 0, 0, 1, 2);
        self.code.push(0x6F);
        self.emit_mem_disp(dst.idx(), base, disp);
    }

    pub fn vmovdqu_store_ymm(&mut self, base: Reg, disp: i32, src: Ymm) {
        self.note(|| format!("vmovdqu [{} + {}], ymm{}", base.name(), disp, src.idx()));
        self.vex3_l(src.hi(), 0, base.hi(), 0x01, 0, 0, 1, 2);
        self.code.push(0x7F);
        self.emit_mem_disp(src.idx(), base, disp);
    }

    pub fn vmovdqu_rr(&mut self, dst: Ymm, src: Ymm) {
        if dst == src {
            return;
        }
        self.note(|| format!("vmovdqu ymm{}, ymm{}", dst.idx(), src.idx()));
        self.vex3_l(dst.hi(), 0, src.hi(), 0x01, 0, 0, 1, 2);
        self.code.push(0x6F);
        self.modrm_rr(dst.idx(), src.idx());
    }

    pub fn vmovq_from_gpr(&mut self, dst: Ymm, src: Reg) {
        self.note(|| format!("vmovq xmm{}, {}", dst.idx(), src.name()));
        self.vex3_l(dst.hi(), 0, src.hi(), 0x01, 1, 0, 0, 1);
        self.code.push(0x6E);
        self.modrm_rr(dst.idx(), src.idx());
    }

    pub fn vmovq_to_gpr(&mut self, dst: Reg, src: Ymm) {
        self.note(|| format!("vmovq {}, xmm{}", dst.name(), src.idx()));
        self.vex3_l(src.hi(), 0, dst.hi(), 0x01, 1, 0, 0, 1);
        self.code.push(0x7E);
        self.modrm_rr(src.idx(), dst.idx());
    }

    pub fn vpbroadcastq(&mut self, dst: Ymm, src: Ymm) {
        self.note(|| format!("vpbroadcastq ymm{}, xmm{}", dst.idx(), src.idx()));
        self.vex3_l(dst.hi(), 0, src.hi(), 0x02, 0, 0, 1, 1);
        self.code.push(0x59);
        self.modrm_rr(dst.idx(), src.idx());
    }

    pub fn vpbroadcastb(&mut self, dst: Ymm, src: Ymm) {
        self.note(|| format!("vpbroadcastb ymm{}, xmm{}", dst.idx(), src.idx()));
        self.vex3_l(dst.hi(), 0, src.hi(), 0x02, 0, 0, 1, 1);
        self.code.push(0x78);
        self.modrm_rr(dst.idx(), src.idx());
    }

    pub fn vpcmpeqb(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0x74, "vpcmpeqb", 1, dst, s1, s2);
    }

    pub fn vpmovmskb(&mut self, dst_gpr: Reg, src_ymm: Ymm) {
        self.note(|| format!("vpmovmskb {}, ymm{}", dst_gpr.name(), src_ymm.idx()));
        self.vex3_l(dst_gpr.hi(), 0, src_ymm.hi(), 0x01, 0, 0, 1, 1);
        self.code.push(0xD7);
        self.modrm_rr(dst_gpr.idx(), src_ymm.idx());
    }

    /// Load 16 signed i8 bytes from `[base + disp]` and sign-extend to 16x i16 in `dst`.
    pub fn vpmovsxbw_load(&mut self, dst: Ymm, base: Reg, disp: i32) {
        self.note(|| format!("vpmovsxbw ymm{}, [{} + {}]", dst.idx(), base.name(), disp));
        self.vex3_l(dst.hi(), 0, base.hi(), 0x02, 0, 0, 1, 1);
        self.code.push(0x20);
        self.emit_mem_disp(dst.idx(), base, disp);
    }

    /// Multiply 16x i16 pairs and pairwise-add adjacent products into 8x i32 in ONE instruction!
    pub fn vpmaddwd(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0xF5, "vpmaddwd", 1, dst, s1, s2);
    }

    /// Add 8x i32 lanes.
    pub fn vpaddd(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0xFE, "vpaddd", 1, dst, s1, s2);
    }

    /// Sign-extend 4x i32 in `src_xmm` to 4x i64 in `dst_ymm`.
    pub fn vpmovsxdq(&mut self, dst: Ymm, src: Ymm) {
        self.note(|| format!("vpmovsxdq ymm{}, xmm{}", dst.idx(), src.idx()));
        self.vex3_l(dst.hi(), 0, src.hi(), 0x02, 0, 0, 1, 1);
        self.code.push(0x25);
        self.modrm_rr(dst.idx(), src.idx());
    }

    pub fn vextracti128(&mut self, dst_xmm: Ymm, src_ymm: Ymm, imm: u8) {
        self.note(|| format!("vextracti128 xmm{}, ymm{}, {}", dst_xmm.idx(), src_ymm.idx(), imm));
        self.vex3_l(src_ymm.hi(), 0, dst_xmm.hi(), 0x03, 0, 0, 1, 1);
        self.code.push(0x39);
        self.modrm_rr(src_ymm.idx(), dst_xmm.idx());
        self.code.push(imm);
    }

    pub fn vpsrldq_xmm(&mut self, dst: Ymm, src: Ymm, bytes: u8) {
        self.note(|| format!("vpsrldq xmm{}, xmm{}, {}", dst.idx(), src.idx(), bytes));
        self.vex3_l(0, 0, src.hi(), 0x01, 0, dst.idx(), 0, 1);
        self.code.push(0x73);
        self.modrm_rr(3, src.idx());
        self.code.push(bytes);
    }

    fn avx2_bin(&mut self, mmmmm: u8, opcode: u8, name: &str, l: u8, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.note(|| format!("{} ymm{}, ymm{}, ymm{}", name, dst.idx(), s1.idx(), s2.idx()));
        self.vex3_l(dst.hi(), 0, s2.hi(), mmmmm, 0, s1.idx(), l, 1);
        self.code.push(opcode);
        self.modrm_rr(dst.idx(), s2.idx());
    }

    pub fn vpaddq(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0xD4, "vpaddq", 1, dst, s1, s2);
    }
    pub fn vpaddq_xmm(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0xD4, "vpaddq", 0, dst, s1, s2);
    }
    pub fn vpsubq(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0xFB, "vpsubq", 1, dst, s1, s2);
    }
    pub fn vpand(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0xDB, "vpand", 1, dst, s1, s2);
    }

    // --- Single-Precision IEEE-754 Float (`f32`) AVX2 + FMA3 + Scalar SSE Emitters ---
    pub fn vmovups_load_ymm(&mut self, dst: Ymm, base: Reg, disp: i32) {
        self.note(|| format!("vmovups ymm{}, [{} + {}]", dst.idx(), base.name(), disp));
        self.vex3_l(dst.hi(), 0, base.hi(), 0x01, 0, 0, 1, 0);
        self.code.push(0x10);
        self.emit_mem_disp(dst.idx(), base, disp);
    }
    pub fn vmovups_store_ymm(&mut self, base: Reg, disp: i32, src: Ymm) {
        self.note(|| format!("vmovups [{} + {}], ymm{}", base.name(), disp, src.idx()));
        self.vex3_l(src.hi(), 0, base.hi(), 0x01, 0, 0, 1, 0);
        self.code.push(0x11);
        self.emit_mem_disp(src.idx(), base, disp);
    }
    pub fn vmovss_load_xmm(&mut self, dst: Ymm, base: Reg, disp: i32) {
        self.note(|| format!("vmovss xmm{}, [{} + {}]", dst.idx(), base.name(), disp));
        self.vex3_l(dst.hi(), 0, base.hi(), 0x01, 0, 0, 0, 2);
        self.code.push(0x10);
        self.emit_mem_disp(dst.idx(), base, disp);
    }
    pub fn vmovss_store_xmm(&mut self, base: Reg, disp: i32, src: Ymm) {
        self.note(|| format!("vmovss [{} + {}], xmm{}", base.name(), disp, src.idx()));
        self.vex3_l(src.hi(), 0, base.hi(), 0x01, 0, 0, 0, 2);
        self.code.push(0x11);
        self.emit_mem_disp(src.idx(), base, disp);
    }
    pub fn vmovd_from_gpr(&mut self, dst: Ymm, src: Reg) {
        self.note(|| format!("vmovd xmm{}, {}", dst.idx(), src.name()));
        self.vex3_l(dst.hi(), 0, src.hi(), 0x01, 0, 0, 0, 1);
        self.code.push(0x6E);
        self.modrm_rr(dst.idx(), src.idx());
    }
    pub fn vbroadcastss(&mut self, dst: Ymm, src: Ymm) {
        self.note(|| format!("vbroadcastss ymm{}, xmm{}", dst.idx(), src.idx()));
        self.vex3_l(dst.hi(), 0, src.hi(), 0x02, 0, 0, 1, 1);
        self.code.push(0x18);
        self.modrm_rr(dst.idx(), src.idx());
    }
    fn avx_f32_bin(&mut self, op: u8, name: &str, vec8: bool, dst: Ymm, s1: Ymm, s2: Ymm) {
        let (l, pp) = if vec8 { (1, 0) } else { (0, 2) };
        self.note(|| format!("{} {}mm{}, {}mm{}, {}mm{}", name, if vec8 { "y" } else { "x" }, dst.idx(), if vec8 { "y" } else { "x" }, s1.idx(), if vec8 { "y" } else { "x" }, s2.idx()));
        self.vex3_l(dst.hi(), 0, s2.hi(), 0x01, 0, s1.idx(), l, pp);
        self.code.push(op);
        self.modrm_rr(dst.idx(), s2.idx());
    }
    pub fn vaddps_or_ss(&mut self, vec8: bool, dst: Ymm, s1: Ymm, s2: Ymm) { self.avx_f32_bin(0x58, "vadd", vec8, dst, s1, s2); }
    pub fn vsubps_or_ss(&mut self, vec8: bool, dst: Ymm, s1: Ymm, s2: Ymm) { self.avx_f32_bin(0x5C, "vsub", vec8, dst, s1, s2); }
    pub fn vmulps_or_ss(&mut self, vec8: bool, dst: Ymm, s1: Ymm, s2: Ymm) { self.avx_f32_bin(0x59, "vmul", vec8, dst, s1, s2); }
    pub fn vdivps_or_ss(&mut self, vec8: bool, dst: Ymm, s1: Ymm, s2: Ymm) { self.avx_f32_bin(0x5E, "vdiv", vec8, dst, s1, s2); }
    pub fn vminps_or_ss(&mut self, vec8: bool, dst: Ymm, s1: Ymm, s2: Ymm) { self.avx_f32_bin(0x5D, "vmin", vec8, dst, s1, s2); }
    pub fn vmaxps_or_ss(&mut self, vec8: bool, dst: Ymm, s1: Ymm, s2: Ymm) { self.avx_f32_bin(0x5F, "vmax", vec8, dst, s1, s2); }
    pub fn vandps_l(&mut self, vec8: bool, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.vex3_l(dst.hi(), 0, s2.hi(), 0x01, 0, s1.idx(), if vec8 { 1 } else { 0 }, 0);
        self.code.push(0x54);
        self.modrm_rr(dst.idx(), s2.idx());
    }
    pub fn vxorps_l(&mut self, vec8: bool, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.vex3_l(dst.hi(), 0, s2.hi(), 0x01, 0, s1.idx(), if vec8 { 1 } else { 0 }, 0);
        self.code.push(0x57);
        self.modrm_rr(dst.idx(), s2.idx());
    }
    pub fn vsqrtps_or_ss(&mut self, vec8: bool, dst: Ymm, src: Ymm) {
        if vec8 {
            self.vex3_l(dst.hi(), 0, src.hi(), 0x01, 0, 0, 1, 0);
        } else {
            self.vex3_l(dst.hi(), 0, src.hi(), 0x01, 0, src.idx(), 0, 2);
        }
        self.code.push(0x51);
        self.modrm_rr(dst.idx(), src.idx());
    }
    /// FMA3 `dst = a * b + dst` (`vfmadd231ps` when `vec8`, `vfmadd231ss` when scalar).
    pub fn vfmadd231ps_or_ss(&mut self, vec8: bool, dst: Ymm, a: Ymm, b: Ymm) {
        self.note(|| format!("vfmadd231{} ymm{}, ymm{}, ymm{}", if vec8 { "ps" } else { "ss" }, dst.idx(), a.idx(), b.idx()));
        self.vex3_l(dst.hi(), 0, b.hi(), 0x02, 0, a.idx(), if vec8 { 1 } else { 0 }, 1);
        self.code.push(if vec8 { 0xB8 } else { 0xB9 });
        self.modrm_rr(dst.idx(), b.idx());
    }
    pub fn vpand_xmm(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0xDB, "vpand", 0, dst, s1, s2);
    }
    pub fn vpor(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0xEB, "vpor", 1, dst, s1, s2);
    }
    pub fn vpor_xmm(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0xEB, "vpor", 0, dst, s1, s2);
    }
    pub fn vpxor(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0xEF, "vpxor", 1, dst, s1, s2);
    }
    pub fn vpxor_xmm(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0xEF, "vpxor", 0, dst, s1, s2);
    }
    /// `dst = (!s1) & s2`
    pub fn vpandn(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0xDF, "vpandn", 1, dst, s1, s2);
    }
    pub fn vpmuludq(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x01, 0xF4, "vpmuludq", 1, dst, s1, s2);
    }
    pub fn vpcmpgtq(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x02, 0x37, "vpcmpgtq", 1, dst, s1, s2);
    }
    pub fn vpcmpgtq_xmm(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x02, 0x37, "vpcmpgtq", 0, dst, s1, s2);
    }
    pub fn vpcmpeqq(&mut self, dst: Ymm, s1: Ymm, s2: Ymm) {
        self.avx2_bin(0x02, 0x29, "vpcmpeqq", 1, dst, s1, s2);
    }
    pub fn vpblendvb(&mut self, dst: Ymm, else_r: Ymm, then_r: Ymm, mask: Ymm) {
        self.note(|| {
            format!(
                "vpblendvb ymm{}, ymm{}, ymm{}, ymm{}",
                dst.idx(),
                else_r.idx(),
                then_r.idx(),
                mask.idx()
            )
        });
        self.vex3_l(dst.hi(), 0, then_r.hi(), 0x03, 0, else_r.idx(), 1, 1);
        self.code.push(0x4C);
        self.modrm_rr(dst.idx(), then_r.idx());
        self.code.push(mask.idx() << 4);
    }
    pub fn vpblendvb_xmm(&mut self, dst: Ymm, else_r: Ymm, then_r: Ymm, mask: Ymm) {
        self.note(|| {
            format!(
                "vpblendvb xmm{}, xmm{}, xmm{}, xmm{}",
                dst.idx(),
                else_r.idx(),
                then_r.idx(),
                mask.idx()
            )
        });
        self.vex3_l(dst.hi(), 0, then_r.hi(), 0x03, 0, else_r.idx(), 0, 1);
        self.code.push(0x4C);
        self.modrm_rr(dst.idx(), then_r.idx());
        self.code.push(mask.idx() << 4);
    }
    pub fn vpsllq_imm(&mut self, dst: Ymm, src: Ymm, imm: u8) {
        let amt = imm & 63;
        self.note(|| format!("vpsllq ymm{}, ymm{}, {}", dst.idx(), src.idx(), amt));
        self.vex3_l(0, 0, src.hi(), 0x01, 0, dst.idx(), 1, 1);
        self.code.push(0x73);
        self.modrm_rr(6, src.idx());
        self.code.push(amt);
    }
    pub fn vpsrlq_imm(&mut self, dst: Ymm, src: Ymm, imm: u8) {
        let amt = imm & 63;
        self.note(|| format!("vpsrlq ymm{}, ymm{}, {}", dst.idx(), src.idx(), amt));
        self.vex3_l(0, 0, src.hi(), 0x01, 0, dst.idx(), 1, 1);
        self.code.push(0x73);
        self.modrm_rr(2, src.idx());
        self.code.push(amt);
    }

    // --- Branches (rel32 for clean patching) ---

    pub fn jcc_placeholder(&mut self, cc: Cond) -> usize {
        self.note(|| format!("j{} <patch>", cc.suffix()));
        self.code.push(0x0F);
        self.code.push(0x80 + (cc as u8));
        let patch_pos = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        patch_pos
    }

    pub fn jmp_placeholder(&mut self) -> usize {
        self.note(|| "jmp <patch>".into());
        self.code.push(0xE9);
        let patch_pos = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        patch_pos
    }

    pub fn jcc_back(&mut self, cc: Cond, target: usize) {
        self.note(|| format!("j{} @{}", cc.suffix(), target));
        self.code.push(0x0F);
        self.code.push(0x80 + (cc as u8));
        let next_ip = self.code.len() + 4;
        let rel = (target as isize - next_ip as isize) as i32;
        self.code.extend_from_slice(&rel.to_le_bytes());
    }

    pub fn patch_rel32(&mut self, patch_pos: usize) {
        let target = self.code.len();
        let next_ip = patch_pos + 4;
        let rel = (target as isize - next_ip as isize) as i32;
        self.code[patch_pos..patch_pos + 4].copy_from_slice(&rel.to_le_bytes());
    }
}

/// Storage location of a scalar DAG node value during linear-scan register allocation.
#[derive(Clone, Copy, Debug)]
enum Loc {
    Reg(Reg),
    Spill(i32), // [rsp + offset]
}

const SAVE_SLOT_OFFSET: i32 = 0;

/// Lower a pure scalar NOEMA DAG into native x86-64 machine code.
/// Tracks whether any stack spills or SAVE_SLOT uses occurred (returns `(outputs, max_spill_used)`).
fn emit_dag(
    asm: &mut Asm,
    g: &Graph,
    arg_regs: &[Reg],
    alloc_pool: &[Reg],
    caps: CpuCaps,
    use_bmi: bool,
    use_lea: bool,
) -> (Vec<Loc>, bool) {
    let n = g.nodes.len();
    let bmi1 = use_bmi && caps.bmi1;
    let bmi2 = use_bmi && caps.bmi2;
    let mut used_stack = false;

    let mut use_count = vec![0usize; n];
    let mut last_use = vec![0usize; n];
    for (i, op) in g.nodes.iter().enumerate() {
        for c in op.children() {
            use_count[c as usize] += 1;
            last_use[c as usize] = i;
        }
    }
    for &o in &g.outputs {
        use_count[o as usize] += 1;
        last_use[o as usize] = n;
    }

    let mut skip_node = vec![false; n];
    let mut fused_cex_partner: HashMap<usize, usize> = HashMap::new();
    let mut fused_cex_done: HashSet<usize> = HashSet::new();

    let mut min_pairs: HashMap<(NodeId, NodeId), usize> = HashMap::new();
    let mut max_pairs: HashMap<(NodeId, NodeId), usize> = HashMap::new();
    for (i, op) in g.nodes.iter().enumerate() {
        match *op {
            Op::MinS(a, b) => {
                min_pairs.insert((a, b), i);
            }
            Op::MaxS(a, b) => {
                max_pairs.insert((a, b), i);
            }
            _ => {}
        }
    }
    for (&pair, &min_i) in &min_pairs {
        if let Some(&max_i) = max_pairs.get(&pair) {
            let first = min_i.min(max_i);
            let second = min_i.max(max_i);
            fused_cex_partner.insert(first, second);
            fused_cex_done.insert(second);
        }
    }

    let mut fused_select_cmp: HashMap<usize, (Cond, NodeId, NodeId)> = HashMap::new();
    for (i, op) in g.nodes.iter().enumerate() {
        if let Op::Select(c, _, _) = *op {
            let ci = c as usize;
            if use_count[ci] == 1 {
                let cmp = match g.nodes[ci] {
                    Op::Eq(x, y) => Some((Cond::E, x, y)),
                    Op::Ne(x, y) => Some((Cond::Ne, x, y)),
                    Op::LtS(x, y) => Some((Cond::L, x, y)),
                    Op::LeS(x, y) => Some((Cond::Le, x, y)),
                    Op::LtU(x, y) => Some((Cond::B, x, y)),
                    Op::LeU(x, y) => Some((Cond::Be, x, y)),
                    _ => None,
                };
                if let Some(info) = cmp {
                    skip_node[ci] = true;
                    fused_select_cmp.insert(i, info);
                }
            }
        }
    }

    let mut fused_lea: HashMap<usize, (NodeId, NodeId, u8, i32)> = HashMap::new();
    if use_lea {
        for (i, op) in g.nodes.iter().enumerate() {
            if let Op::Add(a, b) = *op {
                for &(sh_cand, base_cand) in &[(a, b), (b, a)] {
                    let si = sh_cand as usize;
                    if use_count[si] == 1 {
                        if let Op::Shl(x, k_id) = g.nodes[si] {
                            if let Op::Const(k) = g.nodes[k_id as usize] {
                                if (1..=3).contains(&k) {
                                    skip_node[si] = true;
                                    fused_lea.insert(i, (base_cand, x, 1u8 << (k as u8), 0));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        for (i, op) in g.nodes.iter().enumerate() {
            if let Op::Add(a, b) = *op {
                for &(lea_cand, c_cand) in &[(a, b), (b, a)] {
                    let li = lea_cand as usize;
                    if use_count[li] == 1 {
                        if let Some(&(base, idx, scale, 0)) = fused_lea.get(&li) {
                            if let Op::Const(cv) = g.nodes[c_cand as usize] {
                                if cv >= i32::MIN as i64 && cv <= i32::MAX as i64 {
                                    skip_node[li] = true;
                                    fused_lea.insert(i, (base, idx, scale, cv as i32));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Immediate-only Const elision: track which Const nodes are actually needed in a register!
    let mut const_needs_reg = vec![false; n];
    for &o in &g.outputs {
        if matches!(g.nodes[o as usize], Op::Const(_)) {
            const_needs_reg[o as usize] = true;
        }
    }
    let fits_i32 = |v: i64| v >= i32::MIN as i64 && v <= i32::MAX as i64;
    for (i, op) in g.nodes.iter().enumerate() {
        if skip_node[i] {
            continue;
        }
        if let Some(&(base, idx, _, _)) = fused_lea.get(&i) {
            const_needs_reg[base as usize] = true;
            const_needs_reg[idx as usize] = true;
            continue;
        }
        if let Some(&(_, x, y)) = fused_select_cmp.get(&i) {
            if let Op::Select(_, t, e) = *op {
                const_needs_reg[x as usize] = true;
                const_needs_reg[y as usize] = true;
                const_needs_reg[t as usize] = true;
                const_needs_reg[e as usize] = true;
            }
            continue;
        }
        match *op {
            Op::Shl(a, _) | Op::ShrU(a, _) | Op::ShrS(a, _) | Op::Rol(a, _) | Op::Ror(a, _) => {
                const_needs_reg[a as usize] = true;
                // Note: second arg if Const is encoded as imm8!
            }
            Op::Mul(a, b) => {
                let ca = matches!(g.nodes[a as usize], Op::Const(v) if fits_i32(v));
                let cb = matches!(g.nodes[b as usize], Op::Const(v) if fits_i32(v));
                if cb {
                    const_needs_reg[a as usize] = true;
                } else if ca {
                    const_needs_reg[b as usize] = true;
                } else {
                    const_needs_reg[a as usize] = true;
                    const_needs_reg[b as usize] = true;
                }
            }
            Op::And(a, b) | Op::Add(a, b) | Op::Eq(a, b) | Op::Ne(a, b) => {
                let ca = matches!(g.nodes[a as usize], Op::Const(v) if fits_i32(v));
                let cb = matches!(g.nodes[b as usize], Op::Const(v) if fits_i32(v));
                if cb {
                    const_needs_reg[a as usize] = true;
                } else if ca {
                    const_needs_reg[b as usize] = true;
                } else {
                    const_needs_reg[a as usize] = true;
                    const_needs_reg[b as usize] = true;
                }
            }
            _ => {
                for c in op.children() {
                    const_needs_reg[c as usize] = true;
                }
            }
        }
    }
    for (i, op) in g.nodes.iter().enumerate() {
        if matches!(op, Op::Const(_)) && !const_needs_reg[i] {
            skip_node[i] = true;
        }
    }

    for (i, &(_, x, y)) in &fused_select_cmp {
        last_use[x as usize] = last_use[x as usize].max(*i);
        last_use[y as usize] = last_use[y as usize].max(*i);
    }
    for (i, &(base, idx, _, _)) in &fused_lea {
        last_use[base as usize] = last_use[base as usize].max(*i);
        last_use[idx as usize] = last_use[idx as usize].max(*i);
    }

    let mut locs: Vec<Option<Loc>> = vec![None; n];
    let mut free_regs: Vec<Reg> = alloc_pool.iter().rev().copied().collect();
    let mut active: Vec<(usize, Reg)> = Vec::new();
    let mut next_spill_slot: i32 = 1; // slot 0 ([rsp + 0]) is reserved for SAVE_SLOT_OFFSET!
    let arg_reg_set: HashSet<Reg> = arg_regs.iter().copied().collect();

    let alloc_loc = |free: &mut Vec<Reg>,
                         act: &mut Vec<(usize, Reg)>,
                         spill_slot: &mut i32,
                         used_stk: &mut bool,
                         cur_i: usize,
                         target_node: usize|
     -> Loc {
        let mut idx = 0;
        while idx < act.len() {
            let (owner, r) = act[idx];
            if last_use[owner] < cur_i {
                act.swap_remove(idx);
                free.push(r);
            } else {
                idx += 1;
            }
        }
        if let Some(r) = free.pop() {
            act.push((target_node, r));
            Loc::Reg(r)
        } else {
            *used_stk = true;
            let off = *spill_slot * 8;
            *spill_slot += 1;
            Loc::Spill(off)
        }
    };

    let load_val = |asm: &mut Asm, loc: Loc, dst: Reg| match loc {
        Loc::Reg(r) => asm.mov_rr(dst, r),
        Loc::Spill(off) => asm.load64(dst, Reg::Rsp, off),
    };

    let get_reg_or_load = |asm: &mut Asm, loc: Loc, scratch: Reg| -> Reg {
        match loc {
            Loc::Reg(r) => r,
            Loc::Spill(off) => {
                asm.load64(scratch, Reg::Rsp, off);
                scratch
            }
        }
    };

    let store_result = |asm: &mut Asm, loc: Loc, src: Reg| match loc {
        Loc::Reg(r) => asm.mov_rr(r, src),
        Loc::Spill(off) => asm.store64(Reg::Rsp, off, src),
    };

    let is_const = |id: NodeId| -> Option<i64> {
        match g.nodes[id as usize] {
            Op::Const(v) => Some(v),
            _ => None,
        }
    };

    for i in 0..n {
        if skip_node[i] || fused_cex_done.contains(&i) {
            continue;
        }

        if let Some(&second_i) = fused_cex_partner.get(&i) {
            let (min_i, max_i, a_id, b_id) = match g.nodes[i] {
                Op::MinS(a, b) => (i, second_i, a, b),
                Op::MaxS(a, b) => (second_i, i, a, b),
                _ => unreachable!(),
            };
            let la = locs[a_id as usize].unwrap();
            let lb = locs[b_id as usize].unwrap();
            let a_dies = last_use[a_id as usize] <= second_i
                && !arg_reg_set.contains(&match la {
                    Loc::Reg(r) => r,
                    _ => Reg::Rsp,
                });
            let b_dies = last_use[b_id as usize] <= second_i
                && !arg_reg_set.contains(&match lb {
                    Loc::Reg(r) => r,
                    _ => Reg::Rsp,
                });

            if let (Loc::Reg(ra), Loc::Reg(rb)) = (la, lb) {
                if a_dies && b_dies && ra != rb {
                    asm.mov_rr(Reg::Rax, ra);
                    asm.cmp_rr(ra, rb);
                    asm.cmov(Cond::G, ra, rb);
                    asm.cmov(Cond::G, rb, Reg::Rax);
                    for entry in &mut active {
                        if entry.0 == a_id as usize {
                            entry.0 = min_i;
                        } else if entry.0 == b_id as usize {
                            entry.0 = max_i;
                        }
                    }
                    locs[min_i] = Some(Loc::Reg(ra));
                    locs[max_i] = Some(Loc::Reg(rb));
                    continue;
                }
            }

            let ra = get_reg_or_load(asm, la, Reg::Rax);
            let rb = get_reg_or_load(asm, lb, Reg::Rdx);
            let lmin = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, min_i);
            let lmax = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, max_i);
            match (lmin, lmax) {
                (Loc::Reg(rmin), Loc::Reg(rmax)) if rmin != rb && rmax != ra => {
                    asm.mov_rr(rmin, ra);
                    asm.mov_rr(rmax, rb);
                    asm.cmp_rr(ra, rb);
                    asm.cmov(Cond::G, rmin, rb);
                    asm.cmov(Cond::G, rmax, ra);
                }
                _ => {
                    load_val(asm, la, Reg::Rax);
                    load_val(asm, lb, Reg::Rdx);
                    asm.cmp_rr(Reg::Rax, Reg::Rdx);
                    asm.cmov(Cond::G, Reg::Rax, Reg::Rdx);
                    store_result(asm, lmin, Reg::Rax);
                    load_val(asm, la, Reg::Rax);
                    load_val(asm, lb, Reg::Rdx);
                    asm.cmp_rr(Reg::Rax, Reg::Rdx);
                    asm.cmov(Cond::G, Reg::Rdx, Reg::Rax);
                    store_result(asm, lmax, Reg::Rdx);
                }
            }
            locs[min_i] = Some(lmin);
            locs[max_i] = Some(lmax);
            continue;
        }

        if let Some(&(base_id, idx_id, scale, disp)) = fused_lea.get(&i) {
            let rbase = get_reg_or_load(asm, locs[base_id as usize].unwrap(), Reg::Rax);
            let ridx = get_reg_or_load(asm, locs[idx_id as usize].unwrap(), Reg::Rdx);
            let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
            let dst_reg = match dst_loc {
                Loc::Reg(r) => r,
                Loc::Spill(_) => Reg::Rax,
            };
            asm.lea_sib(dst_reg, rbase, ridx, scale, disp);
            if let Loc::Spill(_) = dst_loc {
                store_result(asm, dst_loc, Reg::Rax);
            }
            locs[i] = Some(dst_loc);
            continue;
        }

        if let Some(&(cc, x_id, y_id)) = fused_select_cmp.get(&i) {
            if let Op::Select(_, t_id, e_id) = g.nodes[i] {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let lt = locs[t_id as usize].unwrap();
                let le = locs[e_id as usize].unwrap();
                let lx = locs[x_id as usize].unwrap();
                let ly = locs[y_id as usize].unwrap();

                let rx = get_reg_or_load(asm, lx, Reg::Rax);
                let ry = get_reg_or_load(asm, ly, Reg::Rdx);
                asm.cmp_rr(rx, ry);

                match (dst_loc, lt) {
                    (Loc::Reg(d), Loc::Reg(rt)) if d != rt => {
                        load_val(asm, le, d);
                        asm.cmov(cc, d, rt);
                    }
                    _ => {
                        load_val(asm, le, Reg::Rax);
                        load_val(asm, lt, Reg::Rdx);
                        asm.cmov(cc, Reg::Rax, Reg::Rdx);
                        store_result(asm, dst_loc, Reg::Rax);
                    }
                }
                locs[i] = Some(dst_loc);
                continue;
            }
        }

        match g.nodes[i] {
            Op::Arg(idx) => {
                locs[i] = Some(Loc::Reg(arg_regs[idx as usize]));
            }
            Op::Const(v) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                match dst_loc {
                    Loc::Reg(r) => asm.mov_ri(r, v),
                    Loc::Spill(off) => {
                        asm.mov_ri(Reg::Rax, v);
                        asm.store64(Reg::Rsp, off, Reg::Rax);
                    }
                }
                locs[i] = Some(dst_loc);
            }
            Op::Neg(a) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                load_val(asm, locs[a as usize].unwrap(), dst_r);
                asm.neg(dst_r);
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Not(a) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                load_val(asm, locs[a as usize].unwrap(), dst_r);
                asm.not(dst_r);
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Abs(a) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rdx };
                load_val(asm, locs[a as usize].unwrap(), dst_r);
                asm.mov_rr(Reg::Rax, dst_r);
                asm.neg(Reg::Rax);
                asm.cmp_rr(dst_r, Reg::Rax);
                asm.cmov(Cond::L, dst_r, Reg::Rax);
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::PopCnt(a) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let src_r = get_reg_or_load(asm, locs[a as usize].unwrap(), Reg::Rax);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                asm.popcnt(dst_r, src_r);
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Clz(a) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let src_r = get_reg_or_load(asm, locs[a as usize].unwrap(), Reg::Rax);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                asm.lzcnt(dst_r, src_r);
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Ctz(a) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let src_r = get_reg_or_load(asm, locs[a as usize].unwrap(), Reg::Rax);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                asm.tzcnt(dst_r, src_r);
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Bswap(a) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                load_val(asm, locs[a as usize].unwrap(), dst_r);
                asm.bswap(dst_r);
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Blsr(a) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let src_r = get_reg_or_load(asm, locs[a as usize].unwrap(), Reg::Rax);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                if bmi1 {
                    asm.blsr(dst_r, src_r);
                } else {
                    asm.mov_rr(Reg::Rdx, src_r);
                    asm.sub_ri(Reg::Rdx, 1);
                    asm.mov_rr(dst_r, src_r);
                    asm.and_rr(dst_r, Reg::Rdx);
                }
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Blsi(a) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let src_r = get_reg_or_load(asm, locs[a as usize].unwrap(), Reg::Rax);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                if bmi1 {
                    asm.blsi(dst_r, src_r);
                } else {
                    asm.mov_rr(Reg::Rdx, src_r);
                    asm.neg(Reg::Rdx);
                    asm.mov_rr(dst_r, src_r);
                    asm.and_rr(dst_r, Reg::Rdx);
                }
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Blsmsk(a) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let src_r = get_reg_or_load(asm, locs[a as usize].unwrap(), Reg::Rax);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                if bmi1 {
                    asm.blsmsk(dst_r, src_r);
                } else {
                    asm.mov_rr(Reg::Rdx, src_r);
                    asm.sub_ri(Reg::Rdx, 1);
                    asm.mov_rr(dst_r, src_r);
                    asm.xor_rr(dst_r, Reg::Rdx);
                }
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Add(a, b) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                if let Some(cv) = is_const(b).filter(|&v| fits_i32(v)) {
                    let ra = get_reg_or_load(asm, locs[a as usize].unwrap(), Reg::Rax);
                    if use_lea {
                        asm.lea_disp(dst_r, ra, cv as i32);
                    } else {
                        asm.mov_rr(dst_r, ra);
                        asm.add_ri(dst_r, cv as i32);
                    }
                    store_result(asm, dst_loc, dst_r);
                    locs[i] = Some(dst_loc);
                    continue;
                } else if let Some(cv) = is_const(a).filter(|&v| fits_i32(v)) {
                    let rb = get_reg_or_load(asm, locs[b as usize].unwrap(), Reg::Rax);
                    if use_lea {
                        asm.lea_disp(dst_r, rb, cv as i32);
                    } else {
                        asm.mov_rr(dst_r, rb);
                        asm.add_ri(dst_r, cv as i32);
                    }
                    store_result(asm, dst_loc, dst_r);
                    locs[i] = Some(dst_loc);
                    continue;
                }
                let la = locs[a as usize].unwrap();
                let lb = locs[b as usize].unwrap();
                if use_lea {
                    if let (Loc::Reg(ra), Loc::Reg(rb)) = (la, lb) {
                        if rb != Reg::Rsp {
                            asm.lea_sib(dst_r, ra, rb, 1, 0);
                            store_result(asm, dst_loc, dst_r);
                            locs[i] = Some(dst_loc);
                            continue;
                        }
                    }
                }
                if matches!(lb, Loc::Reg(rb) if rb == dst_r) {
                    let ra = get_reg_or_load(asm, la, Reg::Rdx);
                    asm.add_rr(dst_r, ra);
                } else {
                    load_val(asm, la, dst_r);
                    let rb = get_reg_or_load(asm, lb, Reg::Rdx);
                    asm.add_rr(dst_r, rb);
                }
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Sub(a, b) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                let la = locs[a as usize].unwrap();
                let lb = locs[b as usize].unwrap();
                if matches!(lb, Loc::Reg(rb) if rb == dst_r) {
                    load_val(asm, la, Reg::Rax);
                    asm.sub_rr(Reg::Rax, dst_r);
                    asm.mov_rr(dst_r, Reg::Rax);
                } else {
                    load_val(asm, la, dst_r);
                    let rb = get_reg_or_load(asm, lb, Reg::Rdx);
                    asm.sub_rr(dst_r, rb);
                }
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Mul(a, b) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                if let Some(cv) = is_const(b).filter(|&v| fits_i32(v)) {
                    let ra = get_reg_or_load(asm, locs[a as usize].unwrap(), Reg::Rax);
                    asm.imul_rri(dst_r, ra, cv as i32);
                } else if let Some(cv) = is_const(a).filter(|&v| fits_i32(v)) {
                    let rb = get_reg_or_load(asm, locs[b as usize].unwrap(), Reg::Rax);
                    asm.imul_rri(dst_r, rb, cv as i32);
                } else {
                    let la = locs[a as usize].unwrap();
                    let lb = locs[b as usize].unwrap();
                    if matches!(lb, Loc::Reg(rb) if rb == dst_r) {
                        let ra = get_reg_or_load(asm, la, Reg::Rdx);
                        asm.imul_rr(dst_r, ra);
                    } else {
                        load_val(asm, la, dst_r);
                        let rb = get_reg_or_load(asm, lb, Reg::Rdx);
                        asm.imul_rr(dst_r, rb);
                    }
                }
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::MulHiU(a, b) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                load_val(asm, locs[a as usize].unwrap(), Reg::Rax);
                let rb = get_reg_or_load(asm, locs[b as usize].unwrap(), Reg::Rdx);
                asm.mul_r(rb);
                store_result(asm, dst_loc, Reg::Rdx);
                locs[i] = Some(dst_loc);
            }
            Op::UDiv(a, b) | Op::URem(a, b) => {
                let is_rem = matches!(g.nodes[i], Op::URem(_, _));
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let rb = get_reg_or_load(asm, locs[b as usize].unwrap(), Reg::Rdx);
                let div_in_slot = rb == Reg::Rax || rb == Reg::Rdx;
                if div_in_slot {
                    used_stack = true;
                    asm.store64(Reg::Rsp, SAVE_SLOT_OFFSET, rb);
                }
                asm.test_rr(rb, rb);
                let jz_zero = asm.jcc_placeholder(Cond::E);
                load_val(asm, locs[a as usize].unwrap(), Reg::Rax);
                asm.mov_ri(Reg::Rdx, 0);
                if div_in_slot {
                    asm.rex(1, 0, 0, 0);
                    asm.code.push(0xF7);
                    asm.emit_mem_disp(6, Reg::Rsp, SAVE_SLOT_OFFSET);
                } else {
                    asm.div_r(rb);
                }
                let jmp_done = asm.jmp_placeholder();
                asm.patch_rel32(jz_zero);
                asm.mov_ri(Reg::Rax, 0);
                asm.mov_ri(Reg::Rdx, 0);
                asm.patch_rel32(jmp_done);
                store_result(asm, dst_loc, if is_rem { Reg::Rdx } else { Reg::Rax });
                locs[i] = Some(dst_loc);
            }
            Op::And(a, b) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                if let Some(cv) = is_const(b).filter(|&v| fits_i32(v)) {
                    load_val(asm, locs[a as usize].unwrap(), dst_r);
                    asm.and_ri(dst_r, cv as i32);
                    store_result(asm, dst_loc, dst_r);
                    locs[i] = Some(dst_loc);
                    continue;
                } else if let Some(cv) = is_const(a).filter(|&v| fits_i32(v)) {
                    load_val(asm, locs[b as usize].unwrap(), dst_r);
                    asm.and_ri(dst_r, cv as i32);
                    store_result(asm, dst_loc, dst_r);
                    locs[i] = Some(dst_loc);
                    continue;
                }
                let la = locs[a as usize].unwrap();
                let lb = locs[b as usize].unwrap();
                if matches!(lb, Loc::Reg(rb) if rb == dst_r) {
                    let ra = get_reg_or_load(asm, la, Reg::Rdx);
                    asm.and_rr(dst_r, ra);
                } else {
                    load_val(asm, la, dst_r);
                    let rb = get_reg_or_load(asm, lb, Reg::Rdx);
                    asm.and_rr(dst_r, rb);
                }
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Or(a, b) | Op::Xor(a, b) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                let la = locs[a as usize].unwrap();
                let lb = locs[b as usize].unwrap();
                let emit_bitop = |asm: &mut Asm, d: Reg, s: Reg| match g.nodes[i] {
                    Op::Or(_, _) => asm.or_rr(d, s),
                    Op::Xor(_, _) => asm.xor_rr(d, s),
                    _ => unreachable!(),
                };
                if matches!(lb, Loc::Reg(rb) if rb == dst_r) {
                    let ra = get_reg_or_load(asm, la, Reg::Rdx);
                    emit_bitop(asm, dst_r, ra);
                } else {
                    load_val(asm, la, dst_r);
                    let rb = get_reg_or_load(asm, lb, Reg::Rdx);
                    emit_bitop(asm, dst_r, rb);
                }
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::AndNot(a, b) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                let ra = get_reg_or_load(asm, locs[a as usize].unwrap(), Reg::Rax);
                let rb = get_reg_or_load(asm, locs[b as usize].unwrap(), Reg::Rdx);
                if bmi1 {
                    asm.andn(dst_r, ra, rb);
                } else {
                    asm.mov_rr(Reg::Rax, ra);
                    asm.not(Reg::Rax);
                    asm.and_rr(Reg::Rax, rb);
                    asm.mov_rr(dst_r, Reg::Rax);
                }
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Shl(a, b) | Op::ShrU(a, b) | Op::ShrS(a, b) | Op::Rol(a, b) | Op::Ror(a, b) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                let la = locs[a as usize].unwrap();
                let (ext, name) = match g.nodes[i] {
                    Op::Rol(_, _) => (0u8, "rol"),
                    Op::Ror(_, _) => (1, "ror"),
                    Op::Shl(_, _) => (4, "shl"),
                    Op::ShrU(_, _) => (5, "shr"),
                    Op::ShrS(_, _) => (7, "sar"),
                    _ => unreachable!(),
                };
                if let Some(cv) = is_const(b) {
                    let amt = (cv & 63) as u8;
                    if bmi2 && matches!(g.nodes[i], Op::Ror(_, _)) {
                        let ra = get_reg_or_load(asm, la, Reg::Rax);
                        asm.rorx(dst_r, ra, amt);
                    } else if bmi2 && matches!(g.nodes[i], Op::Rol(_, _)) && amt > 0 {
                        let ra = get_reg_or_load(asm, la, Reg::Rax);
                        asm.rorx(dst_r, ra, 64 - amt);
                    } else {
                        load_val(asm, la, dst_r);
                        asm.shift_imm(ext, name, dst_r, amt);
                    }
                } else if bmi2 && matches!(g.nodes[i], Op::Shl(_, _) | Op::ShrU(_, _) | Op::ShrS(_, _)) {
                    let lb = locs[b as usize].unwrap();
                    let ra = get_reg_or_load(asm, la, Reg::Rax);
                    let rb = get_reg_or_load(asm, lb, Reg::Rdx);
                    match g.nodes[i] {
                        Op::Shl(_, _) => asm.shlx(dst_r, ra, rb),
                        Op::ShrU(_, _) => asm.shrx(dst_r, ra, rb),
                        Op::ShrS(_, _) => asm.sarx(dst_r, ra, rb),
                        _ => unreachable!(),
                    }
                } else {
                    let lb = locs[b as usize].unwrap();
                    let rcx_in_use = active.iter().any(|&(_, r)| r == Reg::Rcx) || arg_reg_set.contains(&Reg::Rcx);
                    if rcx_in_use {
                        used_stack = true;
                        asm.store64(Reg::Rsp, SAVE_SLOT_OFFSET, Reg::Rcx);
                    }
                    load_val(asm, la, Reg::Rax);
                    load_val(asm, lb, Reg::Rcx);
                    asm.shift_cl(ext, name, Reg::Rax);
                    if rcx_in_use {
                        asm.load64(Reg::Rcx, Reg::Rsp, SAVE_SLOT_OFFSET);
                    }
                    store_result(asm, dst_loc, Reg::Rax);
                    locs[i] = Some(dst_loc);
                    continue;
                }
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Eq(a, b) | Op::Ne(a, b) => {
                let cc = if matches!(g.nodes[i], Op::Eq(_, _)) { Cond::E } else { Cond::Ne };
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                if let Some(cv) = is_const(b).filter(|&v| fits_i32(v)) {
                    let ra = get_reg_or_load(asm, locs[a as usize].unwrap(), Reg::Rax);
                    asm.cmp_ri(ra, cv as i32);
                } else if let Some(cv) = is_const(a).filter(|&v| fits_i32(v)) {
                    let rb = get_reg_or_load(asm, locs[b as usize].unwrap(), Reg::Rax);
                    asm.cmp_ri(rb, cv as i32);
                } else {
                    let ra = get_reg_or_load(asm, locs[a as usize].unwrap(), Reg::Rax);
                    let rb = get_reg_or_load(asm, locs[b as usize].unwrap(), Reg::Rdx);
                    asm.cmp_rr(ra, rb);
                }
                asm.setcc_zext(cc, dst_r);
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::LtS(a, b) | Op::LeS(a, b) | Op::LtU(a, b) | Op::LeU(a, b) => {
                let cc = match g.nodes[i] {
                    Op::LtS(_, _) => Cond::L,
                    Op::LeS(_, _) => Cond::Le,
                    Op::LtU(_, _) => Cond::B,
                    Op::LeU(_, _) => Cond::Be,
                    _ => unreachable!(),
                };
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let dst_r = match dst_loc { Loc::Reg(r) => r, Loc::Spill(_) => Reg::Rax };
                let ra = get_reg_or_load(asm, locs[a as usize].unwrap(), Reg::Rax);
                let rb = get_reg_or_load(asm, locs[b as usize].unwrap(), Reg::Rdx);
                asm.cmp_rr(ra, rb);
                asm.setcc_zext(cc, dst_r);
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::MinS(a, b) | Op::MaxS(a, b) | Op::MinU(a, b) | Op::MaxU(a, b) => {
                let cc = match g.nodes[i] {
                    Op::MinS(_, _) => Cond::G,
                    Op::MaxS(_, _) => Cond::L,
                    Op::MinU(_, _) => Cond::A,
                    Op::MaxU(_, _) => Cond::B,
                    _ => unreachable!(),
                };
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let la = locs[a as usize].unwrap();
                let lb = locs[b as usize].unwrap();
                let ra = get_reg_or_load(asm, la, Reg::Rax);
                let rb = get_reg_or_load(asm, lb, Reg::Rdx);
                let dst_r = match dst_loc {
                    Loc::Reg(r) if r != rb => r,
                    _ => Reg::Rax,
                };
                asm.cmp_rr(ra, rb);
                if dst_r != ra {
                    asm.mov_rr(dst_r, ra);
                }
                asm.cmov(cc, dst_r, rb);
                store_result(asm, dst_loc, dst_r);
                locs[i] = Some(dst_loc);
            }
            Op::Select(c, t, e) => {
                let dst_loc = alloc_loc(&mut free_regs, &mut active, &mut next_spill_slot, &mut used_stack, i, i);
                let rc = get_reg_or_load(asm, locs[c as usize].unwrap(), Reg::Rax);
                asm.test_rr(rc, rc);
                load_val(asm, locs[e as usize].unwrap(), Reg::Rax);
                load_val(asm, locs[t as usize].unwrap(), Reg::Rdx);
                asm.cmov(Cond::Ne, Reg::Rax, Reg::Rdx);
                store_result(asm, dst_loc, Reg::Rax);
                locs[i] = Some(dst_loc);
            }
            Op::Macro { .. } => panic!("expand learned macros before native compilation"),
            _ => panic!("float op encountered in integer GPR emit_dag"),
        }
    }

    (
        g.outputs.iter().map(|&o| locs[o as usize].unwrap()).collect(),
        used_stack,
    )
}

fn emit_combine(asm: &mut Asm, op: CombineOp, acc: Reg, val: Reg) {
    match op {
        CombineOp::Add => asm.add_rr(acc, val),
        CombineOp::Xor => asm.xor_rr(acc, val),
        CombineOp::BitOr => asm.or_rr(acc, val),
        CombineOp::BitAnd => asm.and_rr(acc, val),
        CombineOp::MinS => {
            asm.cmp_rr(acc, val);
            asm.cmov(Cond::G, acc, val);
        }
        CombineOp::MaxS => {
            asm.cmp_rr(acc, val);
            asm.cmov(Cond::L, acc, val);
        }
    }
}

// ============================================================================
// 256-Bit AVX2 SIMD Vectorizer for RVSDG ArrayFold (4x i64 per instruction!)
// ============================================================================

/// Check if an element DAG can be lowered directly to 256-bit AVX2 4x64-bit SIMD!
pub fn is_avx2_vectorizable(g: &Graph) -> bool {
    for op in &g.nodes {
        match *op {
            Op::Arg(_)
            | Op::Const(_)
            | Op::Add(_, _)
            | Op::Sub(_, _)
            | Op::And(_, _)
            | Op::Or(_, _)
            | Op::Xor(_, _)
            | Op::AndNot(_, _)
            | Op::Eq(_, _)
            | Op::LtS(_, _)
            | Op::MinS(_, _)
            | Op::MaxS(_, _)
            | Op::Select(_, _, _)
            | Op::Mul(_, _)
            | Op::MulHiU(_, _) => {}
            Op::Shl(_, b) | Op::ShrU(_, b) | Op::Rol(_, b) | Op::Ror(_, b) => {
                if !matches!(g.nodes[b as usize], Op::Const(_)) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

#[derive(Clone, Copy, Debug)]
enum VLoc {
    Ymm(Ymm),
    Spill(i32), // [rsp + offset], 32-byte slot
}

fn emit_avx2_combine_ymm(asm: &mut Asm, op: CombineOp, acc: Ymm, val: Ymm, tmp: Ymm) {
    match op {
        CombineOp::Add => asm.vpaddq(acc, acc, val),
        CombineOp::Xor => asm.vpxor(acc, acc, val),
        CombineOp::BitOr => asm.vpor(acc, acc, val),
        CombineOp::BitAnd => asm.vpand(acc, acc, val),
        CombineOp::MinS => {
            asm.vpcmpgtq(tmp, acc, val);
            asm.vpblendvb(acc, acc, val, tmp);
        }
        CombineOp::MaxS => {
            asm.vpcmpgtq(tmp, acc, val);
            asm.vpblendvb(acc, val, acc, tmp);
        }
    }
}

fn emit_avx2_combine_xmm(asm: &mut Asm, op: CombineOp, acc: Ymm, val: Ymm, tmp: Ymm) {
    match op {
        CombineOp::Add => asm.vpaddq_xmm(acc, acc, val),
        CombineOp::Xor => asm.vpxor_xmm(acc, acc, val),
        CombineOp::BitOr => asm.vpor_xmm(acc, acc, val),
        CombineOp::BitAnd => asm.vpand_xmm(acc, acc, val),
        CombineOp::MinS => {
            asm.vpcmpgtq_xmm(tmp, acc, val);
            asm.vpblendvb_xmm(acc, acc, val, tmp);
        }
        CombineOp::MaxS => {
            asm.vpcmpgtq_xmm(tmp, acc, val);
            asm.vpblendvb_xmm(acc, val, acc, tmp);
        }
    }
}

/// Emit a 256-bit AVX2 4x64-bit SIMD evaluation of `g` inside an unrolled ArrayFold loop!
/// Loop-invariant constants & parameters are already hoisted in `hoisted_consts` & `param_ymms`.
/// Reserves `Ymm(14)` and `Ymm(15)` as dedicated AVX2 lowering scratch registers (plus `Ymm(13)` for Mul/MulHiU).
fn emit_avx2_dag(
    asm: &mut Asm,
    g: &Graph,
    x_ymm: Ymm,
    param_ymms: &[Option<Ymm>],
    hoisted_consts: &HashMap<i64, VLoc>,
    mask32_loc: Option<VLoc>,
    pool: &[Ymm],
    spill_base: i32,
) -> VLoc {
    let n = g.nodes.len();
    let mut use_count = vec![0usize; n];
    let mut last_use = vec![0usize; n];
    for (i, op) in g.nodes.iter().enumerate() {
        for c in op.children() {
            use_count[c as usize] += 1;
            last_use[c as usize] = i;
        }
    }
    for &o in &g.outputs {
        use_count[o as usize] += 1;
        last_use[o as usize] = n;
    }

    // Fuse `Select(LtS/Eq(a, b), t, e)` directly into `vpcmpgtq/vpcmpeqq + vpblendvb` (or `vpand` if e==0!)
    let mut skip = vec![false; n];
    let mut fused_sel: HashMap<usize, (bool, NodeId, NodeId)> = HashMap::new(); // (is_eq, lhs, rhs)
    for (i, op) in g.nodes.iter().enumerate() {
        if let Op::Select(c, _, _) = *op {
            let ci = c as usize;
            if use_count[ci] == 1 {
                match g.nodes[ci] {
                    Op::LtS(a, b) => {
                        skip[ci] = true;
                        // a < b  <=>  b > a
                        fused_sel.insert(i, (false, b, a));
                    }
                    Op::Eq(a, b) => {
                        skip[ci] = true;
                        fused_sel.insert(i, (true, a, b));
                    }
                    _ => {}
                }
            }
        }
    }
    for (i, &(_, a, b)) in &fused_sel {
        last_use[a as usize] = last_use[a as usize].max(*i);
        last_use[b as usize] = last_use[b as usize].max(*i);
    }

    let mut locs: Vec<Option<VLoc>> = vec![None; n];
    let mut free: Vec<Ymm> = pool.iter().rev().copied().collect();
    let mut active: Vec<(usize, Ymm)> = Vec::new();
    let mut next_spill = 0i32;

    let mut alloc_v = |cur_i: usize| -> VLoc {
        let mut idx = 0;
        while idx < active.len() {
            let (owner, r) = active[idx];
            if last_use[owner] < cur_i {
                active.swap_remove(idx);
                free.push(r);
            } else {
                idx += 1;
            }
        }
        if let Some(r) = free.pop() {
            active.push((cur_i, r));
            VLoc::Ymm(r)
        } else {
            let off = spill_base + next_spill * 32;
            next_spill += 1;
            VLoc::Spill(off)
        }
    };

    let get_ymm = |asm: &mut Asm, loc: VLoc, scratch: Ymm| -> Ymm {
        match loc {
            VLoc::Ymm(r) => r,
            VLoc::Spill(off) => {
                asm.vmovdqu_load_ymm(scratch, Reg::Rsp, off);
                scratch
            }
        }
    };
    let store_v = |asm: &mut Asm, loc: VLoc, src: Ymm| match loc {
        VLoc::Ymm(r) => asm.vmovdqu_rr(r, src),
        VLoc::Spill(off) => asm.vmovdqu_store_ymm(Reg::Rsp, off, src),
    };
    let s1 = Ymm(14);
    let s2 = Ymm(15);
    let s3 = Ymm(13);

    for i in 0..n {
        if skip[i] {
            continue;
        }
        if let Some(&(is_eq, lhs, rhs)) = fused_sel.get(&i) {
            if let Op::Select(_, t_id, e_id) = g.nodes[i] {
                let dst = alloc_v(i);
                let dst_y = match dst { VLoc::Ymm(r) => r, VLoc::Spill(_) => s3 };
                let rl = get_ymm(asm, locs[lhs as usize].unwrap(), s1);
                let rr = get_ymm(asm, locs[rhs as usize].unwrap(), s2);
                // Put mask in s3 (or s1 if dst_y == s3)
                let mask_y = if dst_y == s3 { s1 } else { s3 };
                if is_eq {
                    asm.vpcmpeqq(mask_y, rl, rr);
                } else {
                    asm.vpcmpgtq(mask_y, rl, rr);
                }
                // Super-fast idiom: `select(cond, t, 0)` -> single 1-cycle `vpand dst, t, mask`!!
                if matches!(g.nodes[e_id as usize], Op::Const(0)) {
                    let rt = get_ymm(asm, locs[t_id as usize].unwrap(), s2);
                    asm.vpand(dst_y, rt, mask_y);
                } else {
                    let rt = get_ymm(asm, locs[t_id as usize].unwrap(), if mask_y == s1 { s2 } else { s1 });
                    let re = get_ymm(asm, locs[e_id as usize].unwrap(), s2);
                    asm.vpblendvb(dst_y, re, rt, mask_y);
                }
                store_v(asm, dst, dst_y);
                locs[i] = Some(dst);
                continue;
            }
        }

        match g.nodes[i] {
            Op::Arg(0) => locs[i] = Some(VLoc::Ymm(x_ymm)),
            Op::Arg(k) => locs[i] = Some(VLoc::Ymm(param_ymms[k as usize].unwrap())),
            Op::Const(v) => {
                if let Some(&hloc) = hoisted_consts.get(&v) {
                    locs[i] = Some(hloc);
                }
            }
            Op::Add(a, b) | Op::Sub(a, b) | Op::And(a, b) | Op::Or(a, b) | Op::Xor(a, b) | Op::AndNot(a, b) => {
                let dst = alloc_v(i);
                let dst_y = match dst { VLoc::Ymm(r) => r, VLoc::Spill(_) => s1 };
                let ra = get_ymm(asm, locs[a as usize].unwrap(), s1);
                let rb = get_ymm(asm, locs[b as usize].unwrap(), s2);
                match g.nodes[i] {
                    Op::Add(_, _) => asm.vpaddq(dst_y, ra, rb),
                    Op::Sub(_, _) => asm.vpsubq(dst_y, ra, rb),
                    Op::And(_, _) => asm.vpand(dst_y, ra, rb),
                    Op::Or(_, _) => asm.vpor(dst_y, ra, rb),
                    Op::Xor(_, _) => asm.vpxor(dst_y, ra, rb),
                    Op::AndNot(_, _) => asm.vpandn(dst_y, ra, rb),
                    _ => unreachable!(),
                }
                store_v(asm, dst, dst_y);
                locs[i] = Some(dst);
            }
            Op::Shl(a, b) | Op::ShrU(a, b) => {
                let Op::Const(cv) = g.nodes[b as usize] else { unreachable!() };
                let dst = alloc_v(i);
                let dst_y = match dst { VLoc::Ymm(r) => r, VLoc::Spill(_) => s1 };
                let ra = get_ymm(asm, locs[a as usize].unwrap(), s1);
                match g.nodes[i] {
                    Op::Shl(_, _) => asm.vpsllq_imm(dst_y, ra, (cv & 63) as u8),
                    Op::ShrU(_, _) => asm.vpsrlq_imm(dst_y, ra, (cv & 63) as u8),
                    _ => unreachable!(),
                }
                store_v(asm, dst, dst_y);
                locs[i] = Some(dst);
            }
            Op::Rol(a, b) | Op::Ror(a, b) => {
                let Op::Const(cv) = g.nodes[b as usize] else { unreachable!() };
                let k = (cv & 63) as u8;
                let dst = alloc_v(i);
                let dst_y = match dst { VLoc::Ymm(r) => r, VLoc::Spill(_) => s1 };
                let ra = get_ymm(asm, locs[a as usize].unwrap(), s1);
                let (lsh, rsh) = if matches!(g.nodes[i], Op::Rol(_, _)) {
                    (k, 64 - k)
                } else {
                    (64 - k, k)
                };
                if k == 0 {
                    asm.vmovdqu_rr(dst_y, ra);
                } else {
                    asm.vpsllq_imm(s2, ra, lsh);
                    asm.vpsrlq_imm(s3, ra, rsh);
                    asm.vpor(dst_y, s2, s3);
                }
                store_v(asm, dst, dst_y);
                locs[i] = Some(dst);
            }
            Op::MinS(a, b) | Op::MaxS(a, b) => {
                let dst = alloc_v(i);
                let dst_y = match dst { VLoc::Ymm(r) => r, VLoc::Spill(_) => s1 };
                let ra = get_ymm(asm, locs[a as usize].unwrap(), s1);
                let rb = get_ymm(asm, locs[b as usize].unwrap(), s2);
                asm.vpcmpgtq(s3, ra, rb); // s3 = (ra > rb)
                if matches!(g.nodes[i], Op::MinS(_, _)) {
                    asm.vpblendvb(dst_y, ra, rb, s3);
                } else {
                    asm.vpblendvb(dst_y, rb, ra, s3);
                }
                store_v(asm, dst, dst_y);
                locs[i] = Some(dst);
            }
            Op::Mul(a, b) => {
                // Full exact 4x64-bit multiply via 3x vpmuludq!
                // Special fast path if b is a small constant like 13 -> (a<<3) + (a<<2) + a (4 ops vs 7!)
                let dst = alloc_v(i);
                let dst_y = match dst { VLoc::Ymm(r) => r, VLoc::Spill(_) => s1 };
                let small_c = match (&g.nodes[a as usize], &g.nodes[b as usize]) {
                    (_, Op::Const(c)) if *c == 13 => Some((a, 13i64)),
                    (Op::Const(c), _) if *c == 13 => Some((b, 13i64)),
                    (_, Op::Const(c)) if *c == 5 => Some((a, 5i64)),
                    (Op::Const(c), _) if *c == 5 => Some((b, 5i64)),
                    _ => None,
                };
                if let Some((x_id, c)) = small_c {
                    let rx = get_ymm(asm, locs[x_id as usize].unwrap(), s1);
                    if c == 5 {
                        asm.vpsllq_imm(s2, rx, 2);
                        asm.vpaddq(dst_y, s2, rx);
                    } else if c == 13 {
                        asm.vpsllq_imm(s2, rx, 3);
                        asm.vpsllq_imm(s3, rx, 2);
                        asm.vpaddq(s2, s2, s3);
                        asm.vpaddq(dst_y, s2, rx);
                    }
                } else {
                    let ra = get_ymm(asm, locs[a as usize].unwrap(), s1);
                    let rb = get_ymm(asm, locs[b as usize].unwrap(), s2);
                    // Preserve ra/rb if dst_y aliases them:
                    // s3 = a_hi * b_lo + a_lo * b_hi
                    // Need safe scratch without clobbering ra/rb: spill to [rsp + spill_base - 64]?
                    // Simpler: reserve [rsp + 160] & [rsp + 192] as 2 dedicated vector temp slots!
                    let t_slot0 = 288i32;
                    let t_slot1 = 320i32;
                    asm.vmovdqu_store_ymm(Reg::Rsp, t_slot0, ra);
                    asm.vmovdqu_store_ymm(Reg::Rsp, t_slot1, rb);
                    asm.vpsrlq_imm(s3, ra, 32); // a_hi
                    asm.vpmuludq(s3, s3, rb); // a_hi * b_lo
                    asm.vpsrlq_imm(s2, rb, 32); // b_hi
                    asm.vmovdqu_load_ymm(s1, Reg::Rsp, t_slot0); // ra
                    asm.vpmuludq(s2, s1, s2); // a_lo * b_hi
                    asm.vpaddq(s3, s3, s2);
                    asm.vpsllq_imm(s3, s3, 32);
                    asm.vmovdqu_load_ymm(s2, Reg::Rsp, t_slot1); // rb
                    asm.vpmuludq(s1, s1, s2); // a_lo * b_lo
                    asm.vpaddq(dst_y, s1, s3);
                }
                store_v(asm, dst, dst_y);
                locs[i] = Some(dst);
            }
            Op::MulHiU(a, b) => {
                // Exact 4x(64x64 -> upper 64) unsigned multiply via 4x vpmuludq!
                let dst = alloc_v(i);
                let dst_y = match dst { VLoc::Ymm(r) => r, VLoc::Spill(_) => s1 };
                let ra = get_ymm(asm, locs[a as usize].unwrap(), s1);
                let rb = get_ymm(asm, locs[b as usize].unwrap(), s2);
                // Dedicated temp slots at [rsp + 288..448]:
                // 288=a, 320=b, 352=a_hi, 384=b_hi, 416=p01
                asm.vmovdqu_store_ymm(Reg::Rsp, 288, ra);
                asm.vmovdqu_store_ymm(Reg::Rsp, 320, rb);
                asm.vpsrlq_imm(s3, ra, 32);
                asm.vmovdqu_store_ymm(Reg::Rsp, 352, s3); // a_hi
                asm.vpsrlq_imm(s3, rb, 32);
                asm.vmovdqu_store_ymm(Reg::Rsp, 384, s3); // b_hi

                // p00 = a_lo * b_lo -> s1 = p00 >> 32
                asm.vpmuludq(s1, ra, rb);
                asm.vpsrlq_imm(s1, s1, 32);

                // p01 = a_lo * b_hi -> [416]
                asm.vmovdqu_load_ymm(s2, Reg::Rsp, 288); // a
                asm.vpmuludq(s2, s2, s3); // s3 still holds b_hi!
                asm.vmovdqu_store_ymm(Reg::Rsp, 416, s2);

                // s1 += (p01 & mask32)
                let rmask = get_ymm(asm, mask32_loc.unwrap(), s3);
                asm.vpand(s2, s2, rmask);
                asm.vpaddq(s1, s1, s2);

                // p10 = a_hi * b_lo -> s2
                asm.vmovdqu_load_ymm(s2, Reg::Rsp, 352); // a_hi
                asm.vmovdqu_load_ymm(s3, Reg::Rsp, 320); // b
                asm.vpmuludq(s2, s2, s3); // p10

                // s1 += (p10 & mask32); carry = s1 >> 32
                let rmask2 = get_ymm(asm, mask32_loc.unwrap(), s3);
                asm.vpand(s3, s2, rmask2);
                asm.vpaddq(s1, s1, s3);
                asm.vpsrlq_imm(s1, s1, 32); // mid >> 32

                // s1 += (p10 >> 32)
                asm.vpsrlq_imm(s2, s2, 32);
                asm.vpaddq(s1, s1, s2);

                // s1 += (p01 >> 32)
                asm.vmovdqu_load_ymm(s2, Reg::Rsp, 416);
                asm.vpsrlq_imm(s2, s2, 32);
                asm.vpaddq(s1, s1, s2);

                // p11 = a_hi * b_hi; dst = p11 + s1
                asm.vmovdqu_load_ymm(s2, Reg::Rsp, 352);
                asm.vmovdqu_load_ymm(s3, Reg::Rsp, 384);
                asm.vpmuludq(s2, s2, s3);
                asm.vpaddq(dst_y, s2, s1);

                store_v(asm, dst, dst_y);
                locs[i] = Some(dst);
            }
            _ => unreachable!("unsupported op in AVX2 vectorizer: {:?}", g.nodes[i]),
        }
    }

    locs[g.outputs[0] as usize].unwrap()
}

/// Emit a complete 256-bit AVX2 SIMD `ArrayFold` kernel with scalar cleanup tail!
fn compile_array_fold_avx2(
    g: &Graph,
    init: i64,
    combine: CombineOp,
    schedule: &crate::ir::LoopSchedule,
    caps: CpuCaps,
    record_notes: bool,
) -> Result<JitCode, String> {
    let mut asm = Asm::new(record_notes);
    let unroll = schedule.unroll.clamp(1, 4) as usize; // 1..4 vectors = 4..16 elements per iter!
    let k_accs = (schedule.accumulators.clamp(1, 4) as usize).min(unroll);

    // Stack layout (8 pushes = 64B + 8B ret + 696B = 768B, 16-byte aligned!):
    //   [rsp +   0 .. 120] : scalar tail spill slots + SAVE_SLOT (112)
    //   [rsp + 128 .. 288] : saved XMM6..XMM15 (10 x 16B)
    //   [rsp + 288 .. 448] : dedicated Mul/MulHiU scratch slots (5 x 32B)
    //   [rsp + 448 .. 672] : hoisted constant / DAG YMM spill slots (7 x 32B)
    let callee_saved = [
        Reg::Rbx, Reg::Rbp, Reg::Rsi, Reg::Rdi, Reg::R12, Reg::R13, Reg::R14, Reg::R15,
    ];
    for &r in &callee_saved {
        asm.push(r);
    }
    asm.sub_ri(Reg::Rsp, 696);
    for k in 0..10u8 {
        asm.vmovdqu_store_xmm(Reg::Rsp, 128 + (k as i32) * 16, Ymm(6 + k));
    }

    #[cfg(unix)]
    {
        // Normalize SysV AMD64 args (RDI=ptr, RSI=len, RDX=p0, RCX=p1) -> (RCX, RDX, R8, R9)
        asm.mov_rr(Reg::R9, Reg::Rcx);
        asm.mov_rr(Reg::R8, Reg::Rdx);
        asm.mov_rr(Reg::Rdx, Reg::Rsi);
        asm.mov_rr(Reg::Rcx, Reg::Rdi);
    }

    // Fixed GPRs: RBX = ptr, RSI = end_total, RDI = end_vec, R8 = p0, R9 = p1
    asm.mov_rr(Reg::Rbx, Reg::Rcx);
    asm.lea_sib(Reg::Rsi, Reg::Rbx, Reg::Rdx, 8, 0);

    let elems_per_iter = unroll * 4;
    let mask = !(elems_per_iter as i64 - 1);
    asm.mov_rr(Reg::Rax, Reg::Rdx);
    asm.mov_ri(Reg::Rcx, mask);
    asm.and_rr(Reg::Rax, Reg::Rcx);
    asm.lea_sib(Reg::Rdi, Reg::Rbx, Reg::Rax, 8, 0);

    // Initialize YMM0..YMM(k_accs-1) to combine identity!
    let id_val = combine.identity();
    if id_val == 0 {
        for lane in 0..k_accs {
            asm.vpxor(Ymm(lane as u8), Ymm(lane as u8), Ymm(lane as u8));
        }
    } else {
        asm.mov_ri(Reg::Rax, id_val);
        asm.vmovq_from_gpr(Ymm(0), Reg::Rax);
        asm.vpbroadcastq(Ymm(0), Ymm(0));
        for lane in 1..k_accs {
            asm.vmovdqu_rr(Ymm(lane as u8), Ymm(0));
        }
    }

    // Hoist parameters p0 (Arg 1) and p1 (Arg 2) and unique constants ONCE before loop!
    let mut next_hoist_ymm = k_accs as u8;
    let mut next_hoist_spill = 448i32;

    let mut param_ymms = vec![None; 3];
    if g.nodes.iter().any(|op| matches!(op, Op::Arg(1))) {
        let y = Ymm(next_hoist_ymm);
        next_hoist_ymm += 1;
        asm.vmovq_from_gpr(y, Reg::R8);
        asm.vpbroadcastq(y, y);
        param_ymms[1] = Some(y);
    }
    if g.nodes.iter().any(|op| matches!(op, Op::Arg(2))) {
        let y = Ymm(next_hoist_ymm);
        next_hoist_ymm += 1;
        asm.vmovq_from_gpr(y, Reg::R9);
        asm.vpbroadcastq(y, y);
        param_ymms[2] = Some(y);
    }

    let mut alloc_hoist = |asm: &mut Asm, val_gpr: Reg| -> VLoc {
        if next_hoist_ymm <= 9 {
            let y = Ymm(next_hoist_ymm);
            next_hoist_ymm += 1;
            asm.vmovq_from_gpr(y, val_gpr);
            asm.vpbroadcastq(y, y);
            VLoc::Ymm(y)
        } else {
            let off = next_hoist_spill;
            next_hoist_spill += 32;
            asm.vmovq_from_gpr(Ymm(14), val_gpr);
            asm.vpbroadcastq(Ymm(14), Ymm(14));
            asm.vmovdqu_store_ymm(Reg::Rsp, off, Ymm(14));
            VLoc::Spill(off)
        }
    };

    // Determine which Const nodes are needed as vector values (skip shift counts & select-zero!).
    let mut needed_consts: Vec<i64> = Vec::new();
    let mut need_mask32 = false;
    for op in &g.nodes {
        if matches!(op, Op::MulHiU(_, _)) {
            need_mask32 = true;
        }
        match *op {
            Op::Shl(a, _) | Op::ShrU(a, _) | Op::Rol(a, _) | Op::Ror(a, _) => {
                if let Op::Const(v) = g.nodes[a as usize] {
                    if !needed_consts.contains(&v) {
                        needed_consts.push(v);
                    }
                }
            }
            Op::Select(_, t, e) => {
                if let Op::Const(v) = g.nodes[t as usize] {
                    if !needed_consts.contains(&v) {
                        needed_consts.push(v);
                    }
                }
                if let Op::Const(v) = g.nodes[e as usize] {
                    if v != 0 && !needed_consts.contains(&v) {
                        needed_consts.push(v);
                    }
                }
            }
            Op::Mul(a, b) => {
                let small_5_13 = matches!(g.nodes[a as usize], Op::Const(5 | 13))
                    || matches!(g.nodes[b as usize], Op::Const(5 | 13));
                if !small_5_13 {
                    for c in [a, b] {
                        if let Op::Const(v) = g.nodes[c as usize] {
                            if !needed_consts.contains(&v) {
                                needed_consts.push(v);
                            }
                        }
                    }
                }
            }
            _ => {
                for c in op.children() {
                    if let Op::Const(v) = g.nodes[c as usize] {
                        if !needed_consts.contains(&v) {
                            needed_consts.push(v);
                        }
                    }
                }
            }
        }
    }

    let mut hoisted_consts: HashMap<i64, VLoc> = HashMap::new();
    for v in needed_consts {
        asm.mov_ri(Reg::Rax, v);
        let loc = alloc_hoist(&mut asm, Reg::Rax);
        hoisted_consts.insert(v, loc);
    }
    let mask32_loc = if need_mask32 {
        asm.mov_ri(Reg::Rax, 0xFFFF_FFFFi64);
        Some(alloc_hoist(&mut asm, Reg::Rax))
    } else {
        None
    };

    // Remaining free YMM pool for per-vector DAG evaluation: [next_hoist_ymm .. 12] (13,14,15 are scratch!)
    let x_ymm = Ymm(12);
    let dag_ymm_pool: Vec<Ymm> = (next_hoist_ymm..12).map(Ymm).collect();

    // --- Main AVX2 Vector Loop (4 * unroll elements per iteration!) ---
    asm.cmp_rr(Reg::Rbx, Reg::Rdi);
    let j_skip_main = asm.jcc_placeholder(Cond::Ae);

    let loop_top = asm.code.len();
    if schedule.prefetch_dist > 0 {
        asm.prefetcht0(Reg::Rbx, schedule.prefetch_dist as i32);
    }

    for u in 0..unroll {
        asm.vmovdqu_load_ymm(x_ymm, Reg::Rbx, (u * 32) as i32);
        let res_loc = emit_avx2_dag(
            &mut asm,
            g,
            x_ymm,
            &param_ymms,
            &hoisted_consts,
            mask32_loc,
            &dag_ymm_pool,
            next_hoist_spill,
        );
        let res_y = match res_loc {
            VLoc::Ymm(r) => r,
            VLoc::Spill(off) => {
                asm.vmovdqu_load_ymm(Ymm(14), Reg::Rsp, off);
                Ymm(14)
            }
        };
        emit_avx2_combine_ymm(&mut asm, combine, Ymm((u % k_accs) as u8), res_y, Ymm(15));
    }

    asm.add_ri(Reg::Rbx, (elems_per_iter * 8) as i32);
    asm.cmp_rr(Reg::Rbx, Reg::Rdi);
    asm.jcc_back(Cond::B, loop_top);
    asm.patch_rel32(j_skip_main);

    // --- Horizontal Vector Reduction (4*k_accs lanes -> 1 scalar in R12!) ---
    if k_accs == 4 {
        emit_avx2_combine_ymm(&mut asm, combine, Ymm(0), Ymm(1), Ymm(15));
        emit_avx2_combine_ymm(&mut asm, combine, Ymm(2), Ymm(3), Ymm(15));
        emit_avx2_combine_ymm(&mut asm, combine, Ymm(0), Ymm(2), Ymm(15));
    } else {
        for lane in 1..k_accs {
            emit_avx2_combine_ymm(&mut asm, combine, Ymm(0), Ymm(lane as u8), Ymm(15));
        }
    }
    asm.vextracti128(Ymm(1), Ymm(0), 1);
    emit_avx2_combine_xmm(&mut asm, combine, Ymm(0), Ymm(1), Ymm(15));
    asm.vpsrldq_xmm(Ymm(1), Ymm(0), 8);
    emit_avx2_combine_xmm(&mut asm, combine, Ymm(0), Ymm(1), Ymm(15));
    asm.vmovq_to_gpr(Reg::R12, Ymm(0));
    if init != combine.identity() {
        asm.mov_ri(Reg::Rax, init);
        emit_combine(&mut asm, combine, Reg::R12, Reg::Rax);
    }

    // --- Scalar Cleanup Tail Loop for remaining len % (4 * unroll) elements ---
    let scalar_pool = [Reg::R10, Reg::R11, Reg::Rbp, Reg::R13, Reg::R14, Reg::R15];
    asm.cmp_rr(Reg::Rbx, Reg::Rsi);
    let j_skip_tail = asm.jcc_placeholder(Cond::Ae);
    let tail_top = asm.code.len();
    asm.load64(Reg::Rcx, Reg::Rbx, 0);
    let (outs, _) = emit_dag(
        &mut asm,
        g,
        &[Reg::Rcx, Reg::R8, Reg::R9],
        &scalar_pool,
        caps,
        schedule.use_bmi,
        schedule.use_lea,
    );
    match outs[0] {
        Loc::Reg(r) => emit_combine(&mut asm, combine, Reg::R12, r),
        Loc::Spill(off) => {
            asm.load64(Reg::Rax, Reg::Rsp, off);
            emit_combine(&mut asm, combine, Reg::R12, Reg::Rax);
        }
    }
    asm.add_ri(Reg::Rbx, 8);
    asm.cmp_rr(Reg::Rbx, Reg::Rsi);
    asm.jcc_back(Cond::B, tail_top);
    asm.patch_rel32(j_skip_tail);

    asm.mov_rr(Reg::Rax, Reg::R12);

    // Restore XMM6..XMM15 + VZEROUPPER + GPRs + RET
    for k in 0..10u8 {
        asm.vmovdqu_load_xmm(Ymm(6 + k), Reg::Rsp, 128 + (k as i32) * 16);
    }
    asm.vzeroupper();
    asm.add_ri(Reg::Rsp, 696);
    for &r in callee_saved.iter().rev() {
        asm.pop(r);
    }
    asm.ret();

    JitCode::from_bytes(asm.code, asm.notes)
}

/// Compile any NOEMA Program directly into W^X native x86-64 machine code!
/// Automatically uses zero-overhead leaf ABI (ZERO stack pushes/pops!) whenever possible,
/// and 256-bit AVX2 SIMD vectorization when enabled in `LoopSchedule`.
pub fn compile_program(prog: &Program, record_notes: bool) -> Result<JitCode, String> {
    prog.validate()?;
    let caps = CpuCaps::detect();
    let g = prog.graph.compact();

    match &prog.kind {
        // --- ZERO-OVERHEAD LEAF SCALAR CODEGEN ---
        ProgramKind::Scalar => {
            #[cfg(windows)]
            const ABI_ARGS: [Reg; 4] = [Reg::Rcx, Reg::Rdx, Reg::R8, Reg::R9];
            #[cfg(unix)]
            const ABI_ARGS: [Reg; 4] = [Reg::Rdi, Reg::Rsi, Reg::Rdx, Reg::Rcx];

            let needs_special = g.nodes.iter().any(|op| {
                matches!(op, Op::MulHiU(_, _) | Op::UDiv(_, _) | Op::URem(_, _))
            });
            let arity = (g.arity as usize).min(4);

            // Fast Leaf Path: try purely volatile registers (ZERO push/pop, ZERO stack frame!).
            if !needs_special && arity <= 3 {
                let mut leaf = Asm::new(record_notes);
                let arg_dest = [Reg::R8, Reg::R9, Reg::R10];
                // Move incoming ABI args -> (R8, R9, R10) safely in reverse order (zero clobber on Win64 & SysV!).
                for k in (0..arity).rev() {
                    leaf.mov_rr(arg_dest[k], ABI_ARGS[k]);
                }
                let mut vol_pool = vec![Reg::R11, Reg::Rcx];
                #[cfg(unix)]
                {
                    vol_pool.push(Reg::Rdi);
                    vol_pool.push(Reg::Rsi);
                }
                for k in arity..3 {
                    vol_pool.push(arg_dest[k]);
                }
                let (outs, used_stack) =
                    emit_dag(&mut leaf, &g, &arg_dest[..arity], &vol_pool, caps, true, true);
                if !used_stack {
                    match outs[0] {
                        Loc::Reg(r) => leaf.mov_rr(Reg::Rax, r),
                        Loc::Spill(_) => unreachable!(),
                    }
                    leaf.ret();
                    return JitCode::from_bytes(leaf.code, leaf.notes);
                }
            }

            // Full Frame Fallback (handles arbitrary complexity, spills, MUL/DIV).
            let mut asm = Asm::new(record_notes);
            let callee_saved = [
                Reg::Rbx, Reg::Rbp, Reg::Rsi, Reg::Rdi, Reg::R12, Reg::R13, Reg::R14, Reg::R15,
            ];
            for &r in &callee_saved {
                asm.push(r);
            }
            asm.sub_ri(Reg::Rsp, 1032); // 16B aligned (64+8+1032=1104); 128 spill slots + SAVE_SLOT(0)
            let arg_dest = [Reg::R12, Reg::R13, Reg::R14, Reg::R15];
            for k in 0..arity {
                asm.mov_rr(arg_dest[k], ABI_ARGS[k]);
            }
            let mut pool = vec![Reg::Rbx, Reg::Rbp, Reg::Rsi, Reg::Rdi, Reg::R8, Reg::R9, Reg::R10, Reg::R11];
            for k in arity..4 {
                pool.push(arg_dest[k]);
            }
            let (outs, _) = emit_dag(&mut asm, &g, &arg_dest[..arity], &pool, caps, true, true);
            match outs[0] {
                Loc::Reg(r) => asm.mov_rr(Reg::Rax, r),
                Loc::Spill(off) => asm.load64(Reg::Rax, Reg::Rsp, off),
            }
            asm.add_ri(Reg::Rsp, 1032);
            for &r in callee_saved.iter().rev() {
                asm.pop(r);
            }
            asm.ret();
            JitCode::from_bytes(asm.code, asm.notes)
        }

        // --- ZERO-OVERHEAD LEAF IN-PLACE REGISTER SORTING NETWORK ---
        ProgramKind::InPlaceTuple { len } => {
            #[cfg(windows)]
            const PTR_ARG: Reg = Reg::Rcx;
            #[cfg(unix)]
            const PTR_ARG: Reg = Reg::Rdi;

            let n = *len as usize;
            let mut asm = Asm::new(record_notes);
            if is_pure_compare_exchange_network(&g) && n <= 12 {
                // Prioritize ALL volatile registers FIRST while keeping base ptr in PTR_ARG and scratch in RAX!
                #[cfg(windows)]
                let ordered_regs = [
                    Reg::R8, Reg::R9, Reg::R10, Reg::R11, Reg::Rdx, // 5 volatile on Win64
                    Reg::Rbx, Reg::Rsi, Reg::Rdi, Reg::Rbp, Reg::R12, Reg::R13, Reg::R14,
                ];
                #[cfg(unix)]
                let ordered_regs = [
                    Reg::R8, Reg::R9, Reg::R10, Reg::R11, Reg::Rdx, Reg::Rsi, Reg::Rcx, // 7 volatile on SysV!
                    Reg::Rbx, Reg::Rbp, Reg::R12, Reg::R13, Reg::R14,
                ];
                #[cfg(windows)]
                let is_vol = |r: &Reg| matches!(r, Reg::R8 | Reg::R9 | Reg::R10 | Reg::R11 | Reg::Rdx);
                #[cfg(unix)]
                let is_vol = |r: &Reg| matches!(r, Reg::R8 | Reg::R9 | Reg::R10 | Reg::R11 | Reg::Rdx | Reg::Rsi | Reg::Rcx);

                let saved: Vec<Reg> = ordered_regs[..n]
                    .iter()
                    .copied()
                    .filter(|r| !is_vol(r))
                    .collect();
                for &r in &saved {
                    asm.push(r);
                }
                for k in 0..n {
                    asm.load64(ordered_regs[k], PTR_ARG, (k * 8) as i32);
                }
                emit_fused_sort_network(&mut asm, &g, &ordered_regs[..n]);
                for k in 0..n {
                    asm.store64(PTR_ARG, (k * 8) as i32, ordered_regs[k]);
                }
                for &r in saved.iter().rev() {
                    asm.pop(r);
                }
                asm.ret();
                return JitCode::from_bytes(asm.code, asm.notes);
            }

            // General InPlaceTuple fallback
            let callee_saved = [
                Reg::Rbx, Reg::Rbp, Reg::Rsi, Reg::Rdi, Reg::R12, Reg::R13, Reg::R14, Reg::R15,
            ];
            for &r in &callee_saved {
                asm.push(r);
            }
            asm.sub_ri(Reg::Rsp, 1032);
            asm.mov_rr(Reg::Rbp, PTR_ARG);
            let tuple_regs = [
                Reg::R8, Reg::R9, Reg::R10, Reg::R11, Reg::R12, Reg::R13, Reg::R14, Reg::R15,
                Reg::Rbx, Reg::Rsi, Reg::Rdi,
            ];
            for k in 0..n {
                asm.load64(tuple_regs[k], Reg::Rbp, (k * 8) as i32);
            }
            let pool: Vec<Reg> = tuple_regs[n..].to_vec();
            let (outs, _) = emit_dag(&mut asm, &g, &tuple_regs[..n], &pool, caps, true, true);
            for (k, loc) in outs.iter().enumerate() {
                match *loc {
                    Loc::Reg(r) => asm.store64(Reg::Rbp, (k * 8) as i32, r),
                    Loc::Spill(off) => {
                        asm.load64(Reg::Rax, Reg::Rsp, off);
                        asm.store64(Reg::Rbp, (k * 8) as i32, Reg::Rax);
                    }
                }
            }
            asm.add_ri(Reg::Rsp, 1032);
            for &r in callee_saved.iter().rev() {
                asm.pop(r);
            }
            asm.ret();
            JitCode::from_bytes(asm.code, asm.notes)
        }

        // --- RVSDG ARRAY FOLD (AVX2 256-BIT SIMD OR MULTI-ACCUMULATOR SCALAR) ---
        ProgramKind::ArrayFold {
            init,
            combine,
            schedule,
        } => {
            if schedule.vectorize_avx2 && caps.avx2 && is_avx2_vectorizable(&g) {
                return compile_array_fold_avx2(&g, *init, *combine, schedule, caps, record_notes);
            }

            let mut asm = Asm::new(record_notes);
            let callee_saved = [
                Reg::Rbx, Reg::Rbp, Reg::Rsi, Reg::Rdi, Reg::R12, Reg::R13, Reg::R14, Reg::R15,
            ];
            for &r in &callee_saved {
                asm.push(r);
            }
            asm.sub_ri(Reg::Rsp, 1032);

            #[cfg(unix)]
            {
                // Normalize SysV AMD64 args (RDI=ptr, RSI=len, RDX=p0, RCX=p1) -> (RCX, RDX, R8, R9)
                asm.mov_rr(Reg::R9, Reg::Rcx);
                asm.mov_rr(Reg::R8, Reg::Rdx);
                asm.mov_rr(Reg::Rdx, Reg::Rsi);
                asm.mov_rr(Reg::Rcx, Reg::Rdi);
            }

            let unroll = schedule.unroll.clamp(1, 8) as usize;
            let k_accs = (schedule.accumulators.clamp(1, 4) as usize).min(unroll);
            let acc_regs = [Reg::R12, Reg::R13, Reg::R14, Reg::R15];

            asm.mov_rr(Reg::Rbx, Reg::Rcx);
            asm.lea_sib(Reg::Rsi, Reg::Rbx, Reg::Rdx, 8, 0);

            asm.mov_ri(acc_regs[0], *init);
            for lane in 1..k_accs {
                asm.mov_ri(acc_regs[lane], combine.identity());
            }

            let mask = !(unroll as i64 - 1);
            asm.mov_rr(Reg::Rax, Reg::Rdx);
            if unroll > 1 {
                asm.mov_ri(Reg::Rcx, mask);
                asm.and_rr(Reg::Rax, Reg::Rcx);
            }
            asm.lea_sib(Reg::Rdi, Reg::Rbx, Reg::Rax, 8, 0);

            let mut dag_pool = vec![Reg::R10, Reg::R11, Reg::Rbp];
            for lane in k_accs..4 {
                dag_pool.push(acc_regs[lane]);
            }

            asm.cmp_rr(Reg::Rbx, Reg::Rdi);
            let j_skip_main = asm.jcc_placeholder(Cond::Ae);

            let loop_top = asm.code.len();
            if schedule.prefetch_dist > 0 {
                asm.prefetcht0(Reg::Rbx, schedule.prefetch_dist as i32);
            }

            for u in 0..unroll {
                asm.load64(Reg::Rcx, Reg::Rbx, (u * 8) as i32);
                let (outs, _) = emit_dag(
                    &mut asm,
                    &g,
                    &[Reg::Rcx, Reg::R8, Reg::R9],
                    &dag_pool,
                    caps,
                    schedule.use_bmi,
                    schedule.use_lea,
                );
                let acc = acc_regs[u % k_accs];
                match outs[0] {
                    Loc::Reg(r) => emit_combine(&mut asm, *combine, acc, r),
                    Loc::Spill(off) => {
                        asm.load64(Reg::Rax, Reg::Rsp, off);
                        emit_combine(&mut asm, *combine, acc, Reg::Rax);
                    }
                }
            }

            asm.add_ri(Reg::Rbx, (unroll * 8) as i32);
            asm.cmp_rr(Reg::Rbx, Reg::Rdi);
            asm.jcc_back(Cond::B, loop_top);
            asm.patch_rel32(j_skip_main);

            if unroll > 1 {
                asm.cmp_rr(Reg::Rbx, Reg::Rsi);
                let j_skip_tail = asm.jcc_placeholder(Cond::Ae);
                let tail_top = asm.code.len();
                asm.load64(Reg::Rcx, Reg::Rbx, 0);
                let (outs, _) = emit_dag(
                    &mut asm,
                    &g,
                    &[Reg::Rcx, Reg::R8, Reg::R9],
                    &dag_pool,
                    caps,
                    schedule.use_bmi,
                    schedule.use_lea,
                );
                match outs[0] {
                    Loc::Reg(r) => emit_combine(&mut asm, *combine, acc_regs[0], r),
                    Loc::Spill(off) => {
                        asm.load64(Reg::Rax, Reg::Rsp, off);
                        emit_combine(&mut asm, *combine, acc_regs[0], Reg::Rax);
                    }
                }
                asm.add_ri(Reg::Rbx, 8);
                asm.cmp_rr(Reg::Rbx, Reg::Rsi);
                asm.jcc_back(Cond::B, tail_top);
                asm.patch_rel32(j_skip_tail);
            }

            if k_accs == 4 {
                emit_combine(&mut asm, *combine, acc_regs[0], acc_regs[1]);
                emit_combine(&mut asm, *combine, acc_regs[2], acc_regs[3]);
                emit_combine(&mut asm, *combine, acc_regs[0], acc_regs[2]);
            } else {
                for lane in 1..k_accs {
                    emit_combine(&mut asm, *combine, acc_regs[0], acc_regs[lane]);
                }
            }
            asm.mov_rr(Reg::Rax, acc_regs[0]);
            asm.add_ri(Reg::Rsp, 1032);
            for &r in callee_saved.iter().rev() {
                asm.pop(r);
            }
            asm.ret();
            JitCode::from_bytes(asm.code, asm.notes)
        }

        // --- RVSDG SEQUENTIAL STATEFUL SCAN ---
        ProgramKind::ArrayScan { schedule } => {
            let mut asm = Asm::new(record_notes);
            let callee_saved = [
                Reg::Rbx, Reg::Rbp, Reg::Rsi, Reg::Rdi, Reg::R12, Reg::R13, Reg::R14, Reg::R15,
            ];
            for &r in &callee_saved {
                asm.push(r);
            }
            asm.sub_ri(Reg::Rsp, 1032);

            #[cfg(unix)]
            {
                // Normalize SysV AMD64 args (RDI=ptr, RSI=len, RDX=init, RCX=p0) -> (RCX, RDX, R8, R9)
                asm.mov_rr(Reg::R9, Reg::Rcx);
                asm.mov_rr(Reg::R8, Reg::Rdx);
                asm.mov_rr(Reg::Rdx, Reg::Rsi);
                asm.mov_rr(Reg::Rcx, Reg::Rdi);
            }

            let unroll = schedule.unroll.clamp(1, 4) as usize;
            asm.mov_rr(Reg::Rbx, Reg::Rcx);
            asm.lea_sib(Reg::Rsi, Reg::Rbx, Reg::Rdx, 8, 0);
            asm.mov_rr(Reg::R12, Reg::R8);

            let mask = !(unroll as i64 - 1);
            asm.mov_rr(Reg::Rax, Reg::Rdx);
            if unroll > 1 {
                asm.mov_ri(Reg::Rcx, mask);
                asm.and_rr(Reg::Rax, Reg::Rcx);
            }
            asm.lea_sib(Reg::Rdi, Reg::Rbx, Reg::Rax, 8, 0);

            let dag_pool = [Reg::R8, Reg::R10, Reg::R11, Reg::R13, Reg::R14, Reg::R15, Reg::Rbp];

            asm.cmp_rr(Reg::Rbx, Reg::Rdi);
            let j_skip_main = asm.jcc_placeholder(Cond::Ae);
            let loop_top = asm.code.len();
            if schedule.prefetch_dist > 0 {
                asm.prefetcht0(Reg::Rbx, schedule.prefetch_dist as i32);
            }
            for u in 0..unroll {
                asm.load64(Reg::Rcx, Reg::Rbx, (u * 8) as i32);
                let (outs, _) = emit_dag(
                    &mut asm,
                    &g,
                    &[Reg::R12, Reg::Rcx, Reg::R9],
                    &dag_pool,
                    caps,
                    schedule.use_bmi,
                    schedule.use_lea,
                );
                match outs[0] {
                    Loc::Reg(r) => asm.mov_rr(Reg::R12, r),
                    Loc::Spill(off) => asm.load64(Reg::R12, Reg::Rsp, off),
                }
            }
            asm.add_ri(Reg::Rbx, (unroll * 8) as i32);
            asm.cmp_rr(Reg::Rbx, Reg::Rdi);
            asm.jcc_back(Cond::B, loop_top);
            asm.patch_rel32(j_skip_main);

            if unroll > 1 {
                asm.cmp_rr(Reg::Rbx, Reg::Rsi);
                let j_skip_tail = asm.jcc_placeholder(Cond::Ae);
                let tail_top = asm.code.len();
                asm.load64(Reg::Rcx, Reg::Rbx, 0);
                let (outs, _) = emit_dag(
                    &mut asm,
                    &g,
                    &[Reg::R12, Reg::Rcx, Reg::R9],
                    &dag_pool,
                    caps,
                    schedule.use_bmi,
                    schedule.use_lea,
                );
                match outs[0] {
                    Loc::Reg(r) => asm.mov_rr(Reg::R12, r),
                    Loc::Spill(off) => asm.load64(Reg::R12, Reg::Rsp, off),
                }
                asm.add_ri(Reg::Rbx, 8);
                asm.cmp_rr(Reg::Rbx, Reg::Rsi);
                asm.jcc_back(Cond::B, tail_top);
                asm.patch_rel32(j_skip_tail);
            }
            asm.mov_rr(Reg::Rax, Reg::R12);
            asm.add_ri(Reg::Rsp, 1032);
            for &r in callee_saved.iter().rev() {
                asm.pop(r);
            }
            asm.ret();
            JitCode::from_bytes(asm.code, asm.notes)
        }

        // --- REAL-WORLD KILLER WEDGE A: AVX2 32-BYTE/ITER BYTE-STREAM SCANNING ---
        ProgramKind::ByteScan { mode, schedule } => {
            compile_byte_scan(*mode, schedule, caps, record_notes)
        }

        // --- REAL-WORLD KILLER WEDGE B: OVERFLOW-FREE AVX2 QUANTIZED INT8 AI DOT PRODUCT ---
        ProgramKind::DotI8 { schedule } => compile_dot_i8(schedule, caps, record_notes),

        // --- STEP 3: FUSED IEEE-754 F32 AVX2 + FMA3 ELEMENTWISE ARRAY MAP (8x f32/YMM!) ---
        ProgramKind::ArrayMapF32 { schedule } => compile_array_map_f32(&g, schedule, caps, record_notes),

        // --- STEP 4: STATICALLY PROVED BRANCHLESS STREAM COMPACTION (`ArrayFilter`) ---
        ProgramKind::ArrayFilter { schedule } => compile_array_filter(&g, schedule, caps, record_notes),
    }
}

/// Compile a statically-proved memory-safe branchless `ArrayFilter` kernel!
/// Signature: `extern "C" fn(in_ptr: *const i64, out_ptr: *mut i64, len: usize, p0: i64) -> usize`.
/// Uses speculative in-bounds write `[out_ptr] = x` followed by branchless `out_ptr += (pred != 0) * 8`,
/// achieving ZERO data-dependent branch mispredictions while statically guaranteeing `0 <= w <= i < len`!
fn compile_array_filter(
    g: &Graph,
    schedule: &LoopSchedule,
    caps: CpuCaps,
    record_notes: bool,
) -> Result<JitCode, String> {
    let mut asm = Asm::new(record_notes);
    let callee_saved = [Reg::Rbx, Reg::Rbp, Reg::Rsi, Reg::Rdi, Reg::R12, Reg::R13, Reg::R14, Reg::R15];
    for &r in &callee_saved {
        asm.push(r);
    }
    asm.sub_ri(Reg::Rsp, 1032);

    #[cfg(unix)]
    {
        // Normalize SysV AMD64 (RDI=in, RSI=out, RDX=len, RCX=p0) -> (RCX, RDX, R8, R9)
        asm.mov_rr(Reg::R9, Reg::Rcx);
        asm.mov_rr(Reg::R8, Reg::Rdx);
        asm.mov_rr(Reg::Rdx, Reg::Rsi);
        asm.mov_rr(Reg::Rcx, Reg::Rdi);
    }

    // RBX = in_cursor, RSI = in_end, RDI = out_cursor, R12 = out_start, R8 = p0, R9 = x
    asm.mov_rr(Reg::Rbx, Reg::Rcx);
    asm.lea_sib(Reg::Rsi, Reg::Rbx, Reg::R8, 8, 0);
    asm.mov_rr(Reg::Rdi, Reg::Rdx);
    asm.mov_rr(Reg::R12, Reg::Rdx);
    asm.mov_rr(Reg::R8, Reg::R9); // p0 -> R8

    let dag_pool = [Reg::R10, Reg::R11, Reg::R13, Reg::R14, Reg::R15, Reg::Rbp];

    asm.cmp_rr(Reg::Rbx, Reg::Rsi);
    let j_done = asm.jcc_placeholder(Cond::Ae);

    let loop_top = asm.code.len();
    if schedule.prefetch_dist > 0 {
        asm.prefetcht0(Reg::Rbx, schedule.prefetch_dist as i32);
    }
    asm.load64(Reg::R9, Reg::Rbx, 0); // x = *in_cursor
    let (outs, _) = emit_dag(
        &mut asm,
        g,
        &[Reg::R9, Reg::R8],
        &dag_pool,
        caps,
        schedule.use_bmi,
        schedule.use_lea,
    );
    // Speculative store BEFORE conditional pointer advance: statically proved 0 <= w <= i < len <= out_cap!
    asm.store64(Reg::Rdi, 0, Reg::R9);
    match outs[0] {
        Loc::Reg(r) => asm.test_rr(r, r),
        Loc::Spill(off) => {
            asm.load64(Reg::Rax, Reg::Rsp, off);
            asm.test_rr(Reg::Rax, Reg::Rax);
        }
    }
    asm.setcc_zext(Cond::Ne, Reg::Rax);
    asm.lea_sib(Reg::Rdi, Reg::Rdi, Reg::Rax, 8, 0); // ZERO-BRANCH pointer advance!
    asm.add_ri(Reg::Rbx, 8);
    asm.cmp_rr(Reg::Rbx, Reg::Rsi);
    asm.jcc_back(Cond::B, loop_top);
    asm.patch_rel32(j_done);

    // Return count = (out_cursor - out_start) >> 3
    asm.mov_rr(Reg::Rax, Reg::Rdi);
    asm.sub_rr(Reg::Rax, Reg::R12);
    asm.shift_imm(5, "shr", Reg::Rax, 3);

    asm.add_ri(Reg::Rsp, 1032);
    for &r in callee_saved.iter().rev() {
        asm.pop(r);
    }
    asm.ret();
    JitCode::from_bytes(asm.code, asm.notes)
}

/// Compile ANY fused `ArrayMapF32` `.nma` DAG into 256-bit AVX2 + FMA3 native x86-64 machine code!
/// Signature: `extern "C" fn(in_ptr: *const f32, out_ptr: *mut f32, len: usize, p0: f32)`.
fn compile_array_map_f32(
    g: &Graph,
    schedule: &LoopSchedule,
    caps: CpuCaps,
    record_notes: bool,
) -> Result<JitCode, String> {
    let mut asm = Asm::new(record_notes);
    let use_avx2 = caps.avx2;
    let use_fma = caps.fma3;

    // Normalize ABI FIRST while XMM0/XMM3 hold `p0` before any save/clobber!
    // Win64: RCX=in, RDX=out, R8=len, XMM3=p0
    // SysV : RDI=in, RSI=out, RDX=len, XMM0=p0
    let callee_saved = [Reg::Rbx, Reg::Rbp, Reg::Rsi, Reg::Rdi, Reg::R12, Reg::R13, Reg::R14, Reg::R15];
    for &r in &callee_saved {
        asm.push(r);
    }
    // Frame = 1032 bytes (64+8+1032 = 1104, 16-byte aligned!):
    //   [rsp +   0 .. 160] : saved XMM6..XMM15
    //   [rsp + 160 .. 480] : hoisted FConst / abs_mask / neg_mask spills (10 x 32B)
    //   [rsp + 480 .. 1024]: per-node YMM spill slots (17 x 32B)
    asm.sub_ri(Reg::Rsp, 1032);
    for k in 0..10u8 {
        asm.vmovdqu_store_xmm(Reg::Rsp, (k as i32) * 16, Ymm(6 + k));
    }

    #[cfg(windows)]
    {
        asm.vbroadcastss(Ymm(0), Ymm(3)); // YMM0 = broadcast(p0)
    }
    #[cfg(unix)]
    {
        asm.vbroadcastss(Ymm(0), Ymm(0)); // YMM0 = broadcast(p0)
        asm.mov_rr(Reg::R8, Reg::Rdx);
        asm.mov_rr(Reg::Rdx, Reg::Rsi);
        asm.mov_rr(Reg::Rcx, Reg::Rdi);
    }

    // RBX = in_ptr, RSI = out_ptr, RDI = len
    asm.mov_rr(Reg::Rbx, Reg::Rcx);
    asm.mov_rr(Reg::Rsi, Reg::Rdx);
    asm.mov_rr(Reg::Rdi, Reg::R8);

    // Hoist unique FConst values + abs/neg bitmasks into YMM1..YMM7 (overflow -> stack [160..480])
    let mut next_hoist_y = 1u8;
    let mut next_hoist_sp = 160i32;
    let mut hoist_f32_bits = |asm: &mut Asm, bits: u32| -> VLoc {
        asm.mov_ri(Reg::Rax, bits as i64);
        if next_hoist_y <= 7 {
            let y = Ymm(next_hoist_y);
            next_hoist_y += 1;
            asm.vmovd_from_gpr(y, Reg::Rax);
            asm.vbroadcastss(y, y);
            VLoc::Ymm(y)
        } else {
            let off = next_hoist_sp;
            next_hoist_sp += 32;
            asm.vmovd_from_gpr(Ymm(14), Reg::Rax);
            asm.vbroadcastss(Ymm(14), Ymm(14));
            asm.vmovups_store_ymm(Reg::Rsp, off, Ymm(14));
            VLoc::Spill(off)
        }
    };

    let mut const_locs: HashMap<u32, VLoc> = HashMap::new();
    let mut need_abs = false;
    let mut need_neg = false;
    for op in &g.nodes {
        match *op {
            Op::FConst(b) => {
                if !const_locs.contains_key(&b) {
                    let loc = hoist_f32_bits(&mut asm, b);
                    const_locs.insert(b, loc);
                }
            }
            Op::FAbs(_) => need_abs = true,
            Op::FNeg(_) => need_neg = true,
            _ => {}
        }
    }
    let abs_loc = if need_abs { Some(hoist_f32_bits(&mut asm, 0x7FFF_FFFF)) } else { None };
    let neg_loc = if need_neg { Some(hoist_f32_bits(&mut asm, 0x8000_0000)) } else { None };

    // Scratch YMMs: YMM13, YMM14, YMM15; input x in YMM12; DAG alloc pool = [next_hoist_y .. 12]
    let x_ymm = Ymm(12);
    let dag_pool: Vec<Ymm> = (next_hoist_y..12).map(Ymm).collect();

    let emit_f32_dag = |asm: &mut Asm, vec8: bool| -> Ymm {
        let n = g.nodes.len();
        let mut last_use = vec![0usize; n];
        for (i, op) in g.nodes.iter().enumerate() {
            for c in op.children() {
                last_use[c as usize] = i;
            }
        }
        for &o in &g.outputs {
            last_use[o as usize] = n;
        }
        let mut locs: Vec<Option<VLoc>> = vec![None; n];
        let mut free: Vec<Ymm> = dag_pool.iter().rev().copied().collect();
        let mut active: Vec<(usize, Ymm)> = Vec::new();
        let mut sp = 480i32;

        let s1 = Ymm(13);
        let s2 = Ymm(14);
        let s3 = Ymm(15);

        let load_v = |asm: &mut Asm, loc: VLoc, scratch: Ymm| -> Ymm {
            match loc {
                VLoc::Ymm(y) => y,
                VLoc::Spill(off) => {
                    asm.vmovups_load_ymm(scratch, Reg::Rsp, off);
                    scratch
                }
            }
        };

        for (i, op) in g.nodes.iter().enumerate() {
            let mut idx = 0;
            while idx < active.len() {
                let (owner, r) = active[idx];
                if last_use[owner] < i {
                    active.swap_remove(idx);
                    free.push(r);
                } else {
                    idx += 1;
                }
            }
            let alloc = |free: &mut Vec<Ymm>, active: &mut Vec<(usize, Ymm)>, sp: &mut i32| -> VLoc {
                if let Some(r) = free.pop() {
                    active.push((i, r));
                    VLoc::Ymm(r)
                } else {
                    let off = *sp;
                    *sp += 32;
                    VLoc::Spill(off)
                }
            };
            let store_v = |asm: &mut Asm, dst: VLoc, src: Ymm| {
                if let VLoc::Spill(off) = dst {
                    asm.vmovups_store_ymm(Reg::Rsp, off, src);
                }
            };

            match *op {
                Op::Arg(0) => locs[i] = Some(VLoc::Ymm(x_ymm)),
                Op::Arg(1) => locs[i] = Some(VLoc::Ymm(Ymm(0))),
                Op::FConst(b) => locs[i] = Some(const_locs[&b]),
                Op::FNeg(a) => {
                    let dst = alloc(&mut free, &mut active, &mut sp);
                    let dy = match dst { VLoc::Ymm(r) => r, VLoc::Spill(_) => s1 };
                    let ra = load_v(asm, locs[a as usize].unwrap(), s1);
                    let rm = load_v(asm, neg_loc.unwrap(), s2);
                    asm.vxorps_l(vec8, dy, ra, rm);
                    store_v(asm, dst, dy);
                    locs[i] = Some(dst);
                }
                Op::FAbs(a) => {
                    let dst = alloc(&mut free, &mut active, &mut sp);
                    let dy = match dst { VLoc::Ymm(r) => r, VLoc::Spill(_) => s1 };
                    let ra = load_v(asm, locs[a as usize].unwrap(), s1);
                    let rm = load_v(asm, abs_loc.unwrap(), s2);
                    asm.vandps_l(vec8, dy, ra, rm);
                    store_v(asm, dst, dy);
                    locs[i] = Some(dst);
                }
                Op::FSqrt(a) => {
                    let dst = alloc(&mut free, &mut active, &mut sp);
                    let dy = match dst { VLoc::Ymm(r) => r, VLoc::Spill(_) => s1 };
                    let ra = load_v(asm, locs[a as usize].unwrap(), s1);
                    asm.vsqrtps_or_ss(vec8, dy, ra);
                    store_v(asm, dst, dy);
                    locs[i] = Some(dst);
                }
                Op::FAdd(a, b) | Op::FSub(a, b) | Op::FMul(a, b) | Op::FDiv(a, b) | Op::FMin(a, b) | Op::FMax(a, b) => {
                    let dst = alloc(&mut free, &mut active, &mut sp);
                    let dy = match dst { VLoc::Ymm(r) => r, VLoc::Spill(_) => s1 };
                    let ra = load_v(asm, locs[a as usize].unwrap(), s1);
                    let rb = load_v(asm, locs[b as usize].unwrap(), s2);
                    match *op {
                        Op::FAdd(_, _) => asm.vaddps_or_ss(vec8, dy, ra, rb),
                        Op::FSub(_, _) => asm.vsubps_or_ss(vec8, dy, ra, rb),
                        Op::FMul(_, _) => asm.vmulps_or_ss(vec8, dy, ra, rb),
                        Op::FDiv(_, _) => asm.vdivps_or_ss(vec8, dy, ra, rb),
                        Op::FMin(_, _) => asm.vminps_or_ss(vec8, dy, ra, rb),
                        Op::FMax(_, _) => asm.vmaxps_or_ss(vec8, dy, ra, rb),
                        _ => unreachable!(),
                    }
                    store_v(asm, dst, dy);
                    locs[i] = Some(dst);
                }
                Op::FFma(a, b, c) => {
                    let dst = alloc(&mut free, &mut active, &mut sp);
                    let dy = match dst { VLoc::Ymm(r) => r, VLoc::Spill(_) => s3 };
                    let ra = load_v(asm, locs[a as usize].unwrap(), s1);
                    let rb = load_v(asm, locs[b as usize].unwrap(), s2);
                    let rc = load_v(asm, locs[c as usize].unwrap(), s3);
                    if use_fma {
                        // Avoid clobbering ra/rb if dy == ra or dy == rb by computing into s3 first when aliasing!
                        let target = if dy == ra || dy == rb { s3 } else { dy };
                        asm.vmovdqu_rr(target, rc);
                        asm.vfmadd231ps_or_ss(vec8, target, ra, rb);
                        if target != dy {
                            asm.vmovdqu_rr(dy, target);
                        }
                    } else {
                        asm.vmulps_or_ss(vec8, s3, ra, rb);
                        asm.vaddps_or_ss(vec8, dy, s3, rc);
                    }
                    store_v(asm, dst, dy);
                    locs[i] = Some(dst);
                }
                _ => panic!("non-f32 op in ArrayMapF32"),
            }
        }
        load_v(asm, locs[g.outputs[0] as usize].unwrap(), s1)
    };

    // Main AVX2/FMA3 vector loop (8 * unroll f32 elements per iteration!)
    if use_avx2 {
        let unroll = schedule.unroll.clamp(1, 4) as usize;
        let step = unroll * 8;
        asm.cmp_ri(Reg::Rdi, step as i32);
        let j_skip_vec = asm.jcc_placeholder(Cond::B);
        let vloop = asm.code.len();
        if schedule.prefetch_dist > 0 {
            asm.prefetcht0(Reg::Rbx, schedule.prefetch_dist as i32);
        }
        for u in 0..unroll {
            let off = (u * 32) as i32;
            asm.vmovups_load_ymm(x_ymm, Reg::Rbx, off);
            let out_y = emit_f32_dag(&mut asm, true);
            asm.vmovups_store_ymm(Reg::Rsi, off, out_y);
        }
        asm.add_ri(Reg::Rbx, (step * 4) as i32);
        asm.add_ri(Reg::Rsi, (step * 4) as i32);
        asm.sub_ri(Reg::Rdi, step as i32);
        asm.cmp_ri(Reg::Rdi, step as i32);
        asm.jcc_back(Cond::Ae, vloop);
        asm.patch_rel32(j_skip_vec);
    }

    // Scalar SSE cleanup tail (handles arbitrary non-multiple-of-8 lengths cleanly!)
    asm.test_rr(Reg::Rdi, Reg::Rdi);
    let j_skip_tail = asm.jcc_placeholder(Cond::E);
    let tail_top = asm.code.len();
    asm.vmovss_load_xmm(x_ymm, Reg::Rbx, 0);
    let out_s = emit_f32_dag(&mut asm, false);
    asm.vmovss_store_xmm(Reg::Rsi, 0, out_s);
    asm.add_ri(Reg::Rbx, 4);
    asm.add_ri(Reg::Rsi, 4);
    asm.sub_ri(Reg::Rdi, 1);
    asm.jcc_back(Cond::Ne, tail_top);
    asm.patch_rel32(j_skip_tail);

    for k in 0..10u8 {
        asm.vmovdqu_load_xmm(Ymm(6 + k), Reg::Rsp, (k as i32) * 16);
    }
    asm.vzeroupper();
    asm.add_ri(Reg::Rsp, 1032);
    for &r in callee_saved.iter().rev() {
        asm.pop(r);
    }
    asm.ret();
    JitCode::from_bytes(asm.code, asm.notes)
}

/// Compile high-throughput byte-stream scanner (`IsAscii`, `CountByte`, `CountJsonStructural`).
/// Signature: `extern "C" fn(ptr: *const u8, len: usize, param: u64) -> i64`.
fn compile_byte_scan(
    mode: ByteScanKind,
    schedule: &LoopSchedule,
    caps: CpuCaps,
    record_notes: bool,
) -> Result<JitCode, String> {
    let mut asm = Asm::new(record_notes);
    let use_avx2 = schedule.vectorize_avx2 && caps.avx2;
    let callee_saved = [
        Reg::Rbx, Reg::Rbp, Reg::Rsi, Reg::Rdi, Reg::R12, Reg::R13, Reg::R14, Reg::R15,
    ];
    for &r in &callee_saved {
        asm.push(r);
    }
    asm.sub_ri(Reg::Rsp, 200); // 64+8+200 = 272 (16B aligned); [0..160] = XMM6..XMM15
    if use_avx2 {
        for k in 0..10u8 {
            asm.vmovdqu_store_xmm(Reg::Rsp, (k as i32) * 16, Ymm(6 + k));
        }
    }

    #[cfg(unix)]
    {
        // SysV (RDI=ptr, RSI=len, RDX=param) -> canonical (RCX=ptr, RDX=len, R8=param)
        asm.mov_rr(Reg::R8, Reg::Rdx);
        asm.mov_rr(Reg::Rdx, Reg::Rsi);
        asm.mov_rr(Reg::Rcx, Reg::Rdi);
    }

    // RBX = ptr, RSI = end_total = ptr + len, R8 = param, R12 = scalar acc
    asm.mov_rr(Reg::Rbx, Reg::Rcx);
    asm.lea_sib(Reg::Rsi, Reg::Rbx, Reg::Rdx, 1, 0);
    asm.mov_ri(Reg::R12, 0);

    if use_avx2 {
        let unroll = schedule.unroll.clamp(1, 4) as usize;
        let k_accs = (schedule.accumulators.clamp(1, 4) as usize).min(unroll);
        let step = unroll * 32;
        let mask = !(step as i64 - 1);
        asm.mov_rr(Reg::Rax, Reg::Rdx);
        asm.mov_ri(Reg::Rcx, mask);
        asm.and_rr(Reg::Rax, Reg::Rcx);
        asm.lea_sib(Reg::Rdi, Reg::Rbx, Reg::Rax, 1, 0); // end_vec

        match mode {
            ByteScanKind::IsAscii => {
                for lane in 0..k_accs {
                    asm.vpxor(Ymm(lane as u8), Ymm(lane as u8), Ymm(lane as u8));
                }
                asm.cmp_rr(Reg::Rbx, Reg::Rdi);
                let j_skip = asm.jcc_placeholder(Cond::Ae);
                let top = asm.code.len();
                if schedule.prefetch_dist > 0 {
                    asm.prefetcht0(Reg::Rbx, schedule.prefetch_dist as i32);
                }
                for u in 0..unroll {
                    asm.vmovdqu_load_ymm(Ymm(12), Reg::Rbx, (u * 32) as i32);
                    asm.vpor(Ymm((u % k_accs) as u8), Ymm((u % k_accs) as u8), Ymm(12));
                }
                asm.add_ri(Reg::Rbx, step as i32);
                asm.cmp_rr(Reg::Rbx, Reg::Rdi);
                asm.jcc_back(Cond::B, top);
                asm.patch_rel32(j_skip);

                for lane in 1..k_accs {
                    asm.vpor(Ymm(0), Ymm(0), Ymm(lane as u8));
                }
                asm.vpmovmskb(Reg::R12, Ymm(0)); // non-zero iff any byte >= 0x80!
            }
            ByteScanKind::CountByte => {
                asm.vmovq_from_gpr(Ymm(4), Reg::R8);
                asm.vpbroadcastb(Ymm(4), Ymm(4));
                let accs = [Reg::R12, Reg::R13, Reg::R14, Reg::R15];
                for lane in 1..k_accs {
                    asm.mov_ri(accs[lane], 0);
                }
                asm.cmp_rr(Reg::Rbx, Reg::Rdi);
                let j_skip = asm.jcc_placeholder(Cond::Ae);
                let top = asm.code.len();
                if schedule.prefetch_dist > 0 {
                    asm.prefetcht0(Reg::Rbx, schedule.prefetch_dist as i32);
                }
                for u in 0..unroll {
                    asm.vmovdqu_load_ymm(Ymm(12), Reg::Rbx, (u * 32) as i32);
                    asm.vpcmpeqb(Ymm(12), Ymm(12), Ymm(4));
                    asm.vpmovmskb(Reg::Rax, Ymm(12));
                    asm.popcnt(Reg::Rax, Reg::Rax);
                    asm.add_rr(accs[u % k_accs], Reg::Rax);
                }
                asm.add_ri(Reg::Rbx, step as i32);
                asm.cmp_rr(Reg::Rbx, Reg::Rdi);
                asm.jcc_back(Cond::B, top);
                asm.patch_rel32(j_skip);

                for lane in 1..k_accs {
                    asm.add_rr(Reg::R12, accs[lane]);
                }
            }
            ByteScanKind::CountJsonStructural => {
                // Pre-broadcast all 6 JSON structural tokens: { } [ ] : ,
                let tokens: [i64; 6] = [b'{' as i64, b'}' as i64, b'[' as i64, b']' as i64, b':' as i64, b',' as i64];
                for (idx, &tok) in tokens.iter().enumerate() {
                    asm.mov_ri(Reg::Rax, tok);
                    let y = Ymm(4 + idx as u8);
                    asm.vmovq_from_gpr(y, Reg::Rax);
                    asm.vpbroadcastb(y, y);
                }
                let accs = [Reg::R12, Reg::R13, Reg::R14, Reg::R15];
                for lane in 1..k_accs {
                    asm.mov_ri(accs[lane], 0);
                }
                asm.cmp_rr(Reg::Rbx, Reg::Rdi);
                let j_skip = asm.jcc_placeholder(Cond::Ae);
                let top = asm.code.len();
                if schedule.prefetch_dist > 0 {
                    asm.prefetcht0(Reg::Rbx, schedule.prefetch_dist as i32);
                }
                for u in 0..unroll {
                    asm.vmovdqu_load_ymm(Ymm(12), Reg::Rbx, (u * 32) as i32);
                    asm.vpcmpeqb(Ymm(13), Ymm(12), Ymm(4)); // '{'
                    asm.vpcmpeqb(Ymm(14), Ymm(12), Ymm(5)); // '}'
                    asm.vpor(Ymm(13), Ymm(13), Ymm(14));
                    asm.vpcmpeqb(Ymm(14), Ymm(12), Ymm(6)); // '['
                    asm.vpcmpeqb(Ymm(15), Ymm(12), Ymm(7)); // ']'
                    asm.vpor(Ymm(14), Ymm(14), Ymm(15));
                    asm.vpor(Ymm(13), Ymm(13), Ymm(14));
                    asm.vpcmpeqb(Ymm(14), Ymm(12), Ymm(8)); // ':'
                    asm.vpcmpeqb(Ymm(15), Ymm(12), Ymm(9)); // ','
                    asm.vpor(Ymm(14), Ymm(14), Ymm(15));
                    asm.vpor(Ymm(13), Ymm(13), Ymm(14));
                    asm.vpmovmskb(Reg::Rax, Ymm(13));
                    asm.popcnt(Reg::Rax, Reg::Rax);
                    asm.add_rr(accs[u % k_accs], Reg::Rax);
                }
                asm.add_ri(Reg::Rbx, step as i32);
                asm.cmp_rr(Reg::Rbx, Reg::Rdi);
                asm.jcc_back(Cond::B, top);
                asm.patch_rel32(j_skip);

                for lane in 1..k_accs {
                    asm.add_rr(Reg::R12, accs[lane]);
                }
            }
        }
    }

    // Scalar tail loop (also serves as full fallback when AVX2 is disabled!)
    asm.cmp_rr(Reg::Rbx, Reg::Rsi);
    let j_skip_tail = asm.jcc_placeholder(Cond::Ae);
    let tail_top = asm.code.len();
    asm.load_u8_zext(Reg::Rax, Reg::Rbx, 0);
    match mode {
        ByteScanKind::IsAscii => {
            asm.and_ri(Reg::Rax, 0x80);
            asm.or_rr(Reg::R12, Reg::Rax);
        }
        ByteScanKind::CountByte => {
            asm.mov_rr(Reg::Rdx, Reg::R8);
            asm.and_ri(Reg::Rdx, 0xFF);
            asm.cmp_rr(Reg::Rax, Reg::Rdx);
            asm.setcc_zext(Cond::E, Reg::Rcx);
            asm.add_rr(Reg::R12, Reg::Rcx);
        }
        ByteScanKind::CountJsonStructural => {
            asm.mov_ri(Reg::Rdx, 0);
            for &tok in &[b'{' as i32, b'}' as i32, b'[' as i32, b']' as i32, b':' as i32, b',' as i32] {
                asm.cmp_ri(Reg::Rax, tok);
                asm.setcc_zext(Cond::E, Reg::Rcx);
                asm.or_rr(Reg::Rdx, Reg::Rcx);
            }
            asm.add_rr(Reg::R12, Reg::Rdx);
        }
    }
    asm.add_ri(Reg::Rbx, 1);
    asm.cmp_rr(Reg::Rbx, Reg::Rsi);
    asm.jcc_back(Cond::B, tail_top);
    asm.patch_rel32(j_skip_tail);

    match mode {
        ByteScanKind::IsAscii => {
            asm.test_rr(Reg::R12, Reg::R12);
            asm.setcc_zext(Cond::E, Reg::Rax);
        }
        _ => {
            asm.mov_rr(Reg::Rax, Reg::R12);
        }
    }

    if use_avx2 {
        for k in 0..10u8 {
            asm.vmovdqu_load_xmm(Ymm(6 + k), Reg::Rsp, (k as i32) * 16);
        }
        asm.vzeroupper();
    }
    asm.add_ri(Reg::Rsp, 200);
    for &r in callee_saved.iter().rev() {
        asm.pop(r);
    }
    asm.ret();
    JitCode::from_bytes(asm.code, asm.notes)
}

/// Compile overflow-safe AVX2 quantized `int8` AI dot product (`vpmovsxbw` + `vpmaddwd` + `vpaddd`!).
/// Blocked every 16,384 elements into 64-bit widening accumulators -> ZERO i32 overflow for ANY length!
/// Signature: `extern "C" fn(a: *const i8, b: *const i8, len: usize) -> i64`.
fn compile_dot_i8(
    schedule: &LoopSchedule,
    caps: CpuCaps,
    record_notes: bool,
) -> Result<JitCode, String> {
    let mut asm = Asm::new(record_notes);
    let use_avx2 = schedule.vectorize_avx2 && caps.avx2;
    let callee_saved = [
        Reg::Rbx, Reg::Rbp, Reg::Rsi, Reg::Rdi, Reg::R12, Reg::R13, Reg::R14, Reg::R15,
    ];
    for &r in &callee_saved {
        asm.push(r);
    }
    asm.sub_ri(Reg::Rsp, 200);
    if use_avx2 {
        for k in 0..10u8 {
            asm.vmovdqu_store_xmm(Reg::Rsp, (k as i32) * 16, Ymm(6 + k));
        }
    }

    #[cfg(unix)]
    {
        // SysV (RDI=a, RSI=b, RDX=len) -> canonical (RCX=a, RDX=b, R8=len)
        asm.mov_rr(Reg::R8, Reg::Rdx);
        asm.mov_rr(Reg::Rdx, Reg::Rsi);
        asm.mov_rr(Reg::Rcx, Reg::Rdi);
    }

    // RBX = a, RSI = b, RDI = remaining_len, R12 = total_i64_sum = 0
    asm.mov_rr(Reg::Rbx, Reg::Rcx);
    asm.mov_rr(Reg::Rsi, Reg::Rdx);
    asm.mov_rr(Reg::Rdi, Reg::R8);
    asm.mov_ri(Reg::R12, 0);

    if use_avx2 {
        let unroll = schedule.unroll.clamp(1, 4) as usize;
        let k_accs = (schedule.accumulators.clamp(1, 4) as usize).min(unroll);
        let step = unroll * 16; // 16, 32, or 64 signed i8 MACs per inner iteration!

        // Outer overflow-safety block loop: while RDI >= step
        asm.cmp_ri(Reg::Rdi, step as i32);
        let j_skip_outer = asm.jcc_placeholder(Cond::B);

        let outer_top = asm.code.len();
        // R10 = min(RDI & !(step - 1), 16384)
        asm.mov_rr(Reg::R10, Reg::Rdi);
        asm.mov_ri(Reg::Rax, !(step as i64 - 1));
        asm.and_rr(Reg::R10, Reg::Rax);
        asm.mov_ri(Reg::Rax, 16384);
        asm.cmp_rr(Reg::R10, Reg::Rax);
        asm.cmov(Cond::A, Reg::R10, Reg::Rax);

        // R9 = RBX + R10 (end pointer for this safe block)
        asm.lea_sib(Reg::R9, Reg::Rbx, Reg::R10, 1, 0);

        for lane in 0..k_accs {
            asm.vpxor(Ymm(lane as u8), Ymm(lane as u8), Ymm(lane as u8));
        }

        let inner_top = asm.code.len();
        if schedule.prefetch_dist > 0 {
            asm.prefetcht0(Reg::Rbx, schedule.prefetch_dist as i32);
            asm.prefetcht0(Reg::Rsi, schedule.prefetch_dist as i32);
        }
        for u in 0..unroll {
            asm.vpmovsxbw_load(Ymm(12), Reg::Rbx, (u * 16) as i32);
            asm.vpmovsxbw_load(Ymm(13), Reg::Rsi, (u * 16) as i32);
            asm.vpmaddwd(Ymm(12), Ymm(12), Ymm(13));
            asm.vpaddd(Ymm((u % k_accs) as u8), Ymm((u % k_accs) as u8), Ymm(12));
        }
        asm.add_ri(Reg::Rbx, step as i32);
        asm.add_ri(Reg::Rsi, step as i32);
        asm.cmp_rr(Reg::Rbx, Reg::R9);
        asm.jcc_back(Cond::B, inner_top);

        // Reduce YMM0..YMM(k_accs-1) (i32) -> i64 and accumulate into R12!
        for lane in 1..k_accs {
            asm.vpaddd(Ymm(0), Ymm(0), Ymm(lane as u8));
        }
        asm.vpmovsxdq(Ymm(1), Ymm(0)); // low 4 x i32 -> 4 x i64
        asm.vextracti128(Ymm(2), Ymm(0), 1); // high 4 x i32
        asm.vpmovsxdq(Ymm(2), Ymm(2)); // high 4 x i32 -> 4 x i64
        asm.vpaddq(Ymm(1), Ymm(1), Ymm(2));
        asm.vextracti128(Ymm(2), Ymm(1), 1);
        asm.vpaddq_xmm(Ymm(1), Ymm(1), Ymm(2));
        asm.vpsrldq_xmm(Ymm(2), Ymm(1), 8);
        asm.vpaddq_xmm(Ymm(1), Ymm(1), Ymm(2));
        asm.vmovq_to_gpr(Reg::Rax, Ymm(1));
        asm.add_rr(Reg::R12, Reg::Rax);

        asm.sub_rr(Reg::Rdi, Reg::R10);
        asm.cmp_ri(Reg::Rdi, step as i32);
        asm.jcc_back(Cond::Ae, outer_top);
        asm.patch_rel32(j_skip_outer);
    }

    // Scalar cleanup tail (handles any remaining len % step bytes cleanly)
    asm.test_rr(Reg::Rdi, Reg::Rdi);
    let j_skip_tail = asm.jcc_placeholder(Cond::E);
    let tail_top = asm.code.len();
    asm.load_i8_sext(Reg::Rax, Reg::Rbx, 0);
    asm.load_i8_sext(Reg::Rdx, Reg::Rsi, 0);
    asm.imul_rr(Reg::Rax, Reg::Rdx);
    asm.add_rr(Reg::R12, Reg::Rax);
    asm.add_ri(Reg::Rbx, 1);
    asm.add_ri(Reg::Rsi, 1);
    asm.sub_ri(Reg::Rdi, 1);
    asm.jcc_back(Cond::Ne, tail_top);
    asm.patch_rel32(j_skip_tail);

    asm.mov_rr(Reg::Rax, Reg::R12);
    if use_avx2 {
        for k in 0..10u8 {
            asm.vmovdqu_load_xmm(Ymm(6 + k), Reg::Rsp, (k as i32) * 16);
        }
        asm.vzeroupper();
    }
    asm.add_ri(Reg::Rsp, 200);
    for &r in callee_saved.iter().rev() {
        asm.pop(r);
    }
    asm.ret();
    JitCode::from_bytes(asm.code, asm.notes)
}

fn is_pure_compare_exchange_network(g: &Graph) -> bool {
    let mut pairs: HashMap<(NodeId, NodeId), (Option<NodeId>, Option<NodeId>)> = HashMap::new();
    for (i, op) in g.nodes.iter().enumerate() {
        match *op {
            Op::Arg(_) => {}
            Op::MinS(a, b) => pairs.entry((a, b)).or_default().0 = Some(i as NodeId),
            Op::MaxS(a, b) => pairs.entry((a, b)).or_default().1 = Some(i as NodeId),
            _ => return false,
        }
    }
    let mut lane_node: Vec<Option<NodeId>> = vec![None; g.arity as usize];
    for (i, op) in g.nodes.iter().enumerate() {
        if let Op::Arg(lane) = *op {
            lane_node[lane as usize] = Some(i as NodeId);
        }
    }
    let mut visited = vec![false; g.nodes.len()];
    for (i, op) in g.nodes.iter().enumerate() {
        if visited[i] || matches!(op, Op::Arg(_)) {
            continue;
        }
        let (a, b) = match *op {
            Op::MinS(a, b) | Op::MaxS(a, b) => (a, b),
            _ => return false,
        };
        let Some((Some(min_id), Some(max_id))) = pairs.get(&(a, b)) else {
            return false;
        };
        let la = lane_node.iter().position(|&x| x == Some(a));
        let lb = lane_node.iter().position(|&x| x == Some(b));
        let (Some(la), Some(lb)) = (la, lb) else {
            return false;
        };
        let (lo, hi) = if la < lb { (la, lb) } else { (lb, la) };
        lane_node[lo] = Some(*min_id);
        lane_node[hi] = Some(*max_id);
        visited[*min_id as usize] = true;
        visited[*max_id as usize] = true;
    }
    for (lane, &out_id) in g.outputs.iter().enumerate() {
        if lane_node[lane] != Some(out_id) {
            return false;
        }
    }
    true
}

fn emit_fused_sort_network(asm: &mut Asm, g: &Graph, lane_regs: &[Reg]) {
    let mut pairs: HashMap<(NodeId, NodeId), (NodeId, NodeId)> = HashMap::new();
    let mut mins: HashMap<(NodeId, NodeId), NodeId> = HashMap::new();
    let mut maxs: HashMap<(NodeId, NodeId), NodeId> = HashMap::new();
    for (i, op) in g.nodes.iter().enumerate() {
        match *op {
            Op::MinS(a, b) => {
                mins.insert((a, b), i as NodeId);
            }
            Op::MaxS(a, b) => {
                maxs.insert((a, b), i as NodeId);
            }
            _ => {}
        }
    }
    for (&k, &mn) in &mins {
        if let Some(&mx) = maxs.get(&k) {
            pairs.insert(k, (mn, mx));
        }
    }

    let mut lane_node: Vec<Option<NodeId>> = vec![None; g.arity as usize];
    for (i, op) in g.nodes.iter().enumerate() {
        if let Op::Arg(lane) = *op {
            lane_node[lane as usize] = Some(i as NodeId);
        }
    }
    let mut visited = vec![false; g.nodes.len()];
    for (i, op) in g.nodes.iter().enumerate() {
        if visited[i] || matches!(op, Op::Arg(_)) {
            continue;
        }
        let (a, b) = match *op {
            Op::MinS(a, b) | Op::MaxS(a, b) => (a, b),
            _ => continue,
        };
        let (min_id, max_id) = pairs[&(a, b)];
        let la = lane_node.iter().position(|&x| x == Some(a)).unwrap();
        let lb = lane_node.iter().position(|&x| x == Some(b)).unwrap();
        let (lo, hi) = if la < lb { (la, lb) } else { (lb, la) };

        let r_lo = lane_regs[lo];
        let r_hi = lane_regs[hi];
        asm.mov_rr(Reg::Rax, r_lo);
        asm.cmp_rr(r_lo, r_hi);
        asm.cmov(Cond::G, r_lo, r_hi);
        asm.cmov(Cond::G, r_hi, Reg::Rax);

        lane_node[lo] = Some(min_id);
        lane_node[hi] = Some(max_id);
        visited[min_id as usize] = true;
        visited[max_id as usize] = true;
    }
}
