use std::collections::HashMap;
use std::fmt;

/// Unique index of a node inside a NOEMA DAG.
pub type NodeId = u32;

/// Hard structural safety limits enforced on untrusted `.nma` binary graphs.
pub const MAX_ARITY: u8 = 16;
pub const MAX_NODES: usize = 65_536;
pub const MAX_OUTPUTS: usize = 64;

/// 128-bit Merkle-DAG structural hash (content address).
/// Two semantically identical subgraphs always produce the exact same Hash128,
/// regardless of node insertion order or external naming.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Hash128(pub u64, pub u64);

impl Hash128 {
    pub const ZERO: Self = Hash128(0, 0);

    pub fn from_bytes(bytes: &[u8]) -> Self {
        // Fast deterministic 128-bit splitmix/FNV-1a avalanche hash (zero external deps).
        let mut h1: u64 = 0xcbf29ce484222325;
        let mut h2: u64 = 0x84222325cbf29ce4;
        for &b in bytes {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100000001b3);
            h2 ^= (b as u64).wrapping_mul(0x9e3779b97f4a7c15);
            h2 = h2.rotate_left(13).wrapping_mul(0xbf58476d1ce4e5b9);
        }
        Self::mix(h1, h2)
    }

    #[inline]
    pub fn mix(mut a: u64, mut b: u64) -> Self {
        a ^= b.rotate_left(29);
        a = a.wrapping_mul(0xbf58476d1ce4e5b9);
        a ^= a >> 30;
        b ^= a.rotate_right(17);
        b = b.wrapping_mul(0x94d049bb133111eb);
        b ^= b >> 31;
        a ^= b >> 27;
        Hash128(a, b)
    }

    pub fn combine(tag: u8, payload: u64, children: &[Hash128]) -> Self {
        let mut h1 = (tag as u64)
            .wrapping_mul(0x9e3779b97f4a7c15)
            .wrapping_add(payload ^ 0x517cc1b727220a95);
        let mut h2 = payload
            .rotate_left(31)
            .wrapping_mul(0xbf58476d1ce4e5b9)
            ^ ((tag as u64) << 56);
        for (i, c) in children.iter().enumerate() {
            let salt = (i as u64).wrapping_add(1).wrapping_mul(0x94d049bb133111eb);
            h1 = h1.rotate_left(7) ^ c.0.wrapping_mul(salt);
            h2 = h2.rotate_right(11) ^ c.1.wrapping_add(salt);
        }
        Self::mix(h1, h2)
    }

    pub fn short_hex(&self) -> String {
        format!("{:08x}{:08x}", (self.0 >> 32) as u32, (self.1 >> 32) as u32)
    }
}

impl fmt::Debug for Hash128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{:016x}{:016x}", self.0, self.1)
    }
}

impl fmt::Display for Hash128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.short_hex())
    }
}

/// Pure, non-textual primitive operations in NOEMA's Regionalized Value-State Dependence Graph.
/// Every node operates on 64-bit machine words (with total, UB-free semantics).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Op {
    // Inputs & Constants
    Arg(u8),
    Const(i64),

    // Unary ALU & Bit-Manipulation (native x86-64 + BMI1)
    Neg(NodeId),
    Not(NodeId),
    Abs(NodeId),
    PopCnt(NodeId),
    Clz(NodeId),
    Ctz(NodeId),
    Bswap(NodeId),
    /// x & (x - 1) -> BMI1 BLSR
    Blsr(NodeId),
    /// x & (-x) -> BMI1 BLSI
    Blsi(NodeId),
    /// x ^ (x - 1) -> BMI1 BLSMSK
    Blsmsk(NodeId),

    // Binary Arithmetic
    Add(NodeId, NodeId),
    Sub(NodeId, NodeId),
    Mul(NodeId, NodeId),
    /// Upper 64 bits of unsigned 128-bit product (for magic constant division!)
    MulHiU(NodeId, NodeId),
    /// Total unsigned division (returns 0 on divide-by-zero; zero UB)
    UDiv(NodeId, NodeId),
    /// Total unsigned remainder (returns 0 on divide-by-zero; zero UB)
    URem(NodeId, NodeId),

    // Binary Bitwise & Shifts (x86-64 masked shift width `y & 63`)
    And(NodeId, NodeId),
    Or(NodeId, NodeId),
    Xor(NodeId, NodeId),
    /// (~a) & b -> BMI1 ANDN
    AndNot(NodeId, NodeId),
    Shl(NodeId, NodeId),
    ShrU(NodeId, NodeId),
    ShrS(NodeId, NodeId),
    Rol(NodeId, NodeId),
    Ror(NodeId, NodeId),

    // Branchless Comparisons & Extrema (returns 0 or 1 for predicates)
    Eq(NodeId, NodeId),
    Ne(NodeId, NodeId),
    LtS(NodeId, NodeId),
    LeS(NodeId, NodeId),
    LtU(NodeId, NodeId),
    LeU(NodeId, NodeId),
    MinS(NodeId, NodeId),
    MaxS(NodeId, NodeId),
    MinU(NodeId, NodeId),
    MaxU(NodeId, NodeId),

    // Branchless Ternary Select: cond != 0 ? a : b -> x86-64 CMOVNE
    Select(NodeId, NodeId, NodeId),

    // IEEE-754 Single-Precision Floating-Point (`f32`) Operations (AVX2/FMA3 + GPU PTX + NEON + SPIR-V)
    /// Exact IEEE-754 bit pattern for deterministic 128-bit Merkle content addressing.
    FConst(u32),
    FNeg(NodeId),
    FAbs(NodeId),
    FSqrt(NodeId),
    FAdd(NodeId, NodeId),
    FSub(NodeId, NodeId),
    FMul(NodeId, NodeId),
    FDiv(NodeId, NodeId),
    FMin(NodeId, NodeId),
    FMax(NodeId, NodeId),
    /// Fused Multiply-Add: a * b + c (AVX2 `vfmadd231ps`, PTX `fma.rn.f32`, NEON `FMLA`, SPIR-V `Fma`)
    FFma(NodeId, NodeId, NodeId),

    // DreamCoder-Style Learned Concept Macro-Opcode (0x80+)
    Macro { id: u16, args: Vec<NodeId> },
}

impl Op {
    /// Canonical single-byte opcode tag for binary serialization & Merkle hashing.
    pub fn tag(&self) -> u8 {
        match self {
            Op::Arg(_) => 0x01,
            Op::Const(_) => 0x02,
            Op::Neg(_) => 0x03,
            Op::Not(_) => 0x04,
            Op::Abs(_) => 0x05,
            Op::PopCnt(_) => 0x06,
            Op::Clz(_) => 0x07,
            Op::Ctz(_) => 0x08,
            Op::Bswap(_) => 0x09,
            Op::Blsr(_) => 0x0A,
            Op::Blsi(_) => 0x0B,
            Op::Blsmsk(_) => 0x0C,
            Op::Add(_, _) => 0x10,
            Op::Sub(_, _) => 0x11,
            Op::Mul(_, _) => 0x12,
            Op::MulHiU(_, _) => 0x13,
            Op::UDiv(_, _) => 0x14,
            Op::URem(_, _) => 0x15,
            Op::And(_, _) => 0x16,
            Op::Or(_, _) => 0x17,
            Op::Xor(_, _) => 0x18,
            Op::AndNot(_, _) => 0x19,
            Op::Shl(_, _) => 0x1A,
            Op::ShrU(_, _) => 0x1B,
            Op::ShrS(_, _) => 0x1C,
            Op::Rol(_, _) => 0x1D,
            Op::Ror(_, _) => 0x1E,
            Op::Eq(_, _) => 0x20,
            Op::Ne(_, _) => 0x21,
            Op::LtS(_, _) => 0x22,
            Op::LeS(_, _) => 0x23,
            Op::LtU(_, _) => 0x24,
            Op::LeU(_, _) => 0x25,
            Op::MinS(_, _) => 0x26,
            Op::MaxS(_, _) => 0x27,
            Op::MinU(_, _) => 0x28,
            Op::MaxU(_, _) => 0x29,
            Op::Select(_, _, _) => 0x30,
            Op::FConst(_) => 0x40,
            Op::FNeg(_) => 0x41,
            Op::FAbs(_) => 0x42,
            Op::FSqrt(_) => 0x43,
            Op::FAdd(_, _) => 0x44,
            Op::FSub(_, _) => 0x45,
            Op::FMul(_, _) => 0x46,
            Op::FDiv(_, _) => 0x47,
            Op::FMin(_, _) => 0x48,
            Op::FMax(_, _) => 0x49,
            Op::FFma(_, _, _) => 0x4A,
            Op::Macro { .. } => 0x80,
        }
    }

    pub fn children(&self) -> Vec<NodeId> {
        match self {
            Op::Arg(_) | Op::Const(_) | Op::FConst(_) => vec![],
            Op::Neg(a)
            | Op::Not(a)
            | Op::Abs(a)
            | Op::PopCnt(a)
            | Op::Clz(a)
            | Op::Ctz(a)
            | Op::Bswap(a)
            | Op::Blsr(a)
            | Op::Blsi(a)
            | Op::Blsmsk(a)
            | Op::FNeg(a)
            | Op::FAbs(a)
            | Op::FSqrt(a) => vec![*a],
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::MulHiU(a, b)
            | Op::UDiv(a, b)
            | Op::URem(a, b)
            | Op::And(a, b)
            | Op::Or(a, b)
            | Op::Xor(a, b)
            | Op::AndNot(a, b)
            | Op::Shl(a, b)
            | Op::ShrU(a, b)
            | Op::ShrS(a, b)
            | Op::Rol(a, b)
            | Op::Ror(a, b)
            | Op::Eq(a, b)
            | Op::Ne(a, b)
            | Op::LtS(a, b)
            | Op::LeS(a, b)
            | Op::LtU(a, b)
            | Op::LeU(a, b)
            | Op::MinS(a, b)
            | Op::MaxS(a, b)
            | Op::MinU(a, b)
            | Op::MaxU(a, b)
            | Op::FAdd(a, b)
            | Op::FSub(a, b)
            | Op::FMul(a, b)
            | Op::FDiv(a, b)
            | Op::FMin(a, b)
            | Op::FMax(a, b) => vec![*a, *b],
            Op::Select(c, a, b) | Op::FFma(c, a, b) => vec![*c, *a, *b],
            Op::Macro { args, .. } => args.clone(),
        }
    }

    pub fn remap(&self, map: &[NodeId]) -> Op {
        let m = |id: &NodeId| map[*id as usize];
        match self {
            Op::Arg(i) => Op::Arg(*i),
            Op::Const(v) => Op::Const(*v),
            Op::Neg(a) => Op::Neg(m(a)),
            Op::Not(a) => Op::Not(m(a)),
            Op::Abs(a) => Op::Abs(m(a)),
            Op::PopCnt(a) => Op::PopCnt(m(a)),
            Op::Clz(a) => Op::Clz(m(a)),
            Op::Ctz(a) => Op::Ctz(m(a)),
            Op::Bswap(a) => Op::Bswap(m(a)),
            Op::Blsr(a) => Op::Blsr(m(a)),
            Op::Blsi(a) => Op::Blsi(m(a)),
            Op::Blsmsk(a) => Op::Blsmsk(m(a)),
            Op::Add(a, b) => Op::Add(m(a), m(b)),
            Op::Sub(a, b) => Op::Sub(m(a), m(b)),
            Op::Mul(a, b) => Op::Mul(m(a), m(b)),
            Op::MulHiU(a, b) => Op::MulHiU(m(a), m(b)),
            Op::UDiv(a, b) => Op::UDiv(m(a), m(b)),
            Op::URem(a, b) => Op::URem(m(a), m(b)),
            Op::And(a, b) => Op::And(m(a), m(b)),
            Op::Or(a, b) => Op::Or(m(a), m(b)),
            Op::Xor(a, b) => Op::Xor(m(a), m(b)),
            Op::AndNot(a, b) => Op::AndNot(m(a), m(b)),
            Op::Shl(a, b) => Op::Shl(m(a), m(b)),
            Op::ShrU(a, b) => Op::ShrU(m(a), m(b)),
            Op::ShrS(a, b) => Op::ShrS(m(a), m(b)),
            Op::Rol(a, b) => Op::Rol(m(a), m(b)),
            Op::Ror(a, b) => Op::Ror(m(a), m(b)),
            Op::Eq(a, b) => Op::Eq(m(a), m(b)),
            Op::Ne(a, b) => Op::Ne(m(a), m(b)),
            Op::LtS(a, b) => Op::LtS(m(a), m(b)),
            Op::LeS(a, b) => Op::LeS(m(a), m(b)),
            Op::LtU(a, b) => Op::LtU(m(a), m(b)),
            Op::LeU(a, b) => Op::LeU(m(a), m(b)),
            Op::MinS(a, b) => Op::MinS(m(a), m(b)),
            Op::MaxS(a, b) => Op::MaxS(m(a), m(b)),
            Op::MinU(a, b) => Op::MinU(m(a), m(b)),
            Op::MaxU(a, b) => Op::MaxU(m(a), m(b)),
            Op::Select(c, a, b) => Op::Select(m(c), m(a), m(b)),
            Op::FConst(bits) => Op::FConst(*bits),
            Op::FNeg(a) => Op::FNeg(m(a)),
            Op::FAbs(a) => Op::FAbs(m(a)),
            Op::FSqrt(a) => Op::FSqrt(m(a)),
            Op::FAdd(a, b) => Op::FAdd(m(a), m(b)),
            Op::FSub(a, b) => Op::FSub(m(a), m(b)),
            Op::FMul(a, b) => Op::FMul(m(a), m(b)),
            Op::FDiv(a, b) => Op::FDiv(m(a), m(b)),
            Op::FMin(a, b) => Op::FMin(m(a), m(b)),
            Op::FMax(a, b) => Op::FMax(m(a), m(b)),
            Op::FFma(a, b, c) => Op::FFma(m(a), m(b), m(c)),
            Op::Macro { id, args } => Op::Macro {
                id: *id,
                args: args.iter().map(m).collect(),
            },
        }
    }

    pub fn is_commutative(&self) -> bool {
        matches!(
            self,
            Op::Add(_, _)
                | Op::Mul(_, _)
                | Op::MulHiU(_, _)
                | Op::And(_, _)
                | Op::Or(_, _)
                | Op::Xor(_, _)
                | Op::Eq(_, _)
                | Op::Ne(_, _)
                | Op::MinS(_, _)
                | Op::MaxS(_, _)
                | Op::MinU(_, _)
                | Op::MaxU(_, _)
                | Op::FAdd(_, _)
                | Op::FMul(_, _)
                | Op::FMin(_, _)
                | Op::FMax(_, _)
        )
    }

    pub fn is_float(&self) -> bool {
        matches!(
            self,
            Op::FConst(_)
                | Op::FNeg(_)
                | Op::FAbs(_)
                | Op::FSqrt(_)
                | Op::FAdd(_, _)
                | Op::FSub(_, _)
                | Op::FMul(_, _)
                | Op::FDiv(_, _)
                | Op::FMin(_, _)
                | Op::FMax(_, _)
                | Op::FFma(_, _, _)
        )
    }

    /// Canonicalize commutative operands by NodeId so structurally identical commutative
    /// ops hash-cons automatically!
    pub fn canonicalize(self) -> Self {
        match self {
            Op::Add(a, b) if a > b => Op::Add(b, a),
            Op::Mul(a, b) if a > b => Op::Mul(b, a),
            Op::MulHiU(a, b) if a > b => Op::MulHiU(b, a),
            Op::And(a, b) if a > b => Op::And(b, a),
            Op::Or(a, b) if a > b => Op::Or(b, a),
            Op::Xor(a, b) if a > b => Op::Xor(b, a),
            Op::Eq(a, b) if a > b => Op::Eq(b, a),
            Op::Ne(a, b) if a > b => Op::Ne(b, a),
            Op::MinS(a, b) if a > b => Op::MinS(b, a),
            Op::MaxS(a, b) if a > b => Op::MaxS(b, a),
            Op::MinU(a, b) if a > b => Op::MinU(b, a),
            Op::MaxU(a, b) if a > b => Op::MaxU(b, a),
            Op::FAdd(a, b) if a > b => Op::FAdd(b, a),
            Op::FMul(a, b) if a > b => Op::FMul(b, a),
            Op::FMin(a, b) if a > b => Op::FMin(b, a),
            Op::FMax(a, b) if a > b => Op::FMax(b, a),
            other => other,
        }
    }

    /// Human projection label (NEVER stored in binary IR; synthesized strictly on demand for auditability).
    pub fn mnemonic(&self) -> &'static str {
        match self {
            Op::Arg(_) => "arg",
            Op::Const(_) => "const",
            Op::Neg(_) => "neg",
            Op::Not(_) => "not",
            Op::Abs(_) => "abs",
            Op::PopCnt(_) => "popcnt",
            Op::Clz(_) => "clz",
            Op::Ctz(_) => "ctz",
            Op::Bswap(_) => "bswap",
            Op::Blsr(_) => "blsr",
            Op::Blsi(_) => "blsi",
            Op::Blsmsk(_) => "blsmsk",
            Op::Add(_, _) => "add",
            Op::Sub(_, _) => "sub",
            Op::Mul(_, _) => "mul",
            Op::MulHiU(_, _) => "mulhi_u",
            Op::UDiv(_, _) => "udiv",
            Op::URem(_, _) => "urem",
            Op::And(_, _) => "and",
            Op::Or(_, _) => "or",
            Op::Xor(_, _) => "xor",
            Op::AndNot(_, _) => "andn",
            Op::Shl(_, _) => "shl",
            Op::ShrU(_, _) => "shru",
            Op::ShrS(_, _) => "shrs",
            Op::Rol(_, _) => "rol",
            Op::Ror(_, _) => "ror",
            Op::Eq(_, _) => "eq",
            Op::Ne(_, _) => "ne",
            Op::LtS(_, _) => "lts",
            Op::LeS(_, _) => "les",
            Op::LtU(_, _) => "ltu",
            Op::LeU(_, _) => "leu",
            Op::MinS(_, _) => "mins",
            Op::MaxS(_, _) => "maxs",
            Op::MinU(_, _) => "minu",
            Op::MaxU(_, _) => "maxu",
            Op::Select(_, _, _) => "sel",
            Op::FConst(_) => "fconst",
            Op::FNeg(_) => "fneg",
            Op::FAbs(_) => "fabs",
            Op::FSqrt(_) => "fsqrt",
            Op::FAdd(_, _) => "fadd",
            Op::FSub(_, _) => "fsub",
            Op::FMul(_, _) => "fmul",
            Op::FDiv(_, _) => "fdiv",
            Op::FMin(_, _) => "fmin",
            Op::FMax(_, _) => "fmax",
            Op::FFma(_, _, _) => "ffma",
            Op::Macro { .. } => "macro",
        }
    }
}

/// Content-addressed, hash-consed DAG (pure NOEMA value region).
#[derive(Clone, Debug)]
pub struct Graph {
    pub arity: u8,
    pub nodes: Vec<Op>,
    pub hashes: Vec<Hash128>,
    pub outputs: Vec<NodeId>,
    intern: HashMap<Op, NodeId>,
}

impl Graph {
    pub fn new(arity: u8) -> Self {
        Self {
            arity,
            nodes: Vec::new(),
            hashes: Vec::new(),
            outputs: Vec::new(),
            intern: HashMap::new(),
        }
    }

    /// Hash-consing node insertion: identical operations automatically deduplicate.
    pub fn add(&mut self, op: Op) -> NodeId {
        let op = op.canonicalize();
        if let Some(&existing) = self.intern.get(&op) {
            return existing;
        }
        let child_hashes: Vec<Hash128> = op
            .children()
            .iter()
            .map(|&id| self.hashes[id as usize])
            .collect();
        let payload = match &op {
            Op::Arg(i) => *i as u64,
            Op::Const(v) => *v as u64,
            Op::FConst(bits) => *bits as u64,
            Op::Macro { id, .. } => *id as u64,
            _ => 0,
        };
        let hash = Hash128::combine(op.tag(), payload, &child_hashes);
        let id = self.nodes.len() as NodeId;
        self.nodes.push(op.clone());
        self.hashes.push(hash);
        self.intern.insert(op, id);
        id
    }

    pub fn arg(&mut self, idx: u8) -> NodeId {
        debug_assert!(idx < self.arity, "arg index {} >= arity {}", idx, self.arity);
        self.add(Op::Arg(idx))
    }

    pub fn c(&mut self, v: i64) -> NodeId {
        self.add(Op::Const(v))
    }

    pub fn fc(&mut self, v: f32) -> NodeId {
        self.add(Op::FConst(v.to_bits()))
    }

    /// Automatic FMA Fusion pass: rewrites `FAdd(FMul(a, b), c)` -> `FFma(a, b, c)`
    /// for single-instruction AVX2 `vfmadd231ps` / NVIDIA PTX `fma.rn.f32` / ARM64 NEON `FMLA`!
    pub fn fuse_f32_fma(&self) -> Graph {
        let mut out = Graph::new(self.arity);
        let mut map = vec![0u32; self.nodes.len()];
        for (i, op) in self.nodes.iter().enumerate() {
            let new_op = match *op {
                Op::FAdd(lhs, rhs) => match (self.nodes[lhs as usize].clone(), self.nodes[rhs as usize].clone()) {
                    (Op::FMul(a, b), _) => Op::FFma(map[a as usize], map[b as usize], map[rhs as usize]),
                    (_, Op::FMul(a, b)) => Op::FFma(map[a as usize], map[b as usize], map[lhs as usize]),
                    _ => Op::FAdd(map[lhs as usize], map[rhs as usize]),
                },
                _ => op.remap(&map),
            };
            map[i] = out.add(new_op);
        }
        out.outputs = self.outputs.iter().map(|&o| map[o as usize]).collect();
        out.compact()
    }

    pub fn set_output(&mut self, id: NodeId) {
        self.outputs = vec![id];
    }

    pub fn set_outputs(&mut self, ids: Vec<NodeId>) {
        self.outputs = ids;
    }

    /// Canonical Merkle root of the entire graph (its outputs).
    pub fn root_hash(&self) -> Hash128 {
        let out_hashes: Vec<Hash128> = self
            .outputs
            .iter()
            .map(|&id| self.hashes[id as usize])
            .collect();
        Hash128::combine(0xFF, self.arity as u64, &out_hashes)
    }

    /// Structural validation gate: verifies topological DAG acyclicity, argument bounds,
    /// output bounds, and safety caps. Guarantees compiler backends never see malformed graphs.
    pub fn validate(&self, allow_macros: bool) -> Result<(), String> {
        if self.arity > MAX_ARITY {
            return Err(format!("graph arity {} exceeds MAX_ARITY ({})", self.arity, MAX_ARITY));
        }
        if self.nodes.len() > MAX_NODES {
            return Err(format!("graph node count {} exceeds MAX_NODES ({})", self.nodes.len(), MAX_NODES));
        }
        if self.outputs.len() > MAX_OUTPUTS {
            return Err(format!("graph output count {} exceeds MAX_OUTPUTS ({})", self.outputs.len(), MAX_OUTPUTS));
        }
        if self.hashes.len() != self.nodes.len() {
            return Err("corrupted graph: hashes.len() != nodes.len()".into());
        }
        for (i, op) in self.nodes.iter().enumerate() {
            let cur = i as NodeId;
            match op {
                Op::Arg(a) => {
                    if *a >= self.arity {
                        return Err(format!("node {i}: Arg({a}) out of bounds for arity {}", self.arity));
                    }
                }
                Op::Macro { args, .. } => {
                    if !allow_macros {
                        return Err(format!("node {i}: unexpanded Macro op cannot be compiled directly"));
                    }
                    if args.len() > MAX_ARITY as usize {
                        return Err(format!("node {i}: Macro arg count {} exceeds limit", args.len()));
                    }
                    for &c in args {
                        if c >= cur {
                            return Err(format!("node {i}: non-DAG child reference {c} >= {cur}"));
                        }
                    }
                }
                _ => {
                    for c in op.children() {
                        if c >= cur {
                            return Err(format!("node {i}: non-DAG child reference {c} >= {cur}"));
                        }
                    }
                }
            }
        }
        for (oi, &out_id) in self.outputs.iter().enumerate() {
            if (out_id as usize) >= self.nodes.len() {
                return Err(format!("output[{oi}] = {out_id} out of bounds (nodes={})", self.nodes.len()));
            }
        }
        Ok(())
    }

    /// Garbage-collect unreachable nodes and re-pack into minimal topological order.
    pub fn compact(&self) -> Graph {
        let mut needed = vec![false; self.nodes.len()];
        let mut stack: Vec<NodeId> = self.outputs.clone();
        while let Some(id) = stack.pop() {
            if !needed[id as usize] {
                needed[id as usize] = true;
                for c in self.nodes[id as usize].children() {
                    if !needed[c as usize] {
                        stack.push(c);
                    }
                }
            }
        }
        let mut out = Graph::new(self.arity);
        let mut map = vec![0u32; self.nodes.len()];
        for (i, op) in self.nodes.iter().enumerate() {
            if needed[i] {
                let new_op = op.remap(&map);
                map[i] = out.add(new_op);
            }
        }
        out.outputs = self.outputs.iter().map(|&id| map[id as usize]).collect();
        out
    }

    /// Count of non-Arg, non-Const computational operations.
    pub fn op_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|op| !matches!(op, Op::Arg(_) | Op::Const(_)))
            .count()
    }

    /// Critical-path DAG depth (estimates minimum hardware latency on wide superscalar CPU).
    pub fn depth(&self) -> usize {
        let mut d = vec![0usize; self.nodes.len()];
        for (i, op) in self.nodes.iter().enumerate() {
            let max_c = op.children().iter().map(|&c| d[c as usize]).max().unwrap_or(0);
            let cost = match op {
                Op::Arg(_) | Op::Const(_) => 0,
                Op::Mul(_, _) | Op::MulHiU(_, _) | Op::PopCnt(_) | Op::Clz(_) | Op::Ctz(_) => 3,
                Op::UDiv(_, _) | Op::URem(_, _) => 18,
                _ => 1,
            };
            d[i] = max_c + cost;
        }
        self.outputs
            .iter()
            .map(|&o| d[o as usize])
            .max()
            .unwrap_or(0)
    }

    /// Human Projection: synthesize a human-auditable view on demand.
    /// (NOEMA itself never parses or stores this text.)
    pub fn human_projection(&self) -> String {
        let mut s = format!(
            "// Human Projection of NOEMA Graph {} (arity={}, outputs={}, nodes={})\n",
            self.root_hash(),
            self.arity,
            self.outputs.len(),
            self.nodes.len()
        );
        for (i, op) in self.nodes.iter().enumerate() {
            match op {
                Op::Arg(a) => s.push_str(&format!("  v{i} = arg({a})\n")),
                Op::Const(v) => {
                    if *v > 0xFFFF || *v < -0xFFFF {
                        s.push_str(&format!("  v{i} = 0x{:016x}\n", *v as u64));
                    } else {
                        s.push_str(&format!("  v{i} = {v}\n"));
                    }
                }
                Op::FConst(bits) => {
                    s.push_str(&format!("  v{i} = {:.6}f32\n", f32::from_bits(*bits)));
                }
                Op::Macro { id, args } => {
                    let arg_s: Vec<String> = args.iter().map(|a| format!("v{a}")).collect();
                    s.push_str(&format!("  v{i} = @M{id}({})\n", arg_s.join(", ")));
                }
                _ => {
                    let ch: Vec<String> = op.children().iter().map(|c| format!("v{c}")).collect();
                    s.push_str(&format!("  v{i} = {}({})\n", op.mnemonic(), ch.join(", ")));
                }
            }
        }
        let outs: Vec<String> = self.outputs.iter().map(|o| format!("v{o}")).collect();
        s.push_str(&format!("  return [{}]\n", outs.join(", ")));
        s
    }
}

/// Associative & commutative reduction operator for RVSDG ArrayFold regions.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum CombineOp {
    Add = 0,
    Xor = 1,
    MinS = 2,
    MaxS = 3,
    BitOr = 4,
    BitAnd = 5,
}

impl CombineOp {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Add),
            1 => Some(Self::Xor),
            2 => Some(Self::MinS),
            3 => Some(Self::MaxS),
            4 => Some(Self::BitOr),
            5 => Some(Self::BitAnd),
            _ => None,
        }
    }

    pub fn identity(self) -> i64 {
        match self {
            CombineOp::Add | CombineOp::Xor | CombineOp::BitOr => 0,
            CombineOp::BitAnd => -1,
            CombineOp::MinS => i64::MAX,
            CombineOp::MaxS => i64::MIN,
        }
    }

    #[inline]
    pub fn apply(self, a: i64, b: i64) -> i64 {
        match self {
            CombineOp::Add => a.wrapping_add(b),
            CombineOp::Xor => a ^ b,
            CombineOp::MinS => a.min(b),
            CombineOp::MaxS => a.max(b),
            CombineOp::BitOr => a | b,
            CombineOp::BitAnd => a & b,
        }
    }
}

/// Decoupled post-human execution schedule for RVSDG loop regions.
/// Semantics live strictly in the DAG; schedule controls hardware mapping and is evolved
/// independently via live hardware benchmarking!
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LoopSchedule {
    /// Loop unroll factor (1, 2, 4, or 8).
    pub unroll: u8,
    /// Number of independent accumulator lanes (1, 2, 4, or 8) to saturate OOO ALU ports.
    pub accumulators: u8,
    /// Emit BMI1/BMI2 VEX instructions where supported by host CPU.
    pub use_bmi: bool,
    /// Fuse affine multiply-adds into 1-cycle 3-operand x86-64 LEA instructions.
    pub use_lea: bool,
    /// Software prefetch distance in bytes (0 = disabled, 128, 256, 512).
    pub prefetch_dist: u16,
    /// Emit 256-bit AVX2 SIMD (4x i64 per vector instruction) for data-parallel folds!
    pub vectorize_avx2: bool,
}

impl Default for LoopSchedule {
    fn default() -> Self {
        Self {
            unroll: 1,
            accumulators: 1,
            use_bmi: true,
            use_lea: true,
            prefetch_dist: 0,
            vectorize_avx2: false,
        }
    }
}

/// Real-world byte-stream SIMD scanning operations (UTF-8 ASCII fast-path, CSV delimiter, JSON structural).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum ByteScanKind {
    /// Returns 1 if every byte in `ptr[0..len]` is valid 7-bit ASCII (< 0x80), else 0.
    IsAscii = 0,
    /// Counts occurrences of `param as u8` (e.g. `\n` or `,`) in `ptr[0..len]`.
    CountByte = 1,
    /// Counts JSON structural tokens `{`, `}`, `[`, `]`, `:`, `,` in `ptr[0..len]` (simdjson-style).
    CountJsonStructural = 2,
}

impl ByteScanKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::IsAscii),
            1 => Some(Self::CountByte),
            2 => Some(Self::CountJsonStructural),
            _ => None,
        }
    }
}

/// Complete NOEMA Program Unit (either a pure scalar/tuple graph, an in-place register-tuple
/// transform like a sorting network, an RVSDG array fold/scan, or a SIMD byte/quantized-AI kernel).
#[derive(Clone, Debug)]
pub enum ProgramKind {
    /// Pure scalar function: `(a0, a1, ...) -> r0`
    Scalar,
    /// In-place tuple transform over `ptr: *mut i64` of fixed length `N` (e.g. sort4/5/6).
    InPlaceTuple { len: u8 },
    /// Provably non-aliasing, bounded RVSDG map-reduce over `(ptr: *const i64, len: usize, p0, p1) -> i64`.
    /// `graph` has `Arg(0)=element`, `Arg(1)=p0`, `Arg(2)=p1`.
    ArrayFold {
        init: i64,
        combine: CombineOp,
        schedule: LoopSchedule,
    },
    /// Sequential stateful fold over `(ptr: *const i64, len: usize, init_state: i64, p0: i64) -> i64`.
    /// `graph` has `Arg(0)=state`, `Arg(1)=element`, `Arg(2)=p0`.
    ArrayScan {
        schedule: LoopSchedule,
    },
    /// High-throughput byte-stream scanner over `(ptr: *const u8, len: usize, param: u64) -> i64`.
    ByteScan {
        mode: ByteScanKind,
        schedule: LoopSchedule,
    },
    /// Overflow-safe quantized AI int8 dot product over `(a: *const i8, b: *const i8, len: usize) -> i64`.
    DotI8 {
        schedule: LoopSchedule,
    },
    /// Fused IEEE-754 single-precision (`f32`) elementwise array map:
    /// `extern "C" fn(in_ptr: *const f32, out_ptr: *mut f32, len: usize, p0: f32)`.
    /// `graph` has `Arg(0) = in[i]`, `Arg(1) = p0`, output[0] = `out[i]`.
    ArrayMapF32 {
        schedule: LoopSchedule,
    },
    /// Statically proved memory-safe branchless stream compaction filter:
    /// `extern "C" fn(in_ptr: *const i64, out_ptr: *mut i64, len: usize, p0: i64) -> usize`.
    /// Precondition (MemorySafetyContract): `out_cap >= len` and (`disjoint(in, out)` || `out == in`).
    /// Inductive invariant: `0 <= write_idx <= read_idx < len` -> ZERO runtime bounds checks!
    ArrayFilter {
        schedule: LoopSchedule,
    },
}

#[derive(Clone, Debug)]
pub struct Program {
    pub kind: ProgramKind,
    pub graph: Graph,
}

impl Program {
    pub fn scalar(graph: Graph) -> Self {
        Self {
            kind: ProgramKind::Scalar,
            graph,
        }
    }

    pub fn in_place_tuple(len: u8, graph: Graph) -> Self {
        Self {
            kind: ProgramKind::InPlaceTuple { len },
            graph,
        }
    }

    pub fn array_fold(init: i64, combine: CombineOp, schedule: LoopSchedule, graph: Graph) -> Self {
        Self {
            kind: ProgramKind::ArrayFold {
                init,
                combine,
                schedule,
            },
            graph,
        }
    }

    pub fn array_scan(schedule: LoopSchedule, graph: Graph) -> Self {
        Self {
            kind: ProgramKind::ArrayScan { schedule },
            graph,
        }
    }

    pub fn byte_scan(mode: ByteScanKind, schedule: LoopSchedule) -> Self {
        let mut g = Graph::new(1);
        let a = g.arg(0);
        g.set_output(a);
        Self {
            kind: ProgramKind::ByteScan { mode, schedule },
            graph: g,
        }
    }

    pub fn dot_i8(schedule: LoopSchedule) -> Self {
        let mut g = Graph::new(2);
        let a = g.arg(0);
        let b = g.arg(1);
        let p = g.add(Op::Mul(a, b));
        g.set_output(p);
        Self {
            kind: ProgramKind::DotI8 { schedule },
            graph: g,
        }
    }

    pub fn array_map_f32(schedule: LoopSchedule, graph: Graph) -> Self {
        Self {
            kind: ProgramKind::ArrayMapF32 { schedule },
            graph,
        }
    }

    pub fn array_filter(schedule: LoopSchedule, graph: Graph) -> Self {
        Self {
            kind: ProgramKind::ArrayFilter { schedule },
            graph,
        }
    }

    /// Validate both the ProgramKind invariants and its underlying DAG before execution/compilation.
    pub fn validate(&self) -> Result<(), String> {
        self.graph.validate(false)?;
        match &self.kind {
            ProgramKind::Scalar => {
                if self.graph.outputs.len() != 1 {
                    return Err(format!("Scalar program requires 1 output, got {}", self.graph.outputs.len()));
                }
                if self.graph.arity > 4 {
                    return Err(format!("Scalar x86/PTX ABI supports up to 4 args, got {}", self.graph.arity));
                }
            }
            ProgramKind::InPlaceTuple { len } => {
                if *len == 0 || *len > 12 {
                    return Err(format!("InPlaceTuple len must be in 1..=12, got {len}"));
                }
                if self.graph.arity != *len || self.graph.outputs.len() != *len as usize {
                    return Err(format!(
                        "InPlaceTuple({len}) mismatch: arity={}, outputs={}",
                        self.graph.arity,
                        self.graph.outputs.len()
                    ));
                }
            }
            ProgramKind::ArrayFold { .. } | ProgramKind::ArrayScan { .. } => {
                if self.graph.outputs.len() != 1 {
                    return Err(format!("Array program requires 1 output, got {}", self.graph.outputs.len()));
                }
                if self.graph.arity > 3 {
                    return Err(format!("Array program arity must be <= 3, got {}", self.graph.arity));
                }
            }
            ProgramKind::ArrayMapF32 { .. } | ProgramKind::ArrayFilter { .. } => {
                if self.graph.outputs.len() != 1 {
                    return Err(format!("ArrayMap/Filter requires 1 output, got {}", self.graph.outputs.len()));
                }
                if self.graph.arity > 2 {
                    return Err(format!("ArrayMap/Filter arity must be <= 2, got {}", self.graph.arity));
                }
            }
            ProgramKind::ByteScan { .. } | ProgramKind::DotI8 { .. } => {}
        }
        Ok(())
    }

    pub fn root_hash(&self) -> Hash128 {
        let (kind_tag, extra) = match &self.kind {
            ProgramKind::Scalar => (1u8, 0u64),
            ProgramKind::InPlaceTuple { len } => (2u8, *len as u64),
            ProgramKind::ArrayFold { .. } => (3u8, 0),
            ProgramKind::ArrayScan { .. } => (4u8, 0),
            ProgramKind::ByteScan { mode, .. } => (5u8, *mode as u64),
            ProgramKind::DotI8 { .. } => (6u8, 0),
            ProgramKind::ArrayMapF32 { .. } => (7u8, 0),
            ProgramKind::ArrayFilter { .. } => (8u8, 0),
        };
        Hash128::combine(kind_tag, extra, &[self.graph.root_hash()])
    }
}
