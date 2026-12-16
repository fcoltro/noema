use std::collections::{HashMap, HashSet};

use crate::ir::{Graph, NodeId, Op};

pub type EId = u32;

/// E-Graph node (mirrors `Op` with e-class IDs as children).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum ENode {
    Arg(u8),
    Const(i64),
    Neg(EId),
    Not(EId),
    Abs(EId),
    PopCnt(EId),
    Clz(EId),
    Ctz(EId),
    Bswap(EId),
    Blsr(EId),
    Blsi(EId),
    Blsmsk(EId),
    Add(EId, EId),
    Sub(EId, EId),
    Mul(EId, EId),
    MulHiU(EId, EId),
    UDiv(EId, EId),
    URem(EId, EId),
    And(EId, EId),
    Or(EId, EId),
    Xor(EId, EId),
    AndNot(EId, EId),
    Shl(EId, EId),
    ShrU(EId, EId),
    ShrS(EId, EId),
    Rol(EId, EId),
    Ror(EId, EId),
    Eq(EId, EId),
    Ne(EId, EId),
    LtS(EId, EId),
    LeS(EId, EId),
    LtU(EId, EId),
    LeU(EId, EId),
    MinS(EId, EId),
    MaxS(EId, EId),
    MinU(EId, EId),
    MaxU(EId, EId),
    Select(EId, EId, EId),
}

impl ENode {
    fn canonicalize(self, uf: &mut UnionFind) -> Self {
        let f = |id: EId, u: &mut UnionFind| u.find(id);
        let swap = |a: EId, b: EId| if a <= b { (a, b) } else { (b, a) };
        match self {
            ENode::Arg(i) => ENode::Arg(i),
            ENode::Const(v) => ENode::Const(v),
            ENode::Neg(a) => ENode::Neg(f(a, uf)),
            ENode::Not(a) => ENode::Not(f(a, uf)),
            ENode::Abs(a) => ENode::Abs(f(a, uf)),
            ENode::PopCnt(a) => ENode::PopCnt(f(a, uf)),
            ENode::Clz(a) => ENode::Clz(f(a, uf)),
            ENode::Ctz(a) => ENode::Ctz(f(a, uf)),
            ENode::Bswap(a) => ENode::Bswap(f(a, uf)),
            ENode::Blsr(a) => ENode::Blsr(f(a, uf)),
            ENode::Blsi(a) => ENode::Blsi(f(a, uf)),
            ENode::Blsmsk(a) => ENode::Blsmsk(f(a, uf)),
            ENode::Add(a, b) => {
                let (x, y) = swap(f(a, uf), f(b, uf));
                ENode::Add(x, y)
            }
            ENode::Sub(a, b) => ENode::Sub(f(a, uf), f(b, uf)),
            ENode::Mul(a, b) => {
                let (x, y) = swap(f(a, uf), f(b, uf));
                ENode::Mul(x, y)
            }
            ENode::MulHiU(a, b) => {
                let (x, y) = swap(f(a, uf), f(b, uf));
                ENode::MulHiU(x, y)
            }
            ENode::UDiv(a, b) => ENode::UDiv(f(a, uf), f(b, uf)),
            ENode::URem(a, b) => ENode::URem(f(a, uf), f(b, uf)),
            ENode::And(a, b) => {
                let (x, y) = swap(f(a, uf), f(b, uf));
                ENode::And(x, y)
            }
            ENode::Or(a, b) => {
                let (x, y) = swap(f(a, uf), f(b, uf));
                ENode::Or(x, y)
            }
            ENode::Xor(a, b) => {
                let (x, y) = swap(f(a, uf), f(b, uf));
                ENode::Xor(x, y)
            }
            ENode::AndNot(a, b) => ENode::AndNot(f(a, uf), f(b, uf)),
            ENode::Shl(a, b) => ENode::Shl(f(a, uf), f(b, uf)),
            ENode::ShrU(a, b) => ENode::ShrU(f(a, uf), f(b, uf)),
            ENode::ShrS(a, b) => ENode::ShrS(f(a, uf), f(b, uf)),
            ENode::Rol(a, b) => ENode::Rol(f(a, uf), f(b, uf)),
            ENode::Ror(a, b) => ENode::Ror(f(a, uf), f(b, uf)),
            ENode::Eq(a, b) => {
                let (x, y) = swap(f(a, uf), f(b, uf));
                ENode::Eq(x, y)
            }
            ENode::Ne(a, b) => {
                let (x, y) = swap(f(a, uf), f(b, uf));
                ENode::Ne(x, y)
            }
            ENode::LtS(a, b) => ENode::LtS(f(a, uf), f(b, uf)),
            ENode::LeS(a, b) => ENode::LeS(f(a, uf), f(b, uf)),
            ENode::LtU(a, b) => ENode::LtU(f(a, uf), f(b, uf)),
            ENode::LeU(a, b) => ENode::LeU(f(a, uf), f(b, uf)),
            ENode::MinS(a, b) => {
                let (x, y) = swap(f(a, uf), f(b, uf));
                ENode::MinS(x, y)
            }
            ENode::MaxS(a, b) => {
                let (x, y) = swap(f(a, uf), f(b, uf));
                ENode::MaxS(x, y)
            }
            ENode::MinU(a, b) => {
                let (x, y) = swap(f(a, uf), f(b, uf));
                ENode::MinU(x, y)
            }
            ENode::MaxU(a, b) => {
                let (x, y) = swap(f(a, uf), f(b, uf));
                ENode::MaxU(x, y)
            }
            ENode::Select(c, a, b) => ENode::Select(f(c, uf), f(a, uf), f(b, uf)),
        }
    }

    fn children(&self) -> Vec<EId> {
        match self {
            ENode::Arg(_) | ENode::Const(_) => vec![],
            ENode::Neg(a)
            | ENode::Not(a)
            | ENode::Abs(a)
            | ENode::PopCnt(a)
            | ENode::Clz(a)
            | ENode::Ctz(a)
            | ENode::Bswap(a)
            | ENode::Blsr(a)
            | ENode::Blsi(a)
            | ENode::Blsmsk(a) => vec![*a],
            ENode::Add(a, b)
            | ENode::Sub(a, b)
            | ENode::Mul(a, b)
            | ENode::MulHiU(a, b)
            | ENode::UDiv(a, b)
            | ENode::URem(a, b)
            | ENode::And(a, b)
            | ENode::Or(a, b)
            | ENode::Xor(a, b)
            | ENode::AndNot(a, b)
            | ENode::Shl(a, b)
            | ENode::ShrU(a, b)
            | ENode::ShrS(a, b)
            | ENode::Rol(a, b)
            | ENode::Ror(a, b)
            | ENode::Eq(a, b)
            | ENode::Ne(a, b)
            | ENode::LtS(a, b)
            | ENode::LeS(a, b)
            | ENode::LtU(a, b)
            | ENode::LeU(a, b)
            | ENode::MinS(a, b)
            | ENode::MaxS(a, b)
            | ENode::MinU(a, b)
            | ENode::MaxU(a, b) => vec![*a, *b],
            ENode::Select(c, a, b) => vec![*c, *a, *b],
        }
    }
}

struct UnionFind {
    parents: Vec<EId>,
}

impl UnionFind {
    fn new() -> Self {
        Self {
            parents: Vec::new(),
        }
    }
    fn make_set(&mut self) -> EId {
        let id = self.parents.len() as EId;
        self.parents.push(id);
        id
    }
    fn find(&mut self, mut id: EId) -> EId {
        while self.parents[id as usize] != id {
            let gp = self.parents[self.parents[id as usize] as usize];
            self.parents[id as usize] = gp;
            id = gp;
        }
        id
    }
    fn union(&mut self, a: EId, b: EId) -> EId {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return ra;
        }
        self.parents[rb as usize] = ra;
        ra
    }
}

struct EClass {
    nodes: Vec<ENode>,
    parents: Vec<(ENode, EId)>,
    const_val: Option<i64>,
}

/// Hardware cost model calibrated for x86-64 (Intel Alder Lake i7-12700K).
#[derive(Clone, Copy, Debug)]
pub struct CostModel {
    pub use_bmi: bool,
    pub use_lea: bool,
}

impl Default for CostModel {
    fn default() -> Self {
        Self {
            use_bmi: true,
            use_lea: true,
        }
    }
}

impl CostModel {
    fn node_cost(&self, n: &ENode, classes: &HashMap<EId, EClass>) -> u32 {
        match n {
            ENode::Arg(_) => 0,
            ENode::Const(v) => {
                if *v == 0 || *v == 1 || *v == -1 {
                    0
                } else if *v >= i32::MIN as i64 && *v <= i32::MAX as i64 {
                    1
                } else {
                    2
                }
            }
            ENode::Add(a, b) => {
                // Pattern bonus: `(x << {1,2,3}) + y` lowers to a single 1-cycle LEA!
                if self.use_lea {
                    let is_small_shift = |id: EId| {
                        classes.get(&id).map_or(false, |cl| {
                            cl.nodes.iter().any(|cn| match cn {
                                ENode::Shl(_, sh) => classes
                                    .get(sh)
                                    .and_then(|s| s.const_val)
                                    .map_or(false, |k| (1..=3).contains(&k)),
                                _ => false,
                            })
                        })
                    };
                    if is_small_shift(*a) || is_small_shift(*b) {
                        return 1;
                    }
                }
                1
            }
            ENode::Sub(_, _)
            | ENode::Neg(_)
            | ENode::Not(_)
            | ENode::And(_, _)
            | ENode::Or(_, _)
            | ENode::Xor(_, _)
            | ENode::Shl(_, _)
            | ENode::ShrU(_, _)
            | ENode::ShrS(_, _)
            | ENode::Rol(_, _)
            | ENode::Ror(_, _)
            | ENode::Bswap(_) => 1,
            ENode::Blsr(_) | ENode::Blsi(_) | ENode::Blsmsk(_) | ENode::AndNot(_, _) => {
                if self.use_bmi { 1 } else { 4 }
            }
            ENode::Eq(_, _)
            | ENode::Ne(_, _)
            | ENode::LtS(_, _)
            | ENode::LeS(_, _)
            | ENode::LtU(_, _)
            | ENode::LeU(_, _)
            | ENode::MinS(_, _)
            | ENode::MaxS(_, _)
            | ENode::MinU(_, _)
            | ENode::MaxU(_, _)
            | ENode::Abs(_)
            | ENode::Select(_, _, _) => 2,
            ENode::Mul(_, _) | ENode::MulHiU(_, _) | ENode::PopCnt(_) | ENode::Clz(_) | ENode::Ctz(_) => 3,
            ENode::UDiv(_, _) | ENode::URem(_, _) => 24,
        }
    }
}

/// Exact Granlund–Montgomery (Hacker's Delight Ch. 10) 64-bit unsigned magic multiplier!
/// Proves exact equivalence `x / d` for ALL `x in 0..=u64::MAX`.
pub struct MagicDivU64 {
    pub multiplier: u64,
    pub add_indicator: bool,
    pub shift: u8,
}

pub fn compute_magic_udiv64(d: u64) -> Option<MagicDivU64> {
    if d <= 1 || d.is_power_of_two() {
        return None;
    }
    let two64: u128 = 1u128 << 64;
    let d128 = d as u128;
    let rem_2_64 = two64 % d128;
    let nc = (two64 - 1) - rem_2_64; // Largest multiple of d minus 1 below 2^64.

    let mut p: u32 = 64;
    let mut pow2_mod_d = rem_2_64; // (2^p) % d
    loop {
        // Compute (2^p - 1) % d
        let pow2m1_mod_d = if pow2_mod_d == 0 { d128 - 1 } else { pow2_mod_d - 1 };
        let delta = d128 - 1 - pow2m1_mod_d;
        // Check if 2^p > nc * delta using exact u128 comparison (p <= 128).
        let lhs_gt = if p == 128 {
            true
        } else {
            let lhs = 1u128 << p;
            match nc.checked_mul(delta) {
                Some(rhs) => lhs > rhs,
                None => false,
            }
        };
        if lhs_gt {
            // m = (2^p + delta) / d
            // Note: 2^p + delta is guaranteed divisible by d!
            let m = if p == 128 {
                // Split 2^128 = (2^128 - 1) + 1
                let q1 = u128::MAX / d128;
                let r1 = u128::MAX % d128;
                q1 + (r1 + 1 + delta) / d128
            } else {
                ((1u128 << p) + delta) / d128
            };
            let add_indicator = m >= two64;
            let multiplier = (m & (two64 - 1)) as u64;
            let shift = (p - 64) as u8;
            return Some(MagicDivU64 {
                multiplier,
                add_indicator,
                shift,
            });
        }
        p += 1;
        if p > 128 {
            return None;
        }
        pow2_mod_d = (pow2_mod_d * 2) % d128;
    }
}

/// Statistics from an E-Graph equality saturation run.
#[derive(Debug, Clone)]
pub struct SaturationStats {
    pub iterations: usize,
    pub total_eclasses: usize,
    pub total_enodes: usize,
    pub rewrites_applied: usize,
}

/// Equality Saturation E-Graph Superoptimizer for NOEMA.
pub struct EGraph {
    uf: UnionFind,
    classes: HashMap<EId, EClass>,
    hashcons: HashMap<ENode, EId>,
    worklist: Vec<EId>,
}

impl EGraph {
    pub fn new() -> Self {
        Self {
            uf: UnionFind::new(),
            classes: HashMap::new(),
            hashcons: HashMap::new(),
            worklist: Vec::new(),
        }
    }

    pub fn find(&mut self, id: EId) -> EId {
        self.uf.find(id)
    }

    pub fn add(&mut self, node: ENode) -> EId {
        let node = node.canonicalize(&mut self.uf);
        if let Some(&id) = self.hashcons.get(&node) {
            return self.uf.find(id);
        }
        let id = self.uf.make_set();
        let const_val = self.try_const_fold(&node);
        for c in node.children() {
            if let Some(cl) = self.classes.get_mut(&c) {
                cl.parents.push((node.clone(), id));
            }
        }
        self.hashcons.insert(node.clone(), id);
        self.classes.insert(
            id,
            EClass {
                nodes: vec![node],
                parents: Vec::new(),
                const_val,
            },
        );
        if let Some(cv) = const_val {
            // Also materialize the folded constant node inside the same e-class!
            let cnode = ENode::Const(cv);
            if !self.hashcons.contains_key(&cnode) {
                let cid = self.uf.make_set();
                self.hashcons.insert(cnode.clone(), cid);
                self.classes.insert(
                    cid,
                    EClass {
                        nodes: vec![cnode],
                        parents: Vec::new(),
                        const_val: Some(cv),
                    },
                );
                self.union(id, cid);
            } else {
                let cid = self.hashcons[&cnode];
                self.union(id, cid);
            }
        }
        self.uf.find(id)
    }

    fn get_const(&self, id: EId) -> Option<i64> {
        self.classes.get(&id).and_then(|c| c.const_val)
    }

    fn try_const_fold(&self, node: &ENode) -> Option<i64> {
        let c = |id: EId| self.get_const(id);
        Some(match *node {
            ENode::Const(v) => v,
            ENode::Arg(_) => return None,
            ENode::Neg(a) => c(a)?.wrapping_neg(),
            ENode::Not(a) => !c(a)?,
            ENode::Abs(a) => c(a)?.wrapping_abs(),
            ENode::PopCnt(a) => (c(a)? as u64).count_ones() as i64,
            ENode::Clz(a) => (c(a)? as u64).leading_zeros() as i64,
            ENode::Ctz(a) => (c(a)? as u64).trailing_zeros() as i64,
            ENode::Bswap(a) => (c(a)? as u64).swap_bytes() as i64,
            ENode::Blsr(a) => {
                let x = c(a)? as u64;
                (x & x.wrapping_sub(1)) as i64
            }
            ENode::Blsi(a) => {
                let x = c(a)? as u64;
                (x & x.wrapping_neg()) as i64
            }
            ENode::Blsmsk(a) => {
                let x = c(a)? as u64;
                (x ^ x.wrapping_sub(1)) as i64
            }
            ENode::Add(a, b) => c(a)?.wrapping_add(c(b)?),
            ENode::Sub(a, b) => c(a)?.wrapping_sub(c(b)?),
            ENode::Mul(a, b) => c(a)?.wrapping_mul(c(b)?),
            ENode::MulHiU(a, b) => (((c(a)? as u64 as u128) * (c(b)? as u64 as u128)) >> 64) as i64,
            ENode::UDiv(a, b) => {
                let y = c(b)? as u64;
                if y == 0 { 0 } else { ((c(a)? as u64) / y) as i64 }
            }
            ENode::URem(a, b) => {
                let y = c(b)? as u64;
                if y == 0 { 0 } else { ((c(a)? as u64) % y) as i64 }
            }
            ENode::And(a, b) => c(a)? & c(b)?,
            ENode::Or(a, b) => c(a)? | c(b)?,
            ENode::Xor(a, b) => c(a)? ^ c(b)?,
            ENode::AndNot(a, b) => (!c(a)?) & c(b)?,
            ENode::Shl(a, b) => c(a)?.wrapping_shl((c(b)? & 63) as u32),
            ENode::ShrU(a, b) => ((c(a)? as u64).wrapping_shr((c(b)? & 63) as u32)) as i64,
            ENode::ShrS(a, b) => c(a)?.wrapping_shr((c(b)? & 63) as u32),
            ENode::Rol(a, b) => (c(a)? as u64).rotate_left((c(b)? & 63) as u32) as i64,
            ENode::Ror(a, b) => (c(a)? as u64).rotate_right((c(b)? & 63) as u32) as i64,
            ENode::Eq(a, b) => (c(a)? == c(b)?) as i64,
            ENode::Ne(a, b) => (c(a)? != c(b)?) as i64,
            ENode::LtS(a, b) => (c(a)? < c(b)?) as i64,
            ENode::LeS(a, b) => (c(a)? <= c(b)?) as i64,
            ENode::LtU(a, b) => ((c(a)? as u64) < (c(b)? as u64)) as i64,
            ENode::LeU(a, b) => ((c(a)? as u64) <= (c(b)? as u64)) as i64,
            ENode::MinS(a, b) => c(a)?.min(c(b)?),
            ENode::MaxS(a, b) => c(a)?.max(c(b)?),
            ENode::MinU(a, b) => (c(a)? as u64).min(c(b)? as u64) as i64,
            ENode::MaxU(a, b) => (c(a)? as u64).max(c(b)? as u64) as i64,
            ENode::Select(cond, a, b) => {
                if c(cond)? != 0 { c(a)? } else { c(b)? }
            }
        })
    }

    pub fn union(&mut self, a: EId, b: EId) -> bool {
        let ra = self.uf.find(a);
        let rb = self.uf.find(b);
        if ra == rb {
            return false;
        }
        let root = self.uf.union(ra, rb);
        let merged = if root == ra { rb } else { ra };
        if let Some(mclass) = self.classes.remove(&merged) {
            if let Some(rclass) = self.classes.get_mut(&root) {
                rclass.nodes.extend(mclass.nodes);
                rclass.parents.extend(mclass.parents);
                if rclass.const_val.is_none() {
                    rclass.const_val = mclass.const_val;
                }
            }
        }
        self.worklist.push(root);
        true
    }

    pub fn rebuild(&mut self) {
        while !self.worklist.is_empty() {
            let todo: Vec<EId> = self.worklist.drain(..).collect();
            let mut uniq: HashSet<EId> = HashSet::new();
            for id in todo {
                uniq.insert(self.uf.find(id));
            }
            for id in uniq {
                self.repair(id);
            }
        }
        self.canonicalize_all_classes();
    }

    /// Re-canonicalize every e-node across all e-classes so no stale merged EIds ever persist.
    fn canonicalize_all_classes(&mut self) {
        let keys: Vec<EId> = self.classes.keys().copied().collect();
        for cid in keys {
            if let Some(cl) = self.classes.get_mut(&cid) {
                let mut seen = HashSet::new();
                let old = std::mem::take(&mut cl.nodes);
                for n in old {
                    let cn = n.canonicalize(&mut self.uf);
                    if seen.insert(cn.clone()) {
                        cl.nodes.push(cn);
                    }
                }
            }
        }
    }

    fn repair(&mut self, id: EId) {
        let parents = match self.classes.get_mut(&id) {
            Some(c) => std::mem::take(&mut c.parents),
            None => return,
        };
        let mut new_parents: HashMap<ENode, EId> = HashMap::new();
        for (pnode, pid) in parents {
            self.hashcons.remove(&pnode);
            let canon = pnode.canonicalize(&mut self.uf);
            let cpid = self.uf.find(pid);
            if let Some(&existing_pid) = new_parents.get(&canon) {
                self.union(existing_pid, cpid);
            } else {
                self.hashcons.insert(canon.clone(), cpid);
                new_parents.insert(canon, cpid);
            }
        }
        let root = self.uf.find(id);
        if let Some(cl) = self.classes.get_mut(&root) {
            // Deduplicate e-nodes inside class.
            let mut seen = HashSet::new();
            let old_nodes = std::mem::take(&mut cl.nodes);
            for n in old_nodes {
                let cn = n.canonicalize(&mut self.uf);
                if seen.insert(cn.clone()) {
                    cl.nodes.push(cn);
                }
            }
            cl.parents.extend(new_parents.into_iter());
        }
    }

    /// Load a NOEMA Graph into the E-Graph, returning root e-class IDs for its outputs.
    pub fn add_graph(&mut self, g: &Graph) -> Vec<EId> {
        let mut map = Vec::with_capacity(g.nodes.len());
        for op in &g.nodes {
            let m = |id: NodeId| map[id as usize];
            let enode = match *op {
                Op::Arg(i) => ENode::Arg(i),
                Op::Const(v) => ENode::Const(v),
                Op::Neg(a) => ENode::Neg(m(a)),
                Op::Not(a) => ENode::Not(m(a)),
                Op::Abs(a) => ENode::Abs(m(a)),
                Op::PopCnt(a) => ENode::PopCnt(m(a)),
                Op::Clz(a) => ENode::Clz(m(a)),
                Op::Ctz(a) => ENode::Ctz(m(a)),
                Op::Bswap(a) => ENode::Bswap(m(a)),
                Op::Blsr(a) => ENode::Blsr(m(a)),
                Op::Blsi(a) => ENode::Blsi(m(a)),
                Op::Blsmsk(a) => ENode::Blsmsk(m(a)),
                Op::Add(a, b) => ENode::Add(m(a), m(b)),
                Op::Sub(a, b) => ENode::Sub(m(a), m(b)),
                Op::Mul(a, b) => ENode::Mul(m(a), m(b)),
                Op::MulHiU(a, b) => ENode::MulHiU(m(a), m(b)),
                Op::UDiv(a, b) => ENode::UDiv(m(a), m(b)),
                Op::URem(a, b) => ENode::URem(m(a), m(b)),
                Op::And(a, b) => ENode::And(m(a), m(b)),
                Op::Or(a, b) => ENode::Or(m(a), m(b)),
                Op::Xor(a, b) => ENode::Xor(m(a), m(b)),
                Op::AndNot(a, b) => ENode::AndNot(m(a), m(b)),
                Op::Shl(a, b) => ENode::Shl(m(a), m(b)),
                Op::ShrU(a, b) => ENode::ShrU(m(a), m(b)),
                Op::ShrS(a, b) => ENode::ShrS(m(a), m(b)),
                Op::Rol(a, b) => ENode::Rol(m(a), m(b)),
                Op::Ror(a, b) => ENode::Ror(m(a), m(b)),
                Op::Eq(a, b) => ENode::Eq(m(a), m(b)),
                Op::Ne(a, b) => ENode::Ne(m(a), m(b)),
                Op::LtS(a, b) => ENode::LtS(m(a), m(b)),
                Op::LeS(a, b) => ENode::LeS(m(a), m(b)),
                Op::LtU(a, b) => ENode::LtU(m(a), m(b)),
                Op::LeU(a, b) => ENode::LeU(m(a), m(b)),
                Op::MinS(a, b) => ENode::MinS(m(a), m(b)),
                Op::MaxS(a, b) => ENode::MaxS(m(a), m(b)),
                Op::MinU(a, b) => ENode::MinU(m(a), m(b)),
                Op::MaxU(a, b) => ENode::MaxU(m(a), m(b)),
                Op::Select(c, a, b) => ENode::Select(m(c), m(a), m(b)),
                Op::Macro { .. } => panic!("expand macros before E-Graph saturation"),
                _ => panic!("f32 ops use Graph::fuse_f32_fma() rather than integer E-Graph"),
            };
            let eid = self.add(enode);
            map.push(eid);
        }
        self.rebuild();
        g.outputs.iter().map(|&o| self.find(map[o as usize])).collect()
    }

    /// Run Equality Saturation applying NOEMA's complete sound rewrite suite!
    pub fn saturate(&mut self, max_iters: usize, max_nodes: usize) -> SaturationStats {
        let mut rewrites_applied = 0usize;
        let mut iterations = 0usize;

        for iter in 0..max_iters {
            iterations = iter + 1;
            let total_nodes: usize = self.classes.values().map(|c| c.nodes.len()).sum();
            if total_nodes >= max_nodes {
                break;
            }

            // Snapshot current e-classes for clean read-then-apply saturation.
            let snapshot: Vec<(EId, Vec<ENode>, Option<i64>)> = self
                .classes
                .iter()
                .map(|(&id, cl)| (id, cl.nodes.clone(), cl.const_val))
                .collect();
            let const_map: HashMap<EId, i64> = snapshot
                .iter()
                .filter_map(|&(id, _, cv)| cv.map(|v| (id, v)))
                .collect();
            let nodes_map: HashMap<EId, Vec<ENode>> = snapshot
                .iter()
                .map(|(id, ns, _)| (*id, ns.clone()))
                .collect();

            let mut pending_unions: Vec<(EId, EId)> = Vec::new();
            let mut add_eq = |eg: &mut EGraph, lhs: EId, rhs: EId| {
                if eg.find(lhs) != eg.find(rhs) {
                    pending_unions.push((lhs, rhs));
                }
            };

            for &(cid, ref nodes, _) in &snapshot {
                for node in nodes {
                    match *node {
                        // --- ADD identities & strength patterns ---
                        ENode::Add(a, b) => {
                            if const_map.get(&a) == Some(&0) {
                                add_eq(self, cid, b);
                            }
                            if const_map.get(&b) == Some(&0) {
                                add_eq(self, cid, a);
                            }
                            if a == b {
                                let one = self.add(ENode::Const(1));
                                let sh = self.add(ENode::Shl(a, one));
                                add_eq(self, cid, sh);
                            }
                            // (x + c1) + c2 -> x + (c1 + c2)
                            if let Some(&c2) = const_map.get(&b) {
                                if let Some(anodes) = nodes_map.get(&a) {
                                    for an in anodes {
                                        if let ENode::Add(x, y) = *an {
                                            if let Some(&c1) = const_map.get(&y) {
                                                let sum = self.add(ENode::Const(c1.wrapping_add(c2)));
                                                let n = self.add(ENode::Add(x, sum));
                                                add_eq(self, cid, n);
                                            }
                                        }
                                        if let ENode::Sub(x, y) = *an {
                                            if y == b {
                                                add_eq(self, cid, x);
                                            }
                                        }
                                    }
                                }
                            }
                            // x + neg(y) -> x - y
                            if let Some(bnodes) = nodes_map.get(&b) {
                                for bn in bnodes {
                                    if let ENode::Neg(y) = *bn {
                                        let sub = self.add(ENode::Sub(a, y));
                                        add_eq(self, cid, sub);
                                    }
                                    if let ENode::Sub(x, y) = *bn {
                                        if y == a {
                                            add_eq(self, cid, x);
                                        }
                                    }
                                }
                            }
                            if let Some(anodes) = nodes_map.get(&a) {
                                for an in anodes {
                                    if let ENode::Neg(y) = *an {
                                        let sub = self.add(ENode::Sub(b, y));
                                        add_eq(self, cid, sub);
                                    }
                                }
                            }
                            // (x & y) + (x | y) -> x + y
                            if let (Some(anodes), Some(bnodes)) = (nodes_map.get(&a), nodes_map.get(&b)) {
                                for an in anodes {
                                    if let ENode::And(x1, y1) = *an {
                                        for bn in bnodes {
                                            if let ENode::Or(x2, y2) = *bn {
                                                if x1 == x2 && y1 == y2 {
                                                    let s = self.add(ENode::Add(x1, y1));
                                                    add_eq(self, cid, s);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // --- SUB identities ---
                        ENode::Sub(a, b) => {
                            if const_map.get(&b) == Some(&0) {
                                add_eq(self, cid, a);
                            }
                            if const_map.get(&a) == Some(&0) {
                                let n = self.add(ENode::Neg(b));
                                add_eq(self, cid, n);
                            }
                            if a == b {
                                let z = self.add(ENode::Const(0));
                                add_eq(self, cid, z);
                            }
                            // (x + y) - y -> x  and  x - (-y) -> x + y
                            if let Some(bnodes) = nodes_map.get(&b) {
                                for bn in bnodes {
                                    if let ENode::Neg(y) = *bn {
                                        let s = self.add(ENode::Add(a, y));
                                        add_eq(self, cid, s);
                                    }
                                }
                            }
                            if let Some(anodes) = nodes_map.get(&a) {
                                for an in anodes {
                                    if let ENode::Add(x, y) = *an {
                                        if y == b {
                                            add_eq(self, cid, x);
                                        } else if x == b {
                                            add_eq(self, cid, y);
                                        }
                                    }
                                    // (x | y) - (x & y) -> x ^ y
                                    if let ENode::Or(x1, y1) = *an {
                                        if let Some(bnodes) = nodes_map.get(&b) {
                                            for bn in bnodes {
                                                if let ENode::And(x2, y2) = *bn {
                                                    if x1 == x2 && y1 == y2 {
                                                        let xr = self.add(ENode::Xor(x1, y1));
                                                        add_eq(self, cid, xr);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // --- MUL strength reduction (shifts & 1-cycle LEA decompositions!) ---
                        ENode::Mul(a, b) => {
                            let const_mul_rhs = |eg: &mut EGraph, x: EId, c: i64| -> Option<EId> {
                                if c == 0 {
                                    Some(eg.add(ENode::Const(0)))
                                } else if c == 1 {
                                    Some(x)
                                } else if c == -1 {
                                    Some(eg.add(ENode::Neg(x)))
                                } else if c > 0 && (c as u64).is_power_of_two() {
                                    let k = eg.add(ENode::Const(c.trailing_zeros() as i64));
                                    Some(eg.add(ENode::Shl(x, k)))
                                } else if c == 3 || c == 5 || c == 9 {
                                    // Single 1-cycle LEA: (x << k) + x
                                    let shift = (c - 1).trailing_zeros() as i64;
                                    let k = eg.add(ENode::Const(shift));
                                    let sh = eg.add(ENode::Shl(x, k));
                                    Some(eg.add(ENode::Add(sh, x)))
                                } else if c == 7 || c == 15 {
                                    let shift = (c + 1).trailing_zeros() as i64;
                                    let k = eg.add(ENode::Const(shift));
                                    let sh = eg.add(ENode::Shl(x, k));
                                    Some(eg.add(ENode::Sub(sh, x)))
                                } else {
                                    None
                                }
                            };
                            if let Some(&cb) = const_map.get(&b) {
                                if let Some(rhs) = const_mul_rhs(self, a, cb) {
                                    add_eq(self, cid, rhs);
                                }
                            }
                            if let Some(&ca) = const_map.get(&a) {
                                if let Some(rhs) = const_mul_rhs(self, b, ca) {
                                    add_eq(self, cid, rhs);
                                }
                            }
                        }

                        // --- UDIV / UREM constant elimination via Granlund–Montgomery magic mul! ---
                        ENode::UDiv(a, b) => {
                            if let Some(&d_signed) = const_map.get(&b) {
                                let d = d_signed as u64;
                                if d == 1 {
                                    add_eq(self, cid, a);
                                } else if d > 0 && d.is_power_of_two() {
                                    let k = self.add(ENode::Const(d.trailing_zeros() as i64));
                                    let sh = self.add(ENode::ShrU(a, k));
                                    add_eq(self, cid, sh);
                                } else if let Some(magic) = compute_magic_udiv64(d) {
                                    let m = self.add(ENode::Const(magic.multiplier as i64));
                                    let q = self.add(ENode::MulHiU(a, m));
                                    let res = if !magic.add_indicator {
                                        if magic.shift == 0 {
                                            q
                                        } else {
                                            let s = self.add(ENode::Const(magic.shift as i64));
                                            self.add(ENode::ShrU(q, s))
                                        }
                                    } else {
                                        let diff = self.add(ENode::Sub(a, q));
                                        let one = self.add(ENode::Const(1));
                                        let half = self.add(ENode::ShrU(diff, one));
                                        let sum = self.add(ENode::Add(half, q));
                                        if magic.shift <= 1 {
                                            sum
                                        } else {
                                            let s = self.add(ENode::Const((magic.shift - 1) as i64));
                                            self.add(ENode::ShrU(sum, s))
                                        }
                                    };
                                    add_eq(self, cid, res);
                                }
                            }
                        }
                        ENode::URem(a, b) => {
                            if let Some(&d_signed) = const_map.get(&b) {
                                let d = d_signed as u64;
                                if d == 1 {
                                    let z = self.add(ENode::Const(0));
                                    add_eq(self, cid, z);
                                } else if d > 0 && d.is_power_of_two() {
                                    let mask = self.add(ENode::Const((d - 1) as i64));
                                    let res = self.add(ENode::And(a, mask));
                                    add_eq(self, cid, res);
                                } else if d >= 3 {
                                    // urem(a, d) = a - udiv(a, d) * d
                                    let q = self.add(ENode::UDiv(a, b));
                                    let prod = self.add(ENode::Mul(q, b));
                                    let rem = self.add(ENode::Sub(a, prod));
                                    add_eq(self, cid, rem);
                                }
                            }
                        }

                        // --- Bitwise & BMI1/BMI2 Hardware Idioms ---
                        ENode::And(a, b) => {
                            if const_map.get(&a) == Some(&0) || const_map.get(&b) == Some(&0) {
                                let z = self.add(ENode::Const(0));
                                add_eq(self, cid, z);
                            }
                            if const_map.get(&a) == Some(&-1) {
                                add_eq(self, cid, b);
                            }
                            if const_map.get(&b) == Some(&-1) {
                                add_eq(self, cid, a);
                            }
                            if a == b {
                                add_eq(self, cid, a);
                            }
                            // Check BMI1 patterns:
                            //   x & (x - 1) -> Blsr(x)
                            //   x & (-x)    -> Blsi(x)
                            //   (~x) & y    -> AndNot(x, y)
                            for &(p, q) in &[(a, b), (b, a)] {
                                if let Some(qnodes) = nodes_map.get(&q) {
                                    for qn in qnodes {
                                        match *qn {
                                            ENode::Sub(x, one_id) if x == p && const_map.get(&one_id) == Some(&1) => {
                                                let blsr = self.add(ENode::Blsr(p));
                                                add_eq(self, cid, blsr);
                                            }
                                            ENode::Add(x, m1_id) if x == p && const_map.get(&m1_id) == Some(&-1) => {
                                                let blsr = self.add(ENode::Blsr(p));
                                                add_eq(self, cid, blsr);
                                            }
                                            ENode::Add(m1_id, x) if x == p && const_map.get(&m1_id) == Some(&-1) => {
                                                let blsr = self.add(ENode::Blsr(p));
                                                add_eq(self, cid, blsr);
                                            }
                                            ENode::Neg(x) if x == p => {
                                                let blsi = self.add(ENode::Blsi(p));
                                                add_eq(self, cid, blsi);
                                            }
                                            ENode::Not(x) => {
                                                if x == p {
                                                    let z = self.add(ENode::Const(0));
                                                    add_eq(self, cid, z);
                                                } else {
                                                    let an = self.add(ENode::AndNot(x, p));
                                                    add_eq(self, cid, an);
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }

                        ENode::Or(a, b) => {
                            if const_map.get(&a) == Some(&0) {
                                add_eq(self, cid, b);
                            }
                            if const_map.get(&b) == Some(&0) {
                                add_eq(self, cid, a);
                            }
                            if const_map.get(&a) == Some(&-1) || const_map.get(&b) == Some(&-1) {
                                let m1 = self.add(ENode::Const(-1));
                                add_eq(self, cid, m1);
                            }
                            if a == b {
                                add_eq(self, cid, a);
                            }
                            // Rotate recognition: (x << k) | (x >>u (64 - k)) -> Rol(x, k)
                            for &(p, q) in &[(a, b), (b, a)] {
                                if let (Some(pnodes), Some(qnodes)) = (nodes_map.get(&p), nodes_map.get(&q)) {
                                    for pn in pnodes {
                                        if let ENode::Shl(x1, k1) = *pn {
                                            if let Some(&c1) = const_map.get(&k1) {
                                                let s1 = c1 & 63;
                                                if s1 > 0 && s1 < 64 {
                                                    for qn in qnodes {
                                                        if let ENode::ShrU(x2, k2) = *qn {
                                                            if x1 == x2 && const_map.get(&k2) == Some(&(64 - s1)) {
                                                                let k_id = self.add(ENode::Const(s1));
                                                                let rol = self.add(ENode::Rol(x1, k_id));
                                                                add_eq(self, cid, rol);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        ENode::Xor(a, b) => {
                            if const_map.get(&a) == Some(&0) {
                                add_eq(self, cid, b);
                            }
                            if const_map.get(&b) == Some(&0) {
                                add_eq(self, cid, a);
                            }
                            if const_map.get(&a) == Some(&-1) {
                                let n = self.add(ENode::Not(b));
                                add_eq(self, cid, n);
                            }
                            if const_map.get(&b) == Some(&-1) {
                                let n = self.add(ENode::Not(a));
                                add_eq(self, cid, n);
                            }
                            if a == b {
                                let z = self.add(ENode::Const(0));
                                add_eq(self, cid, z);
                            }
                            // (x ^ y) ^ y -> x  and  x ^ (x - 1) -> Blsmsk(x)
                            for &(p, q) in &[(a, b), (b, a)] {
                                if let Some(qnodes) = nodes_map.get(&q) {
                                    for qn in qnodes {
                                        match *qn {
                                            ENode::Xor(x, y) if x == p => add_eq(self, cid, y),
                                            ENode::Xor(x, y) if y == p => add_eq(self, cid, x),
                                            ENode::Sub(x, one_id) if x == p && const_map.get(&one_id) == Some(&1) => {
                                                let msk = self.add(ENode::Blsmsk(p));
                                                add_eq(self, cid, msk);
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }

                        // --- Unary involutions ---
                        ENode::Neg(a) => {
                            if let Some(anodes) = nodes_map.get(&a) {
                                for an in anodes {
                                    if let ENode::Neg(x) = *an {
                                        add_eq(self, cid, x);
                                    }
                                    if let ENode::Sub(x, y) = *an {
                                        let r = self.add(ENode::Sub(y, x));
                                        add_eq(self, cid, r);
                                    }
                                }
                            }
                        }
                        ENode::Not(a) => {
                            if let Some(anodes) = nodes_map.get(&a) {
                                for an in anodes {
                                    if let ENode::Not(x) = *an {
                                        add_eq(self, cid, x);
                                    }
                                }
                            }
                        }
                        ENode::Bswap(a) => {
                            if let Some(anodes) = nodes_map.get(&a) {
                                for an in anodes {
                                    if let ENode::Bswap(x) = *an {
                                        add_eq(self, cid, x);
                                    }
                                }
                            }
                        }
                        ENode::Abs(a) => {
                            if let Some(anodes) = nodes_map.get(&a) {
                                for an in anodes {
                                    if let ENode::Abs(x) = *an {
                                        let ab = self.add(ENode::Abs(x));
                                        add_eq(self, cid, ab);
                                    }
                                    if let ENode::Neg(x) = *an {
                                        let ab = self.add(ENode::Abs(x));
                                        add_eq(self, cid, ab);
                                    }
                                }
                            }
                        }

                        // --- Branchless Select / Min / Max / Abs Fusion ---
                        ENode::Select(cond, t, e) => {
                            if t == e {
                                add_eq(self, cid, t);
                            }
                            if let Some(&cv) = const_map.get(&cond) {
                                add_eq(self, cid, if cv != 0 { t } else { e });
                            }
                            if let Some(cnodes) = nodes_map.get(&cond) {
                                for cn in cnodes {
                                    match *cn {
                                        ENode::LtS(x, y) | ENode::LeS(x, y) => {
                                            if x == t && y == e {
                                                let m = self.add(ENode::MinS(x, y));
                                                add_eq(self, cid, m);
                                            } else if x == e && y == t {
                                                let m = self.add(ENode::MaxS(x, y));
                                                add_eq(self, cid, m);
                                            } else if const_map.get(&y) == Some(&0) {
                                                // select(x < 0, -x, x) -> abs(x)
                                                if x == e {
                                                    if let Some(tnodes) = nodes_map.get(&t) {
                                                        if tnodes.iter().any(|tn| matches!(*tn, ENode::Neg(z) if z == x)) {
                                                            let ab = self.add(ENode::Abs(x));
                                                            add_eq(self, cid, ab);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        ENode::LtU(x, y) | ENode::LeU(x, y) => {
                                            if x == t && y == e {
                                                let m = self.add(ENode::MinU(x, y));
                                                add_eq(self, cid, m);
                                            } else if x == e && y == t {
                                                let m = self.add(ENode::MaxU(x, y));
                                                add_eq(self, cid, m);
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }

                        // --- Min / Max idempotence & absorption ---
                        ENode::MinS(a, b) if a == b => add_eq(self, cid, a),
                        ENode::MaxS(a, b) if a == b => add_eq(self, cid, a),
                        ENode::MinU(a, b) if a == b => add_eq(self, cid, a),
                        ENode::MaxU(a, b) if a == b => add_eq(self, cid, a),

                        // --- Shift / Rotate constant-zero & combining ---
                        ENode::Shl(a, b) | ENode::ShrU(a, b) | ENode::ShrS(a, b)
                        | ENode::Rol(a, b) | ENode::Ror(a, b) => {
                            if const_map.get(&b).map_or(false, |&k| (k & 63) == 0) {
                                add_eq(self, cid, a);
                            }
                        }

                        _ => {}
                    }
                }
            }

            let mut changed = false;
            for (lhs, rhs) in pending_unions {
                if self.union(lhs, rhs) {
                    changed = true;
                    rewrites_applied += 1;
                }
            }
            self.rebuild();
            if !changed {
                break;
            }
        }

        let total_enodes = self.classes.values().map(|c| c.nodes.len()).sum();
        SaturationStats {
            iterations,
            total_eclasses: self.classes.len(),
            total_enodes,
            rewrites_applied,
        }
    }

    /// Extract the globally lowest-cost NOEMA Graph from the saturated E-Graph.
    pub fn extract(&mut self, arity: u8, roots: &[EId], cost_model: CostModel) -> Graph {
        self.canonicalize_all_classes();
        let roots: Vec<EId> = roots.iter().map(|&r| self.find(r)).collect();

        // Bottom-up fixed-point minimum cost calculation (handles cycles cleanly).
        let mut best: HashMap<EId, (u32, ENode)> = HashMap::new();
        loop {
            let mut changed = false;
            for (&cid, cl) in &self.classes {
                for node in &cl.nodes {
                    let mut total: Option<u32> = Some(cost_model.node_cost(node, &self.classes));
                    for ch in node.children() {
                        if let Some((cc, _)) = best.get(&ch) {
                            total = total.and_then(|t| t.checked_add(*cc));
                        } else {
                            total = None;
                            break;
                        }
                    }
                    if let Some(cost) = total {
                        let better = match best.get(&cid) {
                            None => true,
                            Some((old_c, _)) => cost < *old_c,
                        };
                        if better {
                            best.insert(cid, (cost, node.clone()));
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Materialize shared DAG recursively (with memoization so shared e-classes stay shared!).
        let mut out = Graph::new(arity);
        let mut memo: HashMap<EId, NodeId> = HashMap::new();

        fn build_node(
            id: EId,
            best: &HashMap<EId, (u32, ENode)>,
            out: &mut Graph,
            memo: &mut HashMap<EId, NodeId>,
        ) -> NodeId {
            if let Some(&nid) = memo.get(&id) {
                return nid;
            }
            let node = best[&id].1.clone();
            let op = match node {
                ENode::Arg(i) => Op::Arg(i),
                ENode::Const(v) => Op::Const(v),
                ENode::Neg(a) => Op::Neg(build_node(a, best, out, memo)),
                ENode::Not(a) => Op::Not(build_node(a, best, out, memo)),
                ENode::Abs(a) => Op::Abs(build_node(a, best, out, memo)),
                ENode::PopCnt(a) => Op::PopCnt(build_node(a, best, out, memo)),
                ENode::Clz(a) => Op::Clz(build_node(a, best, out, memo)),
                ENode::Ctz(a) => Op::Ctz(build_node(a, best, out, memo)),
                ENode::Bswap(a) => Op::Bswap(build_node(a, best, out, memo)),
                ENode::Blsr(a) => Op::Blsr(build_node(a, best, out, memo)),
                ENode::Blsi(a) => Op::Blsi(build_node(a, best, out, memo)),
                ENode::Blsmsk(a) => Op::Blsmsk(build_node(a, best, out, memo)),
                ENode::Add(a, b) => Op::Add(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::Sub(a, b) => Op::Sub(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::Mul(a, b) => Op::Mul(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::MulHiU(a, b) => Op::MulHiU(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::UDiv(a, b) => Op::UDiv(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::URem(a, b) => Op::URem(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::And(a, b) => Op::And(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::Or(a, b) => Op::Or(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::Xor(a, b) => Op::Xor(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::AndNot(a, b) => Op::AndNot(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::Shl(a, b) => Op::Shl(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::ShrU(a, b) => Op::ShrU(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::ShrS(a, b) => Op::ShrS(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::Rol(a, b) => Op::Rol(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::Ror(a, b) => Op::Ror(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::Eq(a, b) => Op::Eq(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::Ne(a, b) => Op::Ne(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::LtS(a, b) => Op::LtS(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::LeS(a, b) => Op::LeS(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::LtU(a, b) => Op::LtU(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::LeU(a, b) => Op::LeU(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::MinS(a, b) => Op::MinS(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::MaxS(a, b) => Op::MaxS(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::MinU(a, b) => Op::MinU(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::MaxU(a, b) => Op::MaxU(
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
                ENode::Select(c, a, b) => Op::Select(
                    build_node(c, best, out, memo),
                    build_node(a, best, out, memo),
                    build_node(b, best, out, memo),
                ),
            };
            let nid = out.add(op);
            memo.insert(id, nid);
            nid
        }

        let mut out_ids = Vec::with_capacity(roots.len());
        for &r in &roots {
            out_ids.push(build_node(r, &best, &mut out, &mut memo));
        }
        out.outputs = out_ids;
        out.compact()
    }
}

/// Convenience entry point: saturate a NOEMA graph and extract the lowest-cost equivalent graph.
pub fn superoptimize(g: &Graph, cost_model: CostModel) -> (Graph, SaturationStats) {
    let mut eg = EGraph::new();
    let roots = eg.add_graph(g);
    let stats = eg.saturate(12, 4096);
    let optimized = eg.extract(g.arity, &roots, cost_model);
    (optimized, stats)
}
