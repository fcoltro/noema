use std::collections::HashMap;

use crate::ir::{Graph, Hash128, Op};

/// Literal encoding: positive lit = 2*var, negative lit = 2*var + 1.
pub type Lit = u32;

#[inline]
pub fn pos(v: u32) -> Lit {
    v << 1
}

#[inline]
pub fn neg(l: Lit) -> Lit {
    l ^ 1
}

#[inline]
pub fn var(l: Lit) -> usize {
    (l >> 1) as usize
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SatResult {
    Sat(Vec<bool>),
    Unsat,
    Unknown,
}

/// Clean, zero-dependency MiniSat-style CDCL SAT solver with:
/// - 2-Watched Literals for fast BCP
/// - 1-UIP conflict-driven clause learning & non-chronological backjumping
/// - VSIDS activity heuristic + phase saving + Luby-like conflict restarts
pub struct CdclSolver {
    n_vars: usize,
    clauses: Vec<Vec<Lit>>,
    watches: Vec<Vec<usize>>,
    assigns: Vec<i8>, // 0 = undef, 1 = true, -1 = false
    phase: Vec<bool>, // saved polarity
    level: Vec<u32>,
    reason: Vec<Option<usize>>,
    trail: Vec<Lit>,
    trail_lim: Vec<usize>,
    qhead: usize,
    activity: Vec<f64>,
    var_inc: f64,
    unsat_root: bool,
}

impl CdclSolver {
    pub fn new() -> Self {
        Self {
            n_vars: 0,
            clauses: Vec::new(),
            watches: Vec::new(),
            assigns: Vec::new(),
            phase: Vec::new(),
            level: Vec::new(),
            reason: Vec::new(),
            trail: Vec::new(),
            trail_lim: Vec::new(),
            qhead: 0,
            activity: Vec::new(),
            var_inc: 1.0,
            unsat_root: false,
        }
    }

    pub fn new_var(&mut self) -> u32 {
        let v = self.n_vars as u32;
        self.n_vars += 1;
        self.watches.push(Vec::new());
        self.watches.push(Vec::new());
        self.assigns.push(0);
        self.phase.push(false);
        self.level.push(0);
        self.reason.push(None);
        self.activity.push(0.0);
        v
    }

    #[inline]
    fn lit_val(&self, l: Lit) -> i8 {
        let v = self.assigns[var(l)];
        if (l & 1) == 0 { v } else { -v }
    }

    fn current_level(&self) -> u32 {
        self.trail_lim.len() as u32
    }

    fn enqueue(&mut self, l: Lit, reason: Option<usize>) -> bool {
        let val = self.lit_val(l);
        if val != 0 {
            return val > 0;
        }
        let v = var(l);
        self.assigns[v] = if (l & 1) == 0 { 1 } else { -1 };
        self.phase[v] = (l & 1) == 0;
        self.level[v] = self.current_level();
        self.reason[v] = reason;
        self.trail.push(l);
        true
    }

    pub fn add_clause(&mut self, mut lits: Vec<Lit>) {
        if self.unsat_root {
            return;
        }
        // Remove duplicates and check tautologies.
        lits.sort_unstable();
        lits.dedup();
        for w in lits.windows(2) {
            if w[0] == neg(w[1]) {
                return; // tautology
            }
        }
        // Simplify against root-level assignments.
        let mut filtered = Vec::with_capacity(lits.len());
        for l in lits {
            let v = self.lit_val(l);
            if v == 1 {
                return;
            }
            if v == 0 {
                filtered.push(l);
            }
        }
        match filtered.len() {
            0 => {
                self.unsat_root = true;
            }
            1 => {
                if !self.enqueue(filtered[0], None) {
                    self.unsat_root = true;
                }
            }
            _ => {
                let ci = self.clauses.len();
                let w0 = filtered[0];
                let w1 = filtered[1];
                self.clauses.push(filtered);
                self.watches[w0 as usize].push(ci);
                self.watches[w1 as usize].push(ci);
            }
        }
    }

    fn propagate(&mut self) -> Option<usize> {
        while self.qhead < self.trail.len() {
            let p = self.trail[self.qhead];
            self.qhead += 1;
            let false_lit = neg(p);

            let ws = std::mem::take(&mut self.watches[false_lit as usize]);
            let mut keep = Vec::with_capacity(ws.len());
            let mut conflict = None;

            let mut idx = 0;
            while idx < ws.len() {
                let ci = ws[idx];
                idx += 1;

                // Ensure clause[1] == false_lit.
                if self.clauses[ci][0] == false_lit {
                    self.clauses[ci].swap(0, 1);
                }
                let first = self.clauses[ci][0];
                if self.lit_val(first) == 1 {
                    keep.push(ci);
                    continue;
                }

                // Look for replacement watched literal.
                let mut found_replacement = None;
                for k in 2..self.clauses[ci].len() {
                    let cand = self.clauses[ci][k];
                    if self.lit_val(cand) != -1 {
                        found_replacement = Some(k);
                        break;
                    }
                }
                if let Some(k) = found_replacement {
                    self.clauses[ci].swap(1, k);
                    let new_w = self.clauses[ci][1];
                    self.watches[new_w as usize].push(ci);
                } else {
                    keep.push(ci);
                    if self.lit_val(first) == -1 {
                        conflict = Some(ci);
                        // Preserve remaining watchers.
                        keep.extend_from_slice(&ws[idx..]);
                        self.qhead = self.trail.len();
                        break;
                    } else {
                        self.enqueue(first, Some(ci));
                    }
                }
            }

            // Re-attach watchers (note: new watches on false_lit wouldn't occur here).
            self.watches[false_lit as usize].extend(keep);
            if conflict.is_some() {
                return conflict;
            }
        }
        None
    }

    fn bump_var(&mut self, v: usize) {
        self.activity[v] += self.var_inc;
        if self.activity[v] > 1e100 {
            for a in &mut self.activity {
                *a *= 1e-100;
            }
            self.var_inc *= 1e-100;
        }
    }

    fn decay_activity(&mut self) {
        self.var_inc /= 0.95;
    }

    fn backtrack(&mut self, target_level: u32) {
        while self.current_level() > target_level {
            let lim = self.trail_lim.pop().unwrap();
            while self.trail.len() > lim {
                let l = self.trail.pop().unwrap();
                let v = var(l);
                self.assigns[v] = 0;
                self.reason[v] = None;
            }
        }
        self.qhead = self.trail.len();
    }

    fn analyze(&mut self, mut confl: usize) -> (Vec<Lit>, u32) {
        let cur_lvl = self.current_level();
        let mut seen = vec![false; self.n_vars];
        let mut learnt = vec![0u32]; // slot 0 reserved for 1-UIP
        let mut counter = 0usize;
        let mut p: Option<Lit> = None;
        let mut t_idx = self.trail.len();

        loop {
            let clause = self.clauses[confl].clone();
            let start = if p.is_some() { 1 } else { 0 };
            for &q in &clause[start..] {
                if Some(q) == p {
                    continue;
                }
                let v = var(q);
                if !seen[v] && self.level[v] > 0 {
                    seen[v] = true;
                    self.bump_var(v);
                    if self.level[v] == cur_lvl {
                        counter += 1;
                    } else {
                        learnt.push(q);
                    }
                }
            }
            // Walk back on trail to next seen literal.
            let next_p = loop {
                t_idx -= 1;
                let l = self.trail[t_idx];
                if seen[var(l)] {
                    break l;
                }
            };
            p = Some(next_p);
            let v = var(next_p);
            seen[v] = false;
            counter -= 1;
            if counter == 0 {
                learnt[0] = neg(next_p);
                break;
            }
            confl = self.reason[v].expect("non-UIP literal on current level must have reason");
        }

        let bt_level = if learnt.len() == 1 {
            0
        } else {
            let mut max_i = 1;
            let mut max_lvl = self.level[var(learnt[1])];
            for i in 2..learnt.len() {
                let lvl = self.level[var(learnt[i])];
                if lvl > max_lvl {
                    max_lvl = lvl;
                    max_i = i;
                }
            }
            learnt.swap(1, max_i);
            max_lvl
        };

        self.decay_activity();
        (learnt, bt_level)
    }

    fn pick_branch_var(&self) -> Option<usize> {
        let mut best_v = None;
        let mut best_act = -1.0f64;
        for v in 0..self.n_vars {
            if self.assigns[v] == 0 && self.activity[v] > best_act {
                best_act = self.activity[v];
                best_v = Some(v);
            }
        }
        best_v
    }

    pub fn solve(&mut self, max_conflicts: usize) -> SatResult {
        if self.unsat_root {
            return SatResult::Unsat;
        }
        let mut conflicts = 0usize;
        let mut restart_limit = 100usize;
        let mut conflicts_since_restart = 0usize;

        loop {
            if let Some(confl) = self.propagate() {
                conflicts += 1;
                conflicts_since_restart += 1;
                if self.current_level() == 0 {
                    return SatResult::Unsat;
                }
                if conflicts >= max_conflicts {
                    return SatResult::Unknown;
                }
                let (learnt, bt_level) = self.analyze(confl);
                self.backtrack(bt_level);
                if learnt.len() == 1 {
                    if !self.enqueue(learnt[0], None) {
                        return SatResult::Unsat;
                    }
                } else {
                    let ci = self.clauses.len();
                    let w0 = learnt[0];
                    let w1 = learnt[1];
                    self.clauses.push(learnt);
                    self.watches[w0 as usize].push(ci);
                    self.watches[w1 as usize].push(ci);
                    self.enqueue(w0, Some(ci));
                }
                if conflicts_since_restart >= restart_limit {
                    conflicts_since_restart = 0;
                    restart_limit = (restart_limit as f64 * 1.5) as usize;
                    self.backtrack(0);
                }
            } else if let Some(v) = self.pick_branch_var() {
                self.trail_lim.push(self.trail.len());
                let lit = if self.phase[v] { pos(v as u32) } else { neg(pos(v as u32)) };
                self.enqueue(lit, None);
            } else {
                let model = self.assigns.iter().map(|&a| a == 1).collect();
                return SatResult::Sat(model);
            }
        }
    }
}

/// 64-bit Bit-Vector Tseitin Circuit Builder over CdclSolver.
pub struct BvBuilder {
    pub solver: CdclSolver,
    pub lit_true: Lit,
    pub lit_false: Lit,
    merkle_cache: HashMap<Hash128, (Bv64, Option<i64>)>,
    and_cache: HashMap<(Lit, Lit), Lit>,
    or_cache: HashMap<(Lit, Lit), Lit>,
    xor_cache: HashMap<(Lit, Lit), Lit>,
    mux_cache: HashMap<(Lit, Lit, Lit), Lit>,
}

pub type Bv64 = [Lit; 64];

impl BvBuilder {
    pub fn new() -> Self {
        let mut solver = CdclSolver::new();
        let tv = solver.new_var();
        let lit_true = pos(tv);
        let lit_false = neg(lit_true);
        solver.add_clause(vec![lit_true]);
        Self {
            solver,
            lit_true,
            lit_false,
            merkle_cache: HashMap::new(),
            and_cache: HashMap::new(),
            or_cache: HashMap::new(),
            xor_cache: HashMap::new(),
            mux_cache: HashMap::new(),
        }
    }

    pub fn new_bv(&mut self) -> Bv64 {
        let mut bits = [0u32; 64];
        for b in &mut bits {
            *b = pos(self.solver.new_var());
        }
        bits
    }

    pub fn const_bv(&self, val: u64) -> Bv64 {
        let mut bits = [0u32; 64];
        for i in 0..64 {
            bits[i] = if ((val >> i) & 1) != 0 {
                self.lit_true
            } else {
                self.lit_false
            };
        }
        bits
    }

    pub fn gate_and(&mut self, a: Lit, b: Lit) -> Lit {
        if a == self.lit_false || b == self.lit_false || a == neg(b) {
            return self.lit_false;
        }
        if a == self.lit_true {
            return b;
        }
        if b == self.lit_true || a == b {
            return a;
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&z) = self.and_cache.get(&key) {
            return z;
        }
        let z = pos(self.solver.new_var());
        self.solver.add_clause(vec![neg(a), neg(b), z]);
        self.solver.add_clause(vec![a, neg(z)]);
        self.solver.add_clause(vec![b, neg(z)]);
        self.and_cache.insert(key, z);
        z
    }

    pub fn gate_or(&mut self, a: Lit, b: Lit) -> Lit {
        if a == self.lit_true || b == self.lit_true || a == neg(b) {
            return self.lit_true;
        }
        if a == self.lit_false {
            return b;
        }
        if b == self.lit_false || a == b {
            return a;
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&z) = self.or_cache.get(&key) {
            return z;
        }
        let z = pos(self.solver.new_var());
        self.solver.add_clause(vec![a, b, neg(z)]);
        self.solver.add_clause(vec![neg(a), z]);
        self.solver.add_clause(vec![neg(b), z]);
        self.or_cache.insert(key, z);
        z
    }

    pub fn gate_xor(&mut self, a: Lit, b: Lit) -> Lit {
        if a == self.lit_false {
            return b;
        }
        if b == self.lit_false {
            return a;
        }
        if a == self.lit_true {
            return neg(b);
        }
        if b == self.lit_true {
            return neg(a);
        }
        if a == b {
            return self.lit_false;
        }
        if a == neg(b) {
            return self.lit_true;
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&z) = self.xor_cache.get(&key) {
            return z;
        }
        let z = pos(self.solver.new_var());
        self.solver.add_clause(vec![neg(a), neg(b), neg(z)]);
        self.solver.add_clause(vec![a, b, neg(z)]);
        self.solver.add_clause(vec![a, neg(b), z]);
        self.solver.add_clause(vec![neg(a), b, z]);
        self.xor_cache.insert(key, z);
        z
    }

    pub fn gate_mux(&mut self, s: Lit, t: Lit, e: Lit) -> Lit {
        if s == self.lit_true {
            return t;
        }
        if s == self.lit_false {
            return e;
        }
        if t == e {
            return t;
        }
        if t == self.lit_true && e == self.lit_false {
            return s;
        }
        if t == self.lit_false && e == self.lit_true {
            return neg(s);
        }
        let key = (s, t, e);
        if let Some(&z) = self.mux_cache.get(&key) {
            return z;
        }
        let z = pos(self.solver.new_var());
        self.solver.add_clause(vec![neg(s), neg(t), z]);
        self.solver.add_clause(vec![neg(s), t, neg(z)]);
        self.solver.add_clause(vec![s, neg(e), z]);
        self.solver.add_clause(vec![s, e, neg(z)]);
        self.solver.add_clause(vec![neg(t), neg(e), z]);
        self.solver.add_clause(vec![t, e, neg(z)]);
        self.mux_cache.insert(key, z);
        z
    }

    pub fn bv_not(&self, a: &Bv64) -> Bv64 {
        let mut out = [0u32; 64];
        for i in 0..64 {
            out[i] = neg(a[i]);
        }
        out
    }

    pub fn bv_and(&mut self, a: &Bv64, b: &Bv64) -> Bv64 {
        let mut out = [0u32; 64];
        for i in 0..64 {
            out[i] = self.gate_and(a[i], b[i]);
        }
        out
    }

    pub fn bv_or(&mut self, a: &Bv64, b: &Bv64) -> Bv64 {
        let mut out = [0u32; 64];
        for i in 0..64 {
            out[i] = self.gate_or(a[i], b[i]);
        }
        out
    }

    pub fn bv_xor(&mut self, a: &Bv64, b: &Bv64) -> Bv64 {
        let mut out = [0u32; 64];
        for i in 0..64 {
            out[i] = self.gate_xor(a[i], b[i]);
        }
        out
    }

    pub fn bv_add_carry(&mut self, a: &Bv64, b: &Bv64, mut carry: Lit) -> (Bv64, Lit) {
        let mut out = [0u32; 64];
        for i in 0..64 {
            let axb = self.gate_xor(a[i], b[i]);
            out[i] = self.gate_xor(axb, carry);
            let ab = self.gate_and(a[i], b[i]);
            let c_axb = self.gate_and(carry, axb);
            carry = self.gate_or(ab, c_axb);
        }
        (out, carry)
    }

    pub fn bv_add(&mut self, a: &Bv64, b: &Bv64) -> Bv64 {
        self.bv_add_carry(a, b, self.lit_false).0
    }

    pub fn bv_sub(&mut self, a: &Bv64, b: &Bv64) -> Bv64 {
        let nb = self.bv_not(b);
        self.bv_add_carry(a, &nb, self.lit_true).0
    }

    pub fn bv_neg(&mut self, a: &Bv64) -> Bv64 {
        let zero = self.const_bv(0);
        self.bv_sub(&zero, a)
    }

    pub fn bv_mux(&mut self, sel: Lit, a: &Bv64, b: &Bv64) -> Bv64 {
        let mut out = [0u32; 64];
        for i in 0..64 {
            out[i] = self.gate_mux(sel, a[i], b[i]);
        }
        out
    }

    pub fn bv_is_nonzero(&mut self, a: &Bv64) -> Lit {
        let mut acc = self.lit_false;
        for &bit in a {
            acc = self.gate_or(acc, bit);
        }
        acc
    }

    pub fn bv_eq_bit(&mut self, a: &Bv64, b: &Bv64) -> Lit {
        let diff = self.bv_xor(a, b);
        neg(self.bv_is_nonzero(&diff))
    }

    pub fn bv_lt_u_bit(&mut self, a: &Bv64, b: &Bv64) -> Lit {
        let nb = self.bv_not(b);
        let (_, cout) = self.bv_add_carry(a, &nb, self.lit_true);
        neg(cout)
    }

    pub fn bv_lt_s_bit(&mut self, a: &Bv64, b: &Bv64) -> Lit {
        let mut sa = *a;
        let mut sb = *b;
        sa[63] = neg(sa[63]);
        sb[63] = neg(sb[63]);
        self.bv_lt_u_bit(&sa, &sb)
    }

    pub fn bit_to_bv(&self, bit: Lit) -> Bv64 {
        let mut out = [self.lit_false; 64];
        out[0] = bit;
        out
    }

    pub fn bv_shl(&mut self, a: &Bv64, amt: &Bv64) -> Bv64 {
        let mut cur = *a;
        for stage in 0..6 {
            let shift = 1usize << stage;
            let s = amt[stage];
            let mut next = [self.lit_false; 64];
            for i in 0..64 {
                let shifted = if i >= shift { cur[i - shift] } else { self.lit_false };
                next[i] = self.gate_mux(s, shifted, cur[i]);
            }
            cur = next;
        }
        cur
    }

    pub fn bv_shr_u(&mut self, a: &Bv64, amt: &Bv64) -> Bv64 {
        let mut cur = *a;
        for stage in 0..6 {
            let shift = 1usize << stage;
            let s = amt[stage];
            let mut next = [self.lit_false; 64];
            for i in 0..64 {
                let shifted = if i + shift < 64 { cur[i + shift] } else { self.lit_false };
                next[i] = self.gate_mux(s, shifted, cur[i]);
            }
            cur = next;
        }
        cur
    }

    pub fn bv_shr_s(&mut self, a: &Bv64, amt: &Bv64) -> Bv64 {
        let sign = a[63];
        let mut cur = *a;
        for stage in 0..6 {
            let shift = 1usize << stage;
            let s = amt[stage];
            let mut next = [self.lit_false; 64];
            for i in 0..64 {
                let shifted = if i + shift < 64 { cur[i + shift] } else { sign };
                next[i] = self.gate_mux(s, shifted, cur[i]);
            }
            cur = next;
        }
        cur
    }

    pub fn bv_rol(&mut self, a: &Bv64, amt: &Bv64) -> Bv64 {
        let mut cur = *a;
        for stage in 0..6 {
            let shift = 1usize << stage;
            let s = amt[stage];
            let mut next = [self.lit_false; 64];
            for i in 0..64 {
                let shifted = cur[(i + 64 - shift) & 63];
                next[i] = self.gate_mux(s, shifted, cur[i]);
            }
            cur = next;
        }
        cur
    }

    pub fn bv_ror(&mut self, a: &Bv64, amt: &Bv64) -> Bv64 {
        let mut cur = *a;
        for stage in 0..6 {
            let shift = 1usize << stage;
            let s = amt[stage];
            let mut next = [self.lit_false; 64];
            for i in 0..64 {
                let shifted = cur[(i + shift) & 63];
                next[i] = self.gate_mux(s, shifted, cur[i]);
            }
            cur = next;
        }
        cur
    }

    pub fn bv_bswap(&self, a: &Bv64) -> Bv64 {
        let mut out = [self.lit_false; 64];
        for byte in 0..8 {
            let src_byte = 7 - byte;
            for bit in 0..8 {
                out[byte * 8 + bit] = a[src_byte * 8 + bit];
            }
        }
        out
    }

    pub fn bv_clz(&mut self, a: &Bv64) -> Bv64 {
        // Priority encoder from MSB down to LSB.
        let mut res = self.const_bv(64);
        for i in 0..64 {
            let k = self.const_bv((63 - i) as u64);
            res = self.bv_mux(a[i], &k, &res);
        }
        res
    }

    pub fn bv_ctz(&mut self, a: &Bv64) -> Bv64 {
        let mut res = self.const_bv(64);
        for i in (0..64).rev() {
            let k = self.const_bv(i as u64);
            res = self.bv_mux(a[i], &k, &res);
        }
        res
    }

    pub fn bv_popcnt(&mut self, a: &Bv64) -> Bv64 {
        // Compact ripple-counter adder tree for 64 single bits -> 7-bit result.
        let mut acc = vec![self.lit_false; 7];
        for &bit in a {
            let mut carry = bit;
            for j in 0..7 {
                let sum = self.gate_xor(acc[j], carry);
                carry = self.gate_and(acc[j], carry);
                acc[j] = sum;
            }
        }
        let mut out = [self.lit_false; 64];
        for j in 0..7 {
            out[j] = acc[j];
        }
        out
    }

    /// Constant-multiplier bit-blasting (shift-and-add).
    pub fn bv_mul_const(&mut self, a: &Bv64, c: u64) -> Bv64 {
        let mut acc = self.const_bv(0);
        for bit in 0..64 {
            if ((c >> bit) & 1) != 0 {
                let mut shifted = [self.lit_false; 64];
                for i in bit..64 {
                    shifted[i] = a[i - bit];
                }
                acc = self.bv_add(&acc, &shifted);
            }
        }
        acc
    }

    /// Lower a NOEMA DAG into a 64-bit SAT circuit.
    /// Returns `None` if the DAG contains heavy non-linear ops (general variable mul/div)
    /// that exceed bit-blasting tractability.
    pub fn lower_graph(&mut self, g: &Graph, arg_bvs: &[Bv64]) -> Option<Vec<Bv64>> {
        let mut vals: Vec<Bv64> = Vec::with_capacity(g.nodes.len());
        let mut const_vals: Vec<Option<i64>> = Vec::with_capacity(g.nodes.len());

        for (i, op) in g.nodes.iter().enumerate() {
            let h = g.hashes[i];
            if let Some(&(cached_bv, cached_c)) = self.merkle_cache.get(&h) {
                vals.push(cached_bv);
                const_vals.push(cached_c);
                continue;
            }
            let (bv, cval) = match op {
                Op::Arg(i) => (arg_bvs[*i as usize], None),
                Op::Const(v) => (self.const_bv(*v as u64), Some(*v)),
                Op::Neg(a) => (self.bv_neg(&vals[*a as usize]), None),
                Op::Not(a) => (self.bv_not(&vals[*a as usize]), None),
                Op::Abs(a) => {
                    let va = vals[*a as usize];
                    let na = self.bv_neg(&va);
                    (self.bv_mux(va[63], &na, &va), None)
                }
                Op::PopCnt(a) => (self.bv_popcnt(&vals[*a as usize]), None),
                Op::Clz(a) => (self.bv_clz(&vals[*a as usize]), None),
                Op::Ctz(a) => (self.bv_ctz(&vals[*a as usize]), None),
                Op::Bswap(a) => (self.bv_bswap(&vals[*a as usize]), None),
                Op::Blsr(a) => {
                    let va = vals[*a as usize];
                    let one = self.const_bv(1);
                    let sub1 = self.bv_sub(&va, &one);
                    (self.bv_and(&va, &sub1), None)
                }
                Op::Blsi(a) => {
                    let va = vals[*a as usize];
                    let neg_a = self.bv_neg(&va);
                    (self.bv_and(&va, &neg_a), None)
                }
                Op::Blsmsk(a) => {
                    let va = vals[*a as usize];
                    let one = self.const_bv(1);
                    let sub1 = self.bv_sub(&va, &one);
                    (self.bv_xor(&va, &sub1), None)
                }
                Op::Add(a, b) => (self.bv_add(&vals[*a as usize], &vals[*b as usize]), None),
                Op::Sub(a, b) => (self.bv_sub(&vals[*a as usize], &vals[*b as usize]), None),
                Op::Mul(a, b) => {
                    if let Some(cb) = const_vals[*b as usize] {
                        if (cb as u64).count_ones() <= 10 {
                            (self.bv_mul_const(&vals[*a as usize], cb as u64), None)
                        } else {
                            return None;
                        }
                    } else if let Some(ca) = const_vals[*a as usize] {
                        if (ca as u64).count_ones() <= 10 {
                            (self.bv_mul_const(&vals[*b as usize], ca as u64), None)
                        } else {
                            return None;
                        }
                    } else {
                        return None;
                    }
                }
                Op::MulHiU(_, _) | Op::UDiv(_, _) | Op::URem(_, _) => return None,
                Op::And(a, b) => (self.bv_and(&vals[*a as usize], &vals[*b as usize]), None),
                Op::Or(a, b) => (self.bv_or(&vals[*a as usize], &vals[*b as usize]), None),
                Op::Xor(a, b) => (self.bv_xor(&vals[*a as usize], &vals[*b as usize]), None),
                Op::AndNot(a, b) => {
                    let na = self.bv_not(&vals[*a as usize]);
                    (self.bv_and(&na, &vals[*b as usize]), None)
                }
                Op::Shl(a, b) => (self.bv_shl(&vals[*a as usize], &vals[*b as usize]), None),
                Op::ShrU(a, b) => (self.bv_shr_u(&vals[*a as usize], &vals[*b as usize]), None),
                Op::ShrS(a, b) => (self.bv_shr_s(&vals[*a as usize], &vals[*b as usize]), None),
                Op::Rol(a, b) => (self.bv_rol(&vals[*a as usize], &vals[*b as usize]), None),
                Op::Ror(a, b) => (self.bv_ror(&vals[*a as usize], &vals[*b as usize]), None),
                Op::Eq(a, b) => {
                    let bit = self.bv_eq_bit(&vals[*a as usize], &vals[*b as usize]);
                    (self.bit_to_bv(bit), None)
                }
                Op::Ne(a, b) => {
                    let bit = neg(self.bv_eq_bit(&vals[*a as usize], &vals[*b as usize]));
                    (self.bit_to_bv(bit), None)
                }
                Op::LtS(a, b) => {
                    let bit = self.bv_lt_s_bit(&vals[*a as usize], &vals[*b as usize]);
                    (self.bit_to_bv(bit), None)
                }
                Op::LeS(a, b) => {
                    let bit = neg(self.bv_lt_s_bit(&vals[*b as usize], &vals[*a as usize]));
                    (self.bit_to_bv(bit), None)
                }
                Op::LtU(a, b) => {
                    let bit = self.bv_lt_u_bit(&vals[*a as usize], &vals[*b as usize]);
                    (self.bit_to_bv(bit), None)
                }
                Op::LeU(a, b) => {
                    let bit = neg(self.bv_lt_u_bit(&vals[*b as usize], &vals[*a as usize]));
                    (self.bit_to_bv(bit), None)
                }
                Op::MinS(a, b) => {
                    let va = vals[*a as usize];
                    let vb = vals[*b as usize];
                    let lt = self.bv_lt_s_bit(&va, &vb);
                    (self.bv_mux(lt, &va, &vb), None)
                }
                Op::MaxS(a, b) => {
                    let va = vals[*a as usize];
                    let vb = vals[*b as usize];
                    let lt = self.bv_lt_s_bit(&va, &vb);
                    (self.bv_mux(lt, &vb, &va), None)
                }
                Op::MinU(a, b) => {
                    let va = vals[*a as usize];
                    let vb = vals[*b as usize];
                    let lt = self.bv_lt_u_bit(&va, &vb);
                    (self.bv_mux(lt, &va, &vb), None)
                }
                Op::MaxU(a, b) => {
                    let va = vals[*a as usize];
                    let vb = vals[*b as usize];
                    let lt = self.bv_lt_u_bit(&va, &vb);
                    (self.bv_mux(lt, &vb, &va), None)
                }
                Op::Select(c, a, b) => {
                    let cond = self.bv_is_nonzero(&vals[*c as usize]);
                    (self.bv_mux(cond, &vals[*a as usize], &vals[*b as usize]), None)
                }
                Op::Macro { .. } => return None,
                _ if op.is_float() => return None,
                _ => return None,
            };
            self.merkle_cache.insert(h, (bv, cval));
            vals.push(bv);
            const_vals.push(cval);
        }
        Some(g.outputs.iter().map(|&id| vals[id as usize]).collect())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EquivalenceProof {
    /// Mathematically proved equivalent over ALL 2^(64*arity) inputs via CDCL SAT (UNSAT miter).
    ProvedAllInputs,
    /// Disproved with an exact bit-level counterexample `(inputs)`!
    Counterexample(Vec<i64>),
    /// Formula contained non-linear ops or hit SAT conflict budget.
    Inconclusive,
}

/// Formally check if two NOEMA Graphs compute the exact same 64-bit output(s)
/// over EVERY possible input combination using bit-blasted CDCL SAT!
pub fn prove_graphs_equivalent(a: &Graph, b: &Graph, max_conflicts: usize) -> EquivalenceProof {
    if a.arity != b.arity || a.outputs.len() != b.outputs.len() {
        return EquivalenceProof::Inconclusive;
    }
    if a.root_hash() == b.root_hash() {
        return EquivalenceProof::ProvedAllInputs;
    }
    let mut bvb = BvBuilder::new();
    let arg_bvs: Vec<Bv64> = (0..a.arity).map(|_| bvb.new_bv()).collect();
    let outs_a = match bvb.lower_graph(a, &arg_bvs) {
        Some(v) => v,
        None => return EquivalenceProof::Inconclusive,
    };
    let outs_b = match bvb.lower_graph(b, &arg_bvs) {
        Some(v) => v,
        None => return EquivalenceProof::Inconclusive,
    };

    // Assert miter: at least one output differs in at least one bit.
    let mut any_diff = bvb.lit_false;
    for (oa, ob) in outs_a.iter().zip(outs_b.iter()) {
        let eq = bvb.bv_eq_bit(oa, ob);
        any_diff = bvb.gate_or(any_diff, neg(eq));
    }
    bvb.solver.add_clause(vec![any_diff]);

    match bvb.solver.solve(max_conflicts) {
        SatResult::Unsat => EquivalenceProof::ProvedAllInputs,
        SatResult::Sat(model) => {
            let mut cex = Vec::with_capacity(arg_bvs.len());
            for bv in &arg_bvs {
                let mut val = 0u64;
                for i in 0..64 {
                    let l = bv[i];
                    let v_val = model[var(l)];
                    let bit = if (l & 1) == 0 { v_val } else { !v_val };
                    if bit {
                        val |= 1u64 << i;
                    }
                }
                cex.push(val as i64);
            }
            EquivalenceProof::Counterexample(cex)
        }
        SatResult::Unknown => EquivalenceProof::Inconclusive,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OverflowProof {
    /// Mathematically proved via 64-bit CDCL SAT (UNSAT): ZERO signed 64-bit overflows
    /// can ever occur in any arithmetic node across EVERY input within `arg_bounds`!
    ProvedNoOverflow,
    /// Disproved with a concrete input vector inside `arg_bounds` that triggers signed i64 overflow!
    Counterexample(Vec<i64>),
    /// Formula contained unsupported non-linear ops or exceeded SAT conflict budget.
    Inconclusive,
}

impl std::fmt::Display for OverflowProof {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OverflowProof::ProvedNoOverflow => write!(f, "SAT PROVED (0 signed overflows in domain)"),
            OverflowProof::Counterexample(cex) => write!(f, "OVERFLOW COUNTEREXAMPLE {cex:?}"),
            OverflowProof::Inconclusive => write!(f, "INCONCLUSIVE"),
        }
    }
}

/// Formally prove via 64-bit bit-blasted CDCL SAT whether ANY intermediate `Add`, `Sub`, `Neg`,
/// `Abs`, or constant `Mul` node in `g` can ever overflow signed 64-bit `i64` for inputs satisfying
/// `arg_bounds[i] = (lo_i, hi_i)` (inclusive).
pub fn prove_no_signed_overflow(
    g: &Graph,
    arg_bounds: &[(i64, i64)],
    max_conflicts: usize,
) -> OverflowProof {
    let g = g.compact();
    let mut bvb = BvBuilder::new();
    let arg_bvs: Vec<Bv64> = (0..g.arity).map(|_| bvb.new_bv()).collect();

    // Constrain each argument to [lo, hi] (signed 64-bit inclusive).
    for (i, bv) in arg_bvs.iter().enumerate() {
        if let Some(&(lo, hi)) = arg_bounds.get(i) {
            if lo > hi {
                return OverflowProof::ProvedNoOverflow;
            }
            let lo_bv = bvb.const_bv(lo as u64);
            let hi_bv = bvb.const_bv(hi as u64);
            let lt_lo = bvb.bv_lt_s_bit(bv, &lo_bv);
            let gt_hi = bvb.bv_lt_s_bit(&hi_bv, bv);
            bvb.solver.add_clause(vec![neg(lt_lo)]);
            bvb.solver.add_clause(vec![neg(gt_hi)]);
        }
    }

    let min_i64_bv = bvb.const_bv(i64::MIN as u64);
    let mut vals: Vec<Bv64> = Vec::with_capacity(g.nodes.len());
    let mut const_vals: Vec<Option<i64>> = Vec::with_capacity(g.nodes.len());
    let mut ov_lits: Vec<Lit> = Vec::new();

    for op in &g.nodes {
        let (bv, cval) = match op {
            Op::Arg(i) => (arg_bvs[*i as usize], None),
            Op::Const(v) => (bvb.const_bv(*v as u64), Some(*v)),
            Op::Neg(a) => {
                let va = vals[*a as usize];
                let ov = bvb.bv_eq_bit(&va, &min_i64_bv);
                ov_lits.push(ov);
                (bvb.bv_neg(&va), const_vals[*a as usize].map(|v| v.wrapping_neg()))
            }
            Op::Not(a) => (bvb.bv_not(&vals[*a as usize]), const_vals[*a as usize].map(|v| !v)),
            Op::Abs(a) => {
                let va = vals[*a as usize];
                let ov = bvb.bv_eq_bit(&va, &min_i64_bv);
                ov_lits.push(ov);
                let na = bvb.bv_neg(&va);
                (bvb.bv_mux(va[63], &na, &va), const_vals[*a as usize].map(|v| v.wrapping_abs()))
            }
            Op::PopCnt(a) => (bvb.bv_popcnt(&vals[*a as usize]), None),
            Op::Clz(a) => (bvb.bv_clz(&vals[*a as usize]), None),
            Op::Ctz(a) => (bvb.bv_ctz(&vals[*a as usize]), None),
            Op::Bswap(a) => (bvb.bv_bswap(&vals[*a as usize]), None),
            Op::Blsr(a) => {
                let va = vals[*a as usize];
                let one = bvb.const_bv(1);
                let s = bvb.bv_sub(&va, &one);
                (bvb.bv_and(&va, &s), None)
            }
            Op::Blsi(a) => {
                let va = vals[*a as usize];
                let na = bvb.bv_neg(&va);
                (bvb.bv_and(&va, &na), None)
            }
            Op::Blsmsk(a) => {
                let va = vals[*a as usize];
                let one = bvb.const_bv(1);
                let s = bvb.bv_sub(&va, &one);
                (bvb.bv_xor(&va, &s), None)
            }
            Op::Add(a, b) => {
                let va = vals[*a as usize];
                let vb = vals[*b as usize];
                let sum = bvb.bv_add(&va, &vb);
                let same_sign = neg(bvb.gate_xor(va[63], vb[63]));
                let diff_out = bvb.gate_xor(va[63], sum[63]);
                let ov = bvb.gate_and(same_sign, diff_out);
                ov_lits.push(ov);
                (sum, None)
            }
            Op::Sub(a, b) => {
                let va = vals[*a as usize];
                let vb = vals[*b as usize];
                let diff = bvb.bv_sub(&va, &vb);
                let diff_sign = bvb.gate_xor(va[63], vb[63]);
                let diff_out = bvb.gate_xor(va[63], diff[63]);
                let ov = bvb.gate_and(diff_sign, diff_out);
                ov_lits.push(ov);
                (diff, None)
            }
            Op::Mul(a, b) => {
                let (vx, c) = if let Some(cb) = const_vals[*b as usize] {
                    (vals[*a as usize], cb)
                } else if let Some(ca) = const_vals[*a as usize] {
                    (vals[*b as usize], ca)
                } else {
                    return OverflowProof::Inconclusive;
                };
                // Exact signed 64-bit multiplication overflow predicate for `vx * c`!
                if c == -1 {
                    let ov = bvb.bv_eq_bit(&vx, &min_i64_bv);
                    ov_lits.push(ov);
                } else if c > 1 {
                    let lo_ok = bvb.const_bv((i64::MIN / c) as u64);
                    let hi_ok = bvb.const_bv((i64::MAX / c) as u64);
                    let too_lo = bvb.bv_lt_s_bit(&vx, &lo_ok);
                    let too_hi = bvb.bv_lt_s_bit(&hi_ok, &vx);
                    let ov = bvb.gate_or(too_lo, too_hi);
                    ov_lits.push(ov);
                } else if c < -1 {
                    let lo_ok = bvb.const_bv((i64::MAX / c) as u64);
                    let hi_ok = bvb.const_bv((i64::MIN / c) as u64);
                    let too_lo = bvb.bv_lt_s_bit(&vx, &lo_ok);
                    let too_hi = bvb.bv_lt_s_bit(&hi_ok, &vx);
                    let ov = bvb.gate_or(too_lo, too_hi);
                    ov_lits.push(ov);
                }
                let prod = if c >= 0 {
                    if (c as u64).count_ones() <= 10 {
                        bvb.bv_mul_const(&vx, c as u64)
                    } else {
                        return OverflowProof::Inconclusive;
                    }
                } else {
                    let mag = c.wrapping_neg() as u64;
                    if mag.count_ones() <= 10 {
                        let p = bvb.bv_mul_const(&vx, mag);
                        bvb.bv_neg(&p)
                    } else {
                        return OverflowProof::Inconclusive;
                    }
                };
                (prod, None)
            }
            Op::And(a, b) => (bvb.bv_and(&vals[*a as usize], &vals[*b as usize]), None),
            Op::Or(a, b) => (bvb.bv_or(&vals[*a as usize], &vals[*b as usize]), None),
            Op::Xor(a, b) => (bvb.bv_xor(&vals[*a as usize], &vals[*b as usize]), None),
            Op::AndNot(a, b) => {
                let na = bvb.bv_not(&vals[*a as usize]);
                (bvb.bv_and(&na, &vals[*b as usize]), None)
            }
            Op::Shl(a, b) => (bvb.bv_shl(&vals[*a as usize], &vals[*b as usize]), None),
            Op::ShrU(a, b) => (bvb.bv_shr_u(&vals[*a as usize], &vals[*b as usize]), None),
            Op::ShrS(a, b) => (bvb.bv_shr_s(&vals[*a as usize], &vals[*b as usize]), None),
            Op::Rol(a, b) => (bvb.bv_rol(&vals[*a as usize], &vals[*b as usize]), None),
            Op::Ror(a, b) => (bvb.bv_ror(&vals[*a as usize], &vals[*b as usize]), None),
            Op::Eq(a, b) => {
                let bit = bvb.bv_eq_bit(&vals[*a as usize], &vals[*b as usize]);
                (bvb.bit_to_bv(bit), None)
            }
            Op::Ne(a, b) => {
                let bit = neg(bvb.bv_eq_bit(&vals[*a as usize], &vals[*b as usize]));
                (bvb.bit_to_bv(bit), None)
            }
            Op::LtS(a, b) => {
                let bit = bvb.bv_lt_s_bit(&vals[*a as usize], &vals[*b as usize]);
                (bvb.bit_to_bv(bit), None)
            }
            Op::LeS(a, b) => {
                let bit = neg(bvb.bv_lt_s_bit(&vals[*b as usize], &vals[*a as usize]));
                (bvb.bit_to_bv(bit), None)
            }
            Op::LtU(a, b) => {
                let bit = bvb.bv_lt_u_bit(&vals[*a as usize], &vals[*b as usize]);
                (bvb.bit_to_bv(bit), None)
            }
            Op::LeU(a, b) => {
                let bit = neg(bvb.bv_lt_u_bit(&vals[*b as usize], &vals[*a as usize]));
                (bvb.bit_to_bv(bit), None)
            }
            Op::MinS(a, b) => {
                let va = vals[*a as usize];
                let vb = vals[*b as usize];
                let lt = bvb.bv_lt_s_bit(&va, &vb);
                (bvb.bv_mux(lt, &va, &vb), None)
            }
            Op::MaxS(a, b) => {
                let va = vals[*a as usize];
                let vb = vals[*b as usize];
                let lt = bvb.bv_lt_s_bit(&va, &vb);
                (bvb.bv_mux(lt, &vb, &va), None)
            }
            Op::MinU(a, b) => {
                let va = vals[*a as usize];
                let vb = vals[*b as usize];
                let lt = bvb.bv_lt_u_bit(&va, &vb);
                (bvb.bv_mux(lt, &va, &vb), None)
            }
            Op::MaxU(a, b) => {
                let va = vals[*a as usize];
                let vb = vals[*b as usize];
                let lt = bvb.bv_lt_u_bit(&va, &vb);
                (bvb.bv_mux(lt, &vb, &va), None)
            }
            Op::Select(c, a, b) => {
                let cond = bvb.bv_is_nonzero(&vals[*c as usize]);
                (bvb.bv_mux(cond, &vals[*a as usize], &vals[*b as usize]), None)
            }
            _ => return OverflowProof::Inconclusive,
        };
        vals.push(bv);
        const_vals.push(cval);
    }

    if ov_lits.is_empty() {
        return OverflowProof::ProvedNoOverflow;
    }

    let mut any_ov = bvb.lit_false;
    for l in ov_lits {
        any_ov = bvb.gate_or(any_ov, l);
    }
    bvb.solver.add_clause(vec![any_ov]);

    match bvb.solver.solve(max_conflicts) {
        SatResult::Unsat => OverflowProof::ProvedNoOverflow,
        SatResult::Sat(model) => {
            let mut cex = Vec::with_capacity(arg_bvs.len());
            for bv in &arg_bvs {
                let mut val = 0u64;
                for i in 0..64 {
                    let l = bv[i];
                    let v_val = model[var(l)];
                    let bit = if (l & 1) == 0 { v_val } else { !v_val };
                    if bit {
                        val |= 1u64 << i;
                    }
                }
                cex.push(val as i64);
            }
            OverflowProof::Counterexample(cex)
        }
        SatResult::Unknown => OverflowProof::Inconclusive,
    }
}
