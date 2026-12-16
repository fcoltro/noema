use crate::ir::{Graph, Op, Program, ProgramKind};

/// Reference semantics interpreter for NOEMA graphs.
/// Defines exact ground-truth operational semantics (total, deterministic, zero UB).
pub fn eval_graph(g: &Graph, args: &[i64]) -> Vec<i64> {
    let mut vals = vec![0i64; g.nodes.len()];
    for (i, op) in g.nodes.iter().enumerate() {
        vals[i] = match op {
            Op::Arg(idx) => *args.get(*idx as usize).unwrap_or(&0),
            Op::Const(v) => *v,
            Op::Neg(a) => vals[*a as usize].wrapping_neg(),
            Op::Not(a) => !vals[*a as usize],
            Op::Abs(a) => vals[*a as usize].wrapping_abs(),
            Op::PopCnt(a) => (vals[*a as usize] as u64).count_ones() as i64,
            Op::Clz(a) => (vals[*a as usize] as u64).leading_zeros() as i64,
            Op::Ctz(a) => (vals[*a as usize] as u64).trailing_zeros() as i64,
            Op::Bswap(a) => (vals[*a as usize] as u64).swap_bytes() as i64,
            Op::Blsr(a) => {
                let x = vals[*a as usize] as u64;
                (x & x.wrapping_sub(1)) as i64
            }
            Op::Blsi(a) => {
                let x = vals[*a as usize] as u64;
                (x & x.wrapping_neg()) as i64
            }
            Op::Blsmsk(a) => {
                let x = vals[*a as usize] as u64;
                (x ^ x.wrapping_sub(1)) as i64
            }
            Op::Add(a, b) => vals[*a as usize].wrapping_add(vals[*b as usize]),
            Op::Sub(a, b) => vals[*a as usize].wrapping_sub(vals[*b as usize]),
            Op::Mul(a, b) => vals[*a as usize].wrapping_mul(vals[*b as usize]),
            Op::MulHiU(a, b) => {
                let x = vals[*a as usize] as u64 as u128;
                let y = vals[*b as usize] as u64 as u128;
                ((x * y) >> 64) as u64 as i64
            }
            Op::UDiv(a, b) => {
                let x = vals[*a as usize] as u64;
                let y = vals[*b as usize] as u64;
                if y == 0 { 0 } else { (x / y) as i64 }
            }
            Op::URem(a, b) => {
                let x = vals[*a as usize] as u64;
                let y = vals[*b as usize] as u64;
                if y == 0 { 0 } else { (x % y) as i64 }
            }
            Op::And(a, b) => vals[*a as usize] & vals[*b as usize],
            Op::Or(a, b) => vals[*a as usize] | vals[*b as usize],
            Op::Xor(a, b) => vals[*a as usize] ^ vals[*b as usize],
            Op::AndNot(a, b) => (!vals[*a as usize]) & vals[*b as usize],
            Op::Shl(a, b) => vals[*a as usize].wrapping_shl((vals[*b as usize] & 63) as u32),
            Op::ShrU(a, b) => {
                ((vals[*a as usize] as u64).wrapping_shr((vals[*b as usize] & 63) as u32)) as i64
            }
            Op::ShrS(a, b) => vals[*a as usize].wrapping_shr((vals[*b as usize] & 63) as u32),
            Op::Rol(a, b) => {
                (vals[*a as usize] as u64).rotate_left((vals[*b as usize] & 63) as u32) as i64
            }
            Op::Ror(a, b) => {
                (vals[*a as usize] as u64).rotate_right((vals[*b as usize] & 63) as u32) as i64
            }
            Op::Eq(a, b) => (vals[*a as usize] == vals[*b as usize]) as i64,
            Op::Ne(a, b) => (vals[*a as usize] != vals[*b as usize]) as i64,
            Op::LtS(a, b) => (vals[*a as usize] < vals[*b as usize]) as i64,
            Op::LeS(a, b) => (vals[*a as usize] <= vals[*b as usize]) as i64,
            Op::LtU(a, b) => ((vals[*a as usize] as u64) < (vals[*b as usize] as u64)) as i64,
            Op::LeU(a, b) => ((vals[*a as usize] as u64) <= (vals[*b as usize] as u64)) as i64,
            Op::MinS(a, b) => vals[*a as usize].min(vals[*b as usize]),
            Op::MaxS(a, b) => vals[*a as usize].max(vals[*b as usize]),
            Op::MinU(a, b) => (vals[*a as usize] as u64).min(vals[*b as usize] as u64) as i64,
            Op::MaxU(a, b) => (vals[*a as usize] as u64).max(vals[*b as usize] as u64) as i64,
            Op::Select(c, a, b) => {
                if vals[*c as usize] != 0 {
                    vals[*a as usize]
                } else {
                    vals[*b as usize]
                }
            }
            Op::Macro { .. } => {
                panic!("Macro op must be expanded via ConceptLibrary before evaluation")
            }
            _ if op.is_float() => {
                panic!("Use eval_f32_graph / eval_map_f32 for f32 floating-point graphs")
            }
            _ => unreachable!(),
        };
    }
    g.outputs.iter().map(|&id| vals[id as usize]).collect()
}

pub fn eval_scalar(g: &Graph, args: &[i64]) -> i64 {
    eval_graph(g, args)[0]
}

pub fn eval_array_program(prog: &Program, data: &[i64], p0: i64, p1: i64) -> i64 {
    match &prog.kind {
        ProgramKind::ArrayFold { init, combine, .. } => {
            let mut acc = *init;
            for &x in data {
                let v = eval_scalar(&prog.graph, &[x, p0, p1]);
                acc = combine.apply(acc, v);
            }
            acc
        }
        ProgramKind::ArrayScan { .. } => {
            let mut state = p0;
            for &x in data {
                state = eval_scalar(&prog.graph, &[state, x, p1]);
            }
            state
        }
        _ => panic!("not an array program"),
    }
}

/// Reference semantics interpreter for IEEE-754 `f32` NOEMA DAGs (exact hardware FMA semantics).
pub fn eval_f32_graph(g: &Graph, args: &[f32]) -> f32 {
    let mut vals = vec![0.0f32; g.nodes.len()];
    for (i, op) in g.nodes.iter().enumerate() {
        vals[i] = match *op {
            Op::Arg(idx) => *args.get(idx as usize).unwrap_or(&0.0),
            Op::FConst(bits) => f32::from_bits(bits),
            Op::FNeg(a) => -vals[a as usize],
            Op::FAbs(a) => vals[a as usize].abs(),
            Op::FSqrt(a) => vals[a as usize].sqrt(),
            Op::FAdd(a, b) => vals[a as usize] + vals[b as usize],
            Op::FSub(a, b) => vals[a as usize] - vals[b as usize],
            Op::FMul(a, b) => vals[a as usize] * vals[b as usize],
            Op::FDiv(a, b) => vals[a as usize] / vals[b as usize],
            Op::FMin(a, b) => vals[a as usize].min(vals[b as usize]),
            Op::FMax(a, b) => vals[a as usize].max(vals[b as usize]),
            Op::FFma(a, b, c) => vals[a as usize].mul_add(vals[b as usize], vals[c as usize]),
            _ => panic!("non-f32 op {:?} inside f32 graph", op),
        };
    }
    vals[g.outputs[0] as usize]
}

pub fn eval_map_f32(prog: &Program, input: &[f32], out: &mut [f32], p0: f32) {
    for (&x, dst) in input.iter().zip(out.iter_mut()) {
        *dst = eval_f32_graph(&prog.graph, &[x, p0]);
    }
}

/// Reference semantics interpreter for `ArrayFilter` (returns number of elements written to `out`).
pub fn eval_array_filter(prog: &Program, input: &[i64], out: &mut [i64], p0: i64) -> usize {
    let mut w = 0usize;
    for &x in input {
        if eval_scalar(&prog.graph, &[x, p0]) != 0 {
            out[w] = x;
            w += 1;
        }
    }
    w
}
