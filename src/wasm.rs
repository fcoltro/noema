//! Zero-Dependency Binary **WebAssembly 1.0 (`.wasm`)** Compiler & Stack-Machine Verifier!
//!
//! Lowers NOEMA `.nma` Merkle DAGs (`Scalar`, `InPlaceTuple`, `ArrayFold`, `DotI8`, `ArrayMapF32`)
//! straight into spec-compliant WebAssembly 1.0 binary modules (`\0asm`, LEB128 sections, exported
//! linear memory & functions) executable in any browser, V8/Node.js, Wasmtime, or edge WASI host.

use crate::ir::{CombineOp, Graph, Op, Program, ProgramKind};

pub const WASM_MAGIC: [u8; 4] = [0x00, 0x61, 0x73, 0x6D]; // "\0asm"
pub const WASM_VERSION_1: [u8; 4] = [0x01, 0x00, 0x00, 0x00];

const TY_I32: u8 = 0x7F;
const TY_I64: u8 = 0x7E;
const TY_F32: u8 = 0x7D;

fn push_uleb128(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn push_sleb128(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if !done {
            byte |= 0x80;
        }
        out.push(byte);
        if done {
            break;
        }
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    push_uleb128(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_uleb128(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

fn emit_local_get(code: &mut Vec<u8>, idx: u32) {
    code.push(0x20);
    push_uleb128(code, idx as u64);
}
fn emit_local_set(code: &mut Vec<u8>, idx: u32) {
    code.push(0x21);
    push_uleb128(code, idx as u64);
}
fn emit_i32_const(code: &mut Vec<u8>, v: i32) {
    code.push(0x41);
    push_sleb128(code, v as i64);
}
fn emit_i64_const(code: &mut Vec<u8>, v: i64) {
    code.push(0x42);
    push_sleb128(code, v);
}
fn emit_f32_const(code: &mut Vec<u8>, bits: u32) {
    code.push(0x43);
    code.extend_from_slice(&bits.to_le_bytes());
}

/// Emit WebAssembly 1.0 instructions for an integer SSA DAG.
/// Node `i` writes its `i64` result into local `node_base + i` (except `Arg(a)` maps to `arg_locals[a]`).
fn emit_wasm_i64_dag(
    code: &mut Vec<u8>,
    g: &Graph,
    arg_locals: &[u32],
    node_base: u32,
    tmp_a: u32,
    tmp_b: u32,
) -> Result<Vec<u32>, String> {
    let mut loc = Vec::with_capacity(g.nodes.len());
    for (i, op) in g.nodes.iter().enumerate() {
        if let Op::Arg(a) = *op {
            loc.push(arg_locals[a as usize]);
            continue;
        }
        let dst = node_base + (i as u32);
        match *op {
            Op::Arg(_) => unreachable!(),
            Op::Const(v) => emit_i64_const(code, v),
            Op::Neg(a) => {
                emit_i64_const(code, 0);
                emit_local_get(code, loc[a as usize]);
                code.push(0x7D); // i64.sub
            }
            Op::Not(a) => {
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, -1);
                code.push(0x85); // i64.xor
            }
            Op::Abs(a) => {
                // select(a, 0 - a, a >= 0)
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, 0);
                emit_local_get(code, loc[a as usize]);
                code.push(0x7D);
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, 0);
                code.push(0x59); // i64.ge_s
                code.push(0x1B); // select
            }
            Op::PopCnt(a) => {
                emit_local_get(code, loc[a as usize]);
                code.push(0x7B); // i64.popcnt
            }
            Op::Clz(a) => {
                emit_local_get(code, loc[a as usize]);
                code.push(0x79); // i64.clz
            }
            Op::Ctz(a) => {
                emit_local_get(code, loc[a as usize]);
                code.push(0x7A); // i64.ctz
            }
            Op::Bswap(a) => {
                // 3-step SWAR 64-bit byte swap: rotr 32 -> swap 16-bit halves -> swap adjacent bytes
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, 32);
                code.push(0x8A); // i64.rotr
                emit_local_set(code, tmp_a);

                let m16 = 0x0000_FFFF_0000_FFFFu64 as i64;
                emit_local_get(code, tmp_a);
                emit_i64_const(code, m16);
                code.push(0x83);
                emit_i64_const(code, 16);
                code.push(0x86);
                emit_local_get(code, tmp_a);
                emit_i64_const(code, 16);
                code.push(0x88);
                emit_i64_const(code, m16);
                code.push(0x83);
                code.push(0x84);
                emit_local_set(code, tmp_a);

                let m8 = 0x00FF_00FF_00FF_00FFu64 as i64;
                emit_local_get(code, tmp_a);
                emit_i64_const(code, m8);
                code.push(0x83);
                emit_i64_const(code, 8);
                code.push(0x86);
                emit_local_get(code, tmp_a);
                emit_i64_const(code, 8);
                code.push(0x88);
                emit_i64_const(code, m8);
                code.push(0x83);
                code.push(0x84);
            }
            Op::Blsr(a) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, 1);
                code.push(0x7D);
                code.push(0x83); // i64.and
            }
            Op::Blsi(a) => {
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, 0);
                emit_local_get(code, loc[a as usize]);
                code.push(0x7D);
                code.push(0x83);
            }
            Op::Blsmsk(a) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, 1);
                code.push(0x7D);
                code.push(0x85); // i64.xor
            }
            Op::Add(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x7C);
            }
            Op::Sub(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x7D);
            }
            Op::Mul(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x7E);
            }
            Op::UDiv(a, b) => {
                // Safe total division (returns 0 if b == 0)
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, 1);
                emit_local_get(code, loc[b as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x50); // i64.eqz (b == 0)
                code.push(0x1B); // select(1, b, b==0) -> safe divisor
                code.push(0x80); // i64.div_u
                emit_local_set(code, tmp_a);
                emit_i64_const(code, 0);
                emit_local_get(code, tmp_a);
                emit_local_get(code, loc[b as usize]);
                code.push(0x50);
                code.push(0x1B); // select(0, q, b==0)
            }
            Op::URem(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, 1);
                emit_local_get(code, loc[b as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x50);
                code.push(0x1B);
                code.push(0x82); // i64.rem_u
                emit_local_set(code, tmp_a);
                emit_i64_const(code, 0);
                emit_local_get(code, tmp_a);
                emit_local_get(code, loc[b as usize]);
                code.push(0x50);
                code.push(0x1B);
            }
            Op::MulHiU(a, b) => {
                // Exact 64x64 -> high 64 unsigned product via 32-bit partial products!
                // lo_a = a & 0xFFFFFFFF, hi_a = a >> 32, lo_b = b & 0xFFFFFFFF, hi_b = b >> 32
                // mid = (lo_a*lo_b >> 32) + hi_a*lo_b + lo_a*hi_b -> carry into hi_a*hi_b!
                // Let p0 = (a&M)*(b&M), p1 = (a>>32)*(b&M), p2 = (a&M)*(b>>32), p3 = (a>>32)*(b>>32)
                // mid_lo = (p0>>32) + (p1&M) + (p2&M); res = p3 + (p1>>32) + (p2>>32) + (mid_lo>>32)
                let mask32 = 0xFFFF_FFFFi64;
                // tmp_a = p1 = (a>>32)*(b&M)
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, 32);
                code.push(0x88);
                emit_local_get(code, loc[b as usize]);
                emit_i64_const(code, mask32);
                code.push(0x83);
                code.push(0x7E);
                emit_local_set(code, tmp_a);
                // tmp_b = p2 = (a&M)*(b>>32)
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, mask32);
                code.push(0x83);
                emit_local_get(code, loc[b as usize]);
                emit_i64_const(code, 32);
                code.push(0x88);
                code.push(0x7E);
                emit_local_set(code, tmp_b);
                // p3 = (a>>32)*(b>>32)
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, 32);
                code.push(0x88);
                emit_local_get(code, loc[b as usize]);
                emit_i64_const(code, 32);
                code.push(0x88);
                code.push(0x7E);
                // + (p1 >> 32) + (p2 >> 32)
                emit_local_get(code, tmp_a);
                emit_i64_const(code, 32);
                code.push(0x88);
                code.push(0x7C);
                emit_local_get(code, tmp_b);
                emit_i64_const(code, 32);
                code.push(0x88);
                code.push(0x7C);
                // + (((p0>>32) + (p1&M) + (p2&M)) >> 32)
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, mask32);
                code.push(0x83);
                emit_local_get(code, loc[b as usize]);
                emit_i64_const(code, mask32);
                code.push(0x83);
                code.push(0x7E);
                emit_i64_const(code, 32);
                code.push(0x88);
                emit_local_get(code, tmp_a);
                emit_i64_const(code, mask32);
                code.push(0x83);
                code.push(0x7C);
                emit_local_get(code, tmp_b);
                emit_i64_const(code, mask32);
                code.push(0x83);
                code.push(0x7C);
                emit_i64_const(code, 32);
                code.push(0x88);
                code.push(0x7C);
            }
            Op::And(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x83);
            }
            Op::AndNot(a, b) => {
                // (~a) & b
                emit_local_get(code, loc[a as usize]);
                emit_i64_const(code, -1);
                code.push(0x85);
                emit_local_get(code, loc[b as usize]);
                code.push(0x83);
            }
            Op::Or(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x84);
            }
            Op::Xor(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x85);
            }
            Op::Shl(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x86);
            }
            Op::ShrS(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x87);
            }
            Op::ShrU(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x88);
            }
            Op::Rol(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x89);
            }
            Op::Ror(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x8A);
            }
            Op::Eq(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x51);
                code.push(0xAD); // i64.extend_i32_u
            }
            Op::Ne(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x52);
                code.push(0xAD);
            }
            Op::LtS(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x53);
                code.push(0xAD);
            }
            Op::LtU(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x54);
                code.push(0xAD);
            }
            Op::LeS(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x57);
                code.push(0xAD);
            }
            Op::LeU(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x58);
                code.push(0xAD);
            }
            Op::MinS(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x53); // a <s b
                code.push(0x1B);
            }
            Op::MaxS(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x55); // a >s b
                code.push(0x1B);
            }
            Op::MinU(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x54); // a <u b
                code.push(0x1B);
            }
            Op::MaxU(a, b) => {
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                emit_local_get(code, loc[a as usize]);
                emit_local_get(code, loc[b as usize]);
                code.push(0x56); // a >u b
                code.push(0x1B);
            }
            Op::Select(c, t, e) => {
                emit_local_get(code, loc[t as usize]);
                emit_local_get(code, loc[e as usize]);
                emit_local_get(code, loc[c as usize]);
                emit_i64_const(code, 0);
                code.push(0x52); // c != 0 -> i32
                code.push(0x1B);
            }
            _ => return Err(format!("unsupported op {op:?} in WebAssembly i64 emitter")),
        }
        emit_local_set(code, dst);
        loc.push(dst);
    }
    Ok(loc)
}

struct CompiledWasmFunc {
    params: Vec<u8>,
    results: Vec<u8>,
    local_decls: Vec<(u32, u8)>,
    body: Vec<u8>,
}

fn compile_wasm_func(prog: &Program) -> Result<CompiledWasmFunc, String> {
    prog.validate()?;
    let g = prog.graph.compact();

    let (params, results, local_decls, body): (Vec<u8>, Vec<u8>, Vec<(u32, u8)>, Vec<u8>) =
        match &prog.kind {
            ProgramKind::Scalar => {
                let arity = g.arity as u32;
                let params = vec![TY_I64; arity as usize];
                let results = vec![TY_I64];
                let n = g.nodes.len() as u32;
                // locals: node_base..node_base+n, tmp_a, tmp_b
                let mut code = Vec::new();
                let arg_locs: Vec<u32> = (0..arity).collect();
                let loc = emit_wasm_i64_dag(&mut code, &g, &arg_locs, arity, arity + n, arity + n + 1)?;
                emit_local_get(&mut code, loc[g.outputs[0] as usize]);
                code.push(0x0B); // end
                (params, results, vec![(n + 2, TY_I64)], code)
            }
            ProgramKind::InPlaceTuple { len } => {
                let k = *len as u32;
                let n = g.nodes.len() as u32;
                let params = vec![TY_I32]; // local 0 = ptr
                let results = vec![];
                // locals: [1..1+k] loaded tuple elems, [1+k..1+k+n] nodes, tmp_a, tmp_b
                let mut code = Vec::new();
                let mut arg_locs = Vec::with_capacity(k as usize);
                for i in 0..k {
                    emit_local_get(&mut code, 0);
                    code.push(0x29); // i64.load
                    push_uleb128(&mut code, 3); // align 8
                    push_uleb128(&mut code, (i * 8) as u64);
                    emit_local_set(&mut code, 1 + i);
                    arg_locs.push(1 + i);
                }
                let node_base = 1 + k;
                let loc = emit_wasm_i64_dag(&mut code, &g, &arg_locs, node_base, node_base + n, node_base + n + 1)?;
                for (i, &out_id) in g.outputs.iter().enumerate() {
                    emit_local_get(&mut code, 0);
                    emit_local_get(&mut code, loc[out_id as usize]);
                    code.push(0x37); // i64.store
                    push_uleb128(&mut code, 3);
                    push_uleb128(&mut code, (i * 8) as u64);
                }
                code.push(0x0B);
                (params, results, vec![(k + n + 2, TY_I64)], code)
            }
            ProgramKind::ArrayFold { init, combine, .. } => {
                // fn(ptr: i32, len: i32, p0: i64, p1: i64) -> i64
                // params: 0=ptr, 1=len, 2=p0, 3=p1
                // locals: 4=idx(i32), 5=acc(i64), 6=elem(i64), 7..7+n=nodes(i64), 7+n=tmp_a, 8+n=tmp_b
                let n = g.nodes.len() as u32;
                let mut code = Vec::new();
                emit_i32_const(&mut code, 0);
                emit_local_set(&mut code, 4); // idx = 0
                emit_i64_const(&mut code, *init);
                emit_local_set(&mut code, 5); // acc = init
                code.extend_from_slice(&[0x02, 0x40]); // block
                code.extend_from_slice(&[0x03, 0x40]); // loop
                emit_local_get(&mut code, 4);
                emit_local_get(&mut code, 1);
                code.push(0x4F); // i32.ge_u (idx >= len)
                code.extend_from_slice(&[0x0D, 0x01]); // br_if 1 (exit block)
                // elem = *(ptr + idx * 8)
                emit_local_get(&mut code, 0);
                emit_local_get(&mut code, 4);
                emit_i32_const(&mut code, 3);
                code.push(0x74); // i32.shl
                code.push(0x6A); // i32.add
                code.push(0x29); // i64.load
                push_uleb128(&mut code, 3);
                push_uleb128(&mut code, 0);
                emit_local_set(&mut code, 6);
                let loc = emit_wasm_i64_dag(&mut code, &g, &[6, 2, 3], 7, 7 + n, 8 + n)?;
                let val_l = loc[g.outputs[0] as usize];
                match combine {
                    CombineOp::Add => { emit_local_get(&mut code, 5); emit_local_get(&mut code, val_l); code.push(0x7C); }
                    CombineOp::Xor => { emit_local_get(&mut code, 5); emit_local_get(&mut code, val_l); code.push(0x85); }
                    CombineOp::BitOr => { emit_local_get(&mut code, 5); emit_local_get(&mut code, val_l); code.push(0x84); }
                    CombineOp::BitAnd => { emit_local_get(&mut code, 5); emit_local_get(&mut code, val_l); code.push(0x83); }
                    CombineOp::MinS => {
                        emit_local_get(&mut code, val_l);
                        emit_local_get(&mut code, 5);
                        emit_local_get(&mut code, val_l);
                        emit_local_get(&mut code, 5);
                        code.push(0x53);
                        code.push(0x1B);
                    }
                    CombineOp::MaxS => {
                        emit_local_get(&mut code, val_l);
                        emit_local_get(&mut code, 5);
                        emit_local_get(&mut code, val_l);
                        emit_local_get(&mut code, 5);
                        code.push(0x55);
                        code.push(0x1B);
                    }
                }
                emit_local_set(&mut code, 5);
                emit_local_get(&mut code, 4);
                emit_i32_const(&mut code, 1);
                code.push(0x6A);
                emit_local_set(&mut code, 4);
                code.extend_from_slice(&[0x0C, 0x00]); // br 0 (loop)
                code.push(0x0B); // end loop
                code.push(0x0B); // end block
                emit_local_get(&mut code, 5);
                code.push(0x0B); // end fn
                (
                    vec![TY_I32, TY_I32, TY_I64, TY_I64],
                    vec![TY_I64],
                    vec![(1, TY_I32), (n + 4, TY_I64)],
                    code,
                )
            }
            ProgramKind::DotI8 { .. } => {
                // fn(a_ptr: i32, b_ptr: i32, len: i32) -> i64
                // locals: 3=idx(i32), 4=acc(i64)
                let mut code = Vec::new();
                emit_i32_const(&mut code, 0);
                emit_local_set(&mut code, 3);
                emit_i64_const(&mut code, 0);
                emit_local_set(&mut code, 4);
                code.extend_from_slice(&[0x02, 0x40, 0x03, 0x40]);
                emit_local_get(&mut code, 3);
                emit_local_get(&mut code, 2);
                code.push(0x4F);
                code.extend_from_slice(&[0x0D, 0x01]);
                emit_local_get(&mut code, 4);
                emit_local_get(&mut code, 0);
                emit_local_get(&mut code, 3);
                code.push(0x6A);
                code.extend_from_slice(&[0x30, 0x00, 0x00]); // i64.load8_s
                emit_local_get(&mut code, 1);
                emit_local_get(&mut code, 3);
                code.push(0x6A);
                code.extend_from_slice(&[0x30, 0x00, 0x00]); // i64.load8_s
                code.push(0x7E); // i64.mul
                code.push(0x7C); // i64.add
                emit_local_set(&mut code, 4);
                emit_local_get(&mut code, 3);
                emit_i32_const(&mut code, 1);
                code.push(0x6A);
                emit_local_set(&mut code, 3);
                code.extend_from_slice(&[0x0C, 0x00, 0x0B, 0x0B]);
                emit_local_get(&mut code, 4);
                code.push(0x0B);
                (
                    vec![TY_I32, TY_I32, TY_I32],
                    vec![TY_I64],
                    vec![(1, TY_I32), (1, TY_I64)],
                    code,
                )
            }
            ProgramKind::ArrayMapF32 { .. } => {
                // fn(in_ptr: i32, out_ptr: i32, len: i32, p0: f32, p1: f32) -> ()
                // params: 0=in_ptr, 1=out_ptr, 2=len, 3=p0, 4=p1
                // locals: 5=idx(i32), 6=elem(f32), 7..7+n=nodes(f32)
                let n = g.nodes.len() as u32;
                let mut code = Vec::new();
                emit_i32_const(&mut code, 0);
                emit_local_set(&mut code, 5);
                code.extend_from_slice(&[0x02, 0x40, 0x03, 0x40]);
                emit_local_get(&mut code, 5);
                emit_local_get(&mut code, 2);
                code.push(0x4F);
                code.extend_from_slice(&[0x0D, 0x01]);
                // elem = f32.load(in_ptr + idx*4)
                emit_local_get(&mut code, 0);
                emit_local_get(&mut code, 5);
                emit_i32_const(&mut code, 2);
                code.push(0x74);
                code.push(0x6A);
                code.extend_from_slice(&[0x2A, 0x02, 0x00]); // f32.load
                emit_local_set(&mut code, 6);
                let mut loc = Vec::with_capacity(g.nodes.len());
                for (i, op) in g.nodes.iter().enumerate() {
                    let dst = 7 + (i as u32);
                    match op {
                        Op::Arg(0) => { loc.push(6); continue; }
                        Op::Arg(1) => { loc.push(3); continue; }
                        Op::Arg(2) => { loc.push(4); continue; }
                        Op::FConst(bits) => emit_f32_const(&mut code, *bits),
                        Op::FAbs(a) => { emit_local_get(&mut code, loc[*a as usize]); code.push(0x8B); }
                        Op::FNeg(a) => { emit_local_get(&mut code, loc[*a as usize]); code.push(0x8C); }
                        Op::FSqrt(a) => { emit_local_get(&mut code, loc[*a as usize]); code.push(0x91); }
                        Op::FAdd(a, b) => { emit_local_get(&mut code, loc[*a as usize]); emit_local_get(&mut code, loc[*b as usize]); code.push(0x92); }
                        Op::FSub(a, b) => { emit_local_get(&mut code, loc[*a as usize]); emit_local_get(&mut code, loc[*b as usize]); code.push(0x93); }
                        Op::FMul(a, b) => { emit_local_get(&mut code, loc[*a as usize]); emit_local_get(&mut code, loc[*b as usize]); code.push(0x94); }
                        Op::FDiv(a, b) => { emit_local_get(&mut code, loc[*a as usize]); emit_local_get(&mut code, loc[*b as usize]); code.push(0x95); }
                        Op::FMin(a, b) => { emit_local_get(&mut code, loc[*a as usize]); emit_local_get(&mut code, loc[*b as usize]); code.push(0x96); }
                        Op::FMax(a, b) => { emit_local_get(&mut code, loc[*a as usize]); emit_local_get(&mut code, loc[*b as usize]); code.push(0x97); }
                        Op::FFma(a, b, c) => {
                            emit_local_get(&mut code, loc[*a as usize]);
                            emit_local_get(&mut code, loc[*b as usize]);
                            code.push(0x94);
                            emit_local_get(&mut code, loc[*c as usize]);
                            code.push(0x92);
                        }
                        other => return Err(format!("unsupported op {other:?} in Wasm ArrayMapF32")),
                    }
                    emit_local_set(&mut code, dst);
                    loc.push(dst);
                }
                // f32.store(out_ptr + idx*4, out_val)
                emit_local_get(&mut code, 1);
                emit_local_get(&mut code, 5);
                emit_i32_const(&mut code, 2);
                code.push(0x74);
                code.push(0x6A);
                emit_local_get(&mut code, loc[g.outputs[0] as usize]);
                code.extend_from_slice(&[0x38, 0x02, 0x00]); // f32.store
                emit_local_get(&mut code, 5);
                emit_i32_const(&mut code, 1);
                code.push(0x6A);
                emit_local_set(&mut code, 5);
                code.extend_from_slice(&[0x0C, 0x00, 0x0B, 0x0B, 0x0B]);
                (
                    vec![TY_I32, TY_I32, TY_I32, TY_F32, TY_F32],
                    vec![],
                    vec![(1, TY_I32), (n + 1, TY_F32)],
                    code,
                )
            }
            ProgramKind::ArrayFilter { .. } => {
                // Branchless memory-safe stream compaction:
                // fn(in_ptr: i32, out_ptr: i32, len: i32, p0: i64) -> i32 (kept count)
                // params: 0=in_ptr(i32), 1=out_ptr(i32), 2=len(i32), 3=p0(i64)
                // locals: 4=idx(i32), 5=out_idx(i32), 6=elem(i64), 7..7+n=nodes(i64), 7+n=tmp_a, 8+n=tmp_b
                let n = g.nodes.len() as u32;
                let mut code = Vec::new();
                emit_i32_const(&mut code, 0);
                emit_local_set(&mut code, 4); // idx = 0
                emit_i32_const(&mut code, 0);
                emit_local_set(&mut code, 5); // out_idx = 0
                code.extend_from_slice(&[0x02, 0x40, 0x03, 0x40]); // block; loop
                emit_local_get(&mut code, 4);
                emit_local_get(&mut code, 2);
                code.push(0x4F); // i32.ge_u (idx >= len)
                code.extend_from_slice(&[0x0D, 0x01]); // br_if 1
                // elem = *(in_ptr + idx * 8)
                emit_local_get(&mut code, 0);
                emit_local_get(&mut code, 4);
                emit_i32_const(&mut code, 3);
                code.push(0x74);
                code.push(0x6A);
                code.extend_from_slice(&[0x29, 0x03, 0x00]); // i64.load align=8
                emit_local_set(&mut code, 6);
                let loc = emit_wasm_i64_dag(&mut code, &g, &[6, 3], 7, 7 + n, 8 + n)?;
                let pred_l = loc[g.outputs[0] as usize];
                // Branchless store: *(out_ptr + out_idx * 8) = elem (safe: out_idx <= idx < len)
                emit_local_get(&mut code, 1);
                emit_local_get(&mut code, 5);
                emit_i32_const(&mut code, 3);
                code.push(0x74);
                code.push(0x6A);
                emit_local_get(&mut code, 6);
                code.extend_from_slice(&[0x37, 0x03, 0x00]); // i64.store align=8
                // out_idx += (pred != 0) ? 1 : 0
                emit_local_get(&mut code, 5);
                emit_local_get(&mut code, pred_l);
                emit_i64_const(&mut code, 0);
                code.push(0x52); // i64.ne -> i32 (0 or 1)
                code.push(0x6A); // i32.add
                emit_local_set(&mut code, 5);
                // idx += 1
                emit_local_get(&mut code, 4);
                emit_i32_const(&mut code, 1);
                code.push(0x6A);
                emit_local_set(&mut code, 4);
                code.extend_from_slice(&[0x0C, 0x00, 0x0B, 0x0B]); // br 0; end loop; end block
                emit_local_get(&mut code, 5);
                code.push(0x0B); // end func
                (
                    vec![TY_I32, TY_I32, TY_I32, TY_I64],
                    vec![TY_I32],
                    vec![(2, TY_I32), (n + 3, TY_I64)],
                    code,
                )
            }
            other => return Err(format!("WebAssembly backend supports Scalar, InPlaceTuple, ArrayFold, ArrayFilter, DotI8, ArrayMapF32 (got {other:?})")),
        };

    Ok(CompiledWasmFunc {
        params,
        results,
        local_decls,
        body,
    })
}

/// Compile ONE OR MORE NOEMA `.nma` programs (`Scalar`, `InPlaceTuple`, `ArrayFold`, `ArrayFilter`,
/// `DotI8`, `ArrayMapF32`) into a SINGLE valid multi-export **WebAssembly 1.0 (`.wasm`)** module
/// with deduplicated Type signatures and a shared exported linear `memory`!
pub fn compile_bundle_wasm(entries: &[(&str, &Program)]) -> Result<Vec<u8>, String> {
    if entries.is_empty() {
        return Err("cannot compile empty WebAssembly bundle".into());
    }

    let mut funcs: Vec<(&str, CompiledWasmFunc)> = Vec::with_capacity(entries.len());
    for &(name, prog) in entries {
        funcs.push((name, compile_wasm_func(prog)?));
    }

    // Deduplicate function signatures for minimal Section 1 (Type)
    let mut types: Vec<(&[u8], &[u8])> = Vec::new();
    let mut fn_type_idxs: Vec<u32> = Vec::with_capacity(funcs.len());
    for (_, f) in &funcs {
        let sig = (f.params.as_slice(), f.results.as_slice());
        if let Some(pos) = types.iter().position(|&t| t == sig) {
            fn_type_idxs.push(pos as u32);
        } else {
            fn_type_idxs.push(types.len() as u32);
            types.push(sig);
        }
    }

    let total_body_bytes: usize = funcs.iter().map(|(_, f)| f.body.len()).sum();
    let mut wasm = Vec::with_capacity(128 + total_body_bytes);
    wasm.extend_from_slice(&WASM_MAGIC);
    wasm.extend_from_slice(&WASM_VERSION_1);

    // Section 1: Type
    let mut sec_type = Vec::new();
    push_uleb128(&mut sec_type, types.len() as u64);
    for (params, results) in &types {
        sec_type.push(0x60); // func
        push_uleb128(&mut sec_type, params.len() as u64);
        sec_type.extend_from_slice(params);
        push_uleb128(&mut sec_type, results.len() as u64);
        sec_type.extend_from_slice(results);
    }
    push_section(&mut wasm, 1, &sec_type);

    // Section 3: Function
    let mut sec_func = Vec::new();
    push_uleb128(&mut sec_func, fn_type_idxs.len() as u64);
    for &tidx in &fn_type_idxs {
        push_uleb128(&mut sec_func, tidx as u64);
    }
    push_section(&mut wasm, 3, &sec_func);

    // Section 5: Memory (1 linear memory, min 1 page = 64 KiB, or 4 pages for multi-kernel bundles)
    let min_pages = if funcs.len() > 1 { 4u8 } else { 1u8 };
    push_section(&mut wasm, 5, &[1, 0x00, min_pages]);

    // Section 7: Export ("memory" + every kernel export_name)
    let mut sec_exp = Vec::new();
    push_uleb128(&mut sec_exp, (1 + funcs.len()) as u64);
    push_str(&mut sec_exp, "memory");
    sec_exp.push(0x02); // memory export
    push_uleb128(&mut sec_exp, 0);
    for (idx, (export_name, _)) in funcs.iter().enumerate() {
        push_str(&mut sec_exp, export_name);
        sec_exp.push(0x00); // func export
        push_uleb128(&mut sec_exp, idx as u64);
    }
    push_section(&mut wasm, 7, &sec_exp);

    // Section 10: Code
    let mut sec_code = Vec::new();
    push_uleb128(&mut sec_code, funcs.len() as u64);
    for (_, f) in &funcs {
        let mut fn_body = Vec::new();
        push_uleb128(&mut fn_body, f.local_decls.len() as u64);
        for &(count, ty) in &f.local_decls {
            push_uleb128(&mut fn_body, count as u64);
            fn_body.push(ty);
        }
        fn_body.extend_from_slice(&f.body);
        push_uleb128(&mut sec_code, fn_body.len() as u64);
        sec_code.extend_from_slice(&fn_body);
    }
    push_section(&mut wasm, 10, &sec_code);

    Ok(wasm)
}

/// Compile ANY single NOEMA `Scalar`, `InPlaceTuple`, `ArrayFold`, `ArrayFilter`, `DotI8`, or
/// `ArrayMapF32` `.nma` program directly into a valid binary **WebAssembly 1.0 (`.wasm`)** module!
pub fn compile_program_wasm(prog: &Program, export_name: &str) -> Result<Vec<u8>, String> {
    compile_bundle_wasm(&[(export_name, prog)])
}

// =============================================================================
// Zero-Dependency WebAssembly 1.0 Binary Decoder & Stack-Machine Verifier!
// =============================================================================

#[derive(Clone, Copy, Debug)]
pub enum WasmVal {
    I32(i32),
    I64(i64),
    F32(f32),
}

impl WasmVal {
    pub fn as_i32(self) -> i32 {
        match self { WasmVal::I32(v) => v, _ => 0 }
    }
    pub fn as_i64(self) -> i64 {
        match self { WasmVal::I64(v) => v, _ => 0 }
    }
    pub fn as_f32(self) -> f32 {
        match self { WasmVal::F32(v) => v, _ => 0.0 }
    }
}

fn read_uleb(bytes: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut res = 0u64;
    let mut shift = 0u32;
    loop {
        let b = *bytes.get(*pos).ok_or("Wasm ULEB EOF")?;
        *pos += 1;
        res |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(res);
        }
        shift += 7;
    }
}

fn read_sleb(bytes: &[u8], pos: &mut usize) -> Result<i64, String> {
    let mut res = 0i64;
    let mut shift = 0u32;
    loop {
        let b = *bytes.get(*pos).ok_or("Wasm SLEB EOF")?;
        *pos += 1;
        res |= ((b & 0x7F) as i64) << shift;
        shift += 7;
        if (b & 0x80) == 0 {
            if shift < 64 && (b & 0x40) != 0 {
                res |= !0i64 << shift;
            }
            return Ok(res);
        }
    }
}

/// Decode and execute a NOEMA-emitted `.wasm` binary module (function 0) in our zero-dep Wasm 1.0 VM!
pub fn exec_wasm_module(
    wasm: &[u8],
    args: &[WasmVal],
    mem: &mut [u8],
) -> Result<Option<WasmVal>, String> {
    exec_wasm_func_inner(wasm, None, args, mem)
}

/// Decode and execute ANY named export inside a multi-function NOEMA `.wasm` bundle!
pub fn exec_wasm_export(
    wasm: &[u8],
    export_name: &str,
    args: &[WasmVal],
    mem: &mut [u8],
) -> Result<Option<WasmVal>, String> {
    exec_wasm_func_inner(wasm, Some(export_name), args, mem)
}

fn exec_wasm_func_inner(
    wasm: &[u8],
    target_export: Option<&str>,
    args: &[WasmVal],
    mem: &mut [u8],
) -> Result<Option<WasmVal>, String> {
    if wasm.len() < 8 || &wasm[0..4] != &WASM_MAGIC || &wasm[4..8] != &WASM_VERSION_1 {
        return Err("invalid WebAssembly 1.0 magic/version".into());
    }
    let mut pos = 8usize;
    let mut type_has_result: Vec<bool> = Vec::new();
    let mut func_types: Vec<usize> = Vec::new();
    let mut export_func_idx: Option<usize> = None;
    let mut bodies: Vec<&[u8]> = Vec::new();

    while pos < wasm.len() {
        let sec_id = wasm[pos];
        pos += 1;
        let sec_len = read_uleb(wasm, &mut pos)? as usize;
        let sec_end = pos + sec_len;
        if sec_end > wasm.len() {
            return Err("truncated Wasm section".into());
        }
        if sec_id == 1 {
            let mut p = pos;
            let ntypes = read_uleb(wasm, &mut p)? as usize;
            for _ in 0..ntypes {
                let _tag = wasm[p]; p += 1;
                let np = read_uleb(wasm, &mut p)? as usize;
                p += np;
                let nr = read_uleb(wasm, &mut p)? as usize;
                p += nr;
                type_has_result.push(nr > 0);
            }
        } else if sec_id == 3 {
            let mut p = pos;
            let nfn = read_uleb(wasm, &mut p)? as usize;
            for _ in 0..nfn {
                func_types.push(read_uleb(wasm, &mut p)? as usize);
            }
        } else if sec_id == 7 {
            let mut p = pos;
            let nexp = read_uleb(wasm, &mut p)? as usize;
            for _ in 0..nexp {
                let nlen = read_uleb(wasm, &mut p)? as usize;
                let name = std::str::from_utf8(&wasm[p..p + nlen]).unwrap_or("");
                p += nlen;
                let kind = wasm[p]; p += 1;
                let idx = read_uleb(wasm, &mut p)? as usize;
                if kind == 0x00 && target_export == Some(name) {
                    export_func_idx = Some(idx);
                }
            }
        } else if sec_id == 10 {
            let mut p = pos;
            let nfn = read_uleb(wasm, &mut p)? as usize;
            for _ in 0..nfn {
                let body_len = read_uleb(wasm, &mut p)? as usize;
                bodies.push(&wasm[p..p + body_len]);
                p += body_len;
            }
        }
        pos = sec_end;
    }

    let fn_idx = match target_export {
        Some(name) => export_func_idx.ok_or_else(|| format!("Wasm export `{name}` not found"))?,
        None => 0,
    };
    let body = *bodies.get(fn_idx).ok_or("Wasm module missing target Code body")?;
    let has_result = func_types
        .get(fn_idx)
        .and_then(|&ti| type_has_result.get(ti))
        .copied()
        .unwrap_or(false);
    let mut p = 0usize;
    let n_decls = read_uleb(body, &mut p)? as usize;
    let mut locals: Vec<WasmVal> = args.to_vec();
    for _ in 0..n_decls {
        let cnt = read_uleb(body, &mut p)? as usize;
        let ty = body[p];
        p += 1;
        let zero = match ty {
            TY_I32 => WasmVal::I32(0),
            TY_I64 => WasmVal::I64(0),
            TY_F32 => WasmVal::F32(0.0),
            _ => return Err(format!("unknown Wasm local type 0x{ty:02x}")),
        };
        for _ in 0..cnt {
            locals.push(zero);
        }
    }

    // Pre-scan structured blocks (block / loop -> matching end PC)
    let code = &body[p..];
    let mut end_for = vec![0usize; code.len()];
    {
        let mut ip = 0usize;
        let mut bstack: Vec<usize> = Vec::new();
        while ip < code.len() {
            let op = code[ip];
            let op_pc = ip;
            ip += 1;
            match op {
                0x02 | 0x03 => { ip += 1; bstack.push(op_pc); }
                0x0B => { if let Some(s) = bstack.pop() { end_for[s] = op_pc; } }
                0x0C | 0x0D | 0x20 | 0x21 | 0x22 => { let _ = read_uleb(code, &mut ip)?; }
                0x29 | 0x2A | 0x30 | 0x37 | 0x38 => {
                    let _ = read_uleb(code, &mut ip)?;
                    let _ = read_uleb(code, &mut ip)?;
                }
                0x41 | 0x42 => { let _ = read_sleb(code, &mut ip)?; }
                0x43 => { ip += 4; }
                _ => {}
            }
        }
    }

    let mut stack: Vec<WasmVal> = Vec::with_capacity(32);
    let mut frames: Vec<(bool, usize, usize)> = Vec::new(); // (is_loop, start_pc, end_pc)
    let mut ip = 0usize;
    let mut steps = 0usize;
    while ip < code.len() {
        steps += 1;
        if steps > 10_000_000 {
            return Err("Wasm verifier step limit exceeded".into());
        }
        let op_pc = ip;
        let op = code[ip];
        ip += 1;
        match op {
            0x02 => { let _bt = code[ip]; ip += 1; frames.push((false, op_pc, end_for[op_pc])); }
            0x03 => { let _bt = code[ip]; ip += 1; frames.push((true, ip, end_for[op_pc])); }
            0x0B => {
                if frames.pop().is_none() {
                    break;
                }
            }
            0x0C => {
                let depth = read_uleb(code, &mut ip)? as usize;
                let target_idx = frames.len() - 1 - depth;
                let (is_loop, start_pc, end_pc) = frames[target_idx];
                if is_loop {
                    frames.truncate(target_idx + 1);
                    ip = start_pc;
                } else {
                    frames.truncate(target_idx);
                    ip = end_pc + 1;
                }
            }
            0x0D => {
                let depth = read_uleb(code, &mut ip)? as usize;
                let cond = stack.pop().unwrap().as_i32();
                if cond != 0 {
                    let target_idx = frames.len() - 1 - depth;
                    let (is_loop, start_pc, end_pc) = frames[target_idx];
                    if is_loop {
                        frames.truncate(target_idx + 1);
                        ip = start_pc;
                    } else {
                        frames.truncate(target_idx);
                        ip = end_pc + 1;
                    }
                }
            }
            0x1B => {
                let c = stack.pop().unwrap().as_i32();
                let v2 = stack.pop().unwrap();
                let v1 = stack.pop().unwrap();
                stack.push(if c != 0 { v1 } else { v2 });
            }
            0x20 => { let idx = read_uleb(code, &mut ip)? as usize; stack.push(locals[idx]); }
            0x21 => { let idx = read_uleb(code, &mut ip)? as usize; locals[idx] = stack.pop().unwrap(); }
            0x29 => {
                let _a = read_uleb(code, &mut ip)?;
                let off = read_uleb(code, &mut ip)? as usize;
                let addr = (stack.pop().unwrap().as_i32() as usize) + off;
                let v = i64::from_le_bytes(mem[addr..addr + 8].try_into().unwrap());
                stack.push(WasmVal::I64(v));
            }
            0x2A => {
                let _a = read_uleb(code, &mut ip)?;
                let off = read_uleb(code, &mut ip)? as usize;
                let addr = (stack.pop().unwrap().as_i32() as usize) + off;
                let v = f32::from_le_bytes(mem[addr..addr + 4].try_into().unwrap());
                stack.push(WasmVal::F32(v));
            }
            0x30 => {
                let _a = read_uleb(code, &mut ip)?;
                let off = read_uleb(code, &mut ip)? as usize;
                let addr = (stack.pop().unwrap().as_i32() as usize) + off;
                stack.push(WasmVal::I64(mem[addr] as i8 as i64));
            }
            0x37 => {
                let _a = read_uleb(code, &mut ip)?;
                let off = read_uleb(code, &mut ip)? as usize;
                let val = stack.pop().unwrap().as_i64();
                let addr = (stack.pop().unwrap().as_i32() as usize) + off;
                mem[addr..addr + 8].copy_from_slice(&val.to_le_bytes());
            }
            0x38 => {
                let _a = read_uleb(code, &mut ip)?;
                let off = read_uleb(code, &mut ip)? as usize;
                let val = stack.pop().unwrap().as_f32();
                let addr = (stack.pop().unwrap().as_i32() as usize) + off;
                mem[addr..addr + 4].copy_from_slice(&val.to_le_bytes());
            }
            0x41 => { let v = read_sleb(code, &mut ip)? as i32; stack.push(WasmVal::I32(v)); }
            0x42 => { let v = read_sleb(code, &mut ip)?; stack.push(WasmVal::I64(v)); }
            0x43 => {
                let v = f32::from_le_bytes(code[ip..ip + 4].try_into().unwrap());
                ip += 4;
                stack.push(WasmVal::F32(v));
            }
            0x4F => { let b = stack.pop().unwrap().as_i32() as u32; let a = stack.pop().unwrap().as_i32() as u32; stack.push(WasmVal::I32(i32::from(a >= b))); }
            0x50 => { let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I32(i32::from(a == 0))); }
            0x51 => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I32(i32::from(a == b))); }
            0x52 => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I32(i32::from(a != b))); }
            0x53 => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I32(i32::from(a < b))); }
            0x54 => { let b = stack.pop().unwrap().as_i64() as u64; let a = stack.pop().unwrap().as_i64() as u64; stack.push(WasmVal::I32(i32::from(a < b))); }
            0x55 => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I32(i32::from(a > b))); }
            0x56 => { let b = stack.pop().unwrap().as_i64() as u64; let a = stack.pop().unwrap().as_i64() as u64; stack.push(WasmVal::I32(i32::from(a > b))); }
            0x57 => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I32(i32::from(a <= b))); }
            0x58 => { let b = stack.pop().unwrap().as_i64() as u64; let a = stack.pop().unwrap().as_i64() as u64; stack.push(WasmVal::I32(i32::from(a <= b))); }
            0x59 => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I32(i32::from(a >= b))); }
            0x6A => { let b = stack.pop().unwrap().as_i32(); let a = stack.pop().unwrap().as_i32(); stack.push(WasmVal::I32(a.wrapping_add(b))); }
            0x74 => { let b = stack.pop().unwrap().as_i32(); let a = stack.pop().unwrap().as_i32(); stack.push(WasmVal::I32(a.wrapping_shl(b as u32))); }
            0x79 => { let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I64(a.leading_zeros() as i64)); }
            0x7A => { let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I64(a.trailing_zeros() as i64)); }
            0x7B => { let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I64((a as u64).count_ones() as i64)); }
            0x7C => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I64(a.wrapping_add(b))); }
            0x7D => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I64(a.wrapping_sub(b))); }
            0x7E => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I64(a.wrapping_mul(b))); }
            0x80 => { let b = stack.pop().unwrap().as_i64() as u64; let a = stack.pop().unwrap().as_i64() as u64; stack.push(WasmVal::I64((a / b) as i64)); }
            0x82 => { let b = stack.pop().unwrap().as_i64() as u64; let a = stack.pop().unwrap().as_i64() as u64; stack.push(WasmVal::I64((a % b) as i64)); }
            0x83 => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I64(a & b)); }
            0x84 => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I64(a | b)); }
            0x85 => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I64(a ^ b)); }
            0x86 => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I64(a.wrapping_shl((b as u32) & 63))); }
            0x87 => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64(); stack.push(WasmVal::I64(a.wrapping_shr((b as u32) & 63))); }
            0x88 => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64() as u64; stack.push(WasmVal::I64(a.wrapping_shr((b as u32) & 63) as i64)); }
            0x89 => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64() as u64; stack.push(WasmVal::I64(a.rotate_left((b as u32) & 63) as i64)); }
            0x8A => { let b = stack.pop().unwrap().as_i64(); let a = stack.pop().unwrap().as_i64() as u64; stack.push(WasmVal::I64(a.rotate_right((b as u32) & 63) as i64)); }
            0x8B => { let a = stack.pop().unwrap().as_f32(); stack.push(WasmVal::F32(a.abs())); }
            0x8C => { let a = stack.pop().unwrap().as_f32(); stack.push(WasmVal::F32(-a)); }
            0x91 => { let a = stack.pop().unwrap().as_f32(); stack.push(WasmVal::F32(a.sqrt())); }
            0x92 => { let b = stack.pop().unwrap().as_f32(); let a = stack.pop().unwrap().as_f32(); stack.push(WasmVal::F32(a + b)); }
            0x93 => { let b = stack.pop().unwrap().as_f32(); let a = stack.pop().unwrap().as_f32(); stack.push(WasmVal::F32(a - b)); }
            0x94 => { let b = stack.pop().unwrap().as_f32(); let a = stack.pop().unwrap().as_f32(); stack.push(WasmVal::F32(a * b)); }
            0x95 => { let b = stack.pop().unwrap().as_f32(); let a = stack.pop().unwrap().as_f32(); stack.push(WasmVal::F32(a / b)); }
            0x96 => { let b = stack.pop().unwrap().as_f32(); let a = stack.pop().unwrap().as_f32(); stack.push(WasmVal::F32(a.min(b))); }
            0x97 => { let b = stack.pop().unwrap().as_f32(); let a = stack.pop().unwrap().as_f32(); stack.push(WasmVal::F32(a.max(b))); }
            0xAD => { let a = stack.pop().unwrap().as_i32() as u32; stack.push(WasmVal::I64(a as i64)); }
            other => return Err(format!("unhandled Wasm opcode 0x{other:02x}")),
        }
    }
    if has_result { Ok(stack.pop()) } else { Ok(None) }
}
