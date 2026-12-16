use crate::ir::{
    ByteScanKind, CombineOp, Graph, LoopSchedule, MAX_ARITY, MAX_NODES, MAX_OUTPUTS, NodeId, Op,
    Program, ProgramKind,
};

/// Magic bytes for NOEMA binary graph files (`.nma`).
pub const MAGIC: [u8; 4] = *b"NMA\0";
pub const FORMAT_VERSION: u8 = 1;

fn write_uleb128(out: &mut Vec<u8>, mut v: u64) {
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

fn read_uleb128(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            return Err("unexpected EOF while reading ULEB128".into());
        }
        let byte = data[*pos];
        *pos += 1;
        result |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift >= 64 {
            return Err("ULEB128 overflow".into());
        }
    }
}

fn write_sleb128(out: &mut Vec<u8>, v: i64) {
    // ZigZag encoding -> ULEB128 so small negative constants like -1 encode in 1 byte!
    let zz = ((v << 1) ^ (v >> 63)) as u64;
    write_uleb128(out, zz);
}

fn read_sleb128(data: &[u8], pos: &mut usize) -> Result<i64, String> {
    let zz = read_uleb128(data, pos)?;
    Ok(((zz >> 1) as i64) ^ -((zz & 1) as i64))
}

/// Serialize a NOEMA Graph into ultra-compact De Bruijn relative-offset binary format.
/// No names, no whitespace, no text tokens: every node is 1 opcode byte + tiny varint deltas.
pub fn encode_graph(g: &Graph, out: &mut Vec<u8>) {
    out.push(g.arity);
    write_uleb128(out, g.nodes.len() as u64);
    for (i, op) in g.nodes.iter().enumerate() {
        let cur = i as u32;
        let write_rel = |buf: &mut Vec<u8>, child: NodeId| {
            // De Bruijn backward delta: `cur - child` is almost always 1..16 -> 1 byte!
            write_uleb128(buf, (cur - child) as u64);
        };
        match op {
            Op::Arg(a) => {
                out.push(op.tag());
                out.push(*a);
            }
            Op::Const(v) => {
                out.push(op.tag());
                write_sleb128(out, *v);
            }
            Op::Neg(a)
            | Op::Not(a)
            | Op::Abs(a)
            | Op::PopCnt(a)
            | Op::Clz(a)
            | Op::Ctz(a)
            | Op::Bswap(a)
            | Op::Blsr(a)
            | Op::Blsi(a)
            | Op::Blsmsk(a) => {
                out.push(op.tag());
                write_rel(out, *a);
            }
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
            | Op::MaxU(a, b) => {
                out.push(op.tag());
                write_rel(out, *a);
                write_rel(out, *b);
            }
            Op::Select(c, a, b) => {
                out.push(op.tag());
                write_rel(out, *c);
                write_rel(out, *a);
                write_rel(out, *b);
            }
            Op::FConst(bits) => {
                out.push(op.tag());
                out.extend_from_slice(&bits.to_le_bytes());
            }
            Op::FNeg(a) | Op::FAbs(a) | Op::FSqrt(a) => {
                out.push(op.tag());
                write_rel(out, *a);
            }
            Op::FAdd(a, b)
            | Op::FSub(a, b)
            | Op::FMul(a, b)
            | Op::FDiv(a, b)
            | Op::FMin(a, b)
            | Op::FMax(a, b) => {
                out.push(op.tag());
                write_rel(out, *a);
                write_rel(out, *b);
            }
            Op::FFma(a, b, c) => {
                out.push(op.tag());
                write_rel(out, *a);
                write_rel(out, *b);
                write_rel(out, *c);
            }
            Op::Macro { id, args } => {
                // First 126 learned macros pack directly into a single opcode byte 0x80..0xFD!
                if *id < 126 {
                    out.push(0x80 + (*id as u8));
                } else {
                    out.push(0xFE);
                    write_uleb128(out, *id as u64);
                }
                out.push(args.len() as u8);
                for &a in args {
                    write_rel(out, a);
                }
            }
        }
    }
    write_uleb128(out, g.outputs.len() as u64);
    let total = g.nodes.len() as u32;
    for &o in &g.outputs {
        write_uleb128(out, (total - 1 - o) as u64);
    }
}

pub fn decode_graph(data: &[u8], pos: &mut usize) -> Result<Graph, String> {
    let arity = *data.get(*pos).ok_or("EOF reading graph arity")?;
    *pos += 1;
    if arity > MAX_ARITY {
        return Err(format!("graph arity {} exceeds MAX_ARITY ({})", arity, MAX_ARITY));
    }
    let count_u64 = read_uleb128(data, pos)?;
    if count_u64 > MAX_NODES as u64 {
        return Err(format!("graph node count {} exceeds MAX_NODES ({})", count_u64, MAX_NODES));
    }
    let count = count_u64 as usize;
    let mut g = Graph::new(arity);

    for i in 0..count {
        let tag = *data.get(*pos).ok_or("EOF reading opcode")?;
        *pos += 1;
        let cur = i as u32;
        let read_rel = |d: &[u8], p: &mut usize| -> Result<NodeId, String> {
            let delta = read_uleb128(d, p)?;
            if delta == 0 || delta > cur as u64 {
                return Err(format!("invalid De Bruijn delta {} at node {}", delta, cur));
            }
            Ok(cur - (delta as u32))
        };

        let op = match tag {
            0x01 => {
                let a = *data.get(*pos).ok_or("EOF reading Arg index")?;
                *pos += 1;
                if a >= arity {
                    return Err(format!("Arg({a}) out of bounds for graph arity {arity}"));
                }
                Op::Arg(a)
            }
            0x02 => Op::Const(read_sleb128(data, pos)?),
            0x03 => Op::Neg(read_rel(data, pos)?),
            0x04 => Op::Not(read_rel(data, pos)?),
            0x05 => Op::Abs(read_rel(data, pos)?),
            0x06 => Op::PopCnt(read_rel(data, pos)?),
            0x07 => Op::Clz(read_rel(data, pos)?),
            0x08 => Op::Ctz(read_rel(data, pos)?),
            0x09 => Op::Bswap(read_rel(data, pos)?),
            0x0A => Op::Blsr(read_rel(data, pos)?),
            0x0B => Op::Blsi(read_rel(data, pos)?),
            0x0C => Op::Blsmsk(read_rel(data, pos)?),
            0x10 => Op::Add(read_rel(data, pos)?, read_rel(data, pos)?),
            0x11 => Op::Sub(read_rel(data, pos)?, read_rel(data, pos)?),
            0x12 => Op::Mul(read_rel(data, pos)?, read_rel(data, pos)?),
            0x13 => Op::MulHiU(read_rel(data, pos)?, read_rel(data, pos)?),
            0x14 => Op::UDiv(read_rel(data, pos)?, read_rel(data, pos)?),
            0x15 => Op::URem(read_rel(data, pos)?, read_rel(data, pos)?),
            0x16 => Op::And(read_rel(data, pos)?, read_rel(data, pos)?),
            0x17 => Op::Or(read_rel(data, pos)?, read_rel(data, pos)?),
            0x18 => Op::Xor(read_rel(data, pos)?, read_rel(data, pos)?),
            0x19 => Op::AndNot(read_rel(data, pos)?, read_rel(data, pos)?),
            0x1A => Op::Shl(read_rel(data, pos)?, read_rel(data, pos)?),
            0x1B => Op::ShrU(read_rel(data, pos)?, read_rel(data, pos)?),
            0x1C => Op::ShrS(read_rel(data, pos)?, read_rel(data, pos)?),
            0x1D => Op::Rol(read_rel(data, pos)?, read_rel(data, pos)?),
            0x1E => Op::Ror(read_rel(data, pos)?, read_rel(data, pos)?),
            0x20 => Op::Eq(read_rel(data, pos)?, read_rel(data, pos)?),
            0x21 => Op::Ne(read_rel(data, pos)?, read_rel(data, pos)?),
            0x22 => Op::LtS(read_rel(data, pos)?, read_rel(data, pos)?),
            0x23 => Op::LeS(read_rel(data, pos)?, read_rel(data, pos)?),
            0x24 => Op::LtU(read_rel(data, pos)?, read_rel(data, pos)?),
            0x25 => Op::LeU(read_rel(data, pos)?, read_rel(data, pos)?),
            0x26 => Op::MinS(read_rel(data, pos)?, read_rel(data, pos)?),
            0x27 => Op::MaxS(read_rel(data, pos)?, read_rel(data, pos)?),
            0x28 => Op::MinU(read_rel(data, pos)?, read_rel(data, pos)?),
            0x29 => Op::MaxU(read_rel(data, pos)?, read_rel(data, pos)?),
            0x30 => Op::Select(
                read_rel(data, pos)?,
                read_rel(data, pos)?,
                read_rel(data, pos)?,
            ),
            0x40 => {
                if *pos + 4 > data.len() {
                    return Err("EOF reading FConst bits".into());
                }
                let bits = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
                *pos += 4;
                Op::FConst(bits)
            }
            0x41 => Op::FNeg(read_rel(data, pos)?),
            0x42 => Op::FAbs(read_rel(data, pos)?),
            0x43 => Op::FSqrt(read_rel(data, pos)?),
            0x44 => Op::FAdd(read_rel(data, pos)?, read_rel(data, pos)?),
            0x45 => Op::FSub(read_rel(data, pos)?, read_rel(data, pos)?),
            0x46 => Op::FMul(read_rel(data, pos)?, read_rel(data, pos)?),
            0x47 => Op::FDiv(read_rel(data, pos)?, read_rel(data, pos)?),
            0x48 => Op::FMin(read_rel(data, pos)?, read_rel(data, pos)?),
            0x49 => Op::FMax(read_rel(data, pos)?, read_rel(data, pos)?),
            0x4A => Op::FFma(read_rel(data, pos)?, read_rel(data, pos)?, read_rel(data, pos)?),
            0x80..=0xFD => {
                let id = (tag - 0x80) as u16;
                let argc = *data.get(*pos).ok_or("EOF reading Macro argc")? as usize;
                *pos += 1;
                if argc > MAX_ARITY as usize {
                    return Err(format!("Macro argc {} exceeds MAX_ARITY", argc));
                }
                let mut args = Vec::with_capacity(argc);
                for _ in 0..argc {
                    args.push(read_rel(data, pos)?);
                }
                Op::Macro { id, args }
            }
            0xFE => {
                let id_u64 = read_uleb128(data, pos)?;
                if id_u64 > u16::MAX as u64 {
                    return Err("Macro id overflow".into());
                }
                let id = id_u64 as u16;
                let argc = *data.get(*pos).ok_or("EOF reading extended Macro argc")? as usize;
                *pos += 1;
                if argc > MAX_ARITY as usize {
                    return Err(format!("extended Macro argc {} exceeds MAX_ARITY", argc));
                }
                let mut args = Vec::with_capacity(argc);
                for _ in 0..argc {
                    args.push(read_rel(data, pos)?);
                }
                Op::Macro { id, args }
            }
            other => return Err(format!("unknown NOEMA opcode 0x{:02x}", other)),
        };
        let id = g.add(op);
        if id != cur {
            return Err("non-canonical duplicate node in encoded NOEMA graph".into());
        }
    }

    let out_count_u64 = read_uleb128(data, pos)?;
    if out_count_u64 > MAX_OUTPUTS as u64 {
        return Err(format!("output count {} exceeds MAX_OUTPUTS ({})", out_count_u64, MAX_OUTPUTS));
    }
    let out_count = out_count_u64 as usize;
    let total = g.nodes.len() as u64;
    let mut outputs = Vec::with_capacity(out_count);
    for _ in 0..out_count {
        let delta = read_uleb128(data, pos)?;
        if total == 0 || delta >= total {
            return Err("invalid output index".into());
        }
        outputs.push((total - 1 - delta) as u32);
    }
    g.outputs = outputs;
    g.validate(true)?;
    Ok(g)
}

fn encode_schedule(s: &LoopSchedule, out: &mut Vec<u8>) {
    let flags = (if s.use_bmi { 1 } else { 0 })
        | (if s.use_lea { 2 } else { 0 })
        | (if s.vectorize_avx2 { 4 } else { 0 });
    out.push(s.unroll);
    out.push(s.accumulators);
    out.push(flags);
    write_uleb128(out, s.prefetch_dist as u64);
}

fn decode_schedule(data: &[u8], pos: &mut usize) -> Result<LoopSchedule, String> {
    if *pos + 3 > data.len() {
        return Err("EOF reading schedule".into());
    }
    let unroll = data[*pos];
    let accumulators = data[*pos + 1];
    let flags = data[*pos + 2];
    *pos += 3;
    let prefetch_dist = read_uleb128(data, pos)? as u16;
    Ok(LoopSchedule {
        unroll,
        accumulators,
        use_bmi: (flags & 1) != 0,
        use_lea: (flags & 2) != 0,
        prefetch_dist,
        vectorize_avx2: (flags & 4) != 0,
    })
}

/// Encode a complete NOEMA Program into a self-contained `.nma` binary payload.
pub fn encode_program(prog: &Program) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(&MAGIC);
    out.push(FORMAT_VERSION);
    match &prog.kind {
        ProgramKind::Scalar => out.push(0x01),
        ProgramKind::InPlaceTuple { len } => {
            out.push(0x02);
            out.push(*len);
        }
        ProgramKind::ArrayFold {
            init,
            combine,
            schedule,
        } => {
            out.push(0x03);
            write_sleb128(&mut out, *init);
            out.push(*combine as u8);
            encode_schedule(schedule, &mut out);
        }
        ProgramKind::ArrayScan { schedule } => {
            out.push(0x04);
            encode_schedule(schedule, &mut out);
        }
        ProgramKind::ByteScan { mode, schedule } => {
            out.push(0x05);
            out.push(*mode as u8);
            encode_schedule(schedule, &mut out);
        }
        ProgramKind::DotI8 { schedule } => {
            out.push(0x06);
            encode_schedule(schedule, &mut out);
        }
        ProgramKind::ArrayMapF32 { schedule } => {
            out.push(0x07);
            encode_schedule(schedule, &mut out);
        }
        ProgramKind::ArrayFilter { schedule } => {
            out.push(0x08);
            encode_schedule(schedule, &mut out);
        }
    }
    let compacted = prog.graph.compact();
    encode_graph(&compacted, &mut out);
    out
}

pub fn decode_program(data: &[u8]) -> Result<Program, String> {
    if data.len() < 6 || data[0..4] != MAGIC {
        return Err("invalid NOEMA magic header".into());
    }
    if data[4] != FORMAT_VERSION {
        return Err(format!("unsupported NOEMA version {}", data[4]));
    }
    let mut pos = 6;
    let kind = match data[5] {
        0x01 => ProgramKind::Scalar,
        0x02 => {
            let len = *data.get(pos).ok_or("EOF reading tuple len")?;
            pos += 1;
            ProgramKind::InPlaceTuple { len }
        }
        0x03 => {
            let init = read_sleb128(data, &mut pos)?;
            let comb_byte = *data.get(pos).ok_or("EOF reading combine op")?;
            pos += 1;
            let combine = CombineOp::from_u8(comb_byte).ok_or("invalid combine op")?;
            let schedule = decode_schedule(data, &mut pos)?;
            ProgramKind::ArrayFold {
                init,
                combine,
                schedule,
            }
        }
        0x04 => {
            let schedule = decode_schedule(data, &mut pos)?;
            ProgramKind::ArrayScan { schedule }
        }
        0x05 => {
            let m = *data.get(pos).ok_or("EOF reading byte_scan mode")?;
            pos += 1;
            let mode = ByteScanKind::from_u8(m).ok_or("invalid byte_scan mode")?;
            let schedule = decode_schedule(data, &mut pos)?;
            ProgramKind::ByteScan { mode, schedule }
        }
        0x06 => {
            let schedule = decode_schedule(data, &mut pos)?;
            ProgramKind::DotI8 { schedule }
        }
        0x07 => {
            let schedule = decode_schedule(data, &mut pos)?;
            ProgramKind::ArrayMapF32 { schedule }
        }
        0x08 => {
            let schedule = decode_schedule(data, &mut pos)?;
            ProgramKind::ArrayFilter { schedule }
        }
        other => return Err(format!("unknown program kind 0x{:02x}", other)),
    };
    let graph = decode_graph(data, &mut pos)?;
    if pos != data.len() {
        return Err(format!("trailing bytes in .nma payload ({} unused)", data.len() - pos));
    }
    let prog = Program { kind, graph };
    prog.validate()?;
    Ok(prog)
}
