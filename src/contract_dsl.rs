use std::fs;
use std::path::Path;

use crate::eval::eval_scalar;
use crate::ir::{ByteScanKind, CombineOp, Graph, LoopSchedule, NodeId, Op, Program};
use crate::verifier::Contract;

/// Parsed user-programmable Boundary Contract (`.nmac` file).
/// Humans or upstream agents write ONLY the `.nmac` contract; NOEMA synthesizes,
/// proves, and compiles the `.nma` binary graph automatically.
#[derive(Clone, Debug)]
pub enum ContractSpec {
    ScalarExpr {
        name: String,
        arity: u8,
        ref_graph: Graph,
    },
    ScalarExamples {
        name: String,
        arity: u8,
        examples: Vec<(Vec<i64>, i64)>,
    },
    Sort {
        name: String,
        n: usize,
    },
    ArrayFold {
        name: String,
        init: i64,
        combine: CombineOp,
        element_graph: Graph,
    },
    ArrayScan {
        name: String,
        body_graph: Graph,
    },
    ByteScan {
        name: String,
        mode: ByteScanKind,
    },
    DotI8 {
        name: String,
    },
}

impl ContractSpec {
    pub fn name(&self) -> &str {
        match self {
            ContractSpec::ScalarExpr { name, .. }
            | ContractSpec::ScalarExamples { name, .. }
            | ContractSpec::Sort { name, .. }
            | ContractSpec::ArrayFold { name, .. }
            | ContractSpec::ArrayScan { name, .. }
            | ContractSpec::ByteScan { name, .. }
            | ContractSpec::DotI8 { name } => name,
        }
    }

    pub fn to_verifier_contract(&self) -> Option<Contract> {
        match self {
            ContractSpec::ScalarExpr {
                name,
                arity,
                ref_graph,
            } => {
                let g = ref_graph.clone();
                Some(Contract::Scalar {
                    name: name.clone(),
                    arity: *arity,
                    oracle: Box::new(move |args| eval_scalar(&g, args)),
                    ref_graph: Some(ref_graph.clone()),
                })
            }
            ContractSpec::Sort { name, n } => Some(Contract::SortNetwork {
                name: name.clone(),
                n: *n,
            }),
            _ => None,
        }
    }

    pub fn to_seed_program(&self) -> Option<Program> {
        match self {
            ContractSpec::ArrayFold {
                init,
                combine,
                element_graph,
                ..
            } => Some(Program::array_fold(
                *init,
                *combine,
                LoopSchedule::default(),
                element_graph.clone(),
            )),
            ContractSpec::ArrayScan { body_graph, .. } => {
                Some(Program::array_scan(LoopSchedule::default(), body_graph.clone()))
            }
            ContractSpec::ByteScan { mode, .. } => {
                Some(Program::byte_scan(*mode, LoopSchedule {
                    unroll: 4,
                    accumulators: 2,
                    use_bmi: true,
                    use_lea: true,
                    prefetch_dist: 256,
                    vectorize_avx2: true,
                }))
            }
            ContractSpec::DotI8 { .. } => Some(Program::dot_i8(LoopSchedule {
                unroll: 4,
                accumulators: 4,
                use_bmi: true,
                use_lea: true,
                prefetch_dist: 256,
                vectorize_avx2: true,
            })),
            _ => None,
        }
    }
}

pub fn parse_contract_file(path: &Path) -> Result<ContractSpec, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    parse_contract_str(&text)
}

pub fn parse_contract_str(input: &str) -> Result<ContractSpec, String> {
    let mut name: Option<String> = None;
    let mut kind_line: Option<String> = None;
    let mut spec_expr: Option<String> = None;
    let mut examples: Vec<(Vec<i64>, i64)> = Vec::new();
    let mut in_examples = false;

    for raw_line in input.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("contract ") {
            in_examples = false;
            name = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("kind ") {
            in_examples = false;
            kind_line = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("spec ") {
            in_examples = false;
            spec_expr = Some(rest.trim().to_string());
        } else if line == "examples" {
            in_examples = true;
        } else if line.starts_with("verify ") {
            in_examples = false;
        } else if in_examples {
            let parts: Vec<&str> = line.split("->").collect();
            if parts.len() != 2 {
                return Err(format!("invalid example line: `{line}`"));
            }
            let ins: Result<Vec<i64>, _> = parts[0]
                .split(',')
                .map(|s| parse_int_literal(s.trim()))
                .collect();
            let out = parse_int_literal(parts[1].trim())?;
            examples.push((ins?, out));
        } else {
            return Err(format!("unrecognized contract directive: `{line}`"));
        }
    }

    let name = name.ok_or("missing `contract <name>` directive")?;
    let kind = kind_line.ok_or("missing `kind <...>` directive")?;

    if let Some(inner) = kind.strip_prefix("scalar(").and_then(|s| s.strip_suffix(')')) {
        let arity: u8 = inner.trim().parse().map_err(|_| "invalid scalar arity")?;
        if let Some(expr) = spec_expr {
            let mut parser = ExprParser::new(&expr, arity, VarMode::Scalar);
            let g = parser.parse_graph()?;
            return Ok(ContractSpec::ScalarExpr {
                name,
                arity,
                ref_graph: g,
            });
        } else if !examples.is_empty() {
            return Ok(ContractSpec::ScalarExamples {
                name,
                arity,
                examples,
            });
        } else {
            return Err("scalar contract requires `spec <expr>` or `examples`".into());
        }
    }

    if let Some(inner) = kind.strip_prefix("sort(").and_then(|s| s.strip_suffix(')')) {
        let n: usize = inner.trim().parse().map_err(|_| "invalid sort(N) width")?;
        return Ok(ContractSpec::Sort { name, n });
    }

    if let Some(inner) = kind.strip_prefix("array_fold(").and_then(|s| s.strip_suffix(')')) {
        let parts: Vec<&str> = inner.split(',').map(|s| s.trim()).collect();
        let combine = match parts[0] {
            "add" => CombineOp::Add,
            "xor" => CombineOp::Xor,
            "min" => CombineOp::MinS,
            "max" => CombineOp::MaxS,
            "or" => CombineOp::BitOr,
            "and" => CombineOp::BitAnd,
            other => return Err(format!("unknown combine op `{other}`")),
        };
        let mut init = combine.identity();
        if let Some(init_part) = parts.get(1) {
            if let Some(v) = init_part.strip_prefix("init=") {
                init = parse_int_literal(v.trim())?;
            }
        }
        let expr = spec_expr.ok_or("array_fold requires `spec <expr>`")?;
        let mut parser = ExprParser::new(&expr, 3, VarMode::ArrayFold);
        let element_graph = parser.parse_graph()?;
        return Ok(ContractSpec::ArrayFold {
            name,
            init,
            combine,
            element_graph,
        });
    }

    if kind == "array_scan" {
        let expr = spec_expr.ok_or("array_scan requires `spec <expr>`")?;
        let mut parser = ExprParser::new(&expr, 3, VarMode::ArrayScan);
        let body_graph = parser.parse_graph()?;
        return Ok(ContractSpec::ArrayScan { name, body_graph });
    }

    if let Some(inner) = kind.strip_prefix("byte_scan(").and_then(|s| s.strip_suffix(')')) {
        let mode = match inner.trim() {
            "is_ascii" => ByteScanKind::IsAscii,
            "count_byte" => ByteScanKind::CountByte,
            "count_json" => ByteScanKind::CountJsonStructural,
            other => return Err(format!("unknown byte_scan mode `{other}`")),
        };
        return Ok(ContractSpec::ByteScan { name, mode });
    }

    if kind == "dot_i8" {
        return Ok(ContractSpec::DotI8 { name });
    }

    Err(format!("unsupported contract kind `{kind}`"))
}

fn parse_int_literal(s: &str) -> Result<i64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
            .map(|v| v as i64)
            .map_err(|_| format!("invalid hex literal `{s}`"))
    } else {
        s.parse::<i64>()
            .map_err(|_| format!("invalid integer literal `{s}`"))
    }
}

#[derive(Clone, Copy)]
enum VarMode {
    Scalar,
    ArrayFold,
    ArrayScan,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Num(i64),
    LParen,
    RParen,
    Comma,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Shl,
    ShrU,
    ShrS,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

struct ExprParser {
    toks: Vec<Tok>,
    pos: usize,
    graph: Graph,
    mode: VarMode,
}

impl ExprParser {
    fn new(src: &str, arity: u8, mode: VarMode) -> Self {
        let toks = tokenize(src);
        Self {
            toks,
            pos: 0,
            graph: Graph::new(arity),
            mode,
        }
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn bump(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn parse_graph(&mut self) -> Result<Graph, String> {
        let root = self.parse_cmp()?;
        if self.pos < self.toks.len() {
            return Err(format!("unexpected trailing token {:?}", self.toks[self.pos]));
        }
        self.graph.set_output(root);
        Ok(self.graph.compact())
    }

    fn parse_cmp(&mut self) -> Result<NodeId, String> {
        let mut lhs = self.parse_bitor()?;
        while let Some(tok) = self.peek().cloned() {
            match tok {
                Tok::Eq | Tok::Ne | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge => {
                    self.bump();
                    let rhs = self.parse_bitor()?;
                    lhs = match tok {
                        Tok::Eq => self.graph.add(Op::Eq(lhs, rhs)),
                        Tok::Ne => self.graph.add(Op::Ne(lhs, rhs)),
                        Tok::Lt => self.graph.add(Op::LtS(lhs, rhs)),
                        Tok::Le => self.graph.add(Op::LeS(lhs, rhs)),
                        Tok::Gt => self.graph.add(Op::LtS(rhs, lhs)),
                        Tok::Ge => self.graph.add(Op::LeS(rhs, lhs)),
                        _ => unreachable!(),
                    };
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<NodeId, String> {
        let mut lhs = self.parse_bitxor()?;
        while matches!(self.peek(), Some(Tok::Pipe)) {
            self.bump();
            let rhs = self.parse_bitxor()?;
            lhs = self.graph.add(Op::Or(lhs, rhs));
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<NodeId, String> {
        let mut lhs = self.parse_bitand()?;
        while matches!(self.peek(), Some(Tok::Caret)) {
            self.bump();
            let rhs = self.parse_bitand()?;
            lhs = self.graph.add(Op::Xor(lhs, rhs));
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<NodeId, String> {
        let mut lhs = self.parse_shift()?;
        while matches!(self.peek(), Some(Tok::Amp)) {
            self.bump();
            let rhs = self.parse_shift()?;
            lhs = self.graph.add(Op::And(lhs, rhs));
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<NodeId, String> {
        let mut lhs = self.parse_add()?;
        while let Some(tok) = self.peek().cloned() {
            match tok {
                Tok::Shl | Tok::ShrU | Tok::ShrS => {
                    self.bump();
                    let rhs = self.parse_add()?;
                    lhs = match tok {
                        Tok::Shl => self.graph.add(Op::Shl(lhs, rhs)),
                        Tok::ShrU => self.graph.add(Op::ShrU(lhs, rhs)),
                        Tok::ShrS => self.graph.add(Op::ShrS(lhs, rhs)),
                        _ => unreachable!(),
                    };
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<NodeId, String> {
        let mut lhs = self.parse_mul()?;
        while let Some(tok) = self.peek().cloned() {
            match tok {
                Tok::Plus | Tok::Minus => {
                    self.bump();
                    let rhs = self.parse_mul()?;
                    lhs = match tok {
                        Tok::Plus => self.graph.add(Op::Add(lhs, rhs)),
                        Tok::Minus => self.graph.add(Op::Sub(lhs, rhs)),
                        _ => unreachable!(),
                    };
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<NodeId, String> {
        let mut lhs = self.parse_unary()?;
        while let Some(tok) = self.peek().cloned() {
            match tok {
                Tok::Star | Tok::Slash | Tok::Percent => {
                    self.bump();
                    let rhs = self.parse_unary()?;
                    lhs = match tok {
                        Tok::Star => self.graph.add(Op::Mul(lhs, rhs)),
                        Tok::Slash => self.graph.add(Op::UDiv(lhs, rhs)),
                        Tok::Percent => self.graph.add(Op::URem(lhs, rhs)),
                        _ => unreachable!(),
                    };
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<NodeId, String> {
        match self.peek().cloned() {
            Some(Tok::Tilde) => {
                self.bump();
                let x = self.parse_unary()?;
                Ok(self.graph.add(Op::Not(x)))
            }
            Some(Tok::Minus) => {
                self.bump();
                if let Some(Tok::Num(v)) = self.peek().cloned() {
                    self.bump();
                    return Ok(self.graph.c(v.wrapping_neg()));
                }
                let x = self.parse_unary()?;
                Ok(self.graph.add(Op::Neg(x)))
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<NodeId, String> {
        match self.bump() {
            Some(Tok::Num(v)) => Ok(self.graph.c(v)),
            Some(Tok::LParen) => {
                let inner = self.parse_cmp()?;
                if self.bump() != Some(Tok::RParen) {
                    return Err("expected `)`".into());
                }
                Ok(inner)
            }
            Some(Tok::Ident(name)) => {
                if matches!(self.peek(), Some(Tok::LParen)) {
                    self.bump();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        loop {
                            args.push(self.parse_cmp()?);
                            if matches!(self.peek(), Some(Tok::Comma)) {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    if self.bump() != Some(Tok::RParen) {
                        return Err(format!("expected `)` closing call `{name}`"));
                    }
                    return self.build_builtin(&name, &args);
                }
                let idx = self.resolve_var(&name)?;
                Ok(self.graph.arg(idx))
            }
            other => Err(format!("unexpected token in contract spec: {:?}", other)),
        }
    }

    fn resolve_var(&self, name: &str) -> Result<u8, String> {
        match self.mode {
            VarMode::Scalar => match name {
                "a" | "x" | "arg0" => Ok(0),
                "b" | "y" | "lo" | "arg1" => Ok(1),
                "c" | "z" | "hi" | "m" | "mask" | "arg2" => Ok(2),
                "d" | "w" | "arg3" => Ok(3),
                _ => Err(format!("unknown scalar contract variable `{name}`")),
            },
            VarMode::ArrayFold => match name {
                "x" | "elem" | "arg0" => Ok(0),
                "p0" | "lo" | "thr" | "threshold" | "arg1" => Ok(1),
                "p1" | "hi" | "arg2" => Ok(2),
                _ => Err(format!("unknown array_fold variable `{name}`")),
            },
            VarMode::ArrayScan => match name {
                "state" | "acc" | "arg0" => Ok(0),
                "x" | "elem" | "arg1" => Ok(1),
                "p0" | "key" | "arg2" => Ok(2),
                _ => Err(format!("unknown array_scan variable `{name}`")),
            },
        }
    }

    fn build_builtin(&mut self, name: &str, args: &[NodeId]) -> Result<NodeId, String> {
        let expect = |n: usize| -> Result<(), String> {
            if args.len() != n {
                Err(format!("builtin `{name}` expects {n} args, got {}", args.len()))
            } else {
                Ok(())
            }
        };
        match name {
            "abs" => { expect(1)?; Ok(self.graph.add(Op::Abs(args[0]))) }
            "popcnt" => { expect(1)?; Ok(self.graph.add(Op::PopCnt(args[0]))) }
            "clz" => { expect(1)?; Ok(self.graph.add(Op::Clz(args[0]))) }
            "ctz" => { expect(1)?; Ok(self.graph.add(Op::Ctz(args[0]))) }
            "bswap" => { expect(1)?; Ok(self.graph.add(Op::Bswap(args[0]))) }
            "blsr" => { expect(1)?; Ok(self.graph.add(Op::Blsr(args[0]))) }
            "blsi" => { expect(1)?; Ok(self.graph.add(Op::Blsi(args[0]))) }
            "min" => { expect(2)?; Ok(self.graph.add(Op::MinS(args[0], args[1]))) }
            "max" => { expect(2)?; Ok(self.graph.add(Op::MaxS(args[0], args[1]))) }
            "minu" => { expect(2)?; Ok(self.graph.add(Op::MinU(args[0], args[1]))) }
            "maxu" => { expect(2)?; Ok(self.graph.add(Op::MaxU(args[0], args[1]))) }
            "rol" => { expect(2)?; Ok(self.graph.add(Op::Rol(args[0], args[1]))) }
            "ror" => { expect(2)?; Ok(self.graph.add(Op::Ror(args[0], args[1]))) }
            "andn" => { expect(2)?; Ok(self.graph.add(Op::AndNot(args[0], args[1]))) }
            "select" => { expect(3)?; Ok(self.graph.add(Op::Select(args[0], args[1], args[2]))) }
            "clamp" => {
                expect(3)?;
                let m = self.graph.add(Op::MaxS(args[0], args[1]));
                Ok(self.graph.add(Op::MinS(m, args[2])))
            }
            _ => Err(format!("unknown builtin `{name}` in contract spec")),
        }
    }
}

fn tokenize(s: &str) -> Vec<Tok> {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(s[start..i].to_string()));
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            if b == b'0' && i + 1 < bytes.len() && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                i += 2;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let v = u64::from_str_radix(&s[start + 2..i], 16).unwrap_or(0) as i64;
                out.push(Tok::Num(v));
            } else {
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let v = s[start..i].parse::<i64>().unwrap_or(0);
                out.push(Tok::Num(v));
            }
            continue;
        }
        let two = if i + 1 < bytes.len() { &s[i..i + 2] } else { "" };
        let three = if i + 2 < bytes.len() { &s[i..i + 3] } else { "" };
        if three == ">>>" {
            out.push(Tok::ShrS);
            i += 3;
            continue;
        }
        match two {
            "<<" => { out.push(Tok::Shl); i += 2; continue; }
            ">>" => { out.push(Tok::ShrU); i += 2; continue; }
            "==" => { out.push(Tok::Eq); i += 2; continue; }
            "!=" => { out.push(Tok::Ne); i += 2; continue; }
            "<=" => { out.push(Tok::Le); i += 2; continue; }
            ">=" => { out.push(Tok::Ge); i += 2; continue; }
            _ => {}
        }
        match b {
            b'(' => out.push(Tok::LParen),
            b')' => out.push(Tok::RParen),
            b',' => out.push(Tok::Comma),
            b'+' => out.push(Tok::Plus),
            b'-' => out.push(Tok::Minus),
            b'*' => out.push(Tok::Star),
            b'/' => out.push(Tok::Slash),
            b'%' => out.push(Tok::Percent),
            b'&' => out.push(Tok::Amp),
            b'|' => out.push(Tok::Pipe),
            b'^' => out.push(Tok::Caret),
            b'~' => out.push(Tok::Tilde),
            b'<' => out.push(Tok::Lt),
            b'>' => out.push(Tok::Gt),
            _ => {}
        }
        i += 1;
    }
    out
}
