use std::collections::HashMap;

use crate::codec::{decode_program, encode_program};
use crate::ir::{Graph, Hash128, NodeId, Op, Program};

/// Magic header for NOEMA Merkle-Linked Multi-Function Module bundles (`.nmam`).
pub const MODULE_MAGIC: [u8; 4] = *b"NMAM";
pub const MODULE_VERSION: u8 = 1;

/// Content-addressed multi-function NOEMA module.
/// Functions are linked strictly by their cryptographic 128-bit Merkle root (`Hash128`),
/// eliminating dependency hell and version drift. Optional string aliases map human names -> roots.
#[derive(Clone, Debug, Default)]
pub struct NoemaModule {
    pub programs: HashMap<Hash128, Program>,
    pub exports: HashMap<String, Hash128>,
}

impl NoemaModule {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a validated NOEMA program into the Merkle store, returning its canonical 128-bit root.
    pub fn insert(&mut self, alias: Option<&str>, prog: Program) -> Result<Hash128, String> {
        prog.validate()?;
        let root = prog.root_hash();
        self.programs.insert(root, prog);
        if let Some(name) = alias {
            self.exports.insert(name.to_string(), root);
        }
        Ok(root)
    }

    pub fn get(&self, hash: Hash128) -> Option<&Program> {
        self.programs.get(&hash)
    }

    pub fn get_by_name(&self, alias: &str) -> Option<&Program> {
        let h = self.exports.get(alias)?;
        self.programs.get(h)
    }

    /// Merkle-Linked Composition: resolve a verified callee purely by its 128-bit `callee_root`,
    /// verify its tamper-proof structural hash, and splice it cleanly into `caller` at `call_args`!
    /// Automatic hash-consing GVN deduplicates shared subgraphs across caller and callee.
    pub fn inline_call_by_hash(
        &self,
        caller: &mut Graph,
        callee_root: Hash128,
        call_args: &[NodeId],
    ) -> Result<NodeId, String> {
        let callee_prog = self
            .programs
            .get(&callee_root)
            .ok_or_else(|| format!("unresolved Merkle dependency {callee_root}"))?;
        if callee_prog.root_hash() != callee_root {
            return Err(format!("Merkle integrity violation for {callee_root}"));
        }
        let cg = &callee_prog.graph;
        if cg.arity as usize != call_args.len() {
            return Err(format!(
                "callee {callee_root} expects {} args, got {}",
                cg.arity,
                call_args.len()
            ));
        }
        if cg.outputs.len() != 1 {
            return Err(format!("callee {callee_root} must have 1 output"));
        }

        let mut map = vec![0u32; cg.nodes.len()];
        for (i, op) in cg.nodes.iter().enumerate() {
            map[i] = match op {
                Op::Arg(a) => call_args[*a as usize],
                other => {
                    let remapped = other.remap(&map);
                    caller.add(remapped)
                }
            };
        }
        Ok(map[cg.outputs[0] as usize])
    }

    /// Serialize the entire Merkle-linked module into a deterministic `.nmam` binary bundle.
    pub fn encode_bundle(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&MODULE_MAGIC);
        out.push(MODULE_VERSION);

        // Sort deterministically by Merkle root for reproducible builds!
        let mut items: Vec<(Hash128, &Program)> =
            self.programs.iter().map(|(&h, p)| (h, p)).collect();
        items.sort_by_key(|(h, _)| *h);

        out.extend_from_slice(&(items.len() as u32).to_le_bytes());
        for (h, p) in &items {
            out.extend_from_slice(&h.0.to_le_bytes());
            out.extend_from_slice(&h.1.to_le_bytes());
            let bytes = encode_program(p);
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&bytes);
        }

        let mut aliases: Vec<(&String, Hash128)> =
            self.exports.iter().map(|(k, &v)| (k, v)).collect();
        aliases.sort_by(|a, b| a.0.cmp(b.0));

        out.extend_from_slice(&(aliases.len() as u32).to_le_bytes());
        for (name, h) in aliases {
            let nb = name.as_bytes();
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(&h.0.to_le_bytes());
            out.extend_from_slice(&h.1.to_le_bytes());
        }
        out
    }

    /// Zero-panic hardened `.nmam` binary module decoder with strict Merkle root verification!
    pub fn decode_bundle(data: &[u8]) -> Result<Self, String> {
        if data.len() < 9 || data[0..4] != MODULE_MAGIC {
            return Err("invalid .nmam module magic".into());
        }
        if data[4] != MODULE_VERSION {
            return Err(format!("unsupported .nmam version {}", data[4]));
        }
        let mut pos = 5usize;
        let read_u32 = |d: &[u8], p: &mut usize| -> Result<u32, String> {
            if *p + 4 > d.len() {
                return Err("EOF reading u32 in .nmam".into());
            }
            let v = u32::from_le_bytes([d[*p], d[*p + 1], d[*p + 2], d[*p + 3]]);
            *p += 4;
            Ok(v)
        };
        let read_u64 = |d: &[u8], p: &mut usize| -> Result<u64, String> {
            if *p + 8 > d.len() {
                return Err("EOF reading u64 in .nmam".into());
            }
            let v = u64::from_le_bytes([
                d[*p], d[*p + 1], d[*p + 2], d[*p + 3], d[*p + 4], d[*p + 5], d[*p + 6], d[*p + 7],
            ]);
            *p += 8;
            Ok(v)
        };

        let prog_count = read_u32(data, &mut pos)? as usize;
        if prog_count > 4096 {
            return Err(format!("module program count {prog_count} exceeds limit"));
        }
        let mut module = NoemaModule::new();
        for _ in 0..prog_count {
            let h0 = read_u64(data, &mut pos)?;
            let h1 = read_u64(data, &mut pos)?;
            let expected = Hash128(h0, h1);
            let blen = read_u32(data, &mut pos)? as usize;
            if pos + blen > data.len() {
                return Err("EOF reading member .nma payload".into());
            }
            let prog = decode_program(&data[pos..pos + blen])?;
            pos += blen;
            if prog.root_hash() != expected {
                return Err(format!(
                    "Merkle root tamper detected: header {expected} != computed {}",
                    prog.root_hash()
                ));
            }
            module.programs.insert(expected, prog);
        }

        let alias_count = read_u32(data, &mut pos)? as usize;
        if alias_count > 4096 {
            return Err(format!("module alias count {alias_count} exceeds limit"));
        }
        for _ in 0..alias_count {
            if pos + 2 > data.len() {
                return Err("EOF reading alias len".into());
            }
            let nlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 2;
            if pos + nlen > data.len() {
                return Err("EOF reading alias name".into());
            }
            let name = std::str::from_utf8(&data[pos..pos + nlen])
                .map_err(|_| "invalid UTF-8 alias name")?
                .to_string();
            pos += nlen;
            let h0 = read_u64(data, &mut pos)?;
            let h1 = read_u64(data, &mut pos)?;
            let target = Hash128(h0, h1);
            if !module.programs.contains_key(&target) {
                return Err(format!("alias `{name}` points to missing Merkle root {target}"));
            }
            module.exports.insert(name, target);
        }
        if pos != data.len() {
            return Err("trailing bytes in .nmam bundle".into());
        }
        Ok(module)
    }
}
