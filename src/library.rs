use std::collections::HashMap;

use crate::codec::encode_graph;
use crate::ir::{Graph, Hash128, NodeId, Op};

/// A learned post-human computational concept extracted automatically from a corpus of
/// verified NOEMA DAGs and promoted to a single-byte opcode (0x80+id).
#[derive(Clone, Debug)]
pub struct LearnedConcept {
    pub id: u16,
    pub hash: Hash128,
    pub arity: u8,
    pub body: Graph,
    pub occurrences: usize,
    pub bytes_saved: usize,
}

/// DreamCoder-style evolving vocabulary of compressed subgraph concepts.
#[derive(Clone, Debug, Default)]
pub struct ConceptLibrary {
    pub concepts: Vec<LearnedConcept>,
}

impl ConceptLibrary {
    pub fn new() -> Self {
        Self {
            concepts: Vec::new(),
        }
    }

    /// Extract a depth-2 parameterized subgraph rooted at `root` in `g`.
    /// Returns `(template_graph, bound_external_args)` if the subgraph has >= 2 compute ops.
    fn extract_pattern(g: &Graph, root: NodeId, max_depth: usize) -> Option<(Graph, Vec<NodeId>)> {
        // Skip trivial leaf nodes.
        if matches!(g.nodes[root as usize], Op::Arg(_) | Op::Const(_) | Op::Macro { .. }) {
            return None;
        }

        // Collect nodes up to `max_depth` below `root`.
        let mut included: HashMap<NodeId, usize> = HashMap::new(); // node -> min depth from root
        let mut stack = vec![(root, 0usize)];
        while let Some((nid, d)) = stack.pop() {
            if let Some(&prev_d) = included.get(&nid) {
                if prev_d <= d {
                    continue;
                }
            }
            if matches!(g.nodes[nid as usize], Op::Arg(_) | Op::Macro { .. }) {
                continue;
            }
            included.insert(nid, d);
            if d + 1 < max_depth {
                for c in g.nodes[nid as usize].children() {
                    stack.push((c, d + 1));
                }
            }
        }

        let compute_ops = included
            .keys()
            .filter(|&&id| !matches!(g.nodes[id as usize], Op::Const(_)))
            .count();
        if compute_ops < 2 {
            return None;
        }

        // Build parameterized template Graph in topological order.
        let mut sorted: Vec<NodeId> = included.keys().copied().collect();
        sorted.sort_unstable();

        let mut ext_args: Vec<NodeId> = Vec::new();
        let mut ext_map: HashMap<NodeId, u8> = HashMap::new();

        // First scan external children to determine template arity cleanly.
        for &nid in &sorted {
            for c in g.nodes[nid as usize].children() {
                if !included.contains_key(&c) && !ext_map.contains_key(&c) {
                    let arg_idx = ext_args.len() as u8;
                    ext_args.push(c);
                    ext_map.insert(c, arg_idx);
                }
            }
        }
        if ext_args.is_empty() || ext_args.len() > 4 {
            return None;
        }

        let mut tpl = Graph::new(ext_args.len() as u8);
        let mut node_map: HashMap<NodeId, NodeId> = HashMap::new();

        for &nid in &sorted {
            let resolve = |c: NodeId, tpl: &mut Graph, nm: &HashMap<NodeId, NodeId>| -> NodeId {
                if let Some(&mapped) = nm.get(&c) {
                    mapped
                } else {
                    tpl.arg(ext_map[&c])
                }
            };
            let new_op = match &g.nodes[nid as usize] {
                Op::Const(v) => Op::Const(*v),
                Op::Neg(a) => Op::Neg(resolve(*a, &mut tpl, &node_map)),
                Op::Not(a) => Op::Not(resolve(*a, &mut tpl, &node_map)),
                Op::Abs(a) => Op::Abs(resolve(*a, &mut tpl, &node_map)),
                Op::PopCnt(a) => Op::PopCnt(resolve(*a, &mut tpl, &node_map)),
                Op::Clz(a) => Op::Clz(resolve(*a, &mut tpl, &node_map)),
                Op::Ctz(a) => Op::Ctz(resolve(*a, &mut tpl, &node_map)),
                Op::Bswap(a) => Op::Bswap(resolve(*a, &mut tpl, &node_map)),
                Op::Blsr(a) => Op::Blsr(resolve(*a, &mut tpl, &node_map)),
                Op::Blsi(a) => Op::Blsi(resolve(*a, &mut tpl, &node_map)),
                Op::Blsmsk(a) => Op::Blsmsk(resolve(*a, &mut tpl, &node_map)),
                Op::Add(a, b) => Op::Add(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::Sub(a, b) => Op::Sub(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::Mul(a, b) => Op::Mul(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::MulHiU(a, b) => Op::MulHiU(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::UDiv(a, b) => Op::UDiv(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::URem(a, b) => Op::URem(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::And(a, b) => Op::And(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::Or(a, b) => Op::Or(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::Xor(a, b) => Op::Xor(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::AndNot(a, b) => Op::AndNot(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::Shl(a, b) => Op::Shl(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::ShrU(a, b) => Op::ShrU(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::ShrS(a, b) => Op::ShrS(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::Rol(a, b) => Op::Rol(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::Ror(a, b) => Op::Ror(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::Eq(a, b) => Op::Eq(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::Ne(a, b) => Op::Ne(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::LtS(a, b) => Op::LtS(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::LeS(a, b) => Op::LeS(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::LtU(a, b) => Op::LtU(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::LeU(a, b) => Op::LeU(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::MinS(a, b) => Op::MinS(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::MaxS(a, b) => Op::MaxS(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::MinU(a, b) => Op::MinU(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::MaxU(a, b) => Op::MaxU(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::Select(c, a, b) => Op::Select(
                    resolve(*c, &mut tpl, &node_map),
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                ),
                Op::FConst(bits) => Op::FConst(*bits),
                Op::FNeg(a) => Op::FNeg(resolve(*a, &mut tpl, &node_map)),
                Op::FAbs(a) => Op::FAbs(resolve(*a, &mut tpl, &node_map)),
                Op::FSqrt(a) => Op::FSqrt(resolve(*a, &mut tpl, &node_map)),
                Op::FAdd(a, b) => Op::FAdd(resolve(*a, &mut tpl, &node_map), resolve(*b, &mut tpl, &node_map)),
                Op::FSub(a, b) => Op::FSub(resolve(*a, &mut tpl, &node_map), resolve(*b, &mut tpl, &node_map)),
                Op::FMul(a, b) => Op::FMul(resolve(*a, &mut tpl, &node_map), resolve(*b, &mut tpl, &node_map)),
                Op::FDiv(a, b) => Op::FDiv(resolve(*a, &mut tpl, &node_map), resolve(*b, &mut tpl, &node_map)),
                Op::FMin(a, b) => Op::FMin(resolve(*a, &mut tpl, &node_map), resolve(*b, &mut tpl, &node_map)),
                Op::FMax(a, b) => Op::FMax(resolve(*a, &mut tpl, &node_map), resolve(*b, &mut tpl, &node_map)),
                Op::FFma(a, b, c) => Op::FFma(
                    resolve(*a, &mut tpl, &node_map),
                    resolve(*b, &mut tpl, &node_map),
                    resolve(*c, &mut tpl, &node_map),
                ),
                Op::Arg(_) | Op::Macro { .. } => unreachable!(),
            };
            let tid = tpl.add(new_op);
            node_map.insert(nid, tid);
        }
        tpl.set_output(node_map[&root]);
        Some((tpl.compact(), ext_args))
    }

    /// DreamCoder "Sleep Phase": mine frequent computational concepts across a corpus of
    /// verified graphs, rank by Minimum Description Length (MDL) byte savings, and promote
    /// the highest-value concepts into single-byte Learned Macro-Opcodes (0x80+)!
    pub fn mine_concepts(&mut self, corpus: &[Graph], max_new_concepts: usize) -> Vec<LearnedConcept> {
        let mut working: Vec<Graph> = corpus.iter().map(|g| self.compress_graph(g)).collect();
        let mut added = Vec::new();

        for _ in 0..max_new_concepts {
            let mut counts: HashMap<Hash128, (Graph, usize)> = HashMap::new();
            for g in &working {
                for nid in 0..g.nodes.len() as NodeId {
                    for depth in [2usize, 3] {
                        if let Some((tpl, _)) = Self::extract_pattern(g, nid, depth) {
                            let h = tpl.root_hash();
                            counts
                                .entry(h)
                                .and_modify(|e| e.1 += 1)
                                .or_insert((tpl, 1));
                        }
                    }
                }
            }

            // Pick concept maximizing real MDL byte savings across the corpus!
            let mut best: Option<(Hash128, Graph, usize, usize)> = None;
            for (h, (tpl, occ)) in counts {
                if self.concepts.iter().any(|c| c.hash == h) {
                    continue;
                }
                if occ < 2 && tpl.op_count() < 3 {
                    continue;
                }
                let mut tmp_buf = Vec::new();
                encode_graph(&tpl, &mut tmp_buf);
                let pattern_bytes = tmp_buf.len().saturating_sub(4); // subtract graph header
                let call_bytes = 2 + tpl.arity as usize; // 1B opcode + 1B argc + arity deltas
                if pattern_bytes <= call_bytes {
                    continue;
                }
                let saved = occ * (pattern_bytes - call_bytes);
                if saved == 0 {
                    continue;
                }
                let take = match &best {
                    None => true,
                    Some((_, _, _, best_saved)) => saved > *best_saved,
                };
                if take {
                    best = Some((h, tpl, occ, saved));
                }
            }

            let Some((h, tpl, occ, saved)) = best else {
                break;
            };

            let id = self.concepts.len() as u16;
            let concept = LearnedConcept {
                id,
                hash: h,
                arity: tpl.arity,
                body: tpl,
                occurrences: occ,
                bytes_saved: saved,
            };
            self.concepts.push(concept.clone());
            added.push(concept);

            // Re-compress working corpus before mining next layer (enables hierarchical concepts!).
            working = working.iter().map(|g| self.compress_graph(g)).collect();
        }
        added
    }

    /// Compress a NOEMA Graph by replacing matching subgraphs with single-byte Learned Macro-Opcodes!
    pub fn compress_graph(&self, g: &Graph) -> Graph {
        if self.concepts.is_empty() {
            return g.compact();
        }
        let lookup: HashMap<Hash128, &LearnedConcept> =
            self.concepts.iter().map(|c| (c.hash, c)).collect();

        let mut cur = g.compact();
        // Repeatedly fold matches from bottom up until fixed point.
        for _ in 0..4 {
            let mut replaced_any = false;
            let mut out = Graph::new(cur.arity);
            let mut map = vec![0u32; cur.nodes.len()];

            for i in 0..cur.nodes.len() {
                let nid = i as NodeId;
                let mut matched = None;
                for depth in [3usize, 2] {
                    if let Some((tpl, ext_args)) = Self::extract_pattern(&cur, nid, depth) {
                        if let Some(concept) = lookup.get(&tpl.root_hash()) {
                            let mapped_args: Vec<NodeId> =
                                ext_args.iter().map(|&a| map[a as usize]).collect();
                            matched = Some(Op::Macro {
                                id: concept.id,
                                args: mapped_args,
                            });
                            break;
                        }
                    }
                }
                let op = if let Some(mop) = matched {
                    replaced_any = true;
                    mop
                } else {
                    cur.nodes[i].remap(&map)
                };
                map[i] = out.add(op);
            }
            out.outputs = cur.outputs.iter().map(|&o| map[o as usize]).collect();
            cur = out.compact();
            if !replaced_any {
                break;
            }
        }
        cur
    }

    /// Expand all Learned Macro-Opcodes back into primitive ops for SAT verification & x86-64 codegen.
    pub fn expand_graph(&self, g: &Graph) -> Graph {
        let mut cur = g.clone();
        for _ in 0..8 {
            let has_macro = cur.nodes.iter().any(|op| matches!(op, Op::Macro { .. }));
            if !has_macro {
                break;
            }
            let mut out = Graph::new(cur.arity);
            let mut map = vec![0u32; cur.nodes.len()];
            for (i, op) in cur.nodes.iter().enumerate() {
                if let Op::Macro { id, args } = op {
                    let concept = &self.concepts[*id as usize];
                    let mapped_args: Vec<NodeId> = args.iter().map(|&a| map[a as usize]).collect();
                    let mut body_map = vec![0u32; concept.body.nodes.len()];
                    for (bi, bop) in concept.body.nodes.iter().enumerate() {
                        body_map[bi] = match bop {
                            Op::Arg(idx) => mapped_args[*idx as usize],
                            other => out.add(other.remap(&body_map)),
                        };
                    }
                    map[i] = body_map[concept.body.outputs[0] as usize];
                } else {
                    map[i] = out.add(op.remap(&map));
                }
            }
            out.outputs = cur.outputs.iter().map(|&o| map[o as usize]).collect();
            cur = out.compact();
        }
        cur
    }
}
