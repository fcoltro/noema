use crate::ir::{Op, Program, ProgramKind};

/// Official Khronos SPIR-V Magic Number.
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.0 (`0x00010000`) for universal portability across Vulkan 1.0–1.3 (AMD, Intel, Apple, NVIDIA).
pub const SPIRV_VERSION_1_0: u32 = 0x0001_0000;

struct SpvBuilder {
    next_id: u32,
    header_body: Vec<u32>,
    decorations: Vec<u32>,
    types_consts: Vec<u32>,
    code: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            header_body: Vec::new(),
            decorations: Vec::new(),
            types_consts: Vec::new(),
            code: Vec::new(),
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn push_inst(buf: &mut Vec<u32>, op: u16, operands: &[u32]) {
        let count = (operands.len() + 1) as u32;
        buf.push((count << 16) | (op as u32));
        buf.extend_from_slice(operands);
    }

    fn push_str_words(out: &mut Vec<u32>, s: &str) {
        let bytes = s.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let mut w = 0u32;
            for b in 0..4 {
                let ch = if i + b < bytes.len() { bytes[i + b] } else { 0 };
                w |= (ch as u32) << (b * 8);
            }
            out.push(w);
            i += 4;
        }
        // If length was an exact multiple of 4, append one null-terminator word!
        if bytes.len() % 4 == 0 {
            out.push(0);
        }
    }

    fn finish(self) -> Vec<u32> {
        let mut words = Vec::with_capacity(
            5 + self.header_body.len() + self.decorations.len() + self.types_consts.len() + self.code.len(),
        );
        words.push(SPIRV_MAGIC);
        words.push(SPIRV_VERSION_1_0);
        words.push(0); // Generator ID
        words.push(self.next_id); // ID Bound
        words.push(0); // Schema
        words.extend_from_slice(&self.header_body);
        words.extend_from_slice(&self.decorations);
        words.extend_from_slice(&self.types_consts);
        words.extend_from_slice(&self.code);
        words
    }
}

/// Compile ANY fused `ArrayMapF32` `.nma` binary graph straight into a spec-compliant
/// **Khronos Vulkan SPIR-V 1.0 binary compute shader** (`.spv`)!
/// Works across AMD, Intel, Apple (MoltenVK), and NVIDIA GPUs with ZERO external dependencies!
///
/// Descriptor / PushConstant ABI:
/// - `DescriptorSet 0, Binding 0`: StorageBuffer `{ float in_data[]; }`
/// - `DescriptorSet 0, Binding 1`: StorageBuffer `{ float out_data[]; }`
/// - `PushConstant`: `{ uint32_t len; float p0; }` (8 bytes)
/// - `LocalSize = (256, 1, 1)`
pub fn compile_array_map_f32_spirv(prog: &Program) -> Result<Vec<u32>, String> {
    prog.validate()?;
    let ProgramKind::ArrayMapF32 { .. } = &prog.kind else {
        return Err("expected ArrayMapF32 program for SPIR-V lowering".into());
    };
    let g = prog.graph.compact();
    let mut b = SpvBuilder::new();

    let glsl_ext = b.alloc_id();
    let main_fn = b.alloc_id();
    let ty_void = b.alloc_id();
    let ty_bool = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ty_f32 = b.alloc_id();
    let ty_uvec3 = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_rt_f32 = b.alloc_id();
    let ty_buf_struct = b.alloc_id();
    let ty_pc_struct = b.alloc_id();
    let ty_ptr_in_uvec3 = b.alloc_id();
    let ty_ptr_in_u32 = b.alloc_id();
    let ty_ptr_buf_struct = b.alloc_id();
    let ty_ptr_buf_f32 = b.alloc_id();
    let ty_ptr_pc_struct = b.alloc_id();
    let ty_ptr_pc_u32 = b.alloc_id();
    let ty_ptr_pc_f32 = b.alloc_id();

    let var_gid = b.alloc_id();
    let var_in = b.alloc_id();
    let var_out = b.alloc_id();
    let var_pc = b.alloc_id();
    let c_u32_0 = b.alloc_id();
    let c_u32_1 = b.alloc_id();

    // 1. Capabilities, ExtInstImport("GLSL.std.450"), MemoryModel, EntryPoint, ExecutionMode
    SpvBuilder::push_inst(&mut b.header_body, 17, &[1]); // OpCapability Shader
    {
        let mut ops = vec![glsl_ext];
        SpvBuilder::push_str_words(&mut ops, "GLSL.std.450");
        SpvBuilder::push_inst(&mut b.header_body, 11, &ops); // OpExtInstImport
    }
    SpvBuilder::push_inst(&mut b.header_body, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
    {
        let mut ops = vec![5, main_fn]; // GLCompute = 5
        SpvBuilder::push_str_words(&mut ops, "main");
        ops.push(var_gid); // SPIR-V 1.0 interface: Input/Output vars only
        SpvBuilder::push_inst(&mut b.header_body, 15, &ops); // OpEntryPoint
    }
    SpvBuilder::push_inst(&mut b.header_body, 16, &[main_fn, 17, 256, 1, 1]); // OpExecutionMode LocalSize 256 1 1

    // 2. Decorations
    SpvBuilder::push_inst(&mut b.decorations, 71, &[var_gid, 11, 28]); // BuiltIn GlobalInvocationId
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_rt_f32, 6, 4]); // ArrayStride 4
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_buf_struct, 3]); // BufferBlock (SSBO in SPIR-V 1.0)
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_buf_struct, 0, 35, 0]); // Member 0 Offset 0
    SpvBuilder::push_inst(&mut b.decorations, 71, &[var_in, 34, 0]); // DescriptorSet 0
    SpvBuilder::push_inst(&mut b.decorations, 71, &[var_in, 33, 0]); // Binding 0
    SpvBuilder::push_inst(&mut b.decorations, 71, &[var_out, 34, 0]); // DescriptorSet 0
    SpvBuilder::push_inst(&mut b.decorations, 71, &[var_out, 33, 1]); // Binding 1
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_pc_struct, 2]); // Block (PushConstant)
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc_struct, 0, 35, 0]); // len Offset 0
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc_struct, 1, 35, 4]); // p0 Offset 4

    // 3. Types, Constants & Global Variables
    SpvBuilder::push_inst(&mut b.types_consts, 19, &[ty_void]); // OpTypeVoid
    SpvBuilder::push_inst(&mut b.types_consts, 20, &[ty_bool]); // OpTypeBool
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[ty_u32, 32, 0]); // OpTypeInt 32 0
    SpvBuilder::push_inst(&mut b.types_consts, 22, &[ty_f32, 32]); // OpTypeFloat 32
    SpvBuilder::push_inst(&mut b.types_consts, 23, &[ty_uvec3, ty_u32, 3]); // OpTypeVector
    SpvBuilder::push_inst(&mut b.types_consts, 33, &[ty_fn, ty_void]); // OpTypeFunction
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[ty_rt_f32, ty_f32]); // OpTypeRuntimeArray
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[ty_buf_struct, ty_rt_f32]); // OpTypeStruct
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[ty_pc_struct, ty_u32, ty_f32]); // OpTypeStruct
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_in_uvec3, 1, ty_uvec3]); // Input
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_in_u32, 1, ty_u32]); // Input
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_buf_struct, 2, ty_buf_struct]); // Uniform
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_buf_f32, 2, ty_f32]); // Uniform
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_pc_struct, 9, ty_pc_struct]); // PushConstant
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_pc_u32, 9, ty_u32]); // PushConstant
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_pc_f32, 9, ty_f32]); // PushConstant

    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_u32_0, 0]); // OpConstant 0u
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_u32_1, 1]); // OpConstant 1u

    // Pre-emit unique FConst(bits) constants into the global Types/Constants section!
    let mut fconst_ids = std::collections::HashMap::<u32, u32>::new();
    for op in &g.nodes {
        if let Op::FConst(bits) = *op {
            fconst_ids.entry(bits).or_insert_with(|| {
                let cid = b.alloc_id();
                SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_f32, cid, bits]);
                cid
            });
        }
    }

    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_in_uvec3, var_gid, 1]); // Input
    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_buf_struct, var_in, 2]); // Uniform (SSBO)
    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_buf_struct, var_out, 2]); // Uniform (SSBO)
    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_pc_struct, var_pc, 9]); // PushConstant

    // 4. Function `main()`
    let lbl_entry = b.alloc_id();
    let lbl_body = b.alloc_id();
    let lbl_exit = b.alloc_id();

    SpvBuilder::push_inst(&mut b.code, 54, &[ty_void, main_fn, 0, ty_fn]); // OpFunction
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_entry]); // OpLabel

    // idx = gl_GlobalInvocationID.x; len = pc.len; if (idx < len) { ... }
    let p_gid_x = b.alloc_id();
    let idx = b.alloc_id();
    let p_len = b.alloc_id();
    let len = b.alloc_id();
    let cond = b.alloc_id();
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_in_u32, p_gid_x, var_gid, c_u32_0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_u32, idx, p_gid_x]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_pc_u32, p_len, var_pc, c_u32_0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_u32, len, p_len]);
    SpvBuilder::push_inst(&mut b.code, 176, &[ty_bool, cond, idx, len]); // OpULessThan
    SpvBuilder::push_inst(&mut b.code, 247, &[lbl_exit, 0]); // OpSelectionMerge
    SpvBuilder::push_inst(&mut b.code, 250, &[cond, lbl_body, lbl_exit]); // OpBranchConditional

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_body]); // OpLabel (body)
    let p_in = b.alloc_id();
    let elem = b.alloc_id();
    let p_p0 = b.alloc_id();
    let val_p0 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_buf_f32, p_in, var_in, c_u32_0, idx]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_f32, elem, p_in]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_pc_f32, p_p0, var_pc, c_u32_1]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_f32, val_p0, p_p0]);

    // Lower every NOEMA f32 DAG node straight into SPIR-V SSA instructions!
    let mut vals: Vec<u32> = Vec::with_capacity(g.nodes.len());
    for op in &g.nodes {
        let id = match op {
            Op::Arg(0) => elem,
            Op::Arg(1) => val_p0,
            Op::FConst(bits) => fconst_ids[bits],
            Op::FNeg(a) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 127, &[ty_f32, r, vals[*a as usize]]);
                r
            }
            Op::FAbs(a) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 12, &[ty_f32, r, glsl_ext, 4, vals[*a as usize]]);
                r
            }
            Op::FSqrt(a) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 12, &[ty_f32, r, glsl_ext, 31, vals[*a as usize]]);
                r
            }
            Op::FAdd(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 129, &[ty_f32, r, vals[*x as usize], vals[*y as usize]]);
                r
            }
            Op::FSub(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 131, &[ty_f32, r, vals[*x as usize], vals[*y as usize]]);
                r
            }
            Op::FMul(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 133, &[ty_f32, r, vals[*x as usize], vals[*y as usize]]);
                r
            }
            Op::FDiv(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 136, &[ty_f32, r, vals[*x as usize], vals[*y as usize]]);
                r
            }
            Op::FMin(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 12, &[ty_f32, r, glsl_ext, 37, vals[*x as usize], vals[*y as usize]]);
                r
            }
            Op::FMax(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 12, &[ty_f32, r, glsl_ext, 40, vals[*x as usize], vals[*y as usize]]);
                r
            }
            Op::FFma(x, y, z) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(
                    &mut b.code,
                    12,
                    &[ty_f32, r, glsl_ext, 50, vals[*x as usize], vals[*y as usize], vals[*z as usize]],
                );
                r
            }
            other => return Err(format!("unsupported op {other:?} in SPIR-V ArrayMapF32")),
        };
        vals.push(id);
    }

    let out_val = vals[g.outputs[0] as usize];
    let p_out = b.alloc_id();
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_buf_f32, p_out, var_out, c_u32_0, idx]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_out, out_val]); // OpStore
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_exit]); // OpBranch

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_exit]); // OpLabel (exit)
    SpvBuilder::push_inst(&mut b.code, 253, &[]); // OpReturn
    SpvBuilder::push_inst(&mut b.code, 56, &[]); // OpFunctionEnd

    Ok(b.finish())
}

pub fn spirv_words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}
