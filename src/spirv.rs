use std::collections::HashMap;

use crate::ir::{CombineOp, Op, Program, ProgramKind};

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

/// Compile ANY NOEMA `ArrayFold` `.nma` 64-bit graph straight into a spec-compliant
/// **Khronos Vulkan SPIR-V 1.0 (`OpCapability Int64`) workgroup shared-memory tree reduction compute shader**!
///
/// Descriptor / PushConstant ABI:
/// - `DescriptorSet 0, Binding 0`: StorageBuffer `{ int64_t in_data[]; }`
/// - `DescriptorSet 0, Binding 1`: StorageBuffer `{ int64_t partial_out[]; }` (1 `i64` per workgroup)
/// - `PushConstant` (24 bytes): `{ uint32_t len; uint32_t _pad; int64_t p0; int64_t p1; }`
/// - `LocalSize = (256, 1, 1)`
pub fn compile_array_fold_spirv(prog: &Program) -> Result<Vec<u32>, String> {
    prog.validate()?;
    let ProgramKind::ArrayFold { combine, .. } = &prog.kind else {
        return Err("expected ArrayFold program for SPIR-V reduction lowering".into());
    };
    let combine = *combine;
    let g = prog.graph.compact();
    let mut b = SpvBuilder::new();

    let glsl_ext = b.alloc_id();
    let main_fn = b.alloc_id();
    let ty_void = b.alloc_id();
    let ty_bool = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ty_i64 = b.alloc_id();
    let ty_uvec3 = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_rt_i64 = b.alloc_id();
    let ty_buf_struct = b.alloc_id();
    let ty_pc_struct = b.alloc_id();
    let c_u32_256 = b.alloc_id();
    let ty_smem_arr = b.alloc_id();

    let ty_ptr_in_uvec3 = b.alloc_id();
    let ty_ptr_in_u32 = b.alloc_id();
    let ty_ptr_buf_struct = b.alloc_id();
    let ty_ptr_buf_i64 = b.alloc_id();
    let ty_ptr_pc_struct = b.alloc_id();
    let ty_ptr_pc_u32 = b.alloc_id();
    let ty_ptr_pc_i64 = b.alloc_id();
    let ty_ptr_wg_arr = b.alloc_id();
    let ty_ptr_wg_i64 = b.alloc_id();
    let ty_ptr_fn_i64 = b.alloc_id();

    let var_gid = b.alloc_id();
    let var_lid = b.alloc_id();
    let var_wgid = b.alloc_id();
    let var_in = b.alloc_id();
    let var_out = b.alloc_id();
    let var_pc = b.alloc_id();
    let var_smem = b.alloc_id();

    let c_u32_0 = b.alloc_id();
    let c_u32_1 = b.alloc_id();
    let c_u32_2 = b.alloc_id();
    let c_u32_3 = b.alloc_id();
    let c_scope_wg = b.alloc_id();
    let c_sem_wg = b.alloc_id();
    let c_i64_0 = b.alloc_id();
    let c_i64_1 = b.alloc_id();
    let c_i64_63 = b.alloc_id();
    let c_i64_64 = b.alloc_id();
    let c_i64_ident = b.alloc_id();

    // 1. Capabilities, ExtInstImport, MemoryModel, EntryPoint, ExecutionMode
    SpvBuilder::push_inst(&mut b.header_body, 17, &[1]); // OpCapability Shader
    SpvBuilder::push_inst(&mut b.header_body, 17, &[11]); // OpCapability Int64
    {
        let mut ops = vec![glsl_ext];
        SpvBuilder::push_str_words(&mut ops, "GLSL.std.450");
        SpvBuilder::push_inst(&mut b.header_body, 11, &ops);
    }
    SpvBuilder::push_inst(&mut b.header_body, 14, &[0, 1]); // Logical GLSL450
    {
        let mut ops = vec![5, main_fn];
        SpvBuilder::push_str_words(&mut ops, "main");
        ops.push(var_gid);
        ops.push(var_lid);
        ops.push(var_wgid);
        SpvBuilder::push_inst(&mut b.header_body, 15, &ops);
    }
    SpvBuilder::push_inst(&mut b.header_body, 16, &[main_fn, 17, 256, 1, 1]);

    // 2. Decorations
    SpvBuilder::push_inst(&mut b.decorations, 71, &[var_gid, 11, 28]); // BuiltIn GlobalInvocationId
    SpvBuilder::push_inst(&mut b.decorations, 71, &[var_lid, 11, 27]); // BuiltIn LocalInvocationId
    SpvBuilder::push_inst(&mut b.decorations, 71, &[var_wgid, 11, 26]); // BuiltIn WorkgroupId
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_rt_i64, 6, 8]); // ArrayStride 8
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_buf_struct, 3]); // BufferBlock
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_buf_struct, 0, 35, 0]); // Member 0 Offset 0
    SpvBuilder::push_inst(&mut b.decorations, 71, &[var_in, 34, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[var_in, 33, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[var_out, 34, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[var_out, 33, 1]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_pc_struct, 2]); // Block
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc_struct, 0, 35, 0]); // len: u32 @ 0
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc_struct, 1, 35, 4]); // pad: u32 @ 4
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc_struct, 2, 35, 8]); // p0: i64 @ 8
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc_struct, 3, 35, 16]); // p1: i64 @ 16

    // 3. Types & Constants
    SpvBuilder::push_inst(&mut b.types_consts, 19, &[ty_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 20, &[ty_bool]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[ty_u32, 32, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[ty_i64, 64, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 23, &[ty_uvec3, ty_u32, 3]);
    SpvBuilder::push_inst(&mut b.types_consts, 33, &[ty_fn, ty_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_u32_256, 256]);
    SpvBuilder::push_inst(&mut b.types_consts, 28, &[ty_smem_arr, ty_i64, c_u32_256]); // i64[256]
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[ty_rt_i64, ty_i64]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[ty_buf_struct, ty_rt_i64]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[ty_pc_struct, ty_u32, ty_u32, ty_i64, ty_i64]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_in_uvec3, 1, ty_uvec3]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_in_u32, 1, ty_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_buf_struct, 2, ty_buf_struct]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_buf_i64, 2, ty_i64]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_pc_struct, 9, ty_pc_struct]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_pc_u32, 9, ty_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_pc_i64, 9, ty_i64]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_wg_arr, 4, ty_smem_arr]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_wg_i64, 4, ty_i64]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_fn_i64, 7, ty_i64]);

    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_u32_0, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_u32_1, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_u32_2, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_u32_3, 3]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_scope_wg, 2]); // Scope::Workgroup
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_sem_wg, 0x108]); // AcquireRelease | WorkgroupMemory

    let emit_i64_const = |buf: &mut Vec<u32>, cid: u32, v: i64| {
        let u = v as u64;
        SpvBuilder::push_inst(buf, 43, &[ty_i64, cid, u as u32, (u >> 32) as u32]);
    };
    emit_i64_const(&mut b.types_consts, c_i64_0, 0);
    emit_i64_const(&mut b.types_consts, c_i64_1, 1);
    emit_i64_const(&mut b.types_consts, c_i64_63, 63);
    emit_i64_const(&mut b.types_consts, c_i64_64, 64);
    emit_i64_const(&mut b.types_consts, c_i64_ident, combine.identity());

    let mut stride_consts = [0u32; 8];
    for (idx, &st) in [128u32, 64, 32, 16, 8, 4, 2, 1].iter().enumerate() {
        let cid = b.alloc_id();
        SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, cid, st]);
        stride_consts[idx] = cid;
    }

    let mut iconst_ids = HashMap::<i64, u32>::new();
    for op in &g.nodes {
        if let Op::Const(v) = *op {
            iconst_ids.entry(v).or_insert_with(|| {
                let cid = b.alloc_id();
                emit_i64_const(&mut b.types_consts, cid, v);
                cid
            });
        }
    }

    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_in_uvec3, var_gid, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_in_uvec3, var_lid, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_in_uvec3, var_wgid, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_buf_struct, var_in, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_buf_struct, var_out, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_pc_struct, var_pc, 9]);
    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_wg_arr, var_smem, 4]);

    // 4. Function `main()`
    let lbl_entry = b.alloc_id();
    let lbl_body = b.alloc_id();
    let lbl_after_eval = b.alloc_id();
    let var_val = b.alloc_id();

    SpvBuilder::push_inst(&mut b.code, 54, &[ty_void, main_fn, 0, ty_fn]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_entry]);
    SpvBuilder::push_inst(&mut b.code, 59, &[ty_ptr_fn_i64, var_val, 7]); // Function var for thread value

    // Load gid, lid, wgid, len, p0, p1
    let p_gid_x = b.alloc_id();
    let gid = b.alloc_id();
    let p_lid_x = b.alloc_id();
    let lid = b.alloc_id();
    let p_wgid_x = b.alloc_id();
    let wgid = b.alloc_id();
    let p_len = b.alloc_id();
    let len = b.alloc_id();
    let in_bounds = b.alloc_id();
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_in_u32, p_gid_x, var_gid, c_u32_0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_u32, gid, p_gid_x]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_in_u32, p_lid_x, var_lid, c_u32_0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_u32, lid, p_lid_x]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_in_u32, p_wgid_x, var_wgid, c_u32_0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_u32, wgid, p_wgid_x]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_pc_u32, p_len, var_pc, c_u32_0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_u32, len, p_len]);

    // Default value = combine.identity()
    SpvBuilder::push_inst(&mut b.code, 62, &[var_val, c_i64_ident]);
    SpvBuilder::push_inst(&mut b.code, 176, &[ty_bool, in_bounds, gid, len]); // gid < len
    SpvBuilder::push_inst(&mut b.code, 247, &[lbl_after_eval, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[in_bounds, lbl_body, lbl_after_eval]);

    // Evaluate element DAG when gid < len
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_body]);
    let p_in = b.alloc_id();
    let elem = b.alloc_id();
    let p_p0 = b.alloc_id();
    let val_p0 = b.alloc_id();
    let p_p1 = b.alloc_id();
    let val_p1 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_buf_i64, p_in, var_in, c_u32_0, gid]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_i64, elem, p_in]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_pc_i64, p_p0, var_pc, c_u32_2]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_i64, val_p0, p_p0]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_pc_i64, p_p1, var_pc, c_u32_3]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_i64, val_p1, p_p1]);

    let mut vals: Vec<u32> = Vec::with_capacity(g.nodes.len());
    for op in &g.nodes {
        let id = match *op {
            Op::Arg(0) => elem,
            Op::Arg(1) => val_p0,
            Op::Arg(2) => val_p1,
            Op::Const(v) => iconst_ids[&v],
            Op::Neg(a) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 126, &[ty_i64, r, vals[a as usize]]);
                r
            }
            Op::Not(a) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 200, &[ty_i64, r, vals[a as usize]]);
                r
            }
            Op::Abs(a) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 12, &[ty_i64, r, glsl_ext, 5, vals[a as usize]]);
                r
            }
            Op::PopCnt(a) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 205, &[ty_i64, r, vals[a as usize]]);
                r
            }
            Op::Blsr(a) => {
                let sub = b.alloc_id();
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 130, &[ty_i64, sub, vals[a as usize], c_i64_1]);
                SpvBuilder::push_inst(&mut b.code, 199, &[ty_i64, r, vals[a as usize], sub]);
                r
            }
            Op::Blsi(a) => {
                let neg = b.alloc_id();
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 126, &[ty_i64, neg, vals[a as usize]]);
                SpvBuilder::push_inst(&mut b.code, 199, &[ty_i64, r, vals[a as usize], neg]);
                r
            }
            Op::Blsmsk(a) => {
                let sub = b.alloc_id();
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 130, &[ty_i64, sub, vals[a as usize], c_i64_1]);
                SpvBuilder::push_inst(&mut b.code, 198, &[ty_i64, r, vals[a as usize], sub]);
                r
            }
            Op::Add(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 128, &[ty_i64, r, vals[x as usize], vals[y as usize]]);
                r
            }
            Op::Sub(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 130, &[ty_i64, r, vals[x as usize], vals[y as usize]]);
                r
            }
            Op::Mul(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 132, &[ty_i64, r, vals[x as usize], vals[y as usize]]);
                r
            }
            Op::And(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 199, &[ty_i64, r, vals[x as usize], vals[y as usize]]);
                r
            }
            Op::AndNot(x, y) => {
                let nx = b.alloc_id();
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 200, &[ty_i64, nx, vals[x as usize]]);
                SpvBuilder::push_inst(&mut b.code, 199, &[ty_i64, r, nx, vals[y as usize]]);
                r
            }
            Op::Or(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 197, &[ty_i64, r, vals[x as usize], vals[y as usize]]);
                r
            }
            Op::Xor(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 198, &[ty_i64, r, vals[x as usize], vals[y as usize]]);
                r
            }
            Op::Shl(x, y) => {
                let sh = b.alloc_id();
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 199, &[ty_i64, sh, vals[y as usize], c_i64_63]);
                SpvBuilder::push_inst(&mut b.code, 196, &[ty_i64, r, vals[x as usize], sh]);
                r
            }
            Op::ShrU(x, y) => {
                let sh = b.alloc_id();
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 199, &[ty_i64, sh, vals[y as usize], c_i64_63]);
                SpvBuilder::push_inst(&mut b.code, 194, &[ty_i64, r, vals[x as usize], sh]);
                r
            }
            Op::ShrS(x, y) => {
                let sh = b.alloc_id();
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 199, &[ty_i64, sh, vals[y as usize], c_i64_63]);
                SpvBuilder::push_inst(&mut b.code, 195, &[ty_i64, r, vals[x as usize], sh]);
                r
            }
            Op::Rol(x, y) => {
                let sh = b.alloc_id();
                let inv = b.alloc_id();
                let inv_m = b.alloc_id();
                let lo = b.alloc_id();
                let hi = b.alloc_id();
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 199, &[ty_i64, sh, vals[y as usize], c_i64_63]);
                SpvBuilder::push_inst(&mut b.code, 130, &[ty_i64, inv, c_i64_64, sh]);
                SpvBuilder::push_inst(&mut b.code, 199, &[ty_i64, inv_m, inv, c_i64_63]);
                SpvBuilder::push_inst(&mut b.code, 196, &[ty_i64, lo, vals[x as usize], sh]);
                SpvBuilder::push_inst(&mut b.code, 194, &[ty_i64, hi, vals[x as usize], inv_m]);
                SpvBuilder::push_inst(&mut b.code, 197, &[ty_i64, r, lo, hi]);
                r
            }
            Op::Eq(x, y) => {
                let p = b.alloc_id();
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 170, &[ty_bool, p, vals[x as usize], vals[y as usize]]);
                SpvBuilder::push_inst(&mut b.code, 169, &[ty_i64, r, p, c_i64_1, c_i64_0]);
                r
            }
            Op::Ne(x, y) => {
                let p = b.alloc_id();
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 171, &[ty_bool, p, vals[x as usize], vals[y as usize]]);
                SpvBuilder::push_inst(&mut b.code, 169, &[ty_i64, r, p, c_i64_1, c_i64_0]);
                r
            }
            Op::LtS(x, y) => {
                let p = b.alloc_id();
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 177, &[ty_bool, p, vals[x as usize], vals[y as usize]]);
                SpvBuilder::push_inst(&mut b.code, 169, &[ty_i64, r, p, c_i64_1, c_i64_0]);
                r
            }
            Op::LeS(x, y) => {
                let p = b.alloc_id();
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 179, &[ty_bool, p, vals[x as usize], vals[y as usize]]);
                SpvBuilder::push_inst(&mut b.code, 169, &[ty_i64, r, p, c_i64_1, c_i64_0]);
                r
            }
            Op::MinS(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 12, &[ty_i64, r, glsl_ext, 39, vals[x as usize], vals[y as usize]]);
                r
            }
            Op::MaxS(x, y) => {
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 12, &[ty_i64, r, glsl_ext, 42, vals[x as usize], vals[y as usize]]);
                r
            }
            Op::Select(c, t, e) => {
                let p = b.alloc_id();
                let r = b.alloc_id();
                SpvBuilder::push_inst(&mut b.code, 171, &[ty_bool, p, vals[c as usize], c_i64_0]);
                SpvBuilder::push_inst(&mut b.code, 169, &[ty_i64, r, p, vals[t as usize], vals[e as usize]]);
                r
            }
            _ => return Err(format!("unsupported op {op:?} in SPIR-V ArrayFold")),
        };
        vals.push(id);
    }

    SpvBuilder::push_inst(&mut b.code, 62, &[var_val, vals[g.outputs[0] as usize]]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_after_eval]);

    // Store thread result into Workgroup shared memory & run 256 -> 1 parallel tree reduction!
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_after_eval]);
    let tval = b.alloc_id();
    let p_sm_self = b.alloc_id();
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_i64, tval, var_val]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_wg_i64, p_sm_self, var_smem, lid]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_sm_self, tval]);
    SpvBuilder::push_inst(&mut b.code, 224, &[c_scope_wg, c_scope_wg, c_sem_wg]); // OpControlBarrier

    for &c_stride in &stride_consts {
        let cmp = b.alloc_id();
        let lbl_red = b.alloc_id();
        let lbl_next = b.alloc_id();
        SpvBuilder::push_inst(&mut b.code, 176, &[ty_bool, cmp, lid, c_stride]); // lid < stride
        SpvBuilder::push_inst(&mut b.code, 247, &[lbl_next, 0]);
        SpvBuilder::push_inst(&mut b.code, 250, &[cmp, lbl_red, lbl_next]);

        SpvBuilder::push_inst(&mut b.code, 248, &[lbl_red]);
        let peer_idx = b.alloc_id();
        let p_sm_peer = b.alloc_id();
        let v_a = b.alloc_id();
        let v_b = b.alloc_id();
        let v_comb = b.alloc_id();
        SpvBuilder::push_inst(&mut b.code, 128, &[ty_u32, peer_idx, lid, c_stride]);
        SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_wg_i64, p_sm_peer, var_smem, peer_idx]);
        SpvBuilder::push_inst(&mut b.code, 61, &[ty_i64, v_a, p_sm_self]);
        SpvBuilder::push_inst(&mut b.code, 61, &[ty_i64, v_b, p_sm_peer]);
        match combine {
            CombineOp::Add => SpvBuilder::push_inst(&mut b.code, 128, &[ty_i64, v_comb, v_a, v_b]),
            CombineOp::Xor => SpvBuilder::push_inst(&mut b.code, 198, &[ty_i64, v_comb, v_a, v_b]),
            CombineOp::BitOr => SpvBuilder::push_inst(&mut b.code, 197, &[ty_i64, v_comb, v_a, v_b]),
            CombineOp::BitAnd => SpvBuilder::push_inst(&mut b.code, 199, &[ty_i64, v_comb, v_a, v_b]),
            CombineOp::MinS => SpvBuilder::push_inst(&mut b.code, 12, &[ty_i64, v_comb, glsl_ext, 39, v_a, v_b]),
            CombineOp::MaxS => SpvBuilder::push_inst(&mut b.code, 12, &[ty_i64, v_comb, glsl_ext, 42, v_a, v_b]),
        }
        SpvBuilder::push_inst(&mut b.code, 62, &[p_sm_self, v_comb]);
        SpvBuilder::push_inst(&mut b.code, 249, &[lbl_next]);

        SpvBuilder::push_inst(&mut b.code, 248, &[lbl_next]);
        SpvBuilder::push_inst(&mut b.code, 224, &[c_scope_wg, c_scope_wg, c_sem_wg]);
    }

    // Thread 0 writes workgroup partial sum to partial_out[wgid]
    let is_zero = b.alloc_id();
    let lbl_wr = b.alloc_id();
    let lbl_exit = b.alloc_id();
    SpvBuilder::push_inst(&mut b.code, 170, &[ty_bool, is_zero, lid, c_u32_0]);
    SpvBuilder::push_inst(&mut b.code, 247, &[lbl_exit, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[is_zero, lbl_wr, lbl_exit]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_wr]);
    let p_sm0 = b.alloc_id();
    let final_v = b.alloc_id();
    let p_out = b.alloc_id();
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_wg_i64, p_sm0, var_smem, c_u32_0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_i64, final_v, p_sm0]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_buf_i64, p_out, var_out, c_u32_0, wgid]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_out, final_v]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_exit]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_exit]);
    SpvBuilder::push_inst(&mut b.code, 253, &[]);
    SpvBuilder::push_inst(&mut b.code, 56, &[]);
    Ok(b.finish())
}

/// Compile NOEMA packed INT8 matrix multiplication `C[M,N] = W[M,K] * X[N,K]^T` straight into a
/// **100% Universal Khronos Vulkan SPIR-V 1.0 binary compute shader** (zero optional extensions!).
/// Uses `OpBitFieldSExtract` to unpack 4 signed `int8` lanes per 32-bit word across ANY Vulkan GPU.
///
/// Descriptor / PushConstant ABI:
/// - `DescriptorSet 0, Binding 0`: StorageBuffer `{ int32_t W_packed[]; }` (`M * (K/4)` words)
/// - `DescriptorSet 0, Binding 1`: StorageBuffer `{ int32_t X_packed[]; }` (`N * (K/4)` words)
/// - `DescriptorSet 0, Binding 2`: StorageBuffer `{ int32_t C_out[]; }` (`M * N` `i32` sums)
/// - `PushConstant` (12 bytes): `{ uint32_t M; uint32_t N; uint32_t K4; }`
/// - `LocalSize = (16, 16, 1)`
pub fn compile_gemm_i8_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();

    let main_fn = b.alloc_id();
    let ty_void = b.alloc_id();
    let ty_bool = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ty_i32 = b.alloc_id();
    let ty_uvec3 = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_rt_i32 = b.alloc_id();
    let ty_buf_struct = b.alloc_id();
    let ty_pc_struct = b.alloc_id();

    let ty_ptr_in_uvec3 = b.alloc_id();
    let ty_ptr_in_u32 = b.alloc_id();
    let ty_ptr_buf_struct = b.alloc_id();
    let ty_ptr_buf_i32 = b.alloc_id();
    let ty_ptr_pc_struct = b.alloc_id();
    let ty_ptr_pc_u32 = b.alloc_id();
    let ty_ptr_fn_u32 = b.alloc_id();
    let ty_ptr_fn_i32 = b.alloc_id();

    let var_gid = b.alloc_id();
    let var_w = b.alloc_id();
    let var_x = b.alloc_id();
    let var_c = b.alloc_id();
    let var_pc = b.alloc_id();

    let c_u32_0 = b.alloc_id();
    let c_u32_1 = b.alloc_id();
    let c_u32_2 = b.alloc_id();
    let c_u32_8 = b.alloc_id();
    let c_u32_16 = b.alloc_id();
    let c_u32_24 = b.alloc_id();
    let c_i32_0 = b.alloc_id();

    // 1. Header
    SpvBuilder::push_inst(&mut b.header_body, 17, &[1]); // OpCapability Shader
    SpvBuilder::push_inst(&mut b.header_body, 14, &[0, 1]); // Logical GLSL450
    {
        let mut ops = vec![5, main_fn];
        SpvBuilder::push_str_words(&mut ops, "main");
        ops.push(var_gid);
        SpvBuilder::push_inst(&mut b.header_body, 15, &ops);
    }
    SpvBuilder::push_inst(&mut b.header_body, 16, &[main_fn, 17, 16, 16, 1]); // LocalSize 16x16x1

    // 2. Decorations
    SpvBuilder::push_inst(&mut b.decorations, 71, &[var_gid, 11, 28]); // GlobalInvocationId
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_rt_i32, 6, 4]); // ArrayStride 4
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_buf_struct, 3]); // BufferBlock
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_buf_struct, 0, 35, 0]);
    for (var, bind) in [(var_w, 0u32), (var_x, 1), (var_c, 2)] {
        SpvBuilder::push_inst(&mut b.decorations, 71, &[var, 34, 0]);
        SpvBuilder::push_inst(&mut b.decorations, 71, &[var, 33, bind]);
    }
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_pc_struct, 2]); // Block
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc_struct, 0, 35, 0]); // M
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc_struct, 1, 35, 4]); // N
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc_struct, 2, 35, 8]); // K4

    // 3. Types, Constants & Variables
    SpvBuilder::push_inst(&mut b.types_consts, 19, &[ty_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 20, &[ty_bool]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[ty_u32, 32, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 21, &[ty_i32, 32, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 23, &[ty_uvec3, ty_u32, 3]);
    SpvBuilder::push_inst(&mut b.types_consts, 33, &[ty_fn, ty_void]);
    SpvBuilder::push_inst(&mut b.types_consts, 29, &[ty_rt_i32, ty_i32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[ty_buf_struct, ty_rt_i32]);
    SpvBuilder::push_inst(&mut b.types_consts, 30, &[ty_pc_struct, ty_u32, ty_u32, ty_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_in_uvec3, 1, ty_uvec3]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_in_u32, 1, ty_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_buf_struct, 2, ty_buf_struct]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_buf_i32, 2, ty_i32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_pc_struct, 9, ty_pc_struct]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_pc_u32, 9, ty_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_fn_u32, 7, ty_u32]);
    SpvBuilder::push_inst(&mut b.types_consts, 32, &[ty_ptr_fn_i32, 7, ty_i32]);

    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_u32_0, 0]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_u32_1, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_u32_2, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_u32_8, 8]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_u32_16, 16]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_u32, c_u32_24, 24]);
    SpvBuilder::push_inst(&mut b.types_consts, 43, &[ty_i32, c_i32_0, 0]);

    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_in_uvec3, var_gid, 1]);
    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_buf_struct, var_w, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_buf_struct, var_x, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_buf_struct, var_c, 2]);
    SpvBuilder::push_inst(&mut b.types_consts, 59, &[ty_ptr_pc_struct, var_pc, 9]);

    // 4. Function `main()`
    let lbl_entry = b.alloc_id();
    let lbl_body = b.alloc_id();
    let lbl_loop_hdr = b.alloc_id();
    let lbl_loop_body = b.alloc_id();
    let lbl_loop_cont = b.alloc_id();
    let lbl_loop_end = b.alloc_id();
    let lbl_exit = b.alloc_id();
    let var_k = b.alloc_id();
    let var_acc = b.alloc_id();

    SpvBuilder::push_inst(&mut b.code, 54, &[ty_void, main_fn, 0, ty_fn]);
    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_entry]);
    SpvBuilder::push_inst(&mut b.code, 59, &[ty_ptr_fn_u32, var_k, 7]);
    SpvBuilder::push_inst(&mut b.code, 59, &[ty_ptr_fn_i32, var_acc, 7]);

    let p_col = b.alloc_id();
    let col = b.alloc_id();
    let p_row = b.alloc_id();
    let row = b.alloc_id();
    let p_m = b.alloc_id();
    let m_val = b.alloc_id();
    let p_n = b.alloc_id();
    let n_val = b.alloc_id();
    let p_k4 = b.alloc_id();
    let k4_val = b.alloc_id();
    let c_row = b.alloc_id();
    let c_col = b.alloc_id();
    let c_both = b.alloc_id();

    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_in_u32, p_col, var_gid, c_u32_0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_u32, col, p_col]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_in_u32, p_row, var_gid, c_u32_1]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_u32, row, p_row]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_pc_u32, p_m, var_pc, c_u32_0]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_u32, m_val, p_m]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_pc_u32, p_n, var_pc, c_u32_1]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_u32, n_val, p_n]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_pc_u32, p_k4, var_pc, c_u32_2]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_u32, k4_val, p_k4]);

    SpvBuilder::push_inst(&mut b.code, 176, &[ty_bool, c_row, row, m_val]);
    SpvBuilder::push_inst(&mut b.code, 176, &[ty_bool, c_col, col, n_val]);
    SpvBuilder::push_inst(&mut b.code, 167, &[ty_bool, c_both, c_row, c_col]);
    SpvBuilder::push_inst(&mut b.code, 247, &[lbl_exit, 0]);
    SpvBuilder::push_inst(&mut b.code, 250, &[c_both, lbl_body, lbl_exit]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_body]);
    let row_base = b.alloc_id();
    let col_base = b.alloc_id();
    SpvBuilder::push_inst(&mut b.code, 132, &[ty_u32, row_base, row, k4_val]);
    SpvBuilder::push_inst(&mut b.code, 132, &[ty_u32, col_base, col, k4_val]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_k, c_u32_0]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_acc, c_i32_0]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_loop_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_loop_hdr]);
    let k_cur = b.alloc_id();
    let k_cmp = b.alloc_id();
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_u32, k_cur, var_k]);
    SpvBuilder::push_inst(&mut b.code, 176, &[ty_bool, k_cmp, k_cur, k4_val]);
    SpvBuilder::push_inst(&mut b.code, 246, &[lbl_loop_end, lbl_loop_cont, 0]); // OpLoopMerge
    SpvBuilder::push_inst(&mut b.code, 250, &[k_cmp, lbl_loop_body, lbl_loop_end]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_loop_body]);
    let w_idx = b.alloc_id();
    let x_idx = b.alloc_id();
    let p_we = b.alloc_id();
    let p_xe = b.alloc_id();
    let w_word = b.alloc_id();
    let x_word = b.alloc_id();
    let mut cur_acc = b.alloc_id();
    SpvBuilder::push_inst(&mut b.code, 128, &[ty_u32, w_idx, row_base, k_cur]);
    SpvBuilder::push_inst(&mut b.code, 128, &[ty_u32, x_idx, col_base, k_cur]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_buf_i32, p_we, var_w, c_u32_0, w_idx]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_buf_i32, p_xe, var_x, c_u32_0, x_idx]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_i32, w_word, p_we]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_i32, x_word, p_xe]);
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_i32, cur_acc, var_acc]);

    for c_off in [c_u32_0, c_u32_8, c_u32_16, c_u32_24] {
        let wi = b.alloc_id();
        let xi = b.alloc_id();
        let prod = b.alloc_id();
        let next_acc = b.alloc_id();
        SpvBuilder::push_inst(&mut b.code, 202, &[ty_i32, wi, w_word, c_off, c_u32_8]); // OpBitFieldSExtract
        SpvBuilder::push_inst(&mut b.code, 202, &[ty_i32, xi, x_word, c_off, c_u32_8]);
        SpvBuilder::push_inst(&mut b.code, 132, &[ty_i32, prod, wi, xi]);
        SpvBuilder::push_inst(&mut b.code, 128, &[ty_i32, next_acc, cur_acc, prod]);
        cur_acc = next_acc;
    }
    SpvBuilder::push_inst(&mut b.code, 62, &[var_acc, cur_acc]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_loop_cont]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_loop_cont]);
    let k_next = b.alloc_id();
    SpvBuilder::push_inst(&mut b.code, 128, &[ty_u32, k_next, k_cur, c_u32_1]);
    SpvBuilder::push_inst(&mut b.code, 62, &[var_k, k_next]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_loop_hdr]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_loop_end]);
    let fin_acc = b.alloc_id();
    let rn = b.alloc_id();
    let c_idx = b.alloc_id();
    let p_ce = b.alloc_id();
    SpvBuilder::push_inst(&mut b.code, 61, &[ty_i32, fin_acc, var_acc]);
    SpvBuilder::push_inst(&mut b.code, 132, &[ty_u32, rn, row, n_val]);
    SpvBuilder::push_inst(&mut b.code, 128, &[ty_u32, c_idx, rn, col]);
    SpvBuilder::push_inst(&mut b.code, 65, &[ty_ptr_buf_i32, p_ce, var_c, c_u32_0, c_idx]);
    SpvBuilder::push_inst(&mut b.code, 62, &[p_ce, fin_acc]);
    SpvBuilder::push_inst(&mut b.code, 249, &[lbl_exit]);

    SpvBuilder::push_inst(&mut b.code, 248, &[lbl_exit]);
    SpvBuilder::push_inst(&mut b.code, 253, &[]);
    SpvBuilder::push_inst(&mut b.code, 56, &[]);
    b.finish()
}

pub fn spirv_words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}
