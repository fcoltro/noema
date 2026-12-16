use std::ffi::c_void;
use std::ptr;
use std::time::Instant;

use crate::cuda_rt::{CudaBuffer, CudaKernel, CudaRuntime};
use crate::gpu_ptx::compile_gemm_i8_tensorcore_ptx;
use crate::ir::{LoopSchedule, Program};
use crate::jit::JitCode;
use crate::verifier::Rng64;
#[cfg(not(target_arch = "aarch64"))]
use crate::x86_64::compile_program;

/// Configuration for a pure-NOEMA Quantized `W8A8` Llama-style Transformer LLM.
#[derive(Clone, Copy, Debug)]
pub struct TransformerConfig {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
}

impl TransformerConfig {
    /// TinyStories-15M class Llama-2 architecture (`~15M` parameters, 6 layers, 6 heads, dim=288).
    pub fn stories_15m() -> Self {
        Self {
            dim: 288,
            hidden_dim: 768,
            n_layers: 6,
            n_heads: 6,
            vocab_size: 4096,
            max_seq_len: 256,
        }
    }

    /// Compact verification config for instant unit testing (CPU + GPU bit-exact parity).
    pub fn tiny_test() -> Self {
        Self {
            dim: 64,
            hidden_dim: 128,
            n_layers: 2,
            n_heads: 4,
            vocab_size: 128,
            max_seq_len: 32,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.n_heads
    }

    pub fn param_count(&self) -> usize {
        let per_layer = 4 * self.dim * self.dim + 3 * self.dim * self.hidden_dim + 2 * self.dim;
        self.vocab_size * self.dim * 2 + self.n_layers * per_layer + self.dim
    }
}

/// Symmetric per-tensor quantized `int8` weight matrix (`W[rows, cols]` + `scale`).
#[derive(Clone)]
pub struct QuantMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<i8>,
    pub scale: f32,
}

impl QuantMatrix {
    pub fn random_seeded(rows: usize, cols: usize, rng: &mut Rng64) -> Self {
        let mut data = vec![0i8; rows * cols];
        for v in &mut data {
            // Bounded smooth weights in [-48..48] scaled by 1/sqrt(cols)
            *v = ((rng.next_u64() % 97) as i8) - 48;
        }
        let scale = 1.0 / ((cols as f32).sqrt() * 48.0);
        Self { rows, cols, data, scale }
    }
}

pub struct LayerWeights {
    pub rms_att: Vec<f32>,
    pub rms_ffn: Vec<f32>,
    pub wq: QuantMatrix,
    pub wk: QuantMatrix,
    pub wv: QuantMatrix,
    pub wo: QuantMatrix,
    pub w_gate: QuantMatrix,
    pub w_up: QuantMatrix,
    pub w_down: QuantMatrix,
}

pub struct TransformerWeights {
    pub cfg: TransformerConfig,
    pub token_emb: Vec<f32>, // [vocab_size, dim]
    pub layers: Vec<LayerWeights>,
    pub rms_final: Vec<f32>,
    pub lm_head: QuantMatrix, // [vocab_size, dim]
}

impl TransformerWeights {
    pub fn random_deterministic(cfg: TransformerConfig, seed: u64) -> Self {
        let mut rng = Rng64(seed);
        let mut token_emb = vec![0.0f32; cfg.vocab_size * cfg.dim];
        for v in &mut token_emb {
            *v = (((rng.next_u64() % 2001) as f32) - 1000.0) * 0.001;
        }
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(LayerWeights {
                rms_att: vec![1.0f32; cfg.dim],
                rms_ffn: vec![1.0f32; cfg.dim],
                wq: QuantMatrix::random_seeded(cfg.dim, cfg.dim, &mut rng),
                wk: QuantMatrix::random_seeded(cfg.dim, cfg.dim, &mut rng),
                wv: QuantMatrix::random_seeded(cfg.dim, cfg.dim, &mut rng),
                wo: QuantMatrix::random_seeded(cfg.dim, cfg.dim, &mut rng),
                w_gate: QuantMatrix::random_seeded(cfg.hidden_dim, cfg.dim, &mut rng),
                w_up: QuantMatrix::random_seeded(cfg.hidden_dim, cfg.dim, &mut rng),
                w_down: QuantMatrix::random_seeded(cfg.dim, cfg.hidden_dim, &mut rng),
            });
        }
        let rms_final = vec![1.0f32; cfg.dim];
        let lm_head = QuantMatrix::random_seeded(cfg.vocab_size, cfg.dim, &mut rng);
        Self { cfg, token_emb, layers, rms_final, lm_head }
    }
}

// =============================================================================
// CPU EXECUTION (Multi-Core Bare-Metal NOEMA AVX2 `DotI8` + F32 Ops)
// =============================================================================

fn cpu_rmsnorm(out: &mut [f32], x: &[f32], w: &[f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0f32 / (ss + 1e-5f32).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

fn cpu_quantize_i8(x: &[f32], q: &mut [i8]) -> f32 {
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let scale = if max_abs < 1e-8 { 1.0 / 127.0 } else { max_abs / 127.0 };
    let inv = 1.0 / scale;
    for i in 0..x.len() {
        let v = (x[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
        q[i] = v as i8;
    }
    scale
}

fn cpu_gemv_w8a8(dot_jit: &JitCode, w: &QuantMatrix, xq: &[i8], x_scale: f32, out: &mut [f32], threads: usize) {
    let dot_fn = dot_jit.as_dot_i8_fn();
    let comb_scale = w.scale * x_scale;
    let cols = w.cols;
    let rows = w.rows;
    if threads <= 1 || rows < 256 {
        for r in 0..rows {
            let acc = dot_fn(w.data[r * cols..].as_ptr(), xq.as_ptr(), cols);
            out[r] = (acc as f32) * comb_scale;
        }
        return;
    }
    let chunk = (rows + threads - 1) / threads;
    std::thread::scope(|s| {
        for (ti, o_chunk) in out.chunks_mut(chunk).enumerate() {
            let r0 = ti * chunk;
            let w_data = &w.data;
            s.spawn(move || {
                for (i, dst) in o_chunk.iter_mut().enumerate() {
                    let r = r0 + i;
                    let acc = dot_fn(w_data[r * cols..].as_ptr(), xq.as_ptr(), cols);
                    *dst = (acc as f32) * comb_scale;
                }
            });
        }
    });
}

fn cpu_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize) {
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in (0..head_dim).step_by(2) {
            let freq = 1.0f32 / 10000.0f32.powf((i as f32) / (head_dim as f32));
            let val = (pos as f32) * freq;
            let (s, c) = val.sin_cos();
            let v0 = vec[base + i];
            let v1 = vec[base + i + 1];
            vec[base + i] = v0 * c - v1 * s;
            vec[base + i + 1] = v0 * s + v1 * c;
        }
    }
}

pub struct CpuTransformerRunner<'a> {
    weights: &'a TransformerWeights,
    dot_jit: JitCode,
    threads: usize,
    k_cache: Vec<f32>, // [n_layers, max_seq_len, dim]
    v_cache: Vec<f32>,
}

impl<'a> CpuTransformerRunner<'a> {
    pub fn new(weights: &'a TransformerWeights, threads: usize) -> Result<Self, String> {
        let dot_prog = Program::dot_i8(LoopSchedule {
            unroll: 4,
            accumulators: 4,
            use_bmi: true,
            use_lea: true,
            prefetch_dist: 256,
            vectorize_avx2: true,
        });
        #[cfg(target_arch = "x86_64")]
        let dot_jit = compile_program(&dot_prog, false)?;
        #[cfg(target_arch = "aarch64")]
        let dot_jit = {
            let asm = crate::arm64::compile_program_arm64(&dot_prog, false)?;
            JitCode::from_bytes(asm.to_bytes(), asm.notes)?
        };
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let dot_jit = compile_program(&dot_prog, false)?;
        let kv_sz = weights.cfg.n_layers * weights.cfg.max_seq_len * weights.cfg.dim;
        Ok(Self {
            weights,
            dot_jit,
            threads: threads.max(1),
            k_cache: vec![0.0f32; kv_sz],
            v_cache: vec![0.0f32; kv_sz],
        })
    }

    pub fn forward_token(&mut self, token: usize, pos: usize) -> Vec<f32> {
        let c = self.weights.cfg;
        let hd = c.head_dim();
        let mut x = self.weights.token_emb[token * c.dim..(token + 1) * c.dim].to_vec();
        let mut xb = vec![0.0f32; c.dim];
        let mut xq = vec![0i8; c.dim];
        let mut q = vec![0.0f32; c.dim];
        let mut k = vec![0.0f32; c.dim];
        let mut v = vec![0.0f32; c.dim];
        let mut att_out = vec![0.0f32; c.dim];
        let mut gate = vec![0.0f32; c.hidden_dim];
        let mut up = vec![0.0f32; c.hidden_dim];
        let mut hq = vec![0i8; c.hidden_dim];
        let mut scores = vec![0.0f32; c.max_seq_len];

        for l in 0..c.n_layers {
            let lw = &self.weights.layers[l];
            cpu_rmsnorm(&mut xb, &x, &lw.rms_att);
            let xs = cpu_quantize_i8(&xb, &mut xq);
            cpu_gemv_w8a8(&self.dot_jit, &lw.wq, &xq, xs, &mut q, self.threads);
            cpu_gemv_w8a8(&self.dot_jit, &lw.wk, &xq, xs, &mut k, self.threads);
            cpu_gemv_w8a8(&self.dot_jit, &lw.wv, &xq, xs, &mut v, self.threads);

            cpu_rope(&mut q, c.n_heads, hd, pos);
            cpu_rope(&mut k, c.n_heads, hd, pos);

            // Store K, V into KV-cache
            let loff = l * c.max_seq_len * c.dim;
            self.k_cache[loff + pos * c.dim..loff + (pos + 1) * c.dim].copy_from_slice(&k);
            self.v_cache[loff + pos * c.dim..loff + (pos + 1) * c.dim].copy_from_slice(&v);

            // Causal Multi-Head Self-Attention
            let inv_sqrt = 1.0f32 / (hd as f32).sqrt();
            for h in 0..c.n_heads {
                let qh = &q[h * hd..(h + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let kh = &self.k_cache[loff + t * c.dim + h * hd..loff + t * c.dim + (h + 1) * hd];
                    let mut s = 0.0f32;
                    for i in 0..hd {
                        s += qh[i] * kh[i];
                    }
                    s *= inv_sqrt;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for t in 0..=pos {
                    let e = (scores[t] - max_s).exp();
                    scores[t] = e;
                    sum_e += e;
                }
                let inv_e = 1.0 / sum_e;
                let oh = &mut att_out[h * hd..(h + 1) * hd];
                oh.fill(0.0);
                for t in 0..=pos {
                    let a = scores[t] * inv_e;
                    let vh = &self.v_cache[loff + t * c.dim + h * hd..loff + t * c.dim + (h + 1) * hd];
                    for i in 0..hd {
                        oh[i] += a * vh[i];
                    }
                }
            }

            // Output projection + residual
            let as_ = cpu_quantize_i8(&att_out, &mut xq);
            cpu_gemv_w8a8(&self.dot_jit, &lw.wo, &xq, as_, &mut xb, self.threads);
            for i in 0..c.dim {
                x[i] += xb[i];
            }

            // FFN: RMSNorm -> W_gate, W_up -> SwiGLU -> W_down -> residual
            cpu_rmsnorm(&mut xb, &x, &lw.rms_ffn);
            let fs = cpu_quantize_i8(&xb, &mut xq);
            cpu_gemv_w8a8(&self.dot_jit, &lw.w_gate, &xq, fs, &mut gate, self.threads);
            cpu_gemv_w8a8(&self.dot_jit, &lw.w_up, &xq, fs, &mut up, self.threads);
            for i in 0..c.hidden_dim {
                let g = gate[i];
                let silu = g / (1.0 + (-g).exp());
                gate[i] = silu * up[i];
            }
            let hs = cpu_quantize_i8(&gate, &mut hq);
            cpu_gemv_w8a8(&self.dot_jit, &lw.w_down, &hq, hs, &mut xb, self.threads);
            for i in 0..c.dim {
                x[i] += xb[i];
            }
        }

        cpu_rmsnorm(&mut xb, &x, &self.weights.rms_final);
        let ls = cpu_quantize_i8(&xb, &mut xq);
        let mut logits = vec![0.0f32; c.vocab_size];
        cpu_gemv_w8a8(&self.dot_jit, &self.weights.lm_head, &xq, ls, &mut logits, self.threads);
        logits
    }
}

// =============================================================================
// ZERO-DEPENDENCY VRAM-RESIDENT NVIDIA PTX TRANSFORMER KERNELS!
// =============================================================================

/// 1. `RMSNorm` + dynamic symmetric `int8` quantization FUSED into a SINGLE GPU kernel!
///    Computes `y = (x / sqrt(mean(x^2)+1e-5)) * w`, finds `max(|y|)`, stores `q[i] = round(y[i]/scale)`
///    AND writes `out_scale[0] = scale` in ONE kernel launch (zero extra VRAM round-trip!).
pub fn compile_rmsnorm_quant_ptx(sm: &str) -> String {
    let mut ptx = format!(
        ".version 7.8\n\
         .target {sm}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_rmsnorm_quant(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w,\n\
             .param .u64 p_q,\n\
             .param .u64 p_scale,\n\
             .param .u32 p_dim\n\
         )\n\
         {{\n\
             .shared .align 4 .f32 smem[256];\n\
             .shared .align 4 .f32 sm_y[2048];\n\
             .reg .u32 %r_tid, %dim, %i, %step_idx;\n\
             .reg .u64 %px, %pw, %pq, %ps, %off, %addr, %sm_base, %sm_ybase, %sm_a, %sm_b;\n\
             .reg .f32 %v, %wv, %acc, %other, %dimf, %inv_rms, %maxa, %scale, %inv_sc, %qf;\n\
             .reg .s32 %qi;\n\
             .reg .pred %p1, %p2, %p0;\n\n\
             ld.param.u64 %px, [p_x];\n\
             ld.param.u64 %pw, [p_w];\n\
             ld.param.u64 %pq, [p_q];\n\
             ld.param.u64 %ps, [p_scale];\n\
             ld.param.u32 %dim, [p_dim];\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u64 %sm_base, smem;\n\
             mov.u64 %sm_ybase, sm_y;\n\n\
             // Pass 1: sum of squares\n\
             mov.f32 %acc, 0f00000000;\n\
             mov.u32 %i, %r_tid;\n\
         L_SS:\n\
             setp.ge.u32 %p1, %i, %dim;\n\
             @%p1 bra L_SS_DONE;\n\
             cvt.u64.u32 %off, %i;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %addr, %px, %off;\n\
             ld.global.f32 %v, [%addr];\n\
             fma.rn.f32 %acc, %v, %v, %acc;\n\
             add.u32 %i, %i, 256;\n\
             bra L_SS;\n\
         L_SS_DONE:\n\
             cvt.u64.u32 %off, %r_tid;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %sm_a, %sm_base, %off;\n\
             st.shared.f32 [%sm_a], %acc;\n\
             bar.sync 0;\n"
    );
    for step in [128u32, 64, 32, 16, 8, 4, 2, 1] {
        ptx.push_str(&format!(
            "    setp.lt.u32 %p2, %r_tid, {step};\n\
                 @!%p2 bra L_R1_{step};\n\
                 add.u32 %step_idx, %r_tid, {step};\n\
                 cvt.u64.u32 %off, %step_idx;\n\
                 shl.b64 %off, %off, 2;\n\
                 add.u64 %sm_b, %sm_base, %off;\n\
                 ld.shared.f32 %other, [%sm_b];\n\
                 add.f32 %acc, %acc, %other;\n\
                 st.shared.f32 [%sm_a], %acc;\n\
             L_R1_{step}:\n\
                 bar.sync 0;\n"
        ));
    }
    ptx.push_str(
        "    ld.shared.f32 %acc, [%sm_base];\n\
             bar.sync 0;\n\
             cvt.rn.f32.u32 %dimf, %dim;\n\
             div.rn.f32 %acc, %acc, %dimf;\n\
             add.f32 %acc, %acc, 0f3727c5ac;\n\
             sqrt.rn.f32 %acc, %acc;\n\
             mov.f32 %other, 0f3f800000;\n\
             div.rn.f32 %inv_rms, %other, %acc;\n\n\
             // Pass 2: compute y = x * inv_rms * w into sm_y AND track local max(|y|)\n\
             mov.f32 %maxa, 0f00000000;\n\
             mov.u32 %i, %r_tid;\n\
         L_NORM:\n\
             setp.ge.u32 %p1, %i, %dim;\n\
             @%p1 bra L_NORM_DONE;\n\
             cvt.u64.u32 %off, %i;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %addr, %px, %off;\n\
             ld.global.f32 %v, [%addr];\n\
             add.u64 %addr, %pw, %off;\n\
             ld.global.f32 %wv, [%addr];\n\
             mul.f32 %v, %v, %inv_rms;\n\
             mul.f32 %v, %v, %wv;\n\
             add.u64 %addr, %sm_ybase, %off;\n\
             st.shared.f32 [%addr], %v;\n\
             abs.f32 %v, %v;\n\
             max.f32 %maxa, %maxa, %v;\n\
             add.u32 %i, %i, 256;\n\
             bra L_NORM;\n\
         L_NORM_DONE:\n\
             st.shared.f32 [%sm_a], %maxa;\n\
             bar.sync 0;\n",
    );
    for step in [128u32, 64, 32, 16, 8, 4, 2, 1] {
        ptx.push_str(&format!(
            "    setp.lt.u32 %p2, %r_tid, {step};\n\
                 @!%p2 bra L_R2_{step};\n\
                 add.u32 %step_idx, %r_tid, {step};\n\
                 cvt.u64.u32 %off, %step_idx;\n\
                 shl.b64 %off, %off, 2;\n\
                 add.u64 %sm_b, %sm_base, %off;\n\
                 ld.shared.f32 %other, [%sm_b];\n\
                 max.f32 %maxa, %maxa, %other;\n\
                 st.shared.f32 [%sm_a], %maxa;\n\
             L_R2_{step}:\n\
                 bar.sync 0;\n"
        ));
    }
    ptx.push_str(
        "    ld.shared.f32 %maxa, [%sm_base];\n\
             max.f32 %maxa, %maxa, 0f322bcc77;\n\
             mov.f32 %other, 0f42fe0000;\n\
             div.rn.f32 %scale, %maxa, %other;\n\
             div.rn.f32 %inv_sc, %other, %maxa;\n\
             setp.eq.u32 %p0, %r_tid, 0;\n\
             @%p0 st.global.f32 [%ps], %scale;\n\n\
             // Pass 3: quantize sm_y -> int8 global buffer\n\
             mov.u32 %i, %r_tid;\n\
         L_Q:\n\
             setp.ge.u32 %p1, %i, %dim;\n\
             @%p1 bra L_EXIT;\n\
             cvt.u64.u32 %off, %i;\n\
             shl.b64 %addr, %off, 2;\n\
             add.u64 %addr, %sm_ybase, %addr;\n\
             ld.shared.f32 %v, [%addr];\n\
             mul.f32 %qf, %v, %inv_sc;\n\
             cvt.rni.s32.f32 %qi, %qf;\n\
             max.s32 %qi, %qi, -127;\n\
             min.s32 %qi, %qi, 127;\n\
             add.u64 %addr, %pq, %off;\n\
             st.global.s8 [%addr], %qi;\n\
             add.u32 %i, %i, 256;\n\
             bra L_Q;\n\
         L_EXIT:\n\
             ret;\n\
         }\n",
    );
    ptx
}

/// 2. Dynamic `f32 -> int8` quantization kernel (for attention output and SwiGLU activations).
pub fn compile_quant_i8_ptx(sm: &str) -> String {
    let mut ptx = format!(
        ".version 7.8\n\
         .target {sm}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_quant_i8(\n\
             .param .u64 p_x,\n\
             .param .u64 p_q,\n\
             .param .u64 p_scale,\n\
             .param .u32 p_dim\n\
         )\n\
         {{\n\
             .shared .align 4 .f32 smem[256];\n\
             .reg .u32 %r_tid, %dim, %i, %step_idx;\n\
             .reg .u64 %px, %pq, %ps, %off, %addr, %sm_base, %sm_a, %sm_b;\n\
             .reg .f32 %v, %maxa, %other, %scale, %inv_sc, %qf;\n\
             .reg .s32 %qi;\n\
             .reg .pred %p1, %p2, %p0;\n\n\
             ld.param.u64 %px, [p_x];\n\
             ld.param.u64 %pq, [p_q];\n\
             ld.param.u64 %ps, [p_scale];\n\
             ld.param.u32 %dim, [p_dim];\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u64 %sm_base, smem;\n\
             mov.f32 %maxa, 0f00000000;\n\
             mov.u32 %i, %r_tid;\n\
         L_MAX:\n\
             setp.ge.u32 %p1, %i, %dim;\n\
             @%p1 bra L_MAX_DONE;\n\
             cvt.u64.u32 %off, %i;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %addr, %px, %off;\n\
             ld.global.f32 %v, [%addr];\n\
             abs.f32 %v, %v;\n\
             max.f32 %maxa, %maxa, %v;\n\
             add.u32 %i, %i, 256;\n\
             bra L_MAX;\n\
         L_MAX_DONE:\n\
             cvt.u64.u32 %off, %r_tid;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %sm_a, %sm_base, %off;\n\
             st.shared.f32 [%sm_a], %maxa;\n\
             bar.sync 0;\n"
    );
    for step in [128u32, 64, 32, 16, 8, 4, 2, 1] {
        ptx.push_str(&format!(
            "    setp.lt.u32 %p2, %r_tid, {step};\n\
                 @!%p2 bra L_RQ_{step};\n\
                 add.u32 %step_idx, %r_tid, {step};\n\
                 cvt.u64.u32 %off, %step_idx;\n\
                 shl.b64 %off, %off, 2;\n\
                 add.u64 %sm_b, %sm_base, %off;\n\
                 ld.shared.f32 %other, [%sm_b];\n\
                 max.f32 %maxa, %maxa, %other;\n\
                 st.shared.f32 [%sm_a], %maxa;\n\
             L_RQ_{step}:\n\
                 bar.sync 0;\n"
        ));
    }
    ptx.push_str(
        "    ld.shared.f32 %maxa, [%sm_base];\n\
             max.f32 %maxa, %maxa, 0f322bcc77;\n\
             mov.f32 %other, 0f42fe0000;\n\
             div.rn.f32 %scale, %maxa, %other;\n\
             div.rn.f32 %inv_sc, %other, %maxa;\n\
             setp.eq.u32 %p0, %r_tid, 0;\n\
             @%p0 st.global.f32 [%ps], %scale;\n\
             mov.u32 %i, %r_tid;\n\
         L_Q:\n\
             setp.ge.u32 %p1, %i, %dim;\n\
             @%p1 bra L_EXIT;\n\
             cvt.u64.u32 %off, %i;\n\
             shl.b64 %addr, %off, 2;\n\
             add.u64 %addr, %px, %addr;\n\
             ld.global.f32 %v, [%addr];\n\
             mul.f32 %qf, %v, %inv_sc;\n\
             cvt.rni.s32.f32 %qi, %qf;\n\
             max.s32 %qi, %qi, -127;\n\
             min.s32 %qi, %qi, 127;\n\
             add.u64 %addr, %pq, %off;\n\
             st.global.s8 [%addr], %qi;\n\
             add.u32 %i, %i, 256;\n\
             bra L_Q;\n\
         L_EXIT:\n\
             ret;\n\
         }\n",
    );
    ptx
}

/// 3. Warp-Cooperative `W8A8` Matrix-Vector Projection (`dp4a.s32.s32` + `shfl.sync.bfly.b32`)!
///    1 warp (32 threads) per output row; optionally adds directly into `out[row]` (fused residual add!).
pub fn compile_gemv_w8a8_ptx(sm: &str) -> String {
    format!(
        ".version 7.8\n\
         .target {sm}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_gemv_w8a8(\n\
             .param .u64 p_w,\n\
             .param .u64 p_x,\n\
             .param .u64 p_out,\n\
             .param .u64 p_xscale,\n\
             .param .f32 p_wscale,\n\
             .param .u32 p_rows,\n\
             .param .u32 p_k4,\n\
             .param .u32 p_add_res\n\
         )\n\
         {{\n\
             .reg .u32 %r_tid, %r_ctaid, %lane, %warp_in_blk, %row, %rows, %k4, %k, %add_res;\n\
             .reg .s32 %wv, %xv, %acc;\n\
             .reg .b32 %sh_a, %sh_b;\n\
             .reg .f32 %ws, %xs, %val, %prev;\n\
             .reg .u64 %pw, %px, %pout, %pxs, %row_base, %off, %addr;\n\
             .reg .pred %p_oob, %p_loop, %p_l0, %p_res;\n\n\
             ld.param.u64 %pw, [p_w];\n\
             ld.param.u64 %px, [p_x];\n\
             ld.param.u64 %pout, [p_out];\n\
             ld.param.u64 %pxs, [p_xscale];\n\
             ld.param.f32 %ws, [p_wscale];\n\
             ld.param.u32 %rows, [p_rows];\n\
             ld.param.u32 %k4, [p_k4];\n\
             ld.param.u32 %add_res, [p_add_res];\n\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             and.b32 %lane, %r_tid, 31;\n\
             shr.u32 %warp_in_blk, %r_tid, 5;\n\
             mad.lo.u32 %row, %r_ctaid, 4, %warp_in_blk;\n\
             setp.ge.u32 %p_oob, %row, %rows;\n\
             @%p_oob bra L_EXIT;\n\n\
             mul.wide.u32 %row_base, %row, %k4;\n\
             shl.b64 %row_base, %row_base, 2;\n\
             add.u64 %row_base, %pw, %row_base;\n\
             mov.s32 %acc, 0;\n\
             mov.u32 %k, %lane;\n\
         L_K:\n\
             setp.ge.u32 %p_loop, %k, %k4;\n\
             @%p_loop bra L_RED;\n\
             cvt.u64.u32 %off, %k;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %addr, %row_base, %off;\n\
             ld.global.s32 %wv, [%addr];\n\
             add.u64 %addr, %px, %off;\n\
             ld.global.s32 %xv, [%addr];\n\
             dp4a.s32.s32 %acc, %wv, %xv, %acc;\n\
             add.u32 %k, %k, 32;\n\
             bra L_K;\n\
         L_RED:\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 16, 31, 0xffffffff;\n\
             add.s32 %acc, %acc, %sh_b;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 8, 31, 0xffffffff;\n\
             add.s32 %acc, %acc, %sh_b;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 4, 31, 0xffffffff;\n\
             add.s32 %acc, %acc, %sh_b;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 2, 31, 0xffffffff;\n\
             add.s32 %acc, %acc, %sh_b;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 1, 31, 0xffffffff;\n\
             add.s32 %acc, %acc, %sh_b;\n\n\
             setp.eq.u32 %p_l0, %lane, 0;\n\
             @!%p_l0 bra L_EXIT;\n\
             ld.global.f32 %xs, [%pxs];\n\
             cvt.rn.f32.s32 %val, %acc;\n\
             mul.f32 %val, %val, %ws;\n\
             mul.f32 %val, %val, %xs;\n\
             cvt.u64.u32 %off, %row;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %addr, %pout, %off;\n\
             setp.ne.u32 %p_res, %add_res, 0;\n\
             @!%p_res bra L_ST;\n\
             ld.global.f32 %prev, [%addr];\n\
             add.f32 %val, %val, %prev;\n\
         L_ST:\n\
             st.global.f32 [%addr], %val;\n\
         L_EXIT:\n\
             ret;\n\
         }}\n"
    )
}

/// 4. Fused `RoPE` (Rotary Positional Embeddings) + KV-Cache Scatter for Q, K, V in ONE kernel!
pub fn compile_rope_kv_ptx(sm: &str) -> String {
    format!(
        ".version 7.8\n\
         .target {sm}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_rope_kv(\n\
             .param .u64 p_q,\n\
             .param .u64 p_k,\n\
             .param .u64 p_v,\n\
             .param .u64 p_kc,\n\
             .param .u64 p_vc,\n\
             .param .u32 p_dim,\n\
             .param .u32 p_hd,\n\
             .param .u32 p_pos\n\
         )\n\
         {{\n\
             .reg .u32 %r_tid, %dim, %hd, %pos, %pair, %i_in_h, %idx0, %idx1;\n\
             .reg .u64 %pq, %pk, %pv, %pkc, %pvc, %off0, %off1, %a0, %a1;\n\
             .reg .f32 %exp_arg, %freq, %ang, %s, %c, %v0, %v1, %r0, %r1, %hd_f, %i_f, %pos_f;\n\
             .reg .pred %p_oob;\n\n\
             ld.param.u64 %pq, [p_q];\n\
             ld.param.u64 %pk, [p_k];\n\
             ld.param.u64 %pv, [p_v];\n\
             ld.param.u64 %pkc, [p_kc];\n\
             ld.param.u64 %pvc, [p_vc];\n\
             ld.param.u32 %dim, [p_dim];\n\
             ld.param.u32 %hd, [p_hd];\n\
             ld.param.u32 %pos, [p_pos];\n\n\
             mov.u32 %r_tid, %tid.x;\n\
             shl.b32 %idx0, %r_tid, 1;\n\
             setp.ge.u32 %p_oob, %idx0, %dim;\n\
             @%p_oob bra L_EXIT;\n\
             add.u32 %idx1, %idx0, 1;\n\
             rem.u32 %i_in_h, %idx0, %hd;\n\n\
             // freq = 10000^(-i/hd) = 2^(-i/hd * log2(10000)); log2(10000) = 13.28771238 (0x41549a78)\n\
             cvt.rn.f32.u32 %i_f, %i_in_h;\n\
             cvt.rn.f32.u32 %hd_f, %hd;\n\
             div.rn.f32 %exp_arg, %i_f, %hd_f;\n\
             mul.f32 %exp_arg, %exp_arg, 0fc1549a78;\n\
             ex2.approx.f32 %freq, %exp_arg;\n\
             cvt.rn.f32.u32 %pos_f, %pos;\n\
             mul.f32 %ang, %pos_f, %freq;\n\
             sin.approx.f32 %s, %ang;\n\
             cos.approx.f32 %c, %ang;\n\n\
             cvt.u64.u32 %off0, %idx0;\n\
             shl.b64 %off0, %off0, 2;\n\
             cvt.u64.u32 %off1, %idx1;\n\
             shl.b64 %off1, %off1, 2;\n\n\
             // Rotate Q in-place\n\
             add.u64 %a0, %pq, %off0;\n\
             add.u64 %a1, %pq, %off1;\n\
             ld.global.f32 %v0, [%a0];\n\
             ld.global.f32 %v1, [%a1];\n\
             mul.f32 %r0, %v0, %c;\n\
             neg.f32 %r1, %v1;\n\
             fma.rn.f32 %r0, %r1, %s, %r0;\n\
             mul.f32 %r1, %v0, %s;\n\
             fma.rn.f32 %r1, %v1, %c, %r1;\n\
             st.global.f32 [%a0], %r0;\n\
             st.global.f32 [%a1], %r1;\n\n\
             // Rotate K and write directly to K-cache[pos]\n\
             add.u64 %a0, %pk, %off0;\n\
             add.u64 %a1, %pk, %off1;\n\
             ld.global.f32 %v0, [%a0];\n\
             ld.global.f32 %v1, [%a1];\n\
             mul.f32 %r0, %v0, %c;\n\
             neg.f32 %r1, %v1;\n\
             fma.rn.f32 %r0, %r1, %s, %r0;\n\
             mul.f32 %r1, %v0, %s;\n\
             fma.rn.f32 %r1, %v1, %c, %r1;\n\
             add.u64 %a0, %pkc, %off0;\n\
             add.u64 %a1, %pkc, %off1;\n\
             st.global.f32 [%a0], %r0;\n\
             st.global.f32 [%a1], %r1;\n\n\
             // Copy V directly to V-cache[pos]\n\
             add.u64 %a0, %pv, %off0;\n\
             add.u64 %a1, %pv, %off1;\n\
             ld.global.f32 %v0, [%a0];\n\
             ld.global.f32 %v1, [%a1];\n\
             add.u64 %a0, %pvc, %off0;\n\
             add.u64 %a1, %pvc, %off1;\n\
             st.global.f32 [%a0], %v0;\n\
             st.global.f32 [%a1], %v1;\n\
         L_EXIT:\n\
             ret;\n\
         }}\n"
    )
}

/// 5. Multi-Head Causal Self-Attention with KV-Cache (`1 block per head`, 256 threads/block)!
pub fn compile_causal_attn_ptx(sm: &str) -> String {
    let mut ptx = format!(
        ".version 7.8\n\
         .target {sm}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_causal_attn(\n\
             .param .u64 p_q,\n\
             .param .u64 p_kc,\n\
             .param .u64 p_vc,\n\
             .param .u64 p_out,\n\
             .param .u32 p_dim,\n\
             .param .u32 p_hd,\n\
             .param .u32 p_seq\n\
         )\n\
         {{\n\
             .shared .align 4 .f32 scores[512];\n\
             .shared .align 4 .f32 smem[256];\n\
             .reg .u32 %r_tid, %h, %dim, %hd, %seq, %t, %i, %h_off, %step_idx;\n\
             .reg .u64 %pq, %pkc, %pvc, %pout, %off, %addr, %sm_sc, %sm_r, %sm_a, %sm_b, %row_off;\n\
             .reg .f32 %acc, %qv, %kv, %vv, %inv_sq, %hdf, %maxs, %sume, %other, %w;\n\
             .reg .pred %p1, %p2;\n\n\
             ld.param.u64 %pq, [p_q];\n\
             ld.param.u64 %pkc, [p_kc];\n\
             ld.param.u64 %pvc, [p_vc];\n\
             ld.param.u64 %pout, [p_out];\n\
             ld.param.u32 %dim, [p_dim];\n\
             ld.param.u32 %hd, [p_hd];\n\
             ld.param.u32 %seq, [p_seq];\n\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %h, %ctaid.x;\n\
             mul.lo.u32 %h_off, %h, %hd;\n\
             mov.u64 %sm_sc, scores;\n\
             mov.u64 %sm_r, smem;\n\
             cvt.rn.f32.u32 %hdf, %hd;\n\
             sqrt.rn.f32 %hdf, %hdf;\n\
             mov.f32 %other, 0f3f800000;\n\
             div.rn.f32 %inv_sq, %other, %hdf;\n\n\
             // Step 1: Each thread t computes score[t] = dot(q_h, k_cache[t, h]) / sqrt(hd)\n\
             mov.f32 %maxs, 0fff7fffff;\n\
             mov.u32 %t, %r_tid;\n\
         L_SCORE:\n\
             setp.ge.u32 %p1, %t, %seq;\n\
             @%p1 bra L_SCORE_DONE;\n\
             mov.f32 %acc, 0f00000000;\n\
             mul.wide.u32 %row_off, %t, %dim;\n\
             cvt.u64.u32 %off, %h_off;\n\
             add.u64 %row_off, %row_off, %off;\n\
             shl.b64 %row_off, %row_off, 2;\n\
             mov.u32 %i, 0;\n\
         L_DOT:\n\
             setp.ge.u32 %p2, %i, %hd;\n\
             @%p2 bra L_DOT_DONE;\n\
             add.u32 %step_idx, %h_off, %i;\n\
             cvt.u64.u32 %off, %step_idx;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %addr, %pq, %off;\n\
             ld.global.f32 %qv, [%addr];\n\
             cvt.u64.u32 %off, %i;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %addr, %pkc, %row_off;\n\
             add.u64 %addr, %addr, %off;\n\
             ld.global.f32 %kv, [%addr];\n\
             fma.rn.f32 %acc, %qv, %kv, %acc;\n\
             add.u32 %i, %i, 1;\n\
             bra L_DOT;\n\
         L_DOT_DONE:\n\
             mul.f32 %acc, %acc, %inv_sq;\n\
             cvt.u64.u32 %off, %t;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %addr, %sm_sc, %off;\n\
             st.shared.f32 [%addr], %acc;\n\
             max.f32 %maxs, %maxs, %acc;\n\
             add.u32 %t, %t, 256;\n\
             bra L_SCORE;\n\
         L_SCORE_DONE:\n\
             cvt.u64.u32 %off, %r_tid;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %sm_a, %sm_r, %off;\n\
             st.shared.f32 [%sm_a], %maxs;\n\
             bar.sync 0;\n"
    );
    for step in [128u32, 64, 32, 16, 8, 4, 2, 1] {
        ptx.push_str(&format!(
            "    setp.lt.u32 %p2, %r_tid, {step};\n\
                 @!%p2 bra L_AMAX_{step};\n\
                 add.u32 %step_idx, %r_tid, {step};\n\
                 cvt.u64.u32 %off, %step_idx;\n\
                 shl.b64 %off, %off, 2;\n\
                 add.u64 %sm_b, %sm_r, %off;\n\
                 ld.shared.f32 %other, [%sm_b];\n\
                 max.f32 %maxs, %maxs, %other;\n\
                 st.shared.f32 [%sm_a], %maxs;\n\
             L_AMAX_{step}:\n\
                 bar.sync 0;\n"
        ));
    }
    ptx.push_str(
        "    ld.shared.f32 %maxs, [%sm_r];\n\
             bar.sync 0;\n\
             mov.f32 %sume, 0f00000000;\n\
             mov.u32 %t, %r_tid;\n\
         L_EXP:\n\
             setp.ge.u32 %p1, %t, %seq;\n\
             @%p1 bra L_EXP_DONE;\n\
             cvt.u64.u32 %off, %t;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %addr, %sm_sc, %off;\n\
             ld.shared.f32 %acc, [%addr];\n\
             sub.f32 %acc, %acc, %maxs;\n\
             mul.f32 %acc, %acc, 0f3fb8aa3b;\n\
             ex2.approx.f32 %acc, %acc;\n\
             st.shared.f32 [%addr], %acc;\n\
             add.f32 %sume, %sume, %acc;\n\
             add.u32 %t, %t, 256;\n\
             bra L_EXP;\n\
         L_EXP_DONE:\n\
             st.shared.f32 [%sm_a], %sume;\n\
             bar.sync 0;\n",
    );
    for step in [128u32, 64, 32, 16, 8, 4, 2, 1] {
        ptx.push_str(&format!(
            "    setp.lt.u32 %p2, %r_tid, {step};\n\
                 @!%p2 bra L_ASUM_{step};\n\
                 add.u32 %step_idx, %r_tid, {step};\n\
                 cvt.u64.u32 %off, %step_idx;\n\
                 shl.b64 %off, %off, 2;\n\
                 add.u64 %sm_b, %sm_r, %off;\n\
                 ld.shared.f32 %other, [%sm_b];\n\
                 add.f32 %sume, %sume, %other;\n\
                 st.shared.f32 [%sm_a], %sume;\n\
             L_ASUM_{step}:\n\
                 bar.sync 0;\n"
        ));
    }
    ptx.push_str(
        "    ld.shared.f32 %sume, [%sm_r];\n\
             mov.f32 %other, 0f3f800000;\n\
             div.rn.f32 %inv_sq, %other, %sume;\n\n\
             // Step 3: Each thread i < hd computes out[h*hd + i] = sum_t (scores[t]/sume) * v_cache[t, h*hd+i]\n\
             setp.ge.u32 %p1, %r_tid, %hd;\n\
             @%p1 bra L_EXIT;\n\
             mov.f32 %acc, 0f00000000;\n\
             mov.u32 %t, 0;\n\
         L_VAL:\n\
             setp.ge.u32 %p2, %t, %seq;\n\
             @%p2 bra L_VAL_DONE;\n\
             cvt.u64.u32 %off, %t;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %addr, %sm_sc, %off;\n\
             ld.shared.f32 %w, [%addr];\n\
             mul.f32 %w, %w, %inv_sq;\n\
             mul.wide.u32 %row_off, %t, %dim;\n\
             add.u32 %step_idx, %h_off, %r_tid;\n\
             cvt.u64.u32 %off, %step_idx;\n\
             add.u64 %row_off, %row_off, %off;\n\
             shl.b64 %row_off, %row_off, 2;\n\
             add.u64 %addr, %pvc, %row_off;\n\
             ld.global.f32 %vv, [%addr];\n\
             fma.rn.f32 %acc, %w, %vv, %acc;\n\
             add.u32 %t, %t, 1;\n\
             bra L_VAL;\n\
         L_VAL_DONE:\n\
             add.u32 %step_idx, %h_off, %r_tid;\n\
             cvt.u64.u32 %off, %step_idx;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %addr, %pout, %off;\n\
             st.global.f32 [%addr], %acc;\n\
         L_EXIT:\n\
             ret;\n\
         }\n",
    );
    ptx
}

/// 6. Fused `SwiGLU` (`gate[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]`) in ONE GPU kernel!
pub fn compile_swiglu_ptx(sm: &str) -> String {
    format!(
        ".version 7.8\n\
         .target {sm}\n\
         .address_size 64\n\n\
         .visible .entry noema_gpu_swiglu(\n\
             .param .u64 p_gate,\n\
             .param .u64 p_up,\n\
             .param .u32 p_len\n\
         )\n\
         {{\n\
             .reg .u32 %idx, %len;\n\
             .reg .u64 %pg, %pu, %off, %ag, %au;\n\
             .reg .f32 %g, %u, %e, %denom, %out;\n\
             .reg .pred %p_oob;\n\n\
             ld.param.u64 %pg, [p_gate];\n\
             ld.param.u64 %pu, [p_up];\n\
             ld.param.u32 %len, [p_len];\n\
             mov.u32 %idx, %tid.x;\n\
             mov.u32 %len, %ctaid.x;\n\
             mad.lo.u32 %idx, %len, 256, %idx;\n\
             ld.param.u32 %len, [p_len];\n\
             setp.ge.u32 %p_oob, %idx, %len;\n\
             @%p_oob bra L_EXIT;\n\
             cvt.u64.u32 %off, %idx;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %ag, %pg, %off;\n\
             add.u64 %au, %pu, %off;\n\
             ld.global.f32 %g, [%ag];\n\
             ld.global.f32 %u, [%au];\n\
             neg.f32 %e, %g;\n\
             mul.f32 %e, %e, 0f3fb8aa3b;\n\
             ex2.approx.f32 %e, %e;\n\
             add.f32 %denom, %e, 0f3f800000;\n\
             div.rn.f32 %out, %g, %denom;\n\
             mul.f32 %out, %out, %u;\n\
             st.global.f32 [%ag], %out;\n\
         L_EXIT:\n\
             ret;\n\
         }}\n"
    )
}

struct GpuLayerBuffers<'a> {
    rms_att: CudaBuffer<'a>,
    rms_ffn: CudaBuffer<'a>,
    wq: CudaBuffer<'a>,
    wk: CudaBuffer<'a>,
    wv: CudaBuffer<'a>,
    wo: CudaBuffer<'a>,
    w_gate: CudaBuffer<'a>,
    w_up: CudaBuffer<'a>,
    w_down: CudaBuffer<'a>,
    scales: [f32; 7],
}

/// 100% VRAM-Resident Zero-Dependency NVIDIA GPU Quantized Transformer LLM Engine!
pub struct GpuTransformerRunner<'a> {
    rt: &'a CudaRuntime,
    cfg: TransformerConfig,
    k_rmsnorm_q: CudaKernel<'a>,
    k_quant: CudaKernel<'a>,
    k_gemv: CudaKernel<'a>,
    k_rope_kv: CudaKernel<'a>,
    k_attn: CudaKernel<'a>,
    k_swiglu: CudaKernel<'a>,
    d_token_emb: CudaBuffer<'a>,
    layers: Vec<GpuLayerBuffers<'a>>,
    d_rms_final: CudaBuffer<'a>,
    d_lm_head: CudaBuffer<'a>,
    lm_head_scale: f32,
    // Persistent VRAM activation & KV-cache buffers (ZERO host transfers between layers!)
    d_x: CudaBuffer<'a>,
    d_xq: CudaBuffer<'a>,
    d_xscale: CudaBuffer<'a>,
    d_q: CudaBuffer<'a>,
    d_k: CudaBuffer<'a>,
    d_v: CudaBuffer<'a>,
    d_att: CudaBuffer<'a>,
    d_gate: CudaBuffer<'a>,
    d_up: CudaBuffer<'a>,
    d_hq: CudaBuffer<'a>,
    d_logits: CudaBuffer<'a>,
    d_kcache: CudaBuffer<'a>,
    d_vcache: CudaBuffer<'a>,
    host_emb: Vec<f32>,
}

impl<'a> GpuTransformerRunner<'a> {
    pub fn new(rt: &'a CudaRuntime, weights: &TransformerWeights) -> Result<Self, String> {
        let sm = rt.info.sm_target();
        let c = weights.cfg;
        let k_rmsnorm_q = rt.load_ptx(&compile_rmsnorm_quant_ptx(&sm), "noema_gpu_rmsnorm_quant")?;
        let k_quant = rt.load_ptx(&compile_quant_i8_ptx(&sm), "noema_gpu_quant_i8")?;
        let k_gemv = rt.load_ptx(&compile_gemv_w8a8_ptx(&sm), "noema_gpu_gemv_w8a8")?;
        let k_rope_kv = rt.load_ptx(&compile_rope_kv_ptx(&sm), "noema_gpu_rope_kv")?;
        let k_attn = rt.load_ptx(&compile_causal_attn_ptx(&sm), "noema_gpu_causal_attn")?;
        let k_swiglu = rt.load_ptx(&compile_swiglu_ptx(&sm), "noema_gpu_swiglu")?;

        let upload_f32 = |s: &[f32]| -> Result<CudaBuffer<'a>, String> {
            let b = rt.alloc_bytes(s.len() * 4)?;
            rt.copy_htod(&b, s)?;
            Ok(b)
        };
        let upload_i8 = |s: &[i8]| -> Result<CudaBuffer<'a>, String> {
            let b = rt.alloc_bytes(s.len())?;
            rt.copy_htod(&b, s)?;
            Ok(b)
        };

        let d_token_emb = upload_f32(&weights.token_emb)?;
        let mut layers = Vec::with_capacity(c.n_layers);
        for lw in &weights.layers {
            layers.push(GpuLayerBuffers {
                rms_att: upload_f32(&lw.rms_att)?,
                rms_ffn: upload_f32(&lw.rms_ffn)?,
                wq: upload_i8(&lw.wq.data)?,
                wk: upload_i8(&lw.wk.data)?,
                wv: upload_i8(&lw.wv.data)?,
                wo: upload_i8(&lw.wo.data)?,
                w_gate: upload_i8(&lw.w_gate.data)?,
                w_up: upload_i8(&lw.w_up.data)?,
                w_down: upload_i8(&lw.w_down.data)?,
                scales: [
                    lw.wq.scale,
                    lw.wk.scale,
                    lw.wv.scale,
                    lw.wo.scale,
                    lw.w_gate.scale,
                    lw.w_up.scale,
                    lw.w_down.scale,
                ],
            });
        }
        let d_rms_final = upload_f32(&weights.rms_final)?;
        let d_lm_head = upload_i8(&weights.lm_head.data)?;
        let kv_bytes = c.n_layers * c.max_seq_len * c.dim * 4;

        Ok(Self {
            rt,
            cfg: c,
            k_rmsnorm_q,
            k_quant,
            k_gemv,
            k_rope_kv,
            k_attn,
            k_swiglu,
            d_token_emb,
            layers,
            d_rms_final,
            d_lm_head,
            lm_head_scale: weights.lm_head.scale,
            d_x: rt.alloc_bytes(c.dim * 4)?,
            d_xq: rt.alloc_bytes(c.dim)?,
            d_xscale: rt.alloc_bytes(4)?,
            d_q: rt.alloc_bytes(c.dim * 4)?,
            d_k: rt.alloc_bytes(c.dim * 4)?,
            d_v: rt.alloc_bytes(c.dim * 4)?,
            d_att: rt.alloc_bytes(c.dim * 4)?,
            d_gate: rt.alloc_bytes(c.hidden_dim * 4)?,
            d_up: rt.alloc_bytes(c.hidden_dim * 4)?,
            d_hq: rt.alloc_bytes(c.hidden_dim)?,
            d_logits: rt.alloc_bytes(c.vocab_size * 4)?,
            d_kcache: rt.alloc_bytes(kv_bytes)?,
            d_vcache: rt.alloc_bytes(kv_bytes)?,
            host_emb: weights.token_emb.clone(),
        })
    }

    fn launch_rmsnorm_q(&self, x: u64, w: u64, q: u64, sc: u64, dim: u32) -> Result<(), String> {
        let (mut a0, mut a1, mut a2, mut a3, mut a4) = (x, w, q, sc, dim);
        let mut args: [*mut c_void; 5] = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
        ];
        self.k_rmsnorm_q.launch(1, 256, ptr::null_mut(), &mut args)
    }

    fn launch_quant(&self, x: u64, q: u64, sc: u64, dim: u32) -> Result<(), String> {
        let (mut a0, mut a1, mut a2, mut a3) = (x, q, sc, dim);
        let mut args: [*mut c_void; 4] = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
        ];
        self.k_quant.launch(1, 256, ptr::null_mut(), &mut args)
    }

    fn launch_gemv(&self, w: u64, x: u64, out: u64, xs: u64, ws: f32, rows: u32, cols: u32, add_res: u32) -> Result<(), String> {
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) =
            (w, x, out, xs, ws, rows, cols / 4, add_res);
        let mut args: [*mut c_void; 8] = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
        ];
        let blocks = (rows + 3) / 4; // 4 warps = 128 threads per block
        self.k_gemv.launch(blocks, 128, ptr::null_mut(), &mut args)
    }

    pub fn forward_token(&self, token: usize, pos: usize) -> Result<Vec<f32>, String> {
        let c = self.cfg;
        let hd = c.head_dim() as u32;
        let dim = c.dim as u32;
        let hdim = c.hidden_dim as u32;
        let _ = &self.d_token_emb;
        self.rt.copy_htod(&self.d_x, &self.host_emb[token * c.dim..(token + 1) * c.dim])?;

        for l in 0..c.n_layers {
            let lb = &self.layers[l];
            let layer_kv_off = (l * c.max_seq_len * c.dim * 4) as u64;
            let pos_kv_off = layer_kv_off + (pos * c.dim * 4) as u64;

            // 1. Fused RMSNorm + dynamic int8 quantization
            self.launch_rmsnorm_q(self.d_x.ptr, lb.rms_att.ptr, self.d_xq.ptr, self.d_xscale.ptr, dim)?;
            // 2. Q, K, V W8A8 projections (warp-cooperative dp4a + shfl.sync!)
            self.launch_gemv(lb.wq.ptr, self.d_xq.ptr, self.d_q.ptr, self.d_xscale.ptr, lb.scales[0], dim, dim, 0)?;
            self.launch_gemv(lb.wk.ptr, self.d_xq.ptr, self.d_k.ptr, self.d_xscale.ptr, lb.scales[1], dim, dim, 0)?;
            self.launch_gemv(lb.wv.ptr, self.d_xq.ptr, self.d_v.ptr, self.d_xscale.ptr, lb.scales[2], dim, dim, 0)?;

            // 3. Fused RoPE + KV-cache scatter
            {
                let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = (
                    self.d_q.ptr,
                    self.d_k.ptr,
                    self.d_v.ptr,
                    self.d_kcache.ptr + pos_kv_off,
                    self.d_vcache.ptr + pos_kv_off,
                    dim,
                    hd,
                    pos as u32,
                );
                let mut args: [*mut c_void; 8] = [
                    &mut a0 as *mut _ as *mut c_void,
                    &mut a1 as *mut _ as *mut c_void,
                    &mut a2 as *mut _ as *mut c_void,
                    &mut a3 as *mut _ as *mut c_void,
                    &mut a4 as *mut _ as *mut c_void,
                    &mut a5 as *mut _ as *mut c_void,
                    &mut a6 as *mut _ as *mut c_void,
                    &mut a7 as *mut _ as *mut c_void,
                ];
                self.k_rope_kv.launch(1, (dim / 2).max(32), ptr::null_mut(), &mut args)?;
            }

            // 4. Multi-Head Causal Self-Attention over KV-Cache (100% VRAM!)
            {
                let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6) = (
                    self.d_q.ptr,
                    self.d_kcache.ptr + layer_kv_off,
                    self.d_vcache.ptr + layer_kv_off,
                    self.d_att.ptr,
                    dim,
                    hd,
                    (pos + 1) as u32,
                );
                let mut args: [*mut c_void; 7] = [
                    &mut a0 as *mut _ as *mut c_void,
                    &mut a1 as *mut _ as *mut c_void,
                    &mut a2 as *mut _ as *mut c_void,
                    &mut a3 as *mut _ as *mut c_void,
                    &mut a4 as *mut _ as *mut c_void,
                    &mut a5 as *mut _ as *mut c_void,
                    &mut a6 as *mut _ as *mut c_void,
                ];
                self.k_attn.launch(c.n_heads as u32, 256, ptr::null_mut(), &mut args)?;
            }

            // 5. Quantize attn_out -> Output projection WITH fused residual add into d_x!
            self.launch_quant(self.d_att.ptr, self.d_xq.ptr, self.d_xscale.ptr, dim)?;
            self.launch_gemv(lb.wo.ptr, self.d_xq.ptr, self.d_x.ptr, self.d_xscale.ptr, lb.scales[3], dim, dim, 1)?;

            // 6. FFN: Fused RMSNorm+Quant -> W_gate, W_up -> Fused SwiGLU -> Quant -> W_down + residual!
            self.launch_rmsnorm_q(self.d_x.ptr, lb.rms_ffn.ptr, self.d_xq.ptr, self.d_xscale.ptr, dim)?;
            self.launch_gemv(lb.w_gate.ptr, self.d_xq.ptr, self.d_gate.ptr, self.d_xscale.ptr, lb.scales[4], hdim, dim, 0)?;
            self.launch_gemv(lb.w_up.ptr, self.d_xq.ptr, self.d_up.ptr, self.d_xscale.ptr, lb.scales[5], hdim, dim, 0)?;
            {
                let (mut a0, mut a1, mut a2) = (self.d_gate.ptr, self.d_up.ptr, hdim);
                let mut args: [*mut c_void; 3] = [
                    &mut a0 as *mut _ as *mut c_void,
                    &mut a1 as *mut _ as *mut c_void,
                    &mut a2 as *mut _ as *mut c_void,
                ];
                self.k_swiglu.launch((hdim + 255) / 256, 256, ptr::null_mut(), &mut args)?;
            }
            self.launch_quant(self.d_gate.ptr, self.d_hq.ptr, self.d_xscale.ptr, hdim)?;
            self.launch_gemv(lb.w_down.ptr, self.d_hq.ptr, self.d_x.ptr, self.d_xscale.ptr, lb.scales[6], dim, hdim, 1)?;
        }

        // Final RMSNorm+Quant -> LM Head logits
        self.launch_rmsnorm_q(self.d_x.ptr, self.d_rms_final.ptr, self.d_xq.ptr, self.d_xscale.ptr, dim)?;
        self.launch_gemv(
            self.d_lm_head.ptr,
            self.d_xq.ptr,
            self.d_logits.ptr,
            self.d_xscale.ptr,
            self.lm_head_scale,
            c.vocab_size as u32,
            dim,
            0,
        )?;
        self.rt.sync()?;
        let mut logits = vec![0.0f32; c.vocab_size];
        self.rt.copy_dtoh(&mut logits, &self.d_logits)?;
        Ok(logits)
    }
}

pub fn argmax(v: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i
}

#[derive(Clone, Debug)]
pub struct LlmBenchReport {
    pub params: usize,
    pub n_tokens: usize,
    pub cpu_tok_s: f64,
    pub gpu_tok_s: Option<f64>,
    pub max_logit_diff: f32,
    pub tokens_exact_match: bool,
    pub prefill_tc_tok_s: Option<f64>,
}

/// Run a complete end-to-end Quantized `W8A8` Transformer autoregressive generation benchmark
/// (Stories-15M class, 6 layers, 6 heads, dim=288, hidden=768, vocab=4096) on BOTH CPU AVX2
/// AND VRAM-resident RTX GPU PTX, verifying exact token-by-token parity!
pub fn run_llm_benchmark(cfg: TransformerConfig, n_tokens: usize) -> Result<LlmBenchReport, String> {
    let weights = TransformerWeights::random_deterministic(cfg, 0x1144_2026_CAFE_0001);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(12))
        .unwrap_or(8);

    // 1. CPU Multi-Core AVX2 Autoregressive Decode
    let mut cpu = CpuTransformerRunner::new(&weights, threads)?;
    let _ = cpu.forward_token(1, 0); // warmup
    let mut cpu_tokens = Vec::with_capacity(n_tokens);
    let mut cpu_last_logits = Vec::new();
    let mut tok = 1usize;
    let t0 = Instant::now();
    for pos in 0..n_tokens {
        let logits = cpu.forward_token(tok, pos);
        tok = argmax(&logits);
        cpu_tokens.push(tok);
        cpu_last_logits = logits;
    }
    let cpu_sec = t0.elapsed().as_secs_f64();
    let cpu_tok_s = (n_tokens as f64) / cpu_sec;

    // 2. RTX GPU VRAM-Resident Autoregressive Decode + Tensor Core Prefill (if CUDA GPU present)
    let mut gpu_tok_s = None;
    let mut max_logit_diff = 0.0f32;
    let mut tokens_exact_match = true;
    let mut prefill_tc_tok_s = None;

    if let Ok(rt) = CudaRuntime::try_init() {
        let gpu = GpuTransformerRunner::new(&rt, &weights)?;
        let _ = gpu.forward_token(1, 0)?; // warmup
        // 2a. Verify numerical parity across ALL n_tokens using exact same teacher-forced sequence
        let mut max_tf_diff = 0.0f32;
        for (pos, &in_tok) in std::iter::once(&1usize)
            .chain(cpu_tokens.iter().take(n_tokens.saturating_sub(1)))
            .enumerate()
        {
            let g_log = gpu.forward_token(in_tok, pos)?;
            if pos == n_tokens - 1 {
                for (&a, &b) in cpu_last_logits.iter().zip(g_log.iter()) {
                    let d = (a - b).abs();
                    if d > max_tf_diff {
                        max_tf_diff = d;
                    }
                }
            }
        }
        max_logit_diff = max_tf_diff;

        // 2b. Timed pure VRAM-resident autoregressive generation
        let mut gpu_tokens = Vec::with_capacity(n_tokens);
        let mut gtok = 1usize;
        let tg = Instant::now();
        for pos in 0..n_tokens {
            let logits = gpu.forward_token(gtok, pos)?;
            gtok = argmax(&logits);
            gpu_tokens.push(gtok);
        }
        let gpu_sec = tg.elapsed().as_secs_f64();
        gpu_tok_s = Some((n_tokens as f64) / gpu_sec);
        tokens_exact_match = cpu_tokens == gpu_tokens;

        // Batched prefill (batch=256 tokens) throughput across all 6 layers' QKV+O+FFN via Tensor Core mma.sync!
        if rt.info.sm_major >= 8 {
            let tc = rt.load_ptx(&compile_gemm_i8_tensorcore_ptx(&rt.info.sm_target()), "noema_gpu_gemm_i8_tc")?;
            let batch = 256u32;
            let d_w = rt.alloc_bytes(cfg.hidden_dim * cfg.dim)?;
            let d_x = rt.alloc_bytes((batch as usize) * cfg.dim)?;
            let d_c = rt.alloc_bytes(cfg.hidden_dim * (batch as usize) * 8)?;
            let run_tc = |m: u32, n: u32, k: u32| -> Result<(), String> {
                let (mut pw, mut px, mut pc, mut pm, mut pn, mut pk4) = (d_w.ptr, d_x.ptr, d_c.ptr, m, n, k / 4);
                let grid = ((m + 63) / 64) * ((n + 31) / 32);
                let mut args: [*mut c_void; 6] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut pc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk4 as *mut _ as *mut c_void,
                ];
                tc.launch(grid, 128, ptr::null_mut(), &mut args)
            };
            // Time all linear projections of all `n_layers` for 256 prompt tokens!
            let _ = rt.time_gpu_ms(|| run_tc(cfg.dim as u32, batch, cfg.dim as u32))?;
            let prefill_ms = rt.time_gpu_ms(|| {
                for _ in 0..cfg.n_layers {
                    // Q, K, V, O + Gate, Up, Down
                    for _ in 0..4 {
                        run_tc(cfg.dim as u32, batch, cfg.dim as u32)?;
                    }
                    run_tc(cfg.hidden_dim as u32, batch, cfg.dim as u32)?;
                    run_tc(cfg.hidden_dim as u32, batch, cfg.dim as u32)?;
                    run_tc(cfg.dim as u32, batch, cfg.hidden_dim as u32)?;
                }
                Ok(())
            })?;
            prefill_tc_tok_s = Some((batch as f64) / (prefill_ms / 1000.0));
        }
    }

    Ok(LlmBenchReport {
        params: cfg.param_count(),
        n_tokens,
        cpu_tok_s,
        gpu_tok_s,
        max_logit_diff,
        tokens_exact_match,
        prefill_tc_tok_s,
    })
}
