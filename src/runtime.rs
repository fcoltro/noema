use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;

use crate::cache::MerkleCache;
use crate::contract_dsl::{ContractSpec, parse_contract_str};
use crate::cuda_rt::CudaRuntime;
use crate::evolution::{
    evolve_array_kernel, evolve_byte_scan, evolve_dot_i8, synthesize_scalar,
    synthesize_sort_network,
};
use crate::gpu_ptx::{
    compile_array_fold_ptx, compile_array_map_f32_ptx, compile_byte_scan_ptx, compile_dot_i8_ptx,
    compile_gemm_i8_ptx, compile_gemm_i8_tensorcore_ptx,
};
use crate::hetero::{
    run_array_fold_cpu_mt, run_byte_scan_cpu_mt, run_dot_i8_cpu_mt, run_gemm_i8_cpu_mt,
};
use crate::ir::{Hash128, LoopSchedule, Program, ProgramKind};
use crate::jit::JitCode;
use crate::verifier::{Contract, Rng64};
#[cfg(not(target_arch = "aarch64"))]
use crate::x86_64::compile_program;
use crate::x86_64::CpuCaps;

/// Backend automatically selected by NOEMA's heterogeneous runtime router.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendRoute {
    /// Low-latency single-core bare-metal x86-64/AVX2 (best for <64 KB / L1-resident data).
    Cpu1T,
    /// Multi-core bare-metal x86-64/AVX2 across physical worker threads.
    CpuMultiThread { threads: usize },
    /// Dedicated NVIDIA GPU PTX execution (best for high arithmetic intensity or VRAM data).
    GpuCuda,
    /// Simultaneous Hybrid CPU (AVX2) + NVIDIA GPU (CUDA) co-execution over Host RAM!
    HybridCpuGpu { cpu_threads: usize, gpu_pct: usize },
}

impl std::fmt::Display for BackendRoute {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BackendRoute::Cpu1T => write!(f, "CPU-1T (AVX2)"),
            BackendRoute::CpuMultiThread { threads } => write!(f, "CPU-{threads}T (AVX2)"),
            BackendRoute::GpuCuda => write!(f, "NVIDIA GPU (PTX)"),
            BackendRoute::HybridCpuGpu { cpu_threads, gpu_pct } => {
                write!(f, "HYBRID ({cpu_threads}T CPU + {gpu_pct}% GPU)")
            }
        }
    }
}

/// Unified, drop-in NOEMA execution engine.
/// Automatically detects CPU AVX2/BMI caps, multi-core thread count, and optional NVIDIA CUDA GPU,
/// caches compiled machine code in memory and on disk by 128-bit Merkle root, and routes every call
/// to the fastest hardware path (CPU 1T, CPU MT, RTX GPU, or Simultaneous Hybrid CPU+GPU).
pub struct Engine {
    pub cpu_caps: CpuCaps,
    pub cpu_threads: usize,
    pub cuda: Option<CudaRuntime>,
    pub cache: MerkleCache,
    jit_cache: HashMap<Hash128, JitCode>,
    ptx_cache: HashMap<Hash128, String>,
}

impl Engine {
    pub fn new() -> Self {
        Self::with_cache(MerkleCache::open_default())
    }

    pub fn with_cache(cache: MerkleCache) -> Self {
        let cpu_caps = CpuCaps::detect();
        let cpu_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(12))
            .unwrap_or(4);
        let cuda = CudaRuntime::try_init().ok();
        Self {
            cpu_caps,
            cpu_threads,
            cuda,
            cache,
            jit_cache: HashMap::new(),
            ptx_cache: HashMap::new(),
        }
    }

    pub fn has_gpu(&self) -> bool {
        self.cuda.is_some()
    }

    /// Synthesize (or fetch instantly from the Merkle Build Cache!) a verified `Program`
    /// directly from a `.nmac` Boundary Contract string.
    /// Returns `(Program, cache_hit)`.
    pub fn compile_contract_str(&mut self, contract_src: &str) -> Result<(Program, bool), String> {
        if let Some(cached) = self.cache.get_by_contract(contract_src) {
            return Ok((cached, true));
        }
        let spec = parse_contract_str(contract_src)?;
        let prog = match &spec {
            ContractSpec::ScalarExpr { .. } => {
                let c = spec.to_verifier_contract().ok_or("invalid scalar contract")?;
                let rep = synthesize_scalar(&c, None, 4, 800_000).ok_or("scalar synthesis failed")?;
                Program::scalar(rep.graph)
            }
            ContractSpec::ScalarExamples { name, arity, examples } => {
                let exs = examples.clone();
                let c = Contract::Scalar {
                    name: name.clone(),
                    arity: *arity,
                    oracle: Box::new(move |args| {
                        exs.iter()
                            .find(|(k, _)| k.as_slice() == args)
                            .map(|(_, v)| *v)
                            .unwrap_or(0)
                    }),
                    ref_graph: None,
                };
                let rep = synthesize_scalar(&c, None, 3, 200_000).ok_or("example synthesis failed")?;
                Program::scalar(rep.graph)
            }
            ContractSpec::Sort { n, .. } => {
                let target = match *n {
                    4 => 5,
                    5 => 9,
                    6 => 12,
                    k => k * (k - 1) / 2,
                };
                let rep = synthesize_sort_network(*n, target, 0xA1FA_0000 ^ (*n as u64));
                Program::in_place_tuple(*n as u8, rep.graph)
            }
            ContractSpec::ArrayFold { name, .. } | ContractSpec::ArrayScan { name, .. } => {
                let seed = spec.to_seed_program().ok_or("invalid array contract")?;
                let mut rng = Rng64(0x5177_C0DE);
                let sample: Vec<i64> = (0..16_384).map(|_| rng.next_i64() % 10_000).collect();
                let ev = evolve_array_kernel(name, &seed, &sample, 0, 1000);
                ev.best_program
            }
            ContractSpec::ArrayMapF32 { .. }
            | ContractSpec::ArrayFilter { .. }
            | ContractSpec::PipelineI64 { .. } => {
                spec.to_seed_program().ok_or("invalid vector/filter/pipeline contract")?
            }
            ContractSpec::ByteScan { mode, .. } => {
                let buf = vec![b'{'; 65_536];
                evolve_byte_scan(*mode, &buf, b'\n' as u64).0
            }
            ContractSpec::DotI8 { .. } => {
                let a = vec![1i8; 16_384];
                let b = vec![2i8; 16_384];
                evolve_dot_i8(&a, &b).0
            }
        };
        let _ = self.cache.put_by_contract(contract_src, &prog);
        Ok((prog, false))
    }

    fn get_or_compile_jit(&mut self, prog: &Program) -> Result<&JitCode, String> {
        let h = prog.root_hash();
        if !self.jit_cache.contains_key(&h) {
            #[cfg(target_arch = "x86_64")]
            let jit = compile_program(prog, false)?;
            #[cfg(target_arch = "aarch64")]
            let jit = {
                let asm = crate::arm64::compile_program_arm64(prog, false)?;
                JitCode::from_bytes(asm.to_bytes(), asm.notes)?
            };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let jit = compile_program(prog, false)?;
            self.jit_cache.insert(h, jit);
        }
        Ok(self.jit_cache.get(&h).unwrap())
    }

    fn get_or_compile_ptx(&mut self, prog: &Program, sm: &str) -> Result<String, String> {
        let h = prog.root_hash();
        if let Some(p) = self.ptx_cache.get(&h) {
            return Ok(p.clone());
        }
        if let Some(p) = self.cache.get_ptx(h, sm) {
            self.ptx_cache.insert(h, p.clone());
            return Ok(p);
        }
        let ptx = match &prog.kind {
            ProgramKind::ArrayFold { .. } => compile_array_fold_ptx(prog, sm, 256)?,
            ProgramKind::ByteScan { mode, .. } => compile_byte_scan_ptx(*mode, sm, 256),
            ProgramKind::DotI8 { .. } => compile_dot_i8_ptx(sm, 256),
            ProgramKind::ArrayMapF32 { .. } => compile_array_map_f32_ptx(prog, sm)?,
            other => return Err(format!("GPU PTX unsupported for {other:?}")),
        };
        let _ = self.cache.put_ptx(h, sm, &ptx);
        self.ptx_cache.insert(h, ptx.clone());
        Ok(ptx)
    }

    /// Execute a `Scalar` program on bare-metal cached x86-64 JIT.
    pub fn run_scalar3(&mut self, prog: &Program, a: i64, b: i64, c: i64) -> Result<i64, String> {
        let jit = self.get_or_compile_jit(prog)?;
        Ok(jit.as_fn3()(a, b, c))
    }

    /// Auto-routed execution for ANY `ArrayFold` program:
    /// - `< 8K` elements (`< 64 KB`): single-core AVX2
    /// - `8K .. 2M` elements (`64 KB .. 16 MB`) or no GPU: multi-core AVX2
    /// - `>= 2M` elements (`>= 16 MB`) with GPU present: Simultaneous Hybrid CPU + RTX GPU!
    pub fn run_array_fold(
        &mut self,
        prog: &Program,
        data: &[i64],
        p0: i64,
        p1: i64,
    ) -> Result<(i64, BackendRoute), String> {
        let ProgramKind::ArrayFold { init, combine, .. } = &prog.kind else {
            return Err("expected ArrayFold program".into());
        };
        let (init, combine) = (*init, *combine);
        let n = data.len();
        let threads = self.cpu_threads;

        // Route 1: Small buffers -> zero-overhead single-core AVX2
        if n < 8_192 || threads <= 1 {
            let jit = self.get_or_compile_jit(prog)?;
            return Ok((jit.as_array_fn()(data.as_ptr(), n, p0, p1), BackendRoute::Cpu1T));
        }

        // Route 3: Large Host-RAM buffers (>= 16 MB) with GPU -> True Simultaneous Hybrid CPU+GPU!
        if n >= 2_097_152 && self.cuda.is_some() {
            let sm = self.cuda.as_ref().unwrap().info.sm_target();
            let ptx = self.get_or_compile_ptx(prog, &sm)?;
            let _ = self.get_or_compile_jit(prog)?;
            let h = prog.root_hash();
            let jit = self.jit_cache.get(&h).unwrap();
            let rt = self.cuda.as_ref().unwrap();

            let gpu_pct = 35usize;
            let gpu_elems = (n * gpu_pct) / 100;
            let cpu_elems = n - gpu_elems;
            let cpu_slice = &data[..cpu_elems];
            let gpu_slice = &data[cpu_elems..];
            let block_threads: u32 = 256;
            let grid_blocks: u32 = (rt.info.sm_count as u32 * 4).clamp(128, 512);
            let cpu_workers = threads.saturating_sub(1).max(1);

            let gpu_kernel = rt.load_ptx(&ptx, "noema_gpu_fold")?;
            let d_data = rt.alloc_bytes(gpu_elems * 8)?;
            let d_out = rt.alloc_bytes(grid_blocks as usize * 8)?;

            // Run GPU HtoD+Kernel+DtoH on a dedicated coordinator thread while CPU AVX2 workers
            // run simultaneously on `cpu_slice` (guarantees true overlap even on pageable `&[i64]`!).
            let mut gpu_res = Ok(combine.identity());
            let mut cpu_part = init;
            std::thread::scope(|s| {
                let g_handle = s.spawn(|| -> Result<i64, String> {
                    rt.bind_thread()?;
                    rt.copy_htod(&d_data, gpu_slice)?;
                    let mut pd = d_data.ptr;
                    let mut pl = gpu_elems as u64;
                    let mut pp0 = p0;
                    let mut pp1 = p1;
                    let mut po = d_out.ptr;
                    let mut args: [*mut c_void; 5] = [
                        &mut pd as *mut _ as *mut c_void,
                        &mut pl as *mut _ as *mut c_void,
                        &mut pp0 as *mut _ as *mut c_void,
                        &mut pp1 as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                    ];
                    gpu_kernel.launch(grid_blocks, block_threads, ptr::null_mut(), &mut args)?;
                    rt.sync()?;
                    let mut partials = vec![0i64; grid_blocks as usize];
                    rt.copy_dtoh(&mut partials, &d_out)?;
                    let mut acc = combine.identity();
                    for p in partials {
                        acc = combine.apply(acc, p);
                    }
                    Ok(acc)
                });
                cpu_part = run_array_fold_cpu_mt(jit, init, combine, cpu_slice, p0, p1, cpu_workers);
                gpu_res = g_handle.join().unwrap_or_else(|_| Err("GPU thread panicked".into()));
            });
            let g_val = gpu_res?;
            return Ok((
                combine.apply(cpu_part, g_val),
                BackendRoute::HybridCpuGpu {
                    cpu_threads: cpu_workers,
                    gpu_pct,
                },
            ));
        }

        // Route 2: Medium buffers or CPU-only host -> Multi-core AVX2
        let jit = self.get_or_compile_jit(prog)?;
        Ok((
            run_array_fold_cpu_mt(jit, init, combine, data, p0, p1, threads),
            BackendRoute::CpuMultiThread { threads },
        ))
    }

    /// Auto-routed execution for `ByteScan` (`IsAscii`, `CountByte`, `CountJsonStructural`).
    pub fn run_byte_scan(
        &mut self,
        prog: &Program,
        data: &[u8],
        param: u64,
    ) -> Result<(i64, BackendRoute), String> {
        let ProgramKind::ByteScan { mode, .. } = &prog.kind else {
            return Err("expected ByteScan program".into());
        };
        let mode = *mode;
        let threads = self.cpu_threads;
        let jit = self.get_or_compile_jit(prog)?;
        if data.len() < 65_536 || threads <= 1 {
            return Ok((jit.as_byte_scan_fn()(data.as_ptr(), data.len(), param), BackendRoute::Cpu1T));
        }
        Ok((
            run_byte_scan_cpu_mt(jit, mode, data, param, threads),
            BackendRoute::CpuMultiThread { threads },
        ))
    }

    /// Auto-routed execution for Quantized AI `DotI8`.
    pub fn run_dot_i8(&mut self, prog: &Program, a: &[i8], b: &[i8]) -> Result<(i64, BackendRoute), String> {
        if a.len() != b.len() {
            return Err(format!("DotI8 length mismatch: {} vs {}", a.len(), b.len()));
        }
        let threads = self.cpu_threads;
        let jit = self.get_or_compile_jit(prog)?;
        if a.len() < 32_768 || threads <= 1 {
            return Ok((jit.as_dot_i8_fn()(a.as_ptr(), b.as_ptr(), a.len()), BackendRoute::Cpu1T));
        }
        Ok((
            run_dot_i8_cpu_mt(jit, a, b, threads),
            BackendRoute::CpuMultiThread { threads },
        ))
    }

    /// Auto-routed execution for Quantized AI `GemmI8` (`C[M, N] = W[M, K] * X[N, K]^T`):
    /// Automatically dispatches to RTX GPU (`16x16` tiled `dp4a` PTX) when `M * N * K >= 16_000_000`
    /// and a CUDA GPU is available; otherwise runs multi-core AVX2 CPU!
    pub fn run_gemm_i8(
        &mut self,
        w: &[i8],
        x: &[i8],
        m: usize,
        n: usize,
        k: usize,
        out: &mut [i64],
    ) -> Result<BackendRoute, String> {
        if w.len() != m * k || x.len() != n * k || out.len() != m * n {
            return Err("GemmI8 dimension mismatch".into());
        }
        let total_macs = m.saturating_mul(n).saturating_mul(k);
        if total_macs >= 16_000_000 && k % 4 == 0 && self.cuda.is_some() {
            let rt = self.cuda.as_ref().unwrap();
            let sm = rt.info.sm_target();
            let use_tc = rt.info.sm_major >= 8;
            let (ptx, entry, grid, block) = if use_tc {
                let g = (((m + 63) / 64) * ((n + 31) / 32)) as u32;
                (compile_gemm_i8_tensorcore_ptx(&sm), "noema_gpu_gemm_i8_tc", g, 128u32)
            } else {
                let g = (((m + 15) / 16) * ((n + 15) / 16)) as u32;
                (compile_gemm_i8_ptx(&sm), "noema_gpu_gemm_i8", g, 256u32)
            };
            let kernel = rt.load_ptx(&ptx, entry)?;
            let d_w = rt.alloc_bytes(w.len())?;
            let d_x = rt.alloc_bytes(x.len())?;
            let d_c = rt.alloc_bytes(out.len() * 8)?;
            rt.copy_htod(&d_w, w)?;
            rt.copy_htod(&d_x, x)?;
            let mut pw = d_w.ptr;
            let mut px = d_x.ptr;
            let mut pc = d_c.ptr;
            let mut pm = m as u32;
            let mut pn = n as u32;
            let mut pk4 = (k / 4) as u32;
            let mut args: [*mut c_void; 6] = [
                &mut pw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void,
                &mut pk4 as *mut _ as *mut c_void,
            ];
            kernel.launch(grid, block, ptr::null_mut(), &mut args)?;
            rt.sync()?;
            rt.copy_dtoh(out, &d_c)?;
            return Ok(BackendRoute::GpuCuda);
        }
        let dot_prog = Program::dot_i8(LoopSchedule {
            unroll: 4,
            accumulators: 4,
            use_bmi: true,
            use_lea: true,
            prefetch_dist: 256,
            vectorize_avx2: true,
        });
        let threads = self.cpu_threads;
        let jit = self.get_or_compile_jit(&dot_prog)?;
        run_gemm_i8_cpu_mt(jit, w, x, m, n, k, out, threads);
        Ok(BackendRoute::CpuMultiThread { threads })
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}
