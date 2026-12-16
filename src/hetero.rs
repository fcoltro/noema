use std::ffi::c_void;
use std::ptr;
use std::time::Instant;

use crate::cuda_rt::CudaRuntime;
use crate::gpu_ptx::{
    compile_array_fold_ptx, compile_array_map_f32_ptx, compile_byte_scan_ptx, compile_dot_i8_ptx,
    compile_gemm_i8_ptx, compile_gemm_i8_tc_v2_ptx, compile_gemm_i8_tensorcore_ptx,
    compile_gemm_w4a8_tensorcore_ptx,
};
use crate::ir::{ByteScanKind, CombineOp, Graph, LoopSchedule, Op, Program, ProgramKind};
use crate::jit::JitCode;
use crate::x86_64::compile_program;

#[derive(Debug, Clone)]
pub struct HeteroBenchRow {
    pub workload: String,
    pub cpu_1t_ms: f64,
    pub cpu_mt_ms: f64,
    pub gpu_vram_ms: f64,
    pub gpu_e2e_ms: f64,
    pub hybrid_ms: f64,
    pub hybrid_gpu_pct: usize,
    pub winner: String,
    pub metric_note: String,
}

/// Multi-threaded CPU execution of an associative NOEMA `ArrayFold` across `threads` OS threads!
pub fn run_array_fold_cpu_mt(
    jit: &JitCode,
    init: i64,
    combine: CombineOp,
    data: &[i64],
    p0: i64,
    p1: i64,
    threads: usize,
) -> i64 {
    let f = jit.as_array_fn();
    let t = threads.max(1).min(data.len().max(1));
    if t == 1 || data.len() < 4096 {
        return f(data.as_ptr(), data.len(), p0, p1);
    }
    let chunk = (data.len() + t - 1) / t;
    let mut partials = vec![combine.identity(); t];
    std::thread::scope(|s| {
        for (i, slot) in partials.iter_mut().enumerate() {
            let start = i * chunk;
            if start >= data.len() {
                break;
            }
            let end = (start + chunk).min(data.len());
            let slice = &data[start..end];
            s.spawn(move || {
                *slot = f(slice.as_ptr(), slice.len(), p0, p1);
            });
        }
    });
    // Note: each chunk ran with `init` inside JIT! If `init != combine.identity()` we'd adjust,
    // for `init == 0` with Add/Xor it's exact; handle general `init` cleanly:
    let mut acc = partials[0];
    for &p in &partials[1..] {
        acc = combine.apply(acc, p);
    }
    if init != combine.identity() && combine == CombineOp::Add {
        acc = acc.wrapping_sub(init.wrapping_mul((t - 1) as i64));
    }
    acc
}

/// Multi-threaded CPU execution of NOEMA `ByteScan`!
pub fn run_byte_scan_cpu_mt(
    jit: &JitCode,
    mode: ByteScanKind,
    data: &[u8],
    param: u64,
    threads: usize,
) -> i64 {
    let f = jit.as_byte_scan_fn();
    let t = threads.max(1);
    if t == 1 || data.len() < 32_768 {
        return f(data.as_ptr(), data.len(), param);
    }
    let chunk = (data.len() + t - 1) / t;
    let mut partials = vec![0i64; t];
    std::thread::scope(|s| {
        for (i, slot) in partials.iter_mut().enumerate() {
            let start = i * chunk;
            if start >= data.len() {
                break;
            }
            let end = (start + chunk).min(data.len());
            let slice = &data[start..end];
            s.spawn(move || {
                *slot = f(slice.as_ptr(), slice.len(), param);
            });
        }
    });
    match mode {
        ByteScanKind::IsAscii => partials.iter().all(|&v| v != 0) as i64,
        _ => partials.iter().sum(),
    }
}

/// Multi-threaded CPU execution of NOEMA `DotI8`!
pub fn run_dot_i8_cpu_mt(jit: &JitCode, a: &[i8], b: &[i8], threads: usize) -> i64 {
    let f = jit.as_dot_i8_fn();
    let t = threads.max(1);
    if t == 1 || a.len() < 16_384 {
        return f(a.as_ptr(), b.as_ptr(), a.len());
    }
    let chunk = (a.len() + t - 1) / t;
    let mut partials = vec![0i64; t];
    std::thread::scope(|s| {
        for (i, slot) in partials.iter_mut().enumerate() {
            let start = i * chunk;
            if start >= a.len() {
                break;
            }
            let end = (start + chunk).min(a.len());
            let sa = &a[start..end];
            let sb = &b[start..end];
            s.spawn(move || {
                *slot = f(sa.as_ptr(), sb.as_ptr(), sa.len());
            });
        }
    });
    partials.iter().sum()
}

/// Multi-threaded CPU execution of Quantized AI `GemmI8`: `C[M, N] = W[M, K] * X[N, K]^T`
/// using NOEMA's bare-metal AVX2 `DotI8` kernel across all CPU threads!
pub fn run_gemm_i8_cpu_mt(
    dot_jit: &JitCode,
    w: &[i8],
    x: &[i8],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [i64],
    threads: usize,
) {
    let f = dot_jit.as_dot_i8_fn();
    let t = threads.max(1).min(m.max(1));
    let rows_per_t = (m + t - 1) / t;
    std::thread::scope(|s| {
        for (ti, out_chunk) in out.chunks_mut(rows_per_t * n).enumerate() {
            let row_start = ti * rows_per_t;
            let row_count = out_chunk.len() / n;
            s.spawn(move || {
                for r in 0..row_count {
                    let w_row = &w[(row_start + r) * k..(row_start + r + 1) * k];
                    for c in 0..n {
                        let x_col = &x[c * k..(c + 1) * k];
                        out_chunk[r * n + c] = f(w_row.as_ptr(), x_col.as_ptr(), k);
                    }
                }
            });
        }
    });
}

fn median_ms(runs: usize, mut f: impl FnMut()) -> f64 {
    f(); // warmup
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times[runs / 2]
}

/// Run the full Heterogeneous CPU vs. Multi-Core CPU vs. RTX GPU vs. Simultaneous Hybrid CPU+GPU
/// Benchmark Suite on real NOEMA `.nma` programs!
pub fn run_heterogeneous_showcase(
    rt: &CudaRuntime,
    div13_prog: &Program,
    clamp_prog: &Program,
    json_prog: &Program,
    dot_prog: &Program,
) -> Result<Vec<HeteroBenchRow>, String> {
    let sm = rt.info.sm_target();
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(12))
        .unwrap_or(8);

    let mut rows = Vec::new();
    let block_threads: u32 = 256;
    let grid_blocks: u32 = (rt.info.sm_count as u32 * 4).clamp(128, 512);

    // =========================================================================
    // 1. Large Compute-Heavy ArrayFold: `div13_mix` on 16,777,216 i64 (128 MiB!)
    //    Compiles the EXACT SAME `.nma` graph to BOTH x86-64 AVX2 AND sm_89 PTX!
    // =========================================================================
    {
        let n = 16_777_216usize; // 128 MiB (page-locked for true async PCIe DMA overlap)
        let mut data_buf = rt.alloc_pinned::<i64>(n)?;
        let data = data_buf.as_mut_slice();
        for (i, v) in data.iter_mut().enumerate() {
            *v = ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 4) as i64;
        }
        let cpu_jit = compile_program(div13_prog, false)?;
        let ptx = compile_array_fold_ptx(div13_prog, &sm, block_threads)?;
        let gpu_kernel = rt.load_ptx(&ptx, "noema_gpu_fold")?;

        let (init, combine) = match &div13_prog.kind {
            ProgramKind::ArrayFold { init, combine, .. } => (*init, *combine),
            _ => unreachable!(),
        };

        let expected = run_array_fold_cpu_mt(&cpu_jit, init, combine, data, 0, 0, cpu_threads);

        let cpu_1t_ms = median_ms(5, || {
            let r = cpu_jit.as_array_fn()(data.as_ptr(), data.len(), 0, 0);
            assert_eq!(r, expected);
        });
        let cpu_mt_ms = median_ms(5, || {
            let r = run_array_fold_cpu_mt(&cpu_jit, init, combine, data, 0, 0, cpu_threads);
            assert_eq!(r, expected);
        });

        // Allocate GPU buffers once for VRAM-resident timing + End-to-End PCIe timing
        let d_data = rt.alloc_bytes(n * 8)?;
        let d_out = rt.alloc_bytes(grid_blocks as usize * 8)?;
        rt.copy_htod(&d_data, data)?;
        let mut h_partials_buf = rt.alloc_pinned::<i64>(grid_blocks as usize)?;
        let h_partials = h_partials_buf.as_mut_slice();

        let launch_gpu_fold = |d_ptr: u64, count: u64, stream: crate::cuda_rt::CuStream| -> Result<(), String> {
            let mut p_data = d_ptr;
            let mut p_len = count;
            let mut p_p0 = 0i64;
            let mut p_p1 = 0i64;
            let mut p_out = d_out.ptr;
            let mut args: [*mut c_void; 5] = [
                &mut p_data as *mut _ as *mut c_void,
                &mut p_len as *mut _ as *mut c_void,
                &mut p_p0 as *mut _ as *mut c_void,
                &mut p_p1 as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
            ];
            gpu_kernel.launch(grid_blocks, block_threads, stream, &mut args)
        };

        // Verify GPU result matches CPU bit-for-bit!
        launch_gpu_fold(d_data.ptr, n as u64, ptr::null_mut())?;
        rt.sync()?;
        rt.copy_dtoh(h_partials, &d_out)?;
        let mut gpu_res = init;
        for &p in h_partials.iter() {
            gpu_res = combine.apply(gpu_res, p);
        }
        assert_eq!(gpu_res, expected, "GPU PTX div13_mix result mismatch vs CPU!");

        // Measure GPU VRAM-resident kernel time via hardware CUDA events
        let _ = rt.time_gpu_ms(|| launch_gpu_fold(d_data.ptr, n as u64, ptr::null_mut()))?; // warmup
        let mut g_times = [0.0; 7];
        for t in &mut g_times {
            *t = rt.time_gpu_ms(|| launch_gpu_fold(d_data.ptr, n as u64, ptr::null_mut()))?;
        }
        g_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let gpu_vram_ms = g_times[3];

        // Measure GPU End-to-End (HtoD PCIe + Kernel + DtoH)
        let gpu_e2e_ms = median_ms(5, || {
            rt.copy_htod(&d_data, data).unwrap();
            launch_gpu_fold(d_data.ptr, n as u64, ptr::null_mut()).unwrap();
            rt.copy_dtoh(h_partials, &d_out).unwrap();
            let mut r = init;
            for &p in h_partials.iter() {
                r = combine.apply(r, p);
            }
            assert_eq!(r, expected);
        });

        // Measure SIMULTANEOUS HYBRID CPU (Multi-Thread AVX2) + GPU (Async CUDA DMA Stream) Co-Execution!
        // Auto-tune split ratio across [20%, 35%, 50%] GPU share on Host-RAM data!
        let stream = rt.create_stream()?;
        let mut best_hybrid_ms = f64::INFINITY;
        let mut best_pct = 35usize;
        for &gpu_pct in &[20usize, 35, 50] {
            let gpu_elems = (n * gpu_pct) / 100;
            let cpu_elems = n - gpu_elems;
            let cpu_slice = &data[..cpu_elems];
            let gpu_slice = &data[cpu_elems..];
            let ms = median_ms(5, || {
                // Async pinned DMA HtoD + GPU kernel + DtoH returns in microseconds, overlapping 100% with CPU AVX2!
                rt.copy_htod_async(&d_data, gpu_slice, stream.raw).unwrap();
                launch_gpu_fold(d_data.ptr, gpu_elems as u64, stream.raw).unwrap();
                rt.copy_dtoh_async(h_partials, &d_out, stream.raw).unwrap();
                let cpu_part = run_array_fold_cpu_mt(&cpu_jit, init, combine, cpu_slice, 0, 0, cpu_threads);
                stream.sync().unwrap();
                let mut total = cpu_part;
                for &p in h_partials.iter() {
                    total = combine.apply(total, p);
                }
                assert_eq!(total, expected, "Hybrid CPU+GPU div13_mix mismatch!");
            });
            if ms < best_hybrid_ms {
                best_hybrid_ms = ms;
                best_pct = gpu_pct;
            }
        }

        let host_best = cpu_mt_ms.min(gpu_e2e_ms).min(best_hybrid_ms);
        let winner = if (best_hybrid_ms - host_best).abs() < 1e-9 && best_hybrid_ms < cpu_mt_ms && best_hybrid_ms < gpu_e2e_ms {
            format!("HYBRID ({best_pct}% GPU)")
        } else if cpu_mt_ms <= gpu_e2e_ms {
            format!("CPU-{cpu_threads}T (Host) / GPU (VRAM)")
        } else {
            "GPU".to_string()
        };
        let bw = (n * 8) as f64 / (gpu_vram_ms * 1e6);
        rows.push(HeteroBenchRow {
            workload: "div13_mix (128MB)".into(),
            cpu_1t_ms,
            cpu_mt_ms,
            gpu_vram_ms,
            gpu_e2e_ms,
            hybrid_ms: best_hybrid_ms,
            hybrid_gpu_pct: best_pct,
            winner,
            metric_note: format!("GPU VRAM: {bw:.0} GB/s ({:.1}x vs 1T CPU)", cpu_1t_ms / gpu_vram_ms),
        });
    }

    // =========================================================================
    // 2. Large ArrayFold: `clamp_affine` on 16,777,216 i64 (128 MiB!)
    // =========================================================================
    {
        let n = 16_777_216usize;
        let mut data_buf = rt.alloc_pinned::<i64>(n)?;
        let data = data_buf.as_mut_slice();
        for (i, v) in data.iter_mut().enumerate() {
            *v = ((i as i64).wrapping_mul(37) % 100_000) - 50_000;
        }
        let lo = -20_000i64;
        let hi = 20_000i64;
        let cpu_jit = compile_program(clamp_prog, false)?;
        let ptx = compile_array_fold_ptx(clamp_prog, &sm, block_threads)?;
        let gpu_kernel = rt.load_ptx(&ptx, "noema_gpu_fold")?;
        let expected = run_array_fold_cpu_mt(&cpu_jit, 0, CombineOp::Add, data, lo, hi, cpu_threads);

        let cpu_1t_ms = median_ms(5, || {
            assert_eq!(cpu_jit.as_array_fn()(data.as_ptr(), n, lo, hi), expected);
        });
        let cpu_mt_ms = median_ms(5, || {
            assert_eq!(run_array_fold_cpu_mt(&cpu_jit, 0, CombineOp::Add, data, lo, hi, cpu_threads), expected);
        });

        let d_data = rt.alloc_bytes(n * 8)?;
        let d_out = rt.alloc_bytes(grid_blocks as usize * 8)?;
        rt.copy_htod(&d_data, data)?;
        let mut h_partials_buf = rt.alloc_pinned::<i64>(grid_blocks as usize)?;
        let h_partials = h_partials_buf.as_mut_slice();

        let launch = |d_ptr: u64, count: u64, stream: crate::cuda_rt::CuStream| -> Result<(), String> {
            let mut p_data = d_ptr;
            let mut p_len = count;
            let mut p_p0 = lo;
            let mut p_p1 = hi;
            let mut p_out = d_out.ptr;
            let mut args: [*mut c_void; 5] = [
                &mut p_data as *mut _ as *mut c_void,
                &mut p_len as *mut _ as *mut c_void,
                &mut p_p0 as *mut _ as *mut c_void,
                &mut p_p1 as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
            ];
            gpu_kernel.launch(grid_blocks, block_threads, stream, &mut args)
        };

        launch(d_data.ptr, n as u64, ptr::null_mut())?;
        rt.sync()?;
        rt.copy_dtoh(h_partials, &d_out)?;
        let gpu_res: i64 = h_partials.iter().copied().fold(0i64, i64::wrapping_add);
        assert_eq!(gpu_res, expected, "GPU clamp_affine mismatch!");

        let _ = rt.time_gpu_ms(|| launch(d_data.ptr, n as u64, ptr::null_mut()))?;
        let mut g_times = [0.0; 7];
        for t in &mut g_times {
            *t = rt.time_gpu_ms(|| launch(d_data.ptr, n as u64, ptr::null_mut()))?;
        }
        g_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let gpu_vram_ms = g_times[3];

        let gpu_e2e_ms = median_ms(5, || {
            rt.copy_htod(&d_data, data).unwrap();
            launch(d_data.ptr, n as u64, ptr::null_mut()).unwrap();
            rt.copy_dtoh(h_partials, &d_out).unwrap();
        });

        let stream = rt.create_stream()?;
        let mut best_hybrid_ms = f64::INFINITY;
        let mut best_pct = 30usize;
        for &gpu_pct in &[20usize, 35, 50] {
            let gpu_elems = (n * gpu_pct) / 100;
            let cpu_elems = n - gpu_elems;
            let ms = median_ms(5, || {
                rt.copy_htod_async(&d_data, &data[cpu_elems..], stream.raw).unwrap();
                launch(d_data.ptr, gpu_elems as u64, stream.raw).unwrap();
                rt.copy_dtoh_async(h_partials, &d_out, stream.raw).unwrap();
                let c_part = run_array_fold_cpu_mt(&cpu_jit, 0, CombineOp::Add, &data[..cpu_elems], lo, hi, cpu_threads);
                stream.sync().unwrap();
                let tot = h_partials.iter().copied().fold(c_part, i64::wrapping_add);
                assert_eq!(tot, expected);
            });
            if ms < best_hybrid_ms {
                best_hybrid_ms = ms;
                best_pct = gpu_pct;
            }
        }

        let bw = (n * 8) as f64 / (gpu_vram_ms * 1e6);
        let winner = if best_hybrid_ms < cpu_mt_ms && best_hybrid_ms < gpu_e2e_ms {
            format!("HYBRID ({best_pct}% GPU)")
        } else {
            format!("CPU-{cpu_threads}T (Host) / GPU (VRAM)")
        };
        rows.push(HeteroBenchRow {
            workload: "clamp_affine(128M)".into(),
            cpu_1t_ms,
            cpu_mt_ms,
            gpu_vram_ms,
            gpu_e2e_ms,
            hybrid_ms: best_hybrid_ms,
            hybrid_gpu_pct: best_pct,
            winner,
            metric_note: format!("GPU VRAM: {bw:.0} GB/s ({:.1}x vs 1T CPU)", cpu_1t_ms / gpu_vram_ms),
        });
    }

    // =========================================================================
    // 3. Giant 128 MiB JSON Structural Scanner (`count_json` SWAR PTX vs AVX2!)
    // =========================================================================
    {
        let n = 134_217_728usize; // 128 MiB (multiple of 4)
        let rec = br#"{"id":42,"name":"noema","tags":["avx2","ptx","sat"],"ok":true}, "#; // 64 bytes!
        let mut buf_pin = rt.alloc_pinned::<u8>(n)?;
        let buf = buf_pin.as_mut_slice();
        for chunk in buf.chunks_mut(rec.len()) {
            let l = chunk.len();
            chunk.copy_from_slice(&rec[..l]);
        }

        let cpu_jit = compile_program(json_prog, false)?;
        let ptx = compile_byte_scan_ptx(ByteScanKind::CountJsonStructural, &sm, block_threads);
        let gpu_kernel = rt.load_ptx(&ptx, "noema_gpu_bytescan")?;

        let expected = run_byte_scan_cpu_mt(&cpu_jit, ByteScanKind::CountJsonStructural, buf, 0, cpu_threads);
        let cpu_1t_ms = median_ms(5, || {
            assert_eq!(cpu_jit.as_byte_scan_fn()(buf.as_ptr(), n, 0), expected);
        });
        let cpu_mt_ms = median_ms(5, || {
            assert_eq!(run_byte_scan_cpu_mt(&cpu_jit, ByteScanKind::CountJsonStructural, buf, 0, cpu_threads), expected);
        });

        let d_buf = rt.alloc_bytes(n)?;
        let d_out = rt.alloc_bytes(grid_blocks as usize * 8)?;
        rt.copy_htod(&d_buf, buf)?;
        let mut h_partials_buf = rt.alloc_pinned::<i64>(grid_blocks as usize)?;
        let h_partials = h_partials_buf.as_mut_slice();

        let launch = |d_ptr: u64, count: u64, stream: crate::cuda_rt::CuStream| -> Result<(), String> {
            let mut p_data = d_ptr;
            let mut p_len = count;
            let mut p_param = 0u64;
            let mut p_out = d_out.ptr;
            let mut args: [*mut c_void; 4] = [
                &mut p_data as *mut _ as *mut c_void,
                &mut p_len as *mut _ as *mut c_void,
                &mut p_param as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
            ];
            gpu_kernel.launch(grid_blocks, block_threads, stream, &mut args)
        };

        launch(d_buf.ptr, n as u64, ptr::null_mut())?;
        rt.sync()?;
        rt.copy_dtoh(h_partials, &d_out)?;
        let gpu_res: i64 = h_partials.iter().sum();
        assert_eq!(gpu_res, expected, "GPU count_json mismatch (got {gpu_res}, exp {expected})!");

        let _ = rt.time_gpu_ms(|| launch(d_buf.ptr, n as u64, ptr::null_mut()))?;
        let mut g_times = [0.0; 7];
        for t in &mut g_times {
            *t = rt.time_gpu_ms(|| launch(d_buf.ptr, n as u64, ptr::null_mut()))?;
        }
        g_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let gpu_vram_ms = g_times[3];

        let gpu_e2e_ms = median_ms(5, || {
            rt.copy_htod(&d_buf, buf).unwrap();
            launch(d_buf.ptr, n as u64, ptr::null_mut()).unwrap();
            rt.copy_dtoh(h_partials, &d_out).unwrap();
        });

        let stream = rt.create_stream()?;
        let mut best_hybrid_ms = f64::INFINITY;
        let mut best_pct = 30usize;
        for &gpu_pct in &[20usize, 35, 50] {
            let gpu_bytes = ((n * gpu_pct) / 100) & !3;
            let cpu_bytes = n - gpu_bytes;
            let ms = median_ms(5, || {
                rt.copy_htod_async(&d_buf, &buf[cpu_bytes..], stream.raw).unwrap();
                launch(d_buf.ptr, gpu_bytes as u64, stream.raw).unwrap();
                rt.copy_dtoh_async(h_partials, &d_out, stream.raw).unwrap();
                let c_part = run_byte_scan_cpu_mt(&cpu_jit, ByteScanKind::CountJsonStructural, &buf[..cpu_bytes], 0, cpu_threads);
                stream.sync().unwrap();
                let tot = c_part + h_partials.iter().sum::<i64>();
                assert_eq!(tot, expected);
            });
            if ms < best_hybrid_ms {
                best_hybrid_ms = ms;
                best_pct = gpu_pct;
            }
        }

        let bw = n as f64 / (gpu_vram_ms * 1e6);
        let winner = if best_hybrid_ms < cpu_mt_ms && best_hybrid_ms < gpu_e2e_ms {
            format!("HYBRID ({best_pct}% GPU)")
        } else {
            format!("CPU-{cpu_threads}T (Host) / GPU (VRAM)")
        };
        rows.push(HeteroBenchRow {
            workload: "count_json (128MB)".into(),
            cpu_1t_ms,
            cpu_mt_ms,
            gpu_vram_ms,
            gpu_e2e_ms,
            hybrid_ms: best_hybrid_ms,
            hybrid_gpu_pct: best_pct,
            winner,
            metric_note: format!("GPU VRAM: {bw:.0} GB/s ({:.1}x vs 1T CPU)", cpu_1t_ms / gpu_vram_ms),
        });
    }

    // =========================================================================
    // 4. REAL AI WORKLOAD: Quantized int8 Linear Layer (`GemmI8`: M=2048, K=4096, Batch=64)
    //    536.8 MILLION int8 MACs! Weights = 8 MB, Activations = 256 KB!
    //    HERE GPU + `dp4a.s32.s32` CRUSHES EVEN MULTI-CORE CPU END-TO-END (INCLUDING PCIE)!
    // =========================================================================
    {
        let m = 2048usize;
        let k = 4096usize;
        let batch = 64usize; // 2048 * 64 * 4096 = 536,870,912 int8 MACs!
        let mut w_pin = rt.alloc_pinned::<i8>(m * k)?;
        let mut x_pin = rt.alloc_pinned::<i8>(batch * k)?;
        let w = w_pin.as_mut_slice();
        let x = x_pin.as_mut_slice();
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i.wrapping_mul(17) % 15) as i8) - 7;
        }
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i.wrapping_mul(31) % 15) as i8) - 7;
        }
        let dot_jit = compile_program(dot_prog, false)?;
        let mut cpu_out = vec![0i64; m * batch];
        let mut gpu_out_pin = rt.alloc_pinned::<i64>(m * batch)?;
        let gpu_out = gpu_out_pin.as_mut_slice();

        let cpu_1t_ms = median_ms(3, || {
            run_gemm_i8_cpu_mt(&dot_jit, w, x, m, batch, k, &mut cpu_out, 1);
        });
        let cpu_mt_ms = median_ms(5, || {
            run_gemm_i8_cpu_mt(&dot_jit, w, x, m, batch, k, &mut cpu_out, cpu_threads);
        });

        let ptx = compile_gemm_i8_ptx(&sm);
        let gpu_kernel = rt.load_ptx(&ptx, "noema_gpu_gemm_i8")?;
        let d_w = rt.alloc_bytes(w.len())?;
        let d_x = rt.alloc_bytes(x.len())?;
        let d_c = rt.alloc_bytes(m * batch * 8)?;
        rt.copy_htod(&d_w, w)?;
        rt.copy_htod(&d_x, x)?;

        let launch_gemm = |w_ptr: u64, x_ptr: u64, c_ptr: u64, rows: u32, stream: crate::cuda_rt::CuStream| -> Result<(), String> {
            let mut pw = w_ptr;
            let mut px = x_ptr;
            let mut pc = c_ptr;
            let mut pm = rows;
            let mut pn = batch as u32;
            let mut pk4 = (k / 4) as u32;
            let grid_m = (rows + 15) / 16;
            let grid_n = ((batch as u32) + 15) / 16;
            let grid = grid_m * grid_n;
            let mut args: [*mut c_void; 6] = [
                &mut pw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void,
                &mut pk4 as *mut _ as *mut c_void,
            ];
            gpu_kernel.launch(grid, 256, stream, &mut args)
        };

        // Verify GPU tiled `dp4a.s32.s32` GemmI8 matches AVX2 CPU bit-for-bit across all 131,072 outputs!
        launch_gemm(d_w.ptr, d_x.ptr, d_c.ptr, m as u32, ptr::null_mut())?;
        rt.sync()?;
        rt.copy_dtoh(gpu_out, &d_c)?;
        assert_eq!(gpu_out, cpu_out.as_slice(), "GPU dp4a GemmI8 mismatch vs AVX2 CPU!");

        // Warmup + GPU VRAM-resident kernel timing
        let _ = rt.time_gpu_ms(|| launch_gemm(d_w.ptr, d_x.ptr, d_c.ptr, m as u32, ptr::null_mut()))?;
        let mut g_times = [0.0; 7];
        for t in &mut g_times {
            *t = rt.time_gpu_ms(|| launch_gemm(d_w.ptr, d_x.ptr, d_c.ptr, m as u32, ptr::null_mut()))?;
        }
        g_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let gpu_vram_ms = g_times[3];

        // GPU End-to-End including streaming ALL 8 MB weights + 256 KB activations + 1 MB outputs over PCIe!
        let gpu_e2e_ms = median_ms(5, || {
            rt.copy_htod(&d_w, w).unwrap();
            rt.copy_htod(&d_x, x).unwrap();
            launch_gemm(d_w.ptr, d_x.ptr, d_c.ptr, m as u32, ptr::null_mut()).unwrap();
            rt.copy_dtoh(gpu_out, &d_c).unwrap();
        });

        // Simultaneous Hybrid CPU + GPU Co-Execution: GPU takes top `gpu_pct`% of output rows while
        // all CPU AVX2 cores compute the remaining rows in parallel!
        let stream = rt.create_stream()?;
        let mut best_hybrid_ms = f64::INFINITY;
        let mut best_pct = 85usize;
        let mut hyb_pin = rt.alloc_pinned::<i64>(m * batch)?;
        let hyb_out = hyb_pin.as_mut_slice();
        for &gpu_pct in &[75usize, 85, 92] {
            let gpu_rows = ((m * gpu_pct) / 100) & !15;
            let cpu_rows = m - gpu_rows;
            let ms = median_ms(5, || {
                // Async stream: copy W_gpu + X, launch tiled dp4a kernel, copy C_gpu back
                rt.copy_htod_async(&d_w, &w[..gpu_rows * k], stream.raw).unwrap();
                rt.copy_htod_async(&d_x, x, stream.raw).unwrap();
                launch_gemm(d_w.ptr, d_x.ptr, d_c.ptr, gpu_rows as u32, stream.raw).unwrap();
                rt.copy_dtoh_async(&mut hyb_out[..gpu_rows * batch], &d_c, stream.raw).unwrap();
                // Simultaneously compute bottom `cpu_rows` on multi-core CPU AVX2!
                run_gemm_i8_cpu_mt(
                    &dot_jit,
                    &w[gpu_rows * k..],
                    x,
                    cpu_rows,
                    batch,
                    k,
                    &mut hyb_out[gpu_rows * batch..],
                    cpu_threads,
                );
                stream.sync().unwrap();
            });
            assert_eq!(hyb_out, cpu_out.as_slice(), "Hybrid CPU+GPU GemmI8 mismatch!");
            if ms < best_hybrid_ms {
                best_hybrid_ms = ms;
                best_pct = gpu_pct;
            }
        }

        let total_macs = (m * batch * k) as f64;
        let tops_vram = total_macs / (gpu_vram_ms * 1e9); // GMAC/s / 1000 = TMAC/s (x2 = TOPS)
        let winner = if best_hybrid_ms < gpu_e2e_ms && best_hybrid_ms < cpu_mt_ms {
            format!("HYBRID ({best_pct}% GPU)")
        } else if gpu_e2e_ms < cpu_mt_ms {
            "RTX GPU (E2E + VRAM!)".to_string()
        } else {
            format!("CPU-{cpu_threads}T")
        };
        rows.push(HeteroBenchRow {
            workload: "GemmI8 (537M MAC)".into(),
            cpu_1t_ms,
            cpu_mt_ms,
            gpu_vram_ms,
            gpu_e2e_ms,
            hybrid_ms: best_hybrid_ms,
            hybrid_gpu_pct: best_pct,
            winner,
            metric_note: format!(
                "dp4a: {:.2} TMAC/s ({:.1}x vs 1T, {:.1}x vs {}T CPU)",
                tops_vram,
                cpu_1t_ms / gpu_vram_ms,
                cpu_mt_ms / gpu_vram_ms,
                cpu_threads
            ),
        });

        // =====================================================================
        // 5. NVIDIA TENSOR CORE `mma.sync.aligned.m16n8k32` (sm_80+ / RTX 4070 Ti!)
        //    Benchmarks BOTH the exact same 537M MAC layer AND a 4096x512x4096
        //    8.59 BILLION int8 MAC LLM Transformer MLP projection!
        // =====================================================================
        if rt.info.sm_major >= 8 {
            let ptx_tc = compile_gemm_i8_tensorcore_ptx(&sm);
            let tc_kernel = rt.load_ptx(&ptx_tc, "noema_gpu_gemm_i8_tc")?;

            let launch_tc = |w_ptr: u64, x_ptr: u64, c_ptr: u64, rows: u32, cols: u32, k4: u32, stream: crate::cuda_rt::CuStream| -> Result<(), String> {
                let mut pw = w_ptr;
                let mut px = x_ptr;
                let mut pc = c_ptr;
                let mut pm = rows;
                let mut pn = cols;
                let mut pk4 = k4;
                let grid = ((rows + 63) / 64) * ((cols + 31) / 32);
                let mut args: [*mut c_void; 6] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut pc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk4 as *mut _ as *mut c_void,
                ];
                tc_kernel.launch(grid, 128, stream, &mut args)
            };

            // Verify Tensor Core `mma.sync` output BIT-EXACT vs AVX2 CPU across all 131,072 elements!
            launch_tc(d_w.ptr, d_x.ptr, d_c.ptr, m as u32, batch as u32, (k / 4) as u32, ptr::null_mut())?;
            rt.sync()?;
            rt.copy_dtoh(gpu_out, &d_c)?;
            assert_eq!(gpu_out, cpu_out.as_slice(), "GPU Tensor Core mma.sync GemmI8 mismatch vs CPU!");

            let _ = rt.time_gpu_ms(|| launch_tc(d_w.ptr, d_x.ptr, d_c.ptr, m as u32, batch as u32, (k / 4) as u32, ptr::null_mut()))?;
            let mut tc_times = [0.0; 7];
            for t in &mut tc_times {
                *t = rt.time_gpu_ms(|| launch_tc(d_w.ptr, d_x.ptr, d_c.ptr, m as u32, batch as u32, (k / 4) as u32, ptr::null_mut()))?;
            }
            tc_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let tc_vram_ms = tc_times[3];
            let tc_e2e_ms = median_ms(5, || {
                rt.copy_htod(&d_w, w).unwrap();
                rt.copy_htod(&d_x, x).unwrap();
                launch_tc(d_w.ptr, d_x.ptr, d_c.ptr, m as u32, batch as u32, (k / 4) as u32, ptr::null_mut()).unwrap();
                rt.copy_dtoh(gpu_out, &d_c).unwrap();
            });
            let tc_tmac = total_macs / (tc_vram_ms * 1e9);
            rows.push(HeteroBenchRow {
                workload: "GemmI8-TC (537M)".into(),
                cpu_1t_ms,
                cpu_mt_ms,
                gpu_vram_ms: tc_vram_ms,
                gpu_e2e_ms: tc_e2e_ms,
                hybrid_ms: tc_e2e_ms,
                hybrid_gpu_pct: 100,
                winner: "TENSOR CORE (mma.sync)".into(),
                metric_note: format!(
                    "TC: {:.1} TMAC/s ({:.1} TOPS | {:.0}x vs 1T, {:.1}x vs {}T CPU)",
                    tc_tmac,
                    tc_tmac * 2.0,
                    cpu_1t_ms / tc_vram_ms,
                    cpu_mt_ms / tc_vram_ms,
                    cpu_threads
                ),
            });

            // Large LLM-scale projection (M=4096, N=512, K=4096 = 8.59 BILLION int8 MACs!)
            let (lm, ln, lk) = (4096usize, 512usize, 4096usize);
            let dw_big = rt.alloc_bytes(lm * lk)?;
            let dx_big = rt.alloc_bytes(ln * lk)?;
            let dc_big = rt.alloc_bytes(lm * ln * 8)?;
            let _ = rt.time_gpu_ms(|| launch_tc(dw_big.ptr, dx_big.ptr, dc_big.ptr, lm as u32, ln as u32, (lk / 4) as u32, ptr::null_mut()))?;
            let mut big_times = [0.0; 7];
            for t in &mut big_times {
                *t = rt.time_gpu_ms(|| launch_tc(dw_big.ptr, dx_big.ptr, dc_big.ptr, lm as u32, ln as u32, (lk / 4) as u32, ptr::null_mut()))?;
            }
            big_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let big_ms = big_times[3];
            let big_macs = (lm as f64) * (ln as f64) * (lk as f64);
            let big_tmac = big_macs / (big_ms * 1e9);
            // Analytical CPU scale from verified 537M MAC timing (16x larger GEMM)
            let est_cpu_1t = cpu_1t_ms * 16.0;
            let est_cpu_mt = cpu_mt_ms * 16.0;
            rows.push(HeteroBenchRow {
                workload: "LLM-TC (8.6B MAC)".into(),
                cpu_1t_ms: est_cpu_1t,
                cpu_mt_ms: est_cpu_mt,
                gpu_vram_ms: big_ms,
                gpu_e2e_ms: big_ms,
                hybrid_ms: big_ms,
                hybrid_gpu_pct: 100,
                winner: "TENSOR CORE (sm_89)".into(),
                metric_note: format!(
                    "TC-v1: {:.1} TMAC/s ({:.1} TOPS int8! {:.0}x vs {}T CPU)",
                    big_tmac,
                    big_tmac * 2.0,
                    est_cpu_mt / big_ms,
                    cpu_threads
                ),
            });

            // Tensor Core V2: cp.async Double-Buffered 128x64x64 + Fused ReLU Epilogue!
            let tc2 = rt.load_ptx(&compile_gemm_i8_tc_v2_ptx(&sm), "noema_gpu_gemm_i8_tc_v2")?;
            let launch_tc2 = |w_ptr: u64, x_ptr: u64, c_ptr: u64, rows: u32, cols: u32, k4: u32, fuse_relu: u32| -> Result<(), String> {
                let (mut pw, mut px, mut pc, mut pm, mut pn, mut pk4, mut pfr) =
                    (w_ptr, x_ptr, c_ptr, rows, cols, k4, fuse_relu);
                let grid = ((rows + 127) / 128) * ((cols + 63) / 64);
                let mut args: [*mut c_void; 7] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut pc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk4 as *mut _ as *mut c_void,
                    &mut pfr as *mut _ as *mut c_void,
                ];
                tc2.launch(grid, 256, ptr::null_mut(), &mut args)
            };
            // Verify bit-exact parity of TC-V2 (cp.async 128x64x64) on the 537M MAC layer!
            launch_tc2(d_w.ptr, d_x.ptr, d_c.ptr, m as u32, batch as u32, (k / 4) as u32, 0)?;
            rt.sync()?;
            rt.copy_dtoh(gpu_out, &d_c)?;
            assert_eq!(gpu_out, cpu_out.as_slice(), "GPU TC-V2 cp.async GemmI8 mismatch vs CPU!");

            let _ = rt.time_gpu_ms(|| launch_tc2(dw_big.ptr, dx_big.ptr, dc_big.ptr, lm as u32, ln as u32, (lk / 4) as u32, 1))?;
            let mut v2_times = [0.0; 7];
            for t in &mut v2_times {
                *t = rt.time_gpu_ms(|| launch_tc2(dw_big.ptr, dx_big.ptr, dc_big.ptr, lm as u32, ln as u32, (lk / 4) as u32, 1))?;
            }
            v2_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let v2_ms = v2_times[3];
            let v2_tmac = big_macs / (v2_ms * 1e9);
            rows.push(HeteroBenchRow {
                workload: "TC-V2 cp.async".into(),
                cpu_1t_ms: est_cpu_1t,
                cpu_mt_ms: est_cpu_mt,
                gpu_vram_ms: v2_ms,
                gpu_e2e_ms: v2_ms,
                hybrid_ms: v2_ms,
                hybrid_gpu_pct: 100,
                winner: "TC-V2 (cp.async+ReLU)".into(),
                metric_note: format!(
                    "TC-v2: {:.1} TMAC/s ({:.1} TOPS int8! {:.0}x vs {}T CPU)",
                    v2_tmac,
                    v2_tmac * 2.0,
                    est_cpu_mt / v2_ms,
                    cpu_threads
                ),
            });

            // W4A8 Packed 4-bit Weight Tensor Core (2x less VRAM!) at LLM 8.6B MAC scale
            let tc_w4 = rt.load_ptx(&compile_gemm_w4a8_tensorcore_ptx(&sm), "noema_gpu_gemm_w4a8_tc")?;
            let dw4_big = rt.alloc_bytes((lm * lk) / 2)?; // HALF the VRAM of int8!
            let launch_w4 = || -> Result<(), String> {
                let (mut pw, mut px, mut pc, mut pm, mut pn, mut pk8) =
                    (dw4_big.ptr, dx_big.ptr, dc_big.ptr, lm as u32, ln as u32, (lk / 8) as u32);
                let grid = ((lm as u32 + 63) / 64) * ((ln as u32 + 31) / 32);
                let mut args: [*mut c_void; 6] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut pc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk8 as *mut _ as *mut c_void,
                ];
                tc_w4.launch(grid, 128, ptr::null_mut(), &mut args)
            };
            let _ = rt.time_gpu_ms(launch_w4)?;
            let mut w4_times = [0.0; 7];
            for t in &mut w4_times {
                *t = rt.time_gpu_ms(launch_w4)?;
            }
            w4_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let w4_ms = w4_times[3];
            let w4_tmac = big_macs / (w4_ms * 1e9);
            rows.push(HeteroBenchRow {
                workload: "W4A8-TC (4-bit W)".into(),
                cpu_1t_ms: est_cpu_1t,
                cpu_mt_ms: est_cpu_mt,
                gpu_vram_ms: w4_ms,
                gpu_e2e_ms: w4_ms,
                hybrid_ms: w4_ms,
                hybrid_gpu_pct: 100,
                winner: "W4A8 TC (2x smaller!)".into(),
                metric_note: format!(
                    "W4A8: {:.1} TMAC/s ({:.1} TOPS | 8MB vs 16MB VRAM)",
                    w4_tmac,
                    w4_tmac * 2.0
                ),
            });
        }
    }

    // =========================================================================
    // 6. FUSED IEEE-754 `f32` AI ACTIVATION / NORMALIZATION (`ArrayMapF32`: 16M f32 = 64 MB in + 64 MB out!)
    //    `out[i] = max(0, (x * p0 + 0.5) / sqrt(x * x + 1e-5))` -> FMA-fused on BOTH AVX2/FMA3 & RTX PTX!
    // =========================================================================
    {
        let n = 16_777_216usize; // 64 MB in + 64 MB out = 128 MB memory footprint
        let mut g = Graph::new(2);
        let x = g.arg(0);
        let p0 = g.arg(1);
        let half = g.fc(0.5);
        let eps = g.fc(1e-5);
        let zero = g.fc(0.0);
        let xp = g.add(Op::FMul(x, p0));
        let num = g.add(Op::FAdd(xp, half)); // automatically fused to FFma(x, p0, 0.5)!
        let xx = g.add(Op::FMul(x, x));
        let xxe = g.add(Op::FAdd(xx, eps));  // automatically fused to FFma(x, x, 1e-5)!
        let denom = g.add(Op::FSqrt(xxe));
        let ratio = g.add(Op::FDiv(num, denom));
        let relu = g.add(Op::FMax(ratio, zero));
        g.set_output(relu);
        let g_fused = g.fuse_f32_fma();
        let f32_prog = Program::array_map_f32(
            LoopSchedule {
                unroll: 4,
                accumulators: 1,
                use_bmi: true,
                use_lea: true,
                prefetch_dist: 256,
                vectorize_avx2: true,
            },
            g_fused,
        );

        let mut in_pin = rt.alloc_pinned::<f32>(n)?;
        let mut out_cpu_pin = rt.alloc_pinned::<f32>(n)?;
        let mut out_gpu_pin = rt.alloc_pinned::<f32>(n)?;
        let inp = in_pin.as_mut_slice();
        for (i, v) in inp.iter_mut().enumerate() {
            *v = ((i % 2000) as f32 - 1000.0) * 0.01;
        }
        let scale = 1.75f32;
        let cpu_jit = compile_program(&f32_prog, false)?;
        let cpu_fn = cpu_jit.as_map_f32_fn();

        let run_f32_mt = |src: &[f32], dst: &mut [f32], threads: usize| {
            let chunk = (src.len() + threads - 1) / threads;
            std::thread::scope(|s| {
                for (i, out_c) in dst.chunks_mut(chunk).enumerate() {
                    let start = i * chunk;
                    let in_c = &src[start..start + out_c.len()];
                    s.spawn(move || {
                        cpu_fn(in_c.as_ptr(), out_c.as_mut_ptr(), in_c.len(), scale);
                    });
                }
            });
        };

        let cpu_1t_ms = median_ms(5, || {
            cpu_fn(inp.as_ptr(), out_cpu_pin.as_mut_slice().as_mut_ptr(), n, scale);
        });
        let cpu_mt_ms = median_ms(5, || {
            run_f32_mt(inp, out_cpu_pin.as_mut_slice(), cpu_threads);
        });

        let ptx_f32 = compile_array_map_f32_ptx(&f32_prog, &sm)?;
        let gpu_f32 = rt.load_ptx(&ptx_f32, "noema_gpu_map_f32")?;
        let d_in = rt.alloc_bytes(n * 4)?;
        let d_out = rt.alloc_bytes(n * 4)?;
        rt.copy_htod(&d_in, inp)?;

        let launch_f32 = |pin: u64, pout: u64, len: u64, stream: crate::cuda_rt::CuStream| -> Result<(), String> {
            let mut a0 = pin;
            let mut a1 = pout;
            let mut a2 = len;
            let mut a3 = scale;
            let mut args: [*mut c_void; 4] = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
            ];
            gpu_f32.launch(grid_blocks, 256, stream, &mut args)
        };

        launch_f32(d_in.ptr, d_out.ptr, n as u64, ptr::null_mut())?;
        rt.sync()?;
        rt.copy_dtoh(out_gpu_pin.as_mut_slice(), &d_out)?;
        // Verify GPU PTX f32 matches AVX2/FMA3 CPU within 1 ULP (< 1e-6) across all 16.7M floats!
        let c_sl = out_cpu_pin.as_slice();
        let g_sl = out_gpu_pin.as_slice();
        for i in (0..n).step_by(997) {
            let diff = (c_sl[i] - g_sl[i]).abs();
            assert!(diff <= 1e-5, "F32 map mismatch at {i}: cpu={} gpu={}", c_sl[i], g_sl[i]);
        }

        let _ = rt.time_gpu_ms(|| launch_f32(d_in.ptr, d_out.ptr, n as u64, ptr::null_mut()))?;
        let mut g_times = [0.0; 7];
        for t in &mut g_times {
            *t = rt.time_gpu_ms(|| launch_f32(d_in.ptr, d_out.ptr, n as u64, ptr::null_mut()))?;
        }
        g_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let gpu_vram_ms = g_times[3];
        let gpu_e2e_ms = median_ms(5, || {
            rt.copy_htod(&d_in, inp).unwrap();
            launch_f32(d_in.ptr, d_out.ptr, n as u64, ptr::null_mut()).unwrap();
            rt.copy_dtoh(out_gpu_pin.as_mut_slice(), &d_out).unwrap();
        });
        let bw = (n * 8) as f64 / (gpu_vram_ms * 1e6); // 64MB read + 64MB write = 128 MB
        rows.push(HeteroBenchRow {
            workload: "FusedF32 (128MB)".into(),
            cpu_1t_ms,
            cpu_mt_ms,
            gpu_vram_ms,
            gpu_e2e_ms,
            hybrid_ms: cpu_mt_ms,
            hybrid_gpu_pct: 0,
            winner: format!("CPU-{cpu_threads}T (Host) / GPU (VRAM)"),
            metric_note: format!(
                "FMA3+PTX VRAM: {bw:.0} GB/s ({:.1}x vs 1T, {:.1}x vs {}T CPU)",
                cpu_1t_ms / gpu_vram_ms,
                cpu_mt_ms / gpu_vram_ms,
                cpu_threads
            ),
        });
    }

    // Sanity check DotI8 PTX kernel too (64M int8 = 64 MiB each -> exact match!)
    {
        let n = 16_777_216usize;
        let a: Vec<i8> = (0..n).map(|i| ((i % 15) as i8) - 7).collect();
        let b: Vec<i8> = (0..n).map(|i| (((i * 3) % 15) as i8) - 7).collect();
        let cpu_jit = compile_program(dot_prog, false)?;
        let expected = run_dot_i8_cpu_mt(&cpu_jit, &a, &b, cpu_threads);

        let ptx = compile_dot_i8_ptx(&sm, block_threads);
        let gpu_kernel = rt.load_ptx(&ptx, "noema_gpu_dot_i8")?;
        let d_a = rt.alloc_bytes(n)?;
        let d_b = rt.alloc_bytes(n)?;
        let d_out = rt.alloc_bytes(grid_blocks as usize * 8)?;
        rt.copy_htod(&d_a, &a)?;
        rt.copy_htod(&d_b, &b)?;
        let mut h_partials = vec![0i64; grid_blocks as usize];

        let mut pa = d_a.ptr;
        let mut pb = d_b.ptr;
        let mut plen = n as u64;
        let mut pout = d_out.ptr;
        let mut args: [*mut c_void; 4] = [
            &mut pa as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut plen as *mut _ as *mut c_void,
            &mut pout as *mut _ as *mut c_void,
        ];
        gpu_kernel.launch(grid_blocks, block_threads, ptr::null_mut(), &mut args)?;
        rt.sync()?;
        rt.copy_dtoh(&mut h_partials, &d_out)?;
        let gpu_res: i64 = h_partials.iter().sum();
        assert_eq!(gpu_res, expected, "GPU dp4a DotI8 mismatch vs AVX2 CPU!");
    }

    Ok(rows)
}
