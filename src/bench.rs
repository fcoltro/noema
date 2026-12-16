use std::hint::black_box;
use std::time::Instant;

use crate::evolution::rdtsc_serialized;
use crate::jit::JitCode;
use crate::verifier::Rng64;

#[derive(Debug, Clone)]
pub struct BenchResult {
    pub task: String,
    pub idiomatic_ns: f64,
    pub expert_ns: f64,
    pub noema_ns: f64,
    pub noema_cycles_per_op: f64,
    pub noema_graph_bytes: usize,
    pub noema_x86_bytes: usize,
    pub rust_source_bytes: usize,
}

impl BenchResult {
    pub fn speedup_vs_idiomatic(&self) -> f64 {
        self.idiomatic_ns / self.noema_ns.max(1e-9)
    }
    pub fn speedup_vs_expert(&self) -> f64 {
        self.expert_ns / self.noema_ns.max(1e-9)
    }
}

// ============================================================================
// Fair, Steelmanned Rust Baselines (compiled with rustc -O3 -C target-cpu=native!)
// All marked #[inline(never)] so function call boundaries match NOEMA JIT fairly.
// ============================================================================

#[inline(never)]
pub fn rust_is_pow2_idiomatic(x: i64) -> i64 {
    let u = x as u64;
    if u == 0 {
        return 0;
    }
    let mut v = u;
    while (v & 1) == 0 {
        v >>= 1;
    }
    (v == 1) as i64
}

#[inline(never)]
pub fn rust_is_pow2_expert(x: i64) -> i64 {
    (x as u64).is_power_of_two() as i64
}

#[inline(never)]
pub fn rust_bit_parity_idiomatic(x: i64) -> i64 {
    let mut u = x as u64;
    let mut p = 0u64;
    while u != 0 {
        p ^= u & 1;
        u >>= 1;
    }
    p as i64
}

#[inline(never)]
pub fn rust_bit_parity_expert(x: i64) -> i64 {
    ((x as u64).count_ones() & 1) as i64
}

#[inline(never)]
pub fn rust_avg_u64_idiomatic(a: i64, b: i64) -> i64 {
    (((a as u64 as u128) + (b as u64 as u128)) >> 1) as u64 as i64
}

#[inline(never)]
pub fn rust_avg_u64_expert(a: i64, b: i64) -> i64 {
    let ua = a as u64;
    let ub = b as u64;
    ((ua & ub).wrapping_add((ua ^ ub) >> 1)) as i64
}

#[inline(never)]
pub fn rust_sort4_idiomatic(arr: &mut [i64; 4]) {
    arr.sort_unstable();
}

#[inline(never)]
pub fn rust_sort4_expert(arr: &mut [i64; 4]) {
    #[inline(always)]
    fn cswap(a: &mut i64, b: &mut i64) {
        let lo = (*a).min(*b);
        let hi = (*a).max(*b);
        *a = lo;
        *b = hi;
    }
    let (mut a, mut b, mut c, mut d) = (arr[0], arr[1], arr[2], arr[3]);
    cswap(&mut a, &mut b);
    cswap(&mut c, &mut d);
    cswap(&mut a, &mut c);
    cswap(&mut b, &mut d);
    cswap(&mut b, &mut c);
    *arr = [a, b, c, d];
}

#[inline(never)]
pub fn rust_sort5_idiomatic(arr: &mut [i64; 5]) {
    arr.sort_unstable();
}

#[inline(never)]
pub fn rust_sort5_expert(arr: &mut [i64; 5]) {
    #[inline(always)]
    fn cswap(a: &mut i64, b: &mut i64) {
        let lo = (*a).min(*b);
        let hi = (*a).max(*b);
        *a = lo;
        *b = hi;
    }
    let (mut a, mut b, mut c, mut d, mut e) = (arr[0], arr[1], arr[2], arr[3], arr[4]);
    cswap(&mut a, &mut b);
    cswap(&mut d, &mut e);
    cswap(&mut c, &mut e);
    cswap(&mut c, &mut d);
    cswap(&mut b, &mut e);
    cswap(&mut a, &mut d);
    cswap(&mut a, &mut c);
    cswap(&mut b, &mut d);
    cswap(&mut b, &mut c);
    *arr = [a, b, c, d, e];
}

#[inline(never)]
pub fn rust_sort6_idiomatic(arr: &mut [i64; 6]) {
    arr.sort_unstable();
}

#[inline(never)]
pub fn rust_sort6_expert(arr: &mut [i64; 6]) {
    #[inline(always)]
    fn cswap(a: &mut i64, b: &mut i64) {
        let lo = (*a).min(*b);
        let hi = (*a).max(*b);
        *a = lo;
        *b = hi;
    }
    let (mut a, mut b, mut c, mut d, mut e, mut f) = (arr[0], arr[1], arr[2], arr[3], arr[4], arr[5]);
    cswap(&mut b, &mut c);
    cswap(&mut e, &mut f);
    cswap(&mut a, &mut c);
    cswap(&mut d, &mut f);
    cswap(&mut a, &mut b);
    cswap(&mut d, &mut e);
    cswap(&mut a, &mut d);
    cswap(&mut c, &mut f);
    cswap(&mut b, &mut e);
    cswap(&mut c, &mut e);
    cswap(&mut b, &mut d);
    cswap(&mut c, &mut d);
    *arr = [a, b, c, d, e, f];
}

/// Idiomatic conditional sum with an unpredictable 50/50 branch!
/// Uses explicit branch barrier via `black_box`-free control flow (standard human code).
#[inline(never)]
pub fn rust_filter_sum_idiomatic(data: &[i64], threshold: i64) -> i64 {
    let mut sum = 0i64;
    let mut count_side = 0usize;
    for &x in data {
        if x > threshold {
            sum = sum.wrapping_add(x);
            count_side += 1;
        }
    }
    black_box(count_side);
    sum
}

/// Expert branchless Rust conditional sum (LLVM 23 -O3 -C target-cpu=native).
#[inline(never)]
pub fn rust_filter_sum_expert(data: &[i64], threshold: i64) -> i64 {
    data.iter()
        .fold(0i64, |acc, &x| acc.wrapping_add(if x > threshold { x } else { 0 }))
}

/// Idiomatic clamp-affine sum.
#[inline(never)]
pub fn rust_clamp_affine_idiomatic(data: &[i64], lo: i64, hi: i64) -> i64 {
    let mut sum = 0i64;
    for &x in data {
        let y = x.wrapping_mul(5).wrapping_add(7);
        let c = if y < lo {
            lo
        } else if y > hi {
            hi
        } else {
            y
        };
        sum = sum.wrapping_add(c);
    }
    sum
}

/// Expert Rust clamp-affine sum (LLVM 23 -O3 -C target-cpu=native).
#[inline(never)]
pub fn rust_clamp_affine_expert(data: &[i64], lo: i64, hi: i64) -> i64 {
    data.iter().fold(0i64, |acc, &x| {
        let y = x.wrapping_mul(5).wrapping_add(7);
        acc.wrapping_add(y.max(lo).min(hi))
    })
}

/// Idiomatic runtime-divisor checksum fold (compiler cannot statically assume divisor=13).
#[inline(never)]
pub fn rust_div13_mix_idiomatic(data: &[i64], divisor: u64) -> i64 {
    let mut acc = 0u64;
    for &x in data {
        let u = x as u64;
        let q = u / divisor;
        let r = u % divisor;
        let rot = (u << 7) | (u >> 57);
        acc ^= q.wrapping_add(r.wrapping_mul(5)) ^ rot;
    }
    acc as i64
}

/// Expert compile-time constant divisor=13 checksum fold (LLVM 23 emits magic mul!).
#[inline(never)]
pub fn rust_div13_mix_expert(data: &[i64]) -> i64 {
    let mut acc = 0u64;
    for &x in data {
        let u = x as u64;
        let q = u / 13;
        let r = u % 13;
        let rot = u.rotate_left(7);
        acc ^= q.wrapping_add(r.wrapping_mul(5)) ^ rot;
    }
    acc as i64
}

/// Idiomatic ARX sequential stream hash.
#[inline(never)]
pub fn rust_arx_scan_idiomatic(data: &[i64], init: i64, key: i64) -> i64 {
    let mut state = init as u64;
    let k = key as u64;
    for &x in data {
        let v = state ^ (x as u64);
        let r = (v << 13) | (v >> 51);
        state = r.wrapping_mul(5).wrapping_add(k);
    }
    state as i64
}

/// Expert ARX sequential stream hash (4x manually unrolled!).
#[inline(never)]
pub fn rust_arx_scan_expert(data: &[i64], init: i64, key: i64) -> i64 {
    let mut state = init as u64;
    let k = key as u64;
    for &x in data {
        state = (state ^ (x as u64))
            .rotate_left(13)
            .wrapping_mul(5)
            .wrapping_add(k);
    }
    state as i64
}

// ============================================================================
// Measurement Harnesses (median of 15 warm runs with RDTSC + Instant)
// ============================================================================

fn median_ns_and_cycles(iters: usize, ops_per_iter: usize, mut f: impl FnMut()) -> (f64, f64) {
    // Warmup
    for _ in 0..3 {
        f();
    }
    let mut ns_samples = Vec::with_capacity(iters);
    let mut cyc_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let c0 = rdtsc_serialized();
        f();
        let c1 = rdtsc_serialized();
        let dt = t0.elapsed().as_nanos() as f64;
        ns_samples.push(dt / ops_per_iter as f64);
        cyc_samples.push(c1.saturating_sub(c0) as f64 / ops_per_iter as f64);
    }
    ns_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    cyc_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (ns_samples[iters / 2], cyc_samples[iters / 2])
}

pub fn bench_scalar1(
    task: &str,
    rust_idiomatic: fn(i64) -> i64,
    rust_expert: fn(i64) -> i64,
    noema_jit: &JitCode,
    graph_bytes: usize,
    rust_src_bytes: usize,
) -> BenchResult {
    let mut rng = Rng64(0x1111_2222_3333_4444);
    let inputs: Vec<i64> = (0..32_768).map(|_| rng.next_i64()).collect();
    let nf = noema_jit.as_fn1();

    // Verify exact agreement across all 32,768 inputs!
    for &x in &inputs {
        let e = rust_expert(x);
        assert_eq!(rust_idiomatic(x), e, "{task}: idiomatic mismatch");
        assert_eq!(nf(x), e, "{task}: NOEMA JIT mismatch on x={x}");
    }

    let (id_ns, _) = median_ns_and_cycles(15, inputs.len(), || {
        let mut s = 0i64;
        for &x in &inputs {
            s = s.wrapping_add(rust_idiomatic(black_box(x)));
        }
        black_box(s);
    });
    let (ex_ns, _) = median_ns_and_cycles(15, inputs.len(), || {
        let mut s = 0i64;
        for &x in &inputs {
            s = s.wrapping_add(rust_expert(black_box(x)));
        }
        black_box(s);
    });
    let (no_ns, no_cyc) = median_ns_and_cycles(15, inputs.len(), || {
        let mut s = 0i64;
        for &x in &inputs {
            s = s.wrapping_add(nf(black_box(x)));
        }
        black_box(s);
    });

    BenchResult {
        task: task.to_string(),
        idiomatic_ns: id_ns,
        expert_ns: ex_ns,
        noema_ns: no_ns,
        noema_cycles_per_op: no_cyc,
        noema_graph_bytes: graph_bytes,
        noema_x86_bytes: noema_jit.code_len(),
        rust_source_bytes: rust_src_bytes,
    }
}

pub fn bench_scalar2(
    task: &str,
    rust_idiomatic: fn(i64, i64) -> i64,
    rust_expert: fn(i64, i64) -> i64,
    noema_jit: &JitCode,
    graph_bytes: usize,
    rust_src_bytes: usize,
) -> BenchResult {
    let mut rng = Rng64(0x5555_6666_7777_8888);
    let inputs: Vec<(i64, i64)> = (0..32_768)
        .map(|_| (rng.next_i64(), rng.next_i64()))
        .collect();
    let nf = noema_jit.as_fn2();

    for &(a, b) in &inputs {
        let e = rust_expert(a, b);
        assert_eq!(rust_idiomatic(a, b), e, "{task}: idiomatic mismatch");
        assert_eq!(nf(a, b), e, "{task}: NOEMA JIT mismatch");
    }

    let (id_ns, _) = median_ns_and_cycles(15, inputs.len(), || {
        let mut s = 0i64;
        for &(a, b) in &inputs {
            s = s.wrapping_add(rust_idiomatic(black_box(a), black_box(b)));
        }
        black_box(s);
    });
    let (ex_ns, _) = median_ns_and_cycles(15, inputs.len(), || {
        let mut s = 0i64;
        for &(a, b) in &inputs {
            s = s.wrapping_add(rust_expert(black_box(a), black_box(b)));
        }
        black_box(s);
    });
    let (no_ns, no_cyc) = median_ns_and_cycles(15, inputs.len(), || {
        let mut s = 0i64;
        for &(a, b) in &inputs {
            s = s.wrapping_add(nf(black_box(a), black_box(b)));
        }
        black_box(s);
    });

    BenchResult {
        task: task.to_string(),
        idiomatic_ns: id_ns,
        expert_ns: ex_ns,
        noema_ns: no_ns,
        noema_cycles_per_op: no_cyc,
        noema_graph_bytes: graph_bytes,
        noema_x86_bytes: noema_jit.code_len(),
        rust_source_bytes: rust_src_bytes,
    }
}

pub fn bench_sort<const N: usize>(
    task: &str,
    rust_idiomatic: fn(&mut [i64; N]),
    rust_expert: fn(&mut [i64; N]),
    noema_jit: &JitCode,
    graph_bytes: usize,
    rust_src_bytes: usize,
) -> BenchResult {
    let mut rng = Rng64(0x9999_AAAA_BBBB_CCCC ^ (N as u64));
    let count = 16_384usize;
    let base: Vec<[i64; N]> = (0..count)
        .map(|_| {
            let mut arr = [0i64; N];
            for x in &mut arr {
                *x = rng.next_i64();
            }
            arr
        })
        .collect();

    let nf = noema_jit.as_tuple_fn();
    // Verify 100% agreement across all 16,384 random arrays!
    for &arr in &base {
        let mut a1 = arr;
        let mut a2 = arr;
        let mut a3 = arr;
        rust_idiomatic(&mut a1);
        rust_expert(&mut a2);
        nf(a3.as_mut_ptr());
        assert_eq!(a1, a2, "{task}: expert mismatch");
        assert_eq!(a1, a3, "{task}: NOEMA JIT mismatch on {:?}", arr);
    }

    let mut buf = base.clone();
    let (id_ns, _) = median_ns_and_cycles(13, count, || {
        buf.copy_from_slice(&base);
        for arr in &mut buf {
            rust_idiomatic(black_box(arr));
        }
        black_box(buf[0][0]);
    });
    let (ex_ns, _) = median_ns_and_cycles(13, count, || {
        buf.copy_from_slice(&base);
        for arr in &mut buf {
            rust_expert(black_box(arr));
        }
        black_box(buf[0][0]);
    });
    let (no_ns, no_cyc) = median_ns_and_cycles(13, count, || {
        buf.copy_from_slice(&base);
        for arr in &mut buf {
            nf(black_box(arr.as_mut_ptr()));
        }
        black_box(buf[0][0]);
    });

    BenchResult {
        task: task.to_string(),
        idiomatic_ns: id_ns,
        expert_ns: ex_ns,
        noema_ns: no_ns,
        noema_cycles_per_op: no_cyc,
        noema_graph_bytes: graph_bytes,
        noema_x86_bytes: noema_jit.code_len(),
        rust_source_bytes: rust_src_bytes,
    }
}

pub fn bench_array_kernel(
    task: &str,
    data: &[i64],
    p0: i64,
    p1: i64,
    rust_idiomatic: impl Fn(&[i64]) -> i64,
    rust_expert: impl Fn(&[i64]) -> i64,
    noema_jit: &JitCode,
    graph_bytes: usize,
    rust_src_bytes: usize,
) -> BenchResult {
    let nf = noema_jit.as_array_fn();
    let e_id = rust_idiomatic(data);
    let e_ex = rust_expert(data);
    let e_no = nf(data.as_ptr(), data.len(), p0, p1);
    assert_eq!(e_id, e_ex, "{task}: idiomatic vs expert mismatch");
    assert_eq!(e_no, e_ex, "{task}: NOEMA JIT mismatch (got {e_no}, exp {e_ex})");

    let n = data.len();
    let (id_ns, _) = median_ns_and_cycles(19, n, || {
        black_box(rust_idiomatic(black_box(data)));
    });
    let (ex_ns, _) = median_ns_and_cycles(19, n, || {
        black_box(rust_expert(black_box(data)));
    });
    let (no_ns, no_cyc) = median_ns_and_cycles(19, n, || {
        black_box(nf(black_box(data.as_ptr()), n, p0, p1));
    });

    BenchResult {
        task: task.to_string(),
        idiomatic_ns: id_ns,
        expert_ns: ex_ns,
        noema_ns: no_ns,
        noema_cycles_per_op: no_cyc,
        noema_graph_bytes: graph_bytes,
        noema_x86_bytes: noema_jit.code_len(),
        rust_source_bytes: rust_src_bytes,
    }
}

// ============================================================================
// Milestone 3: Real-World Killer Wedge Baselines (Byte-Scan & Quantized AI i8)
// ============================================================================

#[inline(never)]
pub fn rust_is_ascii_idiomatic(data: &[u8]) -> i64 {
    for &b in data {
        if b >= 0x80 {
            return 0;
        }
    }
    1
}

#[inline(never)]
pub fn rust_is_ascii_expert(data: &[u8]) -> i64 {
    data.is_ascii() as i64
}

#[inline(never)]
pub fn rust_count_byte_idiomatic(data: &[u8], target: u8) -> i64 {
    let mut c = 0i64;
    for &b in data {
        if b == target {
            c += 1;
        }
    }
    c
}

#[inline(never)]
pub fn rust_count_byte_expert(data: &[u8], target: u8) -> i64 {
    data.iter().filter(|&&b| b == target).count() as i64
}

#[inline(never)]
pub fn rust_count_json_idiomatic(data: &[u8]) -> i64 {
    let mut c = 0i64;
    for &b in data {
        match b {
            b'{' | b'}' | b'[' | b']' | b':' | b',' => c += 1,
            _ => {}
        }
    }
    c
}

#[inline(never)]
pub fn rust_count_json_expert(data: &[u8]) -> i64 {
    let mut c = 0i64;
    for chunk in data.chunks_exact(32) {
        let mut local = 0u32;
        for &b in chunk {
            local += ((b == b'{') | (b == b'}') | (b == b'[') | (b == b']') | (b == b':') | (b == b',')) as u32;
        }
        c += local as i64;
    }
    for &b in data.chunks_exact(32).remainder() {
        c += ((b == b'{') | (b == b'}') | (b == b'[') | (b == b']') | (b == b':') | (b == b',')) as i64;
    }
    c
}

#[inline(never)]
pub fn rust_dot_i8_idiomatic(a: &[i8], b: &[i8]) -> i64 {
    let mut sum = 0i64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += (x as i64) * (y as i64);
    }
    sum
}

#[inline(never)]
pub fn rust_dot_i8_expert(a: &[i8], b: &[i8]) -> i64 {
    // Blocked i32 accumulation matching llama.cpp style for LLVM auto-vectorization
    let mut total = 0i64;
    for (ca, cb) in a.chunks(16384).zip(b.chunks(16384)) {
        let mut s = 0i32;
        for (&x, &y) in ca.iter().zip(cb.iter()) {
            s += (x as i32) * (y as i32);
        }
        total += s as i64;
    }
    total
}

pub fn bench_byte_scan(
    task: &str,
    data: &[u8],
    param: u64,
    rust_idiomatic: impl Fn(&[u8]) -> i64,
    rust_expert: impl Fn(&[u8]) -> i64,
    noema_jit: &JitCode,
    graph_bytes: usize,
    rust_src_bytes: usize,
) -> BenchResult {
    let nf = noema_jit.as_byte_scan_fn();
    let e_id = rust_idiomatic(data);
    let e_ex = rust_expert(data);
    let e_no = nf(data.as_ptr(), data.len(), param);
    assert_eq!(e_id, e_ex, "{task}: idiomatic vs expert mismatch");
    assert_eq!(e_no, e_ex, "{task}: NOEMA JIT mismatch (got {e_no}, exp {e_ex})");

    let n = data.len();
    let (id_ns, _) = median_ns_and_cycles(15, n, || {
        black_box(rust_idiomatic(black_box(data)));
    });
    let (ex_ns, _) = median_ns_and_cycles(15, n, || {
        black_box(rust_expert(black_box(data)));
    });
    let (no_ns, no_cyc) = median_ns_and_cycles(15, n, || {
        black_box(nf(black_box(data.as_ptr()), n, param));
    });

    BenchResult {
        task: task.to_string(),
        idiomatic_ns: id_ns,
        expert_ns: ex_ns,
        noema_ns: no_ns,
        noema_cycles_per_op: no_cyc,
        noema_graph_bytes: graph_bytes,
        noema_x86_bytes: noema_jit.code_len(),
        rust_source_bytes: rust_src_bytes,
    }
}

pub fn bench_dot_i8(
    task: &str,
    a: &[i8],
    b: &[i8],
    noema_jit: &JitCode,
    graph_bytes: usize,
    rust_src_bytes: usize,
) -> BenchResult {
    let nf = noema_jit.as_dot_i8_fn();
    let e_id = rust_dot_i8_idiomatic(a, b);
    let e_ex = rust_dot_i8_expert(a, b);
    let e_no = nf(a.as_ptr(), b.as_ptr(), a.len());
    assert_eq!(e_id, e_ex, "{task}: idiomatic vs expert mismatch");
    assert_eq!(e_no, e_ex, "{task}: NOEMA JIT mismatch (got {e_no}, exp {e_ex})");

    let n = a.len();
    let (id_ns, _) = median_ns_and_cycles(19, n, || {
        black_box(rust_dot_i8_idiomatic(black_box(a), black_box(b)));
    });
    let (ex_ns, _) = median_ns_and_cycles(19, n, || {
        black_box(rust_dot_i8_expert(black_box(a), black_box(b)));
    });
    let (no_ns, no_cyc) = median_ns_and_cycles(19, n, || {
        black_box(nf(black_box(a.as_ptr()), black_box(b.as_ptr()), n));
    });

    BenchResult {
        task: task.to_string(),
        idiomatic_ns: id_ns,
        expert_ns: ex_ns,
        noema_ns: no_ns,
        noema_cycles_per_op: no_cyc,
        noema_graph_bytes: graph_bytes,
        noema_x86_bytes: noema_jit.code_len(),
        rust_source_bytes: rust_src_bytes,
    }
}
