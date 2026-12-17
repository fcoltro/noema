//! Zero-Dependency GGUF v2/v3 Model Loader, BPE/SentencePiece Tokenizer,
//! Grouped-Query Attention (GQA), and Native RTX PTX `Q4_0`/`Q8_0` Streaming LLM Engine!
//!
//! Runs real pretrained open-weight `.gguf` models (Llama, TinyLlama, SmolLM, Stories, Qwen2)
//! natively on CPU or 100% VRAM-resident on NVIDIA GPUs via `nvcuda.dll`/`libcuda.so.1`
//! with ZERO external crates, ZERO CUDA SDK, and ZERO `llama.cpp`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::ptr;
use std::time::Instant;

use crate::cuda_rt::{CudaBuffer, CudaKernel, CudaRuntime};
use crate::verifier::Rng64;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

// =============================================================================
// IEEE-754 Binary16 (f16) <-> f32 exact zero-dependency conversion
// =============================================================================

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16 -> normal f32
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 112;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let rounded = mant + 0x1000;
    if (rounded & 0x0080_0000) != 0 {
        sign | (((new_exp + 1) as u16) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
    }
}

// =============================================================================
// GGUF v2 / v3 Metadata & Tensor Types
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(GgmlType::F32),
            1 => Ok(GgmlType::F16),
            2 => Ok(GgmlType::Q4_0),
            3 => Ok(GgmlType::Q4_1),
            6 => Ok(GgmlType::Q5_0),
            7 => Ok(GgmlType::Q5_1),
            8 => Ok(GgmlType::Q8_0),
            12 => Ok(GgmlType::Q4K),
            13 => Ok(GgmlType::Q5K),
            14 => Ok(GgmlType::Q6K),
            other => Err(format!("unsupported GGML tensor type {other}")),
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::F16 => 1,
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q8_0 => 32,
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => 256,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 => 2,
            GgmlType::Q4_0 => 18,
            GgmlType::Q4_1 => 20,
            GgmlType::Q5_0 => 22,
            GgmlType::Q5_1 => 24,
            GgmlType::Q8_0 => 34,
            GgmlType::Q4K => 144,
            GgmlType::Q5K => 176,
            GgmlType::Q6K => 210,
        }
    }

    pub fn row_bytes(self, cols: usize) -> usize {
        let bs = self.block_size();
        ((cols + bs - 1) / bs) * self.type_size()
    }
}

#[derive(Clone, Debug)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            GgufValue::U8(v) => Some(v as usize),
            GgufValue::U16(v) => Some(v as usize),
            GgufValue::U32(v) => Some(v as usize),
            GgufValue::U64(v) => Some(v as usize),
            GgufValue::I32(v) if v >= 0 => Some(v as usize),
            GgufValue::I64(v) if v >= 0 => Some(v as usize),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            GgufValue::F32(v) => Some(v),
            GgufValue::F64(v) => Some(v as f32),
            GgufValue::U32(v) => Some(v as f32),
            GgufValue::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            GgufValue::Bool(b) => Some(b),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>, // GGML order: dims[0] = cols (inner), dims[1] = rows (outer)
    pub ty: GgmlType,
    pub offset: u64,
}

impl GgufTensorInfo {
    pub fn byte_len(&self) -> usize {
        let cols = self.dims.first().copied().unwrap_or(1) as usize;
        let rows: usize = self.dims.iter().skip(1).map(|&d| d as usize).product::<usize>().max(1);
        rows * self.ty.row_bytes(cols)
    }
}

pub struct GgufFile {
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub data_offset: u64,
    pub path: std::path::PathBuf,
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF: {e}"))?;
    Ok(b[0])
}
fn read_u16<R: Read>(r: &mut R) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF: {e}"))?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF: {e}"))?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF: {e}"))?;
    Ok(u64::from_le_bytes(b))
}
fn read_str<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u64(r)? as usize;
    if len > 64 * 1024 * 1024 {
        return Err(format!("GGUF string length {len} exceeds sanity bound"));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| format!("GGUF str EOF: {e}"))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_value<R: Read>(r: &mut R, ty: u32) -> Result<GgufValue, String> {
    match ty {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_u8(r)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_u16(r)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(r)?))),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::Str(read_str(r)?)),
        9 => {
            let elem_ty = read_u32(r)?;
            let count = read_u64(r)? as usize;
            if count > 4_000_000 {
                return Err(format!("GGUF array count {count} exceeds sanity bound"));
            }
            let mut items = Vec::with_capacity(count);
            for _ in 0..count {
                items.push(read_value(r, elem_ty)?);
            }
            Ok(GgufValue::Array(items))
        }
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(r)?))),
        other => Err(format!("unknown GGUF value type {other}")),
    }
}

impl GgufFile {
    /// Parse a GGUF v2 or v3 model file header, metadata table, and tensor directory.
    pub fn open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let mut r = BufReader::new(f);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| format!("failed reading GGUF magic: {e}"))?;
        if magic != GGUF_MAGIC {
            return Err(format!("not a GGUF file (magic={magic:?})"));
        }
        let version = read_u32(&mut r)?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version {version} (expected 2 or 3)"));
        }
        let tensor_count = read_u64(&mut r)?;
        let kv_count = read_u64(&mut r)?;

        let mut metadata = HashMap::with_capacity(kv_count as usize);
        for _ in 0..kv_count {
            let key = read_str(&mut r)?;
            let vty = read_u32(&mut r)?;
            let val = read_value(&mut r, vty)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = read_str(&mut r)?;
            let ndims = read_u32(&mut r)? as usize;
            let mut dims = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                dims.push(read_u64(&mut r)?);
            }
            let ty_raw = read_u32(&mut r)?;
            let ty = GgmlType::from_u32(ty_raw)?;
            let offset = read_u64(&mut r)?;
            tensors.insert(name.clone(), GgufTensorInfo { name, dims, ty, offset });
        }

        let align = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(32) as u64;
        let cur_pos = r.stream_position().map_err(|e| format!("seek failed: {e}"))?;
        let data_offset = (cur_pos + align - 1) & !(align - 1);

        Ok(Self {
            version,
            metadata,
            tensors,
            data_offset,
            path: path.to_path_buf(),
        })
    }

    pub fn read_tensor_bytes(&self, name: &str) -> Result<(GgufTensorInfo, Vec<u8>), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing GGUF tensor `{name}`"))?
            .clone();
        let nbytes = info.byte_len();
        let mut f = File::open(&self.path).map_err(|e| format!("reopen GGUF failed: {e}"))?;
        f.seek(SeekFrom::Start(self.data_offset + info.offset))
            .map_err(|e| format!("seek tensor `{name}` failed: {e}"))?;
        let mut buf = vec![0u8; nbytes];
        f.read_exact(&mut buf)
            .map_err(|e| format!("read tensor `{name}` ({nbytes}B) failed: {e}"))?;
        Ok((info, buf))
    }
}

// =============================================================================
// Block Quantizers & Dequantizers (Q4_0, Q8_0, F16, F32, Q6_K, Q4_K)
// =============================================================================

/// Quantize a row-major `f32` matrix into exact GGML `Q8_0` blocks (34 bytes per 32 weights).
pub fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let n_blocks = src.len() / 32;
    let mut out = Vec::with_capacity(n_blocks * 34);
    for b in 0..n_blocks {
        let slice = &src[b * 32..b * 32 + 32];
        let mut amax = 0.0f32;
        for &v in slice {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let d_f16 = f32_to_f16(d);
        let d_real = f16_to_f32(d_f16);
        let inv = if d_real > 0.0 { 1.0 / d_real } else { 0.0 };
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in slice {
            let q = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Quantize a row-major `f32` matrix into exact GGML `Q4_0` blocks (18 bytes per 32 weights).
/// Follows official `llama.cpp` split-half layout: low nibble = `0..16`, high nibble = `16..32`.
pub fn quantize_q4_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let n_blocks = src.len() / 32;
    let mut out = Vec::with_capacity(n_blocks * 18);
    for b in 0..n_blocks {
        let slice = &src[b * 32..b * 32 + 32];
        let mut max_v = 0.0f32;
        let mut amax = 0.0f32;
        for &v in slice {
            if v.abs() > amax {
                amax = v.abs();
                max_v = v;
            }
        }
        let d = max_v / -8.0;
        let d_f16 = f32_to_f16(d);
        let d_real = f16_to_f32(d_f16);
        let id = if d_real != 0.0 { 1.0 / d_real } else { 0.0 };
        out.extend_from_slice(&d_f16.to_le_bytes());
        for j in 0..16 {
            let x0 = ((slice[j] * id + 8.5).floor() as i32).clamp(0, 15) as u8;
            let x1 = ((slice[j + 16] * id + 8.5).floor() as i32).clamp(0, 15) as u8;
            out.push(x0 | (x1 << 4));
        }
    }
    out
}

/// Dequantize a single row (or 1D tensor) from any supported `GgmlType` to `f32`.
pub fn dequantize_row_to_f32(ty: GgmlType, bytes: &[u8], n_elems: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_elems];
    match ty {
        GgmlType::F32 => {
            for i in 0..n_elems {
                out[i] = f32::from_le_bytes([
                    bytes[i * 4],
                    bytes[i * 4 + 1],
                    bytes[i * 4 + 2],
                    bytes[i * 4 + 3],
                ]);
            }
        }
        GgmlType::F16 => {
            for i in 0..n_elems {
                let h = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                out[i] = f16_to_f32(h);
            }
        }
        GgmlType::Q8_0 => {
            let n_blocks = n_elems / 32;
            for b in 0..n_blocks {
                let blk = &bytes[b * 34..b * 34 + 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..32 {
                    out[b * 32 + j] = (blk[2 + j] as i8 as f32) * d;
                }
            }
        }
        GgmlType::Q4_0 => {
            let n_blocks = n_elems / 32;
            for b in 0..n_blocks {
                let blk = &bytes[b * 18..b * 18 + 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..16 {
                    let byte = blk[2 + j];
                    let x0 = ((byte & 0x0F) as i32) - 8;
                    let x1 = ((byte >> 4) as i32) - 8;
                    out[b * 32 + j] = (x0 as f32) * d;
                    out[b * 32 + j + 16] = (x1 as f32) * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            let n_blocks = n_elems / 32;
            for b in 0..n_blocks {
                let blk = &bytes[b * 20..b * 20 + 20];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                for j in 0..16 {
                    let byte = blk[4 + j];
                    out[b * 32 + j] = ((byte & 0x0F) as f32) * d + m;
                    out[b * 32 + j + 16] = ((byte >> 4) as f32) * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            let n_blocks = n_elems / 32;
            for b in 0..n_blocks {
                let blk = &bytes[b * 22..b * 22 + 22];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                for j in 0..16 {
                    let byte = blk[6 + j];
                    let xh0 = (((qh >> j) & 1) << 4) as i32;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
                    let x0 = (((byte & 0x0F) as i32) | xh0) - 16;
                    let x1 = (((byte >> 4) as i32) | xh1) - 16;
                    out[b * 32 + j] = (x0 as f32) * d;
                    out[b * 32 + j + 16] = (x1 as f32) * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            let n_blocks = n_elems / 32;
            for b in 0..n_blocks {
                let blk = &bytes[b * 24..b * 24 + 24];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                for j in 0..16 {
                    let byte = blk[8 + j];
                    let xh0 = (((qh >> j) & 1) << 4) as u32;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as u32;
                    let x0 = ((byte & 0x0F) as u32) | xh0;
                    let x1 = ((byte >> 4) as u32) | xh1;
                    out[b * 32 + j] = (x0 as f32) * d + m;
                    out[b * 32 + j + 16] = (x1 as f32) * d + m;
                }
            }
        }
        GgmlType::Q5K => {
            let n_blocks = n_elems / 256;
            for b in 0..n_blocks {
                let blk = &bytes[b * 176..b * 176 + 176];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let get_scale_min = |j: usize| -> (u8, u8) {
                    if j < 4 {
                        (sc[j] & 63, sc[j + 4] & 63)
                    } else {
                        (
                            (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4),
                            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
                        )
                    }
                };
                let mut q_idx = 0usize;
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in (0..256).step_by(64) {
                    let (sc1, m1) = get_scale_min(is);
                    let (sc2, m2) = get_scale_min(is + 1);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    for l in 0..32 {
                        let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[b * 256 + j + l] = d1 * (((qs[q_idx + l] & 0xF) + hi1) as f32) - min1;
                        out[b * 256 + j + 32 + l] = d2 * (((qs[q_idx + l] >> 4) + hi2) as f32) - min2;
                    }
                    q_idx += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6K => {
            let n_blocks = n_elems / 256;
            for b in 0..n_blocks {
                let blk = &bytes[b * 210..b * 210 + 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let scales = &blk[192..208];
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for n in 0..2 {
                    let ql_off = n * 64;
                    let qh_off = n * 32;
                    let sc_off = n * 8;
                    let out_off = b * 256 + n * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[ql_off + l] & 0xF) | (((qh[qh_off + l] >> 0) & 3) << 4)) as i32) - 32;
                        let q2 = (((ql[ql_off + l + 32] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32) - 32;
                        out[out_off + l] = d * (scales[sc_off + is] as i8 as f32) * (q1 as f32);
                        out[out_off + l + 32] = d * (scales[sc_off + is + 2] as i8 as f32) * (q2 as f32);
                        out[out_off + l + 64] = d * (scales[sc_off + is + 4] as i8 as f32) * (q3 as f32);
                        out[out_off + l + 96] = d * (scales[sc_off + is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
        }
        GgmlType::Q4K => {
            let n_blocks = n_elems / 256;
            for b in 0..n_blocks {
                let blk = &bytes[b * 144..b * 144 + 144];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc = &blk[4..16];
                let qs = &blk[16..144];
                let get_scale_min = |j: usize| -> (u8, u8) {
                    if j < 4 {
                        (sc[j] & 63, sc[j + 4] & 63)
                    } else {
                        (
                            (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4),
                            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
                        )
                    }
                };
                let mut q_idx = 0usize;
                let mut is = 0usize;
                for j in (0..256).step_by(64) {
                    let (sc1, m1) = get_scale_min(is);
                    let (sc2, m2) = get_scale_min(is + 1);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    for l in 0..32 {
                        out[b * 256 + j + l] = d1 * ((qs[q_idx + l] & 0xF) as f32) - min1;
                    }
                    for l in 0..32 {
                        out[b * 256 + j + 32 + l] = d2 * ((qs[q_idx + l] >> 4) as f32) - min2;
                    }
                    q_idx += 32;
                    is += 2;
                }
            }
        }
    }
    out
}

// =============================================================================
// GGUF v3 Writer (for self-contained tests & exporting NOEMA models as GGUF!)
// =============================================================================

fn write_gguf_str<W: Write>(w: &mut W, s: &str) -> Result<(), String> {
    let b = s.as_bytes();
    w.write_all(&(b.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(b).map_err(|e| e.to_string())
}

fn write_gguf_val<W: Write>(w: &mut W, v: &GgufValue) -> Result<(), String> {
    match v {
        GgufValue::U32(x) => {
            w.write_all(&4u32.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())
        }
        GgufValue::F32(x) => {
            w.write_all(&6u32.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&x.to_bits().to_le_bytes()).map_err(|e| e.to_string())
        }
        GgufValue::Bool(x) => {
            w.write_all(&7u32.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&[u8::from(*x)]).map_err(|e| e.to_string())
        }
        GgufValue::Str(s) => {
            w.write_all(&8u32.to_le_bytes()).map_err(|e| e.to_string())?;
            write_gguf_str(w, s)
        }
        GgufValue::Array(items) => {
            w.write_all(&9u32.to_le_bytes()).map_err(|e| e.to_string())?;
            let ety: u32 = match items.first() {
                Some(GgufValue::Str(_)) => 8,
                Some(GgufValue::F32(_)) => 6,
                _ => 4,
            };
            w.write_all(&ety.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&(items.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            for item in items {
                match item {
                    GgufValue::Str(s) => write_gguf_str(w, s)?,
                    GgufValue::F32(f) => w.write_all(&f.to_bits().to_le_bytes()).map_err(|e| e.to_string())?,
                    GgufValue::U32(u) => w.write_all(&u.to_le_bytes()).map_err(|e| e.to_string())?,
                    _ => return Err("unsupported GGUF array element in writer".into()),
                }
            }
            Ok(())
        }
        _ => Err("unsupported GGUF value type in writer".into()),
    }
}

/// Write a spec-compliant GGUF v3 binary file with metadata KV pairs and 32-byte aligned tensors.
pub fn write_gguf_v3(
    path: &Path,
    metadata: &[(String, GgufValue)],
    tensors: &[(String, Vec<u64>, GgmlType, Vec<u8>)],
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create GGUF failed: {e}"))?;
    let mut w = BufWriter::new(f);
    w.write_all(&GGUF_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&3u32.to_le_bytes()).map_err(|e| e.to_string())?; // v3
    w.write_all(&(tensors.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(metadata.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;

    for (k, v) in metadata {
        write_gguf_str(&mut w, k)?;
        write_gguf_val(&mut w, v)?;
    }

    let mut cur_off = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (name, dims, ty, data) in tensors {
        write_gguf_str(&mut w, name)?;
        w.write_all(&(dims.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        for &d in dims {
            w.write_all(&d.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        w.write_all(&(*ty as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&cur_off.to_le_bytes()).map_err(|e| e.to_string())?;
        offsets.push(cur_off);
        cur_off = (cur_off + (data.len() as u64) + 31) & !31;
    }

    let pos = w.stream_position().map_err(|e| e.to_string())?;
    let aligned = (pos + 31) & !31;
    if aligned > pos {
        w.write_all(&vec![0u8; (aligned - pos) as usize]).map_err(|e| e.to_string())?;
    }
    let data_base = aligned;
    for ((_, _, _, data), &off) in tensors.iter().zip(offsets.iter()) {
        let now = w.stream_position().map_err(|e| e.to_string())?;
        let target = data_base + off;
        if target > now {
            w.write_all(&vec![0u8; (target - now) as usize]).map_err(|e| e.to_string())?;
        }
        w.write_all(data).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

// =============================================================================
// Zero-Dependency BPE / SentencePiece Tokenizer
// =============================================================================

#[derive(Clone, Debug)]
pub struct GgufTokenizer {
    pub vocab: Vec<String>,
    pub scores: Vec<f32>,
    pub token_to_id: HashMap<String, usize>,
    pub merges: HashMap<(String, String), usize>,
    pub is_gpt2_bpe: bool,
    pub bos_id: usize,
    pub eos_id: usize,
    pub add_bos: bool,
    gpt2_b2u: [char; 256],
    gpt2_u2b: HashMap<char, u8>,
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    for b in 33u32..=126 { bs.push(b); }
    for b in 161u32..=172 { bs.push(b); }
    for b in 174u32..=255 { bs.push(b); }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap_or('?');
        b2u[b as usize] = ch;
        u2b.insert(ch, b as u8);
    }
    (b2u, u2b)
}

impl GgufTokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let vocab: Vec<String> = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(GgufValue::Array(arr)) => arr
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect(),
            _ => return Err("GGUF missing `tokenizer.ggml.tokens`".into()),
        };
        let scores: Vec<f32> = match gguf.metadata.get("tokenizer.ggml.scores") {
            Some(GgufValue::Array(arr)) => arr.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect(),
            _ => vec![0.0; vocab.len()],
        };
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, t) in vocab.iter().enumerate() {
            token_to_id.entry(t.clone()).or_insert(i);
        }
        let mut merges = HashMap::new();
        if let Some(GgufValue::Array(arr)) = gguf.metadata.get("tokenizer.ggml.merges") {
            for (rank, v) in arr.iter().enumerate() {
                if let Some(s) = v.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }
        let model_kind = gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("llama");
        let is_gpt2_bpe = model_kind == "gpt2" || !merges.is_empty();
        let bos_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(1);
        let eos_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(2);
        let add_bos = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(!is_gpt2_bpe);
        let (gpt2_b2u, gpt2_u2b) = build_gpt2_byte_tables();

        Ok(Self {
            vocab,
            scores,
            token_to_id,
            merges,
            is_gpt2_bpe,
            bos_id,
            eos_id,
            add_bos,
            gpt2_b2u,
            gpt2_u2b,
        })
    }

    /// Check if `id` is an EOS / chat-turn stop token (`eos_id`, `<|im_end|>`, `<|endoftext|>`, `</s>`).
    pub fn is_stop_token(&self, id: usize) -> bool {
        if id == self.eos_id {
            return true;
        }
        matches!(
            self.vocab.get(id).map(|s| s.as_str()),
            Some("<|im_end|>" | "<|endoftext|>" | "<|eot_id|>" | "</s>")
        )
    }

    /// Encode a single plain-text chunk via byte-level GPT-2 BPE with merge-rank priority.
    fn encode_bpe_chunk(&self, chunk: &str, out: &mut Vec<usize>) {
        if chunk.is_empty() {
            return;
        }
        let mut syms: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.gpt2_b2u[b as usize].to_string())
            .collect();
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else { break };
            let merged = format!("{}{}", syms[idx], syms[idx + 1]);
            syms[idx] = merged;
            syms.remove(idx + 1);
        }
        for s in syms {
            if let Some(&id) = self.token_to_id.get(&s) {
                out.push(id);
            }
        }
    }

    /// Qwen2 / GPT-2 pre-tokenizer: splits digits individually (`0`..`9`), isolates newlines,
    /// and keeps a single leading space attached to letters/punctuation (matching Qwen2 BPE!).
    fn split_gpt2_chunks<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut chunks = Vec::new();
        let mut i = 0;
        while i < n {
            let b = bytes[i];
            if b.is_ascii_digit() {
                chunks.push(&text[i..i + 1]);
                i += 1;
                continue;
            }
            if b == b'\r' || b == b'\n' {
                let start = i;
                while i < n && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                    i += 1;
                }
                chunks.push(&text[start..i]);
                continue;
            }
            if b == b' ' && i + 1 < n {
                let next = bytes[i + 1];
                if next.is_ascii_alphabetic() || next >= 0x80 {
                    let start = i;
                    i += 1;
                    while i < n && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                        i += 1;
                    }
                    chunks.push(&text[start..i]);
                    continue;
                } else if !next.is_ascii_whitespace() && !next.is_ascii_digit() {
                    let start = i;
                    i += 1;
                    while i < n
                        && !bytes[i].is_ascii_whitespace()
                        && !bytes[i].is_ascii_alphanumeric()
                        && bytes[i] < 0x80
                    {
                        i += 1;
                    }
                    chunks.push(&text[start..i]);
                    continue;
                }
            }
            if b.is_ascii_alphabetic() || b >= 0x80 {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                    i += 1;
                }
                chunks.push(&text[start..i]);
                continue;
            }
            if b == b' ' || b == b'\t' {
                let start = i;
                while i < n && (bytes[i] == b' ' || bytes[i] == b'\t') {
                    i += 1;
                }
                chunks.push(&text[start..i]);
                continue;
            }
            let start = i;
            while i < n
                && !bytes[i].is_ascii_whitespace()
                && !bytes[i].is_ascii_alphanumeric()
                && bytes[i] < 0x80
            {
                i += 1;
            }
            chunks.push(&text[start..i]);
        }
        chunks
    }

    /// Encode UTF-8 text into model token IDs using SentencePiece or GPT-2/Qwen2 BPE
    /// with full special-token recognition (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, etc.).
    pub fn encode(&self, text: &str, prepend_bos: bool) -> Vec<usize> {
        let mut out = Vec::new();
        if prepend_bos && self.add_bos && self.bos_id < self.vocab.len() {
            out.push(self.bos_id);
        }
        if text.is_empty() {
            return out;
        }
        if self.is_gpt2_bpe {
            const SPECIALS: &[&str] = &[
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
                "<|eot_id|>",
                "<|begin_of_text|>",
                "<|fim_prefix|>",
                "<|fim_middle|>",
                "<|fim_suffix|>",
            ];
            let active_specials: Vec<(&str, usize)> = SPECIALS
                .iter()
                .filter_map(|&s| self.token_to_id.get(s).map(|&id| (s, id)))
                .collect();

            let mut rest = text;
            while !rest.is_empty() {
                let mut earliest: Option<(usize, &str, usize)> = None;
                for &(sp, id) in &active_specials {
                    if let Some(pos) = rest.find(sp) {
                        if earliest.map_or(true, |(ep, _, _)| pos < ep) {
                            earliest = Some((pos, sp, id));
                        }
                    }
                }
                match earliest {
                    Some((pos, sp, id)) => {
                        if pos > 0 {
                            for chunk in self.split_gpt2_chunks(&rest[..pos]) {
                                self.encode_bpe_chunk(chunk, &mut out);
                            }
                        }
                        out.push(id);
                        rest = &rest[pos + sp.len()..];
                    }
                    None => {
                        for chunk in self.split_gpt2_chunks(rest) {
                            self.encode_bpe_chunk(chunk, &mut out);
                        }
                        break;
                    }
                }
            }
        } else {
            // SentencePiece: prefix with ▁ and replace ASCII spaces with ▁
            let normalized = if text.starts_with(' ') {
                text.replace(' ', "\u{2581}")
            } else {
                format!("\u{2581}{}", text.replace(' ', "\u{2581}"))
            };
            let mut ids = Vec::new();
            for ch in normalized.chars() {
                let s = ch.to_string();
                if let Some(&id) = self.token_to_id.get(&s) {
                    ids.push(id);
                } else {
                    for b in s.as_bytes() {
                        let byte_tok = format!("<0x{b:02X}>");
                        if let Some(&bid) = self.token_to_id.get(&byte_tok) {
                            ids.push(bid);
                        }
                    }
                }
            }
            loop {
                let mut best_score = f32::NEG_INFINITY;
                let mut best_id = 0usize;
                let mut best_pos = None;
                for i in 0..ids.len().saturating_sub(1) {
                    let cand = format!("{}{}", self.vocab[ids[i]], self.vocab[ids[i + 1]]);
                    if let Some(&cid) = self.token_to_id.get(&cand) {
                        let sc = self.scores.get(cid).copied().unwrap_or(0.0);
                        if sc > best_score {
                            best_score = sc;
                            best_id = cid;
                            best_pos = Some(i);
                        }
                    }
                }
                let Some(pos) = best_pos else { break };
                ids[pos] = best_id;
                ids.remove(pos + 1);
            }
            out.extend(ids);
        }
        out
    }

    /// Decode a single token ID into printable UTF-8 text.
    pub fn decode_token(&self, id: usize) -> String {
        let Some(tok) = self.vocab.get(id) else {
            return String::new();
        };
        if self.is_gpt2_bpe {
            let mut bytes = Vec::with_capacity(tok.len());
            for ch in tok.chars() {
                if let Some(&b) = self.gpt2_u2b.get(&ch) {
                    bytes.push(b);
                } else {
                    bytes.extend_from_slice(ch.to_string().as_bytes());
                }
            }
            String::from_utf8_lossy(&bytes).into_owned()
        } else {
            if tok.starts_with("<0x") && tok.ends_with('>') && tok.len() == 6 {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    return String::from_utf8_lossy(&[b]).into_owned();
                }
            }
            tok.replace('\u{2581}', " ")
        }
    }
}

// =============================================================================
// GGUF Transformer Model (Supports GQA, Llama & Qwen2, Q4_0 / Q8_0 / F16 / F32!)
// =============================================================================

#[derive(Clone, Debug)]
pub struct GgufModelConfig {
    pub arch: String,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub neox_rope: bool,
}

#[derive(Clone)]
pub struct QuantWeight {
    pub rows: usize,
    pub cols: usize,
    pub ty: GgmlType, // normalized to Q4_0, Q8_0, or F32
    pub bytes: Vec<u8>,
}

impl QuantWeight {
    fn from_gguf_tensor(info: GgufTensorInfo, raw: Vec<u8>) -> Self {
        let cols = info.dims[0] as usize;
        let rows = info.dims.get(1).copied().unwrap_or(1) as usize;
        match info.ty {
            GgmlType::Q4_0 | GgmlType::Q8_0 | GgmlType::F32 => Self { rows, cols, ty: info.ty, bytes: raw },
            // Normalize F16 / Q4_K / Q6_K matrices cleanly into Q8_0 for fast native GPU/CPU GEMV!
            other => {
                let row_b = other.row_bytes(cols);
                let mut q8 = Vec::with_capacity(rows * GgmlType::Q8_0.row_bytes(cols));
                for r in 0..rows {
                    let f32_row = dequantize_row_to_f32(other, &raw[r * row_b..(r + 1) * row_b], cols);
                    if cols % 32 == 0 {
                        q8.extend_from_slice(&quantize_q8_0(&f32_row));
                    } else {
                        for v in f32_row {
                            q8.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                }
                let final_ty = if cols % 32 == 0 { GgmlType::Q8_0 } else { GgmlType::F32 };
                Self { rows, cols, ty: final_ty, bytes: q8 }
            }
        }
    }
}

pub struct GgufLayer {
    pub rms_att: Vec<f32>,
    pub rms_ffn: Vec<f32>,
    pub wq: QuantWeight,
    pub wk: QuantWeight,
    pub wv: QuantWeight,
    pub wo: QuantWeight,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub w_gate: QuantWeight,
    pub w_up: QuantWeight,
    pub w_down: QuantWeight,
}

pub struct GgufModel {
    pub cfg: GgufModelConfig,
    pub tokenizer: GgufTokenizer,
    pub token_emb: Vec<f32>, // [vocab_size, dim]
    pub layers: Vec<GgufLayer>,
    pub rms_final: Vec<f32>,
    pub lm_head: QuantWeight, // [vocab_size, dim]
}

impl GgufModel {
    pub fn load(path: &Path, max_ctx_cap: usize) -> Result<Self, String> {
        let gguf = GgufFile::open(path)?;
        let tokenizer = GgufTokenizer::from_gguf(&gguf)?;
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
            .to_string();
        let meta_usize = |suffix: &str| -> Option<usize> {
            gguf.metadata.get(&format!("{arch}.{suffix}")).and_then(|v| v.as_usize())
        };
        let meta_f32 = |suffix: &str| -> Option<f32> {
            gguf.metadata.get(&format!("{arch}.{suffix}")).and_then(|v| v.as_f32())
        };

        let dim = meta_usize("embedding_length").ok_or("missing embedding_length")?;
        let hidden_dim = meta_usize("feed_forward_length").ok_or("missing feed_forward_length")?;
        let n_layers = meta_usize("block_count").ok_or("missing block_count")?;
        let n_heads = meta_usize("attention.head_count").ok_or("missing attention.head_count")?;
        let n_kv_heads = meta_usize("attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = meta_usize("attention.key_length").unwrap_or(dim / n_heads);
        let max_seq_len = meta_usize("context_length").unwrap_or(512).min(max_ctx_cap);
        let rms_eps = meta_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_theta = meta_f32("rope.freq_base").unwrap_or(10_000.0);
        let neox_rope = matches!(arch.as_str(), "qwen2" | "phi3" | "gemma" | "gemma2" | "stablelm");

        let (emb_info, emb_raw) = gguf.read_tensor_bytes("token_embd.weight")?;
        let vocab_size = emb_info.dims.get(1).copied().unwrap_or(tokenizer.vocab.len() as u64) as usize;
        let row_b = emb_info.ty.row_bytes(dim);
        let mut token_emb = Vec::with_capacity(vocab_size * dim);
        for r in 0..vocab_size {
            token_emb.extend_from_slice(&dequantize_row_to_f32(
                emb_info.ty,
                &emb_raw[r * row_b..(r + 1) * row_b],
                dim,
            ));
        }

        let load_f32_vec = |name: &str| -> Result<Vec<f32>, String> {
            let (info, raw) = gguf.read_tensor_bytes(name)?;
            let n = info.dims[0] as usize;
            Ok(dequantize_row_to_f32(info.ty, &raw, n))
        };
        let load_opt_f32_vec = |name: &str| -> Option<Vec<f32>> {
            if !gguf.tensors.contains_key(name) {
                return None;
            }
            load_f32_vec(name).ok()
        };
        let load_mat = |name: &str| -> Result<QuantWeight, String> {
            let (info, raw) = gguf.read_tensor_bytes(name)?;
            Ok(QuantWeight::from_gguf_tensor(info, raw))
        };

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            layers.push(GgufLayer {
                rms_att: load_f32_vec(&format!("blk.{l}.attn_norm.weight"))?,
                rms_ffn: load_f32_vec(&format!("blk.{l}.ffn_norm.weight"))?,
                wq: load_mat(&format!("blk.{l}.attn_q.weight"))?,
                wk: load_mat(&format!("blk.{l}.attn_k.weight"))?,
                wv: load_mat(&format!("blk.{l}.attn_v.weight"))?,
                wo: load_mat(&format!("blk.{l}.attn_output.weight"))?,
                bq: load_opt_f32_vec(&format!("blk.{l}.attn_q.bias")),
                bk: load_opt_f32_vec(&format!("blk.{l}.attn_k.bias")),
                bv: load_opt_f32_vec(&format!("blk.{l}.attn_v.bias")),
                w_gate: load_mat(&format!("blk.{l}.ffn_gate.weight"))?,
                w_up: load_mat(&format!("blk.{l}.ffn_up.weight"))?,
                w_down: load_mat(&format!("blk.{l}.ffn_down.weight"))?,
            });
        }
        let rms_final = load_f32_vec("output_norm.weight")?;
        let lm_head = if gguf.tensors.contains_key("output.weight") {
            load_mat("output.weight")?
        } else {
            // Tied input/output embeddings!
            QuantWeight::from_gguf_tensor(emb_info, emb_raw)
        };

        Ok(Self {
            cfg: GgufModelConfig {
                arch,
                dim,
                hidden_dim,
                n_layers,
                n_heads,
                n_kv_heads,
                head_dim,
                vocab_size,
                max_seq_len,
                rms_eps,
                rope_theta,
                neox_rope,
            },
            tokenizer,
            token_emb,
            layers,
            rms_final,
            lm_head,
        })
    }
}

// =============================================================================
// CPU Multi-Core Reference & Fallback Engine (Q4_0 / Q8_0 / F32 + GQA + RoPE)
// =============================================================================

fn cpu_gemv_quant(w: &QuantWeight, x: &[f32], bias: Option<&[f32]>, out: &mut [f32], add_res: bool) {
    let rows = w.rows;
    let cols = w.cols;
    let row_bytes = w.ty.row_bytes(cols);
    let threads = std::thread::available_parallelism().map(|n| n.get().min(12)).unwrap_or(4);
    let eval_chunk = |r0: usize, out_slice: &mut [f32]| {
        for (dr, dst) in out_slice.iter_mut().enumerate() {
            let r = r0 + dr;
            let row = &w.bytes[r * row_bytes..(r + 1) * row_bytes];
            let mut sum = 0.0f32;
            match w.ty {
                GgmlType::Q4_0 => {
                    let nb = cols / 32;
                    for b in 0..nb {
                        let blk = &row[b * 18..b * 18 + 18];
                        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        let xb = &x[b * 32..b * 32 + 32];
                        let mut bsum = 0.0f32;
                        for j in 0..16 {
                            let byte = blk[2 + j];
                            let q0 = ((byte & 0x0F) as i32) - 8;
                            let q1 = ((byte >> 4) as i32) - 8;
                            bsum += (q0 as f32) * xb[j] + (q1 as f32) * xb[j + 16];
                        }
                        sum += bsum * d;
                    }
                }
                GgmlType::Q8_0 => {
                    let nb = cols / 32;
                    for b in 0..nb {
                        let blk = &row[b * 34..b * 34 + 34];
                        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        let xb = &x[b * 32..b * 32 + 32];
                        let mut bsum = 0.0f32;
                        for j in 0..32 {
                            bsum += (blk[2 + j] as i8 as f32) * xb[j];
                        }
                        sum += bsum * d;
                    }
                }
                GgmlType::F32 => {
                    for c in 0..cols {
                        let wv = f32::from_le_bytes([
                            row[c * 4],
                            row[c * 4 + 1],
                            row[c * 4 + 2],
                            row[c * 4 + 3],
                        ]);
                        sum += wv * x[c];
                    }
                }
                _ => {}
            }
            if let Some(bvec) = bias {
                sum += bvec[r];
            }
            if add_res {
                *dst += sum;
            } else {
                *dst = sum;
            }
        }
    };

    if rows < 256 || threads <= 1 {
        eval_chunk(0, &mut out[..rows]);
    } else {
        let chunk = (rows + threads - 1) / threads;
        std::thread::scope(|s| {
            let mut rem = &mut out[..rows];
            let mut r0 = 0usize;
            while !rem.is_empty() {
                let take = chunk.min(rem.len());
                let (head, tail) = rem.split_at_mut(take);
                let start = r0;
                s.spawn(move || eval_chunk(start, head));
                r0 += take;
                rem = tail;
            }
        });
    }
}

pub struct CpuGgufRunner<'a> {
    model: &'a GgufModel,
    k_cache: Vec<f32>, // [n_layers, max_seq_len, kv_dim]
    v_cache: Vec<f32>,
}

impl<'a> CpuGgufRunner<'a> {
    pub fn new(model: &'a GgufModel) -> Self {
        let c = &model.cfg;
        let kv_dim = c.n_kv_heads * c.head_dim;
        Self {
            model,
            k_cache: vec![0.0f32; c.n_layers * c.max_seq_len * kv_dim],
            v_cache: vec![0.0f32; c.n_layers * c.max_seq_len * kv_dim],
        }
    }

    pub fn forward_token(&mut self, token: usize, pos: usize) -> Vec<f32> {
        let c = &self.model.cfg;
        let kv_dim = c.n_kv_heads * c.head_dim;
        let q_dim = c.n_heads * c.head_dim;
        let kv_mul = c.n_heads / c.n_kv_heads;

        let mut x = self.model.token_emb[token * c.dim..(token + 1) * c.dim].to_vec();
        let mut xb = vec![0.0f32; c.dim];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut att_out = vec![0.0f32; q_dim];
        let mut h_gate = vec![0.0f32; c.hidden_dim];
        let mut h_up = vec![0.0f32; c.hidden_dim];
        let mut scores = vec![0.0f32; c.max_seq_len];

        for l in 0..c.n_layers {
            let layer = &self.model.layers[l];
            // RMSNorm
            let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (c.dim as f32);
            let inv = 1.0 / (ss + c.rms_eps).sqrt();
            for i in 0..c.dim {
                xb[i] = x[i] * inv * layer.rms_att[i];
            }

            cpu_gemv_quant(&layer.wq, &xb, layer.bq.as_deref(), &mut q, false);
            cpu_gemv_quant(&layer.wk, &xb, layer.bk.as_deref(), &mut k, false);
            cpu_gemv_quant(&layer.wv, &xb, layer.bv.as_deref(), &mut v, false);

            // RoPE (Llama interleaved OR Qwen2/NeoX split-half!)
            let half = c.head_dim / 2;
            for h in 0..c.n_heads {
                for i in 0..half {
                    let freq = c.rope_theta.powf(-2.0 * (i as f32) / (c.head_dim as f32));
                    let ang = (pos as f32) * freq;
                    let (sv, cv) = ang.sin_cos();
                    let (i0, i1) = if c.neox_rope {
                        (h * c.head_dim + i, h * c.head_dim + i + half)
                    } else {
                        (h * c.head_dim + 2 * i, h * c.head_dim + 2 * i + 1)
                    };
                    let (q0, q1) = (q[i0], q[i1]);
                    q[i0] = q0 * cv - q1 * sv;
                    q[i1] = q0 * sv + q1 * cv;
                }
            }
            for h in 0..c.n_kv_heads {
                for i in 0..half {
                    let freq = c.rope_theta.powf(-2.0 * (i as f32) / (c.head_dim as f32));
                    let ang = (pos as f32) * freq;
                    let (sv, cv) = ang.sin_cos();
                    let (i0, i1) = if c.neox_rope {
                        (h * c.head_dim + i, h * c.head_dim + i + half)
                    } else {
                        (h * c.head_dim + 2 * i, h * c.head_dim + 2 * i + 1)
                    };
                    let (k0, k1) = (k[i0], k[i1]);
                    k[i0] = k0 * cv - k1 * sv;
                    k[i1] = k0 * sv + k1 * cv;
                }
            }

            // Store KV cache
            let cache_off = (l * c.max_seq_len + pos) * kv_dim;
            self.k_cache[cache_off..cache_off + kv_dim].copy_from_slice(&k);
            self.v_cache[cache_off..cache_off + kv_dim].copy_from_slice(&v);

            // Causal Multi-Head GQA Attention
            let inv_sqrt = 1.0 / (c.head_dim as f32).sqrt();
            let layer_base = l * c.max_seq_len * kv_dim;
            for h in 0..c.n_heads {
                let kvh = h / kv_mul;
                let qh = &q[h * c.head_dim..(h + 1) * c.head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let ko = layer_base + t * kv_dim + kvh * c.head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..c.head_dim {
                        dot += qh[d] * self.k_cache[ko + d];
                    }
                    let sc = dot * inv_sqrt;
                    scores[t] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                for t in 0..=pos {
                    let e = (scores[t] - max_s).exp();
                    scores[t] = e;
                    sum_e += e;
                }
                let inv_e = 1.0 / sum_e;
                let oh = &mut att_out[h * c.head_dim..(h + 1) * c.head_dim];
                oh.fill(0.0);
                for t in 0..=pos {
                    let w = scores[t] * inv_e;
                    let vo = layer_base + t * kv_dim + kvh * c.head_dim;
                    for d in 0..c.head_dim {
                        oh[d] += w * self.v_cache[vo + d];
                    }
                }
            }

            // Output projection + residual
            cpu_gemv_quant(&layer.wo, &att_out, None, &mut x, true);

            // FFN RMSNorm + SwiGLU
            let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (c.dim as f32);
            let inv = 1.0 / (ss + c.rms_eps).sqrt();
            for i in 0..c.dim {
                xb[i] = x[i] * inv * layer.rms_ffn[i];
            }
            cpu_gemv_quant(&layer.w_gate, &xb, None, &mut h_gate, false);
            cpu_gemv_quant(&layer.w_up, &xb, None, &mut h_up, false);
            for i in 0..c.hidden_dim {
                let g = h_gate[i];
                h_gate[i] = (g / (1.0 + (-g).exp())) * h_up[i];
            }
            cpu_gemv_quant(&layer.w_down, &h_gate, None, &mut x, true);
        }

        // Final RMSNorm + LM Head
        let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (c.dim as f32);
        let inv = 1.0 / (ss + c.rms_eps).sqrt();
        for i in 0..c.dim {
            xb[i] = x[i] * inv * self.model.rms_final[i];
        }
        let mut logits = vec![0.0f32; c.vocab_size];
        cpu_gemv_quant(&self.model.lm_head, &xb, None, &mut logits, false);
        logits
    }

    /// Generate a completion on CPU starting at KV position `start_pos`.
    pub fn generate_from_tokens(
        &mut self,
        prompt_tokens: &[usize],
        start_pos: usize,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        stop_substr: Option<&str>,
        rng: &mut Rng64,
    ) -> Result<(String, usize, usize, f64), String> {
        if prompt_tokens.is_empty() {
            return Err("empty prompt tokens".into());
        }
        let max_seq = self.model.cfg.max_seq_len;
        let mut pos = start_pos;
        let mut logits = Vec::new();
        for &tok in prompt_tokens {
            if pos >= max_seq {
                return Err(format!("prompt exceeds max_seq_len={max_seq}"));
            }
            logits = self.forward_token(tok, pos);
            pos += 1;
        }
        let t_gen = Instant::now();
        let mut out_text = String::new();
        let mut generated = 0usize;
        for _ in 0..max_new_tokens {
            if pos >= max_seq {
                break;
            }
            let next_tok = sample_top_p(&logits, temperature, top_p, rng);
            if self.model.tokenizer.is_stop_token(next_tok) {
                break;
            }
            let piece = self.model.tokenizer.decode_token(next_tok);
            out_text.push_str(&piece);
            generated += 1;
            if let Some(sub) = stop_substr {
                if out_text.contains(sub) {
                    break;
                }
            }
            logits = self.forward_token(next_tok, pos);
            pos += 1;
        }
        Ok((out_text, generated, pos, t_gen.elapsed().as_secs_f64().max(1e-6)))
    }
}

// =============================================================================
// Native NVIDIA PTX Kernels for Raw GGUF Q4_0 / Q8_0 / F32 + GQA + NeoX/Llama RoPE!
// =============================================================================

/// Emit a single PTX module containing all 7 VRAM-resident GGUF LLM kernels:
/// 1. `noema_gguf_rmsnorm`      : RMSNorm (f32 -> f32) with configurable epsilon
/// 2. `noema_gguf_gemv_q4_0`    : Warp-cooperative direct `Q4_0` 4-bit nibble unpack GEMV + opt bias/res
/// 3. `noema_gguf_gemv_q8_0`    : Warp-cooperative direct `Q8_0` block-scaled GEMV + opt bias/res
/// 4. `noema_gguf_gemv_f32`     : Warp-cooperative `F32` GEMV + opt bias/res
/// 5. `noema_gguf_rope_kv_gqa`  : Llama or NeoX RoPE + GQA KV-cache write
/// 6. `noema_gguf_attn_gqa`     : Multi-Head Grouped-Query Causal Attention + online softmax
/// 7. `noema_gguf_swiglu`       : Fused `SiLU(gate) * up`
pub fn compile_gguf_gpu_ptx(sm: &str) -> String {
    let mut s = format!(
        "// NOEMA v0.6 Zero-Dep GGUF Q4_0/Q8_0/F32 VRAM-Resident GQA Transformer PTX\n\
         .version 7.8\n\
         .target {sm}\n\
         .address_size 64\n\n"
    );

    // 1. RMSNorm (f32 -> f32, 1 block of 256 threads)
    s.push_str(
        ".visible .entry noema_gguf_rmsnorm(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w,\n\
             .param .u64 p_out,\n\
             .param .u32 p_dim,\n\
             .param .f32 p_eps\n\
         )\n{\n\
             .shared .align 4 .f32 smem[256];\n\
             .reg .u32 %r_tid, %dim, %i, %st;\n\
             .reg .u64 %px, %pw, %pout, %off, %addr, %sm_base, %sm_a, %sm_b;\n\
             .reg .f32 %v, %wv, %acc, %other, %eps, %dimf, %inv;\n\
             .reg .pred %p1, %p2;\n\
             ld.param.u64 %px, [p_x];\n\
             ld.param.u64 %pw, [p_w];\n\
             ld.param.u64 %pout, [p_out];\n\
             ld.param.u32 %dim, [p_dim];\n\
             ld.param.f32 %eps, [p_eps];\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u64 %sm_base, smem;\n\
             mov.f32 %acc, 0f00000000;\n\
             mov.u32 %i, %r_tid;\n\
         L_RN_SUM:\n\
             setp.ge.u32 %p1, %i, %dim;\n\
             @%p1 bra L_RN_RED;\n\
             mul.wide.u32 %off, %i, 4;\n\
             add.u64 %addr, %px, %off;\n\
             ld.global.f32 %v, [%addr];\n\
             fma.rn.f32 %acc, %v, %v, %acc;\n\
             add.u32 %i, %i, 256;\n\
             bra L_RN_SUM;\n\
         L_RN_RED:\n\
             mul.wide.u32 %off, %r_tid, 4;\n\
             add.u64 %sm_a, %sm_base, %off;\n\
             st.shared.f32 [%sm_a], %acc;\n\
             bar.sync 0;\n"
    );
    for step in [128u32, 64, 32, 16, 8, 4, 2, 1] {
        s.push_str(&format!(
            "    setp.lt.u32 %p2, %r_tid, {step};\n\
             @!%p2 bra L_RN_S{step};\n\
             add.u32 %st, %r_tid, {step};\n\
             mul.wide.u32 %off, %st, 4;\n\
             add.u64 %sm_b, %sm_base, %off;\n\
             ld.shared.f32 %other, [%sm_b];\n\
             add.f32 %acc, %acc, %other;\n\
             st.shared.f32 [%sm_a], %acc;\n\
         L_RN_S{step}:\n\
             bar.sync 0;\n"
        ));
    }
    s.push_str(
        "    ld.shared.f32 %acc, [%sm_base];\n\
             cvt.rn.f32.u32 %dimf, %dim;\n\
             div.rn.f32 %acc, %acc, %dimf;\n\
             add.f32 %acc, %acc, %eps;\n\
             rsqrt.approx.f32 %inv, %acc;\n\
             mov.u32 %i, %r_tid;\n\
         L_RN_WR:\n\
             setp.ge.u32 %p1, %i, %dim;\n\
             @%p1 bra L_RN_RET;\n\
             mul.wide.u32 %off, %i, 4;\n\
             add.u64 %addr, %px, %off;\n\
             ld.global.f32 %v, [%addr];\n\
             add.u64 %addr, %pw, %off;\n\
             ld.global.f32 %wv, [%addr];\n\
             mul.f32 %v, %v, %inv;\n\
             mul.f32 %v, %v, %wv;\n\
             add.u64 %addr, %pout, %off;\n\
             st.global.f32 [%addr], %v;\n\
             add.u32 %i, %i, 256;\n\
             bra L_RN_WR;\n\
         L_RN_RET:\n\
             ret;\n\
         }\n\n"
    );

    // 2. Direct Raw GGUF Q4_0 Warp-Cooperative GEMV (18 bytes / 32 weights, ZERO dequant VRAM!)
    s.push_str(
        ".visible .entry noema_gguf_gemv_q4_0(\n\
             .param .u64 p_w,\n\
             .param .u64 p_x,\n\
             .param .u64 p_bias,\n\
             .param .u64 p_out,\n\
             .param .u32 p_rows,\n\
             .param .u32 p_nblocks,\n\
             .param .u32 p_add_res\n\
         )\n{\n\
             .reg .u32 %r_tid, %r_ctaid, %lane, %warp, %row, %rows, %nb, %b, %add_res;\n\
             .reg .u32 %bidx, %sh4, %byte_u32, %nib, %xidx;\n\
             .reg .s32 %qi;\n\
             .reg .b32 %sh_a, %sh_b;\n\
             .reg .b16 %h16;\n\
             .reg .f32 %d, %qf, %xv, %acc, %peer, %bv, %prev;\n\
             .reg .u64 %pw, %px, %pb, %pout, %row_base, %blk_addr, %off, %addr;\n\
             .reg .pred %p_oob, %p_loop, %p_l0, %p_hasb, %p_res;\n\
             ld.param.u64 %pw, [p_w];\n\
             ld.param.u64 %px, [p_x];\n\
             ld.param.u64 %pb, [p_bias];\n\
             ld.param.u64 %pout, [p_out];\n\
             ld.param.u32 %rows, [p_rows];\n\
             ld.param.u32 %nb, [p_nblocks];\n\
             ld.param.u32 %add_res, [p_add_res];\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             and.b32 %lane, %r_tid, 31;\n\
             shr.u32 %warp, %r_tid, 5;\n\
             mad.lo.u32 %row, %r_ctaid, 4, %warp;\n\
             setp.ge.u32 %p_oob, %row, %rows;\n\
             @%p_oob bra L_Q4_RET;\n\
             // row_base = pw + row * nb * 18\n\
             mul.wide.u32 %off, %row, %nb;\n\
             mul.lo.u64 %off, %off, 18;\n\
             add.u64 %row_base, %pw, %off;\n\
             and.b32 %bidx, %lane, 15;\n\
             shr.u32 %sh4, %lane, 4;\n\
             shl.b32 %sh4, %sh4, 2;\n\
             mov.f32 %acc, 0f00000000;\n\
             mov.u32 %b, 0;\n\
         L_Q4_BLK:\n\
             setp.ge.u32 %p_loop, %b, %nb;\n\
             @%p_loop bra L_Q4_RED;\n\
             mul.wide.u32 %off, %b, 18;\n\
             add.u64 %blk_addr, %row_base, %off;\n\
             ld.global.b16 %h16, [%blk_addr];\n\
             cvt.f32.f16 %d, %h16;\n\
             cvt.u64.u32 %off, %bidx;\n\
             add.u64 %addr, %blk_addr, %off;\n\
             ld.global.u8 %byte_u32, [%addr+2];\n\
             shr.u32 %nib, %byte_u32, %sh4;\n\
             and.b32 %nib, %nib, 15;\n\
             mov.b32 %qi, %nib;\n\
             sub.s32 %qi, %qi, 8;\n\
             cvt.rn.f32.s32 %qf, %qi;\n\
             mul.f32 %qf, %qf, %d;\n\
             shl.b32 %xidx, %b, 5;\n\
             add.u32 %xidx, %xidx, %lane;\n\
             mul.wide.u32 %off, %xidx, 4;\n\
             add.u64 %addr, %px, %off;\n\
             ld.global.f32 %xv, [%addr];\n\
             fma.rn.f32 %acc, %qf, %xv, %acc;\n\
             add.u32 %b, %b, 1;\n\
             bra L_Q4_BLK;\n\
         L_Q4_RED:\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 16, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 8, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 4, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 2, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 1, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             setp.eq.u32 %p_l0, %lane, 0;\n\
             @!%p_l0 bra L_Q4_RET;\n\
             setp.ne.u64 %p_hasb, %pb, 0;\n\
             @!%p_hasb bra L_Q4_NB;\n\
             mul.wide.u32 %off, %row, 4;\n\
             add.u64 %addr, %pb, %off;\n\
             ld.global.f32 %bv, [%addr];\n\
             add.f32 %acc, %acc, %bv;\n\
         L_Q4_NB:\n\
             mul.wide.u32 %off, %row, 4;\n\
             add.u64 %addr, %pout, %off;\n\
             setp.ne.u32 %p_res, %add_res, 0;\n\
             @!%p_res bra L_Q4_ST;\n\
             ld.global.f32 %prev, [%addr];\n\
             add.f32 %acc, %acc, %prev;\n\
         L_Q4_ST:\n\
             st.global.f32 [%addr], %acc;\n\
         L_Q4_RET:\n\
             ret;\n\
         }\n\n"
    );

    // 3. Direct Raw GGUF Q8_0 Warp-Cooperative GEMV (34 bytes / 32 weights)
    s.push_str(
        ".visible .entry noema_gguf_gemv_q8_0(\n\
             .param .u64 p_w,\n\
             .param .u64 p_x,\n\
             .param .u64 p_bias,\n\
             .param .u64 p_out,\n\
             .param .u32 p_rows,\n\
             .param .u32 p_nblocks,\n\
             .param .u32 p_add_res\n\
         )\n{\n\
             .reg .u32 %r_tid, %r_ctaid, %lane, %warp, %row, %rows, %nb, %b, %add_res, %xidx;\n\
             .reg .s32 %qi;\n\
             .reg .b32 %sh_a, %sh_b;\n\
             .reg .b16 %h16;\n\
             .reg .f32 %d, %qf, %xv, %acc, %peer, %bv, %prev;\n\
             .reg .u64 %pw, %px, %pb, %pout, %row_base, %blk_addr, %off, %addr;\n\
             .reg .pred %p_oob, %p_loop, %p_l0, %p_hasb, %p_res;\n\
             ld.param.u64 %pw, [p_w];\n\
             ld.param.u64 %px, [p_x];\n\
             ld.param.u64 %pb, [p_bias];\n\
             ld.param.u64 %pout, [p_out];\n\
             ld.param.u32 %rows, [p_rows];\n\
             ld.param.u32 %nb, [p_nblocks];\n\
             ld.param.u32 %add_res, [p_add_res];\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             and.b32 %lane, %r_tid, 31;\n\
             shr.u32 %warp, %r_tid, 5;\n\
             mad.lo.u32 %row, %r_ctaid, 4, %warp;\n\
             setp.ge.u32 %p_oob, %row, %rows;\n\
             @%p_oob bra L_Q8_RET;\n\
             mul.wide.u32 %off, %row, %nb;\n\
             mul.lo.u64 %off, %off, 34;\n\
             add.u64 %row_base, %pw, %off;\n\
             mov.f32 %acc, 0f00000000;\n\
             mov.u32 %b, 0;\n\
         L_Q8_BLK:\n\
             setp.ge.u32 %p_loop, %b, %nb;\n\
             @%p_loop bra L_Q8_RED;\n\
             mul.wide.u32 %off, %b, 34;\n\
             add.u64 %blk_addr, %row_base, %off;\n\
             ld.global.b16 %h16, [%blk_addr];\n\
             cvt.f32.f16 %d, %h16;\n\
             cvt.u64.u32 %off, %lane;\n\
             add.u64 %addr, %blk_addr, %off;\n\
             ld.global.s8 %qi, [%addr+2];\n\
             cvt.rn.f32.s32 %qf, %qi;\n\
             mul.f32 %qf, %qf, %d;\n\
             shl.b32 %xidx, %b, 5;\n\
             add.u32 %xidx, %xidx, %lane;\n\
             mul.wide.u32 %off, %xidx, 4;\n\
             add.u64 %addr, %px, %off;\n\
             ld.global.f32 %xv, [%addr];\n\
             fma.rn.f32 %acc, %qf, %xv, %acc;\n\
             add.u32 %b, %b, 1;\n\
             bra L_Q8_BLK;\n\
         L_Q8_RED:\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 16, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 8, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 4, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 2, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 1, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             setp.eq.u32 %p_l0, %lane, 0;\n\
             @!%p_l0 bra L_Q8_RET;\n\
             setp.ne.u64 %p_hasb, %pb, 0;\n\
             @!%p_hasb bra L_Q8_NB;\n\
             mul.wide.u32 %off, %row, 4;\n\
             add.u64 %addr, %pb, %off;\n\
             ld.global.f32 %bv, [%addr];\n\
             add.f32 %acc, %acc, %bv;\n\
         L_Q8_NB:\n\
             mul.wide.u32 %off, %row, 4;\n\
             add.u64 %addr, %pout, %off;\n\
             setp.ne.u32 %p_res, %add_res, 0;\n\
             @!%p_res bra L_Q8_ST;\n\
             ld.global.f32 %prev, [%addr];\n\
             add.f32 %acc, %acc, %prev;\n\
         L_Q8_ST:\n\
             st.global.f32 [%addr], %acc;\n\
         L_Q8_RET:\n\
             ret;\n\
         }\n\n"
    );

    // 4. Direct F32 Warp-Cooperative GEMV
    s.push_str(
        ".visible .entry noema_gguf_gemv_f32(\n\
             .param .u64 p_w,\n\
             .param .u64 p_x,\n\
             .param .u64 p_bias,\n\
             .param .u64 p_out,\n\
             .param .u32 p_rows,\n\
             .param .u32 p_cols,\n\
             .param .u32 p_add_res\n\
         )\n{\n\
             .reg .u32 %r_tid, %r_ctaid, %lane, %warp, %row, %rows, %cols, %c, %add_res;\n\
             .reg .b32 %sh_a, %sh_b;\n\
             .reg .f32 %wv, %xv, %acc, %peer, %bv, %prev;\n\
             .reg .u64 %pw, %px, %pb, %pout, %row_base, %off, %addr;\n\
             .reg .pred %p_oob, %p_loop, %p_l0, %p_hasb, %p_res;\n\
             ld.param.u64 %pw, [p_w];\n\
             ld.param.u64 %px, [p_x];\n\
             ld.param.u64 %pb, [p_bias];\n\
             ld.param.u64 %pout, [p_out];\n\
             ld.param.u32 %rows, [p_rows];\n\
             ld.param.u32 %cols, [p_cols];\n\
             ld.param.u32 %add_res, [p_add_res];\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             and.b32 %lane, %r_tid, 31;\n\
             shr.u32 %warp, %r_tid, 5;\n\
             mad.lo.u32 %row, %r_ctaid, 4, %warp;\n\
             setp.ge.u32 %p_oob, %row, %rows;\n\
             @%p_oob bra L_F32_RET;\n\
             mul.wide.u32 %off, %row, %cols;\n\
             shl.b64 %off, %off, 2;\n\
             add.u64 %row_base, %pw, %off;\n\
             mov.f32 %acc, 0f00000000;\n\
             mov.u32 %c, %lane;\n\
         L_F32_LP:\n\
             setp.ge.u32 %p_loop, %c, %cols;\n\
             @%p_loop bra L_F32_RED;\n\
             mul.wide.u32 %off, %c, 4;\n\
             add.u64 %addr, %row_base, %off;\n\
             ld.global.f32 %wv, [%addr];\n\
             add.u64 %addr, %px, %off;\n\
             ld.global.f32 %xv, [%addr];\n\
             fma.rn.f32 %acc, %wv, %xv, %acc;\n\
             add.u32 %c, %c, 32;\n\
             bra L_F32_LP;\n\
         L_F32_RED:\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 16, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 8, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 4, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 2, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             mov.b32 %sh_a, %acc;\n\
             shfl.sync.bfly.b32 %sh_b, %sh_a, 1, 31, 0xffffffff;\n\
             mov.b32 %peer, %sh_b;\n\
             add.f32 %acc, %acc, %peer;\n\
             setp.eq.u32 %p_l0, %lane, 0;\n\
             @!%p_l0 bra L_F32_RET;\n\
             setp.ne.u64 %p_hasb, %pb, 0;\n\
             @!%p_hasb bra L_F32_NB;\n\
             mul.wide.u32 %off, %row, 4;\n\
             add.u64 %addr, %pb, %off;\n\
             ld.global.f32 %bv, [%addr];\n\
             add.f32 %acc, %acc, %bv;\n\
         L_F32_NB:\n\
             mul.wide.u32 %off, %row, 4;\n\
             add.u64 %addr, %pout, %off;\n\
             setp.ne.u32 %p_res, %add_res, 0;\n\
             @!%p_res bra L_F32_ST;\n\
             ld.global.f32 %prev, [%addr];\n\
             add.f32 %acc, %acc, %prev;\n\
         L_F32_ST:\n\
             st.global.f32 [%addr], %acc;\n\
         L_F32_RET:\n\
             ret;\n\
         }\n\n"
    );

    // 5. RoPE (Llama interleaved OR NeoX split-half) + GQA KV-cache store!
    //    Each thread processes pair `pair_idx = gid` (0 .. n_heads * (head_dim/2))
    s.push_str(
        ".visible .entry noema_gguf_rope_kv_gqa(\n\
             .param .u64 p_q,\n\
             .param .u64 p_k,\n\
             .param .u64 p_v,\n\
             .param .u64 p_kcache,\n\
             .param .u64 p_vcache,\n\
             .param .u32 p_n_heads,\n\
             .param .u32 p_n_kv_heads,\n\
             .param .u32 p_head_dim,\n\
             .param .u32 p_pos,\n\
             .param .f32 p_log2_theta,\n\
             .param .u32 p_neox\n\
         )\n{\n\
             .reg .u32 %r_tid, %r_ctaid, %r_ntid, %gid, %nh, %nkvh, %hd, %half, %pos, %neox;\n\
             .reg .u32 %total_pairs, %h, %i, %i0, %i1, %i0_nx, %i1_nx, %i0_ll, %i1_ll, %kv_dim, %cbase;\n\
             .reg .f32 %l2t, %iflt, %hdf, %exp_v, %freq, %posf, %ang, %sv, %cv, %x0, %x1, %r0, %r1, %v0, %v1;\n\
             .reg .u64 %pq, %pk, %pv, %pkc, %pvc, %off0, %off1, %a0, %a1, %c0, %c1;\n\
             .reg .pred %p_oob, %p_nx, %p_kv;\n\
             ld.param.u64 %pq, [p_q];\n\
             ld.param.u64 %pk, [p_k];\n\
             ld.param.u64 %pv, [p_v];\n\
             ld.param.u64 %pkc, [p_kcache];\n\
             ld.param.u64 %pvc, [p_vcache];\n\
             ld.param.u32 %nh, [p_n_heads];\n\
             ld.param.u32 %nkvh, [p_n_kv_heads];\n\
             ld.param.u32 %hd, [p_head_dim];\n\
             ld.param.u32 %pos, [p_pos];\n\
             ld.param.f32 %l2t, [p_log2_theta];\n\
             ld.param.u32 %neox, [p_neox];\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             mov.u32 %r_ntid, %ntid.x;\n\
             mad.lo.u32 %gid, %r_ctaid, %r_ntid, %r_tid;\n\
             shr.u32 %half, %hd, 1;\n\
             mul.lo.u32 %total_pairs, %nh, %half;\n\
             setp.ge.u32 %p_oob, %gid, %total_pairs;\n\
             @%p_oob bra L_RP_RET;\n\
             div.u32 %h, %gid, %half;\n\
             rem.u32 %i, %gid, %half;\n\
             // freq = 2^(-2*i/hd * log2(theta)), ang = pos * freq\n\
             cvt.rn.f32.u32 %iflt, %i;\n\
             cvt.rn.f32.u32 %hdf, %hd;\n\
             mul.f32 %exp_v, %iflt, 0fc0000000;\n\
             div.rn.f32 %exp_v, %exp_v, %hdf;\n\
             mul.f32 %exp_v, %exp_v, %l2t;\n\
             ex2.approx.f32 %freq, %exp_v;\n\
             cvt.rn.f32.u32 %posf, %pos;\n\
             mul.f32 %ang, %posf, %freq;\n\
             sin.approx.f32 %sv, %ang;\n\
             cos.approx.f32 %cv, %ang;\n\
             // Compute (i0, i1) for Llama interleaved vs NeoX split-half\n\
             mad.lo.u32 %i0_nx, %h, %hd, %i;\n\
             add.u32 %i1_nx, %i0_nx, %half;\n\
             shl.b32 %i0_ll, %i, 1;\n\
             mad.lo.u32 %i0_ll, %h, %hd, %i0_ll;\n\
             add.u32 %i1_ll, %i0_ll, 1;\n\
             setp.ne.u32 %p_nx, %neox, 0;\n\
             selp.u32 %i0, %i0_nx, %i0_ll, %p_nx;\n\
             selp.u32 %i1, %i1_nx, %i1_ll, %p_nx;\n\
             // Rotate Q\n\
             mul.wide.u32 %off0, %i0, 4;\n\
             mul.wide.u32 %off1, %i1, 4;\n\
             add.u64 %a0, %pq, %off0;\n\
             add.u64 %a1, %pq, %off1;\n\
             ld.global.f32 %x0, [%a0];\n\
             ld.global.f32 %x1, [%a1];\n\
             mul.f32 %r0, %x0, %cv;\n\
             mul.f32 %r1, %x1, %sv;\n\
             sub.f32 %r0, %r0, %r1;\n\
             mul.f32 %r1, %x0, %sv;\n\
             fma.rn.f32 %r1, %x1, %cv, %r1;\n\
             st.global.f32 [%a0], %r0;\n\
             st.global.f32 [%a1], %r1;\n\
             // If h < n_kv_heads, rotate K & copy K, V to KV cache at pos\n\
             setp.lt.u32 %p_kv, %h, %nkvh;\n\
             @!%p_kv bra L_RP_RET;\n\
             mul.lo.u32 %kv_dim, %nkvh, %hd;\n\
             mul.lo.u32 %cbase, %pos, %kv_dim;\n\
             add.u64 %a0, %pk, %off0;\n\
             add.u64 %a1, %pk, %off1;\n\
             ld.global.f32 %x0, [%a0];\n\
             ld.global.f32 %x1, [%a1];\n\
             mul.f32 %r0, %x0, %cv;\n\
             mul.f32 %r1, %x1, %sv;\n\
             sub.f32 %r0, %r0, %r1;\n\
             mul.f32 %r1, %x0, %sv;\n\
             fma.rn.f32 %r1, %x1, %cv, %r1;\n\
             add.u32 %i0_nx, %cbase, %i0;\n\
             add.u32 %i1_nx, %cbase, %i1;\n\
             mul.wide.u32 %c0, %i0_nx, 4;\n\
             mul.wide.u32 %c1, %i1_nx, 4;\n\
             add.u64 %a0, %pkc, %c0;\n\
             add.u64 %a1, %pkc, %c1;\n\
             st.global.f32 [%a0], %r0;\n\
             st.global.f32 [%a1], %r1;\n\
             add.u64 %a0, %pv, %off0;\n\
             add.u64 %a1, %pv, %off1;\n\
             ld.global.f32 %v0, [%a0];\n\
             ld.global.f32 %v1, [%a1];\n\
             add.u64 %a0, %pvc, %c0;\n\
             add.u64 %a1, %pvc, %c1;\n\
             st.global.f32 [%a0], %v0;\n\
             st.global.f32 [%a1], %v1;\n\
         L_RP_RET:\n\
             ret;\n\
         }\n\n"
    );

    // 6. Multi-Head GQA Causal Attention (1 block of 128 threads per query head, supports seq_len <= 2048!)
    s.push_str(
        ".visible .entry noema_gguf_attn_gqa(\n\
             .param .u64 p_q,\n\
             .param .u64 p_kcache,\n\
             .param .u64 p_vcache,\n\
             .param .u64 p_out,\n\
             .param .u32 p_head_dim,\n\
             .param .u32 p_kv_dim,\n\
             .param .u32 p_kv_mul,\n\
             .param .u32 p_seq_len\n\
         )\n{\n\
             .shared .align 4 .f32 sm_scores[2048];\n\
             .shared .align 4 .f32 sm_red[128];\n\
             .reg .u32 %r_tid, %h, %kvh, %hd, %kv_dim, %kv_mul, %seq, %t, %d, %st, %kidx, %qbase, %kvbase;\n\
             .reg .f32 %dot, %qv, %kv, %inv_sq, %hdf, %maxs, %sume, %val, %other, %inve, %acc;\n\
             .reg .u64 %pq, %pkc, %pvc, %pout, %sm_sc, %sm_r, %off, %addr, %sm_a, %sm_b;\n\
             .reg .pred %p1, %p2;\n\
             ld.param.u64 %pq, [p_q];\n\
             ld.param.u64 %pkc, [p_kcache];\n\
             ld.param.u64 %pvc, [p_vcache];\n\
             ld.param.u64 %pout, [p_out];\n\
             ld.param.u32 %hd, [p_head_dim];\n\
             ld.param.u32 %kv_dim, [p_kv_dim];\n\
             ld.param.u32 %kv_mul, [p_kv_mul];\n\
             ld.param.u32 %seq, [p_seq_len];\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %h, %ctaid.x;\n\
             div.u32 %kvh, %h, %kv_mul;\n\
             mul.lo.u32 %qbase, %h, %hd;\n\
             mul.lo.u32 %kvbase, %kvh, %hd;\n\
             mov.u64 %sm_sc, sm_scores;\n\
             mov.u64 %sm_r, sm_red;\n\
             cvt.rn.f32.u32 %hdf, %hd;\n\
             rsqrt.approx.f32 %inv_sq, %hdf;\n\
             // 1. Compute Q.K^T scores for t = tid, tid+128, ... < seq\n\
             mov.f32 %maxs, 0fff7fffff;\n\
             mov.u32 %t, %r_tid;\n\
         L_AT_T:\n\
             setp.ge.u32 %p1, %t, %seq;\n\
             @%p1 bra L_AT_MAX;\n\
             mov.f32 %dot, 0f00000000;\n\
             mov.u32 %d, 0;\n\
         L_AT_D:\n\
             setp.ge.u32 %p2, %d, %hd;\n\
             @%p2 bra L_AT_DD;\n\
             add.u32 %kidx, %qbase, %d;\n\
             mul.wide.u32 %off, %kidx, 4;\n\
             add.u64 %addr, %pq, %off;\n\
             ld.global.f32 %qv, [%addr];\n\
             mad.lo.u32 %kidx, %t, %kv_dim, %kvbase;\n\
             add.u32 %kidx, %kidx, %d;\n\
             mul.wide.u32 %off, %kidx, 4;\n\
             add.u64 %addr, %pkc, %off;\n\
             ld.global.f32 %kv, [%addr];\n\
             fma.rn.f32 %dot, %qv, %kv, %dot;\n\
             add.u32 %d, %d, 1;\n\
             bra L_AT_D;\n\
         L_AT_DD:\n\
             mul.f32 %dot, %dot, %inv_sq;\n\
             mul.wide.u32 %off, %t, 4;\n\
             add.u64 %sm_a, %sm_sc, %off;\n\
             st.shared.f32 [%sm_a], %dot;\n\
             max.f32 %maxs, %maxs, %dot;\n\
             add.u32 %t, %t, 128;\n\
             bra L_AT_T;\n\
         L_AT_MAX:\n\
             mul.wide.u32 %off, %r_tid, 4;\n\
             add.u64 %sm_a, %sm_r, %off;\n\
             st.shared.f32 [%sm_a], %maxs;\n\
             bar.sync 0;\n"
    );
    for step in [64u32, 32, 16, 8, 4, 2, 1] {
        s.push_str(&format!(
            "    setp.lt.u32 %p2, %r_tid, {step};\n\
             @!%p2 bra L_AM_{step};\n\
             add.u32 %st, %r_tid, {step};\n\
             mul.wide.u32 %off, %st, 4;\n\
             add.u64 %sm_b, %sm_r, %off;\n\
             ld.shared.f32 %other, [%sm_b];\n\
             max.f32 %maxs, %maxs, %other;\n\
             st.shared.f32 [%sm_a], %maxs;\n\
         L_AM_{step}:\n\
             bar.sync 0;\n"
        ));
    }
    s.push_str(
        "    ld.shared.f32 %maxs, [%sm_r];\n\
             bar.sync 0;\n\
             // 2. exp(score - max) and sum\n\
             mov.f32 %sume, 0f00000000;\n\
             mov.u32 %t, %r_tid;\n\
         L_AT_EX:\n\
             setp.ge.u32 %p1, %t, %seq;\n\
             @%p1 bra L_AT_SUM;\n\
             mul.wide.u32 %off, %t, 4;\n\
             add.u64 %sm_b, %sm_sc, %off;\n\
             ld.shared.f32 %val, [%sm_b];\n\
             sub.f32 %val, %val, %maxs;\n\
             mul.f32 %val, %val, 0f3fb8aa3b;\n\
             ex2.approx.f32 %val, %val;\n\
             st.shared.f32 [%sm_b], %val;\n\
             add.f32 %sume, %sume, %val;\n\
             add.u32 %t, %t, 128;\n\
             bra L_AT_EX;\n\
         L_AT_SUM:\n\
             st.shared.f32 [%sm_a], %sume;\n\
             bar.sync 0;\n"
    );
    for step in [64u32, 32, 16, 8, 4, 2, 1] {
        s.push_str(&format!(
            "    setp.lt.u32 %p2, %r_tid, {step};\n\
             @!%p2 bra L_AS_{step};\n\
             add.u32 %st, %r_tid, {step};\n\
             mul.wide.u32 %off, %st, 4;\n\
             add.u64 %sm_b, %sm_r, %off;\n\
             ld.shared.f32 %other, [%sm_b];\n\
             add.f32 %sume, %sume, %other;\n\
             st.shared.f32 [%sm_a], %sume;\n\
         L_AS_{step}:\n\
             bar.sync 0;\n"
        ));
    }
    s.push_str(
        "    ld.shared.f32 %sume, [%sm_r];\n\
             rcp.approx.f32 %inve, %sume;\n\
             // 3. Weighted V sum (each thread computes output dims d = tid, tid+128, ... < hd)\n\
             mov.u32 %d, %r_tid;\n\
         L_AT_V:\n\
             setp.ge.u32 %p1, %d, %hd;\n\
             @%p1 bra L_AT_RET;\n\
             mov.f32 %acc, 0f00000000;\n\
             mov.u32 %t, 0;\n\
         L_AT_VT:\n\
             setp.ge.u32 %p2, %t, %seq;\n\
             @%p2 bra L_AT_VST;\n\
             mul.wide.u32 %off, %t, 4;\n\
             add.u64 %sm_b, %sm_sc, %off;\n\
             ld.shared.f32 %val, [%sm_b];\n\
             mad.lo.u32 %kidx, %t, %kv_dim, %kvbase;\n\
             add.u32 %kidx, %kidx, %d;\n\
             mul.wide.u32 %off, %kidx, 4;\n\
             add.u64 %addr, %pvc, %off;\n\
             ld.global.f32 %kv, [%addr];\n\
             fma.rn.f32 %acc, %val, %kv, %acc;\n\
             add.u32 %t, %t, 1;\n\
             bra L_AT_VT;\n\
         L_AT_VST:\n\
             mul.f32 %acc, %acc, %inve;\n\
             add.u32 %kidx, %qbase, %d;\n\
             mul.wide.u32 %off, %kidx, 4;\n\
             add.u64 %addr, %pout, %off;\n\
             st.global.f32 [%addr], %acc;\n\
             add.u32 %d, %d, 128;\n\
             bra L_AT_V;\n\
         L_AT_RET:\n\
             ret;\n\
         }\n\n"
    );

    // 7. Fused SwiGLU: gate[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
    s.push_str(
        ".visible .entry noema_gguf_swiglu(\n\
             .param .u64 p_gate,\n\
             .param .u64 p_up,\n\
             .param .u32 p_len\n\
         )\n{\n\
             .reg .u32 %r_tid, %r_ctaid, %r_ntid, %gid, %len;\n\
             .reg .f32 %g, %u, %e, %den, %out;\n\
             .reg .u64 %pg, %pu, %off, %ag, %au;\n\
             .reg .pred %p_oob;\n\
             ld.param.u64 %pg, [p_gate];\n\
             ld.param.u64 %pu, [p_up];\n\
             ld.param.u32 %len, [p_len];\n\
             mov.u32 %r_tid, %tid.x;\n\
             mov.u32 %r_ctaid, %ctaid.x;\n\
             mov.u32 %r_ntid, %ntid.x;\n\
             mad.lo.u32 %gid, %r_ctaid, %r_ntid, %r_tid;\n\
             setp.ge.u32 %p_oob, %gid, %len;\n\
             @%p_oob bra L_SW_RET;\n\
             mul.wide.u32 %off, %gid, 4;\n\
             add.u64 %ag, %pg, %off;\n\
             add.u64 %au, %pu, %off;\n\
             ld.global.f32 %g, [%ag];\n\
             ld.global.f32 %u, [%au];\n\
             mul.f32 %e, %g, 0fbfb8aa3b;\n\
             ex2.approx.f32 %e, %e;\n\
             add.f32 %den, %e, 0f3f800000;\n\
             div.rn.f32 %out, %g, %den;\n\
             mul.f32 %out, %out, %u;\n\
             st.global.f32 [%ag], %out;\n\
         L_SW_RET:\n\
             ret;\n\
         }\n"
    );

    s
}

// =============================================================================
// 100% VRAM-Resident GPU GGUF Runner (Q4_0 / Q8_0 / F32)
// =============================================================================

struct GpuQuantMat<'a> {
    rows: u32,
    cols: u32,
    ty: GgmlType,
    buf: CudaBuffer<'a>,
}

struct GpuGgufLayer<'a> {
    rms_att: CudaBuffer<'a>,
    rms_ffn: CudaBuffer<'a>,
    wq: GpuQuantMat<'a>,
    wk: GpuQuantMat<'a>,
    wv: GpuQuantMat<'a>,
    wo: GpuQuantMat<'a>,
    bq: Option<CudaBuffer<'a>>,
    bk: Option<CudaBuffer<'a>>,
    bv: Option<CudaBuffer<'a>>,
    w_gate: GpuQuantMat<'a>,
    w_up: GpuQuantMat<'a>,
    w_down: GpuQuantMat<'a>,
    k_cache: CudaBuffer<'a>,
    v_cache: CudaBuffer<'a>,
}

pub struct GpuGgufRunner<'a> {
    rt: &'a CudaRuntime,
    model: &'a GgufModel,
    k_rms: CudaKernel<'a>,
    k_q4: CudaKernel<'a>,
    k_q8: CudaKernel<'a>,
    k_f32: CudaKernel<'a>,
    k_rope: CudaKernel<'a>,
    k_attn: CudaKernel<'a>,
    k_swiglu: CudaKernel<'a>,
    layers: Vec<GpuGgufLayer<'a>>,
    rms_final: CudaBuffer<'a>,
    lm_head: GpuQuantMat<'a>,
    d_x: CudaBuffer<'a>,
    d_xb: CudaBuffer<'a>,
    d_q: CudaBuffer<'a>,
    d_k: CudaBuffer<'a>,
    d_v: CudaBuffer<'a>,
    d_att: CudaBuffer<'a>,
    d_gate: CudaBuffer<'a>,
    d_up: CudaBuffer<'a>,
    d_logits: CudaBuffer<'a>,
    pub vram_used_bytes: usize,
}

impl<'a> GpuGgufRunner<'a> {
    pub fn new(rt: &'a CudaRuntime, model: &'a GgufModel) -> Result<Self, String> {
        let ptx = compile_gguf_gpu_ptx(&rt.info.sm_target());
        let k_rms = rt.load_ptx(&ptx, "noema_gguf_rmsnorm")?;
        let k_q4 = rt.load_ptx(&ptx, "noema_gguf_gemv_q4_0")?;
        let k_q8 = rt.load_ptx(&ptx, "noema_gguf_gemv_q8_0")?;
        let k_f32 = rt.load_ptx(&ptx, "noema_gguf_gemv_f32")?;
        let k_rope = rt.load_ptx(&ptx, "noema_gguf_rope_kv_gqa")?;
        let k_attn = rt.load_ptx(&ptx, "noema_gguf_attn_gqa")?;
        let k_swiglu = rt.load_ptx(&ptx, "noema_gguf_swiglu")?;

        let mut vram = 0usize;
        let up_f32 = |v: &[f32], vram: &mut usize| -> Result<CudaBuffer<'a>, String> {
            let b = rt.alloc_bytes(v.len() * 4)?;
            rt.copy_htod(&b, v)?;
            *vram += v.len() * 4;
            Ok(b)
        };
        let up_mat = |m: &QuantWeight, vram: &mut usize| -> Result<GpuQuantMat<'a>, String> {
            let b = rt.alloc_bytes(m.bytes.len())?;
            rt.copy_htod(&b, &m.bytes)?;
            *vram += m.bytes.len();
            Ok(GpuQuantMat { rows: m.rows as u32, cols: m.cols as u32, ty: m.ty, buf: b })
        };

        let c = &model.cfg;
        let kv_dim = c.n_kv_heads * c.head_dim;
        let q_dim = c.n_heads * c.head_dim;
        let kv_bytes = c.max_seq_len * kv_dim * 4;

        let mut layers = Vec::with_capacity(c.n_layers);
        for l in &model.layers {
            let k_cache = rt.alloc_bytes(kv_bytes)?;
            let v_cache = rt.alloc_bytes(kv_bytes)?;
            vram += kv_bytes * 2;
            layers.push(GpuGgufLayer {
                rms_att: up_f32(&l.rms_att, &mut vram)?,
                rms_ffn: up_f32(&l.rms_ffn, &mut vram)?,
                wq: up_mat(&l.wq, &mut vram)?,
                wk: up_mat(&l.wk, &mut vram)?,
                wv: up_mat(&l.wv, &mut vram)?,
                wo: up_mat(&l.wo, &mut vram)?,
                bq: match &l.bq { Some(b) => Some(up_f32(b, &mut vram)?), None => None },
                bk: match &l.bk { Some(b) => Some(up_f32(b, &mut vram)?), None => None },
                bv: match &l.bv { Some(b) => Some(up_f32(b, &mut vram)?), None => None },
                w_gate: up_mat(&l.w_gate, &mut vram)?,
                w_up: up_mat(&l.w_up, &mut vram)?,
                w_down: up_mat(&l.w_down, &mut vram)?,
                k_cache,
                v_cache,
            });
        }
        let rms_final = up_f32(&model.rms_final, &mut vram)?;
        let lm_head = up_mat(&model.lm_head, &mut vram)?;

        Ok(Self {
            rt,
            model,
            k_rms,
            k_q4,
            k_q8,
            k_f32,
            k_rope,
            k_attn,
            k_swiglu,
            layers,
            rms_final,
            lm_head,
            d_x: rt.alloc_bytes(c.dim * 4)?,
            d_xb: rt.alloc_bytes(c.dim * 4)?,
            d_q: rt.alloc_bytes(q_dim * 4)?,
            d_k: rt.alloc_bytes(kv_dim * 4)?,
            d_v: rt.alloc_bytes(kv_dim * 4)?,
            d_att: rt.alloc_bytes(q_dim * 4)?,
            d_gate: rt.alloc_bytes(c.hidden_dim * 4)?,
            d_up: rt.alloc_bytes(c.hidden_dim * 4)?,
            d_logits: rt.alloc_bytes(c.vocab_size * 4)?,
            vram_used_bytes: vram,
        })
    }

    fn launch_gemv(
        &self,
        w: &GpuQuantMat<'a>,
        x_ptr: u64,
        bias_ptr: u64,
        out_ptr: u64,
        add_res: u32,
    ) -> Result<(), String> {
        let mut pw = w.buf.ptr;
        let mut px = x_ptr;
        let mut pb = bias_ptr;
        let mut po = out_ptr;
        let mut prows = w.rows;
        let mut par = add_res;
        let grid = (w.rows + 3) / 4;
        match w.ty {
            GgmlType::Q4_0 => {
                let mut nb = w.cols / 32;
                let mut args: [*mut c_void; 7] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut pb as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut prows as *mut _ as *mut c_void,
                    &mut nb as *mut _ as *mut c_void,
                    &mut par as *mut _ as *mut c_void,
                ];
                self.k_q4.launch(grid, 128, ptr::null_mut(), &mut args)
            }
            GgmlType::Q8_0 => {
                let mut nb = w.cols / 32;
                let mut args: [*mut c_void; 7] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut pb as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut prows as *mut _ as *mut c_void,
                    &mut nb as *mut _ as *mut c_void,
                    &mut par as *mut _ as *mut c_void,
                ];
                self.k_q8.launch(grid, 128, ptr::null_mut(), &mut args)
            }
            GgmlType::F32 => {
                let mut pcols = w.cols;
                let mut args: [*mut c_void; 7] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut pb as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut prows as *mut _ as *mut c_void,
                    &mut pcols as *mut _ as *mut c_void,
                    &mut par as *mut _ as *mut c_void,
                ];
                self.k_f32.launch(grid, 128, ptr::null_mut(), &mut args)
            }
            other => Err(format!("unexpected GPU weight type {other:?}")),
        }
    }

    /// Run all transformer layers to update the VRAM KV-cache for `token` at `pos`.
    /// When `compute_logits` is false (prompt prefill!), skips final RMSNorm, LM Head, and DtoH copy!
    pub fn forward_token_ex(&self, token: usize, pos: usize, compute_logits: bool) -> Result<Option<Vec<f32>>, String> {
        let c = &self.model.cfg;
        let emb = &self.model.token_emb[token * c.dim..(token + 1) * c.dim];
        self.rt.copy_htod(&self.d_x, emb)?;

        let kv_dim = (c.n_kv_heads * c.head_dim) as u32;
        let kv_mul = (c.n_heads / c.n_kv_heads) as u32;
        let log2_theta = c.rope_theta.log2();
        let neox = u32::from(c.neox_rope);
        let rope_pairs = (c.n_heads * (c.head_dim / 2)) as u32;

        for l in &self.layers {
            {
                let (mut px, mut pw, mut po, mut pd, mut pe) =
                    (self.d_x.ptr, l.rms_att.ptr, self.d_xb.ptr, c.dim as u32, c.rms_eps);
                let mut args: [*mut c_void; 5] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut pe as *mut _ as *mut c_void,
                ];
                self.k_rms.launch(1, 256, ptr::null_mut(), &mut args)?;
            }
            self.launch_gemv(&l.wq, self.d_xb.ptr, l.bq.as_ref().map(|b| b.ptr).unwrap_or(0), self.d_q.ptr, 0)?;
            self.launch_gemv(&l.wk, self.d_xb.ptr, l.bk.as_ref().map(|b| b.ptr).unwrap_or(0), self.d_k.ptr, 0)?;
            self.launch_gemv(&l.wv, self.d_xb.ptr, l.bv.as_ref().map(|b| b.ptr).unwrap_or(0), self.d_v.ptr, 0)?;

            {
                let (mut pq, mut pk, mut pv, mut pkc, mut pvc) =
                    (self.d_q.ptr, self.d_k.ptr, self.d_v.ptr, l.k_cache.ptr, l.v_cache.ptr);
                let (mut nh, mut nkvh, mut hd, mut ppos, mut l2t, mut pnx) =
                    (c.n_heads as u32, c.n_kv_heads as u32, c.head_dim as u32, pos as u32, log2_theta, neox);
                let mut args: [*mut c_void; 11] = [
                    &mut pq as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void,
                    &mut pkc as *mut _ as *mut c_void,
                    &mut pvc as *mut _ as *mut c_void,
                    &mut nh as *mut _ as *mut c_void,
                    &mut nkvh as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut l2t as *mut _ as *mut c_void,
                    &mut pnx as *mut _ as *mut c_void,
                ];
                let grid = (rope_pairs + 127) / 128;
                self.k_rope.launch(grid, 128, ptr::null_mut(), &mut args)?;
            }

            {
                let (mut pq, mut pkc, mut pvc, mut po) =
                    (self.d_q.ptr, l.k_cache.ptr, l.v_cache.ptr, self.d_att.ptr);
                let (mut hd, mut pkvd, mut pkvm, mut pseq) =
                    (c.head_dim as u32, kv_dim, kv_mul, (pos + 1) as u32);
                let mut args: [*mut c_void; 8] = [
                    &mut pq as *mut _ as *mut c_void,
                    &mut pkc as *mut _ as *mut c_void,
                    &mut pvc as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                    &mut pkvd as *mut _ as *mut c_void,
                    &mut pkvm as *mut _ as *mut c_void,
                    &mut pseq as *mut _ as *mut c_void,
                ];
                self.k_attn.launch(c.n_heads as u32, 128, ptr::null_mut(), &mut args)?;
            }

            self.launch_gemv(&l.wo, self.d_att.ptr, 0, self.d_x.ptr, 1)?;

            {
                let (mut px, mut pw, mut po, mut pd, mut pe) =
                    (self.d_x.ptr, l.rms_ffn.ptr, self.d_xb.ptr, c.dim as u32, c.rms_eps);
                let mut args: [*mut c_void; 5] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut pe as *mut _ as *mut c_void,
                ];
                self.k_rms.launch(1, 256, ptr::null_mut(), &mut args)?;
            }
            self.launch_gemv(&l.w_gate, self.d_xb.ptr, 0, self.d_gate.ptr, 0)?;
            self.launch_gemv(&l.w_up, self.d_xb.ptr, 0, self.d_up.ptr, 0)?;
            {
                let (mut pg, mut pu, mut plen) = (self.d_gate.ptr, self.d_up.ptr, c.hidden_dim as u32);
                let mut args: [*mut c_void; 3] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut plen as *mut _ as *mut c_void,
                ];
                let grid = ((c.hidden_dim as u32) + 255) / 256;
                self.k_swiglu.launch(grid, 256, ptr::null_mut(), &mut args)?;
            }
            self.launch_gemv(&l.w_down, self.d_gate.ptr, 0, self.d_x.ptr, 1)?;
        }

        if !compute_logits {
            return Ok(None);
        }

        {
            let (mut px, mut pw, mut po, mut pd, mut pe) =
                (self.d_x.ptr, self.rms_final.ptr, self.d_xb.ptr, c.dim as u32, c.rms_eps);
            let mut args: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut pe as *mut _ as *mut c_void,
            ];
            self.k_rms.launch(1, 256, ptr::null_mut(), &mut args)?;
        }
        self.launch_gemv(&self.lm_head, self.d_xb.ptr, 0, self.d_logits.ptr, 0)?;
        self.rt.sync()?;

        let mut logits = vec![0.0f32; c.vocab_size];
        self.rt.copy_dtoh(&mut logits, &self.d_logits)?;
        Ok(Some(logits))
    }

    pub fn forward_token(&self, token: usize, pos: usize) -> Result<Vec<f32>, String> {
        Ok(self.forward_token_ex(token, pos, true)?.unwrap())
    }

    /// Generate a completion from `prompt_tokens` starting at KV position `start_pos`.
    /// Returns `(generated_text, generated_token_count, new_pos, decode_seconds)`.
    pub fn generate_from_tokens(
        &self,
        prompt_tokens: &[usize],
        start_pos: usize,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        stop_substr: Option<&str>,
        rng: &mut Rng64,
    ) -> Result<(String, usize, usize, f64), String> {
        if prompt_tokens.is_empty() {
            return Err("empty prompt tokens".into());
        }
        let max_seq = self.model.cfg.max_seq_len;
        let mut pos = start_pos;
        let last_i = prompt_tokens.len() - 1;
        let mut logits = Vec::new();
        for (i, &tok) in prompt_tokens.iter().enumerate() {
            if pos >= max_seq {
                return Err(format!("prompt exceeds max_seq_len={max_seq}"));
            }
            if i < last_i {
                let _ = self.forward_token_ex(tok, pos, false)?;
            } else {
                logits = self.forward_token(tok, pos)?;
            }
            pos += 1;
        }
        let t_gen = Instant::now();
        let mut out_text = String::new();
        let mut generated = 0usize;
        for _ in 0..max_new_tokens {
            if pos >= max_seq {
                break;
            }
            let next_tok = sample_top_p(&logits, temperature, top_p, rng);
            if self.model.tokenizer.is_stop_token(next_tok) {
                break;
            }
            let piece = self.model.tokenizer.decode_token(next_tok);
            out_text.push_str(&piece);
            generated += 1;
            if let Some(sub) = stop_substr {
                if out_text.contains(sub) {
                    break;
                }
            }
            logits = self.forward_token(next_tok, pos)?;
            pos += 1;
        }
        Ok((out_text, generated, pos, t_gen.elapsed().as_secs_f64().max(1e-6)))
    }
}

// =============================================================================
// Temperature + Top-P Nucleus Sampler & CLI Streaming Chat (`noema chat`)
// =============================================================================

pub fn sample_top_p(logits: &[f32], temperature: f32, top_p: f32, rng: &mut Rng64) -> usize {
    if temperature <= 1e-5 {
        let mut best_i = 0;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i;
    }
    let inv_t = 1.0 / temperature;
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, ((v - max_l) * inv_t).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
    for (_, p) in &mut probs {
        *p /= sum.max(1e-12);
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut cum = 0.0f32;
    let mut cutoff = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p;
        if cum >= top_p {
            cutoff = idx + 1;
            break;
        }
    }
    let slice = &probs[..cutoff.max(1)];
    let norm: f32 = slice.iter().map(|&(_, p)| p).sum();
    let r = ((rng.next_u64() as f64) / (u64::MAX as f64)) as f32 * norm;
    let mut acc = 0.0f32;
    for &(id, p) in slice {
        acc += p;
        if r <= acc {
            return id;
        }
    }
    slice[0].0
}

/// Interactive/CLI streaming GGUF LLM generator (`noema chat <model.gguf> <prompt> ...`).
pub fn run_gguf_chat(
    model_path: &Path,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    force_cpu: bool,
) -> Result<(), String> {
    let t_load = Instant::now();
    let model = GgufModel::load(model_path, 2048)?;
    let c = &model.cfg;
    let q_kind = model.layers.first().map(|l| l.wq.ty).unwrap_or(GgmlType::F32);
    println!("================================================================================");
    println!("  NOEMA v0.6 — Zero-Dependency GGUF Streaming LLM Engine");
    println!("================================================================================");
    println!(
        "  Model : {} (arch={}, layers={}, dim={}, hidden={}, heads={}/{}, vocab={}, quant={:?})",
        model_path.display(), c.arch, c.n_layers, c.dim, c.hidden_dim, c.n_heads, c.n_kv_heads, c.vocab_size, q_kind
    );
    println!("  Loaded: {:.1} ms | RoPE={} (theta={:.0})", t_load.elapsed().as_secs_f64() * 1000.0, if c.neox_rope { "NeoX" } else { "Llama" }, c.rope_theta);

    let prompt_tokens = model.tokenizer.encode(prompt, true);
    if prompt_tokens.is_empty() {
        return Err("prompt encoded to 0 tokens".into());
    }
    let mut rng = Rng64(0x2026_0600_C4A7_BEEF);

    let use_gpu = if force_cpu { None } else { CudaRuntime::try_init().ok() };
    if let Some(rt) = use_gpu {
        let gpu = GpuGgufRunner::new(&rt, &model)?;
        println!(
            "  Device: {} ({} SMs, {}) | VRAM resident: {:.1} MiB",
            rt.info.name,
            rt.info.sm_count,
            rt.info.sm_target(),
            gpu.vram_used_bytes as f64 / (1024.0 * 1024.0)
        );
        print!("\n{prompt}");
        let _ = std::io::stdout().flush();

        let mut logits = Vec::new();
        let mut pos = 0usize;
        let last_p = prompt_tokens.len() - 1;
        for (i, &tok) in prompt_tokens.iter().enumerate() {
            if i < last_p {
                let _ = gpu.forward_token_ex(tok, pos, false)?;
            } else {
                logits = gpu.forward_token(tok, pos)?;
            }
            pos += 1;
        }
        let t_gen = Instant::now();
        let mut generated = 0usize;
        for _ in 0..max_tokens {
            if pos >= c.max_seq_len {
                break;
            }
            let next_tok = sample_top_p(&logits, temperature, top_p, &mut rng);
            if model.tokenizer.is_stop_token(next_tok) {
                break;
            }
            print!("{}", model.tokenizer.decode_token(next_tok));
            let _ = std::io::stdout().flush();
            generated += 1;
            logits = gpu.forward_token(next_tok, pos)?;
            pos += 1;
        }
        let sec = t_gen.elapsed().as_secs_f64().max(1e-6);
        println!("\n\n  [GPU PTX Decode: {} tokens in {:.2}s -> {:.1} tok/s]", generated, sec, (generated as f64) / sec);
    } else {
        println!("  Device: Multi-Core CPU (zero external crates)");
        let mut cpu = CpuGgufRunner::new(&model);
        print!("\n{prompt}");
        let _ = std::io::stdout().flush();

        let mut logits = Vec::new();
        let mut pos = 0usize;
        for &tok in &prompt_tokens {
            logits = cpu.forward_token(tok, pos);
            pos += 1;
        }
        let t_gen = Instant::now();
        let mut generated = 0usize;
        for _ in 0..max_tokens {
            if pos >= c.max_seq_len {
                break;
            }
            let next_tok = sample_top_p(&logits, temperature, top_p, &mut rng);
            if model.tokenizer.is_stop_token(next_tok) {
                break;
            }
            print!("{}", model.tokenizer.decode_token(next_tok));
            let _ = std::io::stdout().flush();
            generated += 1;
            logits = cpu.forward_token(next_tok, pos);
            pos += 1;
        }
        let sec = t_gen.elapsed().as_secs_f64().max(1e-6);
        println!("\n\n  [CPU Decode: {} tokens in {:.2}s -> {:.1} tok/s]", generated, sec, (generated as f64) / sec);
    }
    Ok(())
}
