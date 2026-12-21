use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::codec::{decode_program, encode_program};
use crate::ir::{Hash128, Program};

pub const DEFAULT_MODEL_FILENAME: &str = "noema-qwen-1.5b-v3-q4_0.gguf";
pub const DEFAULT_MODEL_SHA256: &str = "a5ca6af01418d31b11560606168a381d88efaa66a57340871c664fccbe51bada";
pub const DEFAULT_MODEL_URLS: [&str; 2] = [
    "https://github.com/fcoltro/noema/releases/download/v1.0.0/noema-qwen-1.5b-v3-q4_0.gguf",
    "https://github.com/fcoltro/noema/releases/download/v0.9.0/noema-qwen-1.5b-v3-q4_0.gguf",
];

// =============================================================================
// Zero-Dependency FIPS 180-4 SHA-256 Cryptographic Verifier
// =============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    #[inline]
    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let blk = self.buf;
            self.compress(&blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);
        let mut out = [0u8; 32];
        for (i, &word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn sha256_hex(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in digest {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

pub fn sha256_file(path: &Path) -> Result<[u8; 32], String> {
    let mut f = File::open(path).map_err(|e| format!("failed opening {}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read error {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize())
}

/// Content-Addressed Merkle Build Cache for `.nma` binaries, `.nmac` contracts, PTX outputs, and GGUF models.
/// Identical contracts or subgraphs hash to the exact same 128-bit Merkle key and load in <0.1 ms!
#[derive(Clone, Debug)]
pub struct MerkleCache {
    root: PathBuf,
}

impl MerkleCache {
    pub fn open_default() -> Self {
        let dir = std::env::var("NOEMA_CACHE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(".noema_cache"));
        Self::open(dir)
    }

    pub fn open(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        let _ = fs::create_dir_all(root.join("programs"));
        let _ = fs::create_dir_all(root.join("contracts"));
        let _ = fs::create_dir_all(root.join("ptx"));
        let _ = fs::create_dir_all(root.join("models"));
        Self { root }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn default_model_path(&self) -> PathBuf {
        self.root.join("models").join(DEFAULT_MODEL_FILENAME)
    }

    /// Resolve a default cached NOEMA-trained Qwen2.5 GGUF model if present locally.
    pub fn find_cached_model(&self) -> Option<PathBuf> {
        let p = self.default_model_path();
        if p.exists() {
            return Some(p);
        }
        let local = PathBuf::from(DEFAULT_MODEL_FILENAME);
        if local.exists() {
            return Some(local);
        }
        None
    }

    /// Download (or verify cached) NOEMA pretrained GGUF model with built-in zero-dep SHA-256 verification!
    pub fn pull_model(
        &self,
        url_or_tag: Option<&str>,
        out_override: Option<&Path>,
        verify_sha256: bool,
    ) -> Result<(PathBuf, String, bool), String> {
        let dst = out_override
            .map(PathBuf::from)
            .unwrap_or_else(|| self.default_model_path());
        if let Some(parent) = dst.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
            }
        }

        let is_default_model = url_or_tag.map_or(true, |s| s.starts_with('v') || s.contains(DEFAULT_MODEL_FILENAME));
        let expected_sha = if verify_sha256 && is_default_model {
            Some(DEFAULT_MODEL_SHA256)
        } else {
            None
        };

        // Fast cache hit if already downloaded and SHA-256 matches!
        if dst.exists() {
            let got = sha256_hex(&sha256_file(&dst)?);
            match expected_sha {
                Some(exp) if got == exp => return Ok((dst, got, true)),
                None => return Ok((dst, got, true)),
                Some(_) => {
                    eprintln!("  [WARN] Cached `{}` failed SHA-256 check; re-downloading...", dst.display());
                }
            }
        }

        let urls: Vec<String> = match url_or_tag {
            Some(s) if s.starts_with("http://") || s.starts_with("https://") => vec![s.to_string()],
            Some(tag) => vec![format!(
                "https://github.com/fcoltro/noema/releases/download/{tag}/{DEFAULT_MODEL_FILENAME}"
            )],
            None => DEFAULT_MODEL_URLS.iter().map(|s| (*s).to_string()).collect(),
        };

        let part = dst.with_extension("gguf.part");
        let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
        let mut last_err = String::new();
        let mut downloaded = false;

        for url in &urls {
            println!("  Downloading `{url}` -> `{}` ...", dst.display());
            let mut cmd = Command::new(curl_bin);
            if cfg!(windows) {
                cmd.arg("--ssl-no-revoke");
            }
            cmd.args(["-fL", "--retry", "2", "-o"])
                .arg(&part)
                .arg(url);
            match cmd.status() {
                Ok(st) if st.success() => {
                    downloaded = true;
                    break;
                }
                Ok(st) => {
                    last_err = format!("{curl_bin} exited with {st} for {url}");
                    let _ = fs::remove_file(&part);
                }
                Err(e) => {
                    last_err = format!("failed spawning {curl_bin}: {e}");
                    break;
                }
            }
        }
        if !downloaded {
            return Err(format!("model download failed: {last_err}"));
        }

        let got = sha256_hex(&sha256_file(&part)?);
        if let Some(exp) = expected_sha {
            if got != exp {
                let _ = fs::remove_file(&part);
                return Err(format!(
                    "SHA-256 verification FAILED for `{}`!\n  expected: {exp}\n  got     : {got}",
                    dst.display()
                ));
            }
        }

        if dst.exists() {
            let _ = fs::remove_file(&dst);
        }
        fs::rename(&part, &dst).map_err(|e| format!("rename failed: {e}"))?;
        Ok((dst, got, false))
    }

    /// Store a verified NOEMA `Program` under its canonical 128-bit Merkle root.
    pub fn put_program(&self, prog: &Program) -> Result<PathBuf, String> {
        prog.validate()?;
        let hash = prog.root_hash().short_hex();
        let path = self.root.join("programs").join(format!("{hash}.nma"));
        let bytes = encode_program(prog);
        fs::write(&path, bytes).map_err(|e| format!("cache write failed: {e}"))?;
        Ok(path)
    }

    /// Retrieve a previously verified `Program` by its 128-bit Merkle root.
    pub fn get_program(&self, hash: Hash128) -> Option<Program> {
        let path = self.root.join("programs").join(format!("{}.nma", hash.short_hex()));
        let bytes = fs::read(path).ok()?;
        decode_program(&bytes).ok()
    }

    /// Look up a synthesized `Program` from the exact canonical hash of a `.nmac` contract text.
    pub fn get_by_contract(&self, contract_src: &str) -> Option<Program> {
        let ch = Hash128::from_bytes(contract_src.trim().as_bytes()).short_hex();
        let path = self.root.join("contracts").join(format!("{ch}.nma"));
        let bytes = fs::read(path).ok()?;
        decode_program(&bytes).ok()
    }

    /// Cache a synthesized `Program` keyed by both its `.nmac` contract hash and its Merkle root.
    pub fn put_by_contract(&self, contract_src: &str, prog: &Program) -> Result<PathBuf, String> {
        let _ = self.put_program(prog)?;
        let ch = Hash128::from_bytes(contract_src.trim().as_bytes()).short_hex();
        let path = self.root.join("contracts").join(format!("{ch}.nma"));
        let bytes = encode_program(prog);
        fs::write(&path, bytes).map_err(|e| format!("contract cache write failed: {e}"))?;
        Ok(path)
    }

    /// Retrieve or store generated NVIDIA PTX keyed by `(program_merkle_root, sm_target)`.
    pub fn get_ptx(&self, hash: Hash128, sm_target: &str) -> Option<String> {
        let path = self.root.join("ptx").join(format!("{}_{}.ptx", hash.short_hex(), sm_target));
        fs::read_to_string(path).ok()
    }

    pub fn put_ptx(&self, hash: Hash128, sm_target: &str, ptx: &str) -> Result<PathBuf, String> {
        let path = self.root.join("ptx").join(format!("{}_{}.ptx", hash.short_hex(), sm_target));
        fs::write(&path, ptx).map_err(|e| format!("ptx cache write failed: {e}"))?;
        Ok(path)
    }
}
