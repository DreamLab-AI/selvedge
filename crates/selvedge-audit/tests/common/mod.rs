//! Shared fixtures: a small GGUF writer (after selvedge-tensor's test
//! builder), a deterministic Gaussian generator and a Q8_0 encoder.
#![allow(
    dead_code,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

use selvedge_tensor::TensorFile;

pub const T_U32: u32 = 4;
pub const T_F32: u32 = 6;
pub const T_STRING: u32 = 8;

pub const GGML_F32: u32 = 0;
pub const GGML_Q8_0: u32 = 8;
pub const GGML_Q4_K: u32 = 12;

fn string(bytes: &[u8]) -> Vec<u8> {
    let mut out = (bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(bytes);
    out
}

fn align(n: usize, a: usize) -> usize {
    n.div_ceil(a) * a
}

/// A GGUF v3 file under construction, alignment 32.
/// Name, GGUF dims, ggml type and data.
type TensorSpec = (Vec<u8>, Vec<u64>, u32, Vec<u8>);

#[derive(Clone, Default)]
pub struct Gguf {
    kvs: Vec<(Vec<u8>, u32, Vec<u8>)>,
    tensors: Vec<TensorSpec>,
}

impl Gguf {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn kv_u32(mut self, key: &str, v: u32) -> Self {
        self.kvs
            .push((key.as_bytes().to_vec(), T_U32, v.to_le_bytes().to_vec()));
        self
    }

    pub fn kv_f32(mut self, key: &str, v: f32) -> Self {
        self.kvs
            .push((key.as_bytes().to_vec(), T_F32, v.to_le_bytes().to_vec()));
        self
    }

    pub fn kv_str(mut self, key: &str, v: &str) -> Self {
        self.kvs
            .push((key.as_bytes().to_vec(), T_STRING, string(v.as_bytes())));
        self
    }

    /// A tensor with GGUF dimensions (innermost first).
    pub fn tensor(mut self, name: &str, dims: &[u64], ty: u32, data: Vec<u8>) -> Self {
        self.tensors
            .push((name.as_bytes().to_vec(), dims.to_vec(), ty, data));
        self
    }

    /// An F32 matrix stored as `rows` runs of `cols` values (GGUF `[cols, rows]`).
    pub fn matrix(self, name: &str, rows: usize, cols: usize, values: &[f32]) -> Self {
        assert_eq!(values.len(), rows * cols, "{name}");
        self.tensor(
            name,
            &[cols as u64, rows as u64],
            GGML_F32,
            f32_bytes(values),
        )
    }

    pub fn build(&self) -> Vec<u8> {
        let a = 32usize;
        let mut rel = Vec::new();
        let mut cursor = 0usize;
        for t in &self.tensors {
            let off = align(cursor, a);
            rel.push(off);
            cursor = off + t.3.len();
        }
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (key, ty, value) in &self.kvs {
            out.extend_from_slice(&string(key));
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(value);
        }
        for (t, off) in self.tensors.iter().zip(&rel) {
            out.extend_from_slice(&string(&t.0));
            out.extend_from_slice(&(t.1.len() as u32).to_le_bytes());
            for d in &t.1 {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.2.to_le_bytes());
            out.extend_from_slice(&(*off as u64).to_le_bytes());
        }
        let data_offset = if self.tensors.is_empty() {
            out.len()
        } else {
            align(out.len(), a)
        };
        out.resize(data_offset, 0);
        for (t, off) in self.tensors.iter().zip(&rel) {
            let start = data_offset + off;
            if out.len() < start + t.3.len() {
                out.resize(start + t.3.len(), 0);
            }
            out[start..start + t.3.len()].copy_from_slice(&t.3);
        }
        let end = data_offset + align(out.len() - data_offset, a);
        out.resize(end, 0);
        out
    }

    pub fn open(&self) -> TensorFile {
        TensorFile::from_bytes(self.build()).expect("fixture opens")
    }
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// SplitMix64 with Box-Muller normals: deterministic on every platform.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }

    pub fn normals(&mut self, n: usize, scale: f64) -> Vec<f32> {
        (0..n).map(|_| (self.normal() * scale) as f32).collect()
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// One Q8_0 block: an f16 scale (given as bits) and 32 signed quants.
pub fn q8_block(scale_bits: u16, quants: &[i8; 32]) -> Vec<u8> {
    let mut out = scale_bits.to_le_bytes().to_vec();
    out.extend(quants.iter().map(|&q| q as u8));
    out
}

/// Dense row-major product `a (n × k) · b (k × m)`.
pub fn matmul(a: &[f64], b: &[f64], n: usize, k: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * m];
    for i in 0..n {
        for l in 0..k {
            for j in 0..m {
                out[i * m + j] += a[i * k + l] * b[l * m + j];
            }
        }
    }
    out
}

/// Singular values of a small dense matrix by power iteration with
/// deflation on `MᵀM`: an independent reference for the tests.
pub fn reference_singular_values(m: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut g = vec![0.0; cols * cols];
    for r in 0..rows {
        for i in 0..cols {
            for j in 0..cols {
                g[i * cols + j] += m[r * cols + i] * m[r * cols + j];
            }
        }
    }
    let mut out = Vec::new();
    for _ in 0..rows.min(cols) {
        let mut v: Vec<f64> = (0..cols).map(|i| 1.0 + i as f64 * 0.37).collect();
        let mut lambda = 0.0;
        for _ in 0..5000 {
            let w: Vec<f64> = (0..cols)
                .map(|i| (0..cols).map(|j| g[i * cols + j] * v[j]).sum())
                .collect();
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm == 0.0 {
                lambda = 0.0;
                break;
            }
            lambda = norm;
            v = w.iter().map(|x| x / norm).collect();
        }
        out.push(lambda.max(0.0).sqrt());
        for i in 0..cols {
            for j in 0..cols {
                g[i * cols + j] -= lambda * v[i] * v[j];
            }
        }
    }
    out
}
