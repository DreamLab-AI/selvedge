//! Synthetic fixtures: a minimal GGUF writer and a safetensors writer.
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

pub const GGML_F32: u32 = 0;
pub const GGML_F16: u32 = 1;
pub const GGML_Q8_0: u32 = 8;
pub const GGML_Q4_K: u32 = 12;
pub const GGML_F64: u32 = 28;
pub const GGML_BF16: u32 = 30;
pub const GGML_UNASSIGNED: u32 = 200;

const GGUF_STRING: u32 = 8;

fn gguf_string(bytes: &[u8]) -> Vec<u8> {
    let mut out = (bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(bytes);
    out
}

/// One tensor: name, dimensions (innermost first), GGML type, data.
pub struct T<'a> {
    pub name: &'a str,
    pub dims: &'a [u64],
    pub ty: u32,
    pub data: Vec<u8>,
}

/// GGUF v3 with one string metadata entry `general.name` and the tensors
/// laid out in order, each at a 32-byte aligned relative offset, the file
/// padded to 32 at the end.
pub fn gguf(name: &str, tensors: &[T<'_>]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&gguf_string(b"general.name"));
    out.extend_from_slice(&GGUF_STRING.to_le_bytes());
    out.extend_from_slice(&gguf_string(name.as_bytes()));
    let mut offset = 0u64;
    let mut offsets = Vec::new();
    for t in tensors {
        out.extend_from_slice(&gguf_string(t.name.as_bytes()));
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ty.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offsets.push(offset);
        offset = (offset + t.data.len() as u64).next_multiple_of(32);
    }
    out.resize(out.len().next_multiple_of(32), 0);
    let data_offset = out.len();
    for (t, rel) in tensors.iter().zip(offsets) {
        out.resize(data_offset + rel as usize, 0);
        out.extend_from_slice(&t.data);
    }
    out.resize(out.len().next_multiple_of(32), 0);
    out
}

/// Safetensors with the tensors in order: (name, dtype, shape, data).
pub fn safetensors(tensors: &[(&str, &str, &[u64], Vec<u8>)]) -> Vec<u8> {
    let mut json = String::from("{");
    let mut at = 0usize;
    for (i, (name, dtype, shape, data)) in tensors.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
        json.push_str(&format!(
            r#""{name}":{{"dtype":"{dtype}","shape":[{}],"data_offsets":[{at},{}]}}"#,
            shape.join(","),
            at + data.len()
        ));
        at += data.len();
    }
    json.push('}');
    while json.len() % 8 != 0 {
        json.push(' ');
    }
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(json.as_bytes());
    for (.., data) in tensors {
        out.extend_from_slice(data);
    }
    out
}

pub fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn f16s(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
        .collect()
}

/// Q8_0 blocks with scale `d` (as f16 bits) and quants `q(block, j)`.
pub fn q8_blocks(blocks: usize, scale: [u8; 2], q: impl Fn(usize, usize) -> i8) -> Vec<u8> {
    let mut out = Vec::new();
    for b in 0..blocks {
        out.extend_from_slice(&scale);
        out.extend((0..32).map(|j| q(b, j).to_le_bytes()[0]));
    }
    out
}
