//! Limits are coherent: any file that opens yields a manifest `from_json`
//! accepts, its canonical size stays under `manifest_size_bound`, and the
//! manifest step's memory stays under the documented bound.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use common::*;
use selvedge_tensor::{
    manifest_size_bound, Manifest, TensorFile, MAX_MANIFEST_BYTES, MAX_NAME_LEN,
};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The allocation counters are process-wide, so these tests run one at a
/// time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// `len` bytes of text that expands as much as possible in canonical JSON
/// (C0 controls, six bytes each), made unique by a decimal prefix.
fn worst_name(i: usize, len: usize) -> Vec<u8> {
    let mut name = format!("{i:06}").into_bytes();
    name.resize(len, 0x01);
    name
}

/// A GGUF file built to maximise manifest size per header byte: maximal
/// control-character names and keys, four huge zero-element dimensions,
/// long-printing f64 scalars, 120-character control strings, and a gap
/// (an unclaimed region) after every non-empty tensor.
fn hostile_gguf(tensors: usize, metadata: usize, name_len: usize) -> Vec<u8> {
    let mut gguf = Gguf::new(3);
    for i in 0..metadata {
        let key = String::from_utf8(worst_name(i, name_len)).unwrap();
        gguf = if i % 2 == 0 {
            // 5e-324 prints as 0.000...0005, 326 characters.
            gguf.kv(&key, 12, f64::from_bits(1).to_le_bytes().to_vec())
        } else {
            gguf.kv_str(&key, &[0x02; 120])
        };
    }
    for i in 0..tensors {
        let name = String::from_utf8(worst_name(i, name_len)).unwrap();
        gguf = if i % 2 == 0 {
            let huge = 1u64 << 62;
            gguf.tensor(&name, &[0, huge, huge, huge], GGML_F32, Vec::new())
        } else {
            gguf.tensor(&name, &[1], GGML_F32, vec![0x7f; 4])
        };
    }
    // Space the non-empty tensors so each is followed by a non-zero gap.
    let mut next = 0u64;
    for spec in gguf.tensors.iter_mut().filter(|t| !t.data.is_empty()) {
        spec.offset = Some(next);
        next += 64;
    }
    let mut built = gguf.build().bytes;
    built.extend_from_slice(&[0x55; 3]);
    built
}

#[test]
fn hostile_manifests_stay_under_the_bound_and_verify_accepts_them() {
    let _serial = serial();
    for (tensors, metadata, name_len) in [
        (2_000, 200, MAX_NAME_LEN as usize),
        (4_000, 0, 8),
        (0, 1_000, MAX_NAME_LEN as usize),
        (3_000, 50, 7),
    ] {
        let bytes = hostile_gguf(tensors, metadata, name_len);
        let file = TensorFile::from_bytes(bytes).unwrap();
        let manifest = file.manifest().unwrap();
        let json = manifest.to_canonical_json().unwrap();
        let bound = manifest_size_bound(file.header_len(), tensors as u64, metadata as u64);
        assert!(
            (json.len() as u64) <= bound,
            "{tensors} tensors, {metadata} keys of {name_len} bytes: {} > bound {bound}",
            json.len()
        );
        assert_eq!(Manifest::from_json(&json).unwrap(), manifest);
    }
    // The bound at the caps is what makes every manifest readable.
    assert!(
        manifest_size_bound(
            selvedge_tensor::MAX_HEADER_BYTES,
            selvedge_tensor::MAX_TENSORS,
            selvedge_tensor::MAX_METADATA
        ) <= MAX_MANIFEST_BYTES
    );
}

#[test]
fn hostile_safetensors_names_stay_under_the_bound() {
    let _serial = serial();
    // Raw DEL and C1 characters are legal inside JSON strings and expand to
    // six-byte escapes in canonical JSON.
    let name = |i: usize| {
        let mut n = format!("{i:05}");
        while n.len() < MAX_NAME_LEN as usize - 2 {
            n.push(if n.len() % 3 == 0 { '\u{7f}' } else { '\u{85}' });
        }
        n
    };
    let count = 500;
    let mut json = String::from("{");
    for i in 0..count {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "\"{}\":{{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[{i},{}]}}",
            name(i),
            i + 1
        ));
    }
    json.push('}');
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(json.as_bytes());
    bytes.extend(std::iter::repeat_n(0u8, count));
    let file = TensorFile::from_bytes(bytes).unwrap();
    let manifest = file.manifest().unwrap();
    let text = manifest.to_canonical_json().unwrap();
    assert!((text.len() as u64) <= manifest_size_bound(file.header_len(), count as u64, 0));
    assert_eq!(Manifest::from_json(&text).unwrap(), manifest);
}

#[test]
fn manifest_memory_stays_under_the_documented_bound() {
    let _serial = serial();
    let (tensors, metadata) = (2_000u64, 200u64);
    let bytes = hostile_gguf(tensors as usize, metadata as usize, MAX_NAME_LEN as usize);
    let file = TensorFile::from_bytes(bytes).unwrap();
    let header = file.header_len();
    let before = reset_peak();
    let manifest = file.manifest().unwrap();
    let json = manifest.to_canonical_json().unwrap();
    let peak = PEAK.load(std::sync::atomic::Ordering::Relaxed) - before;
    // Documented: about five times the header, plus the canonical text,
    // plus about 2 KiB per tensor, metadata entry and unclaimed region, plus
    // up to 18 chunks in flight, each the smaller of 1 MiB and its region.
    let regions = manifest.unclaimed.len() as u64;
    let largest = manifest
        .tensors
        .values()
        .map(|t| t.len)
        .chain(manifest.unclaimed.iter().map(|r| r.len))
        .max()
        .unwrap_or(0)
        .min(1 << 20);
    let bound =
        5 * header + json.len() as u64 + 2048 * (tensors + metadata + regions) + 18 * largest;
    assert!(
        (peak as u64) <= bound,
        "peak {peak} bytes over a {header}-byte header and {}-byte manifest exceeds {bound}",
        json.len()
    );
}
