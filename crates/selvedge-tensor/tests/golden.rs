//! A golden GGUF file whose bytes do not come from this crate's writer.
//!
//! The file is hand-encoded below rather than produced by gguf-py, so its
//! bytes are independent of any writer. It is encoded field by field from
//! the GGUF specification (little-endian; strings are a `u64` length then bytes; the data section
//! starts at the directory's end rounded up to `general.alignment`, default
//! 32; each tensor's data is padded to the alignment). The expected offsets
//! and values are derived from the specification in the comments, not by
//! running any writer; only the manifest root digest is pinned from this
//! crate's own output.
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

use common::sha256_hex;
use selvedge_tensor::{Dtype, Manifest, MetaValue, TensorFile};

/// The file, one field per line.
const GOLDEN: &[&[u8]] = &[
    // Header: magic, version 3, 2 tensors, 2 metadata entries.     [0, 24)
    b"GGUF",
    b"\x03\x00\x00\x00",
    b"\x02\x00\x00\x00\x00\x00\x00\x00",
    b"\x02\x00\x00\x00\x00\x00\x00\x00",
    // general.architecture: string "llama".                        [24, 69)
    b"\x14\x00\x00\x00\x00\x00\x00\x00",
    b"general.architecture",
    b"\x08\x00\x00\x00",
    b"\x05\x00\x00\x00\x00\x00\x00\x00",
    b"llama",
    // tokenizer.ggml.tokens: array of 3 strings "<s>", "hi", "é".  [69, 145)
    b"\x15\x00\x00\x00\x00\x00\x00\x00",
    b"tokenizer.ggml.tokens",
    b"\x09\x00\x00\x00",
    b"\x08\x00\x00\x00",
    b"\x03\x00\x00\x00\x00\x00\x00\x00",
    b"\x03\x00\x00\x00\x00\x00\x00\x00<s>",
    b"\x02\x00\x00\x00\x00\x00\x00\x00hi",
    b"\x02\x00\x00\x00\x00\x00\x00\x00\xc3\xa9",
    // Tensor "w.f32": 2 dims, ne = [3, 2], type 0 (F32), offset 0.  [145, 190)
    b"\x05\x00\x00\x00\x00\x00\x00\x00w.f32",
    b"\x02\x00\x00\x00",
    b"\x03\x00\x00\x00\x00\x00\x00\x00",
    b"\x02\x00\x00\x00\x00\x00\x00\x00",
    b"\x00\x00\x00\x00",
    b"\x00\x00\x00\x00\x00\x00\x00\x00",
    // Tensor "w.q8": 2 dims, ne = [32, 3], type 8 (Q8_0), offset 32. [190, 234)
    b"\x04\x00\x00\x00\x00\x00\x00\x00w.q8",
    b"\x02\x00\x00\x00",
    b"\x20\x00\x00\x00\x00\x00\x00\x00",
    b"\x03\x00\x00\x00\x00\x00\x00\x00",
    b"\x08\x00\x00\x00",
    b"\x20\x00\x00\x00\x00\x00\x00\x00",
    // Padding to the 32-byte boundary: 22 zero bytes.               [234, 256)
    b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
    // w.f32 data: 1, 2, 3, 4, 5, 6 as f32, then 8 bytes of padding.  [256, 288)
    b"\x00\x00\x80\x3f\x00\x00\x00\x40\x00\x00\x40\x40",
    b"\x00\x00\x80\x40\x00\x00\xa0\x40\x00\x00\xc0\x40",
    b"\x00\x00\x00\x00\x00\x00\x00\x00",
    // w.q8 data: three 34-byte blocks (f16 scale, 32 signed bytes).  [288, 390)
    // Row 0: d = 1.0 (0x3c00), q = 0..31.
    b"\x00\x3c",
    b"\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d\x1e\x1f",
    // Row 1: d = 0.5 (0x3800), q = 32..63.
    b"\x00\x38",
    b"\x20\x21\x22\x23\x24\x25\x26\x27\x28\x29\x2a\x2b\x2c\x2d\x2e\x2f\x30\x31\x32\x33\x34\x35\x36\x37\x38\x39\x3a\x3b\x3c\x3d\x3e\x3f",
    // Row 2: d = 2.0 (0x4000), q = -1..-32.
    b"\x00\x40",
    b"\xff\xfe\xfd\xfc\xfb\xfa\xf9\xf8\xf7\xf6\xf5\xf4\xf3\xf2\xf1\xf0\xef\xee\xed\xec\xeb\xea\xe9\xe8\xe7\xe6\xe5\xe4\xe3\xe2\xe1\xe0",
    // Padding of the last tensor to the alignment: 26 zero bytes.   [390, 416)
    b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
];

/// The manifest's root digest, pinned from this crate's output. It changes
/// only if the file, the manifest schema or the canonical form changes.
const ROOT_SHA256: &str = "7ce0fa475ec1e116a7b491c517c128ba8e9303a369e0e08d2dcc200bc78beb58";

fn golden() -> Vec<u8> {
    GOLDEN.concat()
}

#[test]
fn the_hand_encoded_file_reads_as_the_specification_says() {
    let bytes = golden();
    assert_eq!(bytes.len(), 416);
    let file = TensorFile::from_bytes(bytes.clone()).unwrap();
    assert_eq!(file.format_version(), Some(3));
    assert_eq!(file.alignment(), Some(32));
    assert_eq!(file.header_len(), 234);
    assert_eq!(file.data_offset(), 256);

    let arch = file.meta("general.architecture").unwrap();
    assert_eq!(file.meta_value(arch).unwrap(), MetaValue::String(b"llama"));
    let tokens = file.meta("tokenizer.ggml.tokens").unwrap();
    let MetaValue::Array(array) = file.meta_value(tokens).unwrap() else {
        panic!("tokens are an array");
    };
    assert_eq!(array.iter().len(), 3);
    let words: Vec<String> = array.iter().map(|v| v.to_string()).collect();
    assert_eq!(words, ["<s>", "hi", "é"]);

    let f = file.tensor("w.f32").unwrap();
    assert_eq!((f.dtype, f.offset, f.len), (Dtype::F32, 256, 24));
    assert_eq!((f.rows(), f.cols()), (Some(2), Some(3)));
    assert_eq!(file.row_f32(f, 0).unwrap(), [1.0, 2.0, 3.0]);
    assert_eq!(file.row_f32(f, 1).unwrap(), [4.0, 5.0, 6.0]);
    assert_eq!(file.column_f32(f, 1).unwrap(), [2.0, 5.0]);

    let q = file.tensor("w.q8").unwrap();
    assert_eq!((q.dtype, q.offset, q.len), (Dtype::Q8_0, 288, 102));
    assert_eq!((q.rows(), q.cols()), (Some(3), Some(32)));
    let row0: Vec<f32> = (0..32).map(|i| i as f32).collect();
    let row1: Vec<f32> = (32..64).map(|i| i as f32 * 0.5).collect();
    let row2: Vec<f32> = (0..32).map(|i| (-1 - i) as f32 * 2.0).collect();
    assert_eq!(file.row_f32(q, 0).unwrap(), row0);
    assert_eq!(file.row_f32(q, 1).unwrap(), row1);
    assert_eq!(file.row_f32(q, 2).unwrap(), row2);
    assert_eq!(file.column_f32(q, 5).unwrap(), [5.0, 18.5, -12.0]);

    let manifest = file.manifest().unwrap();
    assert_eq!(manifest.file_sha256, sha256_hex(&bytes));
    assert_eq!(manifest.structure_sha256, sha256_hex(&bytes[..234]));
    assert_eq!(
        manifest.tensors["w.f32"].sha256,
        sha256_hex(&bytes[256..280])
    );
    assert_eq!(
        manifest.tensors["w.q8"].sha256,
        sha256_hex(&bytes[288..390])
    );
    let regions: Vec<(u64, u64, bool)> = manifest
        .unclaimed
        .iter()
        .map(|r| (r.offset, r.len, r.zero))
        .collect();
    assert_eq!(regions, [(234, 22, true), (280, 8, true), (390, 26, true)]);
    assert!(manifest.lints.is_empty(), "{:?}", manifest.lints);
    assert_eq!(manifest.type_table, 44);
}

#[test]
fn the_golden_manifest_root_digest_is_pinned() {
    let manifest = TensorFile::from_bytes(golden())
        .unwrap()
        .manifest()
        .unwrap();
    let json = manifest.to_canonical_json().unwrap();
    assert_eq!(manifest.root_sha256().unwrap(), sha256_hex(json.as_bytes()));
    assert_eq!(Manifest::from_json(&json).unwrap(), manifest);
    assert_eq!(manifest.root_sha256().unwrap(), ROOT_SHA256, "{json}");
}
