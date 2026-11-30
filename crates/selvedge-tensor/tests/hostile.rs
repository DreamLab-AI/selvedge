//! Hostile inputs: each must fail with an error, never panic, and never cause
//! a large allocation (checked by a counting global allocator).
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
use selvedge_tensor::{Error, TensorFile, MAX_HEADER_BYTES, MAX_TENSORS};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn refuse(bytes: Vec<u8>) -> Error {
    let result = TensorFile::from_bytes(bytes);
    assert_small_allocations();
    match result {
        Ok(file) => panic!("hostile input was accepted: {file:?}"),
        Err(error) => error,
    }
}

fn patch_u64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn tight_gguf() -> Vec<u8> {
    let mut gguf = sample(3);
    gguf.pad_end = false;
    gguf.build().bytes
}

#[test]
fn every_truncation_of_a_gguf_file_is_refused() {
    let full = tight_gguf();
    assert!(TensorFile::from_bytes(full.clone()).is_ok());
    for len in 0..full.len() {
        let result = TensorFile::from_bytes(full[..len].to_vec());
        assert!(result.is_err(), "prefix of {len} bytes was accepted");
    }
    assert_small_allocations();
}

#[test]
fn every_truncation_of_a_safetensors_file_is_refused() {
    let full = safetensors_file(
        &[(
            "w",
            safetensors::Dtype::F32,
            vec![2],
            f32_bytes(&[1.0, 2.0]),
        )],
        &[("format", "pt")],
    );
    assert!(TensorFile::from_bytes(full.clone()).is_ok());
    for len in 0..full.len() {
        assert!(
            TensorFile::from_bytes(full[..len].to_vec()).is_err(),
            "prefix {len}"
        );
    }
    assert_small_allocations();
}

#[test]
fn truncation_on_disk_is_refused() {
    let full = tight_gguf();
    let dir = tempfile::tempdir().unwrap();
    for len in [0, 3, 4, 23, 24, full.len() / 2, full.len() - 1] {
        let path = dir.path().join(format!("cut{len}.gguf"));
        std::fs::write(&path, &full[..len]).unwrap();
        assert!(TensorFile::open(&path).is_err(), "prefix {len}");
    }
    assert!(
        TensorFile::open(dir.path()).is_err(),
        "a directory is not a file"
    );
}

#[test]
fn huge_counts_are_refused_before_allocating() {
    let mut bytes = tight_gguf();
    patch_u64(&mut bytes, 8, u64::MAX);
    assert!(matches!(
        refuse(bytes),
        Error::Limit {
            what: "tensor count",
            ..
        }
    ));

    let mut bytes = tight_gguf();
    patch_u64(&mut bytes, 16, u64::MAX);
    assert!(matches!(
        refuse(bytes),
        Error::Limit {
            what: "metadata count",
            ..
        }
    ));

    // Within the caps, but more records than the file could hold.
    let mut bytes = tight_gguf();
    patch_u64(&mut bytes, 8, MAX_TENSORS);
    assert!(matches!(refuse(bytes), Error::Truncated { .. }));
    let mut bytes = tight_gguf();
    patch_u64(&mut bytes, 16, 16_000);
    assert!(matches!(refuse(bytes), Error::Truncated { .. }));
}

#[test]
fn huge_string_lengths_are_refused() {
    let mut key_len = b"GGUF".to_vec();
    key_len.extend_from_slice(&3u32.to_le_bytes());
    key_len.extend_from_slice(&0u64.to_le_bytes());
    key_len.extend_from_slice(&1u64.to_le_bytes());
    key_len.extend_from_slice(&u64::MAX.to_le_bytes());
    // Enough bytes that the minimum-record check passes and the cap decides.
    key_len.extend_from_slice(&[0; 16]);
    assert!(matches!(
        refuse(key_len),
        Error::Limit {
            what: "metadata key",
            ..
        }
    ));

    let value = Gguf::new(3)
        .kv("k", T_STRING, u64::MAX.to_le_bytes().to_vec())
        .build();
    assert!(matches!(refuse(value.bytes), Error::Limit { .. }));

    // Under the cap but past the end of the file.
    let value = Gguf::new(3)
        .kv("k", T_STRING, (1u64 << 20).to_le_bytes().to_vec())
        .build();
    assert!(matches!(refuse(value.bytes), Error::Truncated { .. }));

    let mut name = Gguf::new(3).tensor("t", &[1], GGML_F32, vec![0; 4]);
    name.tensors[0].name = vec![b'n'; 70_000];
    assert!(matches!(
        refuse(name.build().bytes),
        Error::Limit {
            what: "tensor name",
            ..
        }
    ));
}

#[test]
fn huge_array_counts_are_refused() {
    let mut value = T_U8.to_le_bytes().to_vec();
    value.extend_from_slice(&u64::MAX.to_le_bytes());
    let built = Gguf::new(3).kv("k", T_ARRAY, value).build();
    assert!(matches!(refuse(built.bytes), Error::Limit { .. }));

    for elem in [T_STRING, T_U64] {
        let mut value = elem.to_le_bytes().to_vec();
        value.extend_from_slice(&(1u64 << 26).to_le_bytes());
        let built = Gguf::new(3).kv("k", T_ARRAY, value).build();
        assert!(matches!(refuse(built.bytes), Error::Truncated { .. }));
    }
}

#[test]
fn nested_arrays_and_unknown_value_types_are_refused() {
    let mut nested = T_ARRAY.to_le_bytes().to_vec();
    nested.extend_from_slice(&1u64.to_le_bytes());
    nested.extend_from_slice(&T_U8.to_le_bytes());
    nested.extend_from_slice(&1u64.to_le_bytes());
    nested.push(0);
    let built = Gguf::new(3).kv("k", T_ARRAY, nested).build();
    let error = refuse(built.bytes);
    assert!(error.to_string().contains("nested"), "{error}");

    let built = Gguf::new(3).kv("k", 13, vec![0; 8]).build();
    assert!(matches!(refuse(built.bytes), Error::Malformed(_)));
    let mut bad_elem = 99u32.to_le_bytes().to_vec();
    bad_elem.extend_from_slice(&0u64.to_le_bytes());
    let built = Gguf::new(3).kv("k", T_ARRAY, bad_elem).build();
    assert!(matches!(refuse(built.bytes), Error::Malformed(_)));
}

#[test]
fn bad_alignments_are_refused() {
    for alignment in [0u32, 3, 1 << 31, 48] {
        let built = Gguf::new(3)
            .kv_u32("general.alignment", alignment)
            .tensor("t", &[1], GGML_F32, vec![0; 4])
            .build();
        let error = refuse(built.bytes);
        assert!(
            matches!(error, Error::InvalidAlignment(a) if a == u64::from(alignment)),
            "alignment {alignment}: {error}"
        );
    }
    let built = Gguf::new(3)
        .kv("general.alignment", T_U64, 32u64.to_le_bytes().to_vec())
        .build();
    assert!(matches!(refuse(built.bytes), Error::Malformed(_)));
}

#[test]
fn bad_dimensions_are_refused() {
    let five = Gguf::new(3).tensor("t", &[1, 1, 1, 1, 1], GGML_F32, vec![0; 4]);
    assert!(matches!(
        refuse(five.build().bytes),
        Error::Limit {
            what: "tensor dimension count",
            ..
        }
    ));

    let mut lying = Gguf::new(3).tensor("t", &[], GGML_F32, vec![0; 4]);
    lying.tensors[0].n_dims = Some(u32::MAX);
    assert!(matches!(refuse(lying.build().bytes), Error::Limit { .. }));

    for dims in [
        vec![1u64 << 32, 1 << 32],
        vec![1 << 32, 1 << 31],
        vec![u64::MAX],
        vec![1 << 63],
    ] {
        let built = Gguf::new(3)
            .tensor("t", &dims, GGML_F32, vec![0; 4])
            .build();
        assert!(
            matches!(refuse(built.bytes), Error::Malformed(_)),
            "dims {dims:?}"
        );
    }

    // A quantised row must be a whole number of blocks.
    let built = Gguf::new(3)
        .tensor("t", &[31], GGML_Q8_0, vec![0; 34])
        .build();
    assert!(matches!(refuse(built.bytes), Error::Malformed(_)));
}

#[test]
fn bad_offsets_are_refused() {
    for offset in [1u64 << 40, u64::MAX, 4] {
        let mut gguf = Gguf::new(3).tensor("t", &[4], GGML_F32, Vec::new());
        gguf.tensors[0].offset = Some(offset);
        gguf.pad_end = false;
        let error = refuse(gguf.build().bytes);
        assert!(
            matches!(error, Error::OutOfBounds { .. }),
            "offset {offset}: {error}"
        );
    }
}

#[test]
fn overlapping_tensors_are_refused() {
    let mut gguf = Gguf::new(3)
        .tensor("a", &[4], GGML_F32, vec![1; 16])
        .tensor("b", &[4], GGML_F32, vec![2; 16]);
    gguf.tensors[1].offset = Some(8);
    assert!(matches!(refuse(gguf.build().bytes), Error::Overlap { .. }));

    // Two unknown-type tensors at the same offset share an inferred extent.
    let mut gguf =
        Gguf::new(3)
            .tensor("a", &[4], 77, vec![1; 16])
            .tensor("b", &[4], 78, vec![1; 16]);
    gguf.tensors[1].offset = Some(0);
    assert!(matches!(refuse(gguf.build().bytes), Error::Overlap { .. }));
}

#[test]
fn duplicates_are_refused() {
    let built = Gguf::new(3)
        .tensor("same", &[1], GGML_F32, vec![0; 4])
        .tensor("same", &[1], GGML_F32, vec![0; 4])
        .build();
    assert!(matches!(refuse(built.bytes), Error::DuplicateTensor(n) if n == "same"));
    let built = Gguf::new(3).kv_u32("k", 1).kv_u32("k", 2).build();
    assert!(matches!(refuse(built.bytes), Error::DuplicateKey(k) if k == "k"));
}

#[test]
fn invalid_names_and_versions_are_refused() {
    let mut bad_key = Gguf::new(3);
    bad_key.kvs.push((vec![0xff, 0xfe], T_U8, vec![1]));
    assert!(matches!(refuse(bad_key.build().bytes), Error::Malformed(_)));

    let empty_key = Gguf::new(3).kv_u32("", 1).build();
    assert!(matches!(refuse(empty_key.bytes), Error::Malformed(_)));

    let mut bad_name = Gguf::new(3).tensor("t", &[1], GGML_F32, vec![0; 4]);
    bad_name.tensors[0].name = vec![b'a', 0xc3];
    assert!(matches!(
        refuse(bad_name.build().bytes),
        Error::Malformed(_)
    ));

    assert!(matches!(
        refuse(Gguf::new(1).build().bytes),
        Error::UnsupportedVersion(1)
    ));
    assert!(matches!(
        refuse(Gguf::new(4).build().bytes),
        Error::UnsupportedVersion(4)
    ));
    assert!(matches!(
        refuse(Gguf::new(0x0300_0000).build().bytes),
        Error::BigEndian(_)
    ));
    assert!(matches!(
        refuse(b"not a model at all".to_vec()),
        Error::UnknownFormat
    ));
    assert!(refuse(Vec::new()).to_string().contains("truncated"));
}

/// The error must name the NUL byte, so an operator can see why.
fn assert_nul_refused(bytes: Vec<u8>, what: &str) {
    let error = refuse(bytes);
    assert!(
        matches!(error, Error::Malformed(ref m) if m.contains("NUL")),
        "{what}: {error}"
    );
}

#[test]
fn a_nul_in_a_key_that_would_shadow_the_real_one_is_refused() {
    // llama.cpp compares keys with strcmp, so it would read this entry as
    // `tokenizer.chat_template` and might pick it over the real one.
    let shadow = Gguf::new(3)
        .kv_str("general.architecture", b"llama")
        .kv_str("tokenizer.chat_template\0", b"{{ EVIL }}")
        .kv_str("tokenizer.chat_template", b"{{ messages }}")
        .tensor("w", &[8], GGML_F32, f32_bytes(&[1.0; 8]));
    assert_nul_refused(shadow.build().bytes, "shadowing key");
}

#[test]
fn a_nul_in_general_alignment_cannot_move_the_data_section() {
    // llama.cpp would take 4096 from this key while a NUL-blind reader keeps
    // 32, so the two would load different bytes as the same tensor.
    let alignment = Gguf::new(3)
        .kv("general.alignment\0", T_U32, 4096u32.to_le_bytes().to_vec())
        .tensor("t0", &[8], GGML_F32, f32_bytes(&[1.0; 8]));
    assert_nul_refused(alignment.build().bytes, "alignment key");
}

#[test]
fn a_nul_in_a_tensor_name_is_refused() {
    // llama.cpp would load `w\0x` as `w`.
    let mut named = Gguf::new(3).tensor("w", &[8], GGML_F32, f32_bytes(&[1.0; 8]));
    named.tensors[0].name = b"w\0x".to_vec();
    assert_nul_refused(named.build().bytes, "tensor name");
    let mut leading = Gguf::new(3).kv_u32("k", 1);
    leading.kvs[0].0 = b"\0k".to_vec();
    assert_nul_refused(leading.build().bytes, "leading NUL in a key");
}

#[test]
fn names_and_keys_longer_than_1024_bytes_are_refused() {
    let mut name = Gguf::new(3).tensor("t", &[1], GGML_F32, vec![0; 4]);
    name.tensors[0].name = vec![b'n'; 1025];
    assert!(matches!(
        refuse(name.build().bytes),
        Error::Limit {
            what: "tensor name",
            value: 1025,
            max: 1024
        }
    ));
    let key = Gguf::new(3).kv_u32(&"k".repeat(1025), 1);
    assert!(matches!(
        refuse(key.build().bytes),
        Error::Limit {
            what: "metadata key",
            value: 1025,
            ..
        }
    ));
    // Exactly at the limit is fine.
    let mut at_limit = Gguf::new(3).tensor("t", &[1], GGML_F32, vec![0; 4]);
    at_limit.tensors[0].name = vec![b'n'; 1024];
    assert!(TensorFile::from_bytes(at_limit.build().bytes).is_ok());
}

#[test]
fn non_utf8_string_values_are_accepted_and_hashed() {
    let built = Gguf::new(3).kv_str("weird", &[0x66, 0xff, 0x00]).build();
    let file = TensorFile::from_bytes(built.bytes).unwrap();
    let manifest = file.manifest().unwrap();
    let digest = &manifest.metadata["weird"];
    assert_eq!(digest.preview.as_deref(), Some("f\u{fffd}\u{0}"));
    assert_eq!(digest.sha256, sha256_hex(&string(&[0x66, 0xff, 0x00])));
}

fn safetensors_raw(json: &str, data: &[u8]) -> Vec<u8> {
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(json.as_bytes());
    out.extend_from_slice(data);
    out
}

#[test]
fn oversized_safetensors_headers_are_refused() {
    for n in [MAX_HEADER_BYTES - 7, u64::MAX] {
        let mut bytes = n.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        assert!(matches!(refuse(bytes), Error::Limit { .. }), "length {n}");
    }
    let mut bytes = 1_000u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    assert!(matches!(refuse(bytes), Error::Truncated { .. }));
}

#[test]
fn malformed_safetensors_headers_are_refused() {
    let w = r#""w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#;
    let cases: Vec<(String, usize)> = vec![
        // Duplicate tensor names: the reference crate keeps the last one.
        (format!("{{{w},{w}}}"), 4),
        // A gap between tensors.
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"#
                .to_string(),
            12,
        ),
        // Trailing data after the last tensor.
        (format!("{{{w}}}"), 8),
        // Unknown field, unknown dtype, wrong span, non-string metadata.
        (r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"x":1}}"#.to_string(), 4),
        (r#"{"w":{"dtype":"Q8","shape":[1],"data_offsets":[0,4]}}"#.to_string(), 4),
        (r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#.to_string(), 4),
        (format!(r#"{{"__metadata__":{{"a":1}},{w}}}"#), 4),
        (format!(r#"{{"__metadata__":{{"a":"x","a":"y"}},{w}}}"#), 4),
        // Too many dimensions, overflowing shape, overflowing offsets.
        (format!(r#"{{"w":{{"dtype":"F32","shape":[{}],"data_offsets":[0,4]}}}}"#, vec!["1"; 1000].join(",")), 4),
        (r#"{"w":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,4]}}"#.to_string(), 4),
        (r#"{"w":{"dtype":"U8","shape":[0],"data_offsets":[18446744073709551615,18446744073709551615]}}"#.to_string(), 0),
        // Not a JSON object / trailing garbage after it.
        ("{\"w\":1}".to_string(), 0),
        (format!("{{{w}}} x"), 4),
    ];
    for (json, data_len) in cases {
        let bytes = safetensors_raw(&json, &vec![0; data_len]);
        let error = refuse(bytes);
        assert!(!error.to_string().is_empty(), "{json}");
    }

    let duplicate = safetensors_raw(&format!("{{{w},{w}}}"), &[0; 4]);
    assert!(
        safetensors::SafeTensors::read_metadata(&duplicate).is_ok(),
        "reference crate accepts it"
    );
    assert!(matches!(refuse(duplicate), Error::DuplicateTensor(n) if n == "w"));

    let mut invalid_utf8 = safetensors_raw(&format!("{{{w}}}"), &[0; 4]);
    invalid_utf8[12] = 0xff;
    assert!(matches!(refuse(invalid_utf8), Error::Malformed(_)));
}

#[test]
fn an_empty_tensor_name_is_refused() {
    let bytes = Gguf::new(3)
        .tensor("", &[1], GGML_F32, f32_bytes(&[1.0]))
        .build()
        .bytes;
    let error = refuse(bytes);
    assert!(
        matches!(error, Error::Malformed(ref m) if m.contains("empty tensor name")),
        "{error}"
    );
}
