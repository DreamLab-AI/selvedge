//! Safetensors files: order, dtypes, metadata digests and coverage.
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
use safetensors::Dtype as St;
use selvedge_tensor::{Dtype, Error, Format, MetaValue, ScalarKind, ValueKind};

fn raw(json: &str, data: &[u8]) -> Vec<u8> {
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(json.as_bytes());
    out.extend_from_slice(data);
    out
}

#[test]
fn reads_what_the_reference_serialiser_writes() {
    let bytes = safetensors_file(
        &[
            ("w", St::F32, vec![2, 2], f32_bytes(&[1.0, 2.0, 3.0, 4.0])),
            ("h", St::F16, vec![2], vec![0x00, 0x3c, 0x00, 0xc0]),
            ("b", St::BF16, vec![1], vec![0x49, 0x40]),
            ("i", St::I64, vec![1], (-5i64).to_le_bytes().to_vec()),
            ("f4", St::F4, vec![4], vec![0x12, 0x34]),
            ("e", St::U8, vec![0], Vec::new()),
        ],
        &[("format", "pt")],
    );
    let file = open(&bytes);
    assert_eq!(file.format(), Format::Safetensors);
    assert_eq!(file.format_version(), None);
    assert_eq!(file.alignment(), None);
    assert_eq!(file.header_len(), file.data_offset());
    let get = |name: &str| file.to_f32(file.tensor(name).unwrap());
    assert_eq!(get("w").unwrap(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(get("h").unwrap(), [1.0, -2.0]);
    assert_eq!(get("b").unwrap(), [3.140625]);
    assert_eq!(get("i").unwrap(), [-5.0]);
    assert_eq!(get("e").unwrap(), Vec::<f32>::new());
    let f4 = file.tensor("f4").unwrap();
    assert_eq!((f4.dtype, f4.len), (Dtype::F4, 2));
    assert!(matches!(
        file.to_f32(f4),
        Err(Error::Unsupported(Dtype::F4))
    ));

    let manifest = file.manifest().unwrap();
    assert_eq!(manifest.format, "safetensors");
    assert_eq!(manifest.file_sha256, sha256_hex(&bytes));
    assert!(manifest.unclaimed.is_empty());
    assert_exact_cover(&manifest);
    let format = &manifest.metadata["format"];
    assert_eq!(format.kind, "string");
    assert_eq!(format.preview.as_deref(), Some("pt"));
    // The digest covers the JSON literal exactly as stored, quotes included.
    assert_eq!(format.sha256, sha256_hex(b"\"pt\""));
    assert_eq!(format.len, 4);
}

#[test]
fn keeps_file_order_for_tensors_and_metadata() {
    let json = r#"{"z":{"dtype":"F32","shape":[1],"data_offsets":[4,8]},"__metadata__":{"b":"2","a":"A"},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let file = open(&raw(json, &f32_bytes(&[1.0, 2.0])));
    let names: Vec<&str> = file.tensors().iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["z", "a"]);
    assert_eq!(file.tensor("z").unwrap().index, 0);
    assert!(file.tensor("z").unwrap().offset > file.tensor("a").unwrap().offset);
    let keys: Vec<&str> = file.metadata().iter().map(|m| m.key.as_str()).collect();
    assert_eq!(keys, ["b", "a"]);
    let a = file.meta("a").unwrap();
    assert_eq!(a.kind, ValueKind::Scalar(ScalarKind::String));
    assert_eq!(file.meta_value(a).unwrap(), MetaValue::String(b"A"));
    assert_eq!(file.meta_bytes(a).unwrap(), br#""A""#);
    assert_exact_cover(&file.manifest().unwrap());
}

#[test]
fn diff_sees_a_changed_metadata_value_and_a_changed_tensor() {
    let a = safetensors_file(
        &[("w", St::F32, vec![1], f32_bytes(&[1.0]))],
        &[("note", "one")],
    );
    let b = safetensors_file(
        &[("w", St::F32, vec![1], f32_bytes(&[1.0]))],
        &[("note", "two")],
    );
    let diff = manifest(&a).diff(&manifest(&b));
    assert_eq!(diff.metadata_changed.len(), 1);
    assert!(diff.tensors_changed.is_empty());
    let c = safetensors_file(
        &[("w", St::F32, vec![1], f32_bytes(&[2.0]))],
        &[("note", "one")],
    );
    let diff = manifest(&a).diff(&manifest(&c));
    let names: Vec<&str> = diff.changed_tensor_names().collect();
    assert_eq!(names, ["w"]);
    assert!(!diff.structure_changed);
}

#[test]
fn null_metadata_is_treated_as_absent_like_the_reference_reader() {
    let json = r#"{"__metadata__":null,"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let bytes = raw(json, &f32_bytes(&[1.0]));
    assert!(safetensors::SafeTensors::read_metadata(&bytes).is_ok());
    let file = open(&bytes);
    assert!(file.metadata().is_empty());
    assert_eq!(file.tensors().len(), 1);
}

#[test]
fn empty_names_and_nul_characters_are_refused_as_in_gguf() {
    let tensor = r#"{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#;
    let headers = [
        format!(r#"{{"":{tensor}}}"#),
        format!(r#"{{"a\u0000b":{tensor}}}"#),
        format!(r#"{{"__metadata__":{{"k\u0000":"v"}},"w":{tensor}}}"#),
        format!(r#"{{"__metadata__":{{"":"v"}},"w":{tensor}}}"#),
    ];
    for header in headers {
        let bytes = raw(&header, &f32_bytes(&[1.0]));
        let error = selvedge_tensor::TensorFile::from_bytes(bytes).err();
        assert!(
            matches!(error, Some(Error::Malformed(_))),
            "{header}: {error:?}"
        );
    }
    // A NUL in a metadata value is data, not a name, and stays allowed.
    let header = format!(r#"{{"__metadata__":{{"k":"v\u0000"}},"w":{tensor}}}"#);
    assert!(selvedge_tensor::TensorFile::from_bytes(raw(&header, &f32_bytes(&[1.0]))).is_ok());
}
