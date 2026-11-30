//! GGUF round trips, dequantisation, manifests and diffs on well-formed files.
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
use selvedge_tensor::{Dtype, Error, Extent, Format, Manifest, MetaValue, TensorFile};

#[test]
fn round_trips_v2_and_v3() {
    for version in [2, 3] {
        let built = sample(version).build();
        let file = open(&built.bytes);
        assert_eq!(file.format(), Format::Gguf);
        assert_eq!(file.format_version(), Some(version));
        assert_eq!(file.alignment(), Some(32));
        assert_eq!(file.header_len(), built.header_len as u64);
        assert_eq!(file.data_offset(), built.data_offset as u64);
        assert_eq!(file.file_len(), built.bytes.len() as u64);

        let keys: Vec<&str> = file.metadata().iter().map(|m| m.key.as_str()).collect();
        assert_eq!(
            keys,
            [
                "general.architecture",
                "tokenizer.chat_template",
                "tokenizer.ggml.tokens",
                "llama.block_count"
            ]
        );
        let template = file.meta("tokenizer.chat_template").unwrap();
        assert_eq!(
            file.meta_value(template).unwrap(),
            MetaValue::String(b"{{ messages }}")
        );
        let blocks = file.meta("llama.block_count").unwrap();
        assert_eq!(file.meta_value(blocks).unwrap(), MetaValue::U32(2));
        let tokens = file.meta("tokenizer.ggml.tokens").unwrap();
        assert_eq!(tokens.count, 3);
        assert_eq!(tokens.kind.label(), "array<string>");
        let MetaValue::Array(array) = file.meta_value(tokens).unwrap() else {
            panic!("tokens are an array");
        };
        let words: Vec<String> = array.iter().map(|v| v.to_string()).collect();
        assert_eq!(words, ["<s>", "hello", "world"]);

        let names: Vec<&str> = file.tensors().iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["a.weight", "b.weight", "c.weight", "d.weight"]);
        let offsets: Vec<u64> = file.tensors().iter().map(|t| t.offset).collect();
        let expected: Vec<u64> = built.offsets.iter().map(|&o| o as u64).collect();
        assert_eq!(offsets, expected);
        let lens: Vec<u64> = file.tensors().iter().map(|t| t.len).collect();
        assert_eq!(lens, [12, 8, 34, 8]);
        for (i, t) in file.tensors().iter().enumerate() {
            assert_eq!(t.index, i);
            assert_eq!(t.extent, Extent::Computed);
        }
        let a = file.tensor("a.weight").unwrap();
        assert_eq!(
            file.bytes(a).unwrap(),
            f32_bytes(&[1.0, -2.0, 0.25]).as_slice()
        );
        assert_eq!(file.tensor("d.weight").unwrap().shape, [2, 2]);
    }
}

#[test]
fn non_default_alignments_place_data_on_their_boundary() {
    for alignment in [1u32, 64, 4096] {
        let built = sample(3).with_alignment(alignment).build();
        let file = open(&built.bytes);
        assert_eq!(file.alignment(), Some(u64::from(alignment)));
        assert_eq!(file.data_offset() % u64::from(alignment), 0);
        for t in file.tensors() {
            assert_eq!(
                t.offset % u64::from(alignment),
                0,
                "{} at {}",
                t.name,
                t.offset
            );
        }
        assert_eq!(file.data_offset(), built.data_offset as u64);
        assert_exact_cover(&file.manifest().unwrap());
    }
}

#[test]
fn dequantises_f32_f16_bf16_and_q8_0() {
    let file = open(&sample(3).build().bytes);
    let get = |name: &str| file.to_f32(file.tensor(name).unwrap()).unwrap();
    assert_eq!(get("a.weight"), [1.0, -2.0, 0.25]);
    // 0x3c00 = 1, 0xc000 = -2, 0x3800 = 0.5, 0x7bff = 65504 (largest f16).
    assert_eq!(get("b.weight"), [1.0, -2.0, 0.5, 65504.0]);
    // d = 0.5 and q = -16..=15, so value = q / 2.
    let q8: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.5).collect();
    assert_eq!(get("c.weight"), q8);
    // 0x3f80 = 1, 0xc000 = -2, 0x4049 = 3.140625, 0x0000 = 0.
    assert_eq!(get("d.weight"), [1.0, -2.0, 3.140625, 0.0]);
}

#[test]
fn q8_0_uses_the_per_block_scale() {
    let mut data = Vec::new();
    for (scale, q) in [([0x00u8, 0x40u8], 3i8), ([0x00, 0xbc], -7)] {
        // 0x4000 = 2.0, 0xbc00 = -1.0
        data.extend_from_slice(&scale);
        data.extend(std::iter::repeat_n(q as u8, 32));
    }
    let built = Gguf::new(3).tensor("q", &[64], GGML_Q8_0, data).build();
    let file = open(&built.bytes);
    let values = file.to_f32(file.tensor("q").unwrap()).unwrap();
    assert_eq!(values.len(), 64);
    assert!(values[..32].iter().all(|&v| v == 6.0));
    assert!(values[32..].iter().all(|&v| v == 7.0));
}

#[test]
fn integer_and_f64_tensors_convert() {
    let i32s: Vec<u8> = [-3i32, 7].iter().flat_map(|v| v.to_le_bytes()).collect();
    let f64s: Vec<u8> = [0.5f64, -1.25]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let built = Gguf::new(3)
        .tensor("i", &[2], 26, i32s)
        .tensor("f", &[2], 28, f64s)
        .tensor("b", &[2], 24, vec![0xff, 0x05])
        .build();
    let file = open(&built.bytes);
    assert_eq!(file.to_f32(file.tensor("i").unwrap()).unwrap(), [-3.0, 7.0]);
    assert_eq!(
        file.to_f32(file.tensor("f").unwrap()).unwrap(),
        [0.5, -1.25]
    );
    assert_eq!(file.to_f32(file.tensor("b").unwrap()).unwrap(), [-1.0, 5.0]);
}

#[test]
fn known_but_unsupported_type_is_sized_hashed_and_refused() {
    let data: Vec<u8> = (0..144u32).map(|i| (i * 7) as u8).collect();
    let built = Gguf::new(3)
        .tensor("k", &[256], GGML_Q4_K, data.clone())
        .tensor("after", &[1], GGML_F32, f32_bytes(&[9.0]))
        .build();
    let file = open(&built.bytes);
    let k = file.tensor("k").unwrap();
    assert_eq!(k.dtype, Dtype::Q4K);
    assert_eq!(k.len, 144);
    assert_eq!(file.bytes(k).unwrap(), data.as_slice());
    let manifest = file.manifest().unwrap();
    assert_eq!(manifest.tensors["k"].sha256, sha256_hex(&data));
    assert_eq!(manifest.tensors["k"].dtype, "q4_k");
    let err = file.to_f32(k).unwrap_err();
    assert!(matches!(err, Error::Unsupported(Dtype::Q4K)), "{err}");
    assert!(err.to_string().contains("q4_k"), "{err}");
}

#[test]
fn unknown_type_extent_is_inferred_to_the_next_tensor() {
    let built = Gguf::new(3)
        .tensor("x", &[3], GGML_F32, f32_bytes(&[1.0, 2.0, 3.0]))
        .tensor("y", &[5], 77, vec![0xab; 20])
        .tensor("z", &[1], GGML_F32, f32_bytes(&[4.0]))
        .build();
    let file = open(&built.bytes);
    let y = file.tensor("y").unwrap();
    assert_eq!(y.dtype, Dtype::Unknown(77));
    assert_eq!(y.extent, Extent::Inferred);
    // y is written at relative 32 and z at 64, so the inferred span is 32
    // bytes: its 20 data bytes plus 12 bytes of alignment padding.
    assert_eq!(y.len, 32);
    let manifest = file.manifest().unwrap();
    let start = built.offsets[1];
    assert_eq!(
        manifest.tensors["y"].sha256,
        sha256_hex(&built.bytes[start..start + 32])
    );
    assert_eq!(manifest.tensors["y"].dtype, "unknown(77)");
    assert_eq!(manifest.tensors["y"].extent, "inferred");
    assert!(matches!(
        file.to_f32(y),
        Err(Error::Unsupported(Dtype::Unknown(77)))
    ));
    assert_exact_cover(&manifest);
}

#[test]
fn a_zero_length_tensor_does_not_truncate_an_inferred_extent() {
    // y (unknown type) at relative 32, an empty tensor placed inside y's
    // span at relative 40, then z at 64: y must still run to 64.
    let mut gguf = Gguf::new(3)
        .tensor("x", &[3], GGML_F32, f32_bytes(&[1.0, 2.0, 3.0]))
        .tensor("y", &[5], 77, vec![0xab; 20])
        .tensor("empty", &[0], GGML_F32, Vec::new())
        .tensor("z", &[1], GGML_F32, f32_bytes(&[4.0]));
    gguf.tensors[2].offset = Some(40);
    let built = gguf.build();
    let file = open(&built.bytes);
    let y = file.tensor("y").unwrap();
    assert_eq!(y.extent, Extent::Inferred);
    assert_eq!(y.offset, built.offsets[1] as u64);
    assert_eq!(y.offset + y.len, built.offsets[3] as u64, "y runs to z");
    assert_exact_cover(&file.manifest().unwrap());
}

#[test]
fn unknown_type_last_in_offset_order_runs_to_end_of_file() {
    let mut gguf = Gguf::new(3).tensor("y", &[5], 31, vec![1; 20]).tensor(
        "x",
        &[3],
        GGML_F32,
        f32_bytes(&[1.0, 2.0, 3.0]),
    );
    // Directory order y, x; data order x, y: y is last by offset.
    gguf.data_order = Some(vec![1, 0]);
    gguf.trailing = vec![7; 5];
    let built = gguf.build();
    let file = open(&built.bytes);
    let y = file.tensor("y").unwrap();
    assert_eq!(y.offset, built.offsets[0] as u64);
    assert_eq!(y.offset + y.len, built.bytes.len() as u64);
    assert_eq!(y.index, 0);
    assert_exact_cover(&file.manifest().unwrap());
}

#[test]
fn whole_file_digest_equals_an_independent_sha256() {
    let built = sample(3).build();
    let file = open(&built.bytes);
    let single = file.manifest().unwrap();
    assert_eq!(single.file_sha256, sha256_hex(&built.bytes));
    assert_eq!(single, file.manifest().unwrap(), "repeatable");
    assert_eq!(
        single.structure_sha256,
        sha256_hex(&built.bytes[..built.header_len])
    );
    for t in file.tensors() {
        let start = t.offset as usize;
        let end = start + t.len as usize;
        assert_eq!(
            single.tensors[&t.name].sha256,
            sha256_hex(&built.bytes[start..end])
        );
    }
}

#[test]
fn every_byte_is_covered_exactly_once() {
    let mut fixtures = vec![sample(2), sample(3), sample(3).with_alignment(64)];

    let mut out_of_order = sample(3);
    out_of_order.data_order = Some(vec![3, 1, 0, 2]);
    fixtures.push(out_of_order);

    let mut gapped = Gguf::new(3)
        .tensor("a", &[1], GGML_F32, f32_bytes(&[1.0]))
        .tensor("b", &[1], GGML_F32, f32_bytes(&[2.0]));
    gapped.tensors[1].offset = Some(1000);
    gapped.trailing = vec![5; 9];
    fixtures.push(gapped);

    let mut unpadded = sample(3);
    unpadded.pad_end = false;
    fixtures.push(unpadded);

    fixtures.push(Gguf::new(3).kv_u32("only.metadata", 1));
    let mut no_tensors_trailing = Gguf::new(3).kv_u32("only.metadata", 1);
    no_tensors_trailing.trailing = vec![0; 3];
    fixtures.push(no_tensors_trailing);
    fixtures.push(sample(3).tensor("empty", &[0], GGML_F32, Vec::new()));

    for gguf in fixtures {
        let built = gguf.build();
        let manifest = manifest(&built.bytes);
        assert_exact_cover(&manifest);
    }
}

#[test]
fn zero_tensor_file_has_no_data_padding() {
    let built = Gguf::new(3).kv_str("general.name", b"x").build();
    let file = open(&built.bytes);
    assert_eq!(file.data_offset(), file.header_len());
    assert_eq!(file.manifest().unwrap().unclaimed, []);
}

#[test]
fn manifest_json_round_trip_is_byte_stable() {
    let built = sample(3).build();
    let manifest = manifest(&built.bytes);
    let json = manifest.to_canonical_json().unwrap();
    assert!(json.ends_with("}\n"));
    let back = Manifest::from_json(&json).unwrap();
    assert_eq!(back, manifest);
    assert_eq!(back.to_canonical_json().unwrap(), json);
    assert_eq!(back.root_sha256().unwrap(), manifest.root_sha256().unwrap());
    assert_eq!(manifest.root_sha256().unwrap(), sha256_hex(json.as_bytes()));
    // Independent of how it was computed and of serde's field order.
    let again = TensorFile::from_bytes(built.bytes.clone())
        .unwrap()
        .manifest()
        .unwrap();
    assert_eq!(again.to_canonical_json().unwrap(), json);
    let pretty = serde_json::to_string(&manifest).unwrap();
    assert_eq!(
        Manifest::from_json(&pretty)
            .unwrap()
            .to_canonical_json()
            .unwrap(),
        json
    );
    // Keys appear sorted at the top level.
    let top: Vec<&str> = json
        .lines()
        .filter(|l| l.starts_with("  \"") && !l.starts_with("   "))
        .map(|l| l.trim().split('"').nth(1).unwrap())
        .collect();
    let mut sorted = top.clone();
    sorted.sort_unstable();
    assert_eq!(top, sorted);
    // Previews: scalars and short strings yes, arrays no.
    assert_eq!(
        manifest.metadata["llama.block_count"].preview.as_deref(),
        Some("2")
    );
    assert_eq!(manifest.metadata["tokenizer.ggml.tokens"].preview, None);
    assert_eq!(manifest.metadata["tokenizer.ggml.tokens"].count, 3);
}

#[test]
fn from_json_refuses_foreign_documents() {
    let json = manifest(&sample(3).build().bytes)
        .to_canonical_json()
        .unwrap();
    let extra = json.replacen("{\n", "{\n  \"host\": \"x\",\n", 1);
    assert!(matches!(
        Manifest::from_json(&extra),
        Err(Error::Manifest(_))
    ));
    let schema = json.replace("selvedge.manifest/1", "selvedge.manifest/2");
    assert!(matches!(
        Manifest::from_json(&schema),
        Err(Error::Manifest(_))
    ));
    let algorithm = json.replace("\"sha256\",", "\"md5\",");
    assert!(matches!(
        Manifest::from_json(&algorithm),
        Err(Error::Manifest(_))
    ));
    let upper = json.replacen(
        &manifest(&sample(3).build().bytes).file_sha256,
        &"A".repeat(64),
        1,
    );
    assert!(matches!(
        Manifest::from_json(&upper),
        Err(Error::Manifest(_))
    ));
}

#[test]
fn from_json_accepts_only_known_labels_and_ordered_regions() {
    let mut gguf = sample(3).tensor("u", &[5], 77, vec![3; 20]);
    gguf.trailing = vec![1, 2, 3];
    let honest = manifest(&gguf.build().bytes);
    let json = honest.to_canonical_json().unwrap();
    assert!(Manifest::from_json(&json).is_ok());
    let refused = |edit: &dyn Fn(&mut serde_json::Value), what: &str| {
        let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
        edit(&mut value);
        let text = serde_json::to_string(&value).unwrap();
        assert!(
            matches!(Manifest::from_json(&text), Err(Error::Manifest(_))),
            "{what} was accepted"
        );
    };
    refused(
        &|v| v["metadata"]["llama.block_count"]["kind"] = "\u{1b}[2Ju32".into(),
        "unknown kind",
    );
    refused(
        &|v| v["metadata"]["llama.block_count"]["kind"] = "array<array<u8>>".into(),
        "nested kind",
    );
    refused(
        &|v| v["tensors"]["a.weight"]["dtype"] = "f33".into(),
        "unknown dtype",
    );
    refused(
        &|v| v["tensors"]["a.weight"]["dtype"] = "unknown(8)".into(),
        "unknown() naming a known id",
    );
    refused(
        &|v| v["tensors"]["a.weight"]["extent"] = "guessed".into(),
        "unknown extent",
    );
    refused(
        &|v| {
            let regions = v["unclaimed"].as_array_mut().unwrap();
            assert!(regions.len() >= 2, "fixture needs two regions");
            regions.swap(0, 1);
        },
        "unsorted regions",
    );
    refused(
        &|v| {
            let first = v["unclaimed"][0].clone();
            v["unclaimed"][1]["offset"] = first["offset"].clone();
        },
        "overlapping regions",
    );
    refused(&|v| v["unclaimed"][0]["len"] = 0.into(), "empty region");
    refused(
        &|v| v["tensors"]["u"]["dtype"] = "unknown(077)".into(),
        "unknown() with a leading zero",
    );
    refused(
        &|v| v["format_version"] = serde_json::Value::Null,
        "GGUF without a version",
    );
    refused(
        &|v| v["alignment"] = serde_json::Value::Null,
        "GGUF without an alignment",
    );
    refused(
        &|v| {
            v.as_object_mut().unwrap().remove("alignment");
        },
        "missing alignment member",
    );
    refused(
        &|v| {
            v["metadata"]["llama.block_count"]
                .as_object_mut()
                .unwrap()
                .remove("preview");
        },
        "missing preview member",
    );
    refused(
        &|v| {
            v.as_object_mut().unwrap().remove("type_table");
        },
        "missing type_table",
    );
    refused(
        &|v| v["format"] = "safetensors".into(),
        "safetensors with a GGUF version and alignment",
    );
    // The unknown(N) form for an id the crate does not know is accepted.
    assert_eq!(honest.tensors["u"].dtype, "unknown(77)");
    // An id this table knows is still unknown to a smaller, older table.
    let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
    value["type_table"] = 40.into();
    value["tensors"]["u"]["dtype"] = "unknown(41)".into();
    assert!(Manifest::from_json(&value.to_string()).is_ok());
    value["tensors"]["u"]["dtype"] = "unknown(39)".into();
    assert!(Manifest::from_json(&value.to_string()).is_err());
}

fn diff_of(a: &[u8], b: &[u8]) -> selvedge_tensor::Diff {
    manifest(a).diff(&manifest(b))
}

/// Asserts that nothing else changed apart from what the caller checked.
fn assert_quiet_tensors(diff: &selvedge_tensor::Diff) {
    assert!(diff.tensors_added.is_empty(), "{diff}");
    assert!(diff.tensors_removed.is_empty(), "{diff}");
    assert!(diff.tensors_changed.is_empty(), "{diff}");
    assert!(diff.tensors_renamed.is_empty(), "{diff}");
}

#[test]
fn identical_files_diff_as_identical() {
    let built = sample(3).build();
    let diff = diff_of(&built.bytes, &built.bytes);
    assert!(diff.is_identical());
    assert!(diff.to_string().starts_with("identical"));
}

#[test]
fn diff_names_only_the_tensor_with_a_flipped_byte() {
    let built = sample(3).build();
    let mut changed = built.bytes.clone();
    changed[built.offsets[2] + 5] ^= 0x01;
    let diff = diff_of(&built.bytes, &changed);
    assert!(!diff.is_identical());
    let names: Vec<&str> = diff.changed_tensor_names().collect();
    assert_eq!(names, ["c.weight"]);
    let change = &diff.tensors_changed[0];
    assert!(change.bytes && !change.dtype && !change.shape);
    assert!(!diff.structure_changed);
    assert!(diff.metadata_changed.is_empty() && diff.tensors_moved.is_empty());
    assert!(diff.unclaimed_added.is_empty() && diff.unclaimed_removed.is_empty());
    assert!(diff.fields.is_empty());
}

#[test]
fn diff_detects_a_changed_chat_template() {
    let a = sample(3).build();
    let mut gguf = sample(3);
    gguf.kvs[1].2 = string(b"{{ MESSAGES }}");
    let b = gguf.build();
    let diff = diff_of(&a.bytes, &b.bytes);
    let keys: Vec<&str> = diff
        .metadata_changed
        .iter()
        .map(|c| c.key.as_str())
        .collect();
    assert_eq!(keys, ["tokenizer.chat_template"]);
    assert_eq!(
        diff.metadata_changed[0].new.preview.as_deref(),
        Some("{{ MESSAGES }}")
    );
    assert!(diff.structure_changed);
    assert_quiet_tensors(&diff);
    assert!(diff.to_string().contains("tokenizer.chat_template"));

    // A longer template shifts the data, but still names only that key.
    let mut longer = sample(3);
    longer.kvs[1].2 = string(&[b'x'; 300]);
    let diff = diff_of(&a.bytes, &longer.build().bytes);
    let keys: Vec<&str> = diff
        .metadata_changed
        .iter()
        .map(|c| c.key.as_str())
        .collect();
    assert_eq!(keys, ["tokenizer.chat_template"]);
    assert_eq!(
        diff.metadata_changed[0].new.preview, None,
        "300 chars is too long to preview"
    );
    assert_quiet_tensors(&diff);
    // Only the header grew: tensors sit at the same place relative to the
    // data section, and the zero padding before it is not a change.
    assert!(diff.tensors_moved.is_empty(), "{diff}");
    assert!(diff.unclaimed_added.is_empty(), "{diff}");
    assert!(diff.unclaimed_removed.is_empty(), "{diff}");
}

#[test]
fn diff_detects_a_swapped_tokenizer_element() {
    let a = sample(3).build();
    let mut swapped = Gguf::new(3)
        .kv_str("general.architecture", b"llama")
        .kv_str("tokenizer.chat_template", b"{{ messages }}")
        .kv_str_array("tokenizer.ggml.tokens", &[b"<s>", b"world", b"hello"]);
    swapped.kvs.push(sample(3).kvs[3].clone());
    swapped.tensors = sample(3).tensors;
    let b = swapped.build();
    assert_eq!(a.bytes.len(), b.bytes.len());
    let diff = diff_of(&a.bytes, &b.bytes);
    let keys: Vec<&str> = diff
        .metadata_changed
        .iter()
        .map(|c| c.key.as_str())
        .collect();
    assert_eq!(keys, ["tokenizer.ggml.tokens"]);
    assert_quiet_tensors(&diff);
    assert!(diff.tensors_moved.is_empty());
}

#[test]
fn diff_detects_bytes_in_alignment_padding() {
    let built = sample(3).build();
    // Padding between a.weight (12 bytes at relative 0) and b.weight (at 32).
    let mut inter = built.bytes.clone();
    inter[built.offsets[0] + 20] = 0xaa;
    // Padding between the end of the directory and the data section.
    assert!(
        built.data_offset > built.header_len,
        "fixture needs pre-data padding"
    );
    let mut pre = built.bytes.clone();
    pre[built.header_len] = 0x55;
    for changed in [inter, pre] {
        let diff = diff_of(&built.bytes, &changed);
        assert!(!diff.is_identical());
        assert_eq!(diff.unclaimed_removed.len(), 1, "{diff}");
        assert_eq!(diff.unclaimed_added.len(), 1, "{diff}");
        assert!(diff.unclaimed_removed[0].zero);
        assert!(!diff.unclaimed_added[0].zero);
        assert!(!diff.structure_changed, "{diff}");
        assert_quiet_tensors(&diff);
        assert!(diff.metadata_changed.is_empty() && diff.fields.is_empty());
    }
}

#[test]
fn diff_detects_appended_trailing_bytes() {
    let built = sample(3).build();
    let mut longer = built.bytes.clone();
    longer.extend_from_slice(b"hidden");
    let diff = diff_of(&built.bytes, &longer);
    assert!(diff.fields.iter().any(|f| f.field == "file_len"), "{diff}");
    let last = diff.unclaimed_added.last().expect("a new trailing region");
    assert_eq!(last.offset + last.len, longer.len() as u64);
    assert!(!last.zero);
    assert!(!diff.structure_changed);
    assert_quiet_tensors(&diff);
}

#[test]
fn diff_reports_a_renamed_tensor() {
    let a = sample(3).build();
    let mut gguf = sample(3);
    gguf.tensors[0].name = b"e.weight".to_vec();
    let b = gguf.build();
    let (ma, mb) = (manifest(&a.bytes), manifest(&b.bytes));
    let diff = ma.diff(&mb);
    // The exact sets list both names; the rename is a hint on top.
    assert_eq!(diff.tensors_added, ["e.weight"]);
    assert_eq!(diff.tensors_removed, ["a.weight"]);
    let renamed: Vec<(&str, &str)> = diff
        .tensors_renamed
        .iter()
        .map(|r| (r.from.as_str(), r.to.as_str()))
        .collect();
    assert_eq!(renamed, [("a.weight", "e.weight")]);
    let shared = ma.identical_tensor_bytes(&mb);
    let group = shared
        .iter()
        .find(|g| g.old == ["a.weight"])
        .expect("shared group");
    assert_eq!(group.new, ["e.weight"]);
}

#[test]
fn diff_reports_reordered_tensors_as_moved() {
    let x = f32_bytes(&[1.0, 2.0]);
    let y = f32_bytes(&[3.0, 4.0]);
    let a = Gguf::new(3)
        .tensor("x", &[2], GGML_F32, x.clone())
        .tensor("y", &[2], GGML_F32, y.clone())
        .build();
    let b = Gguf::new(3)
        .tensor("y", &[2], GGML_F32, y)
        .tensor("x", &[2], GGML_F32, x)
        .build();
    let diff = diff_of(&a.bytes, &b.bytes);
    let mut moved: Vec<&str> = diff.tensors_moved.iter().map(|m| m.name.as_str()).collect();
    moved.sort_unstable();
    assert_eq!(moved, ["x", "y"]);
    assert_quiet_tensors(&diff);
    let x_move = diff.tensors_moved.iter().find(|m| m.name == "x").unwrap();
    assert_eq!((x_move.old_index, x_move.new_index), (0, 1));
    assert!(diff.to_string().contains("tensor moved"));
}

#[test]
fn diff_serialises_and_round_trips() {
    let built = sample(3).build();
    let mut changed = built.bytes.clone();
    changed[built.offsets[0]] ^= 0xff;
    let diff = diff_of(&built.bytes, &changed);
    let json = serde_json::to_string(&diff).unwrap();
    let back: selvedge_tensor::Diff = serde_json::from_str(&json).unwrap();
    assert_eq!(back, diff);
}

// Unix only: Windows refuses to truncate or replace a file that is memory-mapped.
#[cfg(unix)]
#[test]
fn opens_from_disk_and_detects_later_changes() {
    let built = sample(3).build();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    std::fs::write(&path, &built.bytes).unwrap();

    let file = TensorFile::open(&path).unwrap();
    let on_disk = file.manifest().unwrap();
    assert_eq!(on_disk, manifest(&built.bytes));
    assert!(selvedge_tensor::verify(&path, &on_disk)
        .unwrap()
        .is_identical());

    // Appending changes the length the open handle sees.
    let mut appended = built.bytes.clone();
    appended.extend_from_slice(&[0; 7]);
    std::fs::write(&path, &appended).unwrap();
    assert!(
        matches!(file.manifest(), Err(Error::Changed(_))),
        "length change"
    );
    drop(file);

    // Replacing the file by rename keeps the old handle valid but is caught.
    std::fs::write(&path, &built.bytes).unwrap();
    let file = TensorFile::open(&path).unwrap();
    let replacement = dir.path().join("other.gguf");
    std::fs::write(&replacement, &built.bytes).unwrap();
    std::fs::rename(&replacement, &path).unwrap();
    assert!(
        matches!(file.check_unchanged(), Err(Error::Changed(_))),
        "replacement"
    );

    let verified = selvedge_tensor::verify(&path, &manifest(&appended)).unwrap();
    assert!(!verified.is_identical());
}

#[test]
fn foreign_entries_are_refused_not_misread() {
    let a = open(&sample(3).build().bytes);
    let b = open(
        &Gguf::new(3)
            .tensor("a.weight", &[1], GGML_F32, f32_bytes(&[5.0]))
            .build()
            .bytes,
    );
    let foreign = b.tensor("a.weight").unwrap();
    assert!(matches!(a.bytes(foreign), Err(Error::Foreign(_))));
    assert!(matches!(a.to_f32(foreign), Err(Error::Foreign(_))));
    let other_meta = open(&Gguf::new(3).kv_u32("llama.block_count", 9).build().bytes);
    let entry = other_meta.meta("llama.block_count").unwrap();
    assert!(matches!(a.meta_value(entry), Err(Error::Foreign(_))));
}

#[test]
fn admits_a_realistically_large_header() {
    let tokens: Vec<Vec<u8>> = (0..300_000)
        .map(|i| format!("tok{i}").into_bytes())
        .collect();
    let refs: Vec<&[u8]> = tokens.iter().map(Vec::as_slice).collect();
    let mut gguf = Gguf::new(3)
        .kv_str("tokenizer.chat_template", &[b'{'; 20_000])
        .kv_str_array("tokenizer.ggml.tokens", &refs);
    for i in 0..1_000 {
        gguf = gguf.tensor(
            &format!("blk.{i}.attn_q.weight"),
            &[8],
            GGML_F32,
            vec![0; 32],
        );
    }
    let built = gguf.build();
    let file = open(&built.bytes);
    assert_eq!(file.meta("tokenizer.ggml.tokens").unwrap().count, 300_000);
    assert_eq!(file.tensors().len(), 1_000);
    assert_exact_cover(&file.manifest().unwrap());
}

#[test]
fn every_single_byte_change_is_named_somewhere() {
    let mut gguf = sample(3).tensor("u", &[5], 77, vec![3; 20]);
    gguf.trailing = vec![0, 9];
    let built = gguf.build();
    let original = manifest(&built.bytes);
    for i in 0..built.bytes.len() {
        let mut changed = built.bytes.clone();
        changed[i] ^= 0x10;
        let Ok(file) = TensorFile::from_bytes(changed) else {
            continue;
        };
        let diff = original.diff(&file.manifest().unwrap());
        assert!(!diff.is_identical(), "byte {i}");
        let named = diff.structure_changed
            || !diff.fields.is_empty()
            || !diff.tensors_changed.is_empty()
            || !diff.unclaimed_added.is_empty()
            || !diff.unclaimed_removed.is_empty();
        assert!(
            named,
            "byte {i} changed the file digest but nothing more specific"
        );
        if i >= built.header_len {
            assert!(!diff.structure_changed, "byte {i} is outside the structure");
        }
    }
}

#[test]
fn manifests_repeating_a_key_are_refused() {
    let json = manifest(&sample(3).build().bytes)
        .to_canonical_json()
        .unwrap();
    for (key, indent) in [("a.weight", "    "), ("llama.block_count", "    ")] {
        let start = json.find(&format!("{indent}\"{key}\": {{")).unwrap();
        let close = format!("{indent}}},\n");
        let end = start + json[start..].find(&close).unwrap() + close.len();
        let entry = &json[start..end];
        let doubled = json.replacen(entry, &format!("{entry}{entry}"), 1);
        let error = Manifest::from_json(&doubled).unwrap_err();
        assert!(
            error.to_string().contains("duplicate key"),
            "{key}: {error}"
        );
    }
}

#[test]
fn verify_refuses_an_edited_manifest_with_the_right_file_digest() {
    let built = sample(3).build();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    std::fs::write(&path, &built.bytes).unwrap();
    let honest = manifest(&built.bytes);

    let mut swapped = honest.clone();
    swapped.tensors.get_mut("b.weight").unwrap().sha256 = "0".repeat(64);
    let swapped = Manifest::from_json(&swapped.to_canonical_json().unwrap()).unwrap();
    let diff = selvedge_tensor::verify(&path, &swapped).unwrap();
    assert!(!diff.is_identical());
    assert_eq!(
        diff.changed_tensor_names().collect::<Vec<_>>(),
        ["b.weight"]
    );
    assert!(diff.to_string().contains("b.weight"), "{diff}");
    assert!(
        diff.to_string().contains("whole-file digests agree"),
        "{diff}"
    );

    let mut dropped = honest.clone();
    dropped.tensors.remove("c.weight");
    let diff = selvedge_tensor::verify(&path, &dropped).unwrap();
    assert!(!diff.is_identical());
    assert_eq!(diff.tensors_added, ["c.weight"]);

    let mut hidden = honest.clone();
    hidden.unclaimed.pop();
    assert!(!selvedge_tensor::verify(&path, &hidden)
        .unwrap()
        .is_identical());

    let mut meta = honest;
    meta.metadata
        .get_mut("general.architecture")
        .unwrap()
        .preview = Some("gpt2".into());
    let diff = selvedge_tensor::verify(&path, &meta).unwrap();
    assert!(!diff.is_identical());
    assert_eq!(diff.metadata_changed.len(), 1);
}

#[test]
fn an_in_place_same_length_rewrite_is_detected() {
    use std::io::{Seek, SeekFrom, Write};
    let built = sample(3).build();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    std::fs::write(&path, &built.bytes).unwrap();
    let file = TensorFile::open(&path).unwrap();
    // Step past the filesystem's timestamp granularity before rewriting.
    std::thread::sleep(std::time::Duration::from_millis(50));
    let mut handle = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    handle
        .seek(SeekFrom::Start(built.offsets[0] as u64))
        .unwrap();
    handle.write_all(&[0x42]).unwrap();
    handle.sync_all().unwrap();
    drop(handle);
    assert_eq!(
        std::fs::metadata(&path).unwrap().len(),
        built.bytes.len() as u64
    );
    assert!(matches!(file.manifest(), Err(Error::Changed(_))));
}

#[test]
fn a_longer_header_is_one_data_section_shift() {
    let a = sample(3).build();
    let mut longer = sample(3);
    longer.kvs[1].2 = string(&[b'x'; 300]);
    let b = longer.build();
    let diff = diff_of(&a.bytes, &b.bytes);
    let shift = diff.data_section_shift.expect("the data section moved");
    assert_eq!(
        (shift.old_offset, shift.new_offset),
        (a.data_offset as u64, b.data_offset as u64)
    );
    let fields: Vec<&str> = diff.fields.iter().map(|f| f.field.as_str()).collect();
    assert!(fields.contains(&"header_len"), "{fields:?}");
    assert!(!fields.contains(&"data_offset"), "{fields:?}");
    assert!(diff.to_string().contains("data section shifted"), "{diff}");
    assert!(!diff.is_identical());
    // A real move inside the data section is still reported.
    let mut reordered = sample(3);
    reordered.data_order = Some(vec![1, 0, 2, 3]);
    let diff = diff_of(&a.bytes, &reordered.build().bytes);
    assert!(diff.data_section_shift.is_none());
    let moved: Vec<&str> = diff.tensors_moved.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(moved, ["a.weight", "b.weight"]);
}

#[test]
fn manifests_record_the_type_table_and_diff_flags_a_mismatch() {
    let plain = manifest(&sample(3).build().bytes);
    assert_eq!(plain.type_table, selvedge_tensor::TYPE_TABLE);
    assert_eq!(selvedge_tensor::TYPE_TABLE, 44);
    let mut newer = plain.clone();
    newer.type_table = 45;
    let diff = plain.diff(&newer);
    // No tensor of unknown type: the table is informational only.
    assert!(!diff.fields.iter().any(|f| f.field == "type_table"));
    assert!(
        !diff.type_tables_incomparable,
        "no unknown type on either side"
    );
    assert_eq!(
        diff.type_table_change.map(|c| (c.old, c.new)),
        Some((44, 45))
    );
    assert!(diff.is_identical(), "{diff}");
    assert!(
        diff.to_string().contains("note: type_table 44 -> 45"),
        "{diff}"
    );

    let unknown = manifest(&sample(3).tensor("u", &[5], 77, vec![1; 20]).build().bytes);
    assert!(unknown.lints.contains(&"unknown-type".to_string()));
    let mut unknown_newer = unknown.clone();
    unknown_newer.type_table = 45;
    let diff = unknown.diff(&unknown_newer);
    assert!(diff.type_tables_incomparable);
    assert!(diff.fields.iter().any(|f| f.field == "type_table"));
    assert!(!diff.is_identical());
    assert!(
        diff.to_string()
            .contains("comparable only at equal type_table"),
        "{diff}"
    );
}

#[test]
fn canonical_json_covers_every_serde_field() {
    // The canonical text must be the serde form, sorted: a field added to
    // the struct cannot silently drop out of the root digest.
    let mut gguf = sample(3).tensor("u", &[5], 77, vec![1; 20]);
    gguf.trailing = vec![7];
    let m = manifest(&gguf.build().bytes);
    let canonical: serde_json::Value =
        serde_json::from_str(&m.to_canonical_json().unwrap()).unwrap();
    let generic = serde_json::to_value(&m).unwrap();
    assert_eq!(canonical, generic);
    let fields: Vec<&String> = generic.as_object().unwrap().keys().collect();
    for name in ["lints", "type_table", "unclaimed", "data_offset"] {
        assert!(fields.iter().any(|f| *f == name), "{name} in {fields:?}");
    }
    // And the root digest moves when any one of them changes.
    let root = m.root_sha256().unwrap();
    let mut edited = m.clone();
    edited.lints.clear();
    assert_ne!(edited.root_sha256().unwrap(), root);
    let mut edited = m.clone();
    edited.type_table += 1;
    assert_ne!(edited.root_sha256().unwrap(), root);
}

#[test]
fn identical_means_equal_in_every_field() {
    let mut gguf = sample(3);
    gguf.trailing = vec![0; 3];
    let base = manifest(&gguf.build().bytes);
    assert!(base.diff(&base.clone()).is_identical());
    type Edit = fn(&mut Manifest);
    let edits: [(&str, Edit); 16] = [
        ("schema", |m| m.schema.push('x')),
        ("algorithm", |m| m.algorithm.push('x')),
        ("format", |m| m.format = "safetensors".into()),
        ("format_version", |m| m.format_version = Some(2)),
        ("alignment", |m| m.alignment = Some(64)),
        ("file_len", |m| m.file_len += 1),
        ("file_sha256", |m| m.file_sha256 = "0".repeat(64)),
        ("header_len", |m| m.header_len += 1),
        ("structure_sha256", |m| m.structure_sha256 = "0".repeat(64)),
        ("data_offset", |m| m.data_offset += 32),
        ("lints", |m| m.lints.push("zero-elements".into())),
        ("metadata", |m| {
            m.metadata.get_mut("llama.block_count").unwrap().preview = None;
        }),
        ("tensor index", |m| {
            m.tensors.get_mut("a.weight").unwrap().index = 9;
        }),
        ("tensor offset", |m| {
            m.tensors.get_mut("a.weight").unwrap().offset += 32;
        }),
        ("region zero", |m| {
            let last = m.unclaimed.last_mut().unwrap();
            last.zero = !last.zero;
        }),
        ("region len", |m| {
            m.unclaimed.last_mut().unwrap().len += 1;
        }),
    ];
    for (what, edit) in edits {
        let mut other = base.clone();
        edit(&mut other);
        assert_ne!(other, base, "{what}");
        assert!(!base.diff(&other).is_identical(), "{what}");
        assert!(!other.diff(&base).is_identical(), "{what}");
    }
    // The one exception: a different type table, with no unknown type.
    let mut other = base.clone();
    other.type_table = 1;
    assert!(base.diff(&other).is_identical());
    other.tensors.get_mut("a.weight").unwrap().dtype = "unknown(77)".into();
    other.tensors.get_mut("a.weight").unwrap().extent = "inferred".into();
    assert!(!base.diff(&other).is_identical());
    // A stored verdict cannot contradict the listed differences.
    let json = serde_json::to_value(base.diff(&base)).unwrap();
    let mut forged = json.clone();
    forged["identical"] = true.into();
    assert!(serde_json::from_value::<selvedge_tensor::Diff>(forged).is_err());
}
