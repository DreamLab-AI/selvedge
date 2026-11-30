//! Conformance lints, computed with llama.cpp's loading rules.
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
use selvedge_tensor::{Lint, TensorFile};

/// The manifest's lint codes, checked against `TensorFile::lints`.
fn lints_of(bytes: &[u8]) -> Vec<String> {
    let file = open(bytes);
    let codes = file.manifest().unwrap().lints;
    let direct: Vec<String> = file.lints().iter().map(|l| l.code().to_string()).collect();
    assert_eq!(codes, direct, "manifest and lints() agree");
    let mut sorted = codes.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(codes, sorted, "sorted and de-duplicated");
    codes
}

fn codes(lints: &[Lint]) -> Vec<String> {
    let mut out: Vec<String> = lints.iter().map(|l| l.code().to_string()).collect();
    out.sort_unstable();
    out
}

#[test]
fn a_conformant_file_has_no_lints() {
    assert_eq!(lints_of(&sample(2).build().bytes), Vec::<String>::new());
    assert_eq!(lints_of(&sample(3).build().bytes), Vec::<String>::new());
    let st = safetensors_file(
        &[(
            "w",
            safetensors::Dtype::F32,
            vec![2],
            f32_bytes(&[1.0, 2.0]),
        )],
        &[],
    );
    assert_eq!(lints_of(&st), Vec::<String>::new());
}

#[test]
fn a_zero_tensor_file_padded_like_llama_cpp_has_no_lints() {
    // llama.cpp's gguf_write_out pads after the directory even with no
    // tensors; its reader does not skip that padding, so it is an unclaimed
    // zero region and must not count as trailing bytes.
    let built = Gguf::new(3).kv_str("general.name", b"x").build();
    let mut bytes = built.bytes.clone();
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    assert!(bytes.len() > built.header_len, "fixture needs padding");
    let file = open(&bytes);
    assert_eq!(file.data_offset(), file.header_len());
    let manifest = file.manifest().unwrap();
    assert_eq!(manifest.unclaimed.len(), 1);
    assert!(manifest.unclaimed[0].zero);
    assert_eq!(manifest.unclaimed[0].offset, built.header_len as u64);
    assert_eq!(manifest.lints, Vec::<String>::new());
    assert_exact_cover(&manifest);

    // Unpadded, and padded with more than the alignment, both lint.
    assert_eq!(lints_of(&built.bytes), codes(&[Lint::UnpaddedEnd]));
    let mut long = bytes.clone();
    long.extend_from_slice(&[0; 32]);
    assert_eq!(lints_of(&long), codes(&[Lint::TrailingBytes]));
}

#[test]
fn each_layout_finding_has_its_code() {
    let cases: Vec<(&str, Vec<u8>, Vec<Lint>)> = vec![
        (
            "alignment 64",
            sample(3).with_alignment(64).build().bytes,
            vec![Lint::NonDefaultAlignment],
        ),
        (
            "unknown type",
            Gguf::new(3)
                .tensor("a", &[1], GGML_F32, f32_bytes(&[1.0]))
                .tensor("u", &[5], 77, vec![1; 20])
                .build()
                .bytes,
            vec![Lint::InferredExtent, Lint::UnknownType],
        ),
        (
            "zero elements",
            sample(3)
                .tensor("e", &[0, 4], GGML_F32, Vec::new())
                .build()
                .bytes,
            vec![Lint::ZeroElements],
        ),
        (
            "trailing zeros",
            {
                let mut g = sample(3);
                g.trailing = vec![0; 5];
                g.build().bytes
            },
            vec![Lint::TrailingBytes],
        ),
        (
            "unpadded end",
            {
                let mut g = sample(3);
                g.pad_end = false;
                g.build().bytes
            },
            vec![Lint::UnpaddedEnd],
        ),
        (
            "gap",
            {
                let mut g = Gguf::new(3)
                    .tensor("a", &[1], GGML_F32, f32_bytes(&[1.0]))
                    .tensor("b", &[1], GGML_F32, f32_bytes(&[2.0]));
                g.tensors[1].offset = Some(1024);
                g.build().bytes
            },
            vec![Lint::OffsetGap],
        ),
        (
            "out of order",
            {
                let mut g = Gguf::new(3)
                    .tensor("a", &[1], GGML_F32, f32_bytes(&[1.0]))
                    .tensor("b", &[1], GGML_F32, f32_bytes(&[2.0]));
                g.data_order = Some(vec![1, 0]);
                g.build().bytes
            },
            // a sits at 32, after the running size 0 (a gap); b then sits
            // at 0, before the running size 64.
            vec![Lint::OffsetGap, Lint::OffsetOutOfOrder],
        ),
        (
            "misaligned",
            {
                let mut g = Gguf::new(3)
                    .tensor("a", &[1], GGML_F32, f32_bytes(&[1.0]))
                    .tensor("b", &[1], GGML_F32, f32_bytes(&[2.0]));
                g.tensors[1].offset = Some(36);
                g.build().bytes
            },
            vec![Lint::OffsetGap, Lint::OffsetMisaligned],
        ),
    ];
    for (what, bytes, expected) in cases {
        assert_eq!(lints_of(&bytes), codes(&expected), "{what}");
    }
}

#[test]
fn tensor_names_of_64_bytes_or_more_lint() {
    let named = |len: usize| {
        let mut g = Gguf::new(3).tensor("t", &[1], GGML_F32, f32_bytes(&[1.0]));
        g.tensors[0].name = vec![b'n'; len];
        g.build().bytes
    };
    assert_eq!(lints_of(&named(63)), Vec::<String>::new());
    assert_eq!(lints_of(&named(64)), codes(&[Lint::LongTensorName]));
}

#[test]
fn non_zero_unclaimed_bytes_lint_wherever_they_are() {
    let built = sample(3).build();
    let mut padding = built.bytes.clone();
    padding[built.offsets[0] + 20] = 0xaa;
    assert_eq!(lints_of(&padding), codes(&[Lint::UnclaimedNonZero]));
    let mut header_pad = built.bytes.clone();
    header_pad[built.header_len] = 0x55;
    assert_eq!(lints_of(&header_pad), codes(&[Lint::UnclaimedNonZero]));
    let mut trailing = sample(3);
    trailing.trailing = vec![9];
    assert_eq!(
        lints_of(&trailing.build().bytes),
        codes(&[Lint::TrailingBytes, Lint::UnclaimedNonZero])
    );
}

#[test]
fn offset_checks_stop_after_an_unknown_type() {
    // After an unknown-type tensor llama.cpp has no size to sum, so a later
    // tensor placed anywhere is not reported as a gap.
    let mut g = Gguf::new(3).tensor("u", &[5], 77, vec![1; 20]).tensor(
        "b",
        &[1],
        GGML_F32,
        f32_bytes(&[2.0]),
    );
    g.tensors[1].offset = Some(4096);
    let lints = lints_of(&g.build().bytes);
    assert!(!lints.contains(&"offset-gap".to_string()), "{lints:?}");
    assert!(lints.contains(&"unknown-type".to_string()), "{lints:?}");
    // An unknown-type tensor last in the file has an inferred extent that
    // runs to the end, so the end-of-file lints have nothing to measure.
    let mut last = Gguf::new(3)
        .tensor("a", &[1], GGML_F32, f32_bytes(&[1.0]))
        .tensor("u", &[5], 77, vec![1; 20]);
    last.pad_end = false;
    last.trailing = vec![0; 3];
    assert_eq!(
        lints_of(&last.build().bytes),
        codes(&[Lint::InferredExtent, Lint::UnknownType])
    );
}

#[test]
fn safetensors_zero_element_tensors_lint() {
    let st = safetensors_file(
        &[
            ("w", safetensors::Dtype::F32, vec![1], f32_bytes(&[1.0])),
            ("e", safetensors::Dtype::U8, vec![0, 3], Vec::new()),
        ],
        &[],
    );
    assert_eq!(lints_of(&st), codes(&[Lint::ZeroElements]));
}

#[test]
fn diff_reports_lints_added_and_removed() {
    let clean = manifest(&sample(3).build().bytes);
    let mut g = sample(3);
    g.trailing = vec![0; 5];
    let trailing = manifest(&g.build().bytes);
    let diff = clean.diff(&trailing);
    assert_eq!(diff.lints_added, ["trailing-bytes"]);
    assert!(diff.lints_removed.is_empty());
    assert!(
        diff.to_string().contains("lint added: trailing-bytes"),
        "{diff}"
    );
    let back = trailing.diff(&clean);
    assert_eq!(back.lints_removed, ["trailing-bytes"]);
    assert!(back.to_string().contains("lint removed: trailing-bytes"));
}

#[test]
fn lints_survive_a_json_round_trip_and_unknown_codes_are_refused() {
    let mut g = sample(3).tensor("u", &[5], 77, vec![1; 20]);
    g.trailing = vec![1];
    let m = manifest(&g.build().bytes);
    assert!(!m.lints.is_empty());
    let json = m.to_canonical_json().unwrap();
    assert_eq!(selvedge_tensor::Manifest::from_json(&json).unwrap(), m);
    let bogus = json.replacen("\"unknown-type\"", "\"made-up\"", 1);
    assert!(selvedge_tensor::Manifest::from_json(&bogus).is_err());
    let mut unsorted = m.clone();
    unsorted.lints.reverse();
    assert!(selvedge_tensor::Manifest::from_json(&unsorted.to_canonical_json().unwrap()).is_err());
    let _ = TensorFile::from_bytes(Vec::new());
}
