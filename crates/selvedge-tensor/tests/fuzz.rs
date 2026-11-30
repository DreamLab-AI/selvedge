//! Random mutations of valid files never panic or allocate hugely.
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
use proptest::prelude::*;
use selvedge_tensor::{MetaValue, TensorFile};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Opens, manifests and decodes everything; any error is fine, a panic is not.
fn exercise(bytes: Vec<u8>) {
    let Ok(file) = TensorFile::from_bytes(bytes) else {
        return;
    };
    if let Ok(manifest) = file.manifest() {
        assert_exact_cover(&manifest);
        assert!(manifest.diff(&manifest).is_identical());
        let _ = manifest.to_canonical_json().unwrap();
    }
    for tensor in file.tensors() {
        let _ = file.to_f32(tensor);
    }
    for entry in file.metadata() {
        if let Ok(MetaValue::Array(array)) = file.meta_value(entry) {
            assert_eq!(array.iter().count() as u64, array.len());
        }
    }
}

fn mutate(
    mut bytes: Vec<u8>,
    edits: &[(usize, u8)],
    cut: Option<usize>,
    header_only: bool,
    header_len: usize,
) -> Vec<u8> {
    for &(at, value) in edits {
        let span = if header_only { header_len } else { bytes.len() };
        let i = at % span.max(1);
        bytes[i] = value;
    }
    if let Some(cut) = cut {
        bytes.truncate(cut % (bytes.len() + 1));
    }
    bytes
}

fn gguf_fixture() -> (Vec<u8>, usize) {
    let mut gguf = sample(3).tensor("u", &[5], 77, vec![3; 20]);
    gguf.trailing = vec![1, 2, 3];
    let built = gguf.build();
    (built.bytes, built.header_len)
}

fn safetensors_fixture() -> (Vec<u8>, usize) {
    let bytes = safetensors_file(
        &[
            (
                "a",
                safetensors::Dtype::F32,
                vec![2],
                f32_bytes(&[1.0, 2.0]),
            ),
            (
                "b",
                safetensors::Dtype::BF16,
                vec![2, 1],
                vec![0x80, 0x3f, 0, 0],
            ),
        ],
        &[("format", "pt"), ("note", "x")],
    );
    let header_len = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    (bytes, header_len)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 1500, ..ProptestConfig::default() })]

    #[test]
    fn mutated_gguf_never_panics(
        edits in prop::collection::vec((any::<usize>(), any::<u8>()), 1..12),
        cut in prop::option::of(any::<usize>()),
        header_only in any::<bool>(),
    ) {
        let (bytes, header_len) = gguf_fixture();
        exercise(mutate(bytes, &edits, cut, header_only, header_len));
        assert_small_allocations();
    }

    #[test]
    fn mutated_safetensors_never_panics(
        edits in prop::collection::vec((any::<usize>(), any::<u8>()), 1..12),
        cut in prop::option::of(any::<usize>()),
        header_only in any::<bool>(),
    ) {
        let (bytes, header_len) = safetensors_fixture();
        exercise(mutate(bytes, &edits, cut, header_only, header_len));
        assert_small_allocations();
    }

    #[test]
    fn length_fields_set_to_extremes_never_panic(
        at in any::<usize>(),
        value in prop_oneof![Just(u64::MAX), Just(u64::MAX / 2), Just(1u64 << 32), Just(0u64), any::<u64>()],
    ) {
        let (mut bytes, header_len) = gguf_fixture();
        let i = at % (header_len - 8);
        bytes[i..i + 8].copy_from_slice(&value.to_le_bytes());
        exercise(bytes);
        assert_small_allocations();
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

    /// The same mutations through the memory-mapped path, as `open` sees them.
    #[test]
    fn mutated_files_on_disk_never_panic(
        edits in prop::collection::vec((any::<usize>(), any::<u8>()), 1..12),
        cut in prop::option::of(any::<usize>()),
        header_only in any::<bool>(),
        gguf in any::<bool>(),
    ) {
        let (bytes, header_len) = if gguf { gguf_fixture() } else { safetensors_fixture() };
        let mutated = mutate(bytes, &edits, cut, header_only, header_len);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fuzz.bin");
        std::fs::write(&path, &mutated).unwrap();
        if let Ok(file) = TensorFile::open(&path) {
            if let Ok(manifest) = file.manifest() {
                assert_exact_cover(&manifest);
                assert_eq!(manifest.file_sha256, sha256_hex(&mutated));
            }
            for tensor in file.tensors() {
                let _ = file.to_f32(tensor);
            }
        }
        assert_small_allocations();
    }
}
