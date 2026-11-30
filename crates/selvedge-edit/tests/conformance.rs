//! Conformance with the files at the repository root: the patch test
//! vectors in `testdata/` and the JSON Schema in `schema/`.
//!
//! Each vector is a base file, an edit request, the patch the request
//! builds, and the manifest of the candidate the patch produces. The tests
//! fail if any committed byte differs from what is generated here, if
//! applying the committed patch to the committed base gives another
//! candidate manifest, or if a pinned digest differs from the value here and
//! in `testdata/README.md`.
//!
//! To rewrite the committed files after a deliberate change, run
//! `SELVEDGE_BLESS=1 cargo test -p selvedge-edit --test conformance`, then
//! update the pinned digests and the specification. The existing manifest
//! vectors (`gguf-minimal.gguf` and its manifest) are read, never written.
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

use std::collections::BTreeSet;
use std::path::PathBuf;

use common::{f16s, gguf, q8_blocks, T};
use selvedge_edit::{apply, explain, EditRequest, Patch, PATCH_SCHEMA, REQUEST_SCHEMA};
use selvedge_tensor::{sha256_hex, Manifest, TensorFile};
use serde_json::{json, Value};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn testdata(name: &str) -> PathBuf {
    root().join("testdata").join(name)
}

fn blessing() -> bool {
    std::env::var_os("SELVEDGE_BLESS").is_some_and(|v| v == "1")
}

/// The new base vector: GGUF v3 with a Q8_0 matrix of 3 rows of 64 (two
/// blocks per row) and an F16 matrix of 3 rows of 4.
fn edit_mixed() -> Vec<u8> {
    gguf(
        "edit-mixed",
        &[
            T {
                name: "blk.0.ffn_down.weight",
                dims: &[64, 3],
                ty: common::GGML_Q8_0,
                // Scale 0.5 (f16 0x3800); quants 3 * (index mod 40) - 60.
                data: q8_blocks(6, [0x00, 0x38], |b, j| (((b * 32 + j) % 40) as i8) * 3 - 60),
            },
            T {
                name: "blk.0.attn_q.weight",
                dims: &[4, 3],
                ty: common::GGML_F16,
                data: f16s(&(0..12).map(|i| i as f32 * 0.25).collect::<Vec<_>>()),
            },
        ],
    )
}

/// One patch vector.
struct Vector {
    /// The base file, in `testdata/`.
    base: &'static str,
    /// The stem of the request, patch and candidate manifest files.
    stem: &'static str,
    request: Value,
    patch_sha256: &'static str,
    candidate_root: &'static str,
}

fn vectors() -> Vec<Vector> {
    let mut q8_row: Vec<Value> = vec![
        json!(127),
        json!(2.5),
        json!(-2.5),
        json!(0.5),
        json!(-0.5),
        json!(1.49),
        json!(-126.5),
    ];
    q8_row.extend((7..32).map(|i| json!(i - 16)));
    // The second block is all zeros: its scale becomes 0.
    q8_row.extend((32..64).map(|_| json!(0)));
    vec![
        Vector {
            base: "gguf-minimal.gguf",
            stem: "gguf-minimal.f32-element",
            request: json!({
                "schema": REQUEST_SCHEMA,
                "edits": [
                    {"op": "set_elements", "tensor": "w", "index": 1, "values": [0.1]}
                ]
            }),
            patch_sha256: "7c1c22fcbfba746f0f6a221a37ff065a1e0e569e406fd9ea4f4f5844f63f064c",
            candidate_root: "3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b",
        },
        Vector {
            base: "edit-mixed.gguf",
            stem: "edit-mixed.q8-row-f16-column",
            request: json!({
                "schema": REQUEST_SCHEMA,
                "edits": [
                    {"op": "set_row", "tensor": "blk.0.ffn_down.weight", "row": 0, "values": q8_row},
                    {"op": "ablate_column", "tensor": "blk.0.ffn_down.weight", "column": 37},
                    {"op": "set_column", "tensor": "blk.0.attn_q.weight", "column": 2,
                     "values": [0.1, 1.00048828125, 1.00146484375]}
                ]
            }),
            patch_sha256: "30e6fca8f2e8926161c503dc82e24053e986d1d1b319bd639b9a9c0489b17d40",
            candidate_root: "d3ecae4c4a25791a39fe54864d6ca3a12ef0a43fcf48484f4bf1439bed2bfbec",
        },
    ]
}

fn canonical(value: &Value) -> String {
    selvedge_tensor::canonical_json(value)
}

/// Compares `bytes` with the committed file, or writes it when blessing.
fn committed(name: &str, bytes: &[u8]) {
    if blessing() {
        std::fs::write(testdata(name), bytes).unwrap();
        return;
    }
    let on_disk =
        std::fs::read(testdata(name)).unwrap_or_else(|e| panic!("{name}: {e}; bless to create it"));
    assert!(
        on_disk == bytes,
        "{name}: the committed bytes differ from the generated ones"
    );
}

#[test]
fn the_new_base_vector_matches_its_generator_and_manifest() {
    let bytes = edit_mixed();
    committed("edit-mixed.gguf", &bytes);
    let manifest = TensorFile::from_bytes(bytes).unwrap().manifest().unwrap();
    assert!(manifest.lints.is_empty());
    committed(
        "edit-mixed.gguf.manifest.json",
        manifest.to_canonical_json().unwrap().as_bytes(),
    );
    if !blessing() {
        assert_eq!(
            manifest.root_sha256().unwrap(),
            "c22a5e72e1c9b5d5bb77751d63f8f4236f72362080dd3017396e3ce4044862e8",
            "edit-mixed.gguf manifest root"
        );
    }
}

#[test]
fn patch_vectors_regenerate_byte_for_byte_and_apply() {
    let dir = tempfile::tempdir().unwrap();
    for v in vectors() {
        let base_bytes = if v.base == "edit-mixed.gguf" {
            edit_mixed()
        } else {
            std::fs::read(testdata(v.base)).unwrap()
        };
        let request_text = canonical(&v.request);
        committed(&format!("{}.request.json", v.stem), request_text.as_bytes());

        let file = TensorFile::from_bytes(base_bytes.clone()).unwrap();
        let base_manifest = file.manifest().unwrap();
        if !blessing() {
            // The base's committed manifest is the one the patch binds.
            let recorded =
                std::fs::read_to_string(testdata(&format!("{}.manifest.json", v.base))).unwrap();
            assert_eq!(
                recorded,
                base_manifest.to_canonical_json().unwrap(),
                "{}",
                v.base
            );
        }
        let built = EditRequest::from_json(&request_text)
            .unwrap()
            .build(&file, &base_manifest)
            .unwrap_or_else(|e| panic!("{}: {e}", v.stem));
        drop(file);
        let patch_text = built.patch.to_canonical_json().unwrap();
        let candidate_text = built.candidate.to_canonical_json().unwrap();
        committed(&format!("{}.patch.json", v.stem), patch_text.as_bytes());
        committed(
            &format!("{}.candidate.manifest.json", v.stem),
            candidate_text.as_bytes(),
        );
        if blessing() {
            println!(
                "{}: patch_sha256 {} candidate_root {}",
                v.stem,
                sha256_hex(patch_text.as_bytes()),
                built.patch.candidate_root()
            );
            continue;
        }
        assert_eq!(
            sha256_hex(patch_text.as_bytes()),
            v.patch_sha256,
            "{}",
            v.stem
        );
        assert_eq!(built.patch.candidate_root(), v.candidate_root, "{}", v.stem);
        assert_eq!(sha256_hex(candidate_text.as_bytes()), v.candidate_root);

        // The committed patch, applied to the committed base, gives the
        // committed candidate manifest; and explain accounts for it.
        let patch = Patch::from_json(
            &std::fs::read_to_string(testdata(&format!("{}.patch.json", v.stem))).unwrap(),
        )
        .unwrap();
        assert_eq!(patch, built.patch);
        let base_path = dir.path().join(v.base);
        std::fs::write(&base_path, &base_bytes).unwrap();
        let out = dir.path().join(format!("{}.out", v.stem));
        let candidate = apply(&base_path, &patch, &out).unwrap();
        assert_eq!(candidate.to_canonical_json().unwrap(), candidate_text);
        let recorded = Manifest::from_json(&candidate_text).unwrap();
        assert!(explain(&base_manifest, &recorded, &patch).is_explained());
        // And the inverse restores the base.
        let back = dir.path().join(format!("{}.back", v.stem));
        apply(&out, &patch.invert(), &back).unwrap();
        assert_eq!(std::fs::read(&back).unwrap(), base_bytes);
    }
}

#[test]
fn the_vectors_exercise_what_they_claim() {
    let file = TensorFile::from_bytes(edit_mixed()).unwrap();
    let manifest = file.manifest().unwrap();
    let v = &vectors()[1];
    let built = EditRequest::from_json(&canonical(&v.request))
        .unwrap()
        .build(&file, &manifest)
        .unwrap();
    let q = &built.patch.tensors()["blk.0.ffn_down.weight"];
    let ranges = q.ranges();
    // Row 0 is requantised whole (both blocks, scales included); the
    // column ablation then adds one quant byte in each of rows 1 and 2.
    assert_eq!(
        ranges
            .iter()
            .map(|r| (r.offset(), r.len()))
            .collect::<Vec<_>>(),
        [(0, 68), (68 + 34 + 2 + 5, 1), (136 + 34 + 2 + 5, 1)]
    );
    let row = ranges[0].after();
    assert_eq!(&row[..9], &[0x00, 0x3c, 127, 3, 0xfd, 1, 0xff, 1, 0x81]);
    assert_eq!(row[34..], [0u8; 34], "d == 0 block");
    assert_eq!(ranges[1].after(), [0]);
    let f = &built.patch.tensors()["blk.0.attn_q.weight"];
    let after: Vec<[u8; 2]> = f
        .ranges()
        .iter()
        .map(|r| [r.after()[0], r.after()[1]])
        .collect();
    // 0.1, then the two ties: down to even 1.0, up to even 1 + 2^-9.
    assert_eq!(after, [[0x66, 0x2e], [0x00, 0x3c], [0x02, 0x3c]]);
    assert_eq!(
        f.ranges().iter().map(|r| r.offset()).collect::<Vec<_>>(),
        [4, 12, 20]
    );
}

#[test]
fn the_vector_readme_pins_every_digest() {
    if blessing() {
        return;
    }
    let readme = std::fs::read_to_string(testdata("README.md")).unwrap();
    for v in vectors() {
        for needle in [v.stem, v.patch_sha256, v.candidate_root] {
            assert!(readme.contains(needle), "testdata/README.md lacks {needle}");
        }
    }
    assert!(readme.contains("edit-mixed.gguf"));
}

// --- The JSON Schema. ---

fn schema() -> Value {
    let text = std::fs::read_to_string(root().join("schema/selvedge.patch-1.schema.json"))
        .expect("the schema file is readable");
    serde_json::from_str(&text).expect("the schema file is JSON")
}

fn keys(value: &Value) -> BTreeSet<String> {
    value.as_object().unwrap().keys().cloned().collect()
}

fn strings(value: &Value) -> BTreeSet<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

fn assert_closed(schema: &Value, sample: &Value, what: &str) {
    assert_eq!(
        keys(&schema["properties"]),
        keys(sample),
        "{what}: properties"
    );
    assert_eq!(
        strings(&schema["required"]),
        keys(sample),
        "{what}: required"
    );
    assert_eq!(
        schema["additionalProperties"],
        Value::Bool(false),
        "{what}: closed"
    );
}

#[test]
fn the_schema_names_exactly_the_serialised_members() {
    let schema = schema();
    let text =
        std::fs::read_to_string(testdata("edit-mixed.q8-row-f16-column.patch.json")).unwrap();
    let sample: Value = serde_json::from_str(&text).unwrap();
    assert_closed(&schema, &sample, "patch");
    let tensor = sample["tensors"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap();
    let defs = &schema["$defs"];
    assert_closed(&defs["tensor"], tensor, "tensor");
    assert_closed(&defs["range"], &tensor["ranges"][0], "range");
    assert_eq!(schema["properties"]["schema"]["const"], PATCH_SCHEMA);
    assert_eq!(schema["properties"]["algorithm"]["const"], "sha256");
    assert_eq!(defs["sha256"]["pattern"], "^[0-9a-f]{64}$");
    assert_eq!(
        defs["range"]["properties"]["before"]["pattern"],
        "^([0-9a-f]{2})+$"
    );
    assert_eq!(
        schema["properties"]["tensors"]["maxProperties"],
        selvedge_edit::MAX_PATCH_TENSORS
    );
    // Every dtype label the reader knows, minus unknown(<id>).
    let labels = strings(&defs["tensor"]["properties"]["dtype"]["enum"]);
    for label in &labels {
        assert!(
            label.parse::<selvedge_tensor::Dtype>().is_ok(),
            "{label} is not a dtype label"
        );
    }
    assert!(labels.contains("q8_0") && labels.contains("f8_e5m2fnuz"));
    assert_eq!(labels.len(), 49);
}
