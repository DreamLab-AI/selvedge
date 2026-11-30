//! Conformance with the files at the repository root: the test vectors in
//! `testdata/` and the JSON Schema in `schema/`.
//!
//! Every vector is synthetic and is built here, byte by byte, by the
//! generator below. The tests fail if the committed bytes differ from what
//! the generator produces, if the manifest computed from the committed bytes
//! differs from the committed manifest by a single byte, or if a root digest
//! differs from the value pinned here and in `testdata/README.md`.
//!
//! To rewrite the committed files after a deliberate change, run
//! `SELVEDGE_BLESS=1 cargo test -p selvedge-tensor --test conformance`,
//! then update the pinned digests and the specification.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

use std::collections::BTreeSet;
use std::path::PathBuf;

use selvedge_tensor::{Dtype, Lint, Manifest, TensorFile, MANIFEST_SCHEMA, TYPE_TABLE};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// One test vector: its file name, its bytes and its pinned root digest.
struct Vector {
    file: &'static str,
    bytes: Vec<u8>,
    root_sha256: &'static str,
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn testdata(name: &str) -> PathBuf {
    root().join("testdata").join(name)
}

fn manifest_name(file: &str) -> String {
    format!("{file}.manifest.json")
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

// --- A minimal GGUF encoder, independent of the reader under test. ---

/// GGUF metadata value type ids.
const GGUF_U32: u32 = 4;
const GGUF_F32: u32 = 6;
const GGUF_BOOL: u32 = 7;
const GGUF_STRING: u32 = 8;
const GGUF_ARRAY: u32 = 9;
const GGUF_F64: u32 = 12;

/// GGML tensor type ids.
const GGML_F32: u32 = 0;
const GGML_Q8_0: u32 = 8;
/// An id no version of GGML has assigned.
const GGML_UNASSIGNED: u32 = 200;

fn gguf_string(bytes: &[u8]) -> Vec<u8> {
    let mut out = (bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(bytes);
    out
}

/// The fixed header: magic, version, tensor count, metadata count.
fn gguf_header(version: u32, tensors: u64, metadata: u64) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&tensors.to_le_bytes());
    out.extend_from_slice(&metadata.to_le_bytes());
    out
}

/// One metadata record: key, value type, stored value.
fn gguf_kv(out: &mut Vec<u8>, key: &str, value_type: u32, value: &[u8]) {
    out.extend_from_slice(&gguf_string(key.as_bytes()));
    out.extend_from_slice(&value_type.to_le_bytes());
    out.extend_from_slice(value);
}

/// One tensor record: name, dimensions (innermost first), type, offset
/// relative to the data section.
fn gguf_tensor(out: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32, offset: u64) {
    out.extend_from_slice(&gguf_string(name.as_bytes()));
    out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for dim in dims {
        out.extend_from_slice(&dim.to_le_bytes());
    }
    out.extend_from_slice(&ggml_type.to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
}

fn pad_to(out: &mut Vec<u8>, alignment: usize) {
    out.resize(out.len().next_multiple_of(alignment), 0);
}

fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A metadata key holding one of each kind of code point the canonical form
/// escapes.
const NON_ASCII_KEY: &str = "test.name\u{1}\u{7f}\u{e9}\u{202e}\u{378}\u{e000}\u{1f600}";

/// GGUF v3, one string metadata entry, one 2-element F32 tensor.
fn gguf_minimal() -> Vec<u8> {
    let mut out = gguf_header(3, 1, 1);
    gguf_kv(
        &mut out,
        "general.name",
        GGUF_STRING,
        &gguf_string(b"minimal"),
    );
    gguf_tensor(&mut out, "w", &[2], GGML_F32, 0);
    assert_eq!(out.len(), 96, "the directory ends on a 32-byte boundary");
    out.extend_from_slice(&f32s(&[1.0, 2.0]));
    pad_to(&mut out, 32);
    out
}

/// GGUF v3 with a 64-byte alignment, a string array, escaped text, float
/// and boolean scalars, a long string, a Q8_0 tensor, a tensor of an
/// unassigned type id, and a non-zero byte in the padding between them.
fn gguf_mixed() -> Vec<u8> {
    let mut tokens = GGUF_STRING.to_le_bytes().to_vec();
    tokens.extend_from_slice(&3u64.to_le_bytes());
    for token in [&b"<s>"[..], b"hi", "\u{e9}".as_bytes()] {
        tokens.extend_from_slice(&gguf_string(token));
    }
    let description = "tab\there esc\u{1b}[0m acute \u{e9} rlo \u{202e} del \u{7f}";
    let mut out = gguf_header(3, 2, 8);
    gguf_kv(
        &mut out,
        "general.alignment",
        GGUF_U32,
        &64u32.to_le_bytes(),
    );
    gguf_kv(
        &mut out,
        "general.description",
        GGUF_STRING,
        &gguf_string(description.as_bytes()),
    );
    gguf_kv(&mut out, "test.f32", GGUF_F32, &1e-7f32.to_le_bytes());
    gguf_kv(&mut out, "test.f64", GGUF_F64, &1e21f64.to_le_bytes());
    // Stored as 2: any non-zero byte reads as true.
    gguf_kv(&mut out, "test.bool", GGUF_BOOL, &[2]);
    gguf_kv(
        &mut out,
        "test.long",
        GGUF_STRING,
        &gguf_string("x".repeat(121).as_bytes()),
    );
    // A key and value outside printable ASCII: a control, DEL, a Latin-1
    // letter, a bidi override, an unassigned code point, a private-use
    // character and an astral character.
    gguf_kv(
        &mut out,
        NON_ASCII_KEY,
        GGUF_STRING,
        &gguf_string("\u{e9}\u{1f600}".as_bytes()),
    );
    gguf_kv(&mut out, "tokenizer.ggml.tokens", GGUF_ARRAY, &tokens);
    gguf_tensor(&mut out, "a.q8", &[32, 2], GGML_Q8_0, 0);
    gguf_tensor(&mut out, "b.unknown", &[8], GGML_UNASSIGNED, 128);
    pad_to(&mut out, 64);
    let data_offset = out.len();
    // a.q8: two Q8_0 blocks, each an f16 scale then 32 signed bytes.
    for scale in [[0x00u8, 0x3c], [0x00, 0x38]] {
        out.extend_from_slice(&scale);
        out.extend((0u8..32).map(|q| q.wrapping_mul(7)));
    }
    // Padding to relative offset 128, with one non-zero byte at 100.
    out.resize(data_offset + 128, 0);
    out[data_offset + 100] = 0x5a;
    // b.unknown: 24 bytes; its extent is inferred to the end of the file.
    out.extend((0u8..24).map(|b| 0xa0 | (b & 0x0f)));
    out
}

/// GGUF v3 with no tensors, padded after the directory as llama.cpp's
/// writer pads it.
fn gguf_empty() -> Vec<u8> {
    let mut out = gguf_header(3, 0, 1);
    gguf_kv(
        &mut out,
        "general.name",
        GGUF_STRING,
        &gguf_string(b"empty"),
    );
    pad_to(&mut out, 32);
    out
}

/// Safetensors with `__metadata__` (one value holding JSON escapes),
/// tensors listed out of offset order, a zero-element tensor, whitespace
/// inside the header and space padding to 8 bytes.
fn safetensors_metadata() -> Vec<u8> {
    let mut json =
        String::from(r#"{"__metadata__":{"format":"pt", "note" : "caf\u00e9 \"q\" \u0041"},"#);
    json.push_str(r#""b":{"dtype":"BF16","shape":[2],"data_offsets":[16,20]},"#);
    json.push_str(r#""w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"#);
    json.push_str(r#""e":{"dtype":"U8","shape":[0],"data_offsets":[20,20]}}"#);
    while json.len() % 8 != 0 {
        json.push(' ');
    }
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(json.as_bytes());
    out.extend_from_slice(&f32s(&[1.0, -2.0, 0.5, 4.0]));
    out.extend_from_slice(&[0x80, 0x3f, 0x49, 0x40]);
    out
}

fn vectors() -> Vec<Vector> {
    vec![
        Vector {
            file: "gguf-minimal.gguf",
            bytes: gguf_minimal(),
            root_sha256: "e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858",
        },
        Vector {
            file: "gguf-mixed.gguf",
            bytes: gguf_mixed(),
            root_sha256: "0de1a0a768b656287c1b6fe3121488e0bb25ef5c8fd1a750e4aff44ee5f25082",
        },
        Vector {
            file: "gguf-empty.gguf",
            bytes: gguf_empty(),
            root_sha256: "1e11c6da454ac1df3618e9665c8dc8b19a170ac0f9311c72c6e39ed3a6595960",
        },
        Vector {
            file: "metadata.safetensors",
            bytes: safetensors_metadata(),
            root_sha256: "e5131475131963895d1f992a83615640e98d1cd58fd6f20569280b8925aad2d0",
        },
    ]
}

fn blessing() -> bool {
    std::env::var_os("SELVEDGE_BLESS").is_some_and(|v| v == "1")
}

#[test]
fn vectors_match_the_generator_and_their_committed_manifests() {
    let bless = blessing();
    let mut total = 0usize;
    for vector in vectors() {
        let manifest = TensorFile::from_bytes(vector.bytes.clone())
            .and_then(|file| file.manifest())
            .unwrap_or_else(|e| panic!("{}: {e}", vector.file));
        let json = manifest.to_canonical_json().unwrap();
        let root_sha256 = manifest.root_sha256().unwrap();
        if bless {
            std::fs::write(testdata(vector.file), &vector.bytes).unwrap();
            std::fs::write(testdata(&manifest_name(vector.file)), &json).unwrap();
            println!("{} root_sha256 {root_sha256}", vector.file);
            continue;
        }
        let committed = std::fs::read(testdata(vector.file)).unwrap();
        assert!(
            committed == vector.bytes,
            "{}: the committed bytes differ from the generator's",
            vector.file
        );
        let committed_json =
            std::fs::read_to_string(testdata(&manifest_name(vector.file))).unwrap();
        let from_committed = TensorFile::from_bytes(committed.clone())
            .unwrap()
            .manifest()
            .unwrap()
            .to_canonical_json()
            .unwrap();
        assert_eq!(
            from_committed, committed_json,
            "{}: the regenerated manifest differs from the committed one",
            vector.file
        );
        assert_eq!(
            manifest.file_sha256,
            sha256_hex(&committed),
            "{}",
            vector.file
        );
        assert_eq!(
            sha256_hex(committed_json.as_bytes()),
            vector.root_sha256,
            "{}: root digest",
            vector.file
        );
        assert_eq!(root_sha256, vector.root_sha256, "{}", vector.file);
        assert_eq!(
            Manifest::from_json(&committed_json).unwrap(),
            manifest,
            "{}: the committed manifest parses back to the same value",
            vector.file
        );
        total += committed.len() + committed_json.len();
    }
    assert!(bless || total < 64 << 10, "vectors total {total} bytes");
}

#[test]
fn the_vector_readme_pins_every_root_digest() {
    if blessing() {
        return;
    }
    let readme = std::fs::read_to_string(testdata("README.md")).unwrap();
    for vector in vectors() {
        assert!(
            readme.contains(vector.root_sha256),
            "testdata/README.md does not give the root digest of {}",
            vector.file
        );
        assert!(
            readme.contains(vector.file),
            "testdata/README.md does not describe {}",
            vector.file
        );
    }
}

#[test]
fn the_vectors_exercise_what_they_claim() {
    let manifests: Vec<Manifest> = vectors()
        .into_iter()
        .map(|v| TensorFile::from_bytes(v.bytes).unwrap().manifest().unwrap())
        .collect();
    let [minimal, mixed, empty, safetensors] = manifests.as_slice() else {
        panic!("four vectors");
    };
    assert!(minimal.lints.is_empty());
    assert_eq!(minimal.header_len, minimal.data_offset);
    assert_eq!(
        mixed.lints,
        [
            Lint::InferredExtent.code(),
            Lint::NonDefaultAlignment.code(),
            Lint::UnclaimedNonZero.code(),
            Lint::UnknownType.code(),
        ]
    );
    assert_eq!(mixed.alignment, Some(64));
    assert_eq!(mixed.tensors["b.unknown"].extent, "inferred");
    assert_eq!(mixed.tensors["b.unknown"].dtype, "unknown(200)");
    assert!(mixed.unclaimed.iter().any(|r| !r.zero));
    assert_eq!(
        mixed.metadata["test.f32"].preview.as_deref(),
        Some("0.0000001")
    );
    assert_eq!(
        mixed.metadata["test.f64"].preview.as_deref(),
        Some("1000000000000000000000")
    );
    assert_eq!(mixed.metadata["test.bool"].preview.as_deref(), Some("true"));
    assert_eq!(mixed.metadata["test.long"].preview, None);
    assert_eq!(mixed.metadata["tokenizer.ggml.tokens"].preview, None);
    // The canonical bytes of that key and its value, pinned exactly.
    let text = mixed.to_canonical_json().unwrap();
    let key = r#""test.name\u0001\u007f\u00e9\u202e\u0378\ue000\ud83d\ude00": {"#;
    let value = r#""preview": "\u00e9\ud83d\ude00","#;
    assert!(text.contains(key), "{text}");
    assert!(text.contains(value), "{text}");
    assert!(text
        .bytes()
        .all(|b| b == b'\n' || (b' '..=b'~').contains(&b)));
    assert!(empty.tensors.is_empty());
    assert!(empty.lints.is_empty());
    assert_eq!(empty.unclaimed.len(), 1);
    assert_eq!(safetensors.format_version, None);
    assert_eq!(safetensors.lints, [Lint::ZeroElements.code()]);
    assert_eq!(safetensors.tensors["b"].index, 0);
    assert!(safetensors.tensors["b"].offset > safetensors.tensors["w"].offset);
    // The digest covers the literal as stored, escapes and quotes included,
    // without the whitespace around it.
    let note = &safetensors.metadata["note"];
    assert_eq!(
        note.sha256,
        sha256_hex(br#""caf\u00e9 \"q\" \u0041""#),
        "note digest"
    );
    assert_eq!(note.preview.as_deref(), Some("caf\u{e9} \"q\" A"));
}

// --- The JSON Schema. ---

fn schema() -> Value {
    let text = std::fs::read_to_string(root().join("schema/selvedge.manifest-1.schema.json"))
        .expect("the schema file is readable");
    serde_json::from_str(&text).expect("the schema file is JSON")
}

fn keys(value: &Value) -> BTreeSet<String> {
    value
        .as_object()
        .unwrap_or_else(|| panic!("not an object: {value}"))
        .keys()
        .cloned()
        .collect()
}

fn strings(value: &Value) -> BTreeSet<String> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("not an array: {value}"))
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

/// The serialised vector manifests.
fn samples() -> Vec<Value> {
    vectors()
        .into_iter()
        .map(|v| {
            let m = TensorFile::from_bytes(v.bytes).unwrap().manifest().unwrap();
            serde_json::to_value(m).unwrap()
        })
        .collect()
}

/// Every object reached by `pick` in every sample.
fn objects(samples: &[Value], pick: impl Fn(&Value) -> Vec<Value>) -> Vec<Value> {
    samples.iter().flat_map(pick).collect()
}

/// Property names, and those that are null in some sample.
fn field_sets(objects: &[Value]) -> (BTreeSet<String>, BTreeSet<String>) {
    assert!(!objects.is_empty(), "the samples must exercise this object");
    let all = keys(&objects[0]);
    let mut nullable = BTreeSet::new();
    for object in objects {
        assert_eq!(keys(object), all, "serde writes every field, null or not");
        for (key, value) in object.as_object().unwrap() {
            if value.is_null() {
                nullable.insert(key.clone());
            }
        }
    }
    (all, nullable)
}

/// Whether a property schema admits `null`, by `type` or by an `anyOf` arm.
fn admits_null(property: &Value) -> bool {
    let is_null =
        |t: &Value| t == "null" || t.as_array().is_some_and(|a| a.contains(&"null".into()));
    is_null(&property["type"])
        || property["anyOf"]
            .as_array()
            .is_some_and(|arms| arms.iter().any(|arm| is_null(&arm["type"])))
}

fn assert_object_schema(schema: &Value, objects: &[Value], what: &str) {
    let (all, nullable) = field_sets(objects);
    assert_eq!(keys(&schema["properties"]), all, "{what}: property names");
    // Every member is always written, so every member is required.
    assert_eq!(strings(&schema["required"]), all, "{what}: required");
    for (name, property) in schema["properties"].as_object().unwrap() {
        assert_eq!(
            admits_null(property),
            nullable.contains(name),
            "{what}: {name} admits null exactly when serde writes null"
        );
    }
    assert_eq!(
        schema["additionalProperties"],
        Value::Bool(false),
        "{what}: closed"
    );
}

#[test]
fn the_schema_names_exactly_the_serde_fields() {
    let schema = schema();
    let samples = samples();
    // Optional fields must be null somewhere, or they would look required.
    let nulls = |pick: &dyn Fn(&Value) -> Vec<Value>, field: &str| {
        objects(&samples, pick).iter().any(|o| o[field].is_null())
    };
    let top = |m: &Value| vec![m.clone()];
    let metadata = |m: &Value| {
        m["metadata"]
            .as_object()
            .unwrap()
            .values()
            .cloned()
            .collect()
    };
    let tensors = |m: &Value| {
        m["tensors"]
            .as_object()
            .unwrap()
            .values()
            .cloned()
            .collect()
    };
    let regions = |m: &Value| m["unclaimed"].as_array().unwrap().clone();
    assert!(nulls(&top, "format_version") && nulls(&top, "alignment"));
    assert!(nulls(&metadata, "preview"));

    assert_object_schema(&schema, &objects(&samples, top), "manifest");
    let defs = &schema["$defs"];
    assert_object_schema(
        &defs["metadataDigest"],
        &objects(&samples, metadata),
        "metadata digest",
    );
    assert_object_schema(
        &defs["tensorDigest"],
        &objects(&samples, tensors),
        "tensor digest",
    );
    assert_object_schema(&defs["region"], &objects(&samples, regions), "region");
    assert_eq!(schema["properties"]["schema"]["const"], MANIFEST_SCHEMA);
}

/// Whether `from_json` accepts the minimal vector's manifest after `edit`.
fn accepts(edit: impl Fn(&mut Value)) -> bool {
    let bytes = vectors().remove(0).bytes;
    let m = TensorFile::from_bytes(bytes).unwrap().manifest().unwrap();
    let mut value = serde_json::to_value(m).unwrap();
    edit(&mut value);
    Manifest::from_json(&value.to_string()).is_ok()
}

#[test]
fn the_schema_enumerations_are_what_from_json_accepts() {
    let schema = schema();
    let props = &schema["properties"];
    let defs = &schema["$defs"];

    let lints = strings(&props["lints"]["items"]["enum"]);
    let known: BTreeSet<String> = Lint::ALL.iter().map(|l| l.code().to_string()).collect();
    assert_eq!(lints, known, "lint codes");

    assert_eq!(
        strings(&props["format"]["enum"]),
        BTreeSet::from(["gguf".to_string(), "safetensors".to_string()])
    );
    assert!(accepts(|m| m["format"] = "gguf".into()));
    assert!(accepts(|m| {
        m["format"] = "safetensors".into();
        m["format_version"] = Value::Null;
        m["alignment"] = Value::Null;
    }));
    assert!(!accepts(|m| m["format"] = "onnx".into()));

    let kinds = strings(&defs["metadataDigest"]["properties"]["kind"]["enum"]);
    assert_eq!(kinds.len(), 24);
    for kind in &kinds {
        assert!(
            accepts(|m| m["metadata"]["general.name"]["kind"] = kind.clone().into()),
            "{kind}"
        );
    }
    assert!(!accepts(
        |m| m["metadata"]["general.name"]["kind"] = "array<array<u8>>".into()
    ));

    let dtype = &defs["tensorDigest"]["properties"]["dtype"]["anyOf"];
    let labels = strings(&dtype[0]["enum"]);
    let mut expected: BTreeSet<String> = (0..TYPE_TABLE)
        .map(Dtype::from_ggml)
        .filter(|d| !matches!(d, Dtype::Unknown(_)))
        .map(|d| d.label())
        .collect();
    let safetensors_only = [
        "BOOL",
        "U8",
        "U16",
        "U32",
        "U64",
        "C64",
        "F4",
        "F6_E2M3",
        "F6_E3M2",
        "F8_E5M2",
        "F8_E8M0",
        "F8_E4M3FNUZ",
        "F8_E5M2FNUZ",
    ];
    for name in safetensors_only {
        expected.insert(Dtype::from_safetensors(name).unwrap().label());
    }
    assert_eq!(labels, expected, "dtype labels");
    for label in &labels {
        assert!(
            accepts(|m| m["tensors"]["w"]["dtype"] = label.clone().into()),
            "{label}"
        );
    }
    assert_eq!(dtype[1]["pattern"], r"^unknown\((0|[1-9][0-9]*)\)$");
    assert!(!accepts(
        |m| m["tensors"]["w"]["dtype"] = "unknown(0200)".into()
    ));
    assert!(accepts(
        |m| m["tensors"]["w"]["dtype"] = "unknown(200)".into()
    ));
    assert!(!accepts(
        |m| m["tensors"]["w"]["dtype"] = "unknown(8)".into()
    ));
    // The exclusion lists exactly the ids the table knows, and from_json
    // refuses each of them written as unknown, with or without leading zeros.
    let known: Vec<u32> = (0..TYPE_TABLE)
        .filter(|&id| !matches!(Dtype::from_ggml(id), Dtype::Unknown(_)))
        .collect();
    let ids: Vec<String> = known.iter().map(u32::to_string).collect();
    let exclusion = format!(r"^unknown\(({})\)$", ids.join("|"));
    let conditional = &schema["allOf"][1];
    assert_eq!(
        conditional["if"]["properties"]["type_table"]["minimum"],
        TYPE_TABLE
    );
    assert_eq!(
        conditional["then"]["properties"]["tensors"]["additionalProperties"]["properties"]["dtype"]
            ["not"]["pattern"],
        exclusion.as_str()
    );
    for id in &known {
        for label in [format!("unknown({id})"), format!("unknown(00{id})")] {
            assert!(
                !accepts(|m| m["tensors"]["w"]["dtype"] = label.clone().into()),
                "{label}"
            );
        }
    }
    assert!(accepts(
        |m| m["tensors"]["w"]["dtype"] = "unknown(4294967295)".into()
    ));
    assert!(!accepts(
        |m| m["tensors"]["w"]["dtype"] = "unknown(4294967296)".into()
    ));

    for extent in strings(&defs["tensorDigest"]["properties"]["extent"]["enum"]) {
        assert!(accepts(
            |m| m["tensors"]["w"]["extent"] = extent.clone().into()
        ));
    }
    assert!(!accepts(|m| m["tensors"]["w"]["extent"] = "guessed".into()));
    assert_eq!(props["algorithm"]["const"], "sha256");
    assert!(!accepts(|m| m["algorithm"] = "sha512".into()));
    assert_eq!(defs["sha256"]["pattern"], "^[0-9a-f]{64}$");
    assert!(!accepts(|m| m["file_sha256"] = "A".repeat(64).into()));
    // Every member is required, nullable ones included, and the nullable
    // ones are null exactly for safetensors.
    assert!(!accepts(|m| {
        m.as_object_mut().unwrap().remove("format_version");
    }));
    assert!(!accepts(|m| m["format_version"] = Value::Null));
    let conditional = &schema["allOf"][0];
    assert_eq!(conditional["if"]["properties"]["format"]["const"], "gguf");
    assert_eq!(
        conditional["else"]["properties"]["alignment"]["type"],
        "null"
    );
    assert!(!accepts(|m| {
        m.as_object_mut().unwrap().remove("type_table");
    }));
}
