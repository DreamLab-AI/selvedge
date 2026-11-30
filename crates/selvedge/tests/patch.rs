//! `selvedge patch`: the end-to-end workflow on the committed vectors, and
//! hostile input.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::*;

/// A temporary layout: `model/` holds the base, `out/` and `back/` take outputs.
struct Layout {
    _dir: tempfile::TempDir,
    model: PathBuf,
    out: PathBuf,
    back: PathBuf,
}

fn layout(vector: &str) -> (Layout, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    let out = dir.path().join("out");
    let back = dir.path().join("back");
    for d in [&model, &out, &back] {
        fs::create_dir(d).unwrap();
    }
    let base = model.join(vector);
    fs::copy(testdata().join(vector), &base).unwrap();
    (
        Layout {
            _dir: dir,
            model,
            out,
            back,
        },
        base,
    )
}

/// The root digest `manifest -o` reports on stderr.
fn root_of(model: &Path, manifest_out: &Path) -> String {
    let made = cli([Path::new("manifest"), model, Path::new("-o"), manifest_out]);
    expect_status(&made, 0, "manifest");
    lossy(&made.stderr)
        .trim()
        .strip_prefix("root_sha256 ")
        .expect("root on stderr")
        .to_string()
}

#[test]
fn build_reproduces_every_committed_patch() {
    for (vector, stem) in [
        ("gguf-minimal.gguf", "gguf-minimal.f32-element"),
        ("edit-mixed.gguf", "edit-mixed.q8-row-f16-column"),
    ] {
        let base = testdata().join(vector);
        let request = testdata().join(format!("{stem}.request.json"));
        let committed = fs::read(testdata().join(format!("{stem}.patch.json"))).unwrap();
        let built = cli([Path::new("patch"), Path::new("build"), &base, &request]);
        expect_status(&built, 0, stem);
        assert_eq!(
            built.stdout, committed,
            "{stem}: stdout is the committed patch"
        );
        let with_manifest = cli([
            Path::new("patch"),
            Path::new("build"),
            &base,
            &request,
            Path::new("--manifest"),
            &testdata().join(format!("{vector}.manifest.json")),
        ]);
        expect_status(&with_manifest, 0, stem);
        assert_eq!(with_manifest.stdout, committed, "{stem}: with --manifest");
    }
}

#[test]
fn manifest_build_show_apply_verify_explain_invert() {
    let (dirs, base) = layout("gguf-minimal.gguf");
    let request = testdata().join("gguf-minimal.f32-element.request.json");
    let committed_candidate = testdata().join("gguf-minimal.f32-element.candidate.manifest.json");

    // manifest -> patch build
    let base_manifest = dirs.out.join("base.manifest.json");
    let base_root = root_of(&base, &base_manifest);
    let patch = dirs.out.join("p.json");
    let built = cli([
        Path::new("patch"),
        Path::new("build"),
        &base,
        &request,
        Path::new("--manifest"),
        &base_manifest,
        Path::new("-o"),
        &patch,
    ]);
    expect_status(&built, 0, "build");
    let stderr = lossy(&built.stderr);
    assert!(
        stderr.contains(
            "patch_sha256 7c1c22fcbfba746f0f6a221a37ff065a1e0e569e406fd9ea4f4f5844f63f064c"
        ),
        "{stderr}"
    );
    assert_eq!(
        fs::read(&patch).unwrap(),
        fs::read(testdata().join("gguf-minimal.f32-element.patch.json")).unwrap()
    );

    // patch show, text and JSON
    let show = cli([Path::new("patch"), Path::new("show"), &patch]);
    expect_status(&show, 0, "show");
    let text = lossy(&show.stdout);
    assert!(text.contains("element 1: 2 -> 0.1"), "{text}");
    assert!(
        text.contains(&format!("base       root {base_root}")),
        "{text}"
    );
    let show_json = cli([
        Path::new("patch"),
        Path::new("show"),
        &patch,
        Path::new("--json"),
    ]);
    expect_status(&show_json, 0, "show --json");
    let value: serde_json::Value = serde_json::from_slice(&show_json.stdout).unwrap();
    assert_eq!(
        value["patch_sha256"],
        "7c1c22fcbfba746f0f6a221a37ff065a1e0e569e406fd9ea4f4f5844f63f064c"
    );
    assert_eq!(value["tensors"]["w"]["range_bytes"], 4);
    assert_eq!(value["tensors"]["w"]["byte_len"], 8);

    // patch apply, then verify against the committed candidate manifest
    let candidate = dirs.out.join("c.gguf");
    let applied = cli([
        Path::new("patch"),
        Path::new("apply"),
        &base,
        &patch,
        Path::new("-o"),
        &candidate,
    ]);
    expect_status(&applied, 0, "apply");
    let verify = cli([Path::new("verify"), &candidate, &committed_candidate]);
    expect_status(&verify, 0, "verify candidate");
    let again = cli([
        Path::new("patch"),
        Path::new("apply"),
        &base,
        &patch,
        Path::new("-o"),
        &candidate,
    ]);
    expect_status(&again, 2, "apply over an existing output");
    assert!(lossy(&again.stderr).contains("existing path"));

    // explain: exit 0, text and JSON
    let candidate_manifest = dirs.out.join("c.manifest.json");
    root_of(&candidate, &candidate_manifest);
    let explain = cli([
        Path::new("patch"),
        Path::new("explain"),
        &base_manifest,
        &candidate_manifest,
        &patch,
    ]);
    expect_status(&explain, 0, "explain");
    assert!(lossy(&explain.stdout).starts_with("explained: "));
    let explain_json = cli([
        Path::new("patch"),
        Path::new("explain"),
        &base_manifest,
        &candidate_manifest,
        &patch,
        Path::new("--json"),
    ]);
    expect_status(&explain_json, 0, "explain --json");
    let value: serde_json::Value = serde_json::from_slice(&explain_json.stdout).unwrap();
    assert_eq!(value["explained"], true);
    assert_eq!(value["findings"], serde_json::json!([]));

    // An extra, unrelated byte changed in the candidate: the unclaimed
    // padding after the tensor data (offset 104, 24 bytes).
    let mut bytes = fs::read(&candidate).unwrap();
    bytes[110] ^= 0x01;
    let tampered = dirs.out.join("tampered.gguf");
    fs::write(&tampered, &bytes).unwrap();
    let tampered_manifest = dirs.out.join("tampered.manifest.json");
    root_of(&tampered, &tampered_manifest);
    let unexplained = cli([
        Path::new("patch"),
        Path::new("explain"),
        &base_manifest,
        &tampered_manifest,
        &patch,
    ]);
    expect_status(&unexplained, 1, "explain with an unrelated byte changed");
    let text = lossy(&unexplained.stdout);
    assert!(text.starts_with("not explained: "), "{text}");
    assert!(text.contains("unclaimed[0].sha256 differs"), "{text}");
    let unexplained_json = cli([
        Path::new("patch"),
        Path::new("explain"),
        &base_manifest,
        &tampered_manifest,
        &patch,
        Path::new("--json"),
    ]);
    expect_status(&unexplained_json, 1, "explain --json, unexplained");
    let value: serde_json::Value = serde_json::from_slice(&unexplained_json.stdout).unwrap();
    assert_eq!(value["explained"], false);

    // invert, apply the inverse: identical to the original
    let inverse = dirs.out.join("inverse.json");
    let inverted = cli([
        Path::new("patch"),
        Path::new("invert"),
        &patch,
        Path::new("-o"),
        &inverse,
    ]);
    expect_status(&inverted, 0, "invert");
    let restored = dirs.back.join("restored.gguf");
    let undone = cli([
        Path::new("patch"),
        Path::new("apply"),
        &candidate,
        &inverse,
        Path::new("-o"),
        &restored,
    ]);
    expect_status(&undone, 0, "apply the inverse");
    assert_eq!(fs::read(&restored).unwrap(), fs::read(&base).unwrap());
    let twice = cli([Path::new("patch"), Path::new("invert"), &inverse]);
    expect_status(&twice, 0, "invert twice");
    assert_eq!(twice.stdout, fs::read(&patch).unwrap());
}

#[test]
fn apply_refuses_the_model_directory_unless_allowed() {
    let (dirs, base) = layout("gguf-minimal.gguf");
    let patch = testdata().join("gguf-minimal.f32-element.patch.json");
    let inside = dirs.model.join("edited.gguf");
    let nested_dir = dirs.model.join("nested");
    fs::create_dir(&nested_dir).unwrap();
    let nested = nested_dir.join("edited.gguf");
    for target in [&inside, &nested] {
        let refused = cli([
            Path::new("patch"),
            Path::new("apply"),
            &base,
            &patch,
            Path::new("-o"),
            target,
        ]);
        expect_status(&refused, 2, "apply into the model directory");
        assert!(lossy(&refused.stderr).contains("--allow-same-dir"));
        assert!(!target.exists());
    }
    let allowed = cli([
        Path::new("patch"),
        Path::new("apply"),
        &base,
        &patch,
        Path::new("-o"),
        &inside,
        Path::new("--allow-same-dir"),
    ]);
    expect_status(&allowed, 0, "apply with --allow-same-dir");
    assert!(inside.exists());
    let missing_output = cli([Path::new("patch"), Path::new("apply"), &base, &patch]);
    expect_status(&missing_output, 2, "apply without -o");
}

/// Builds a patch from an inline request, written to `dir`.
fn build_from(dir: &Path, base: &Path, request: &str, name: &str) -> PathBuf {
    let request_path = dir.join(format!("{name}.request.json"));
    fs::write(&request_path, request).unwrap();
    let patch = dir.join(format!("{name}.json"));
    let built = cli([
        Path::new("patch"),
        Path::new("build"),
        base,
        &request_path,
        Path::new("-o"),
        &patch,
    ]);
    expect_status(&built, 0, name);
    patch
}

#[test]
fn rebase_moves_a_patch_past_a_disjoint_change_and_refuses_an_overlap() {
    let (dirs, base) = layout("gguf-minimal.gguf");
    let element_1 = testdata().join("gguf-minimal.f32-element.patch.json");
    // Another change, to element 0 of the same tensor.
    let element_0 = build_from(
        &dirs.out,
        &base,
        r#"{"schema": "selvedge.edit-request/1", "edits": [
            {"op": "set_elements", "tensor": "w", "index": 0, "values": [7.5]}]}"#,
        "element-0",
    );
    let other_base = dirs.back.join("other.gguf");
    let applied = cli([
        Path::new("patch"),
        Path::new("apply"),
        &base,
        &element_0,
        Path::new("-o"),
        &other_base,
    ]);
    expect_status(&applied, 0, "apply element 0");

    let rebased = dirs.out.join("rebased.json");
    let rebase = cli([
        Path::new("patch"),
        Path::new("rebase"),
        &element_1,
        &other_base,
        Path::new("-o"),
        &rebased,
    ]);
    expect_status(&rebase, 0, "rebase onto a disjoint change");
    let both = dirs.out.join("both.gguf");
    expect_status(
        &cli([
            Path::new("patch"),
            Path::new("apply"),
            &other_base,
            &rebased,
            Path::new("-o"),
            &both,
        ]),
        0,
        "apply the rebased patch",
    );
    let both_manifest = cli([Path::new("manifest"), &both]);
    let value: serde_json::Value = serde_json::from_slice(&both_manifest.stdout).unwrap();
    assert_ne!(value["tensors"]["w"]["sha256"], serde_json::Value::Null);

    // The candidate of element 1 already holds a different byte there.
    let candidate = dirs.back.join("c.gguf");
    expect_status(
        &cli([
            Path::new("patch"),
            Path::new("apply"),
            &base,
            &element_1,
            Path::new("-o"),
            &candidate,
        ]),
        0,
        "apply element 1",
    );
    let conflict = cli([
        Path::new("patch"),
        Path::new("rebase"),
        &element_1,
        &candidate,
    ]);
    expect_status(&conflict, 2, "rebase onto an overlapping change");
    assert!(lossy(&conflict.stderr).contains("differ in the new base"));

    // A wrong --manifest is refused.
    let wrong = cli([
        Path::new("patch"),
        Path::new("rebase"),
        &element_1,
        &other_base,
        Path::new("--manifest"),
        &testdata().join("gguf-minimal.gguf.manifest.json"),
    ]);
    expect_status(&wrong, 2, "rebase with a manifest of another file");
}

/// A GGUF file with one F32 tensor whose name carries a bidi override, a
/// C1 control and ESC.
fn hostile_name_gguf() -> Vec<u8> {
    let mut gguf = Gguf::new(3).tensor("w", &[2], GGML_F32, f32_bytes(&[1.0, 2.0]));
    gguf.tensors[0].name = "w\u{202e}\u{9b}31m\u{1b}[2J".as_bytes().to_vec();
    gguf.build().bytes
}

#[test]
fn hostile_names_and_documents_never_reach_the_terminal_raw() {
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path().join("model");
    let out = dir.path().join("out");
    fs::create_dir(&model_dir).unwrap();
    fs::create_dir(&out).unwrap();
    let model = model_dir.join("m.gguf");
    fs::write(&model, hostile_name_gguf()).unwrap();

    // The request names the tensor through JSON escapes.
    let patch = build_from(
        &out,
        &model,
        r#"{"schema": "selvedge.edit-request/1", "edits": [
            {"op": "set_elements", "tensor": "w\u202e\u009b31m\u001b[2J", "index": 0, "values": [2.5]}]}"#,
        "hostile",
    );
    let candidate = out.join("c.gguf");
    let base_manifest = out.join("b.json");
    let candidate_manifest = out.join("c.json");
    let commands: Vec<(Vec<&Path>, i32)> = vec![
        (vec![Path::new("patch"), Path::new("show"), &patch], 0),
        (
            vec![
                Path::new("patch"),
                Path::new("show"),
                &patch,
                Path::new("--json"),
            ],
            0,
        ),
        (
            vec![
                Path::new("patch"),
                Path::new("apply"),
                &model,
                &patch,
                Path::new("-o"),
                &candidate,
            ],
            0,
        ),
        (
            vec![
                Path::new("manifest"),
                &model,
                Path::new("-o"),
                &base_manifest,
            ],
            0,
        ),
        (
            vec![
                Path::new("manifest"),
                &candidate,
                Path::new("-o"),
                &candidate_manifest,
            ],
            0,
        ),
        (
            vec![
                Path::new("patch"),
                Path::new("explain"),
                &base_manifest,
                &candidate_manifest,
                &patch,
            ],
            0,
        ),
        // Swapped manifests: every finding names the hostile tensor.
        (
            vec![
                Path::new("patch"),
                Path::new("explain"),
                &candidate_manifest,
                &base_manifest,
                &patch,
            ],
            1,
        ),
        (
            vec![
                Path::new("patch"),
                Path::new("explain"),
                &candidate_manifest,
                &base_manifest,
                &patch,
                Path::new("--json"),
            ],
            1,
        ),
        // A rebase that conflicts names the tensor in its error.
        (
            vec![Path::new("patch"), Path::new("rebase"), &patch, &candidate],
            2,
        ),
    ];
    for (args, status) in commands {
        let output = cli(&args);
        expect_status(&output, status, &format!("{args:?}"));
        output_safe(&output, &format!("{args:?}"));
    }
}

#[test]
fn malformed_and_mismatched_patches_exit_two_without_a_panic() {
    let (dirs, base) = layout("gguf-minimal.gguf");
    let documents = [
        ("truncated.json", "{\"schema\": \"selvedge.patch/1\""),
        ("not-json.json", "\u{1b}]0;title\u{7}"),
        // An unknown member whose name carries ESC and a bidi override.
        (
            "unknown.json",
            r#"{"schema": "selvedge.patch/1", "\u001b[2J\u202e": 1}"#,
        ),
        ("binary.json", "\u{0}\u{0}\u{ff}"),
    ];
    for (name, text) in documents {
        let path = dirs.out.join(name);
        fs::write(&path, text).unwrap();
        for args in [
            vec![Path::new("patch"), Path::new("show"), &path],
            vec![Path::new("patch"), Path::new("invert"), &path],
            vec![
                Path::new("patch"),
                Path::new("apply"),
                &base,
                &path,
                Path::new("-o"),
                &dirs.back.join("x.gguf"),
            ],
        ] {
            let output = cli(&args);
            expect_status(&output, 2, &format!("{args:?}"));
            output_safe(&output, name);
            assert!(lossy(&output.stderr).starts_with("selvedge: "));
        }
    }
    // A valid patch for a different base.
    let other = testdata().join("edit-mixed.q8-row-f16-column.patch.json");
    let wrong_base = cli([
        Path::new("patch"),
        Path::new("apply"),
        &base,
        &other,
        Path::new("-o"),
        &dirs.back.join("y.gguf"),
    ]);
    expect_status(&wrong_base, 2, "a patch for another base");
    assert!(!dirs.back.join("y.gguf").exists());
    // A malformed edit request.
    let request = dirs.out.join("bad.request.json");
    fs::write(
        &request,
        r#"{"schema": "selvedge.edit-request/1", "edits": [{"op": "frob\u001b[31m"}]}"#,
    )
    .unwrap();
    let bad_request = cli([Path::new("patch"), Path::new("build"), &base, &request]);
    expect_status(&bad_request, 2, "a malformed request");
    output_safe(&bad_request, "bad request");
    // Usage errors.
    for args in [
        vec!["patch"],
        vec!["patch", "frobnicate"],
        vec!["patch", "show"],
        vec!["patch", "show", "a.json", "--json", "--json"],
        vec!["patch", "show", "a.json", "--colour"],
        vec!["patch", "build", "a", "b", "-o"],
    ] {
        let output = cli(&args);
        expect_status(&output, 2, &format!("{args:?}"));
        assert!(lossy(&output.stderr).starts_with("selvedge: "));
    }
    let help = cli(["patch", "--help"]);
    expect_status(&help, 0, "patch --help");
    assert!(lossy(&help.stdout).contains("--allow-same-dir"));
}
