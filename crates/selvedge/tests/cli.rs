//! The `selvedge` binary: output, exit codes and error handling.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use std::path::Path;
use std::process::{Command, Output};

use common::*;

fn run(args: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_selvedge"))
        .args(args)
        .output()
        .expect("binary runs")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn ls_meta_manifest_verify_and_diff() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    let mut gguf = sample(3);
    gguf.tensors[0].name = b"evil\x1b[31m".to_vec();
    std::fs::write(&model, gguf.build().bytes).unwrap();

    let ls = run(&[Path::new("ls"), &model]);
    assert_eq!(ls.status.code(), Some(0), "{}", text(&ls.stderr));
    let out = text(&ls.stdout);
    assert!(out.contains("format: gguf v3"), "{out}");
    assert!(out.contains("lints: none"), "{out}");
    assert!(out.contains("q8_0"), "{out}");
    assert!(
        !out.contains('\x1b'),
        "control characters must be escaped: {out:?}"
    );

    let meta = run(&[Path::new("meta"), &model]);
    assert_eq!(meta.status.code(), Some(0));
    assert!(text(&meta.stdout).contains("tokenizer.ggml.tokens\tarray<string>\t3\t-"));
    let one = run(&[
        Path::new("meta"),
        &model,
        Path::new("tokenizer.chat_template"),
    ]);
    assert_eq!(text(&one.stdout), "{{ messages }}\n");
    let tokens = run(&[
        Path::new("meta"),
        &model,
        Path::new("tokenizer.ggml.tokens"),
    ]);
    assert_eq!(text(&tokens.stdout), "0\t<s>\n1\thello\n2\tworld\n");
    let missing = run(&[Path::new("meta"), &model, Path::new("nope")]);
    assert_eq!(missing.status.code(), Some(2));

    let manifest = dir.path().join("m.json");
    let made = run(&[Path::new("manifest"), &model, Path::new("-o"), &manifest]);
    assert_eq!(made.status.code(), Some(0), "{}", text(&made.stderr));
    let stdout_manifest = run(&[Path::new("manifest"), &model]);
    assert_eq!(
        std::fs::read(&manifest).unwrap(),
        stdout_manifest.stdout,
        "byte-identical"
    );

    let verify = run(&[Path::new("verify"), &model, &manifest]);
    assert_eq!(verify.status.code(), Some(0), "{}", text(&verify.stdout));

    let mut bytes = std::fs::read(&model).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    let changed = dir.path().join("changed.gguf");
    std::fs::write(&changed, &bytes).unwrap();
    let ls_changed = run(&[Path::new("ls"), &changed]);
    assert!(
        text(&ls_changed.stdout).contains("lints: unclaimed-non-zero"),
        "{}",
        text(&ls_changed.stdout)
    );
    let verify = run(&[Path::new("verify"), &changed, &manifest]);
    assert_eq!(verify.status.code(), Some(1));

    let other = dir.path().join("other.json");
    let made = run(&[Path::new("manifest"), &changed, Path::new("-o"), &other]);
    assert_eq!(made.status.code(), Some(0));
    let diff = run(&[Path::new("diff"), &manifest, &other]);
    assert_eq!(diff.status.code(), Some(1));
    assert!(text(&diff.stdout).contains("unclaimed"));
    let json = run(&[Path::new("diff"), &manifest, &other, Path::new("--json")]);
    assert_eq!(json.status.code(), Some(1));
    let parsed: selvedge_tensor::Diff = serde_json::from_slice(&json.stdout).unwrap();
    assert!(!parsed.is_identical());
    let same = run(&[Path::new("diff"), &manifest, &manifest]);
    assert_eq!(same.status.code(), Some(0));
}

fn run_strs(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_selvedge"))
        .args(args)
        .output()
        .expect("binary runs")
}

/// Fails if `text` holds any character `char::escape_debug` would escape,
/// other than newline and tab (and the printable `"`, `'` and `\`).
fn assert_terminal_safe(text: &str, what: &str) {
    for c in text.chars() {
        let printable =
            matches!(c, '\n' | '\t' | '"' | '\'' | '\\') || c.escape_debug().eq(std::iter::once(c));
        assert!(
            printable,
            "{what}: raw U+{:04X} reached the terminal: {text:?}",
            u32::from(c)
        );
    }
}

/// A GGUF file whose key, value and tensor name carry bidi overrides, a C1
/// control (CSI) and ESC.
fn hostile_text_gguf() -> Vec<u8> {
    let mut gguf = Gguf::new(3)
        .kv_str(
            "k\u{202e}exe.txt",
            "\u{202e}gnp.exe\u{9b}31m\u{1b}[2J".as_bytes(),
        )
        .kv_str_array(
            "tokenizer.ggml.tokens",
            &["\u{2066}x\u{1b}]0;t\u{7}".as_bytes()],
        )
        .tensor("w", &[1], GGML_F32, f32_bytes(&[1.0]));
    gguf.tensors[0].name = "w\u{202e}\u{9b}\u{1b}".as_bytes().to_vec();
    gguf.build().bytes
}

#[test]
fn file_derived_text_never_reaches_the_terminal_raw() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    std::fs::write(&model, hostile_text_gguf()).unwrap();
    let model = model.to_str().unwrap();
    let json = dir.path().join("m.json");
    let json = json.to_str().unwrap();
    let made = run_strs(&["manifest", model, "-o", json]);
    assert_eq!(made.status.code(), Some(0), "{}", text(&made.stderr));
    let mut other = hostile_text_gguf();
    let last = other.len() - 1;
    other[last] ^= 1;
    let other_model = dir.path().join("o.gguf");
    std::fs::write(&other_model, other).unwrap();
    let other_model = other_model.to_str().unwrap();
    let other_json = dir.path().join("o.json");
    let other_json = other_json.to_str().unwrap();
    assert_eq!(
        run_strs(&["manifest", other_model, "-o", other_json])
            .status
            .code(),
        Some(0)
    );

    let commands: Vec<Vec<&str>> = vec![
        vec!["ls", model],
        vec!["meta", model],
        vec!["meta", model, "k\u{202e}exe.txt"],
        vec!["meta", model, "tokenizer.ggml.tokens"],
        vec!["manifest", model],
        vec!["verify", model, json],
        vec!["verify", other_model, json],
        vec!["diff", json, other_json],
        vec!["diff", json, other_json, "--json"],
    ];
    for args in commands {
        let out = run_strs(&args);
        assert!(
            matches!(out.status.code(), Some(0 | 1)),
            "{args:?}: {}",
            text(&out.stderr)
        );
        assert_terminal_safe(&text(&out.stdout), &format!("{args:?} stdout"));
        assert_terminal_safe(&text(&out.stderr), &format!("{args:?} stderr"));
    }
}

/// A safetensors file from raw header JSON and data.
fn raw_safetensors(json: &str, data: &[u8]) -> Vec<u8> {
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(json.as_bytes());
    out.extend_from_slice(data);
    out
}

#[test]
fn error_messages_from_serde_and_safetensors_are_escaped() {
    let dir = tempfile::tempdir().unwrap();
    // JSON escapes, so the header is valid JSON that decodes to raw controls.
    // An unknown field whose name sets the terminal title and clears it.
    let field = raw_safetensors(
        r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"\u001b]0;INJECTED\u0007\u001b[2J\u202e":1}}"#,
        &[0; 4],
    );
    // A gap the reference reader rejects, naming the tensor in its message.
    let gap = raw_safetensors(
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"\u001b[31mRED\u202e":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"#,
        &[0; 12],
    );
    // A manifest whose unknown field carries the same payload.
    let manifest = r#"{"\u001b]0;x\u0007\u202e": 1}"#;
    for (name, bytes) in [
        ("field.safetensors", field),
        ("gap.safetensors", gap),
        ("bad.json", manifest.as_bytes().to_vec()),
    ] {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        let path = path.to_str().unwrap();
        let args: Vec<&str> = if name.ends_with(".json") {
            vec!["diff", path, path]
        } else {
            vec!["ls", path]
        };
        let out = run_strs(&args);
        assert_eq!(out.status.code(), Some(2), "{name}");
        assert_terminal_safe(&text(&out.stderr), name);
    }
}

#[test]
fn a_failing_stdout_is_exit_two_not_a_panic() {
    let Ok(full) = std::fs::OpenOptions::new().write(true).open("/dev/full") else {
        return;
    };
    let out = Command::new(env!("CARGO_BIN_EXE_selvedge"))
        .arg("help")
        .stdout(full)
        .output()
        .expect("binary runs");
    assert_eq!(out.status.code(), Some(2), "{}", text(&out.stderr));
    assert!(!text(&out.stderr).contains("panicked"));
}

#[test]
fn manifest_survives_a_refused_thread_spawn() {
    // RLIMIT_NPROC of 1 makes every thread creation fail for a normal user
    // (root is exempt, in which case this checks only the output).
    let Ok(prlimit) = Command::new("prlimit").arg("--version").output() else {
        return;
    };
    if !prlimit.status.success() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    std::fs::write(&model, sample(3).build().bytes).unwrap();
    let normal = run(&[Path::new("manifest"), &model]);
    assert_eq!(normal.status.code(), Some(0));
    let limited = Command::new("prlimit")
        .arg("--nproc=1")
        .arg(env!("CARGO_BIN_EXE_selvedge"))
        .arg("manifest")
        .arg(&model)
        .output()
        .expect("prlimit runs");
    assert_eq!(limited.status.code(), Some(0), "{}", text(&limited.stderr));
    assert_eq!(limited.stdout, normal.stdout);
}

#[cfg(unix)]
#[test]
fn output_replaces_the_path_atomically_and_never_writes_through_a_link() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    std::fs::write(&model, sample(3).build().bytes).unwrap();
    let victim = dir.path().join("victim.txt");
    std::fs::write(&victim, b"keep me").unwrap();
    let link = dir.path().join("out.json");
    std::os::unix::fs::symlink(&victim, &link).unwrap();
    let made = run(&[Path::new("manifest"), &model, Path::new("-o"), &link]);
    assert_eq!(made.status.code(), Some(0), "{}", text(&made.stderr));
    assert_eq!(std::fs::read(&victim).unwrap(), b"keep me");
    assert!(!std::fs::symlink_metadata(&link).unwrap().is_symlink());
    let names: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names.len(), 3, "no temporary file left behind: {names:?}");
}

#[test]
fn bad_input_and_usage_exit_two_without_a_panic() {
    let dir = tempfile::tempdir().unwrap();
    let junk = dir.path().join("junk.bin");
    std::fs::write(
        &junk,
        b"GGUF\x03\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xff",
    )
    .unwrap();
    for args in [
        vec![Path::new("ls"), junk.as_path()],
        vec![Path::new("manifest"), junk.as_path()],
        vec![Path::new("verify"), junk.as_path(), junk.as_path()],
        vec![Path::new("diff"), junk.as_path(), junk.as_path()],
        vec![Path::new("ls"), Path::new("/nonexistent/model.gguf")],
        vec![Path::new("frobnicate")],
        vec![
            Path::new("manifest"),
            junk.as_path(),
            Path::new("--threads"),
            Path::new("2"),
        ],
        vec![],
    ] {
        let out = run(&args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        let err = text(&out.stderr);
        assert!(!err.contains("panicked"), "{args:?}: {err}");
        assert!(err.starts_with("selvedge: "), "{args:?}: {err}");
    }
}

/// The repository's test vectors, each with its committed manifest.
const VECTORS: [&str; 4] = [
    "gguf-minimal.gguf",
    "gguf-mixed.gguf",
    "gguf-empty.gguf",
    "metadata.safetensors",
];

#[test]
fn manifest_reproduces_every_committed_vector_manifest() {
    let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata");
    for vector in VECTORS {
        let file = testdata.join(vector);
        let committed = testdata.join(format!("{vector}.manifest.json"));
        let made = run(&[Path::new("manifest"), &file]);
        assert_eq!(
            made.status.code(),
            Some(0),
            "{vector}: {}",
            text(&made.stderr)
        );
        assert_eq!(
            made.stdout,
            std::fs::read(&committed).unwrap(),
            "{vector}: stdout is the committed manifest"
        );
        let verify = run(&[Path::new("verify"), &file, &committed]);
        assert_eq!(
            verify.status.code(),
            Some(0),
            "{vector}: {}",
            text(&verify.stdout)
        );
    }
}

#[test]
fn a_different_type_table_alone_is_a_note_not_a_difference() {
    let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata");
    let dir = tempfile::tempdir().unwrap();
    for (vector, unknown_types) in [("gguf-minimal.gguf", false), ("gguf-mixed.gguf", true)] {
        let file = testdata.join(vector);
        let committed = testdata.join(format!("{vector}.manifest.json"));
        let recorded = std::fs::read_to_string(&committed).unwrap();
        let bumped_text = recorded.replace("\"type_table\": 44", "\"type_table\": 45");
        assert_ne!(recorded, bumped_text, "{vector}: fixture has type_table 44");
        let bumped = dir.path().join(format!("{vector}.bumped.json"));
        std::fs::write(&bumped, bumped_text).unwrap();

        let verify = run(&[Path::new("verify"), &file, &bumped]);
        let diff = run(&[Path::new("diff"), &committed, &bumped]);
        if unknown_types {
            assert_eq!(verify.status.code(), Some(1), "{vector}");
            assert_eq!(diff.status.code(), Some(1), "{vector}");
            assert!(text(&diff.stdout).contains("type_table: 44 -> 45"));
            assert!(text(&diff.stdout).contains("comparable only at equal type_table"));
        } else {
            assert_eq!(
                verify.status.code(),
                Some(0),
                "{vector}: {}",
                text(&verify.stdout)
            );
            assert_eq!(diff.status.code(), Some(0), "{vector}");
            // verify takes the recorded manifest as the old side.
            for (out, note) in [(&verify, "45 -> 44"), (&diff, "44 -> 45")] {
                let out = text(&out.stdout);
                assert!(out.starts_with("identical: "), "{out}");
                assert!(out.contains(&format!("note: type_table {note}")), "{out}");
            }
        }
    }
}
