//! `selvedge audit`: reports bound to file identity, exit codes, the
//! alignment cost gate, hostile input and the wording of the help text.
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

/// The root digest and file digest `selvedge manifest` gives for `path`.
fn identity(path: &Path) -> (String, String) {
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("m.json");
    let made = cli([Path::new("manifest"), path, Path::new("-o"), &manifest]);
    expect_status(&made, 0, "manifest");
    let root = lossy(&made.stderr)
        .trim()
        .strip_prefix("root_sha256 ")
        .unwrap()
        .to_string();
    let value: serde_json::Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    (root, value["file_sha256"].as_str().unwrap().to_string())
}

/// One gated feed-forward block of four neurons over a two-wide embedding,
/// and a five-token output embedding, in safetensors layout.
fn ffn_file(down: &[f32]) -> Vec<u8> {
    safetensors_f32(&[
        (
            "blk.0.ffn_gate.weight",
            &[4, 2],
            &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5],
        ),
        (
            "blk.0.ffn_up.weight",
            &[4, 2],
            &[1.0, 0.0, 0.0, 1.0, 1.0, -1.0, 0.5, 0.5],
        ),
        ("blk.0.ffn_down.weight", &[2, 4], down),
        (
            "output.weight",
            &[5, 2],
            &[1.0, 0.0, 0.0, 1.0, 0.7, 0.7, -1.0, 0.0, 0.0, -1.0],
        ),
    ])
}

const DOWN: [f32; 8] = [1.0, 0.0, 1.0, 9.0, 0.0, 1.0, 1.0, 0.0];

fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn delta_names_both_inputs_and_always_exits_zero() {
    let dir = tempfile::tempdir().unwrap();
    let base = write(dir.path(), "base.safetensors", &ffn_file(&DOWN));
    let mut changed = DOWN;
    changed[1] = 3.0;
    let candidate = write(dir.path(), "candidate.safetensors", &ffn_file(&changed));
    let (base_root, base_file) = identity(&base);
    let (candidate_root, candidate_file) = identity(&candidate);

    let text = cli([Path::new("audit"), Path::new("delta"), &base, &candidate]);
    expect_status(&text, 0, "delta");
    let out = lossy(&text.stdout);
    assert!(out.starts_with("selvedge.audit/1 delta\n"), "{out}");
    assert!(
        out.contains(&format!("base       root_sha256 {base_root}")),
        "{out}"
    );
    assert!(
        out.contains(&format!("           file_sha256 {base_file}")),
        "{out}"
    );
    assert!(
        out.contains(&format!("candidate  root_sha256 {candidate_root}")),
        "{out}"
    );
    assert!(
        out.contains("blk.0.ffn_down.weight (f32 2x4): rows 1 cols 1"),
        "{out}"
    );

    let json = cli([
        Path::new("audit"),
        Path::new("delta"),
        &base,
        &candidate,
        Path::new("--json"),
        Path::new("--top"),
        Path::new("2"),
        Path::new("--max-listed"),
        Path::new("1"),
    ]);
    expect_status(&json, 0, "delta --json");
    let value: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(value["schema"], "selvedge.audit/1");
    assert_eq!(value["kind"], "delta");
    assert_eq!(
        value["inputs"],
        serde_json::json!([
            {"role": "base", "root_sha256": base_root, "file_sha256": base_file},
            {"role": "candidate", "root_sha256": candidate_root, "file_sha256": candidate_file},
        ])
    );
    assert_eq!(value["report"]["top_k"], 2);
    assert_eq!(
        value["report"]["changed"][0]["name"],
        "blk.0.ffn_down.weight"
    );
    // Deterministic, with members sorted as canonical JSON has them.
    // (Re-rendering the parsed value is not a test: serde_json parses
    // floats without exact round-trip unless built with `float_roundtrip`.)
    let rerun = cli([
        Path::new("audit"),
        Path::new("delta"),
        &base,
        &candidate,
        Path::new("--json"),
        Path::new("--top"),
        Path::new("2"),
        Path::new("--max-listed"),
        Path::new("1"),
    ]);
    assert_eq!(rerun.stdout, json.stdout, "deterministic");
    assert!(lossy(&json.stdout).starts_with("{\n  \"inputs\": [\n"));
    assert!(lossy(&json.stdout).ends_with("  \"schema\": \"selvedge.audit/1\"\n}\n"));

    // Identical files: a completed report, exit 0.
    let same = cli([Path::new("audit"), Path::new("delta"), &base, &base]);
    expect_status(&same, 0, "delta of identical files");
    assert!(lossy(&same.stdout).contains("0 changed"));
}

#[test]
fn delta_of_an_applied_patch_lists_exactly_the_patched_tensors() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    fs::create_dir(&model).unwrap();
    let base = model.join("edit-mixed.gguf");
    fs::copy(testdata().join("edit-mixed.gguf"), &base).unwrap();
    let patch = testdata().join("edit-mixed.q8-row-f16-column.patch.json");
    let candidate = dir.path().join("candidate.gguf");
    expect_status(
        &cli([
            Path::new("patch"),
            Path::new("apply"),
            &base,
            &patch,
            Path::new("-o"),
            &candidate,
        ]),
        0,
        "apply",
    );
    let json = cli([
        Path::new("audit"),
        Path::new("delta"),
        &base,
        &candidate,
        Path::new("--json"),
    ]);
    expect_status(&json, 0, "delta --json");
    let value: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    let mut changed: Vec<&str> = value["report"]["changed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    changed.sort_unstable();
    let patch_json: serde_json::Value = serde_json::from_slice(&fs::read(&patch).unwrap()).unwrap();
    let declared: Vec<&str> = patch_json["tensors"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(changed, declared);
    assert_eq!(
        value["inputs"][1]["root_sha256"],
        patch_json["candidate_root"]
    );
}

#[test]
fn adapter_summary_names_the_adapter_file() {
    let dir = tempfile::tempdir().unwrap();
    // A rank-1 update B·A to a 3 x 2 weight: A is 1 x 2, B is 3 x 1. GGUF
    // lists dimensions innermost first.
    let adapter = Gguf::new(3)
        .kv_str("general.type", b"adapter")
        .kv_str("adapter.type", b"lora")
        .kv("adapter.lora.alpha", T_F32, 2.0f32.to_le_bytes().to_vec())
        .tensor(
            "blk.0.ffn_up.weight.lora_a",
            &[2, 1],
            GGML_F32,
            f32_bytes(&[3.0, 4.0]),
        )
        .tensor(
            "blk.0.ffn_up.weight.lora_b",
            &[1, 3],
            GGML_F32,
            f32_bytes(&[1.0, 0.0, 2.0]),
        );
    let path = write(dir.path(), "adapter.gguf", &adapter.build().bytes);
    let (root, file) = identity(&path);
    let text = cli([Path::new("audit"), Path::new("adapter"), &path]);
    expect_status(&text, 0, "adapter");
    let out = lossy(&text.stdout);
    assert!(
        out.contains(&format!("adapter    root_sha256 {root}")),
        "{out}"
    );
    assert!(out.contains("blk.0.ffn_up.weight r=1 3x2 scale=2"), "{out}");
    let json = cli([
        Path::new("audit"),
        Path::new("adapter"),
        &path,
        Path::new("--json"),
        Path::new("--top"),
        Path::new("1"),
    ]);
    expect_status(&json, 0, "adapter --json");
    let value: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(value["kind"], "adapter");
    assert_eq!(value["inputs"][0]["file_sha256"], file.as_str());
    let target = &value["report"]["targets"][0];
    assert_eq!(target["rank"], 1);
    // scale 2 x B·A = [[6,8],[0,0],[12,16]]: |U| = 2 x sqrt(125).
    let frobenius = target["norms"]["frobenius"].as_f64().unwrap();
    assert!(
        (frobenius - 2.0 * 125f64.sqrt()).abs() < 1e-9,
        "{frobenius}"
    );
    // A model file, not an adapter: still a completed report.
    let not_adapter = cli([
        Path::new("audit"),
        Path::new("adapter"),
        &testdata().join("gguf-minimal.gguf"),
    ]);
    expect_status(&not_adapter, 0, "adapter on a model file");
}

#[test]
fn census_with_alignment_prints_its_cost_first() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "ffn.safetensors", &ffn_file(&DOWN));
    let (root, _) = identity(&path);

    let plain = cli([Path::new("audit"), Path::new("census"), &path]);
    expect_status(&plain, 0, "census");
    let out = lossy(&plain.stdout);
    assert!(
        out.contains(&format!("file       root_sha256 {root}")),
        "{out}"
    );
    assert!(out.contains("blk.0: 4 neurons x 2 (gated)"), "{out}");
    assert!(
        lossy(&plain.stderr).is_empty(),
        "no cost line without --align"
    );

    let aligned = cli([
        Path::new("audit"),
        Path::new("census"),
        &path,
        Path::new("--json"),
        Path::new("--top"),
        Path::new("2"),
        Path::new("--align"),
        Path::new("output.weight"),
        Path::new("--threads"),
        Path::new("1"),
    ]);
    expect_status(&aligned, 0, "census --align");
    // 1 block x min(4 scores x top 2, 64) candidates x 5 rows x 2 columns.
    assert_eq!(
        lossy(&aligned.stderr),
        "alignment cost: up to 80 multiply-adds (1 block(s) x 8 candidates x 5 rows x 2 columns)\n"
    );
    let value: serde_json::Value = serde_json::from_slice(&aligned.stdout).unwrap();
    assert_eq!(value["kind"], "census");
    assert_eq!(value["inputs"][0]["root_sha256"], root.as_str());
    let alignment = &value["report"]["blocks"][0]["alignment"];
    assert_eq!(alignment["embedding"], "output.weight");
    assert_eq!(alignment["vocabulary"], 5);
    assert!(!alignment["neurons"].as_array().unwrap().is_empty());

    // Explicit candidates and blocks named by --ffn, with no gate.
    let explicit = cli([
        Path::new("audit"),
        Path::new("census"),
        &path,
        Path::new("--ffn"),
        Path::new("mine::blk.0.ffn_up.weight:blk.0.ffn_down.weight"),
        Path::new("--align"),
        Path::new("output.weight"),
        Path::new("--candidates"),
        Path::new("3,1,3"),
        Path::new("--max-candidates"),
        Path::new("2"),
        Path::new("--threads"),
        Path::new("1"),
    ]);
    expect_status(&explicit, 0, "census --ffn --candidates");
    assert!(lossy(&explicit.stderr).contains("(1 block(s) x 2 candidates x 5 rows x 2 columns)"));
    assert!(lossy(&explicit.stdout).contains("mine: 4 neurons x 2 (no gate)"));

    for (args, what) in [
        (vec!["--align", "missing.weight"], "a missing embedding"),
        (
            vec!["--align", "blk.0.ffn_up.weight", "--threads", "1"],
            "a 4-row embedding of width 2 is accepted",
        ),
        (
            vec!["--align", "output.weight", "--max-candidates", "4097"],
            "too many candidates",
        ),
        (
            vec!["--align", "output.weight", "--threads", "257"],
            "too many threads",
        ),
        (
            vec!["--candidates", "leaders"],
            "--candidates without --align",
        ),
        (
            vec!["--blocks", "0", "--ffn", "a:b:c"],
            "--blocks with --ffn",
        ),
        (vec!["--ffn", "only:two"], "a malformed --ffn"),
        (vec!["--blocks", "x"], "a malformed --blocks"),
        (vec!["--top", "1025"], "--top above the limit"),
    ] {
        let mut full = vec![
            "audit".to_string(),
            "census".to_string(),
            path.to_str().unwrap().to_string(),
        ];
        full.extend(args.iter().map(|a| a.to_string()));
        let output = cli(&full);
        let status = if what.ends_with("accepted") { 0 } else { 2 };
        expect_status(&output, status, what);
        output_safe(&output, what);
    }
}

#[test]
fn hostile_names_and_files_never_reach_the_terminal_raw() {
    let dir = tempfile::tempdir().unwrap();
    // Every tensor name carries ESC, a C1 control and a bidi override.
    let hostile = safetensors_f32(&[
        (
            "blk.0.ffn_gate.weight\u{1b}[2J",
            &[2, 2],
            &[1.0, 0.0, 0.0, 1.0],
        ),
        ("w\u{202e}\u{9b}31m", &[2, 2], &[1.0, 2.0, 3.0, 4.0]),
        ("x.lora_a\u{1b}]0;t\u{7}", &[1, 2], &[1.0, 1.0]),
    ]);
    let mut changed_values = hostile.clone();
    let last = changed_values.len() - 5;
    changed_values[last] ^= 0x40;
    let a = write(dir.path(), "a.safetensors", &hostile);
    let b = write(dir.path(), "b.safetensors", &changed_values);
    let junk = write(
        dir.path(),
        "junk.gguf",
        b"GGUF\x03\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xff",
    );
    let cases: Vec<(Vec<&Path>, i32)> = vec![
        (vec![Path::new("delta"), &a, &b], 0),
        (vec![Path::new("delta"), &a, &b, Path::new("--json")], 0),
        (vec![Path::new("adapter"), &a], 0),
        (vec![Path::new("adapter"), &a, Path::new("--json")], 0),
        (vec![Path::new("census"), &a], 0),
        (
            vec![
                Path::new("census"),
                &a,
                Path::new("--ffn"),
                Path::new("lab\u{1b}[31mel\u{202e}:w\u{202e}\u{9b}31m:missing"),
            ],
            0,
        ),
        (
            vec![
                Path::new("census"),
                &a,
                Path::new("--align"),
                Path::new("nope\u{1b}[2J"),
            ],
            2,
        ),
        (vec![Path::new("delta"), &junk, &a], 2),
        (vec![Path::new("adapter"), &junk], 2),
        (vec![Path::new("census"), &junk], 2),
        (
            vec![Path::new("census"), Path::new("/nonexistent/x.gguf")],
            2,
        ),
    ];
    for (args, status) in cases {
        let mut full: Vec<&Path> = vec![Path::new("audit")];
        full.extend(args);
        let output = cli(&full);
        expect_status(&output, status, &format!("{full:?}"));
        output_safe(&output, &format!("{full:?}"));
    }
    for args in [
        vec!["audit"],
        vec!["audit", "frobnicate"],
        vec!["audit", "delta", "one"],
        vec!["audit", "adapter", "a", "--max-listed", "3"],
    ] {
        let output = cli(&args);
        expect_status(&output, 2, &format!("{args:?}"));
        assert!(lossy(&output.stderr).starts_with("selvedge: "));
    }
}

/// Words that must not describe an audit result.
const VERDICT_WORDS: [&str; 5] = ["suspicious", "malicious", "backdoor", "clean", "safe"];

fn has_word(text: &str, word: &str) -> bool {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| w == word || w == format!("{word}s"))
}

#[test]
fn audit_help_and_readme_carry_no_verdict_words() {
    let help = cli(["audit", "--help"]);
    expect_status(&help, 0, "audit --help");
    let help = lossy(&help.stdout);
    let readme = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md"))
        .unwrap()
        .replace("\r\n", "\n");
    let start = readme
        .find("\n## Audit")
        .expect("README has an Audit section");
    let rest = &readme[start + 1..];
    let end = rest.find("\n## ").map_or(rest.len(), |i| i + 1);
    let section = &rest[..end];
    for (what, text) in [("audit --help", help.as_str()), ("README Audit", section)] {
        let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            flat.contains("These numbers are measurements, not verdicts: an unremarkable report shows nothing about a file's safety"),
            "{what} lacks the measurement sentence"
        );
        for word in VERDICT_WORDS {
            assert!(!has_word(text, word), "{what} uses {word:?}");
        }
    }
    let top = cli(["--help"]);
    let top = lossy(&top.stdout);
    for group in ["\nIdentity\n", "\nEdits\n", "\nRecord\n", "\nAudit\n"] {
        assert!(top.contains(group), "top-level help lacks {group:?}");
    }
}
