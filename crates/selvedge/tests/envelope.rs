//! `selvedge envelope inspect`: validation, digest and vocabulary.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects
)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::{cli, expect_status};

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// The worked example and its digest, from `docs/envelope-spec.md`.
fn spec_example() -> (String, String) {
    let spec = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/envelope-spec.md"),
    )
    .unwrap()
    .replace("\r\n", "\n");
    let block = |marker: &str, fence: &str| {
        let rest = &spec[spec.find(marker).unwrap()..];
        let open = format!("```{fence}\n");
        let start = rest.find(&open).unwrap() + open.len();
        let end = rest[start..].find("```").unwrap() + start;
        rest[start..end].to_owned()
    };
    (
        block("### Example record", "json"),
        block("### Example digest", "text").trim().to_owned(),
    )
}

fn write(dir: &Path, name: &str, text: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, text).unwrap();
    path
}

#[test]
fn inspect_prints_the_digest_shape_and_device_facts() {
    let (record, digest) = spec_example();
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "envelope.json", &record);

    let text = cli([Path::new("envelope"), Path::new("inspect"), &path]);
    expect_status(&text, 0, "envelope inspect");
    let stdout = lossy(&text.stdout);
    assert!(stdout.starts_with("selvedge.envelope/1\n"), "{stdout}");
    assert!(
        stdout.contains(&format!("envelope_sha256 {digest}\n")),
        "{stdout}"
    );
    assert!(stdout.contains("shape 2 blocks x 3 neurons\n"), "{stdout}");
    assert!(
        stdout.contains("construction stored_from_census\n"),
        "{stdout}"
    );
    assert!(stdout.contains("block medians 2e0 5e-1\n"), "{stdout}");
    assert!(stdout.contains("  gpu NVIDIA RTX A6000\n"), "{stdout}");
    assert!(
        stdout.contains("  compute_capability not recorded\n"),
        "{stdout}"
    );
    assert!(
        stdout.contains("  architecture Ampere 8.6 (from the GPU table)\n"),
        "{stdout}"
    );
    assert!(stdout.contains("  tf32 false\n"), "{stdout}");
    assert!(
        stdout.contains("  torch_native_overrides_deregistered [\"aten::example_op\"]\n"),
        "{stdout}"
    );
    assert!(stdout.contains("  created_at not recorded\n"), "{stdout}");

    let json = cli([
        Path::new("envelope"),
        Path::new("inspect"),
        &path,
        Path::new("--json"),
    ]);
    expect_status(&json, 0, "envelope inspect --json");
    let value: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(value["envelope_sha256"], digest.as_str());
    assert_eq!(value["schema"], "selvedge.envelope/1");
    assert_eq!(value["blocks"], 2);
    assert_eq!(value["device"]["gpu"], "NVIDIA RTX A6000");
    assert_eq!(
        value["device"]["torch_native_overrides_deregistered"][0],
        "aten::example_op"
    );
    assert_eq!(value["delta_frac"], "3f847ae147ae147b");
    assert!(value.get("envelope").is_none());
}

#[test]
fn compact_input_gives_the_same_digest() {
    let (record, digest) = spec_example();
    let compact = serde_json::from_str::<serde_json::Value>(&record)
        .unwrap()
        .to_string();
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "compact.json", &compact);
    let output = cli([Path::new("envelope"), Path::new("inspect"), &path]);
    expect_status(&output, 0, "compact record");
    assert!(lossy(&output.stdout).contains(&digest));
}

#[test]
fn invalid_records_exit_2() {
    let (record, _) = spec_example();
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in [
        (
            "schema.json",
            record.replace("selvedge.envelope/1", "selvedge.envelope/2"),
        ),
        (
            "nan.json",
            record.replacen("4008000000000000", "7ff8000000000000", 1),
        ),
        (
            "unknown.json",
            record.replacen("{\n", "{\n  \"note\": \"x\",\n", 1),
        ),
        ("not-json.json", "{".to_owned()),
    ] {
        let path = write(dir.path(), name, &text);
        let output = cli([Path::new("envelope"), Path::new("inspect"), &path]);
        expect_status(&output, 2, name);
        assert!(lossy(&output.stderr).starts_with("selvedge: "), "{name}");
    }
    for args in [
        vec!["envelope"],
        vec!["envelope", "frobnicate"],
        vec!["envelope", "inspect"],
        vec!["envelope", "inspect", "a", "b"],
    ] {
        let output = cli(&args);
        expect_status(&output, 2, &format!("{args:?}"));
    }
}

/// Words that must not describe an envelope, a score or a record.
const VERDICT_WORDS: [&str; 7] = [
    "suspicious",
    "malicious",
    "backdoor",
    "clean",
    "safe",
    "detected",
    "compromised",
];

fn has_word(text: &str, word: &str) -> bool {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| w == word || w == format!("{word}s"))
}

#[test]
fn envelope_help_output_and_readme_carry_no_verdict_words() {
    let (record, _) = spec_example();
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "envelope.json", &record);
    let help = cli(["envelope", "--help"]);
    expect_status(&help, 0, "envelope --help");
    let inspect = cli([Path::new("envelope"), Path::new("inspect"), &path]);
    let readme = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md"))
        .unwrap()
        .replace("\r\n", "\n");
    let start = readme
        .find("\n## Envelopes")
        .expect("README has an Envelopes section");
    let rest = &readme[start + 1..];
    let end = rest.find("\n## ").map_or(rest.len(), |i| i + 1);
    for (what, text) in [
        ("envelope --help", lossy(&help.stdout)),
        ("envelope inspect", lossy(&inspect.stdout)),
        ("README Envelopes", rest[..end].to_owned()),
    ] {
        for word in VERDICT_WORDS {
            assert!(!has_word(&text, word), "{what} uses {word:?}");
        }
    }
    let top = lossy(&cli(["--help"]).stdout);
    assert!(
        top.contains("\nEnvelope\n"),
        "top-level help lacks Envelope"
    );
}
