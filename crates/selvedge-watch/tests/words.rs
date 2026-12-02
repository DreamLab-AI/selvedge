//! The documents make no verdict claims: the words the audit tests refuse
//! are absent from the README, the specification and every source comment.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

use std::fs;
use std::path::{Path, PathBuf};

/// The words that must not describe a result, with the audit tests' list
/// extended by the two the controller's own documents might be tempted by.
const VERDICT_WORDS: [&str; 7] = [
    "suspicious",
    "malicious",
    "backdoor",
    "clean",
    "safe",
    "secure",
    "trusted",
];

fn has_word(text: &str, word: &str) -> bool {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| w == word || w == format!("{word}s"))
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files(&path, out);
        } else {
            out.push(path);
        }
    }
}

#[test]
fn documents_carry_no_verdict_words() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut paths = vec![
        root.join("README.md"),
        root.join("../../docs/watch-run-spec.md"),
    ];
    files(&root.join("src"), &mut paths);
    for path in paths {
        let text = fs::read_to_string(&path).unwrap();
        for word in VERDICT_WORDS {
            assert!(!has_word(&text, word), "{} uses {word:?}", path.display());
        }
    }
}
