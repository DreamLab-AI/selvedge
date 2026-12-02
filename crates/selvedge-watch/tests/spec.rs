//! The specification's example is a valid record, and says what the code does.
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
use std::path::Path;

use selvedge_watch::{verify_text, Entry, State};

#[test]
fn the_example_entry_in_the_specification_verifies() {
    let spec = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/watch-run-spec.md"),
    )
    .unwrap();
    let start = spec.find("```json\n").unwrap() + "```json\n".len();
    let end = start + spec[start..].find("```").unwrap();
    let block = &spec[start..end];
    let summary = verify_text(block).unwrap();
    assert_eq!((summary.entries, summary.final_state), (1, State::Run));
    let entry: Entry = serde_json::from_str(block).unwrap();
    assert!(spec.contains(entry.sha256().unwrap().as_str()));
}
