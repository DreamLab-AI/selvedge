//! `selvedge policy`: validation, canonical identity and impossible carriers.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::fs;
use std::path::Path;

use common::{cli, expect_status};

fn fixture(carrier: &str, positions: &str) -> String {
    format!(
        r#"{{
          "schema":"selvedge.policy/1",
          "id":"integration-policy",
          "carrier":"{carrier}",
          "positions":"{positions}",
          "candidate_universe":"generic_kept",
          "scope":"generic",
          "admission":{{"method":"mean_write","block_normalised":false}},
          "depth":{{"method":"global"}},
          "stealth":{{"method":"payload_subsets","budget_nats":0.01,
            "payload_size":10,"samples":10,"quantile":0.95,
            "surface":{{"method":"lowest_impact","size":4096}}}},
          "quality":{{"overall_relative_nll":0.02,"worst_slice_relative_nll":0.05,
            "recall_drop_points":2.0,"structure_drop_points":2.0}},
          "splits":{{"selection":"dev","confirmation":"confirm","confirmation_locked":true}}
        }}"#
    )
}

#[test]
fn valid_policy_prints_stable_identity() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("policy.json");
    fs::write(&path, fixture("runtime_activation", "count_and_mask_all")).unwrap();
    let first = cli([Path::new("policy"), Path::new("check"), &path]);
    expect_status(&first, 0, "policy check");
    let second = cli([
        Path::new("policy"),
        Path::new("check"),
        &path,
        Path::new("--json"),
    ]);
    expect_status(&second, 0, "policy check JSON");
    let value: serde_json::Value = serde_json::from_slice(&second.stdout).unwrap();
    let digest = value["policy_sha256"].as_str().unwrap();
    assert_eq!(digest.len(), 64, "unexpected digest {digest:?}");
    assert!(
        String::from_utf8_lossy(&first.stdout).contains(digest),
        "text and JSON modes must name the same digest"
    );
}

#[test]
fn static_policy_cannot_exempt_the_first_position() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("impossible.json");
    fs::write(
        &path,
        fixture("static_weight", "exclude_first_exempt_first"),
    )
    .unwrap();
    let output = cli([Path::new("policy"), Path::new("check"), &path]);
    expect_status(&output, 2, "impossible static policy");
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("a static weight carrier cannot exempt position zero"),
        "unexpected error: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}
