//! Shared fixtures: synthetic roots, names and a minimal GGUF file.
#![allow(
    dead_code,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

use selvedge_ledger::{
    Digest, Ledger, LedgerFile, Operation, OperationId, Panel, Promotion, Reviewer,
};

/// A synthetic manifest root.
pub fn root(label: &str) -> Digest {
    Digest::of(format!("synthetic manifest {label}").as_bytes())
}

pub fn op(id: &str) -> OperationId {
    OperationId::new(id).unwrap()
}

pub fn reviewer() -> Reviewer {
    Reviewer::new("reviewer-a").unwrap()
}

pub fn operation(id: &str, expected: u64) -> Operation {
    Operation::new(op(id), reviewer(), expected)
}

/// A promote from `base` to `candidate`, approved as `candidate`.
pub fn promotion(base: &Digest, candidate: &Digest) -> Promotion {
    Promotion::new(base.clone(), candidate.clone(), candidate.clone())
}

/// A ledger with init at `root("v0")` and promotes to v1 .. v`n`.
pub fn ledger(n: u64) -> Ledger {
    let mut ledger = Ledger::init(op("init"), reviewer(), root("v0")).unwrap();
    for i in 1..=n {
        let base = root(&format!("v{}", i - 1));
        let candidate = root(&format!("v{i}"));
        ledger
            .promote(
                &operation(&format!("op-{i}"), i - 1),
                &promotion(&base, &candidate),
            )
            .unwrap();
    }
    ledger
}

/// A panel document with cases given as (id, base, candidate).
pub fn panel_json(cases: &[(&str, bool, bool)]) -> String {
    let cases: Vec<serde_json::Value> = cases
        .iter()
        .map(|(id, b, c)| serde_json::json!({"id": id, "base": b, "candidate": c}))
        .collect();
    serde_json::json!({"schema": "selvedge.panel/1", "cases": cases}).to_string()
}

pub fn panel(cases: &[(&str, bool, bool)]) -> Panel {
    Panel::from_json(&panel_json(cases)).unwrap()
}

/// A ledger file in a fresh temporary directory, initialised at v0.
pub fn ledger_file() -> (tempfile::TempDir, LedgerFile) {
    let dir = tempfile::tempdir().unwrap();
    let file = LedgerFile::new(dir.path().join("model.ledger.json"));
    file.init(&op("init"), &reviewer(), &root("v0")).unwrap();
    (dir, file)
}

fn gguf_string(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

/// A GGUF v3 file with no metadata and one f32 tensor `w` of two values.
pub fn gguf(values: [f32; 2]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes()); // tensors
    out.extend_from_slice(&0u64.to_le_bytes()); // metadata entries
    gguf_string(&mut out, "w");
    out.extend_from_slice(&1u32.to_le_bytes()); // dimensions
    out.extend_from_slice(&2u64.to_le_bytes()); // ne[0]
    out.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
    out.extend_from_slice(&0u64.to_le_bytes()); // relative offset
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
