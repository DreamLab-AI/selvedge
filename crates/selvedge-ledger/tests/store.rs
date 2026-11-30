//! The ledger on disk: init, replays that write nothing, leftover
//! temporary files, verification, and roots computed from model files.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use std::fs;

use common::*;
use selvedge_ledger::{
    build_receipt, file_root, read_receipt, Error, LedgerFile, Rollback, Status,
};

#[test]
fn init_creates_once_and_replays_identically() {
    let dir = tempfile::tempdir().unwrap();
    let file = LedgerFile::new(dir.path().join("l.json"));
    assert!(matches!(file.load(), Err(Error::Io { .. })));

    let first = file.init(&op("init"), &reviewer(), &root("v0")).unwrap();
    assert_eq!(first.status, Status::Appended);
    let bytes = fs::read(file.path()).unwrap();

    let again = file.init(&op("init"), &reviewer(), &root("v0")).unwrap();
    assert_eq!(again.status, Status::Replayed);
    assert_eq!(again.entry, first.entry);
    assert_eq!(fs::read(file.path()).unwrap(), bytes);

    let err = file
        .init(&op("init"), &reviewer(), &root("other"))
        .unwrap_err();
    assert!(matches!(err, Error::OperationConflict { .. }), "{err}");
    let err = file
        .init(&op("init-2"), &reviewer(), &root("v0"))
        .unwrap_err();
    assert!(matches!(err, Error::AlreadyInitialised { .. }), "{err}");
    assert_eq!(fs::read(file.path()).unwrap(), bytes);
}

#[test]
fn a_replayed_write_leaves_the_file_untouched() {
    let (_dir, file) = ledger_file();
    let p = promotion(&root("v0"), &root("v1"));
    assert_eq!(
        file.promote(&operation("a", 0), &p).unwrap().status,
        Status::Appended
    );
    let bytes = fs::read(file.path()).unwrap();
    assert_eq!(
        file.promote(&operation("a", 0), &p).unwrap().status,
        Status::Replayed
    );
    assert_eq!(
        file.check_promote(&operation("a", 0), &p).unwrap().status,
        Status::Replayed
    );
    assert_eq!(fs::read(file.path()).unwrap(), bytes);
    assert!(!file.temp_path().exists());
}

#[test]
fn check_promote_and_check_rollback_never_write() {
    let (_dir, file) = ledger_file();
    let bytes = fs::read(file.path()).unwrap();
    let planned = file
        .check_promote(&operation("a", 0), &promotion(&root("v0"), &root("v1")))
        .unwrap();
    assert_eq!(planned.status, Status::Appended);
    assert_eq!(planned.entry.revision, 1);
    assert_eq!(fs::read(file.path()).unwrap(), bytes);
    let err = file
        .check_rollback(&operation("b", 0), &Rollback::new(0))
        .unwrap_err();
    assert!(matches!(err, Error::NoSuchRevision { .. }), "{err}");
}

#[test]
fn a_leftover_temporary_file_neither_corrupts_nor_blocks() {
    let (_dir, file) = ledger_file();
    // What a writer that died between creating and renaming leaves behind.
    fs::write(file.temp_path(), b"{\"schema\": \"half-writ").unwrap();
    assert_eq!(file.load().unwrap().entries().len(), 1);
    file.promote(&operation("a", 0), &promotion(&root("v0"), &root("v1")))
        .unwrap();
    assert!(!file.temp_path().exists());
    let ledger = file.load().unwrap();
    assert_eq!(ledger.head().head_root(), &root("v1"));
    // A stale lock file is harmless: locks die with their holder.
    assert!(file.lock_path().exists());
    file.rollback(&operation("b", 1), &Rollback::new(0))
        .unwrap();
    assert_eq!(file.load().unwrap().entries().len(), 3);
}

#[test]
fn verify_reports_canonical_form_and_refuses_damage() {
    let (_dir, file) = ledger_file();
    file.promote(&operation("a", 0), &promotion(&root("v0"), &root("v1")))
        .unwrap();
    let report = file.verify().unwrap();
    assert!(report.canonical);
    assert_eq!(report.verification.entries, 2);
    assert_eq!(report.verification.head_root, root("v1"));

    // Line endings converted by a checkout: still valid, no longer canonical.
    let text = fs::read_to_string(file.path()).unwrap();
    fs::write(file.path(), text.replace('\n', "\r\n")).unwrap();
    let report = file.verify().unwrap();
    assert!(!report.canonical);

    // A truncated file is an error, never a partial report.
    fs::write(file.path(), &text.as_bytes()[..text.len() / 2]).unwrap();
    assert!(matches!(file.verify(), Err(Error::Document(_))));
    assert!(file
        .promote(&operation("b", 1), &promotion(&root("v1"), &root("v2")))
        .is_err());

    fs::write(file.path(), [0xff, 0xfe, 0x00]).unwrap();
    assert!(matches!(file.load(), Err(Error::Document(_))));
}

#[test]
fn roots_come_from_the_actual_model_files() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.gguf");
    let candidate = dir.path().join("candidate.gguf");
    fs::write(&base, gguf([1.0, 2.0])).unwrap();
    fs::write(&candidate, gguf([1.0, 3.0])).unwrap();

    let base_root = file_root(&base).unwrap();
    let candidate_root = file_root(&candidate).unwrap();
    assert_ne!(base_root, candidate_root);
    let expected = selvedge_tensor::TensorFile::open(&base)
        .unwrap()
        .manifest()
        .unwrap()
        .root_sha256()
        .unwrap();
    assert_eq!(base_root.as_str(), expected);

    let not_a_model = dir.path().join("notes.txt");
    fs::write(&not_a_model, b"hello").unwrap();
    assert!(matches!(file_root(&not_a_model), Err(Error::Tensor(_))));

    let panel_path = dir.path().join("panel.json");
    fs::write(
        &panel_path,
        panel_json(&[("q1", true, true), ("q2", false, true)]),
    )
    .unwrap();
    let receipt = build_receipt(&panel_path, &base_root, &candidate_root).unwrap();
    assert_eq!((receipt.cases, receipt.fixed), (2, 1));
    let receipt_path = dir.path().join("receipt.json");
    fs::write(&receipt_path, receipt.to_canonical_json().unwrap()).unwrap();
    assert_eq!(read_receipt(&receipt_path).unwrap(), receipt);

    let ledger = LedgerFile::new(dir.path().join("model.ledger.json"));
    ledger.init(&op("init"), &reviewer(), &base_root).unwrap();
    let approved = candidate_root.clone();
    let p = selvedge_ledger::Promotion::new(base_root, candidate_root, approved)
        .with_receipt(receipt, selvedge_ledger::Policy::no_regression())
        .require_passing_receipt();
    ledger.promote(&operation("edit", 0), &p).unwrap();
    assert!(ledger.verify().unwrap().canonical);
}
