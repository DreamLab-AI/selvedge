//! The three write rules, receipts on promotes, rollbacks and queries, on
//! an in-memory ledger.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use common::*;
use selvedge_ledger::{
    Action, Error, Evidence, EvidenceKind, Gate, Note, Operation, Policy, Receipt, Reviewer,
    Rollback, Status,
};

#[test]
fn an_identical_replay_returns_the_original_entry_and_changes_nothing() {
    let mut ledger = ledger(1);
    let before = ledger.clone();
    let again = ledger
        .promote(&operation("op-1", 0), &promotion(&root("v0"), &root("v1")))
        .unwrap();
    assert_eq!(again.status, Status::Replayed);
    assert_eq!(&again.entry, ledger.entry(1).unwrap());
    assert_eq!(ledger, before);

    // Still a replay after later entries have been appended.
    let mut longer = common::ledger(3);
    let replay = longer
        .promote(&operation("op-1", 0), &promotion(&root("v0"), &root("v1")))
        .unwrap();
    assert_eq!(replay.status, Status::Replayed);
    assert_eq!(replay.entry.revision, 1);
    assert_eq!(longer.entries().len(), 4);
}

#[test]
fn reusing_an_operation_id_with_other_inputs_is_refused() {
    let mut ledger = ledger(1);
    let before = ledger.clone();
    let cases = [
        // Another reviewer.
        (
            Operation::new(op("op-1"), Reviewer::new("someone else").unwrap(), 0),
            promotion(&root("v0"), &root("v1")),
        ),
        // Another candidate.
        (operation("op-1", 0), promotion(&root("v0"), &root("v9"))),
        // Another expected revision (stale as well, but the id decides first).
        (operation("op-1", 1), promotion(&root("v1"), &root("v2"))),
        // Extra evidence.
        (
            operation("op-1", 0),
            promotion(&root("v0"), &root("v1")).with_evidence(Evidence::new(
                EvidenceKind::new("eval-log").unwrap(),
                root("log"),
            )),
        ),
        // A patch digest.
        (
            operation("op-1", 0),
            promotion(&root("v0"), &root("v1")).with_patch(root("patch")),
        ),
        // A different approved root.
        (
            operation("op-1", 0),
            selvedge_ledger::Promotion::new(root("v0"), root("v1"), root("v8")),
        ),
        // The init entry's id.
        (operation("init", 1), promotion(&root("v1"), &root("v2"))),
    ];
    for (operation, promotion) in cases {
        let err = ledger.promote(&operation, &promotion).unwrap_err();
        assert!(
            matches!(err, Error::OperationConflict { .. }),
            "{operation:?}: {err}"
        );
    }
    assert_eq!(ledger, before);
}

#[test]
fn a_stale_expected_revision_is_refused() {
    let mut ledger = ledger(2);
    let err = ledger
        .promote(&operation("late", 1), &promotion(&root("v2"), &root("v3")))
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::Stale {
                expected: 1,
                current: 2
            }
        ),
        "{err}"
    );
    let err = ledger
        .promote(&operation("ahead", 7), &promotion(&root("v2"), &root("v3")))
        .unwrap_err();
    assert!(matches!(err, Error::Stale { expected: 7, .. }), "{err}");
}

#[test]
fn the_base_must_be_the_head_and_the_candidate_must_differ() {
    let mut ledger = ledger(1);
    let err = ledger
        .promote(&operation("x", 1), &promotion(&root("v0"), &root("v2")))
        .unwrap_err();
    assert!(matches!(err, Error::BaseMismatch { .. }), "{err}");
    let err = ledger
        .promote(&operation("x", 1), &promotion(&root("v1"), &root("v1")))
        .unwrap_err();
    assert!(matches!(err, Error::Unchanged { .. }), "{err}");
}

#[test]
fn the_approved_root_must_equal_the_computed_root() {
    let mut ledger = ledger(1);
    let p = selvedge_ledger::Promotion::new(root("v1"), root("v2"), root("v2-reviewed"));
    let err = ledger.promote(&operation("x", 1), &p).unwrap_err();
    match err {
        Error::ApprovalMismatch { approved, computed } => {
            assert_eq!(approved, root("v2-reviewed"));
            assert_eq!(computed, root("v2"));
        }
        other => panic!("{other}"),
    }
    assert_eq!(ledger.entries().len(), 2);
}

#[test]
fn a_promote_records_patch_evidence_and_receipt() {
    let mut ledger = ledger(1);
    let receipt = Receipt::build(
        &root("v1"),
        &root("v2"),
        &panel(&[("a", true, true), ("b", false, true), ("c", true, false)]),
    );
    let evidence = Evidence::new(EvidenceKind::new("manifest-diff").unwrap(), root("diff"))
        .with_note(Note::new("one tensor changed").unwrap());
    let p = promotion(&root("v1"), &root("v2"))
        .with_patch(root("patch"))
        .with_evidence(evidence.clone())
        .with_receipt(receipt.clone(), Policy::no_regression());
    let outcome = ledger.promote(&operation("x", 1), &p).unwrap();
    assert_eq!(outcome.status, Status::Appended);
    let Action::Promote(promoted) = &outcome.entry.action else {
        panic!("not a promote");
    };
    assert_eq!(promoted.patch_sha256, Some(root("patch")));
    assert_eq!(promoted.evidence, vec![evidence]);
    let check = promoted.receipt.as_ref().unwrap();
    assert_eq!(check.receipt, receipt);
    assert!(!check.passed, "one regression fails no_regression");
    assert_eq!(check.gate, Gate::Record);
    assert_eq!(
        outcome.entry.previous_sha256.as_ref(),
        ledger.entry_sha256(1)
    );
}

#[test]
fn receipts_must_match_the_promote_and_a_required_one_must_pass() {
    let mut ledger = ledger(1);
    let good = panel(&[("a", true, true), ("b", false, true)]);
    let bad = panel(&[("a", true, false)]);

    let wrong_roots = Receipt::build(&root("v0"), &root("v2"), &good);
    let err = ledger
        .promote(
            &operation("x", 1),
            &promotion(&root("v1"), &root("v2")).with_receipt(wrong_roots, Policy::exact()),
        )
        .unwrap_err();
    assert!(matches!(err, Error::ReceiptMismatch), "{err}");

    let err = ledger
        .promote(
            &operation("x", 1),
            &promotion(&root("v1"), &root("v2")).require_passing_receipt(),
        )
        .unwrap_err();
    assert!(matches!(err, Error::ReceiptMissing), "{err}");

    let failing = Receipt::build(&root("v1"), &root("v2"), &bad);
    let err = ledger
        .promote(
            &operation("x", 1),
            &promotion(&root("v1"), &root("v2"))
                .with_receipt(failing, Policy::no_regression())
                .require_passing_receipt(),
        )
        .unwrap_err();
    assert!(
        matches!(err, Error::ReceiptFailed { regressed: 1, .. }),
        "{err}"
    );

    // exact() refuses a fix as well as a regression.
    let fixing = Receipt::build(&root("v1"), &root("v2"), &good);
    let err = ledger
        .promote(
            &operation("x", 1),
            &promotion(&root("v1"), &root("v2"))
                .with_receipt(fixing.clone(), Policy::exact())
                .require_passing_receipt(),
        )
        .unwrap_err();
    assert!(
        matches!(err, Error::ReceiptFailed { fixed: 1, .. }),
        "{err}"
    );
    assert_eq!(ledger.entries().len(), 2);

    let outcome = ledger
        .promote(
            &operation("x", 1),
            &promotion(&root("v1"), &root("v2"))
                .with_receipt(fixing, Policy::no_regression())
                .require_passing_receipt(),
        )
        .unwrap();
    let Action::Promote(promoted) = &outcome.entry.action else {
        panic!("not a promote");
    };
    let check = promoted.receipt.as_ref().unwrap();
    assert!(check.passed);
    assert_eq!(check.gate, Gate::Require);
}

#[test]
fn rollback_returns_to_an_earlier_root_as_a_new_entry() {
    let mut ledger = ledger(2);
    let outcome = ledger
        .rollback(&operation("undo", 2), &Rollback::new(0))
        .unwrap();
    assert_eq!(outcome.status, Status::Appended);
    assert_eq!(outcome.entry.revision, 3);
    assert_eq!(ledger.head().head_root(), &root("v0"));
    assert_eq!(ledger.head().base_root(), Some(&root("v2")));
    assert_eq!(ledger.entries().len(), 4);
    assert_eq!(
        ledger.revisions_with_head(&root("v0")).collect::<Vec<_>>(),
        vec![0, 3]
    );
    assert_eq!(
        ledger.revisions_with_head(&root("v2")).collect::<Vec<_>>(),
        vec![2]
    );
    assert_eq!(ledger.revisions_with_head(&root("v9")).count(), 0);

    // Replay, then a conflicting reuse.
    let replay = ledger
        .rollback(&operation("undo", 2), &Rollback::new(0))
        .unwrap();
    assert_eq!(replay.status, Status::Replayed);
    let err = ledger
        .rollback(&operation("undo", 2), &Rollback::new(1))
        .unwrap_err();
    assert!(matches!(err, Error::OperationConflict { .. }), "{err}");

    // Not earlier than the head, the head's own root, or stale.
    let err = ledger
        .rollback(&operation("r", 3), &Rollback::new(3))
        .unwrap_err();
    assert!(matches!(err, Error::NoSuchRevision { .. }), "{err}");
    let err = ledger
        .rollback(&operation("r", 3), &Rollback::new(99))
        .unwrap_err();
    assert!(matches!(err, Error::NoSuchRevision { .. }), "{err}");
    let err = ledger
        .rollback(&operation("r", 3), &Rollback::new(0))
        .unwrap_err();
    assert!(matches!(err, Error::Unchanged { .. }), "{err}");
    let err = ledger
        .rollback(&operation("r", 2), &Rollback::new(1))
        .unwrap_err();
    assert!(matches!(err, Error::Stale { .. }), "{err}");

    // A promote after a rollback starts from the restored root.
    ledger
        .promote(&operation("redo", 3), &promotion(&root("v0"), &root("v1b")))
        .unwrap();
    assert!(ledger.verify().is_ok());
}

#[test]
fn rendering_escapes_and_names_every_field() {
    let mut ledger = ledger(1);
    let p = promotion(&root("v1"), &root("v2")).with_evidence(
        Evidence::new(EvidenceKind::new("note").unwrap(), root("e"))
            .with_note(Note::new("caf\u{e9} \\ ok").unwrap()),
    );
    ledger.promote(&operation("x", 1), &p).unwrap();
    let text = ledger.entry_text(2).unwrap();
    for needle in [
        "revision     2",
        "kind         promote",
        "patch        none",
        "evidence     note",
        "caf\u{e9} \\\\ ok",
        "entry_sha256 ",
    ] {
        assert!(text.contains(needle), "{needle:?} in\n{text}");
    }
    assert_eq!(ledger.history_text().lines().count(), 3);
    assert!(ledger.entry_text(3).is_none());
}
