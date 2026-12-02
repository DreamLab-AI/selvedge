//! Panels, receipts and policies.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

type Edit<'a> = (&'a str, &'a dyn Fn(&mut serde_json::Value));

use common::*;
use selvedge_ledger::{Digest, Error, Panel, Policy, Receipt, Verdict};
use serde_json::json;

#[test]
fn a_receipt_counts_each_quadrant_and_binds_roots_and_panel() {
    let p = panel(&[
        ("a", true, true),
        ("b", true, true),
        ("c", false, true),
        ("d", true, false),
        ("e", false, false),
    ]);
    let r = Receipt::build(&root("base"), &root("cand"), &p);
    assert_eq!(
        (r.cases, r.both_correct, r.fixed, r.regressed, r.both_wrong),
        (5, 2, 1, 1, 1)
    );
    assert_eq!(r.base_root, root("base"));
    assert_eq!(r.candidate_root, root("cand"));
    assert_eq!(&r.panel_sha256, p.sha256());
    assert_eq!(r.schema, "selvedge.receipt/1");

    // The panel digest is over the panel's canonical text.
    let text = p.to_canonical_json().unwrap();
    assert_eq!(p.sha256(), &Digest::of(text.as_bytes()));
    assert_eq!(Panel::from_json(&text).unwrap(), p);

    // Order is part of the panel.
    let reordered = panel(&[
        ("b", true, true),
        ("a", true, true),
        ("c", false, true),
        ("d", true, false),
        ("e", false, false),
    ]);
    assert_ne!(reordered.sha256(), p.sha256());

    let back = Receipt::from_json(&r.to_canonical_json().unwrap()).unwrap();
    assert_eq!(back, r);
    assert_eq!(back.sha256().unwrap(), r.sha256().unwrap());
}

#[test]
fn bad_panels_are_refused() {
    let bad = [
        ("empty", json!({"schema": "selvedge.panel/1", "cases": []})),
        (
            "duplicate id",
            serde_json::from_str(&panel_json(&[("a", true, true), ("a", false, false)])).unwrap(),
        ),
        (
            "blank id",
            serde_json::from_str(&panel_json(&[(" ", true, true)])).unwrap(),
        ),
        (
            "control in id",
            serde_json::from_str(&panel_json(&[("a\u{7}", true, true)])).unwrap(),
        ),
        (
            "wrong schema",
            json!({"schema": "selvedge.panel/2", "cases": [{"id": "a", "base": true, "candidate": true}]}),
        ),
        (
            "missing schema",
            json!({"cases": [{"id": "a", "base": true, "candidate": true}]}),
        ),
        (
            "unknown member",
            json!({"schema": "selvedge.panel/1", "cases": [{"id": "a", "base": true, "candidate": true, "w": 2}]}),
        ),
        (
            "missing outcome",
            json!({"schema": "selvedge.panel/1", "cases": [{"id": "a", "base": true}]}),
        ),
        (
            "number outcome",
            json!({"schema": "selvedge.panel/1", "cases": [{"id": "a", "base": 1, "candidate": true}]}),
        ),
        (
            "long id",
            serde_json::from_str(&panel_json(&[(&"x".repeat(257), true, true)])).unwrap(),
        ),
    ];
    for (name, doc) in bad {
        assert!(
            Panel::from_json(&doc.to_string()).is_err(),
            "{name} was accepted"
        );
    }
    let dup = r#"{"schema": "selvedge.panel/1", "schema": "selvedge.panel/1", "cases": [{"id": "a", "base": true, "candidate": true}]}"#;
    assert!(Panel::from_json(dup).is_err());
    let dup_case = r#"{"schema": "selvedge.panel/1", "cases": [{"id": "a", "base": true, "base": false, "candidate": true}]}"#;
    assert!(Panel::from_json(dup_case).is_err());
}

#[test]
fn bad_receipts_are_refused() {
    let good: serde_json::Value = serde_json::from_str(
        &Receipt::build(&root("b"), &root("c"), &panel(&[("a", true, false)]))
            .to_canonical_json()
            .unwrap(),
    )
    .unwrap();
    assert!(Receipt::from_json(&good.to_string()).is_ok());
    let edits: [Edit; 6] = [
        ("sum", &|v| v["fixed"] = json!(1)),
        ("zero cases", &|v| {
            v["cases"] = json!(0);
            v["regressed"] = json!(0);
        }),
        ("schema", &|v| v["schema"] = json!("selvedge.receipt/0")),
        ("unknown", &|v| v["note"] = json!("x")),
        ("digest", &|v| v["panel_sha256"] = json!("00")),
        ("overflow", &|v| {
            v["both_correct"] = json!(u64::MAX);
            v["cases"] = json!(0);
        }),
    ];
    for (name, edit) in edits {
        let mut v = good.clone();
        edit(&mut v);
        let err = Receipt::from_json(&v.to_string());
        assert!(matches!(err, Err(Error::Receipt(_))), "{name}: {err:?}");
    }
}

#[test]
fn policies_judge_counts() {
    let r = |cases: &[(&str, bool, bool)]| Receipt::build(&root("b"), &root("c"), &panel(cases));
    let unchanged = r(&[("a", true, true), ("b", false, false)]);
    let fixes = r(&[("a", false, true), ("b", false, true)]);
    let regresses = r(&[("a", true, false), ("b", false, true)]);

    assert_eq!(Policy::exact().judge(&unchanged), Verdict::Pass);
    assert_eq!(Policy::exact().judge(&fixes), Verdict::Fail);
    assert_eq!(Policy::no_regression().judge(&fixes), Verdict::Pass);
    assert_eq!(Policy::no_regression().judge(&regresses), Verdict::Fail);
    assert_eq!(Policy::new(1, 1).judge(&regresses), Verdict::Pass);
    assert_eq!(Policy::new(0, 3).judge(&fixes), Verdict::Fail);
    assert_eq!(
        Policy::new(0, 1).with_max_fixed(1).unwrap().judge(&fixes),
        Verdict::Fail
    );
    assert!(Verdict::Pass.is_pass() && !Verdict::Fail.is_pass());

    // The serialised form always carries max_fixed and refuses an
    // unsatisfiable policy.
    let text = serde_json::to_string(&Policy::no_regression()).unwrap();
    assert_eq!(
        text,
        r#"{"max_regressed":0,"min_fixed":0,"max_fixed":null}"#
    );
    assert!(serde_json::from_str::<Policy>(r#"{"max_regressed":0,"min_fixed":0}"#).is_err());
    assert!(
        serde_json::from_str::<Policy>(r#"{"max_regressed":0,"min_fixed":2,"max_fixed":1}"#)
            .is_err()
    );
    assert_eq!(
        Policy::exact().to_string(),
        "regressed <= 0, fixed >= 0, fixed <= 0"
    );
}
