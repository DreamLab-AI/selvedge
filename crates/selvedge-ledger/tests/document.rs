//! The ledger document: canonical text, strict parsing, chain checks and
//! what a retained head digest does and does not reveal.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use common::*;
use selvedge_ledger::{Digest, Error, Ledger, Policy, Receipt, MAX_LEDGER_BYTES};
use serde_json::{json, Value};

fn value(ledger: &Ledger) -> Value {
    serde_json::from_str(&ledger.to_canonical_json().unwrap()).unwrap()
}

fn parse(value: &Value) -> Result<Ledger, Error> {
    Ledger::from_json(&value.to_string())
}

/// Recomputes every `previous_sha256` link, as someone rewriting history
/// would.
fn relink(doc: &mut Value) {
    let entries = doc["entries"].as_array_mut().unwrap();
    let mut previous: Option<String> = None;
    for entry in entries.iter_mut() {
        entry["previous_sha256"] = previous.clone().map_or(Value::Null, Value::String);
        let text = selvedge_tensor::canonical_json(entry);
        previous = Some(selvedge_tensor::sha256_hex(text.as_bytes()));
    }
}

#[test]
fn canonical_text_round_trips_byte_for_byte() {
    let mut ledger = ledger(2);
    let receipt = Receipt::build(&root("v2"), &root("v3"), &panel(&[("a", true, true)]));
    ledger
        .promote(
            &operation("op-3", 2),
            &promotion(&root("v2"), &root("v3"))
                .with_patch(root("p"))
                .with_receipt(receipt, Policy::exact()),
        )
        .unwrap();
    let text = ledger.to_canonical_json().unwrap();
    let parsed = Ledger::from_json(&text).unwrap();
    assert_eq!(parsed, ledger);
    assert_eq!(parsed.to_canonical_json().unwrap(), text);
    assert!(text.starts_with("{\n  \"entries\": [\n"));
    assert!(text.ends_with("  \"schema\": \"selvedge.ledger/1\"\n}\n"));
    // The entry digest is over the entry's own canonical text at depth 0.
    let entry_text = selvedge_tensor::canonical_json(&value(&ledger)["entries"][1]);
    assert_eq!(
        ledger.entry_sha256(1).unwrap(),
        &Digest::of(entry_text.as_bytes())
    );
    assert_eq!(
        ledger.entry(2).unwrap().previous_sha256.as_ref(),
        ledger.entry_sha256(1)
    );
}

#[test]
fn malformed_documents_are_refused() {
    let good = value(&ledger(2));
    let mut cases: Vec<(&str, Value)> = Vec::new();
    let mut edit = |name, f: &dyn Fn(&mut Value)| {
        let mut v = good.clone();
        f(&mut v);
        cases.push((name, v));
    };
    edit("unknown top-level member", &|v| v["extra"] = json!(1));
    edit("wrong schema", &|v| {
        v["schema"] = json!("selvedge.ledger/2")
    });
    edit("unknown entry member", &|v| {
        v["entries"][1]["note"] = json!("x")
    });
    edit("unknown action member", &|v| {
        v["entries"][1]["action"]["x"] = json!(1)
    });
    edit("unknown action kind", &|v| {
        v["entries"][1]["action"]["kind"] = json!("merge")
    });
    edit("missing nullable patch", &|v| {
        v["entries"][1]["action"]
            .as_object_mut()
            .unwrap()
            .remove("patch_sha256");
    });
    edit("missing nullable previous", &|v| {
        v["entries"][0]
            .as_object_mut()
            .unwrap()
            .remove("previous_sha256");
    });
    edit("float revision", &|v| {
        v["entries"][1]["revision"] = json!(1.0)
    });
    edit("negative revision", &|v| {
        v["entries"][1]["revision"] = json!(-1)
    });
    edit("uppercase digest", &|v| {
        let up = v["entries"][1]["action"]["candidate_root"]
            .as_str()
            .unwrap()
            .to_uppercase();
        v["entries"][1]["action"]["candidate_root"] = json!(up);
    });
    edit("short digest", &|v| {
        v["entries"][0]["action"]["root"] = json!("abc")
    });
    edit("control character in reviewer", &|v| {
        v["entries"][1]["reviewer"] = json!("a\u{1b}b")
    });
    edit("bidi override in operation", &|v| {
        v["entries"][1]["operation"] = json!("op\u{202e}")
    });
    edit("blank reviewer", &|v| {
        v["entries"][1]["reviewer"] = json!("   ")
    });
    edit("no entries", &|v| v["entries"] = json!([]));
    edit("entries not an array", &|v| v["entries"] = json!({}));
    edit("bad evidence kind", &|v| {
        v["entries"][1]["action"]["evidence"] =
            json!([{"kind": "Bad Kind", "sha256": root("e").as_str(), "note": null}]);
    });
    edit("previous on init", &|v| {
        v["entries"][0]["previous_sha256"] = json!(root("x").as_str())
    });
    edit("previous missing later", &|v| {
        v["entries"][1]["previous_sha256"] = Value::Null
    });
    edit("wrong revision number", &|v| {
        v["entries"][2]["revision"] = json!(5);
        relink(v);
    });
    edit("deleted middle entry", &|v| {
        v["entries"].as_array_mut().unwrap().remove(1);
        relink(v);
    });
    edit("second init", &|v| {
        let init = v["entries"][0]["action"].clone();
        v["entries"][2]["action"] = init;
        relink(v);
    });
    edit("first entry not init", &|v| {
        let entries = v["entries"].as_array_mut().unwrap();
        entries.remove(0);
        for (i, entry) in entries.iter_mut().enumerate() {
            entry["revision"] = json!(i);
        }
        relink(v);
    });
    edit("base is not the previous head", &|v| {
        v["entries"][2]["action"]["base_root"] = json!(root("elsewhere").as_str());
        relink(v);
    });
    edit("duplicate operation id", &|v| {
        v["entries"][2]["operation"] = json!("op-1");
        relink(v);
    });
    edit("candidate equals base", &|v| {
        let base = v["entries"][2]["action"]["base_root"].clone();
        v["entries"][2]["action"]["candidate_root"] = base;
        relink(v);
    });
    edit("edited entry without relinking", &|v| {
        v["entries"][1]["reviewer"] = json!("someone else");
    });
    for (name, doc) in cases {
        let result = parse(&doc);
        assert!(result.is_err(), "{name} was accepted");
    }

    // A repeated member is refused even though serde_json::Value would
    // silently keep the last one.
    let text = good.to_string().replacen(
        "\"schema\":",
        "\"schema\":\"selvedge.ledger/1\",\"schema\":",
        1,
    );
    assert!(Ledger::from_json(&text).is_err());
    let text = good
        .to_string()
        .replacen("\"reviewer\":", "\"reviewer\":\"x\",\"reviewer\":", 1);
    assert!(Ledger::from_json(&text).is_err());
    let text = good
        .to_string()
        .replacen("\"root\":", "\"root\":\"x\",\"root\":", 1);
    assert!(Ledger::from_json(&text).is_err());

    // Trailing content, a byte order mark and non-JSON.
    assert!(Ledger::from_json(&format!("{good} {{}}")).is_err());
    assert!(Ledger::from_json(&format!("\u{feff}{good}")).is_err());
    assert!(Ledger::from_json("not json").is_err());
}

#[test]
fn receipt_checks_in_a_document_are_re_derived() {
    let mut ledger = ledger(1);
    let receipt = Receipt::build(&root("v1"), &root("v2"), &panel(&[("a", true, false)]));
    ledger
        .promote(
            &operation("op-2", 1),
            &promotion(&root("v1"), &root("v2")).with_receipt(receipt, Policy::no_regression()),
        )
        .unwrap();
    let good = value(&ledger);
    assert!(parse(&good).is_ok());

    let mut flipped = good.clone();
    flipped["entries"][2]["action"]["receipt"]["passed"] = json!(true);
    relink(&mut flipped);
    assert!(matches!(
        parse(&flipped),
        Err(Error::Chain { revision: 2, .. })
    ));

    let mut miscounted = good.clone();
    miscounted["entries"][2]["action"]["receipt"]["receipt"]["both_wrong"] = json!(5);
    relink(&mut miscounted);
    assert!(parse(&miscounted).is_err());

    let mut required = good.clone();
    required["entries"][2]["action"]["receipt"]["gate"] = json!("require");
    relink(&mut required);
    assert!(parse(&required).is_err());

    let mut other_root = good;
    other_root["entries"][2]["action"]["receipt"]["receipt"]["base_root"] =
        json!(root("v0").as_str());
    relink(&mut other_root);
    assert!(parse(&other_root).is_err());
}

#[test]
fn a_retained_head_digest_reveals_rewritten_history_and_nothing_more() {
    let ledger = ledger(3);
    let anchor_rev = 2;
    let anchor = ledger.entry_sha256(anchor_rev).unwrap().clone();

    // An edit to entry 1 without relinking breaks the chain outright.
    let mut doc = value(&ledger);
    doc["entries"][1]["reviewer"] = json!("someone else");
    assert!(matches!(parse(&doc), Err(Error::Chain { revision: 2, .. })));

    // Relinked, the rewrite verifies: the ledger is unsigned. Only the
    // retained digest shows it.
    relink(&mut doc);
    let rewritten = parse(&doc).unwrap();
    assert!(rewritten.verify().is_ok());
    assert!(matches!(
        rewritten.check_anchor(anchor_rev, &anchor),
        Err(Error::AnchorMismatch { revision: 2, .. })
    ));

    // Truncating history below the anchor is evident too.
    let mut cut = value(&ledger);
    cut["entries"].as_array_mut().unwrap().truncate(2);
    let cut = parse(&cut).unwrap();
    assert!(matches!(
        cut.check_anchor(anchor_rev, &anchor),
        Err(Error::NoSuchRevision { .. })
    ));

    // An edit after the anchored entry is not revealed by that anchor.
    let mut later = value(&ledger);
    later["entries"][3]["reviewer"] = json!("someone else");
    let later = parse(&later).unwrap();
    assert!(later.check_anchor(anchor_rev, &anchor).is_ok());
    assert_ne!(later.head_sha256(), ledger.head_sha256());
}

#[test]
fn oversized_documents_are_refused_before_parsing() {
    let huge = " ".repeat(usize::try_from(MAX_LEDGER_BYTES).unwrap() + 1);
    assert!(matches!(Ledger::from_json(&huge), Err(Error::Limit { .. })));
}

#[test]
fn the_examples_in_the_specification_hold() {
    let v0 = Digest::of(b"v0");
    assert_eq!(
        v0.as_str(),
        "0270da4daac514f30bece5788a87ad7b800f59476d0d7e6f70d4b61fbc4f5e9e"
    );
    let ledger = Ledger::init(
        op("init"),
        selvedge_ledger::Reviewer::new("A. Reviewer").unwrap(),
        v0,
    )
    .unwrap();
    assert_eq!(
        ledger.head_sha256().as_str(),
        "4469b6a3d8b19a3b1ee163cf4c2912ed77bcac35a4b01a2eca091448ad617709"
    );
    let p = panel(&[("q1", true, true), ("q2", false, true)]);
    assert_eq!(
        p.sha256().as_str(),
        "9cc5af602e895468ecc60f8b3cc1bf5b50e6fb95dc6a80759fdec17431c464cc"
    );
}
