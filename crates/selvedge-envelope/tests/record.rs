//! The `selvedge.envelope/1` record: canonical text, digest, strict parsing,
//! the worked example in `docs/envelope-spec.md`, and the vocabulary of
//! everything the crate prints.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

use std::collections::BTreeMap;
use std::path::Path;

use selvedge_envelope::{
    Comparability, Construction, Corpus, Creation, Device, Envelope, EnvelopeParts, Error,
    ExtraValue, Label, PositionZero, ReconDiff, Sha256, Values, DELTA_FRAC,
};
use serde_json::{json, Value};

/// The record worked through in `docs/envelope-spec.md`, section 8.
fn example() -> Envelope {
    let mut extra = BTreeMap::new();
    extra.insert(
        "torch_native_overrides_deregistered".to_owned(),
        ExtraValue::Array(vec![ExtraValue::String("aten::example_op".to_owned())]),
    );
    Envelope::new(EnvelopeParts {
        model_root: Sha256::of(b"v0"),
        values: Values::new(vec![vec![3.0, 2.0, 1.0], vec![0.5, 0.0, 1.0]]).unwrap(),
        construction: Construction::StoredFromCensus {
            census_sha256: Sha256::of(b"census"),
            reconstruction: Some(ReconDiff {
                rel: 0.0,
                zero: 0.0,
            }),
        },
        corpus: Corpus {
            sha256: Sha256::of(b"corpus"),
            position0: PositionZero::Included,
        },
        delta_frac: DELTA_FRAC,
        device: Device {
            device: Some(Label::new("cuda").unwrap()),
            gpu: Some(Label::new("NVIDIA RTX A6000").unwrap()),
            compute_capability: None,
            dtype: Some(Label::new("float32").unwrap()),
            tf32: Some(false),
            float32_matmul_precision: Some(Label::new("highest").unwrap()),
            torch: Some(Label::new("2.13.0").unwrap()),
            deterministic_algorithms: Some(Label::new("True").unwrap()),
            extra,
        },
        creation: Creation {
            tool: Label::new("example 1").unwrap(),
            code_sha256: None,
            created_at: None,
        },
    })
    .unwrap()
}

fn example_value() -> Value {
    serde_json::from_str(&example().to_canonical_json().unwrap()).unwrap()
}

fn parse(value: &Value) -> Result<Envelope, Error> {
    Envelope::from_json(&value.to_string())
}

fn spec() -> String {
    std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/envelope-spec.md"),
    )
    .unwrap()
    .replace("\r\n", "\n")
}

/// The first fenced block after `marker` in the specification.
fn spec_block(marker: &str, fence: &str) -> String {
    let text = spec();
    let at = text
        .find(marker)
        .unwrap_or_else(|| panic!("spec lacks {marker:?}"));
    let rest = &text[at..];
    let open = format!("```{fence}\n");
    let start = rest.find(&open).unwrap() + open.len();
    let end = rest[start..].find("```").unwrap() + start;
    rest[start..end].to_owned()
}

#[test]
fn the_spec_example_is_the_canonical_text_and_its_digest() {
    let text = example().to_canonical_json().unwrap();
    assert_eq!(spec_block("### Example record", "json"), text);
    let digest = spec_block("### Example digest", "text");
    assert_eq!(digest.trim(), example().sha256().unwrap().as_str());
    assert_eq!(Envelope::from_json(&text).unwrap(), example());
}

#[test]
fn round_trip_is_exact_and_the_digest_is_stable() {
    let e = example();
    let text = e.to_canonical_json().unwrap();
    let back = Envelope::from_json(&text).unwrap();
    assert_eq!(back, e);
    assert_eq!(back.to_canonical_json().unwrap(), text);
    assert_eq!(back.sha256().unwrap(), e.sha256().unwrap());
    // Non-canonical but valid input (compact, reordered) gives the same digest.
    let compact = example_value().to_string();
    assert_eq!(
        Envelope::from_json(&compact).unwrap().sha256().unwrap(),
        e.sha256().unwrap()
    );
}

#[test]
fn floats_are_bit_patterns() {
    let v = example_value();
    assert_eq!(v["envelope"][0][0], "4008000000000000");
    assert_eq!(v["delta_frac"], "3f847ae147ae147b");
    assert_eq!(v["envelope"][1][1], "0000000000000000");
}

#[test]
fn f64_bit_patterns_round_trip_for_awkward_values() {
    for x in [
        0.1,
        1e-5,
        1e15,
        1e16,
        5e-324,
        f64::MIN_POSITIVE,
        f64::MAX,
        2.0,
        1.000_000_000_000_000_2,
        0.300_000_000_000_000_04,
    ] {
        let e = Envelope::new(EnvelopeParts {
            values: Values::new(vec![vec![x, 1.0]]).unwrap(),
            ..example().parts().clone()
        })
        .unwrap();
        let back = Envelope::from_json(&e.to_canonical_json().unwrap()).unwrap();
        assert_eq!(back.values().blocks()[0][0].to_bits(), x.to_bits(), "{x:e}");
    }
}

#[test]
fn strict_parse_refuses_unknown_members() {
    let mut v = example_value();
    v["comment"] = json!("x");
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    let mut v = example_value();
    v["construction"]["note"] = Value::Null;
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    let mut v = example_value();
    v["corpus"]["note"] = Value::Null;
    assert!(matches!(parse(&v), Err(Error::Document(_))));
}

#[test]
fn strict_parse_refuses_missing_members_even_nullable_ones() {
    for (outer, inner) in [
        ("creation", "code_sha256"),
        ("construction", "reconstruction"),
    ] {
        let mut v = example_value();
        v[outer].as_object_mut().unwrap().remove(inner);
        assert!(parse(&v).is_err(), "{outer}.{inner}");
    }
    let mut v = example_value();
    v.as_object_mut().unwrap().remove("delta_frac");
    assert!(parse(&v).is_err());
}

#[test]
fn strict_parse_refuses_a_wrong_schema() {
    for schema in ["selvedge.envelope/2", "selvedge.ledger/1", ""] {
        let mut v = example_value();
        v["schema"] = json!(schema);
        assert!(matches!(parse(&v), Err(Error::Document(_))), "{schema}");
    }
}

#[test]
fn strict_parse_refuses_ragged_and_mislabelled_shapes() {
    let mut v = example_value();
    v["envelope"][1].as_array_mut().unwrap().pop();
    assert!(matches!(parse(&v), Err(Error::Shape(_))));
    let mut v = example_value();
    v["blocks"] = json!(3);
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    let mut v = example_value();
    v["neurons_per_block"] = json!(1);
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    let mut v = example_value();
    v["envelope"] = json!([]);
    assert!(matches!(parse(&v), Err(Error::Shape(_))));
}

#[test]
fn strict_parse_refuses_nan_infinite_and_negative_values() {
    for (bits, what) in [
        ("7ff8000000000000", "NaN"),
        ("fff8000000000001", "negative NaN"),
        ("7ff0000000000000", "infinity"),
        ("bff0000000000000", "-1"),
        ("8000000000000000", "-0"),
    ] {
        let mut v = example_value();
        v["envelope"][0][1] = json!(bits);
        assert!(
            matches!(
                parse(&v),
                Err(Error::NonFinite { .. } | Error::Negative { .. })
            ),
            "{what}"
        );
        let mut v = example_value();
        v["construction"]["reconstruction"]["rel"] = json!(bits);
        assert!(matches!(parse(&v), Err(Error::Document(_))), "rel {what}");
        let mut v = example_value();
        v["delta_frac"] = json!(bits);
        assert_eq!(
            parse(&v).unwrap_err(),
            Error::DeltaFrac,
            "delta_frac {what}"
        );
    }
}

#[test]
fn strict_parse_refuses_floats_not_written_as_bit_patterns() {
    for bad in [
        json!(3.0),
        json!("4008"),
        json!("4008000000000000 "),
        json!("3F847AE147AE147B"),
        json!("0x40080000000000"),
    ] {
        let mut v = example_value();
        v["envelope"][0][0] = bad.clone();
        assert!(matches!(parse(&v), Err(Error::Document(_))), "{bad}");
    }
}

#[test]
fn strict_parse_refuses_repeated_members() {
    let text = example().to_canonical_json().unwrap();
    let doubled = text.replacen("\"blocks\": 2,", "\"blocks\": 2,\n  \"blocks\": 2,", 1);
    assert_ne!(doubled, text);
    assert!(Envelope::from_json(&doubled).is_err());
    // A typed device member, and a free-form one.
    for (once, twice) in [
        ("\"gpu\": ", "\"gpu\": \"x\",\n    \"gpu\": "),
        (
            "\"torch_native_overrides_deregistered\": ",
            "\"torch_native_overrides_deregistered\": [],\n    \"torch_native_overrides_deregistered\": ",
        ),
    ] {
        let doubled = text.replacen(once, twice, 1);
        assert_ne!(doubled, text);
        assert!(Envelope::from_json(&doubled).is_err(), "{once}");
    }
    // A member repeated inside a free-form object value.
    let mut v = example_value();
    v["device"]["harness"] = json!({});
    let nested = v
        .to_string()
        .replacen("\"harness\":{}", "\"harness\":{\"a\":1,\"a\":2}", 1);
    assert!(nested.contains("\"a\":2"));
    assert!(Envelope::from_json(&nested).is_err());
}

#[test]
fn strict_parse_refuses_bad_text_digests_and_extra_keys() {
    let mut v = example_value();
    v["model_root"] = json!("ABC");
    assert!(parse(&v).is_err());
    let mut v = example_value();
    v["device"]["gpu"] = json!("A\u{202e}B");
    assert!(parse(&v).is_err());
    let mut v = example_value();
    v["device"]["Bad Key"] = json!("x");
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    let mut v = example_value();
    v["device"]["compute_capability"] = json!("sm_89");
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    let mut v = example_value();
    v["corpus"]["position0"] = json!("excluded");
    assert!(parse(&v).is_err());
}

#[test]
fn construction_members_must_agree() {
    // stored_from_census without a census digest.
    let mut v = example_value();
    v["construction"]["census_sha256"] = Value::Null;
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    // stored_from_census with rel above RECON_TOL.
    let mut v = example_value();
    v["construction"]["reconstruction"]["rel"] = json!(format!("{:016x}", 2e-4f64.to_bits()));
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    // direct, outside tolerance, with rel inside it.
    let mut v = example_value();
    v["construction"]["kind"] = json!("direct");
    v["construction"]["fallback"] = json!("reconstruction_outside_tolerance");
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    v["construction"]["reconstruction"]["rel"] = json!(format!("{:016x}", 2e-4f64.to_bits()));
    let e = parse(&v).unwrap();
    assert_eq!(
        e.construction().fallback(),
        Some("reconstruction_outside_tolerance")
    );
    // direct with no census but a census digest.
    let mut v = example_value();
    v["construction"] = json!({"kind": "direct", "fallback": "no_census",
        "census_sha256": Sha256::of(b"c").as_str(), "reconstruction": null});
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    v["construction"]["census_sha256"] = Value::Null;
    assert_eq!(parse(&v).unwrap().construction(), &Construction::Direct);
}

#[test]
fn oversized_text_is_refused_before_parsing() {
    let text = " ".repeat(usize::try_from(selvedge_envelope::MAX_ENVELOPE_BYTES).unwrap() + 1);
    assert!(matches!(
        Envelope::from_json(&text),
        Err(Error::Limit { .. })
    ));
}

/// Words that must not describe a score, a comparison or a record.
const VERDICT_WORDS: [&str; 7] = [
    "suspicious",
    "malicious",
    "backdoor",
    "clean",
    "safe",
    "detected",
    "compromised",
];

/// Whole words, case-insensitive, with a plural `s` (as in
/// `selvedge/tests/audit.rs`).
fn has_word(text: &str, word: &str) -> bool {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| w == word || w == format!("{word}s"))
}

#[test]
fn no_verdict_words_in_docs_or_messages() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut texts: Vec<(String, String)> = vec![
        ("envelope-spec.md".into(), spec()),
        (
            "README.md".into(),
            std::fs::read_to_string(root.join("README.md")).unwrap(),
        ),
    ];
    for file in ["lib.rs", "math.rs", "device.rs", "record.rs", "text.rs"] {
        texts.push((
            file.into(),
            std::fs::read_to_string(root.join("src").join(file)).unwrap(),
        ));
    }
    let comparabilities = [
        Comparability::SameArchitecture,
        Comparability::CrossArchitecture,
        Comparability::IncompatibleSettings {
            fields: vec!["dtype"],
        },
        Comparability::Unknown {
            missing: vec!["tf32"],
        },
    ];
    for c in comparabilities {
        texts.push(("Comparability".into(), c.to_string()));
    }
    let errors = [
        Error::ZeroWNorm {
            block: 0,
            neuron: 0,
        },
        Error::NoPositiveDirect,
        Error::ZeroMedian { block: 0 },
        Error::DeltaFrac,
        Error::Denominator {
            block: 0,
            neuron: 0,
            value: 0.0,
        },
    ];
    for e in errors {
        texts.push(("Error".into(), e.to_string()));
    }
    for (what, text) in &texts {
        for word in VERDICT_WORDS {
            assert!(!has_word(text, word), "{what} uses {word:?}");
        }
    }
}

/// A device record with exactly the keys the experiment harness writes
/// (synthetic values of the same shape).
fn harness_device(gpu: &str) -> String {
    format!(
        r#"{{"device": "cuda", "gpu": "{gpu}", "dtype": "float32", "tf32": false,
            "float32_matmul_precision": "highest", "torch": "2.13.0+cu130",
            "deterministic_algorithms": "True",
            "torch_native_overrides_deregistered": ["aten::synthetic_a", "aten::synthetic_b"]}}"#
    )
}

#[test]
fn harness_device_records_parse_and_compare() {
    use selvedge_envelope::comparability;
    let ada: Device =
        serde_json::from_str(&harness_device("NVIDIA RTX 6000 Ada Generation")).unwrap();
    let ada_again: Device =
        serde_json::from_str(&harness_device("NVIDIA RTX 6000 Ada Generation")).unwrap();
    let a6000: Device = serde_json::from_str(&harness_device("NVIDIA RTX A6000")).unwrap();
    assert_eq!(
        ada.gpu.as_ref().unwrap().as_str(),
        "NVIDIA RTX 6000 Ada Generation"
    );
    assert_eq!(ada.compute_capability, None);
    assert_eq!(
        ada.deterministic_algorithms.as_ref().unwrap().as_str(),
        "True"
    );
    assert_eq!(
        ada.extra["torch_native_overrides_deregistered"],
        ExtraValue::Array(vec![
            ExtraValue::String("aten::synthetic_a".into()),
            ExtraValue::String("aten::synthetic_b".into()),
        ])
    );
    assert_eq!(
        comparability(&ada, &a6000),
        Comparability::CrossArchitecture
    );
    assert_eq!(
        comparability(&a6000, &ada),
        Comparability::CrossArchitecture
    );
    assert_eq!(
        comparability(&ada, &ada_again),
        Comparability::SameArchitecture
    );
    assert_eq!(
        comparability(&a6000, &a6000),
        Comparability::SameArchitecture
    );
}

#[test]
fn harness_device_records_round_trip_canonically_and_unchanged() {
    let raw: Value = serde_json::from_str(&harness_device("NVIDIA RTX A6000")).unwrap();
    let device: Device = serde_json::from_value(raw.clone()).unwrap();
    // The record's canonical text is the harness record's canonical text:
    // no member added, dropped or rewritten.
    let canonical = |v: &Value| selvedge_tensor::canonical_json(v);
    assert_eq!(
        canonical(&serde_json::to_value(&device).unwrap()),
        canonical(&raw)
    );
    let mut v = example_value();
    v["device"] = raw.clone();
    let e = parse(&v).unwrap();
    let text = e.to_canonical_json().unwrap();
    let back: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(back["device"], raw);
    assert_eq!(
        Envelope::from_json(&text)
            .unwrap()
            .to_canonical_json()
            .unwrap(),
        text
    );
}

#[test]
fn free_form_device_members_are_preserved_exactly() {
    let extra = json!({
        "nested": {"z": [1, -2, true, null, "s\u{e9}\n\"q\""], "a": {"deep": [[]]}},
        "big": 18446744073709551615u64,
        "neg": -9223372036854775807i64,
        "empty": "",
    });
    let mut v = example_value();
    for (k, x) in extra.as_object().unwrap() {
        v["device"][k] = x.clone();
    }
    let text = parse(&v).unwrap().to_canonical_json().unwrap();
    let back: Value = serde_json::from_str(&text).unwrap();
    for (k, x) in extra.as_object().unwrap() {
        assert_eq!(&back["device"][k], x, "{k}");
        assert_eq!(
            selvedge_tensor::canonical_json(&back["device"][k]),
            selvedge_tensor::canonical_json(x)
        );
    }
}

#[test]
fn free_form_device_members_refuse_floats_nulls_for_typed_members_and_deep_nesting() {
    let mut v = example_value();
    v["device"]["ratio"] = json!(0.5);
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    let mut v = example_value();
    v["device"]["gpu"] = Value::Null;
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    let mut v = example_value();
    v["device"]["tf32"] = json!("false");
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    let mut deep = json!(1);
    for _ in 0..=selvedge_envelope::MAX_DEVICE_EXTRA_DEPTH {
        deep = json!([deep]);
    }
    let mut v = example_value();
    v["device"]["deep"] = deep;
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    let mut v = example_value();
    v["device"]["long"] =
        json!("x".repeat(usize::try_from(selvedge_envelope::MAX_DEVICE_EXTRA_BYTES).unwrap()));
    assert!(matches!(parse(&v), Err(Error::Document(_))));
    // Built by hand, an extra key may not shadow a typed member.
    let mut device = example().device().clone();
    device.extra.insert("gpu".into(), ExtraValue::Null);
    assert!(matches!(device.validate(), Err(Error::Text { .. })));
}
