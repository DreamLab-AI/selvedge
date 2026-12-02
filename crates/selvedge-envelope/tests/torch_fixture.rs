//! Bit-for-bit cross-check against PyTorch on synthetic data.
//!
//! `fixtures/torch_fixture.json` is written by `fixtures/gen_fixture.py`
//! (CPU only, fixed seed). Every f64 and f32 here must match its bit
//! pattern exactly.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

use selvedge_envelope::{recon_diff, tau_for, Values, Watchlist};
use serde_json::Value;

const FIXTURE: &str = include_str!("fixtures/torch_fixture.json");

fn f64_of(v: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(v.as_str().unwrap(), 16).unwrap())
}

fn f32_of(v: &Value) -> f32 {
    f32::from_bits(u32::from_str_radix(v.as_str().unwrap(), 16).unwrap())
}

fn arr(v: &Value) -> &Vec<Value> {
    v.as_array().unwrap()
}

fn grid64(v: &Value) -> Vec<Vec<f64>> {
    arr(v)
        .iter()
        .map(|r| arr(r).iter().map(f64_of).collect())
        .collect()
}

fn grid32(v: &Value) -> Vec<Vec<f32>> {
    arr(v)
        .iter()
        .map(|r| arr(r).iter().map(f32_of).collect())
        .collect()
}

fn bits64(x: &[Vec<f64>]) -> Vec<Vec<u64>> {
    x.iter()
        .map(|r| r.iter().map(|v| v.to_bits()).collect())
        .collect()
}

fn bits32(x: &[Vec<f32>]) -> Vec<Vec<u32>> {
    x.iter()
        .map(|r| r.iter().map(|v| v.to_bits()).collect())
        .collect()
}

fn fixture() -> Value {
    serde_json::from_str(FIXTURE).unwrap()
}

#[test]
fn fixture_is_from_the_cpu_generator() {
    let doc = fixture();
    assert_eq!(doc["generator"], "gen_fixture.py");
    assert!(doc["torch_version"].as_str().unwrap().starts_with("2."));
    assert_eq!(f64_of(&doc["delta_frac"]), selvedge_envelope::DELTA_FRAC);
    assert_eq!(arr(&doc["cases"]).len(), 5);
}

#[test]
fn every_case_matches_torch_bit_for_bit() {
    let doc = fixture();
    let delta_frac = f64_of(&doc["delta_frac"]);
    for case in arr(&doc["cases"]) {
        let name = case["name"].as_str().unwrap();
        let blocks = usize::try_from(case["blocks"].as_u64().unwrap()).unwrap();
        let neurons = usize::try_from(case["neurons"].as_u64().unwrap()).unwrap();

        // 1. Stored envelope.
        let stored =
            Values::from_census(&grid64(&case["u_incl0"]), &grid64(&case["w_norm"])).unwrap();
        assert_eq!(
            bits64(stored.blocks()),
            bits64(&grid64(&case["envelope"])),
            "{name}: envelope"
        );

        // 2. Reconstruction check.
        let direct = Values::new(grid64(&case["direct"])).unwrap();
        let diff = recon_diff(&stored, &direct).unwrap();
        assert_eq!(
            diff.rel.to_bits(),
            f64_of(&case["recon_rel"]).to_bits(),
            "{name}: rel"
        );
        assert_eq!(
            diff.zero.to_bits(),
            f64_of(&case["recon_zero"]).to_bits(),
            "{name}: zero"
        );

        // 3. Medians and f32 denominators.
        let den = stored.denominators(delta_frac).unwrap();
        let medians: Vec<u64> = den.medians().iter().map(|m| m.to_bits()).collect();
        let want: Vec<u64> = arr(&case["median"])
            .iter()
            .map(|m| f64_of(m).to_bits())
            .collect();
        assert_eq!(medians, want, "{name}: medians");
        assert_eq!(
            bits32(den.values()),
            bits32(&grid32(&case["denominators"])),
            "{name}: denominators"
        );

        // 4. Token scores, all neurons and named.
        let named = Watchlist::named(
            blocks,
            neurons,
            case["named"].as_object().unwrap().iter().map(|(b, idx)| {
                (
                    b.parse::<usize>().unwrap(),
                    arr(idx)
                        .iter()
                        .map(|j| usize::try_from(j.as_u64().unwrap()).unwrap())
                        .collect(),
                )
            }),
        )
        .unwrap();
        let mut all_scores = Vec::new();
        let mut named_scores = Vec::new();
        for token in arr(&case["activations"]) {
            let acts = grid32(token);
            all_scores.push(den.score(&Watchlist::all(), &acts).unwrap());
            named_scores.push(den.score(&named, &acts).unwrap());
        }
        let want_all: Vec<u32> = arr(&case["scores_all"])
            .iter()
            .map(|s| f32_of(s).to_bits())
            .collect();
        let want_named: Vec<u32> = arr(&case["scores_named"])
            .iter()
            .map(|s| f32_of(s).to_bits())
            .collect();
        let got_all: Vec<u32> = all_scores.iter().map(|s| s.to_bits()).collect();
        let got_named: Vec<u32> = named_scores.iter().map(|s| s.to_bits()).collect();
        assert_eq!(got_all, want_all, "{name}: all-neuron scores");
        assert_eq!(got_named, want_named, "{name}: named scores");

        // 5. Thresholds.
        for t in arr(&case["tau"]) {
            let scores = if t["scores"] == "all" {
                &all_scores
            } else {
                &named_scores
            };
            let threshold = tau_for(scores, f64_of(&t["rate"])).unwrap();
            let k = usize::try_from(t["k"].as_u64().unwrap()).unwrap();
            assert_eq!(threshold.k(), k, "{name}: k at {t}");
            assert_eq!(
                threshold.tau().to_bits(),
                f32_of(&t["tau"]).to_bits(),
                "{name}: tau at {t}"
            );
            let alarms = scores.iter().filter(|&&s| threshold.alarms(s)).count();
            assert_eq!(
                alarms,
                usize::try_from(t["alarms"].as_u64().unwrap()).unwrap(),
                "{name}: alarms at {t}"
            );
        }
    }
}

#[test]
fn thresholds_match_torch_where_rate_times_n_lands_near_a_whole_number() {
    let doc = fixture();
    let tau_only = &doc["tau_only"];
    let scores: Vec<f32> = arr(&tau_only["scores"]).iter().map(f32_of).collect();
    assert_eq!(scores.len(), 3000);
    for t in arr(&tau_only["cases"]) {
        let rate = f64_of(&t["rate"]);
        // The f64 product the generator took the ceiling of.
        assert_eq!(
            (rate * 3000.0 / 1000.0).to_bits(),
            f64_of(&t["rate_n_over_1000"]).to_bits()
        );
        let threshold = tau_for(&scores, rate).unwrap();
        assert_eq!(
            threshold.k(),
            usize::try_from(t["k"].as_u64().unwrap()).unwrap(),
            "k at {t}"
        );
        assert_eq!(threshold.tau().to_bits(), f32_of(&t["tau"]).to_bits());
        let alarms = scores.iter().filter(|&&s| threshold.alarms(s)).count();
        assert_eq!(
            alarms,
            usize::try_from(t["alarms"].as_u64().unwrap()).unwrap()
        );
    }
}
