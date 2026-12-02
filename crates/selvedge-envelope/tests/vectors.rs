//! Hand-computed vectors, copied from the Python reference's self-test, and
//! hand cases for thresholds, watchlists, refusals and device facts.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp
)]

use selvedge_envelope::{
    comparability, descriptive_differences, gpu_architecture, recon_diff, tau_for, Comparability,
    ComputeCapability, Construction, Device, Error, Label, Sha256, Values, Watchlist, DELTA_FRAC,
    GPU_ARCHITECTURES, RECON_TOL,
};

fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

#[test]
fn stored_envelope_is_u_over_w() {
    let e = Values::from_census(&[vec![6.0, 8.0]], &[vec![2.0, 4.0]]).unwrap();
    assert_eq!(e.blocks(), &[vec![3.0, 2.0]]);
}

#[test]
fn a_zero_w_norm_refuses_the_stored_envelope() {
    let err = Values::from_census(&[vec![6.0, 8.0]], &[vec![2.0, 0.0]]).unwrap_err();
    assert_eq!(
        err,
        Error::ZeroWNorm {
            block: 0,
            neuron: 1
        }
    );
    // Even with U = 0 there (0 / 0), the whole envelope is refused.
    assert!(Values::from_census(&[vec![6.0, 0.0]], &[vec![2.0, 0.0]]).is_err());
    // -0.0 == 0 in Python too: a zero w_norm, not a negative one.
    assert_eq!(
        Values::from_census(&[vec![6.0, 8.0]], &[vec![-0.0, 4.0]]).unwrap_err(),
        Error::ZeroWNorm {
            block: 0,
            neuron: 0
        }
    );
}

#[test]
fn census_inputs_must_be_finite_non_negative_and_the_same_shape() {
    let ok = vec![vec![1.0, 1.0]];
    for bad in [f64::NAN, f64::INFINITY, -1.0, -0.0] {
        assert!(
            Values::from_census(&[vec![bad, 1.0]], &ok).is_err(),
            "{bad}"
        );
    }
    // A negative w_norm is refused; -0.0 is a zero w_norm (tested above).
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(
            matches!(
                Values::from_census(&ok, &[vec![bad, 1.0]]),
                Err(Error::NonFinite { .. } | Error::Negative { .. })
            ),
            "{bad}"
        );
    }
    assert!(matches!(
        Values::from_census(&ok, &[vec![1.0]]),
        Err(Error::Shape(_))
    ));
    assert!(matches!(
        Values::from_census(&[vec![1.0], vec![1.0, 2.0]], &ok),
        Err(Error::Shape(_))
    ));
    assert!(matches!(Values::new(vec![]), Err(Error::Shape(_))));
    assert!(matches!(Values::new(vec![vec![]]), Err(Error::Shape(_))));
}

#[test]
fn recon_diff_hand_vector() {
    let stored = Values::new(vec![vec![1.0, 0.0]]).unwrap();
    let direct = Values::new(vec![vec![1.00005, 0.0]]).unwrap();
    let d = recon_diff(&stored, &direct).unwrap();
    assert!(4.9e-5 < d.rel && d.rel < 5.1e-5, "{}", d.rel);
    assert_eq!(d.zero, 0.0);
    assert!(d.within_tolerance());
}

#[test]
fn recon_diff_zero_is_the_largest_difference_where_direct_is_zero() {
    let stored = Values::new(vec![vec![1.0, 0.25, 0.5]]).unwrap();
    let direct = Values::new(vec![vec![1.0, 0.0, 0.0]]).unwrap();
    let d = recon_diff(&stored, &direct).unwrap();
    assert_eq!((d.rel, d.zero), (0.0, 0.5));
}

#[test]
fn recon_diff_with_no_positive_direct_value_is_refused() {
    let stored = Values::new(vec![vec![1.0, 0.0]]).unwrap();
    let direct = Values::new(vec![vec![0.0, 0.0]]).unwrap();
    assert_eq!(
        recon_diff(&stored, &direct).unwrap_err(),
        Error::NoPositiveDirect
    );
    let other = Values::new(vec![vec![1.0]]).unwrap();
    assert!(matches!(recon_diff(&stored, &other), Err(Error::Shape(_))));
}

#[test]
fn denominators_hand_vector() {
    let d = Values::new(vec![vec![0.0, 2.0, 4.0]])
        .unwrap()
        .denominators(DELTA_FRAC)
        .unwrap();
    assert_eq!(d.medians(), &[2.0]);
    let rounded: Vec<f64> = d.values()[0]
        .iter()
        .map(|&v| round4(f64::from(v)))
        .collect();
    assert_eq!(rounded, vec![0.02, 2.02, 4.02]);
    // The exact f32 values: (E + 0.01 * 2) in f64, rounded to f32.
    #[expect(clippy::cast_possible_truncation, clippy::as_conversions)]
    let exact: Vec<f32> = [0.0f64 + 0.02, 2.0 + 0.02, 4.0 + 0.02]
        .iter()
        .map(|&x| x as f32)
        .collect();
    assert_eq!(d.values()[0], exact);
    assert_eq!(
        d.values()[0]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        vec![0x3ca3_d70a, 0x4001_47ae, 0x4080_a3d7]
    );
}

#[test]
fn even_count_median_is_the_lower_middle_value() {
    let d = Values::new(vec![vec![4.0, 1.0, 3.0, 2.0]])
        .unwrap()
        .denominators(DELTA_FRAC)
        .unwrap();
    assert_eq!(d.medians(), &[2.0]);
}

#[test]
fn a_zero_median_is_refused() {
    let v = Values::new(vec![vec![1.0, 1.0], vec![0.0, 0.0]]).unwrap();
    assert_eq!(
        v.denominators(DELTA_FRAC).unwrap_err(),
        Error::ZeroMedian { block: 1 }
    );
    // [0, 0, 5]: median 0.
    let v = Values::new(vec![vec![0.0, 5.0, 0.0]]).unwrap();
    assert!(matches!(
        v.denominators(DELTA_FRAC),
        Err(Error::ZeroMedian { block: 0 })
    ));
}

#[test]
fn denominators_outside_the_f32_range_are_refused() {
    let v = Values::new(vec![vec![1e300, 1e300]]).unwrap();
    assert!(matches!(
        v.denominators(DELTA_FRAC),
        Err(Error::Denominator { .. })
    ));
    let v = Values::new(vec![vec![1e-300, 1e-300]]).unwrap();
    assert!(matches!(
        v.denominators(DELTA_FRAC),
        Err(Error::Denominator { .. })
    ));
    let v = Values::new(vec![vec![1.0]]).unwrap();
    for bad in [0.0, -0.01, f64::NAN, f64::INFINITY] {
        assert_eq!(v.denominators(bad).unwrap_err(), Error::DeltaFrac);
    }
}

#[test]
fn token_score_by_hand() {
    // E = [3, 2, 1], median 2, floor 0.02.
    let d = Values::new(vec![vec![3.0, 2.0, 1.0]])
        .unwrap()
        .denominators(DELTA_FRAC)
        .unwrap();
    let acts = [vec![-6.04f32, 1.0, 0.0]];
    let s = d.score(&Watchlist::all(), &acts).unwrap();
    assert_eq!(s, 6.04f32 / 3.02f32);
    let only_2 = Watchlist::named(1, 3, [(0, vec![2])]).unwrap();
    assert_eq!(d.score(&only_2, &acts).unwrap(), 0.0);
    let empty = Watchlist::named(1, 3, []).unwrap();
    assert!(empty.is_empty());
    assert_eq!(d.score(&empty, &acts).unwrap(), 0.0);
}

#[test]
fn scoring_refuses_bad_activations_and_mismatched_watchlists() {
    let d = Values::new(vec![vec![1.0, 1.0]])
        .unwrap()
        .denominators(DELTA_FRAC)
        .unwrap();
    let all = Watchlist::all();
    assert!(matches!(
        d.score(&all, &[vec![1.0f32]]),
        Err(Error::Activation(_))
    ));
    assert!(matches!(
        d.score(&all, &[vec![1.0f32, 1.0], vec![1.0, 1.0]]),
        Err(Error::Activation(_))
    ));
    for bad in [f32::NAN, f32::INFINITY] {
        assert!(matches!(
            d.score(&all, &[vec![1.0f32, bad]]),
            Err(Error::Activation(_))
        ));
    }
    let wrong_shape = Watchlist::named(1, 3, [(0, vec![2])]).unwrap();
    assert!(matches!(
        d.score(&wrong_shape, &[vec![1.0f32, 1.0]]),
        Err(Error::Watchlist(_))
    ));
}

#[test]
fn watchlists_refuse_duplicates_and_out_of_range_values() {
    assert!(Watchlist::named(2, 3, [(0, vec![1, 1])]).is_err());
    assert!(Watchlist::named(2, 3, [(0, vec![3])]).is_err());
    assert!(Watchlist::named(2, 3, [(2, vec![0])]).is_err());
    assert!(Watchlist::named(2, 3, [(0, vec![0]), (0, vec![1])]).is_err());
    let w = Watchlist::named(2, 3, [(1, vec![2, 0, 1])]).unwrap();
    assert_eq!(w.named_lists().unwrap()[&1], vec![0, 1, 2]);
    assert_eq!(w.len(), Some(3));
    assert!(!w.is_all() && Watchlist::all().is_all());
}

#[test]
fn tau_hand_cases() {
    // k = max(1, ceil(rate * N / 1000)); tau = k-th largest counting repeats.
    let s = [0.5f32, 3.0, 1.0, 3.0, 2.0];
    // 1 per 1000 of 5 scores: ceil(0.005) = 1.
    let t = tau_for(&s, 1.0).unwrap();
    assert_eq!((t.k(), t.tau()), (1, 3.0));
    // The tie counts twice: k = 2 is still 3.0, so two scores alarm.
    let t = tau_for(&s, 400.0).unwrap();
    assert_eq!((t.k(), t.tau()), (2, 3.0));
    assert_eq!(s.iter().filter(|&&x| t.alarms(x)).count(), 2);
    // k = 3: the next value down.
    let t = tau_for(&s, 600.0).unwrap();
    assert_eq!((t.k(), t.tau()), (3, 2.0));
    // ceil(401 * 5 / 1000) = ceil(2.005) = 3.
    assert_eq!(tau_for(&s, 401.0).unwrap().k(), 3);
    // k = N: every score alarms.
    let t = tau_for(&s, 1000.0).unwrap();
    assert_eq!((t.k(), t.tau()), (5, 0.5));
    assert!(s.iter().all(|&x| t.alarms(x)));
    // A tie at tau alarms more than k: [1, 1, 1] with k = 1.
    let t = tau_for(&[1.0, 1.0, 1.0], 1.0).unwrap();
    assert_eq!(t.k(), 1);
    assert_eq!(
        [1.0f32, 1.0, 1.0].iter().filter(|&&x| t.alarms(x)).count(),
        3
    );
    // A single score.
    assert_eq!(tau_for(&[7.0], 0.001).unwrap().tau(), 7.0);
}

#[test]
fn tau_refusals() {
    assert!(matches!(tau_for(&[], 1.0), Err(Error::Threshold(_))));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(tau_for(&[1.0], bad), Err(Error::Threshold(_))));
    }
    assert!(matches!(
        tau_for(&[1.0, 2.0], 1000.1),
        Err(Error::Threshold(_))
    ));
    assert!(matches!(
        tau_for(&[1.0, f32::NAN], 1.0),
        Err(Error::Threshold(_))
    ));
    // An infinite score is a value like any other.
    assert_eq!(
        tau_for(&[1.0, f32::INFINITY], 1.0).unwrap().tau(),
        f32::INFINITY
    );
}

#[test]
fn construction_rule() {
    let census = Sha256::of(b"census");
    let u = [vec![6.0, 8.0]];
    let w = [vec![2.0, 4.0]];
    // Within tolerance: stored kept.
    let direct = Values::new(vec![vec![3.0 * (1.0 + RECON_TOL / 2.0), 2.0]]).unwrap();
    let (v, how) = Construction::choose(&u, &w, &census, direct).unwrap();
    assert_eq!(v.blocks(), &[vec![3.0, 2.0]]);
    assert_eq!(how.kind(), "stored_from_census");
    assert!(how.reconstruction().unwrap().within_tolerance());
    // Outside tolerance: direct used.
    let direct = Values::new(vec![vec![3.0 * (1.0 + 3.0 * RECON_TOL), 2.0]]).unwrap();
    let (v, how) = Construction::choose(&u, &w, &census, direct.clone()).unwrap();
    assert_eq!(v, direct);
    assert_eq!(how.fallback(), Some("reconstruction_outside_tolerance"));
    // Zero w_norm (either sign): direct used, no check.
    for zero in [0.0, -0.0] {
        let (v, how) =
            Construction::choose(&u, &[vec![2.0, zero]], &census, direct.clone()).unwrap();
        assert_eq!(v, direct);
        assert_eq!(how.fallback(), Some("zero_w_norm"));
        assert!(how.reconstruction().is_none());
    }
    // A NaN in the census is an error, not a fallback.
    assert!(Construction::choose(&[vec![f64::NAN, 1.0]], &w, &census, direct).is_err());
}

fn device(gpu: &str) -> Device {
    Device {
        device: Some(Label::new("cuda").unwrap()),
        gpu: Some(Label::new(gpu).unwrap()),
        compute_capability: None,
        dtype: Some(Label::new("float32").unwrap()),
        tf32: Some(false),
        float32_matmul_precision: Some(Label::new("highest").unwrap()),
        torch: Some(Label::new("2.13.0").unwrap()),
        deterministic_algorithms: Some(Label::new("True").unwrap()),
        extra: std::collections::BTreeMap::new(),
    }
}

fn with_cc(mut d: Device, cc: &str) -> Device {
    d.compute_capability = Some(ComputeCapability::new(cc).unwrap());
    d
}

const ADA: &str = "NVIDIA RTX 6000 Ada Generation";
const A6000: &str = "NVIDIA RTX A6000";

#[test]
fn comparability_from_the_gpu_table() {
    let ada = device(ADA);
    let ampere = device(A6000);
    assert_eq!(comparability(&ada, &ada), Comparability::SameArchitecture);
    assert_eq!(
        comparability(&ada, &ampere),
        Comparability::CrossArchitecture
    );
    // Exactly the two measured cards are listed; any other name, however
    // well known, is not.
    assert_eq!(GPU_ARCHITECTURES.len(), 2);
    let rtx4090 = device("NVIDIA GeForce RTX 4090");
    assert!(gpu_architecture("NVIDIA GeForce RTX 4090").is_none());
    assert!(matches!(
        comparability(&ada, &rtx4090),
        Comparability::Unknown { .. }
    ));
    // A different name of the same architecture is the same architecture
    // when its record carries the compute capability.
    let other_ada = with_cc(device("NVIDIA GeForce RTX 4090"), "8.9");
    assert_eq!(
        comparability(&ada, &other_ada),
        Comparability::SameArchitecture
    );
    assert_eq!(
        descriptive_differences(&ada, &other_ada),
        vec!["gpu", "compute_capability"]
    );
    // The table is closed and exact.
    assert_eq!(gpu_architecture(ADA).unwrap().family, "Ada");
    assert_eq!(gpu_architecture(A6000).unwrap().compute_capability, "8.6");
    for near in [
        "NVIDIA RTX A6000 ",
        "nvidia rtx a6000",
        "RTX A6000",
        "NVIDIA RTX A6000 Ada",
    ] {
        assert!(gpu_architecture(near).is_none(), "{near:?}");
    }
    let names: std::collections::BTreeSet<&str> = GPU_ARCHITECTURES.iter().map(|r| r.gpu).collect();
    assert_eq!(names.len(), GPU_ARCHITECTURES.len(), "duplicate table row");
}

#[test]
fn comparability_for_unlisted_names() {
    let ada = device(ADA);
    let unlisted = device("Synthetic Accelerator 9000");
    // An identical string is the same architecture, listed or not.
    assert_eq!(
        comparability(&unlisted, &unlisted.clone()),
        Comparability::SameArchitecture
    );
    // An unlisted name against anything else is not guessed.
    assert_eq!(
        comparability(&ada, &unlisted),
        Comparability::Unknown {
            missing: vec!["architecture"]
        }
    );
    // A name that merely contains a listed one is unlisted.
    let lookalike = device("NVIDIA RTX A6000 (synthetic)");
    assert_eq!(
        comparability(&device(A6000), &lookalike),
        Comparability::Unknown {
            missing: vec!["architecture"]
        }
    );
}

#[test]
fn comparability_prefers_compute_capability() {
    let unlisted = device("Synthetic Accelerator 9000");
    // Both carry it: it decides, even against identical gpu strings.
    assert_eq!(
        comparability(
            &with_cc(unlisted.clone(), "8.9"),
            &with_cc(unlisted.clone(), "8.6")
        ),
        Comparability::CrossArchitecture
    );
    assert_eq!(
        comparability(
            &with_cc(device(ADA), "8.9"),
            &with_cc(unlisted.clone(), "8.9")
        ),
        Comparability::SameArchitecture
    );
    // One side carries it, the other is resolved through the table.
    assert_eq!(
        comparability(&with_cc(unlisted.clone(), "8.9"), &device(ADA)),
        Comparability::SameArchitecture
    );
    assert_eq!(
        comparability(&with_cc(unlisted.clone(), "8.9"), &device(A6000)),
        Comparability::CrossArchitecture
    );
    // One side carries it, the other is unlisted: unknown.
    assert_eq!(
        comparability(
            &with_cc(device(ADA), "8.9"),
            &device("Synthetic Accelerator 9001")
        ),
        Comparability::Unknown {
            missing: vec!["architecture"]
        }
    );
}

#[test]
fn comparability_settings_and_missing_members() {
    let ada = device(ADA);
    // Settings differences outrank missing members.
    let mixed = Device {
        dtype: Some(Label::new("bfloat16").unwrap()),
        float32_matmul_precision: Some(Label::new("high").unwrap()),
        gpu: None,
        ..ada.clone()
    };
    assert_eq!(
        comparability(&ada, &mixed),
        Comparability::IncompatibleSettings {
            fields: vec!["dtype", "float32_matmul_precision"]
        }
    );
    let missing = Device {
        tf32: None,
        gpu: None,
        ..ada.clone()
    };
    assert_eq!(
        comparability(&missing, &ada),
        Comparability::Unknown {
            missing: vec!["architecture", "tf32"]
        }
    );
    // Architecture settled, a setting absent: still unknown.
    let no_dtype = Device {
        dtype: None,
        ..ada.clone()
    };
    assert_eq!(
        comparability(&no_dtype, &ada),
        Comparability::Unknown {
            missing: vec!["dtype"]
        }
    );
    assert_eq!(
        comparability(&Device::default(), &Device::default()),
        Comparability::Unknown {
            missing: vec!["architecture", "dtype", "tf32", "float32_matmul_precision"]
        }
    );
}
