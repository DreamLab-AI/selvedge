//! Property tests: order invariance, the all-neuron bound, the alarm count
//! at a threshold, and exact serialisation.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

use proptest::prelude::*;
use selvedge_envelope::{
    tau_for, Construction, Corpus, Creation, Device, Envelope, EnvelopeParts, Label, PositionZero,
    Sha256, Values, Watchlist, DELTA_FRAC,
};

/// An envelope of 1..=4 blocks of 1..=9 neurons, values in [0.01, 100),
/// with the activations of one token for it.
fn envelope_and_token() -> impl Strategy<Value = (Vec<Vec<f64>>, Vec<Vec<f32>>)> {
    (1usize..=4, 1usize..=9).prop_flat_map(|(blocks, neurons)| {
        (
            prop::collection::vec(prop::collection::vec(0.01f64..100.0, neurons), blocks),
            prop::collection::vec(prop::collection::vec(-1e3f32..1e3, neurons), blocks),
        )
    })
}

/// A named watchlist for `blocks` x `neurons`: one (possibly empty) set of
/// indices per block, given as a list in arbitrary order.
fn lists(blocks: usize, neurons: usize) -> impl Strategy<Value = Vec<(usize, Vec<usize>)>> {
    prop::collection::vec(prop::collection::btree_set(0..neurons, 0..=neurons), blocks).prop_map(
        |sets| {
            sets.into_iter()
                .enumerate()
                .map(|(b, s)| (b, s.into_iter().collect()))
                .collect()
        },
    )
}

proptest! {
    #[test]
    fn scores_do_not_depend_on_watchlist_order(
        ((values, token), picked) in envelope_and_token()
            .prop_flat_map(|(v, t)| { let (b, n) = (v.len(), v[0].len()); (Just((v, t)), lists(b, n)) }),
        seed in any::<u64>(),
    ) {
        let blocks = values.len();
        let neurons = values[0].len();
        let den = Values::new(values).unwrap().denominators(DELTA_FRAC).unwrap();
        // The watched (block, index) pairs, shuffled by the seed.
        let mut pairs: Vec<(usize, usize)> = picked
            .iter()
            .flat_map(|(b, idx)| idx.iter().map(move |&j| (*b, j)))
            .collect();
        let mut state = seed | 1;
        for i in (1..pairs.len()).rev() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let j = usize::try_from(state % u64::try_from(i + 1).unwrap()).unwrap();
            pairs.swap(i, j);
        }
        // An independent running maximum, in the shuffled order and in its
        // reverse, straight from the f32 denominators.
        let oracle = |order: &mut dyn Iterator<Item = &(usize, usize)>| {
            order.fold(0.0f32, |m, &(b, j)| {
                let r = token[b][j].abs() / den.values()[b][j];
                if r > m { r } else { m }
            })
        };
        let forward = oracle(&mut pairs.iter());
        let backward = oracle(&mut pairs.iter().rev());
        prop_assert_eq!(forward.to_bits(), backward.to_bits());
        // The watchlist built from the shuffled pairs, block by block in
        // first-seen order with indices in shuffled order.
        let mut grouped: Vec<(usize, Vec<usize>)> = Vec::new();
        for &(b, j) in &pairs {
            match grouped.iter_mut().find(|(g, _)| *g == b) {
                Some((_, idx)) => idx.push(j),
                None => grouped.push((b, vec![j])),
            }
        }
        let watchlist = Watchlist::named(blocks, neurons, grouped).unwrap();
        prop_assert_eq!(den.score(&watchlist, &token).unwrap().to_bits(), forward.to_bits());
    }

    #[test]
    fn the_all_neuron_score_bounds_every_named_score(
        ((values, token), picked) in envelope_and_token()
            .prop_flat_map(|(v, t)| { let (b, n) = (v.len(), v[0].len()); (Just((v, t)), lists(b, n)) }),
    ) {
        let blocks = values.len();
        let neurons = values[0].len();
        let den = Values::new(values).unwrap().denominators(DELTA_FRAC).unwrap();
        let named = Watchlist::named(blocks, neurons, picked).unwrap();
        let all = den.score(&Watchlist::all(), &token).unwrap();
        let some = den.score(&named, &token).unwrap();
        prop_assert!(all >= some);
        prop_assert!(some >= 0.0);
    }

    #[test]
    fn at_least_k_scores_reach_tau(
        scores in prop::collection::vec(
            prop_oneof![0.0f32..10.0, (0u8..8).prop_map(|q| f32::from(q) * 0.5)],
            1..400,
        ),
        rate in 0.001f64..1000.0,
    ) {
        let t = tau_for(&scores, rate).unwrap();
        let alarms = scores.iter().filter(|&&s| t.alarms(s)).count();
        prop_assert!(alarms >= t.k());
        prop_assert!(t.k() >= 1 && t.k() <= scores.len());
        // Fewer than k scores lie strictly above tau.
        prop_assert!(scores.iter().filter(|&&s| s > t.tau()).count() < t.k());
    }

    #[test]
    fn serialisation_round_trips_exactly_and_the_digest_is_stable(
        bits in prop::collection::vec(prop::collection::vec(any::<u64>(), 3), 1..4),
        delta_bits in any::<u64>(),
    ) {
        // Arbitrary bit patterns, kept to finite non-negative values.
        let to_value = |b: u64| {
            let x = f64::from_bits(b & 0x7fff_ffff_ffff_ffff);
            if x.is_finite() { x } else { 1.0 }
        };
        let values: Vec<Vec<f64>> = bits.iter().map(|r| r.iter().map(|&b| to_value(b)).collect()).collect();
        let delta = to_value(delta_bits);
        let delta = if delta > 0.0 { delta } else { DELTA_FRAC };
        let e = Envelope::new(EnvelopeParts {
            model_root: Sha256::of(b"m"),
            values: Values::new(values.clone()).unwrap(),
            construction: Construction::Direct,
            corpus: Corpus { sha256: Sha256::of(b"c"), position0: PositionZero::Included },
            delta_frac: delta,
            device: Device::default(),
            creation: Creation { tool: Label::new("prop").unwrap(), code_sha256: None, created_at: None },
        }).unwrap();
        let text = e.to_canonical_json().unwrap();
        let back = Envelope::from_json(&text).unwrap();
        prop_assert_eq!(back.to_canonical_json().unwrap(), text.clone());
        prop_assert_eq!(back.sha256().unwrap(), e.sha256().unwrap());
        prop_assert_eq!(back.delta_frac().to_bits(), delta.to_bits());
        for (r, s) in back.values().blocks().iter().zip(&values) {
            for (a, b) in r.iter().zip(s) {
                prop_assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
}
