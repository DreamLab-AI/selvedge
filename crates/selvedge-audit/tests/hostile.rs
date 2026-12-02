//! Hostile and degenerate input: every case returns a report or an error,
//! never a panic.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use common::{reference_singular_values, Gguf, Rng, GGML_F32, GGML_Q4_K};
use selvedge_audit::{
    adapter_summary, census, delta, AdapterOptions, AlignmentOptions, BlockSelection, Candidates,
    CensusOptions, DeltaDetail, DeltaOptions, Error, Score, SkipReason, MAX_LISTED, MAX_TOP_K,
};

#[test]
fn census_mis_shaped_blocks_are_skipped() {
    let one = |n: usize| vec![1.0f32; n];
    let g = Gguf::new()
        // 1-D up.
        .tensor(
            "blk.0.ffn_up.weight",
            &[4],
            GGML_F32,
            common::f32_bytes(&one(4)),
        )
        .matrix("blk.0.ffn_down.weight", 4, 1, &one(4))
        // Down not the transpose of up.
        .matrix("blk.1.ffn_up.weight", 8, 4, &one(32))
        .matrix("blk.1.ffn_down.weight", 8, 4, &one(32))
        // Gate of another shape.
        .matrix("blk.2.ffn_gate.weight", 4, 8, &one(32))
        .matrix("blk.2.ffn_up.weight", 8, 4, &one(32))
        .matrix("blk.2.ffn_down.weight", 4, 8, &one(32))
        // Undecodable dtype.
        .tensor("blk.3.ffn_up.weight", &[256, 2], GGML_Q4_K, vec![0; 288])
        .matrix("blk.3.ffn_down.weight", 256, 2, &one(512))
        // Only a gate.
        .matrix("blk.4.ffn_gate.weight", 8, 4, &one(32));
    let report = census(&g.open(), &CensusOptions::new()).expect("census");
    assert!(report.blocks.is_empty(), "{report}");
    let labels: Vec<&str> = report.skipped.iter().map(|s| s.label.as_str()).collect();
    assert_eq!(labels, ["blk.0", "blk.1", "blk.2", "blk.3", "blk.4"]);
    assert!(report.skipped[3].reason.contains("cannot decode"));
}

#[test]
fn census_zero_sized_and_non_finite() {
    // A block of zero neurons, and one with NaN and infinity planted.
    let mut rng = Rng::new(1);
    let mut up = rng.normals(16 * 8, 1.0);
    let mut down = rng.normals(8 * 16, 1.0);
    let gate = rng.normals(16 * 8, 1.0);
    up[3 * 8 + 2] = f32::NAN;
    down[5 * 16 + 9] = f32::INFINITY;
    let mut zero_gate = gate.clone();
    zero_gate[4 * 8..5 * 8].fill(0.0);
    let g = Gguf::new()
        .tensor("blk.0.ffn_up.weight", &[8, 0], GGML_F32, Vec::new())
        .tensor("blk.0.ffn_down.weight", &[0, 8], GGML_F32, Vec::new())
        .matrix("blk.1.ffn_gate.weight", 16, 8, &zero_gate)
        .matrix("blk.1.ffn_up.weight", 16, 8, &up)
        .matrix("blk.1.ffn_down.weight", 8, 16, &down)
        .tensor("blk.2.ffn_up.weight", &[0, 4], GGML_F32, Vec::new())
        .tensor("blk.2.ffn_down.weight", &[4, 0], GGML_F32, Vec::new());
    let options = CensusOptions::new()
        .with_top_k(usize::MAX)
        .with_max_listed(usize::MAX);
    let report = census(&g.open(), &options).expect("census");
    assert_eq!((report.top_k, report.max_listed), (MAX_TOP_K, MAX_LISTED));
    assert_eq!(report.blocks.len(), 3, "{report}");
    let empty = &report.blocks[0];
    assert_eq!(empty.neurons, 0);
    assert!(empty
        .scores
        .iter()
        .all(|s| s.distribution.is_none() && s.top.is_empty()));
    let b = &report.blocks[1];
    assert_eq!(b.non_finite_listed, [3, 9]);
    let up_score = b.score(Score::UpNorm).expect("up");
    assert_eq!(up_score.undefined, 1);
    assert_eq!(up_score.top.len(), 15);
    assert!(up_score
        .top
        .iter()
        .all(|r| r.index != 3 && r.value.is_finite()));
    // Neuron 3 (NaN up) and neuron 4 (zero gate) have no cosine.
    assert_eq!(b.score(Score::GateUpCosine).expect("cos").undefined, 2);
    // n_embd = 0: every row is empty and every cosine undefined.
    let flat = &report.blocks[2];
    assert_eq!((flat.neurons, flat.n_embd), (4, 0));
    let json = serde_json::to_string(&report).expect("json");
    assert!(!json.contains("NaN") && !json.contains("inf"));
    let _ = report.to_string();
}

#[test]
fn census_alignment_option_errors_and_clamps() {
    let mut rng = Rng::new(2);
    let g = Gguf::new()
        .matrix("blk.0.ffn_up.weight", 6, 4, &rng.normals(24, 1.0))
        .matrix("blk.0.ffn_down.weight", 4, 6, &rng.normals(24, 1.0))
        .matrix("wide", 5, 3, &rng.normals(15, 1.0))
        .tensor("flat", &[4], GGML_F32, common::f32_bytes(&[1.0; 4]))
        .matrix("emb", 3, 4, &[0.0; 12])
        .tensor("none", &[4, 0], GGML_F32, Vec::new());
    let file = g.open();
    let with = |name: &str| CensusOptions::new().with_alignment(AlignmentOptions::new(name));
    assert!(matches!(
        census(&file, &with("missing")),
        Err(Error::MissingTensor(_))
    ));
    assert!(matches!(
        census(&file, &with("flat")),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        census(&file, &with("wide")),
        Err(Error::Shape { .. })
    ));
    // An all-zero embedding and an empty one: rows are skipped, nothing matches.
    let options = CensusOptions::new().with_alignment(
        AlignmentOptions::new("emb")
            .with_candidates(Candidates::Neurons(vec![u64::MAX, 2, 2, 0]))
            .with_max_candidates(usize::MAX)
            .with_threads(usize::MAX),
    );
    let report = census(&file, &options).expect("census");
    let a = report.blocks[0].alignment.as_ref().expect("alignment");
    assert_eq!(
        (a.ignored_candidates, a.neurons.len(), a.skipped_rows),
        (1, 2, 3)
    );
    assert!(a.neurons.iter().all(|n| n.best_abs_cosine.is_none()));
    let report = census(
        &file,
        &CensusOptions::new().with_alignment(AlignmentOptions::new("none")),
    )
    .expect("census");
    let a = report.blocks[0].alignment.as_ref().expect("alignment");
    assert_eq!(a.vocabulary, 0);
    let _ = BlockSelection::All;
}

#[test]
fn delta_degenerate_inputs() {
    let nan = [f32::NAN, 1.0, f32::INFINITY, 2.0];
    let other = [f32::NAN, 1.5, 3.0, f32::NEG_INFINITY];
    let base = Gguf::new()
        .matrix("w", 2, 2, &nan)
        .tensor("empty", &[0, 3], GGML_F32, Vec::new())
        .open();
    let cand = Gguf::new()
        .matrix("w", 2, 2, &other)
        .tensor("empty", &[0, 3], GGML_F32, Vec::new())
        .open();
    let options = DeltaOptions::new()
        .with_max_listed(usize::MAX)
        .with_top_k(usize::MAX);
    let report = delta(&base, &cand, &options).expect("delta");
    assert_eq!((report.max_listed, report.top_k), (MAX_LISTED, MAX_TOP_K));
    assert_eq!(report.unchanged, 1);
    let DeltaDetail::Matrix(m) = &report.changed[0].detail else {
        panic!("{report}");
    };
    // NaN to NaN with the same bits is unchanged; inf to 3 and 2 to -inf are
    // not finite; 1 to 1.5 is the only finite difference.
    assert_eq!(m.non_finite, 2);
    assert_eq!(m.max_abs, 0.5);
    assert!(m.frobenius.is_finite() && m.base_frobenius.is_finite());
    let json = serde_json::to_string(&report).expect("json");
    assert!(!json.contains("NaN"));
    // A file against itself.
    let same = delta(&base, &base, &DeltaOptions::new()).expect("delta");
    assert!(same.changed.is_empty() && same.mismatched.is_empty());
}

#[test]
fn adapter_degenerate_inputs() {
    let g = Gguf::new()
        .tensor("zero.lora_a", &[7, 0], GGML_F32, Vec::new())
        .tensor("zero.lora_b", &[0, 5], GGML_F32, Vec::new())
        .matrix("big.lora_a", 2000, 1, &vec![1.0; 2000])
        .matrix("big.lora_b", 1, 2000, &vec![1.0; 2000])
        .matrix("mid.lora_a", 300, 2, &vec![0.5; 600])
        .matrix("mid.lora_b", 2, 300, &vec![0.25; 600])
        .tensor("q.lora_a", &[256, 1], GGML_Q4_K, vec![0; 144])
        .matrix("q.lora_b", 1, 1, &[1.0]);
    let report =
        adapter_summary(&g.open(), &AdapterOptions::new().with_top_k(usize::MAX)).expect("summary");
    assert_eq!(report.top_k, MAX_TOP_K);
    let reason = |key: &str| {
        report
            .skipped
            .iter()
            .find(|s| s.target == key)
            .map(|s| s.reason.clone())
    };
    assert_eq!(reason("zero"), Some(SkipReason::ZeroRank));
    assert_eq!(
        reason("big"),
        Some(SkipReason::RankAboveLimit { rank: 2000 })
    );
    assert!(matches!(reason("q"), Some(SkipReason::Undecodable { .. })));
    // Rank 300: summarised, but above the spectral limit.
    let mid = report
        .targets
        .iter()
        .find(|t| t.target == "mid")
        .expect("mid");
    assert_eq!(mid.rank, 300);
    let norms = mid.norms.as_ref().expect("norms");
    assert!(norms.spectrum.is_none());
    assert!(norms
        .spectrum_omitted
        .as_deref()
        .expect("reason")
        .contains("spectral limit"));
    // Every entry of B·A is 300 x 0.5 x 0.25 = 37.5; it is 2 x 2.
    assert!((norms.frobenius - 75.0).abs() < 1e-9);
    let _ = report.to_string();
}

#[test]
fn adapter_spectrum_at_a_moderate_rank() {
    // Rank 24 exercises several Jacobi sweeps; check the energy identity
    // and the largest value against power iteration.
    let mut rng = Rng::new(21);
    let (n_out, n_in, r) = (30, 28, 24);
    let a = rng.normals(r * n_in, 1.0);
    let b = rng.normals(n_out * r, 1.0);
    let file = Gguf::new()
        .matrix("t.lora_a", r, n_in, &a)
        .matrix("t.lora_b", n_out, r, &b)
        .open();
    let report = adapter_summary(&file, &AdapterOptions::new()).expect("summary");
    let norms = report.targets[0].norms.as_ref().expect("norms");
    let s = &norms.spectrum.as_ref().expect("spectrum").singular_values;
    assert_eq!(s.len(), r);
    let energy: f64 = s.iter().map(|x| x * x).sum();
    assert!((energy.sqrt() - norms.frobenius).abs() < 1e-9 * norms.frobenius);
    let a64: Vec<f64> = a.iter().map(|&x| f64::from(x)).collect();
    let b64: Vec<f64> = b.iter().map(|&x| f64::from(x)).collect();
    let update = common::matmul(&b64, &a64, n_out, r, n_in);
    let want = reference_singular_values(&update, n_out, n_in);
    assert!(
        (s[0] - want[0]).abs() < 1e-8 * want[0],
        "{} vs {}",
        s[0],
        want[0]
    );
}

#[test]
fn names_are_escaped_in_text() {
    let base = Gguf::new().matrix("w\u{1b}[31m", 1, 1, &[1.0]).open();
    let cand = Gguf::new().matrix("w\u{1b}[31m", 1, 1, &[2.0]).open();
    let text = delta(&base, &cand, &DeltaOptions::new())
        .expect("delta")
        .to_string();
    assert!(!text.contains('\u{1b}'), "{text:?}");
    assert!(text.contains("\\u{1b}"));
}
