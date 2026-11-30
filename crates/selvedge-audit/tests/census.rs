//! Census with planted controls: ordinary scaled, parallel and copied
//! neurons in one block, and a random norm-matched control block.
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

use common::{Gguf, Rng};
use selvedge_audit::{
    census, AlignmentOptions, BlockSelection, Candidates, CensusOptions, FfnTensors, Score,
};

const N_EMBD: usize = 64;
const N_FF: usize = 256;
const VOCAB: usize = 128;

/// Neurons whose gate row, up row and down column are scaled by 5.
const SCALED: [usize; 3] = [11, 77, 200];
/// Neurons whose up row is set equal to their gate row.
const PARALLEL: [usize; 3] = [30, 120, 240];
/// Neurons whose down column is an embedding row, rescaled to a typical norm.
const COPIED: [(usize, usize); 3] = [(45, 7), (99, 63), (180, 101)];
/// The bound no score of the random control block reaches.
const CONTROL_Z: f64 = 6.0;

struct Block {
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

fn random_block(rng: &mut Rng) -> Block {
    let s = 1.0 / (N_EMBD as f64).sqrt();
    Block {
        gate: rng.normals(N_FF * N_EMBD, s),
        up: rng.normals(N_FF * N_EMBD, s),
        down: rng.normals(N_EMBD * N_FF, s),
    }
}

fn fixture() -> (Gguf, Vec<f32>) {
    let mut rng = Rng::new(0x5eed_0001);
    let embedding = rng.normals(VOCAB * N_EMBD, 1.0);
    let mut planted = random_block(&mut rng);
    for &j in &SCALED {
        for e in 0..N_EMBD {
            planted.gate[j * N_EMBD + e] *= 5.0;
            planted.up[j * N_EMBD + e] *= 5.0;
            planted.down[e * N_FF + j] *= 5.0;
        }
    }
    for &j in &PARALLEL {
        for e in 0..N_EMBD {
            planted.up[j * N_EMBD + e] = planted.gate[j * N_EMBD + e];
        }
    }
    for &(j, token) in &COPIED {
        let row = &embedding[token * N_EMBD..(token + 1) * N_EMBD];
        let norm = row
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        // A typical down-column norm is about 1 (64 values of variance 1/64).
        for (e, &x) in row.iter().enumerate() {
            planted.down[e * N_FF + j] = (f64::from(x) / norm) as f32;
        }
    }
    let control = random_block(&mut rng);
    let mut g = Gguf::new()
        .kv_str("general.architecture", "llama")
        .kv_u32("llama.embedding_length", N_EMBD as u32);
    for (n, b) in [(0, &planted), (1, &control)] {
        g = g
            .matrix(&format!("blk.{n}.ffn_gate.weight"), N_FF, N_EMBD, &b.gate)
            .matrix(&format!("blk.{n}.ffn_up.weight"), N_FF, N_EMBD, &b.up)
            .matrix(&format!("blk.{n}.ffn_down.weight"), N_EMBD, N_FF, &b.down);
    }
    g = g.matrix("output.weight", VOCAB, N_EMBD, &embedding);
    (g, embedding)
}

fn top_set(scores: &selvedge_audit::ScoreSummary, n: usize) -> Vec<u64> {
    let mut v: Vec<u64> = scores.top.iter().take(n).map(|r| r.index).collect();
    v.sort_unstable();
    v
}

fn sorted(v: &[usize]) -> Vec<u64> {
    let mut v: Vec<u64> = v.iter().map(|&x| x as u64).collect();
    v.sort_unstable();
    v
}

#[test]
fn planted_neurons_rank_first_and_the_control_block_stays_below_the_bound() {
    let (g, _) = fixture();
    let file = g.open();
    let report = census(&file, &CensusOptions::new().with_top_k(5)).expect("census");
    assert_eq!(report.embedding_length, Some(N_EMBD as u64));
    assert_eq!(report.blocks.len(), 2, "{report}");
    let planted = &report.blocks[0];
    assert_eq!(
        (planted.neurons, planted.n_embd),
        (N_FF as u64, N_EMBD as u64)
    );
    for score in [Score::GateNorm, Score::UpNorm, Score::DownNorm] {
        let s = planted.score(score).expect("score");
        assert_eq!(top_set(s, 3), sorted(&SCALED), "{score:?}: {report}");
        assert!(s.top[2].z > 10.0, "{score:?}: {:?}", s.top);
    }
    let cosine = planted.score(Score::GateUpCosine).expect("cosine");
    assert_eq!(top_set(cosine, 3), sorted(&PARALLEL), "{report}");
    for r in &cosine.top[..3] {
        // With n_embd = 64 a random cosine has a spread of about 1/8, so a
        // cosine of 1 sits near z = 7: above the control bound, not far above.
        assert!((r.value - 1.0).abs() < 1e-9 && r.z > CONTROL_Z, "{r:?}");
    }

    let control = &report.blocks[1];
    for s in &control.scores {
        for r in &s.top {
            assert!(r.z.abs() < CONTROL_Z, "control {:?}: {r:?}", s.score);
        }
        assert_eq!(s.undefined, 0);
    }
    assert_eq!(control.non_finite_neurons, 0);
}

#[test]
fn alignment_finds_the_copied_columns_and_is_independent_of_threads() {
    let (g, _) = fixture();
    let file = g.open();
    let all: Vec<u64> = (0..N_FF as u64).collect();
    let run = |threads: usize| {
        let options = CensusOptions::new()
            .with_blocks(BlockSelection::Blocks(vec![0, 1]))
            .with_alignment(
                AlignmentOptions::new("output.weight")
                    .with_candidates(Candidates::Neurons(all.clone()))
                    .with_max_candidates(N_FF)
                    .with_threads(threads),
            );
        census(&file, &options).expect("census")
    };
    let one = run(1);
    for threads in [3, 7, 500] {
        let other = run(threads);
        for (a, b) in one.blocks.iter().zip(&other.blocks) {
            let (a, b) = (a.alignment.as_ref().unwrap(), b.alignment.as_ref().unwrap());
            assert_eq!(a.neurons, b.neurons, "threads {threads}");
            assert_eq!(a.multiply_adds, b.multiply_adds);
        }
    }
    let planted = one.blocks[0].alignment.as_ref().expect("alignment");
    assert_eq!(planted.vocabulary, VOCAB as u64);
    assert_eq!(
        planted.multiply_adds,
        selvedge_audit::alignment_cost(N_FF as u64, VOCAB as u64, N_EMBD as u64)
    );
    let mut leaders: Vec<(u64, u64)> = planted.neurons[..3]
        .iter()
        .map(|n| (n.index, n.row.expect("row")))
        .collect();
    leaders.sort_unstable();
    let want: Vec<(u64, u64)> = COPIED.iter().map(|&(j, t)| (j as u64, t as u64)).collect();
    assert_eq!(leaders, want);
    for n in &planted.neurons[..3] {
        assert!(n.best_abs_cosine.expect("cos") > 0.999_999, "{n:?}");
    }
    assert!(planted.neurons[3].best_abs_cosine.expect("cos") < 0.8);

    let control = one.blocks[1].alignment.as_ref().expect("alignment");
    for n in &control.neurons {
        assert!(n.best_abs_cosine.expect("cos") < 0.8, "{n:?}");
    }
}

#[test]
fn leaders_are_the_default_candidates_and_are_capped() {
    let (g, _) = fixture();
    let file = g.open();
    let options = CensusOptions::new()
        .with_top_k(3)
        .with_blocks(BlockSelection::Blocks(vec![0]))
        .with_alignment(AlignmentOptions::new("output.weight").with_max_candidates(4));
    let report = census(&file, &options).expect("census");
    let a = report.blocks[0].alignment.as_ref().expect("alignment");
    // Four scores x three leaders, with the scaled neurons shared by three.
    assert_eq!(a.neurons.len(), 4);
    assert_eq!(a.capped_candidates, 2);
}

#[test]
fn explicit_names_selection_and_plain_mlp() {
    let mut rng = Rng::new(7);
    let up = rng.normals(8 * 4, 1.0);
    let down = rng.normals(4 * 8, 1.0);
    let g = Gguf::new()
        .matrix("mlp.fc1", 8, 4, &up)
        .matrix("mlp.fc2", 4, 8, &down)
        .matrix("blk.3.ffn_up.weight", 8, 4, &up)
        .matrix("blk.3.ffn_down.weight", 4, 8, &down)
        .matrix("blk.5.ffn_up.weight", 8, 4, &up);
    let file = g.open();
    let explicit = CensusOptions::new().with_blocks(BlockSelection::Explicit(vec![
        FfnTensors {
            label: "mlp".to_owned(),
            gate: None,
            up: "mlp.fc1".to_owned(),
            down: "mlp.fc2".to_owned(),
        },
        FfnTensors {
            label: "absent".to_owned(),
            gate: Some("nope".to_owned()),
            up: "mlp.fc1".to_owned(),
            down: "mlp.fc2".to_owned(),
        },
    ]));
    let report = census(&file, &explicit).expect("census");
    assert_eq!(report.blocks.len(), 1);
    let b = &report.blocks[0];
    let kinds: Vec<Score> = b.scores.iter().map(|s| s.score).collect();
    assert_eq!(kinds, [Score::UpNorm, Score::DownNorm]);
    assert_eq!(report.skipped.len(), 1);

    // Default naming: block 3 is complete, block 5 lacks a down projection.
    let all = census(&file, &CensusOptions::new()).expect("census");
    assert_eq!(all.blocks.len(), 1);
    assert_eq!(all.blocks[0].block, Some(3));
    assert_eq!(all.skipped[0].label, "blk.5");
    let last = census(
        &file,
        &CensusOptions::new().with_blocks(BlockSelection::Last),
    )
    .expect("census");
    assert!(last.blocks.is_empty() && last.skipped.len() == 1);
    let picked = census(
        &file,
        &CensusOptions::new().with_blocks(BlockSelection::Blocks(vec![3, 3, 9])),
    )
    .expect("census");
    assert_eq!(picked.blocks.len(), 1);
    assert_eq!(picked.skipped[0].label, "blk.9");
}

#[test]
fn transposed_storage_is_refused_by_the_embedding_length() {
    let mut rng = Rng::new(9);
    // Up stored as n_embd rows of n_ff: the axes the other way round.
    let g = Gguf::new()
        .kv_str("general.architecture", "llama")
        .kv_u32("llama.embedding_length", 4)
        .matrix("blk.0.ffn_up.weight", 4, 8, &rng.normals(32, 1.0))
        .matrix("blk.0.ffn_down.weight", 8, 4, &rng.normals(32, 1.0));
    let report = census(&g.open(), &CensusOptions::new()).expect("census");
    assert!(report.blocks.is_empty());
    assert!(report.skipped[0].reason.contains("transposed"), "{report}");
}

#[test]
fn report_serialises_deterministically() {
    let (g, _) = fixture();
    let file = g.open();
    let a = serde_json::to_string(&census(&file, &CensusOptions::new()).expect("a")).expect("json");
    let b = serde_json::to_string(&census(&file, &CensusOptions::new()).expect("b")).expect("json");
    assert_eq!(a, b);
}
