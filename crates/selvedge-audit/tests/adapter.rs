//! Adapter summary: norms and spectra against the explicitly formed
//! product, alpha handling and llama.cpp's pairing rules.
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

use common::{matmul, reference_singular_values, Gguf, Rng, T_U32};
use selvedge_audit::{
    adapter_summary, AdapterOptions, AdapterTarget, Alpha, Orientation, ScaleRule, SkipReason,
};

fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// Checks a target's norms and spectrum against `update` (`rows × cols`).
fn check(target: &AdapterTarget, update: &[f64], rows: usize, cols: usize) {
    let norms = target.norms.as_ref().expect("norms");
    let frob = update.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(
        close(norms.frobenius, frob),
        "{} vs {frob}",
        norms.frobenius
    );
    assert_eq!(norms.top_rows.len(), rows);
    for r in &norms.top_rows {
        let i = r.index as usize;
        let want = update[i * cols..(i + 1) * cols]
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        assert!(close(r.value, want), "row {i}: {} vs {want}", r.value);
    }
    assert_eq!(norms.top_cols.len(), cols);
    for c in &norms.top_cols {
        let j = c.index as usize;
        let want = (0..rows)
            .map(|i| update[i * cols + j].powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(close(c.value, want), "col {j}: {} vs {want}", c.value);
    }
    let spectrum = norms.spectrum.as_ref().expect("spectrum");
    assert_eq!(spectrum.singular_values.len(), target.rank as usize);
    let want = reference_singular_values(update, rows, cols);
    // Values that are rounding (from f32 storage) may be reported as zero,
    // so the tolerance is relative to the largest singular value.
    let top = want.first().copied().unwrap_or(0.0);
    for (got, want) in spectrum.singular_values.iter().zip(&want) {
        assert!(
            (got - want).abs() <= 1e-6 * top.max(1e-12),
            "σ {got} vs {want}: {:?}",
            spectrum.singular_values
        );
    }
}

#[test]
fn standard_target_matches_the_formed_product() {
    let mut rng = Rng::new(11);
    let (n_out, n_in, r) = (5, 7, 3);
    let a = rng.normals(r * n_in, 1.0);
    let b = rng.normals(n_out * r, 1.0);
    let file = Gguf::new()
        .kv_str("general.type", "adapter")
        .kv_str("adapter.type", "lora")
        .kv_f32("adapter.lora.alpha", 6.0)
        .matrix("blk.0.attn_q.weight.lora_a", r, n_in, &a)
        .matrix("blk.0.attn_q.weight.lora_b", n_out, r, &b)
        .open();
    let report = adapter_summary(&file, &AdapterOptions::new().with_top_k(100)).expect("summary");
    assert_eq!(report.general_type.as_deref(), Some("adapter"));
    assert_eq!(report.alpha, Alpha::Value { alpha: 6.0 });
    let t = &report.targets[0];
    assert_eq!(t.target, "blk.0.attn_q.weight");
    assert_eq!((t.rank, t.update_rows, t.update_cols), (3, 5, 7));
    assert_eq!(
        (t.scale, t.scale_rule),
        (Some(2.0), ScaleRule::AlphaOverRank)
    );
    assert_eq!(t.orientation, Orientation::Standard);
    let update: Vec<f64> = matmul(&to_f64(&b), &to_f64(&a), n_out, r, n_in)
        .into_iter()
        .map(|x| 2.0 * x)
        .collect();
    check(t, &update, n_out, n_in);
    let norm = |v: &[f32]| v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    let ratio = t.norms.as_ref().unwrap().a_to_b_norm_ratio.expect("ratio");
    assert!(close(ratio, norm(&a) / norm(&b)));
    assert!(report
        .to_string()
        .contains("blk.0.attn_q.weight r=3 5x7 scale=2"));
}

#[test]
fn rank_deficient_and_zero_adapters() {
    let mut rng = Rng::new(12);
    let (n_out, n_in, r) = (6, 5, 3);
    let mut a = rng.normals(r * n_in, 1.0);
    for c in 0..n_in {
        a[2 * n_in + c] = a[c] + a[n_in + c];
    }
    let b = rng.normals(n_out * r, 1.0);
    let zero_b = vec![0.0f32; n_out * r];
    let file = Gguf::new()
        .matrix("x.lora_a", r, n_in, &a)
        .matrix("x.lora_b", n_out, r, &b)
        .matrix("z.lora_a", r, n_in, &a)
        .matrix("z.lora_b", n_out, r, &zero_b)
        .open();
    let report = adapter_summary(&file, &AdapterOptions::new().with_top_k(100)).expect("summary");
    assert_eq!(report.alpha, Alpha::Missing);
    let x = &report.targets[0];
    assert_eq!((x.scale, x.scale_rule), (Some(1.0), ScaleRule::One));
    let update = matmul(&to_f64(&b), &to_f64(&a), n_out, r, n_in);
    check(x, &update, n_out, n_in);
    let s = &x
        .norms
        .as_ref()
        .unwrap()
        .spectrum
        .as_ref()
        .unwrap()
        .singular_values;
    assert!(s[2] <= 1e-6 * s[0], "{s:?}");
    let effective = x
        .norms
        .as_ref()
        .unwrap()
        .spectrum
        .as_ref()
        .unwrap()
        .effective_rank;
    assert!(effective.expect("non-zero") < 2.0 + 1e-6);

    let z = &report.targets[1];
    let norms = z.norms.as_ref().expect("norms");
    assert_eq!(norms.frobenius, 0.0);
    let spectrum = norms.spectrum.as_ref().expect("spectrum");
    assert!(spectrum.singular_values.iter().all(|&v| v == 0.0));
    assert!(spectrum.stable_rank.is_none() && spectrum.effective_rank.is_none());
    assert!(norms.a_to_b_norm_ratio.is_none());
    assert!(norms.top_rows_share.is_none());
}

#[test]
fn token_embedding_target_is_a_times_b_transposed() {
    let mut rng = Rng::new(13);
    let (vocab, n_embd, r) = (6, 4, 2);
    let a = rng.normals(vocab * r, 1.0);
    let b = rng.normals(n_embd * r, 1.0);
    let file = Gguf::new()
        .kv_f32("adapter.lora.alpha", 0.0)
        .matrix("token_embd.weight.lora_a", vocab, r, &a)
        .matrix("token_embd.weight.lora_b", n_embd, r, &b)
        .open();
    let report = adapter_summary(&file, &AdapterOptions::new().with_top_k(100)).expect("summary");
    let t = &report.targets[0];
    assert_eq!(t.orientation, Orientation::TokenEmbedding);
    assert_eq!((t.rank, t.update_rows, t.update_cols), (2, 6, 4));
    assert_eq!((t.scale, t.scale_rule), (Some(1.0), ScaleRule::One));
    let (a64, b64) = (to_f64(&a), to_f64(&b));
    let mut update = vec![0.0; vocab * n_embd];
    for v in 0..vocab {
        for e in 0..n_embd {
            update[v * n_embd + e] = (0..r).map(|k| a64[v * r + k] * b64[e * r + k]).sum();
        }
    }
    check(t, &update, vocab, n_embd);
}

#[test]
fn alpha_that_is_not_finite_or_not_f32() {
    let a = [1.0f32, 2.0];
    let b = [3.0f32];
    let base = || {
        Gguf::new()
            .matrix("t.lora_a", 1, 2, &a)
            .matrix("t.lora_b", 1, 1, &b)
    };
    let nan = adapter_summary(
        &base().kv_f32("adapter.lora.alpha", f32::NAN).open(),
        &AdapterOptions::new(),
    )
    .expect("summary");
    assert_eq!(nan.alpha, Alpha::NotFinite);
    let t = &nan.targets[0];
    assert_eq!((t.scale, t.scale_rule), (None, ScaleRule::Undefined));
    let norms = t.norms.as_ref().expect("norms");
    assert!(!norms.scaled);
    assert!(close(norms.frobenius, (9.0f64 + 36.0).sqrt()));
    assert!(serde_json::to_string(&nan)
        .expect("json")
        .contains("not_finite"));

    let wrong = adapter_summary(
        &base().kv_u32("adapter.lora.alpha", 16).open(),
        &AdapterOptions::new(),
    )
    .expect("summary");
    assert!(
        matches!(&wrong.alpha, Alpha::WrongType { kind } if kind.contains("u32") || kind.contains("U32") || kind.contains("uint32")),
        "{:?}",
        wrong.alpha
    );
    let _ = T_U32;
}

#[test]
fn pairing_follows_the_loader() {
    let one = [1.0f32];
    let file = Gguf::new()
        .matrix("only_a.lora_a", 1, 1, &one)
        .matrix("only_b.lora_b", 1, 1, &one)
        .matrix("mis.lora_a", 2, 3, &[1.0; 6])
        .matrix("mis.lora_b", 4, 5, &[1.0; 20])
        .tensor(
            "vec.lora_a",
            &[3],
            common::GGML_F32,
            common::f32_bytes(&[1.0; 3]),
        )
        .matrix("vec.lora_b", 3, 1, &[1.0; 3])
        .matrix("blk.0.attn_norm.weight", 1, 1, &one)
        .matrix("blk.0.extra.bias", 1, 1, &one)
        .matrix("x.lora_a.y.lora_a", 1, 1, &one)
        .matrix("x.y.lora_b", 1, 1, &one)
        .matrix("s.lora_a.lora_a", 1, 1, &one)
        .matrix("s.lora_a", 1, 1, &one)
        .matrix("s.lora_b", 1, 1, &one)
        .matrix("nan.lora_a", 1, 2, &[f32::NAN, 1.0])
        .matrix("nan.lora_b", 1, 1, &one)
        .open();
    let report = adapter_summary(&file, &AdapterOptions::new()).expect("summary");
    let reason = |key: &str| {
        report
            .skipped
            .iter()
            .find(|s| s.target == key)
            .map(|s| s.reason.clone())
    };
    assert_eq!(reason("only_a"), Some(SkipReason::MissingB));
    assert_eq!(reason("only_b"), Some(SkipReason::MissingA));
    assert_eq!(reason("mis"), Some(SkipReason::RankMismatch { a: 2, b: 5 }));
    assert_eq!(
        reason("vec"),
        Some(SkipReason::NotMatrix {
            tensor: "vec.lora_a".to_owned()
        })
    );
    assert_eq!(report.ignored, ["blk.0.attn_norm.weight"]);
    assert_eq!(report.refused_by_loader, ["blk.0.extra.bias"]);
    // replace_all: "x.lora_a.y.lora_a" pairs with "x.y.lora_b".
    assert_eq!(
        report.key_rule_differs,
        ["x.lora_a.y.lora_a", "s.lora_a.lora_a"]
    );
    assert!(report.targets.iter().any(|t| t.target == "x.y"));
    // Both "s.lora_a.lora_a" and "s.lora_a" map to "s"; the later wins.
    assert_eq!(report.shadowed, ["s.lora_a.lora_a"]);
    let s = report.targets.iter().find(|t| t.target == "s").expect("s");
    assert_eq!(s.a_tensor, "s.lora_a");
    let nan = report
        .targets
        .iter()
        .find(|t| t.target == "nan")
        .expect("nan");
    assert_eq!(nan.non_finite_values, 1);
    assert!(nan.norms.is_none());
    // Targets are in byte order of the key.
    let keys: Vec<&str> = report.targets.iter().map(|t| t.target.as_str()).collect();
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    assert_eq!(keys, sorted);
}
