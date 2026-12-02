//! Delta scan: rank bounds of random row and column edits, Q8_0 byte-level
//! rows, layouts that differ, and exact spectra of small differences.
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

use common::{q8_block, reference_singular_values, Gguf, Rng, GGML_F32, GGML_Q4_K, GGML_Q8_0};
use selvedge_audit::{delta, DeltaDetail, DeltaOptions, MatrixDelta};

const ROWS: usize = 32;
const COLS: usize = 48;

fn matrix_detail(report: &selvedge_audit::DeltaReport, name: &str) -> MatrixDelta {
    let t = report
        .changed
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("{name} not changed: {report}"));
    match &t.detail {
        DeltaDetail::Matrix(m) => (**m).clone(),
        other => panic!("{name}: {other:?}"),
    }
}

fn pick(rng: &mut Rng, n: usize, k: usize) -> Vec<usize> {
    let mut chosen = Vec::new();
    while chosen.len() < k {
        let i = rng.below(n);
        if !chosen.contains(&i) {
            chosen.push(i);
        }
    }
    chosen.sort_unstable();
    chosen
}

#[test]
fn random_row_and_column_edits_recover_k() {
    let mut rng = Rng::new(42);
    for k in [1, 2, 3, 5] {
        let base = rng.normals(ROWS * COLS, 1.0);
        // Row edit: k rows each get a random addition.
        let rows = pick(&mut rng, ROWS, k);
        let mut by_rows = base.clone();
        for &r in &rows {
            for c in 0..COLS {
                by_rows[r * COLS + c] += rng.normal() as f32;
            }
        }
        // Column edit: k columns each get a random addition in every row.
        let cols = pick(&mut rng, COLS, k);
        let mut by_cols = base.clone();
        for r in 0..ROWS {
            for &c in &cols {
                by_cols[r * COLS + c] += rng.normal() as f32;
            }
        }
        let file = |v: &[f32]| Gguf::new().matrix("w", ROWS, COLS, v).open();
        let base_file = file(&base);
        let options = DeltaOptions::new().with_max_listed(1000).with_top_k(k);

        let report = delta(&base_file, &file(&by_rows), &options).expect("delta");
        let m = matrix_detail(&report, "w");
        assert_eq!(
            m.changed_rows_listed,
            rows.iter().map(|&r| r as u64).collect::<Vec<_>>()
        );
        assert_eq!((m.changed_cols, m.rank_bound), (COLS as u64, k as u64));
        let mut top: Vec<u64> = m.top_rows.iter().map(|r| r.index).collect();
        top.sort_unstable();
        assert_eq!(top, m.changed_rows_listed);
        assert!((m.top_rows_share.expect("share") - 1.0).abs() < 1e-12);
        // Norms against a direct computation.
        let (mut frob, mut max, mut base_sq) = (0.0f64, 0.0f64, 0.0f64);
        for (a, b) in base.iter().zip(&by_rows) {
            let d = f64::from(*b) - f64::from(*a);
            frob += d * d;
            max = max.max(d.abs());
            base_sq += f64::from(*a).powi(2);
        }
        assert!((m.frobenius - frob.sqrt()).abs() < 1e-9);
        assert_eq!(m.max_abs, max);
        assert!((m.relative.expect("relative") - frob.sqrt() / base_sq.sqrt()).abs() < 1e-12);
        let spectrum = m.spectrum.expect("spectrum");
        assert_eq!(spectrum.singular_values.len(), k);

        let report = delta(&base_file, &file(&by_cols), &options).expect("delta");
        let m = matrix_detail(&report, "w");
        assert_eq!(m.changed_rows, ROWS as u64);
        assert_eq!(
            m.changed_cols_listed,
            cols.iter().map(|&c| c as u64).collect::<Vec<_>>()
        );
        assert_eq!(m.rank_bound, k as u64);
        let mut top: Vec<u64> = m.top_cols.iter().map(|r| r.index).collect();
        top.sort_unstable();
        assert_eq!(top, m.changed_cols_listed);
    }
}

#[test]
fn spectrum_of_a_small_difference_matches_a_reference() {
    let mut rng = Rng::new(3);
    let base = rng.normals(ROWS * COLS, 1.0);
    // A rank-2 edit u1 v1ᵀ + u2 v2ᵀ on rows 4..9.
    let mut cand = base.clone();
    let (u1, v1, u2, v2) = (
        rng.normals(5, 1.0),
        rng.normals(COLS, 1.0),
        rng.normals(5, 1.0),
        rng.normals(COLS, 1.0),
    );
    let mut diff = vec![0.0f64; 5 * COLS];
    for i in 0..5 {
        for c in 0..COLS {
            let before = cand[(4 + i) * COLS + c];
            let after = before + u1[i] * v1[c] + u2[i] * v2[c];
            cand[(4 + i) * COLS + c] = after;
            diff[i * COLS + c] = f64::from(after) - f64::from(before);
        }
    }
    let base_file = Gguf::new().matrix("w", ROWS, COLS, &base).open();
    let cand_file = Gguf::new().matrix("w", ROWS, COLS, &cand).open();
    let m = matrix_detail(
        &delta(&base_file, &cand_file, &DeltaOptions::new()).expect("d"),
        "w",
    );
    assert_eq!(m.rank_bound, 5);
    let spectrum = m.spectrum.expect("spectrum");
    let want = reference_singular_values(&diff, 5, COLS);
    for (got, want) in spectrum.singular_values.iter().zip(&want) {
        assert!((got - want).abs() < 1e-6 * want.max(1.0), "{got} vs {want}");
    }
    // Rank 2 (up to f32 rounding of the stored values).
    let s = &spectrum.singular_values;
    assert!(s[2] < 1e-5 * s[0], "{s:?}");
    let energy: f64 = s.iter().map(|x| x * x).sum();
    assert!((energy.sqrt() - m.frobenius).abs() < 1e-9 * m.frobenius);
    assert!((spectrum.stable_rank.expect("sr") - energy / (s[0] * s[0])).abs() < 1e-12);
}

#[test]
fn spectrum_is_omitted_above_the_caps() {
    let rows = 300;
    let cols = 260;
    let mut rng = Rng::new(5);
    let base = rng.normals(rows * cols, 1.0);
    let cand: Vec<f32> = base.iter().map(|v| v + 1.0).collect();
    let b = Gguf::new().matrix("w", rows, cols, &base).open();
    let c = Gguf::new().matrix("w", rows, cols, &cand).open();
    let m = matrix_detail(&delta(&b, &c, &DeltaOptions::new()).expect("d"), "w");
    assert_eq!(m.rank_bound, 260);
    assert!(m.spectrum.is_none());
    assert!(m.spectrum_omitted.expect("reason").contains("rank bound"));
}

#[test]
fn q8_0_rows_are_judged_on_bytes_and_columns_on_values() {
    // Four rows of 64 values: two Q8_0 blocks per row, scale 1.0 (0x3c00).
    let quants: [i8; 32] = std::array::from_fn(|i| i as i8 - 16 + i8::from(i >= 16));
    let mut data = Vec::new();
    for _ in 0..4 {
        data.extend(q8_block(0x3c00, &quants));
        data.extend(q8_block(0x3c00, &quants));
    }
    let mut edited = data.clone();
    // Row 2, block 1: change the scale to 0.5 (0x3800): all 32 values move.
    let block = (2 * 2 + 1) * 34;
    edited[block..block + 2].copy_from_slice(&0x3800u16.to_le_bytes());
    // Row 0, block 0: change one quant (element 3).
    edited[2 + 3] = edited[2 + 3].wrapping_add(1);
    let file = |d: Vec<u8>| Gguf::new().tensor("q", &[64, 4], GGML_Q8_0, d).open();
    let report = delta(
        &file(data),
        &file(edited),
        &DeltaOptions::new().with_max_listed(100),
    )
    .expect("delta");
    let m = matrix_detail(&report, "q");
    assert_eq!(m.changed_rows_listed, [0, 2]);
    let mut want: Vec<u64> = vec![3];
    want.extend(32..64);
    assert_eq!(m.changed_cols_listed, want);
    assert_eq!(m.rank_bound, 2);
    assert_eq!(m.max_abs, 8.0); // 16 x (1.0 - 0.5)
}

#[test]
fn layouts_bytes_and_undecodable_rows() {
    let q4 = vec![7u8; 144 * 3];
    let mut q4_edit = q4.clone();
    q4_edit[144 + 5] = 9;
    let base = Gguf::new()
        .tensor(
            "vec",
            &[4],
            GGML_F32,
            common::f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
        )
        .matrix("same", 2, 2, &[1.0, 2.0, 3.0, 4.0])
        .matrix("reshaped", 2, 2, &[1.0, 2.0, 3.0, 4.0])
        .tensor("k", &[256, 3], GGML_Q4_K, q4)
        .matrix("gone", 1, 1, &[0.0]);
    let cand = Gguf::new()
        .tensor(
            "vec",
            &[4],
            GGML_F32,
            common::f32_bytes(&[1.0, 2.5, 3.0, 4.0]),
        )
        .matrix("same", 2, 2, &[1.0, 2.0, 3.0, 4.0])
        .matrix("reshaped", 1, 4, &[1.0, 2.0, 3.0, 4.0])
        .tensor("k", &[256, 3], GGML_Q4_K, q4_edit)
        .matrix("new", 1, 1, &[0.0]);
    let report = delta(&base.open(), &cand.open(), &DeltaOptions::new()).expect("delta");
    assert_eq!((report.compared, report.unchanged), (3, 1));
    assert_eq!(report.only_in_base, ["gone"]);
    assert_eq!(report.only_in_candidate, ["new"]);
    assert_eq!(report.mismatched[0].name, "reshaped");
    match &report.changed[0].detail {
        DeltaDetail::Bytes {
            differing_bytes,
            total_bytes,
        } => assert_eq!((*differing_bytes, *total_bytes), (1, 16)),
        other => panic!("{other:?}"),
    }
    match &report.changed[1].detail {
        DeltaDetail::RowBytes(r) => {
            assert_eq!(r.changed_rows_listed, [1]);
            assert_eq!(r.differing_bytes, 1);
        }
        other => panic!("{other:?}"),
    }
    let text = report.to_string();
    assert!(text.contains("only in base: gone"), "{text}");
}
