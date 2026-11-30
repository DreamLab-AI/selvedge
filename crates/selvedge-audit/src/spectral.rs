//! Singular-value statistics of a low-rank matrix, from small symmetric
//! eigenproblems solved with the cyclic Jacobi method.
//!
//! These are descriptive statistics of the shape of a change: how many
//! directions carry its energy and how evenly. They are not a test for
//! anything, and no threshold on them is implied.

use serde::{Deserialize, Serialize};

use crate::delta::filled;
use crate::stats::to_u64;
use crate::Result;

/// Largest dimension of the symmetric eigenproblem solved for a spectrum.
/// Jacobi costs about `4n³` multiply-adds per sweep and converges in about
/// ten sweeps, so a spectrum at this size takes on the order of a second.
pub const MAX_SPECTRAL_DIM: u64 = 256;

/// Most sweeps of the Jacobi method; it converges quadratically and real
/// inputs need fewer than 15.
const MAX_SWEEPS: usize = 64;

/// Relative size below which an eigenvalue of a positive semi-definite
/// matrix is treated as rounding and set to zero: `n · 2⁻⁵²` of the largest.
const RELATIVE_FLOOR: f64 = f64::EPSILON;

/// Singular-value statistics of a matrix.
///
/// With the non-zero singular values `σ₁ ≥ σ₂ ≥ … ≥ 0`:
///
/// - `stable_rank = Σσᵢ² / σ₁²` (the squared Frobenius norm over the
///   squared spectral norm);
/// - `entropy = −Σ pᵢ ln pᵢ` with `pᵢ = σᵢ / Σσⱼ`, in nats;
/// - `effective_rank = exp(entropy)` (Roy and Vetterli, 2007);
/// - `top_energy_share = σ₁² / Σσᵢ²`.
///
/// Each is `None` for a zero matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Spectrum {
    /// The singular values, largest first; as many as the dimension of the
    /// eigenproblem (the adapter rank, or the smaller side of a delta's
    /// changed submatrix), including zeros.
    pub singular_values: Vec<f64>,
    /// `Σσᵢ² / σ₁²`.
    pub stable_rank: Option<f64>,
    /// Entropy of the normalised singular values, in nats.
    pub entropy: Option<f64>,
    /// `exp(entropy)`.
    pub effective_rank: Option<f64>,
    /// `σ₁² / Σσᵢ²`.
    pub top_energy_share: Option<f64>,
}

impl Spectrum {
    /// Statistics of singular values given in any order (negative or
    /// non-finite inputs are treated as zero).
    pub(crate) fn from_singular_values(mut values: Vec<f64>) -> Self {
        for v in &mut values {
            if !(v.is_finite() && *v > 0.0) {
                *v = 0.0;
            }
        }
        values.sort_by(|a, b| b.total_cmp(a));
        let top = values.first().copied().unwrap_or(0.0);
        let energy: f64 = values.iter().map(|s| s * s).sum();
        let total: f64 = values.iter().sum();
        let (stable_rank, entropy, effective_rank, top_energy_share) =
            if top > 0.0 && energy > 0.0 && total > 0.0 {
                let entropy: f64 = values
                    .iter()
                    .filter(|&&s| s > 0.0)
                    .map(|s| {
                        let p = s / total;
                        -p * p.ln()
                    })
                    .sum();
                let entropy = entropy.max(0.0);
                (
                    Some(energy / (top * top)),
                    Some(entropy),
                    Some(entropy.exp()),
                    Some((top * top / energy).min(1.0)),
                )
            } else {
                (None, None, None, None)
            };
        Self {
            singular_values: values,
            stable_rank,
            entropy,
            effective_rank,
            top_energy_share,
        }
    }
}

/// Eigenvalues (and, if asked, eigenvectors as the columns of a row-major
/// `n × n` matrix) of the symmetric row-major `n × n` matrix `a`, by the
/// cyclic Jacobi method. Returns `None` if `a.len() != n²`.
pub(crate) fn jacobi(
    a: Vec<f64>,
    n: usize,
    want_vectors: bool,
) -> Option<(Vec<f64>, Option<Vec<f64>>)> {
    jacobi_counted(a, n, want_vectors).map(|(values, vectors, _)| (values, vectors))
}

/// [`jacobi`], also returning the number of sweeps that rotated anything.
///
/// A sweep stops rotating an off-diagonal entry once it is negligible next
/// to its two diagonal entries (`|a_pq| ≤ ε · sqrt(|a_pp · a_qq|)`, or
/// below `ε` of the matrix norm); it is then set to zero. The method ends
/// after the first sweep that rotates nothing.
#[expect(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "a dense numeric kernel: every index is i * n + j with i, j < n, \
              and n * n == a.len() is checked on entry, so none can overflow \
              or fall out of bounds"
)]
pub(crate) fn jacobi_counted(
    mut a: Vec<f64>,
    n: usize,
    want_vectors: bool,
) -> Option<(Vec<f64>, Option<Vec<f64>>, usize)> {
    if n.checked_mul(n) != Some(a.len()) {
        return None;
    }
    let mut v = want_vectors.then(|| {
        let mut v = vec![0.0f64; a.len()];
        for i in 0..n {
            v[i * n + i] = 1.0;
        }
        v
    });
    let scale = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !scale.is_finite() {
        let values = (0..n).map(|i| a[i * n + i]).collect();
        return Some((values, v, 0));
    }
    let mut sweeps = 0usize;
    for _ in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                let (app, aqq) = (a[p * n + p], a[q * n + q]);
                if apq.abs() <= f64::EPSILON * (app * aqq).abs().sqrt()
                    || apq.abs() <= f64::EPSILON * f64::EPSILON * scale
                {
                    a[p * n + q] = 0.0;
                    a[q * n + p] = 0.0;
                    continue;
                }
                rotated = true;
                let theta = (aqq - app) / (2.0 * apq);
                let t = if theta.abs() > 1e150 {
                    0.5 / theta
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                // A' = Pᵀ A P with P_pp = P_qq = c, P_pq = s, P_qp = -s.
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                if let Some(v) = v.as_mut() {
                    for k in 0..n {
                        let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                        v[k * n + p] = c * vkp - s * vkq;
                        v[k * n + q] = s * vkp + c * vkq;
                    }
                }
            }
        }
        if !rotated {
            break;
        }
        sweeps += 1;
    }
    let values = (0..n).map(|i| a[i * n + i]).collect();
    Some((values, v, sweeps))
}

/// Sets eigenvalues of a positive semi-definite matrix that are negative or
/// below `n · ε` of the largest to zero: they are rounding.
fn floor_psd(values: &mut [f64]) {
    let largest = values.iter().copied().fold(0.0f64, f64::max);
    let floor = largest * RELATIVE_FLOOR * crate::stats::to_f64(to_u64(values.len()));
    for v in values {
        if !(v.is_finite() && *v > floor) {
            *v = 0.0;
        }
    }
}

/// Singular values of `L · Rᵀ` from the Gram matrices `G_L = LᵀL` and
/// `G_R = RᵀR` (row-major, `r × r`).
///
/// The squared singular values are the eigenvalues of `G_L G_R`, which
/// equal those of the symmetric positive semi-definite matrix
/// `Λ^{1/2} Uᵀ G_R U Λ^{1/2}`, where `G_L = U Λ Uᵀ`. Both eigenproblems are
/// symmetric, so Jacobi applies to each.
#[expect(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "dense r × r products: every index is i * r + j with i, j < r, \
              and both inputs are checked to hold r * r values on entry"
)]
pub(crate) fn singular_values_from_grams(
    g_left: &[f64],
    g_right: &[f64],
    r: usize,
) -> Result<Option<Vec<f64>>> {
    let Some(len) = r.checked_mul(r) else {
        return Ok(None);
    };
    if g_left.len() != len || g_right.len() != len {
        return Ok(None);
    }
    let Some((mut lambda, Some(u))) = jacobi(g_left.to_vec(), r, true) else {
        return Ok(None);
    };
    floor_psd(&mut lambda);
    let root: Vec<f64> = lambda.iter().map(|l| l.sqrt()).collect();
    // W = G_R U, then C = Λ^{1/2} Uᵀ W Λ^{1/2}.
    let mut w = filled(to_u64(len), 0.0f64)?;
    for i in 0..r {
        for k in 0..r {
            let g = g_right[i * r + k];
            if g == 0.0 {
                continue;
            }
            for j in 0..r {
                w[i * r + j] += g * u[k * r + j];
            }
        }
    }
    let mut c = filled(to_u64(len), 0.0f64)?;
    for i in 0..r {
        for j in i..r {
            let mut sum = 0.0f64;
            for k in 0..r {
                sum += u[k * r + i] * w[k * r + j];
            }
            let value = root[i] * sum * root[j];
            c[i * r + j] = value;
            c[j * r + i] = value;
        }
    }
    let Some((mut mu, _)) = jacobi(c, r, false) else {
        return Ok(None);
    };
    floor_psd(&mut mu);
    Ok(Some(mu.into_iter().map(f64::sqrt).collect()))
}

/// Singular values of a dense row-major `rows × cols` matrix, through the
/// Gram matrix of its smaller side.
#[expect(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "dense products over a matrix whose length rows * cols is \
              checked on entry; every index is below it"
)]
pub(crate) fn singular_values_dense(
    m: &[f64],
    rows: usize,
    cols: usize,
) -> Result<Option<Vec<f64>>> {
    if rows.checked_mul(cols) != Some(m.len()) {
        return Ok(None);
    }
    let n = rows.min(cols);
    let Some(len) = n.checked_mul(n) else {
        return Ok(None);
    };
    let mut g = filled(to_u64(len), 0.0f64)?;
    if rows <= cols {
        for i in 0..rows {
            for j in i..rows {
                let sum: f64 = m[i * cols..(i + 1) * cols]
                    .iter()
                    .zip(&m[j * cols..(j + 1) * cols])
                    .map(|(x, y)| x * y)
                    .sum();
                g[i * n + j] = sum;
                g[j * n + i] = sum;
            }
        }
    } else {
        for row in m.chunks_exact(cols) {
            for i in 0..cols {
                let x = row[i];
                if x == 0.0 {
                    continue;
                }
                for j in i..cols {
                    g[i * n + j] += x * row[j];
                }
            }
        }
        for i in 0..n {
            for j in 0..i {
                g[i * n + j] = g[j * n + i];
            }
        }
    }
    let Some((mut values, _)) = jacobi(g, n, false) else {
        return Ok(None);
    };
    floor_psd(&mut values);
    Ok(Some(values.into_iter().map(f64::sqrt).collect()))
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    reason = "test assertions over small fixed matrices"
)]
mod tests {
    use super::*;

    fn sorted(mut v: Vec<f64>) -> Vec<f64> {
        v.sort_by(|a, b| b.total_cmp(a));
        v
    }

    #[test]
    fn jacobi_diagonalises_a_known_matrix() {
        // Eigenvalues of [[2,1,0],[1,2,0],[0,0,5]] are 5, 3, 1.
        let a = vec![2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 5.0];
        let (values, vectors) = jacobi(a.clone(), 3, true).expect("square");
        let values_sorted = sorted(values.clone());
        for (got, want) in values_sorted.iter().zip([5.0, 3.0, 1.0]) {
            assert!((got - want).abs() < 1e-12, "{values_sorted:?}");
        }
        // A V = V Λ.
        let v = vectors.expect("vectors");
        for col in 0..3 {
            for row in 0..3 {
                let av: f64 = (0..3).map(|k| a[row * 3 + k] * v[k * 3 + col]).sum();
                assert!((av - values[col] * v[row * 3 + col]).abs() < 1e-12);
            }
        }
        assert!(jacobi(vec![1.0; 5], 2, false).is_none());
        assert_eq!(jacobi(Vec::new(), 0, false).expect("empty").0.len(), 0);
    }

    #[test]
    fn jacobi_converges_in_few_sweeps_at_the_limit() {
        // A 256 x 256 Gram matrix of a random 256 x 300 matrix.
        let n = usize::try_from(MAX_SPECTRAL_DIM).expect("small");
        let m = 300;
        let mut state = 0x1234_5678_9abc_def0u64;
        let x: Vec<f64> = (0..n * m)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        let mut g = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                g[i * n + j] = (0..m).map(|k| x[i * m + k] * x[j * m + k]).sum();
            }
        }
        let trace: f64 = (0..n).map(|i| g[i * n + i]).sum();
        let (values, _, sweeps) = jacobi_counted(g, n, false).expect("square");
        assert!(sweeps <= 15, "{sweeps} sweeps");
        let sum: f64 = values.iter().sum();
        assert!((sum - trace).abs() < 1e-9 * trace);
    }

    #[test]
    fn spectrum_statistics() {
        let s = Spectrum::from_singular_values(vec![1.0, 3.0, 0.0]);
        assert_eq!(s.singular_values, [3.0, 1.0, 0.0]);
        assert!((s.stable_rank.expect("non-zero") - 10.0 / 9.0).abs() < 1e-12);
        assert!((s.top_energy_share.expect("non-zero") - 0.9).abs() < 1e-12);
        let h = -(0.75f64 * 0.75f64.ln() + 0.25 * 0.25f64.ln());
        assert!((s.entropy.expect("non-zero") - h).abs() < 1e-12);
        let zero = Spectrum::from_singular_values(vec![0.0, f64::NAN]);
        assert!(zero.stable_rank.is_none() && zero.effective_rank.is_none());
        let flat = Spectrum::from_singular_values(vec![2.0; 4]);
        assert!((flat.effective_rank.expect("non-zero") - 4.0).abs() < 1e-12);
    }

    #[test]
    fn dense_singular_values_match_a_diagonal() {
        // 2 x 3 with singular values 4 and 2.
        let m = vec![4.0, 0.0, 0.0, 0.0, 0.0, 2.0];
        let got = sorted(
            singular_values_dense(&m, 2, 3)
                .expect("alloc")
                .expect("shape"),
        );
        assert!((got[0] - 4.0).abs() < 1e-12 && (got[1] - 2.0).abs() < 1e-12);
        let t = vec![4.0, 0.0, 0.0, 0.0, 0.0, 2.0];
        let got = sorted(
            singular_values_dense(&t, 3, 2)
                .expect("alloc")
                .expect("shape"),
        );
        assert!((got[0] - 4.0).abs() < 1e-12 && (got[1] - 2.0).abs() < 1e-12);
    }
}
