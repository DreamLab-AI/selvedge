//! Shared statistics: distributions, robust z-scores, rankings and small
//! numeric helpers that keep the arithmetic lints satisfied.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

/// Ratio of the standard deviation to the median absolute deviation for a
/// normal distribution: `1 / Φ⁻¹(3/4)`.
pub(crate) const MAD_TO_SIGMA: f64 = 1.482_602_218_505_602;
/// Ratio of the standard deviation to the mean absolute deviation for a
/// normal distribution: `sqrt(π / 2)`.
pub(crate) const MEAN_AD_TO_SIGMA: f64 = 1.253_314_137_315_500_3;

/// Summary of the finite values of one statistic across a set of items.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Distribution {
    /// Number of finite values summarised.
    pub count: u64,
    /// Smallest value.
    pub min: f64,
    /// Largest value.
    pub max: f64,
    /// Arithmetic mean.
    pub mean: f64,
    /// Median (the mean of the two middle values for an even count).
    pub median: f64,
    /// Median absolute deviation from the median, unscaled.
    pub mad: f64,
}

/// The scale a robust z-score divides by.
///
/// A robust z-score is `(x - median) / scale`. The scale is chosen in this
/// order, following the modified z-score convention of Iglewicz and Hoaglin:
///
/// 1. `1.4826 × MAD` when the median absolute deviation is positive;
/// 2. otherwise `1.2533 × mean absolute deviation` when that is positive
///    (more than half the values equal the median, so the MAD is zero but
///    the values are not all equal);
/// 3. otherwise every value equals the median and every z-score is `0`.
///
/// Both factors make the scale equal the standard deviation for normally
/// distributed values.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "value")]
#[non_exhaustive]
pub enum ZScale {
    /// `1.4826 × MAD`, the value given.
    Mad(f64),
    /// `1.2533 × mean absolute deviation`, the value given, because the
    /// MAD was zero.
    MeanAbsoluteDeviation(f64),
    /// All finite values are equal; every z-score is zero.
    Degenerate,
}

impl ZScale {
    /// The z-score of `x` against `median` on this scale.
    #[must_use]
    pub fn z(self, x: f64, median: f64) -> f64 {
        match self {
            Self::Mad(s) | Self::MeanAbsoluteDeviation(s) => (x - median) / s,
            Self::Degenerate => 0.0,
        }
    }
}

/// Converts a count to `f64`. Counts in this crate are bounded by file
/// sizes, far below 2^53, so the conversion is exact in practice.
#[expect(
    clippy::as_conversions,
    reason = "u64 to f64 has no lossless From; counts here stay below 2^53"
)]
pub(crate) fn to_f64(n: u64) -> f64 {
    n as f64
}

/// `usize` to `u64`, lossless on every supported target.
pub(crate) fn to_u64(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// Median of a slice sorted ascending; `None` when empty.
fn median_sorted(sorted: &[f64]) -> Option<f64> {
    let n = sorted.len();
    let mid = n.checked_div(2)?;
    let upper = *sorted.get(mid)?;
    if n.checked_rem(2) == Some(1) {
        Some(upper)
    } else {
        let lower = *sorted.get(mid.checked_sub(1)?)?;
        Some(lower + (upper - lower) / 2.0)
    }
}

/// The distribution and robust scale of the finite values in `values`.
///
/// Returns `None` when no value is finite.
pub(crate) fn describe(values: &[f64]) -> Option<(Distribution, ZScale)> {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return None;
    }
    finite.sort_by(f64::total_cmp);
    let count = to_u64(finite.len());
    let min = *finite.first()?;
    let max = *finite.last()?;
    let sum: f64 = finite.iter().sum();
    let mean = sum / to_f64(count);
    let median = median_sorted(&finite)?;
    let mut deviations: Vec<f64> = finite.iter().map(|v| (v - median).abs()).collect();
    let mean_ad = deviations.iter().sum::<f64>() / to_f64(count);
    deviations.sort_by(f64::total_cmp);
    let mad = median_sorted(&deviations)?;
    let scale = if mad > 0.0 && (MAD_TO_SIGMA * mad).is_finite() {
        ZScale::Mad(MAD_TO_SIGMA * mad)
    } else if mean_ad > 0.0 && (MEAN_AD_TO_SIGMA * mean_ad).is_finite() {
        ZScale::MeanAbsoluteDeviation(MEAN_AD_TO_SIGMA * mean_ad)
    } else {
        ZScale::Degenerate
    };
    Some((
        Distribution {
            count,
            min,
            max,
            mean,
            median,
            mad,
        },
        scale,
    ))
}

/// One item and its value, as listed in a ranking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Ranked {
    /// Row, column or neuron index, from 0.
    pub index: u64,
    /// The value ranked on.
    pub value: f64,
}

/// Orders by value descending, then index ascending; non-finite values
/// never reach this comparison.
fn by_value_desc(a: &Ranked, b: &Ranked) -> Ordering {
    b.value.total_cmp(&a.value).then(a.index.cmp(&b.index))
}

/// The `k` largest finite values of `values`, largest first, ties broken by
/// the lower index.
pub(crate) fn top_k(values: &[f64], k: usize) -> Vec<Ranked> {
    let mut all: Vec<Ranked> = values
        .iter()
        .zip(0u64..)
        .filter(|(v, _)| v.is_finite())
        .map(|(&value, index)| Ranked { index, value })
        .collect();
    all.sort_by(by_value_desc);
    all.truncate(k);
    all
}

/// The fraction of `Σ values²` carried by the listed indices' squares, or
/// `None` when the total is zero or not finite. `values` are norms.
pub(crate) fn share_of_squares(values: &[f64], top: &[Ranked]) -> Option<f64> {
    let total: f64 = values.iter().filter(|v| v.is_finite()).map(|v| v * v).sum();
    let part: f64 = top.iter().map(|r| r.value * r.value).sum();
    (total > 0.0 && total.is_finite()).then(|| (part / total).min(1.0))
}

#[cfg(test)]
#[expect(clippy::expect_used, reason = "test assertions")]
mod tests {
    use super::*;

    #[test]
    fn describe_odd_even_and_degenerate() {
        let (d, s) = describe(&[3.0, 1.0, 2.0]).expect("finite");
        assert_eq!((d.median, d.mad, d.count), (2.0, 1.0, 3));
        assert_eq!(s, ZScale::Mad(MAD_TO_SIGMA));
        let (d, _) = describe(&[4.0, 1.0, 2.0, 3.0]).expect("finite");
        assert_eq!(d.median, 2.5);
        // More than half equal: MAD is zero, the mean deviation is not.
        let (d, s) = describe(&[1.0, 1.0, 1.0, 5.0]).expect("finite");
        assert_eq!(d.mad, 0.0);
        assert!(matches!(s, ZScale::MeanAbsoluteDeviation(v) if v > 0.0));
        let (_, s) = describe(&[2.0, 2.0]).expect("finite");
        assert_eq!(s, ZScale::Degenerate);
        assert_eq!(s.z(9.0, 2.0), 0.0);
        assert!(describe(&[f64::NAN, f64::INFINITY]).is_none());
        assert!(describe(&[]).is_none());
    }

    #[test]
    fn top_k_is_ordered_and_skips_non_finite() {
        let top = top_k(&[1.0, f64::NAN, 3.0, 3.0, f64::INFINITY, 2.0], 3);
        let got: Vec<u64> = top.iter().map(|r| r.index).collect();
        assert_eq!(got, [2, 3, 5]);
        assert!(top_k(&[1.0], usize::MAX).len() == 1);
    }
}
