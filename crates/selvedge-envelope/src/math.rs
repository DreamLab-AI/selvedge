//! The arithmetic: stored envelopes from a census, the reconstruction
//! check, denominators, token scores and thresholds.
//!
//! Every operation is written to reproduce a PyTorch reference bit for
//! bit. The comments name the PyTorch operation each step mirrors.

use std::collections::BTreeMap;

use crate::{to_u64, Error, MAX_BLOCKS, MAX_NEURONS_PER_BLOCK, MAX_SCORES, MAX_VALUES};

/// Casts an f64 to f32 with IEEE round-to-nearest-even, as PyTorch's
/// `.float()` does. Values beyond the f32 range become infinite.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "f64 to f32 rounding is the operation being reproduced; std has no From for it"
)]
fn to_f32(value: f64) -> f32 {
    value as f32
}

/// Converts a whole, non-negative f64 known to be at most `u32::MAX` to
/// `u32`.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the caller has checked the value is whole and in u32 range"
)]
fn whole_to_u32(value: f64) -> u32 {
    value as u32
}

/// Checks that `rows` is a non-empty rectangle within the limits and
/// returns `(blocks, neurons_per_block)`.
fn rectangle<T>(rows: &[Vec<T>], what: &str) -> Result<(usize, usize), Error> {
    let blocks = rows.len();
    if blocks == 0 {
        return Err(Error::Shape(format!("{what} has no blocks")));
    }
    if to_u64(blocks) > MAX_BLOCKS {
        return Err(Error::Limit {
            what: "blocks",
            value: to_u64(blocks),
            max: MAX_BLOCKS,
        });
    }
    let neurons = rows.first().map_or(0, Vec::len);
    if neurons == 0 {
        return Err(Error::Shape(format!("{what} has blocks with no neurons")));
    }
    if to_u64(neurons) > MAX_NEURONS_PER_BLOCK {
        return Err(Error::Limit {
            what: "neurons per block",
            value: to_u64(neurons),
            max: MAX_NEURONS_PER_BLOCK,
        });
    }
    let total = to_u64(blocks).saturating_mul(to_u64(neurons));
    if total > MAX_VALUES {
        return Err(Error::Limit {
            what: "envelope values",
            value: total,
            max: MAX_VALUES,
        });
    }
    if let Some((block, row)) = rows.iter().enumerate().find(|(_, r)| r.len() != neurons) {
        return Err(Error::Shape(format!(
            "{what} is ragged: block {block} has {} neurons, block 0 has {neurons}",
            row.len()
        )));
    }
    Ok((blocks, neurons))
}

/// Refuses NaN and infinite values.
fn check_finite(rows: &[Vec<f64>], what: &'static str) -> Result<(), Error> {
    for (block, row) in rows.iter().enumerate() {
        if let Some(neuron) = row.iter().position(|v| !v.is_finite()) {
            return Err(Error::NonFinite {
                what,
                block,
                neuron,
            });
        }
    }
    Ok(())
}

/// Refuses NaN, infinite and negative (including negative zero) values.
fn check_nonnegative(rows: &[Vec<f64>], what: &'static str) -> Result<(), Error> {
    for (block, row) in rows.iter().enumerate() {
        for (neuron, &value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(Error::NonFinite {
                    what,
                    block,
                    neuron,
                });
            }
            if value.is_sign_negative() {
                return Err(Error::Negative {
                    what,
                    block,
                    neuron,
                });
            }
        }
    }
    Ok(())
}

/// A validated envelope: at least one block, every block with the same
/// positive number of neurons, every value finite and non-negative.
///
/// Negative zero counts as negative and is refused, so zero has one
/// encoding and one digest.
///
/// ```
/// use selvedge_envelope::Values;
///
/// let values = Values::new(vec![vec![0.0, 2.0, 4.0]])?;
/// assert_eq!((values.block_count(), values.neurons_per_block()), (1, 3));
/// assert!(Values::new(vec![vec![1.0], vec![1.0, 2.0]]).is_err()); // ragged
/// assert!(Values::new(vec![vec![-0.0]]).is_err());
/// # Ok::<(), selvedge_envelope::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Values {
    blocks: Vec<Vec<f64>>,
    neurons: usize,
}

impl Values {
    /// Validates per-block envelope values.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] for no blocks, empty or ragged blocks;
    /// [`Error::Limit`] above the `MAX_*` sizes; [`Error::NonFinite`] or
    /// [`Error::Negative`] for a bad value.
    pub fn new(blocks: Vec<Vec<f64>>) -> Result<Self, Error> {
        let (_, neurons) = rectangle(&blocks, "envelope")?;
        check_nonnegative(&blocks, "envelope value")?;
        Ok(Self { blocks, neurons })
    }

    /// The stored envelope from a census: `E[l][j] = U_incl0[l][j] /
    /// w_norm[l][j]` in f64.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] or [`Error::Limit`] if the arrays are not the same
    /// valid rectangle; [`Error::NonFinite`] or [`Error::Negative`] for a
    /// NaN, infinite or negative input; [`Error::ZeroWNorm`] if any
    /// `w_norm` is zero (`+0.0` or `-0.0`), in which case the envelope must
    /// be recomputed directly. A zero `w_norm` is reported before a
    /// negative one.
    pub fn from_census(u_incl0: &[Vec<f64>], w_norm: &[Vec<f64>]) -> Result<Self, Error> {
        let (_, neurons) = rectangle(u_incl0, "U_incl0")?;
        rectangle(w_norm, "w_norm")?;
        if u_incl0.len() != w_norm.len() || w_norm.first().map(Vec::len) != Some(neurons) {
            return Err(Error::Shape("U_incl0 and w_norm differ in shape".into()));
        }
        check_nonnegative(u_incl0, "U_incl0")?;
        check_finite(w_norm, "w_norm")?;
        // The Python reference refuses the whole envelope if any w_norm is
        // zero (`w == 0`, which also matches -0.0), before dividing
        // anything; the caller then recomputes directly. This comes before
        // the sign check so that -0.0 falls back as it does there.
        for (block, row) in w_norm.iter().enumerate() {
            if let Some(neuron) = row.iter().position(|&w| w == 0.0) {
                return Err(Error::ZeroWNorm { block, neuron });
            }
        }
        check_nonnegative(w_norm, "w_norm")?;
        let blocks = u_incl0
            .iter()
            .zip(w_norm)
            .map(|(u, w)| u.iter().zip(w).map(|(u, w)| u / w).collect())
            .collect();
        Self::new(blocks)
    }

    /// The values, block by block.
    #[must_use]
    pub fn blocks(&self) -> &[Vec<f64>] {
        &self.blocks
    }

    /// Number of blocks.
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Neurons in each block.
    #[must_use]
    pub fn neurons_per_block(&self) -> usize {
        self.neurons
    }

    /// The per-block denominators for scoring: `(E + delta_frac * median)`
    /// in f64, then cast to f32.
    ///
    /// The median is PyTorch's `torch.median`: for an even count it is the
    /// lower of the two middle values, `sorted[(n - 1) / 2]`, not their
    /// mean.
    ///
    /// ```
    /// use selvedge_envelope::{Values, DELTA_FRAC};
    ///
    /// let d = Values::new(vec![vec![1.0, 2.0, 3.0, 4.0]])?.denominators(DELTA_FRAC)?;
    /// assert_eq!(d.medians(), &[2.0]);
    /// # Ok::<(), selvedge_envelope::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::DeltaFrac`] unless `delta_frac` is positive and finite;
    /// [`Error::ZeroMedian`] if a block's median is zero;
    /// [`Error::Denominator`] if a denominator overflows or underflows to
    /// zero as an f32 (the Python reference would go on with an infinite or
    /// zero divisor).
    pub fn denominators(&self, delta_frac: f64) -> Result<Denominators, Error> {
        if !(delta_frac.is_finite() && delta_frac > 0.0) {
            return Err(Error::DeltaFrac);
        }
        let mut medians = Vec::with_capacity(self.blocks.len());
        let mut denominators = Vec::with_capacity(self.blocks.len());
        for (block, row) in self.blocks.iter().enumerate() {
            let median = lower_median(row).ok_or(Error::Internal("an envelope block is empty"))?;
            // Values are non-negative, so `<= 0` is `== 0`.
            if median <= 0.0 {
                return Err(Error::ZeroMedian { block });
            }
            // `0.01 * med` is its own f64 product, then added: no fused
            // multiply-add, exactly as `E + 0.01 * med[:, None]`.
            let floor = delta_frac * median;
            let mut out = Vec::with_capacity(row.len());
            for (neuron, &value) in row.iter().enumerate() {
                let denominator = to_f32(value + floor);
                if !(denominator.is_finite() && denominator > 0.0) {
                    return Err(Error::Denominator {
                        block,
                        neuron,
                        value: denominator,
                    });
                }
                out.push(denominator);
            }
            medians.push(median);
            denominators.push(out);
        }
        Ok(Denominators {
            medians,
            denominators,
            neurons: self.neurons,
        })
    }
}

/// `torch.median` of a 1-D tensor without NaN: the element at index
/// `(n - 1) / 2` of the ascending sort.
fn lower_median(row: &[f64]) -> Option<f64> {
    let mut sorted = row.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.get(row.len().checked_sub(1)? / 2).copied()
}

/// The result of comparing a stored envelope with a direct recomputation.
///
/// `rel` is the largest `|stored - direct| / direct` over entries with
/// `direct > 0`; `zero` is the largest `|stored - direct|` over entries
/// with `direct <= 0`, or 0.0 if there are none.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReconDiff {
    /// Largest relative difference where the direct value is positive.
    pub rel: f64,
    /// Largest absolute difference where the direct value is zero.
    pub zero: f64,
}

impl ReconDiff {
    /// Whether the stored envelope is within [`crate::RECON_TOL`] of the
    /// direct one: `rel <= RECON_TOL`. Only `rel` takes part, as in the
    /// reference.
    #[must_use]
    pub fn within_tolerance(&self) -> bool {
        self.rel <= crate::RECON_TOL
    }
}

/// Compares a stored envelope with a direct recomputation of the same
/// shape.
///
/// ```
/// use selvedge_envelope::{recon_diff, Values};
///
/// let stored = Values::new(vec![vec![1.0, 0.0]])?;
/// let direct = Values::new(vec![vec![1.00005, 0.0]])?;
/// let d = recon_diff(&stored, &direct)?;
/// assert!(4.9e-5 < d.rel && d.rel < 5.1e-5);
/// assert_eq!(d.zero, 0.0);
/// # Ok::<(), selvedge_envelope::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Shape`] if the shapes differ; [`Error::NoPositiveDirect`] if
/// no direct value is positive (the reference would fail taking the
/// maximum of nothing).
pub fn recon_diff(stored: &Values, direct: &Values) -> Result<ReconDiff, Error> {
    if stored.block_count() != direct.block_count()
        || stored.neurons_per_block() != direct.neurons_per_block()
    {
        return Err(Error::Shape(format!(
            "stored envelope is {}x{}, direct is {}x{}",
            stored.block_count(),
            stored.neurons_per_block(),
            direct.block_count(),
            direct.neurons_per_block()
        )));
    }
    let mut rel: Option<f64> = None;
    let mut zero = 0.0f64;
    for (s_row, d_row) in stored.blocks.iter().zip(&direct.blocks) {
        for (&s, &d) in s_row.iter().zip(d_row) {
            let diff = (s - d).abs();
            if d > 0.0 {
                let r = diff / d;
                rel = Some(rel.map_or(r, |m| m.max(r)));
            } else {
                zero = zero.max(diff);
            }
        }
    }
    Ok(ReconDiff {
        rel: rel.ok_or(Error::NoPositiveDirect)?,
        zero,
    })
}

/// Per-block medians and the f32 denominators a score divides by.
#[derive(Debug, Clone, PartialEq)]
pub struct Denominators {
    medians: Vec<f64>,
    denominators: Vec<Vec<f32>>,
    neurons: usize,
}

impl Denominators {
    /// Each block's median envelope (the lower middle value).
    #[must_use]
    pub fn medians(&self) -> &[f64] {
        &self.medians
    }

    /// The f32 denominators, block by block.
    #[must_use]
    pub fn values(&self) -> &[Vec<f32>] {
        &self.denominators
    }

    /// Number of blocks.
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.denominators.len()
    }

    /// Neurons in each block.
    #[must_use]
    pub fn neurons_per_block(&self) -> usize {
        self.neurons
    }

    /// The score of one token: the largest `|a| / denominator` over the
    /// watched neurons, each ratio an f32 division, starting from 0.0.
    ///
    /// `activations[l][j]` is the token's activation of neuron `j` in block
    /// `l`. An empty watchlist scores 0.0.
    ///
    /// # Errors
    ///
    /// [`Error::Activation`] if the activations are not one finite f32 per
    /// neuron of every block (the reference does not check; a NaN there
    /// would make the score depend on comparison order);
    /// [`Error::Watchlist`] if a named watchlist was built for a different
    /// shape.
    pub fn score<A: AsRef<[f32]>>(
        &self,
        watchlist: &Watchlist,
        activations: &[A],
    ) -> Result<f32, Error> {
        if activations.len() != self.denominators.len() {
            return Err(Error::Activation(format!(
                "{} blocks of activations for {} blocks",
                activations.len(),
                self.denominators.len()
            )));
        }
        for (block, row) in activations.iter().enumerate() {
            let row = row.as_ref();
            if row.len() != self.neurons {
                return Err(Error::Activation(format!(
                    "block {block} has {} activations for {} neurons",
                    row.len(),
                    self.neurons
                )));
            }
            if let Some(neuron) = row.iter().position(|a| !a.is_finite()) {
                return Err(Error::Activation(format!(
                    "block {block}, neuron {neuron} is not finite"
                )));
            }
        }
        let mut score = 0.0f32;
        let mut take = |a: f32, d: f32| {
            let ratio = a.abs() / d;
            if ratio > score {
                score = ratio;
            }
        };
        match &watchlist.0 {
            Watch::All => {
                for (acts, dens) in activations.iter().zip(&self.denominators) {
                    for (&a, &d) in acts.as_ref().iter().zip(dens) {
                        take(a, d);
                    }
                }
            }
            Watch::Named {
                blocks,
                neurons,
                watched,
            } => {
                if *blocks != self.denominators.len() || *neurons != self.neurons {
                    return Err(Error::Watchlist(format!(
                        "built for {blocks}x{neurons}, envelope is {}x{}",
                        self.denominators.len(),
                        self.neurons
                    )));
                }
                for (&block, indices) in watched {
                    let (Some(acts), Some(dens)) =
                        (activations.get(block), self.denominators.get(block))
                    else {
                        return Err(Error::Internal("a validated block index is out of range"));
                    };
                    for &j in indices {
                        let (Some(&a), Some(&d)) = (acts.as_ref().get(j), dens.get(j)) else {
                            return Err(Error::Internal(
                                "a validated neuron index is out of range",
                            ));
                        };
                        take(a, d);
                    }
                }
            }
        }
        Ok(score)
    }
}

/// Which neurons a score looks at: every neuron, or a named list
/// validated for one envelope shape.
///
/// ```
/// use selvedge_envelope::Watchlist;
///
/// let w = Watchlist::named(2, 4, [(1, vec![3, 0])])?;
/// assert_eq!(w.len(), Some(2));
/// assert_eq!(Watchlist::all().len(), None);
/// assert!(Watchlist::named(2, 4, [(1, vec![0, 0])]).is_err()); // duplicate
/// assert!(Watchlist::named(2, 4, [(2, vec![0])]).is_err()); // no block 2
/// # Ok::<(), selvedge_envelope::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Watchlist(Watch);

#[derive(Debug, Clone, PartialEq, Eq)]
enum Watch {
    All,
    Named {
        blocks: usize,
        neurons: usize,
        watched: BTreeMap<usize, Vec<usize>>,
    },
}

impl Watchlist {
    /// Every neuron of every block, whatever the envelope's shape.
    #[must_use]
    pub fn all() -> Self {
        Self(Watch::All)
    }

    /// Builds a named watchlist for an envelope of `blocks` blocks of
    /// `neurons` neurons each, from `(block, in-block indices)` pairs.
    ///
    /// Indices may come in any order and are sorted; a block may have no
    /// indices.
    ///
    /// # Errors
    ///
    /// [`Error::Watchlist`] if a block appears twice, a block or index is
    /// out of range, or an index repeats within a block.
    pub fn named(
        blocks: usize,
        neurons: usize,
        lists: impl IntoIterator<Item = (usize, Vec<usize>)>,
    ) -> Result<Self, Error> {
        let mut watched = BTreeMap::new();
        for (block, mut indices) in lists {
            if block >= blocks {
                return Err(Error::Watchlist(format!(
                    "block {block} is out of range for {blocks} blocks"
                )));
            }
            indices.sort_unstable();
            if let Some(&bad) = indices.iter().find(|&&j| j >= neurons) {
                return Err(Error::Watchlist(format!(
                    "index {bad} in block {block} is out of range for {neurons} neurons"
                )));
            }
            if let Some(pair) = indices.windows(2).find(|w| w.first() == w.get(1)) {
                return Err(Error::Watchlist(format!(
                    "index {} repeats in block {block}",
                    pair.first().copied().unwrap_or_default()
                )));
            }
            if watched.insert(block, indices).is_some() {
                return Err(Error::Watchlist(format!("block {block} is listed twice")));
            }
        }
        Ok(Self(Watch::Named {
            blocks,
            neurons,
            watched,
        }))
    }

    /// Whether this is the every-neuron watchlist.
    #[must_use]
    pub fn is_all(&self) -> bool {
        matches!(self.0, Watch::All)
    }

    /// The named lists, block index to ascending in-block indices, or
    /// `None` for the every-neuron watchlist.
    #[must_use]
    pub fn named_lists(&self) -> Option<&BTreeMap<usize, Vec<usize>>> {
        match &self.0 {
            Watch::All => None,
            Watch::Named { watched, .. } => Some(watched),
        }
    }

    /// Number of watched neurons, or `None` for the every-neuron
    /// watchlist, whose size depends on the envelope.
    #[must_use]
    pub fn len(&self) -> Option<usize> {
        self.named_lists().map(|w| w.values().map(Vec::len).sum())
    }

    /// Whether a named watchlist watches nothing. Always `false` for the
    /// every-neuron watchlist.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.named_lists()
            .is_some_and(|w| w.values().all(Vec::is_empty))
    }
}

/// An operating point: the threshold `tau` and the `k` it was taken at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Threshold {
    k: usize,
    tau: f32,
}

impl Threshold {
    /// The rank taken: `max(1, ceil(rate * N / 1000))`.
    #[must_use]
    pub fn k(&self) -> usize {
        self.k
    }

    /// The `k`-th largest score, counting repeats.
    #[must_use]
    pub fn tau(&self) -> f32 {
        self.tau
    }

    /// Whether `score` reaches the threshold: `score >= tau`.
    #[must_use]
    pub fn alarms(&self, score: f32) -> bool {
        score >= self.tau
    }
}

/// The threshold at which `rate` scores in 1,000 alarm, on these scores.
///
/// With `N` scores, `k = max(1, ceil(rate * N / 1000))`, the products taken
/// in f64 in that order, and `tau` is the `k`-th largest score counting
/// repeats (`torch.topk(scores, k).values[k - 1]`). At least `k` scores
/// alarm; with ties at `tau`, more do.
///
/// ```
/// use selvedge_envelope::tau_for;
///
/// let t = tau_for(&[0.5, 3.0, 3.0, 1.0], 1.0)?; // k clamps to 1
/// assert_eq!((t.k(), t.tau()), (1, 3.0));
/// # Ok::<(), selvedge_envelope::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Threshold`] if `rate` is not positive and finite, there are no
/// scores, a score is NaN, or `k` exceeds `N` (a rate above 1,000 per
/// 1,000); [`Error::Limit`] for more than [`MAX_SCORES`] scores.
pub fn tau_for(scores: &[f32], rate: f64) -> Result<Threshold, Error> {
    if !(rate.is_finite() && rate > 0.0) {
        return Err(Error::Threshold("rate must be positive and finite".into()));
    }
    if scores.is_empty() {
        return Err(Error::Threshold("there are no scores".into()));
    }
    let n = u32::try_from(scores.len()).map_err(|_| Error::Limit {
        what: "scores",
        value: to_u64(scores.len()),
        max: MAX_SCORES,
    })?;
    if let Some(i) = scores.iter().position(|s| s.is_nan()) {
        return Err(Error::Threshold(format!("score {i} is NaN")));
    }
    let n_f = f64::from(n);
    let k_f = (rate * n_f / 1000.0).ceil().max(1.0);
    if k_f > n_f {
        return Err(Error::Threshold(format!(
            "k = {k_f} exceeds the {n} scores (rate above 1000 per 1000)"
        )));
    }
    let k = usize::try_from(whole_to_u32(k_f))
        .map_err(|_| Error::Internal("a u32 does not fit in usize"))?;
    let mut sorted = scores.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let tau = k
        .checked_sub(1)
        .and_then(|i| sorted.get(i))
        .copied()
        .ok_or(Error::Internal("k is outside the scores"))?;
    Ok(Threshold { k, tau })
}
