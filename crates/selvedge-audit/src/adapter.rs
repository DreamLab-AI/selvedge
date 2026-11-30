//! Summary of a llama.cpp LoRA adapter GGUF.
//!
//! [`adapter_summary`] pairs each `<target>.lora_a` tensor with its
//! `<target>.lora_b`, the way llama.cpp's loader does, and reports for each
//! target the rank, the factor shapes, the scale llama.cpp applies, and the
//! size of the update `ΔW = scale · B · A` the adapter adds to the target
//! weight: its Frobenius norm and the norms of its rows and columns, the
//! largest few ranked. Tensors the loader would not pair, would refuse, or
//! whose shapes do not fit together are listed in the report; none of them
//! stops the scan.
//!
//! # Orientation
//!
//! Established from llama.cpp at commit
//! [`e1b9f46`](https://github.com/ggml-org/llama.cpp/tree/e1b9f46453a9145b8b932761af7451b52e0d0a08),
//! not from memory. A target weight `W` with GGUF shape `[n_in, n_out]` is
//! stored as `n_out` rows of `n_in` values. Its `lora_a` has GGUF shape
//! `[n_in, r]`, so it is stored as `r` rows of `n_in` (the matrix `A`,
//! `r × n_in`), and its `lora_b` has GGUF shape `[r, n_out]`, stored as
//! `n_out` rows of `r` (the matrix `B`, `n_out × r`). The update is
//! `B · A`, `n_out × n_in`, the same layout as `W`. The token embedding
//! (`token_embd.weight`) is the exception: its `lora_a` is stored as
//! `n_vocab` rows of `r` and its `lora_b` as `n_embd` rows of `r`, and the
//! update to row `v` of the embedding is `Σ_k A[v][k] · B[·][k]`, that is
//! `A · Bᵀ`. The rank is `lora_b`'s `ne[0]` in both cases, as llama.cpp
//! takes it.
//!
//! The lines relied on, all at `e1b9f46`:
//!
//! - `convert_lora_to_gguf.py` lines 41-42: `_lora_A` is `(n_rank, row_size)`
//!   and `_lora_B` is `(col_size, n_rank)` in PyTorch (outermost-first)
//!   order; lines 527-530: both are written as they are, except that
//!   `token_embd.weight`'s `lora_a` is transposed first.
//! - `src/llama-graph.cpp` lines 1889-1891: an ordinary target adds
//!   `mul_mat(b, mul_mat(a, x))`, that is `B · (A · x)`; lines 2858-2859: the
//!   token embedding adds `mul_mat(b, get_rows(a, ids))`, row `v` of `A`
//!   against the rows of `B`.
//! - `src/llama-adapter.cpp` line 221 (alpha), lines 268-296 (pairing),
//!   line 326 (which target is the token embedding) and lines 363-375 (shape
//!   checks, including "lora_a tensor is not transposed" at line 374).
//! - `src/llama-adapter.h` lines 53-57: the scale is `alpha / b->ne[0]`
//!   when alpha is non-zero, otherwise the user scale alone.
//!
//! # Scale
//!
//! llama.cpp scales the update by `alpha / rank` when the `adapter.lora.alpha`
//! metadata value is non-zero, and by 1 when it is zero or absent (it reads
//! a missing key as 0). Both are at a user adapter scale of 1; a run-time
//! scale such as `--lora-scaled` multiplies every norm here by that factor.
//! A non-finite alpha, or one stored as a type other than F32 (which
//! llama.cpp's loader rejects), leaves the scale undefined: the norms are
//! then of the unscaled `B · A`, and the report says so.
//!
//! # Norms without the product
//!
//! Write the update as `ΔW = s · L · Rᵀ` with `L` of `n_rows × r` and `R` of
//! `n_cols × r` (for an ordinary target `L = B` and `R = Aᵀ`). With the two
//! `r × r` Gram matrices `G_L = Lᵀ L` and `G_R = Rᵀ R`:
//!
//! - `‖ΔW‖_F² = s² · Σ_kl G_L[k][l] · G_R[k][l]`;
//! - row `i` of `ΔW` has squared norm `s² · ℓ_iᵀ G_R ℓ_i`, where `ℓ_i` is
//!   row `i` of `L`;
//! - column `j` has squared norm `s² · ρ_jᵀ G_L ρ_j`, where `ρ_j` is row `j`
//!   of `R`.
//!
//! The cost is `O((n_rows + n_cols) · r²)` multiply-adds per target instead
//! of the `n_rows · n_cols · r` of forming the product.
//!
//! # Spectrum
//!
//! The non-zero singular values of `L · Rᵀ` are the square roots of the
//! eigenvalues of `G_L G_R`. That product is not symmetric, so the crate
//! diagonalises `G_L = U Λ Uᵀ` and then the symmetric positive
//! semi-definite `Λ^{1/2} Uᵀ G_R U Λ^{1/2}`, which has the same
//! eigenvalues, both with a cyclic Jacobi solver in `f64`. Eigenvalues
//! below `r · ε` of the largest are rounding and are set to zero. For a
//! rank of at most [`MAX_SPECTRAL_DIM`] each target then carries a
//! [`Spectrum`] (singular values of `scale · B · A`, stable rank, entropy
//! and effective rank, share of energy in the largest value) and the ratio
//! `‖A‖_F / ‖B‖_F`. These are descriptive statistics that recent work uses
//! as features of adapters; they are not a test, and no threshold on them is
//! implied.
//!
//! # Capacity
//!
//! A rank-`r` update can rewrite at most `r` rows, or at most `r` columns, of
//! the target exactly to arbitrary new values: `B · A` has rank at most `r`,
//! and replacing more than `r` rows with independent changes needs more. A
//! rank-`r` adapter can still change every row of a matrix a little, and
//! `r` rows a lot. The per-row and per-column rankings, with the share of
//! the squared norm they carry, show which of these an adapter does.
//!
//! # Memory and cost
//!
//! Both factors of one target are decoded to `f32` at a time, each capped at
//! [`MAX_FACTOR_ELEMENTS`]; with two `r × r` `f64` Gram matrices, a row
//! buffer and one `f64` per update row and column, peak memory is about
//! `4 · (|A| + |B|) + 8 · (2r² + 3 · max(n_rows, n_cols))` bytes. The rank is
//! capped at [`MAX_ADAPTER_RANK`].

use std::collections::BTreeMap;
use std::fmt;

use selvedge_tensor::{escape_for_terminal, MetaValue, TensorFile, TensorInfo};
use serde::{Deserialize, Serialize};

use crate::delta::{decodable, filled};
use crate::spectral::{singular_values_from_grams, Spectrum, MAX_SPECTRAL_DIM};
use crate::stats::{describe, share_of_squares, to_f64, top_k, Distribution, Ranked};
use crate::{Result, MAX_TOP_K};

/// The metadata key holding LoRA alpha, as llama.cpp reads it
/// (`llama-adapter.cpp` line 221 at `e1b9f46`).
pub const ADAPTER_ALPHA_KEY: &str = "adapter.lora.alpha";

/// Largest adapter rank summarised. The Gram matrices cost `r²` and the norm
/// passes `r²` per row, so a rank above this is listed as skipped.
pub const MAX_ADAPTER_RANK: u64 = 1024;

/// Most elements of one adapter factor that are decoded (256 MiB of f32).
pub const MAX_FACTOR_ELEMENTS: u64 = 1 << 26;

const SUFFIX_A: &str = ".lora_a";
const SUFFIX_B: &str = ".lora_b";
const SUFFIX_NORM: &str = "_norm.weight";
const TOKEN_EMBD: &str = "token_embd.weight";

/// Options for [`adapter_summary`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AdapterOptions {
    /// Length of each target's row and column rankings. Clamped to
    /// [`MAX_TOP_K`].
    pub top_k: usize,
}

impl AdapterOptions {
    /// The default: rank the top 8 rows and columns.
    #[must_use]
    pub fn new() -> Self {
        Self { top_k: 8 }
    }

    /// Sets the ranking length.
    #[must_use]
    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }
}

impl Default for AdapterOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// The `adapter.lora.alpha` metadata value as found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "status")]
#[non_exhaustive]
pub enum Alpha {
    /// The key is absent; llama.cpp reads it as 0.
    Missing,
    /// A finite F32 value.
    Value {
        /// The value.
        alpha: f64,
    },
    /// An F32 value that is NaN or infinite.
    NotFinite,
    /// The key holds a type other than F32, which llama.cpp's loader rejects.
    WrongType {
        /// The stored type's label.
        kind: String,
    },
}

/// How a target's scale was arrived at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ScaleRule {
    /// `alpha / rank`.
    AlphaOverRank,
    /// 1, because alpha is zero or absent.
    One,
    /// No scale: alpha is not finite or not F32. Norms are of `B · A`.
    Undefined,
}

/// Which product a target's update is (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Orientation {
    /// `B · A`, for every target except the token embedding.
    Standard,
    /// `A · Bᵀ`, for a target whose name ends in `token_embd.weight`.
    TokenEmbedding,
}

/// Norms of one target's update.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct UpdateNorms {
    /// Whether the norms include the scale (`false` when it is undefined).
    pub scaled: bool,
    /// Frobenius norm of the update.
    pub frobenius: f64,
    /// Distribution of the update's row norms.
    pub row_norms: Option<Distribution>,
    /// Rows ranked by norm.
    pub top_rows: Vec<Ranked>,
    /// Fraction of the squared Frobenius norm on the ranked rows.
    pub top_rows_share: Option<f64>,
    /// Distribution of the update's column norms.
    pub col_norms: Option<Distribution>,
    /// Columns ranked by norm.
    pub top_cols: Vec<Ranked>,
    /// Fraction of the squared Frobenius norm on the ranked columns.
    pub top_cols_share: Option<f64>,
    /// Singular-value statistics of the update (scaled like the norms),
    /// when the rank is at most [`MAX_SPECTRAL_DIM`].
    pub spectrum: Option<Spectrum>,
    /// Why `spectrum` is absent, when it is.
    pub spectrum_omitted: Option<String>,
    /// `‖A‖_F / ‖B‖_F`, or `None` when `B` is zero. It does not depend on
    /// the scale.
    pub a_to_b_norm_ratio: Option<f64>,
}

/// One summarised adapter target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AdapterTarget {
    /// The target weight's name: the pairing key llama.cpp uses.
    pub target: String,
    /// The `lora_a` tensor.
    pub a_tensor: String,
    /// The `lora_b` tensor.
    pub b_tensor: String,
    /// `lora_a`'s dtype label.
    pub a_dtype: String,
    /// `lora_b`'s dtype label.
    pub b_dtype: String,
    /// `lora_a`'s stored shape, in file order.
    pub a_shape: Vec<u64>,
    /// `lora_b`'s stored shape, in file order.
    pub b_shape: Vec<u64>,
    /// Which product the update is.
    pub orientation: Orientation,
    /// The adapter rank `r`.
    pub rank: u64,
    /// Rows of the update (stored rows of the target weight).
    pub update_rows: u64,
    /// Columns of the update (elements per stored row of the target).
    pub update_cols: u64,
    /// The scale applied, when defined.
    pub scale: Option<f64>,
    /// How the scale was arrived at.
    pub scale_rule: ScaleRule,
    /// Non-finite values in the two factors. When non-zero, no norms are
    /// computed.
    pub non_finite_values: u64,
    /// The update's norms, unless a factor holds non-finite values.
    pub norms: Option<UpdateNorms>,
}

/// Why a target or tensor was not summarised.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
#[non_exhaustive]
pub enum SkipReason {
    /// There is a `lora_b` but no `lora_a` for this target.
    MissingA,
    /// There is a `lora_a` but no `lora_b` for this target.
    MissingB,
    /// A factor is not 2-D.
    NotMatrix {
        /// The tensor.
        tensor: String,
    },
    /// The factors' rank dimensions disagree.
    RankMismatch {
        /// The rank `lora_a` implies.
        a: u64,
        /// The rank `lora_b` implies.
        b: u64,
    },
    /// The rank is zero.
    ZeroRank,
    /// The rank is above [`MAX_ADAPTER_RANK`].
    RankAboveLimit {
        /// The rank.
        rank: u64,
    },
    /// A factor has more than [`MAX_FACTOR_ELEMENTS`] elements.
    FactorTooLarge {
        /// The tensor.
        tensor: String,
        /// Its element count.
        elements: u64,
    },
    /// A factor's dtype cannot be decoded by this version.
    Undecodable {
        /// The tensor.
        tensor: String,
        /// Its dtype label.
        dtype: String,
    },
}

/// A target that could not be summarised.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SkippedTarget {
    /// The pairing key.
    pub target: String,
    /// The `lora_a` tensor, if any.
    pub a_tensor: Option<String>,
    /// The `lora_b` tensor, if any.
    pub b_tensor: Option<String>,
    /// Why it was skipped.
    pub reason: SkipReason,
}

/// The result of [`adapter_summary`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AdapterReport {
    /// `general.type`, decoded lossily, if present (llama.cpp requires
    /// `"adapter"`).
    pub general_type: Option<String>,
    /// `adapter.type`, decoded lossily, if present (llama.cpp requires
    /// `"lora"`).
    pub adapter_type: Option<String>,
    /// The alpha value as found.
    pub alpha: Alpha,
    /// Summarised targets, in byte order of the target name (llama.cpp's
    /// map order).
    pub targets: Vec<AdapterTarget>,
    /// Targets that could not be summarised, in the same order.
    pub skipped: Vec<SkippedTarget>,
    /// Tensors ending in `_norm.weight`, which llama.cpp skips.
    pub ignored: Vec<String>,
    /// Tensors with any other suffix, on which llama.cpp's loader stops
    /// with an error.
    pub refused_by_loader: Vec<String>,
    /// Factor tensors whose pairing key, formed as llama.cpp forms it (every
    /// occurrence of `.lora_a` or `.lora_b` removed), differs from the name
    /// with only the suffix removed.
    pub key_rule_differs: Vec<String>,
    /// Factor tensors replaced in the pairing by a later tensor with the same
    /// key and role, as llama.cpp's loader replaces them.
    pub shadowed: Vec<String>,
    /// The ranking length used.
    pub top_k: usize,
}

#[derive(Default)]
struct Pair<'a> {
    a: Option<&'a TensorInfo>,
    b: Option<&'a TensorInfo>,
}

fn read_string(file: &TensorFile, key: &str) -> Result<Option<String>> {
    let Some(entry) = file.meta(key) else {
        return Ok(None);
    };
    Ok(match file.meta_value(entry)? {
        MetaValue::String(bytes) => Some(String::from_utf8_lossy(bytes).into_owned()),
        other => Some(other.to_string()),
    })
}

fn read_alpha(file: &TensorFile) -> Result<Alpha> {
    let Some(entry) = file.meta(ADAPTER_ALPHA_KEY) else {
        return Ok(Alpha::Missing);
    };
    Ok(match file.meta_value(entry)? {
        MetaValue::F32(v) if v.is_finite() => Alpha::Value {
            alpha: f64::from(v),
        },
        MetaValue::F32(_) => Alpha::NotFinite,
        _ => Alpha::WrongType {
            kind: entry.kind.label(),
        },
    })
}

/// Summarises a llama.cpp LoRA adapter.
///
/// # Examples
///
/// ```
/// use selvedge_audit::{adapter_summary, AdapterOptions};
/// use selvedge_tensor::TensorFile;
///
/// // A rank-1 update to a 3-row, 2-column weight, written as safetensors
/// // with the shapes llama.cpp's converter produces: A is 1 x 2, B is 3 x 1.
/// let header = br#"{"blk.0.ffn_up.weight.lora_a":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]},"blk.0.ffn_up.weight.lora_b":{"dtype":"F32","shape":[3,1],"data_offsets":[8,20]}}"#;
/// let mut bytes = u64::try_from(header.len())?.to_le_bytes().to_vec();
/// bytes.extend_from_slice(header);
/// for v in [3.0f32, 4.0, 1.0, 0.0, 2.0] {
///     bytes.extend_from_slice(&v.to_le_bytes());
/// }
/// let file = TensorFile::from_bytes(bytes)?;
/// let report = adapter_summary(&file, &AdapterOptions::default())?;
/// let target = &report.targets[0];
/// assert_eq!((target.rank, target.update_rows, target.update_cols), (1, 3, 2));
/// // No alpha: llama.cpp's scale is 1. B·A = [[3,4],[0,0],[6,8]].
/// let norms = target.norms.as_ref().ok_or("no norms")?;
/// assert!((norms.frobenius - 125f64.sqrt()).abs() < 1e-9);
/// assert_eq!(norms.top_rows[0].index, 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`Error::Tensor`](crate::Error::Tensor) if the reader fails on a tensor or metadata entry it
/// listed, other than by refusing a dtype, and on an allocation failure.
pub fn adapter_summary(file: &TensorFile, options: &AdapterOptions) -> Result<AdapterReport> {
    let top = options.top_k.min(MAX_TOP_K);
    let alpha = read_alpha(file)?;
    let mut report = AdapterReport {
        general_type: read_string(file, "general.type")?,
        adapter_type: read_string(file, "adapter.type")?,
        alpha,
        targets: Vec::new(),
        skipped: Vec::new(),
        ignored: Vec::new(),
        refused_by_loader: Vec::new(),
        key_rule_differs: Vec::new(),
        shadowed: Vec::new(),
        top_k: top,
    };

    // Pairing as in llama-adapter.cpp lines 268-296 (e1b9f46): a name ending
    // in ".lora_a" or ".lora_b" has *every* occurrence of that string
    // removed (`replace_all`) to form the key, a later tensor with the same
    // key and role replaces an earlier one, "_norm.weight" is skipped and any
    // other suffix makes the loader throw. `std::map` iterates keys in byte
    // order, as `BTreeMap<String, _>` does.
    let mut pairs: BTreeMap<String, Pair<'_>> = BTreeMap::new();
    for t in file.tensors() {
        let name = t.name.as_str();
        let (suffix, is_a) = if name.ends_with(SUFFIX_A) {
            (SUFFIX_A, true)
        } else if name.ends_with(SUFFIX_B) {
            (SUFFIX_B, false)
        } else if name.ends_with(SUFFIX_NORM) {
            report.ignored.push(t.name.clone());
            continue;
        } else {
            report.refused_by_loader.push(t.name.clone());
            continue;
        };
        let key = name.replace(suffix, "");
        if name.strip_suffix(suffix) != Some(key.as_str()) {
            report.key_rule_differs.push(t.name.clone());
        }
        let pair = pairs.entry(key).or_default();
        let slot = if is_a { &mut pair.a } else { &mut pair.b };
        if let Some(previous) = slot.replace(t) {
            report.shadowed.push(previous.name.clone());
        }
    }

    for (key, pair) in &pairs {
        match summarise(file, key, pair, &report.alpha, top)? {
            Ok(target) => report.targets.push(target),
            Err(reason) => report.skipped.push(SkippedTarget {
                target: key.clone(),
                a_tensor: pair.a.map(|t| t.name.clone()),
                b_tensor: pair.b.map(|t| t.name.clone()),
                reason,
            }),
        }
    }
    Ok(report)
}

/// A decoded factor: `rows` runs of `cols` values.
struct Factor {
    cols: usize,
    data: Vec<f32>,
}

impl Factor {
    fn rows(&self) -> std::slice::ChunksExact<'_, f32> {
        self.data.chunks_exact(self.cols.max(1))
    }

    fn non_finite(&self) -> u64 {
        crate::stats::to_u64(self.data.iter().filter(|v| !v.is_finite()).count())
    }
}

/// One side of `ΔW = s · L · Rᵀ`: either each update index is a row of the
/// stored factor (`r` values), or each is a column of a stored `r × n`
/// factor.
enum Side {
    PerRow(Factor),
    PerCol(Factor),
}

impl Side {
    /// `Xᵀ X` over the side's `r`-vectors, as an `r × r` row-major matrix.
    fn gram(&self, r: usize) -> Result<Vec<f64>> {
        let mut g = filled(
            crate::stats::to_u64(r).saturating_mul(crate::stats::to_u64(r)),
            0.0f64,
        )?;
        match self {
            Self::PerRow(f) => {
                for v in f.rows() {
                    for (gk, &vk) in g.chunks_exact_mut(r).zip(v) {
                        let vk = f64::from(vk);
                        for (gkl, &vl) in gk.iter_mut().zip(v) {
                            *gkl += vk * f64::from(vl);
                        }
                    }
                }
            }
            Self::PerCol(f) => {
                for (gk, row_k) in g.chunks_exact_mut(r).zip(f.rows()) {
                    for (gkl, row_l) in gk.iter_mut().zip(f.rows()) {
                        *gkl = row_k
                            .iter()
                            .zip(row_l)
                            .map(|(&x, &y)| f64::from(x) * f64::from(y))
                            .sum();
                    }
                }
            }
        }
        Ok(g)
    }

    /// For each update index `i`, `xᵢᵀ G xᵢ`, where `xᵢ` is the side's
    /// `r`-vector for that index.
    fn quadratic(&self, g: &[f64], r: usize) -> Result<Vec<f64>> {
        match self {
            Self::PerRow(f) => Ok(f
                .rows()
                .map(|v| {
                    g.chunks_exact(r)
                        .zip(v)
                        .map(|(gk, &vk)| {
                            let inner: f64 = gk
                                .iter()
                                .zip(v)
                                .map(|(&gkl, &vl)| gkl * f64::from(vl))
                                .sum();
                            f64::from(vk) * inner
                        })
                        .sum()
                })
                .collect()),
            Self::PerCol(f) => {
                let n = crate::stats::to_u64(f.cols);
                let mut q = filled(n, 0.0f64)?;
                let mut p = filled(n, 0.0f64)?;
                for (gk, row_k) in g.chunks_exact(r).zip(f.rows()) {
                    p.fill(0.0);
                    for (&gkl, row_l) in gk.iter().zip(f.rows()) {
                        for (pi, &x) in p.iter_mut().zip(row_l) {
                            *pi += gkl * f64::from(x);
                        }
                    }
                    for (qi, (&a, &pi)) in q.iter_mut().zip(row_k.iter().zip(&p)) {
                        *qi += f64::from(a) * pi;
                    }
                }
                Ok(q)
            }
        }
    }
}

fn decode(file: &TensorFile, t: &TensorInfo) -> Result<Factor> {
    let cols = t.cols().unwrap_or(0);
    let data = file.to_f32(t)?;
    Ok(Factor {
        cols: usize::try_from(cols).map_err(|_| selvedge_tensor::Error::Allocation(cols))?,
        data,
    })
}

/// Checks one pair and summarises it; the inner `Err` is a skip reason.
fn summarise(
    file: &TensorFile,
    key: &str,
    pair: &Pair<'_>,
    alpha: &Alpha,
    top: usize,
) -> Result<std::result::Result<AdapterTarget, SkipReason>> {
    let (a, b) = match (pair.a, pair.b) {
        (Some(a), Some(b)) => (a, b),
        (None, _) => return Ok(Err(SkipReason::MissingA)),
        (_, None) => return Ok(Err(SkipReason::MissingB)),
    };
    let geometry = |t: &TensorInfo| t.rows().zip(t.cols());
    let Some((a_rows, a_cols)) = geometry(a) else {
        return Ok(Err(SkipReason::NotMatrix {
            tensor: a.name.clone(),
        }));
    };
    let Some((b_rows, b_cols)) = geometry(b) else {
        return Ok(Err(SkipReason::NotMatrix {
            tensor: b.name.clone(),
        }));
    };
    // Shape rules from llama-adapter.cpp lines 326 and 363-375 and
    // llama-adapter.h lines 53-57 (e1b9f46), with rows() = ne[1] and
    // cols() = ne[0]. The rank is lora_b's ne[0] = b_cols. For an ordinary
    // target lora_a's ne[1] (a_rows) must equal it ("lora_a tensor is not
    // transposed"); llama.cpp does not check the token-embedding pair's
    // ranks against each other, so this does (a's ne[0] = a_cols).
    let orientation = if key.ends_with(TOKEN_EMBD) {
        Orientation::TokenEmbedding
    } else {
        Orientation::Standard
    };
    let rank = b_cols;
    let a_rank = match orientation {
        Orientation::TokenEmbedding => a_cols,
        _ => a_rows,
    };
    if a_rank != rank {
        return Ok(Err(SkipReason::RankMismatch { a: a_rank, b: rank }));
    }
    if rank == 0 {
        return Ok(Err(SkipReason::ZeroRank));
    }
    if rank > MAX_ADAPTER_RANK {
        return Ok(Err(SkipReason::RankAboveLimit { rank }));
    }
    for t in [a, b] {
        if t.elements() > MAX_FACTOR_ELEMENTS {
            return Ok(Err(SkipReason::FactorTooLarge {
                tensor: t.name.clone(),
                elements: t.elements(),
            }));
        }
        if !decodable(t.dtype) {
            return Ok(Err(SkipReason::Undecodable {
                tensor: t.name.clone(),
                dtype: t.dtype.label(),
            }));
        }
    }
    let (update_rows, update_cols) = match orientation {
        Orientation::TokenEmbedding => (a_rows, b_rows),
        _ => (b_rows, a_cols),
    };
    let (scale, scale_rule) = match alpha {
        Alpha::Missing => (Some(1.0), ScaleRule::One),
        Alpha::Value { alpha } if *alpha == 0.0 => (Some(1.0), ScaleRule::One),
        Alpha::Value { alpha } => (Some(alpha / to_f64(rank)), ScaleRule::AlphaOverRank),
        _ => (None, ScaleRule::Undefined),
    };
    let mut target = AdapterTarget {
        target: key.to_owned(),
        a_tensor: a.name.clone(),
        b_tensor: b.name.clone(),
        a_dtype: a.dtype.label(),
        b_dtype: b.dtype.label(),
        a_shape: a.shape.clone(),
        b_shape: b.shape.clone(),
        orientation,
        rank,
        update_rows,
        update_cols,
        scale,
        scale_rule,
        non_finite_values: 0,
        norms: None,
    };

    // The rank is at most MAX_ADAPTER_RANK, so it fits in usize.
    let r = usize::try_from(rank).map_err(|_| selvedge_tensor::Error::Allocation(rank))?;
    let fa = decode(file, a)?;
    let fb = decode(file, b)?;
    target.non_finite_values = fa.non_finite().saturating_add(fb.non_finite());
    if target.non_finite_values > 0 {
        return Ok(Ok(target));
    }
    let (left, right) = match orientation {
        Orientation::TokenEmbedding => (Side::PerRow(fa), Side::PerRow(fb)),
        _ => (Side::PerRow(fb), Side::PerCol(fa)),
    };
    let g_left = left.gram(r)?;
    let g_right = right.gram(r)?;
    let s = scale.unwrap_or(1.0);
    let s2 = s * s;
    let frob_sq: f64 = g_left.iter().zip(&g_right).map(|(x, y)| x * y).sum();
    let to_norms =
        |q: Vec<f64>| -> Vec<f64> { q.into_iter().map(|v| (s2 * v).max(0.0).sqrt()).collect() };
    let row_norms = to_norms(left.quadratic(&g_right, r)?);
    let col_norms = to_norms(right.quadratic(&g_left, r)?);
    let top_rows = top_k(&row_norms, top);
    let top_cols = top_k(&col_norms, top);
    let (spectrum, spectrum_omitted) = if rank <= MAX_SPECTRAL_DIM {
        match singular_values_from_grams(&g_left, &g_right, r)? {
            Some(values) => (
                Some(Spectrum::from_singular_values(
                    values.into_iter().map(|v| v * s.abs()).collect(),
                )),
                None,
            ),
            None => (
                None,
                Some("internal: Gram matrices of the wrong size".to_owned()),
            ),
        }
    } else {
        (
            None,
            Some(format!(
                "rank {rank} is above the spectral limit of {MAX_SPECTRAL_DIM}"
            )),
        )
    };
    // ‖X‖_F² is the trace of X's Gram matrix.
    let trace = |g: &[f64]| -> f64 { g.iter().step_by(r.saturating_add(1)).sum() };
    let (a_sq, b_sq) = match orientation {
        Orientation::TokenEmbedding => (trace(&g_left), trace(&g_right)),
        _ => (trace(&g_right), trace(&g_left)),
    };
    target.norms = Some(UpdateNorms {
        spectrum,
        spectrum_omitted,
        a_to_b_norm_ratio: (b_sq > 0.0).then(|| (a_sq / b_sq).sqrt()),
        scaled: scale.is_some(),
        frobenius: (s2 * frob_sq).max(0.0).sqrt(),
        row_norms: describe(&row_norms).map(|(d, _)| d),
        top_rows_share: share_of_squares(&row_norms, &top_rows),
        top_rows,
        col_norms: describe(&col_norms).map(|(d, _)| d),
        top_cols_share: share_of_squares(&col_norms, &top_cols),
        top_cols,
    });
    Ok(Ok(target))
}

fn ranked_text(ranked: &[Ranked]) -> String {
    ranked
        .iter()
        .map(|r| format!("{}:{:.4e}", r.index, r.value))
        .collect::<Vec<_>>()
        .join(" ")
}

fn share_text(share: Option<f64>) -> String {
    share.map_or_else(|| "-".to_owned(), |s| format!("{:.1}%", s * 100.0))
}

impl fmt::Display for AdapterReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let alpha = match &self.alpha {
            Alpha::Missing => "absent".to_owned(),
            Alpha::Value { alpha } => format!("{alpha}"),
            Alpha::NotFinite => "not finite".to_owned(),
            Alpha::WrongType { kind } => format!("stored as {}", escape_for_terminal(kind)),
        };
        writeln!(
            f,
            "adapter: type {} / {}, alpha {alpha}, {} targets, {} skipped",
            self.general_type
                .as_deref()
                .map_or_else(|| "-".to_owned(), escape_for_terminal),
            self.adapter_type
                .as_deref()
                .map_or_else(|| "-".to_owned(), escape_for_terminal),
            self.targets.len(),
            self.skipped.len()
        )?;
        for t in &self.targets {
            write!(
                f,
                "  {} r={} {}x{} scale={}",
                escape_for_terminal(&t.target),
                t.rank,
                t.update_rows,
                t.update_cols,
                t.scale
                    .map_or_else(|| "undefined".to_owned(), |s| format!("{s}"))
            )?;
            match &t.norms {
                Some(n) => {
                    let spectrum = n.spectrum.as_ref().map_or_else(
                        || " spectrum omitted".to_owned(),
                        |sp| {
                            format!(
                                " σ1={:.4e} stable-rank={} effective-rank={}",
                                sp.singular_values.first().copied().unwrap_or(0.0),
                                sp.stable_rank
                                    .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}")),
                                sp.effective_rank
                                    .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}"))
                            )
                        },
                    );
                    writeln!(
                        f,
                        " |ΔW|={:.4e}{}{spectrum}",
                        n.frobenius,
                        if n.scaled { "" } else { " (unscaled)" }
                    )?;
                    writeln!(
                        f,
                        "    top rows ({} of |ΔW|²): {}",
                        share_text(n.top_rows_share),
                        ranked_text(&n.top_rows)
                    )?;
                    writeln!(
                        f,
                        "    top cols ({} of |ΔW|²): {}",
                        share_text(n.top_cols_share),
                        ranked_text(&n.top_cols)
                    )?;
                }
                None => writeln!(f, " non-finite factor values: {}", t.non_finite_values)?,
            }
        }
        for s in &self.skipped {
            writeln!(
                f,
                "  skipped {}: {:?}",
                escape_for_terminal(&s.target),
                s.reason
            )?;
        }
        for (label, names) in [
            ("refused by llama.cpp's loader", &self.refused_by_loader),
            ("ignored (_norm.weight)", &self.ignored),
            (
                "pairing key differs from suffix strip",
                &self.key_rule_differs,
            ),
            ("shadowed by a later tensor", &self.shadowed),
        ] {
            for name in names {
                writeln!(f, "  {label}: {}", escape_for_terminal(name))?;
            }
        }
        Ok(())
    }
}
