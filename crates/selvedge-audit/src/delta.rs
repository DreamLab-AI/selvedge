//! Difference between a declared base file and a candidate derived from it.
//!
//! [`delta`] walks the tensors of the base in directory order, finds each
//! by name in the candidate, and reports every tensor whose stored bytes
//! differ. Tensors in only one file, and tensors whose dtype, shape or
//! dimension order differ, are listed as such and not compared.
//!
//! # Changed rows, changed columns and the rank bound
//!
//! For a 2-D tensor, rows are compared on their stored bytes first, one row
//! of each file at a time; a row whose bytes match in both files is never
//! decoded from the candidate. A *changed row* is a row whose stored bytes
//! differ. For a quantised type such as Q8_0 that is a statement about
//! bytes: a changed scale changes every value in its block. Values, and
//! therefore *changed columns* and every norm, are judged on decoded `f32`
//! values: a column is changed when some changed row decodes to a different
//! bit pattern at that position in the two files.
//!
//! The difference `D = candidate − base` is zero outside the changed rows
//! (their bytes, hence their values, are identical) and outside the changed
//! columns (by definition). All its non-zero entries therefore lie in a
//! submatrix of `changed_rows × changed_cols`, and the rank of a matrix is at
//! most the smaller of its dimensions, so
//! `rank(D) ≤ min(changed_rows, changed_cols)`. The report gives this bound;
//! it computes no decomposition, and the true rank may be lower. An edit to
//! `k` rows, or to `k` columns, has a bound of at most `k`.
//!
//! # Norms
//!
//! The Frobenius norm and largest absolute element of `D`, the Frobenius
//! norm of the base tensor, and their ratio. Differences that are not
//! finite (a NaN or infinity in either file) are counted and left out of
//! the norms. The base norm needs every row of the base tensor, so the base
//! file's rows are decoded for each tensor whose bytes differ, one row at a
//! time; the candidate's unchanged rows are never decoded.
//!
//! # Spectrum
//!
//! When the rank bound is at most [`MAX_SPECTRAL_DIM`] and the changed
//! submatrix has at most [`MAX_DELTA_SPECTRAL_CELLS`] cells, the changed
//! rows of both files are read a second time, the `changed_rows ×
//! changed_cols` submatrix of the difference is formed (non-finite
//! differences as zero), and its singular values are computed exactly from
//! the Gram matrix of its smaller side with a Jacobi eigen-solver. The
//! report then carries a [`Spectrum`]: the singular values, stable rank,
//! entropy and effective rank, and the share of energy in the largest
//! value. Otherwise the spectrum is omitted and the report says why. These
//! are descriptive statistics of the change's shape, used as features in
//! the literature; they are not a test, and no threshold on them is
//! implied.
//!
//! # Memory and cost
//!
//! Peak memory per tensor is two decoded rows, one `f64` per row, one `f64`
//! and one flag per column, the list of changed row indices and the capped
//! index lists; with a spectrum, also the changed submatrix (at most
//! [`MAX_DELTA_SPECTRAL_CELLS`] `f64` values, 32 MiB) and a Gram matrix of
//! at most `MAX_SPECTRAL_DIM²` `f64` values (512 KiB). The pass reads each
//! differing tensor's bytes once from each file, and its changed rows a
//! second time for a spectrum. Tensors whose bytes are identical cost one
//! byte comparison.

use std::fmt;

use selvedge_tensor::{escape_for_terminal, DimOrder, Dtype, TensorFile, TensorInfo};
use serde::{Deserialize, Serialize};

use crate::spectral::{singular_values_dense, Spectrum, MAX_SPECTRAL_DIM};
use crate::stats::{share_of_squares, to_u64, top_k, Ranked};
use crate::{Error, Result, MAX_LISTED, MAX_TOP_K};

/// Options for [`delta`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DeltaOptions {
    /// Most changed row and column indices to list per tensor; counts are
    /// always exact. Clamped to [`MAX_LISTED`].
    pub max_listed: usize,
    /// Length of the per-tensor rankings of rows and columns by the norm of
    /// their difference. Clamped to [`MAX_TOP_K`].
    pub top_k: usize,
}

impl DeltaOptions {
    /// The defaults: 64 listed indices and the top 8 rows and columns.
    #[must_use]
    pub fn new() -> Self {
        Self {
            max_listed: 64,
            top_k: 8,
        }
    }

    /// Sets the number of listed indices.
    #[must_use]
    pub fn with_max_listed(mut self, max_listed: usize) -> Self {
        self.max_listed = max_listed;
        self
    }

    /// Sets the ranking length.
    #[must_use]
    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }
}

impl Default for DeltaOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// A tensor's dtype and stored shape, as compared between the two files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Layout {
    /// Dtype label, as in a manifest.
    pub dtype: String,
    /// Shape as stored, in the file's dimension order.
    pub shape: Vec<u64>,
    /// `"innermost_first"` (GGUF) or `"outermost_first"` (safetensors).
    pub dim_order: String,
}

impl Layout {
    fn of(info: &TensorInfo) -> Self {
        Self {
            dtype: info.dtype.label(),
            shape: info.shape.clone(),
            dim_order: dim_order_label(info.dim_order).to_owned(),
        }
    }
}

fn dim_order_label(order: DimOrder) -> &'static str {
    match order {
        DimOrder::InnermostFirst => "innermost_first",
        _ => "outermost_first",
    }
}

/// A tensor present in both files whose layouts differ; it is not compared.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Mismatch {
    /// The tensor's name.
    pub name: String,
    /// Its layout in the base.
    pub base: Layout,
    /// Its layout in the candidate.
    pub candidate: Layout,
}

/// One tensor whose stored bytes differ between the files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TensorDelta {
    /// The tensor's name.
    pub name: String,
    /// Its layout, the same in both files.
    pub layout: Layout,
    /// What could be measured.
    pub detail: DeltaDetail,
}

/// The measurements available for a changed tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
#[non_exhaustive]
pub enum DeltaDetail {
    /// A 2-D tensor of a dtype that can be decoded.
    Matrix(Box<MatrixDelta>),
    /// A 2-D tensor whose dtype has a known block layout but cannot be
    /// decoded by this version: rows are compared on bytes, values are not.
    RowBytes(RowBytesDelta),
    /// Any other tensor: only the stored bytes are compared.
    Bytes {
        /// Byte positions at which the two tensors differ.
        differing_bytes: u64,
        /// The tensor's stored length in bytes.
        total_bytes: u64,
    },
}

/// Measurements of the difference of a decodable 2-D tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MatrixDelta {
    /// Rows in storage order (see [`TensorInfo::rows`]).
    pub rows: u64,
    /// Elements per row.
    pub cols: u64,
    /// Rows whose stored bytes differ.
    pub changed_rows: u64,
    /// The first changed rows, ascending, up to the listing cap.
    pub changed_rows_listed: Vec<u64>,
    /// Columns at which some changed row decodes differently.
    pub changed_cols: u64,
    /// The first changed columns, ascending, up to the listing cap.
    pub changed_cols_listed: Vec<u64>,
    /// `min(changed_rows, changed_cols)`, an upper bound on the rank of the
    /// difference (see the module documentation).
    pub rank_bound: u64,
    /// Frobenius norm of the finite part of the difference.
    pub frobenius: f64,
    /// Largest absolute finite element of the difference.
    pub max_abs: f64,
    /// Frobenius norm of the finite values of the base tensor.
    pub base_frobenius: f64,
    /// `frobenius / base_frobenius`, or `None` when the base norm is zero.
    pub relative: Option<f64>,
    /// Elements whose difference is not finite; excluded from the norms.
    pub non_finite: u64,
    /// Rows ranked by the norm of their difference.
    pub top_rows: Vec<Ranked>,
    /// Fraction of the squared Frobenius norm on the ranked rows.
    pub top_rows_share: Option<f64>,
    /// Columns ranked by the norm of their difference.
    pub top_cols: Vec<Ranked>,
    /// Fraction of the squared Frobenius norm on the ranked columns.
    pub top_cols_share: Option<f64>,
    /// Singular-value statistics of the difference, when the changed
    /// submatrix is small enough to handle exactly (see the module
    /// documentation).
    pub spectrum: Option<Spectrum>,
    /// Why `spectrum` is absent, when it is.
    pub spectrum_omitted: Option<String>,
}

/// Row-level comparison of a 2-D tensor whose values cannot be decoded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RowBytesDelta {
    /// Rows in storage order.
    pub rows: u64,
    /// Rows whose stored bytes differ.
    pub changed_rows: u64,
    /// The first changed rows, ascending, up to the listing cap.
    pub changed_rows_listed: Vec<u64>,
    /// Byte positions at which the two tensors differ.
    pub differing_bytes: u64,
    /// The tensor's stored length in bytes.
    pub total_bytes: u64,
}

/// The result of [`delta`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DeltaReport {
    /// Tensors present in both files with the same layout.
    pub compared: u64,
    /// Of those, tensors whose stored bytes are identical.
    pub unchanged: u64,
    /// Tensors whose stored bytes differ, in the base's directory order.
    pub changed: Vec<TensorDelta>,
    /// Tensors present in both files with different layouts.
    pub mismatched: Vec<Mismatch>,
    /// Tensors only in the base, in its directory order.
    pub only_in_base: Vec<String>,
    /// Tensors only in the candidate, in its directory order.
    pub only_in_candidate: Vec<String>,
    /// The index-listing cap used.
    pub max_listed: usize,
    /// The ranking length used.
    pub top_k: usize,
}

/// Whether `dtype` can be decoded to f32 by the tensor reader.
pub(crate) fn decodable(dtype: Dtype) -> bool {
    dtype.decode_f32_into(&[], &mut Vec::new()).is_ok()
}

/// Whether an error from the tensor reader means "this dtype or layout is
/// outside what can be read row by row", as opposed to a real failure.
fn is_unsupported(error: &selvedge_tensor::Error) -> bool {
    matches!(
        error,
        selvedge_tensor::Error::Unsupported(_)
            | selvedge_tensor::Error::PartialBlock { .. }
            | selvedge_tensor::Error::NotMatrix { .. }
    )
}

/// Compares a declared base file with a candidate.
///
/// # Examples
///
/// ```
/// use selvedge_audit::{delta, DeltaDetail, DeltaOptions};
/// use selvedge_tensor::TensorFile;
///
/// fn file(values: &[f32]) -> Result<TensorFile, Box<dyn std::error::Error>> {
///     let header = br#"{"w":{"dtype":"F32","shape":[3,2],"data_offsets":[0,24]}}"#;
///     let mut bytes = u64::try_from(header.len())?.to_le_bytes().to_vec();
///     bytes.extend_from_slice(header);
///     for v in values {
///         bytes.extend_from_slice(&v.to_le_bytes());
///     }
///     Ok(TensorFile::from_bytes(bytes)?)
/// }
/// let base = file(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
/// let candidate = file(&[1.0, 2.0, 3.0, 4.5, 5.0, 6.0])?;
/// let report = delta(&base, &candidate, &DeltaOptions::default())?;
/// let DeltaDetail::Matrix(m) = &report.changed[0].detail else {
///     return Err("expected a matrix".into());
/// };
/// assert_eq!((m.changed_rows_listed.as_slice(), m.changed_cols_listed.as_slice()), (&[1][..], &[1][..]));
/// assert_eq!(m.rank_bound, 1);
/// assert_eq!(m.max_abs, 0.5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`Error::Tensor`] if the reader fails on a tensor it listed, other than
/// by refusing a dtype or layout (those are reported, not raised).
pub fn delta(
    base: &TensorFile,
    candidate: &TensorFile,
    options: &DeltaOptions,
) -> Result<DeltaReport> {
    let max_listed = options.max_listed.min(MAX_LISTED);
    let top = options.top_k.min(MAX_TOP_K);
    let mut report = DeltaReport {
        compared: 0,
        unchanged: 0,
        changed: Vec::new(),
        mismatched: Vec::new(),
        only_in_base: Vec::new(),
        only_in_candidate: Vec::new(),
        max_listed,
        top_k: top,
    };
    for b in base.tensors() {
        let Some(c) = candidate.tensor(&b.name) else {
            report.only_in_base.push(b.name.clone());
            continue;
        };
        if b.dtype != c.dtype || b.shape != c.shape || b.dim_order != c.dim_order {
            report.mismatched.push(Mismatch {
                name: b.name.clone(),
                base: Layout::of(b),
                candidate: Layout::of(c),
            });
            continue;
        }
        report.compared = report.compared.saturating_add(1);
        let base_bytes = base.bytes(b)?;
        let cand_bytes = candidate.bytes(c)?;
        if base_bytes == cand_bytes {
            report.unchanged = report.unchanged.saturating_add(1);
            continue;
        }
        let detail = tensor_detail(base, b, candidate, c, max_listed, top)?;
        report.changed.push(TensorDelta {
            name: b.name.clone(),
            layout: Layout::of(b),
            detail,
        });
    }
    report.only_in_candidate = candidate
        .tensors()
        .iter()
        .filter(|c| base.tensor(&c.name).is_none())
        .map(|c| c.name.clone())
        .collect();
    Ok(report)
}

fn differing(a: &[u8], b: &[u8]) -> u64 {
    let common = a.iter().zip(b).filter(|(x, y)| x != y).count();
    to_u64(common).saturating_add(to_u64(a.len().abs_diff(b.len())))
}

fn tensor_detail(
    base: &TensorFile,
    b: &TensorInfo,
    candidate: &TensorFile,
    c: &TensorInfo,
    max_listed: usize,
    top: usize,
) -> Result<DeltaDetail> {
    let base_bytes = base.bytes(b)?;
    let cand_bytes = candidate.bytes(c)?;
    let bytes_only = DeltaDetail::Bytes {
        differing_bytes: differing(base_bytes, cand_bytes),
        total_bytes: b.len,
    };
    let (Some(rows), Some(_)) = (b.rows(), b.cols()) else {
        return Ok(bytes_only);
    };
    if rows == 0 {
        return Ok(bytes_only);
    }
    // Probe the row layout once; an unknown or ragged dtype has none.
    match base.row_bytes(b, 0) {
        Ok(_) => {}
        Err(e) if is_unsupported(&e) => return Ok(bytes_only),
        Err(e) => return Err(e.into()),
    }
    if decodable(b.dtype) {
        matrix_delta(base, b, candidate, c, max_listed, top)
            .map(|m| DeltaDetail::Matrix(Box::new(m)))
    } else {
        row_bytes_delta(base, b, candidate, c, max_listed).map(DeltaDetail::RowBytes)
    }
}

fn row_bytes_delta(
    base: &TensorFile,
    b: &TensorInfo,
    candidate: &TensorFile,
    c: &TensorInfo,
    max_listed: usize,
) -> Result<RowBytesDelta> {
    let rows = b.rows().unwrap_or(0);
    let mut out = RowBytesDelta {
        rows,
        changed_rows: 0,
        changed_rows_listed: Vec::new(),
        differing_bytes: 0,
        total_bytes: b.len,
    };
    for r in 0..rows {
        let x = base.row_bytes(b, r)?;
        let y = candidate.row_bytes(c, r)?;
        if x != y {
            out.changed_rows = out.changed_rows.saturating_add(1);
            out.differing_bytes = out.differing_bytes.saturating_add(differing(x, y));
            if out.changed_rows_listed.len() < max_listed {
                out.changed_rows_listed.push(r);
            }
        }
    }
    Ok(out)
}

/// Allocates `n` copies of `value`, failing rather than aborting.
pub(crate) fn filled<T: Clone>(n: u64, value: T) -> Result<Vec<T>> {
    let len = usize::try_from(n).map_err(|_| selvedge_tensor::Error::Allocation(n))?;
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| selvedge_tensor::Error::Allocation(n))?;
    v.resize(len, value);
    Ok(v)
}

fn matrix_delta(
    base: &TensorFile,
    b: &TensorInfo,
    candidate: &TensorFile,
    c: &TensorInfo,
    max_listed: usize,
    top: usize,
) -> Result<MatrixDelta> {
    let (rows, cols) = (b.rows().unwrap_or(0), b.cols().unwrap_or(0));
    let mut col_changed = filled(cols, false)?;
    let mut col_sq = filled(cols, 0.0f64)?;
    let mut row_norms = filled(rows, 0.0f64)?;
    let mut base_row: Vec<f32> = Vec::new();
    let mut cand_row: Vec<f32> = Vec::new();
    let mut out = MatrixDelta {
        rows,
        cols,
        changed_rows: 0,
        changed_rows_listed: Vec::new(),
        changed_cols: 0,
        changed_cols_listed: Vec::new(),
        rank_bound: 0,
        frobenius: 0.0,
        max_abs: 0.0,
        base_frobenius: 0.0,
        relative: None,
        non_finite: 0,
        top_rows: Vec::new(),
        top_rows_share: None,
        top_cols: Vec::new(),
        top_cols_share: None,
        spectrum: None,
        spectrum_omitted: None,
    };
    let mut all_changed_rows: Vec<u64> = Vec::new();
    let mut frob_sq = 0.0f64;
    let mut base_sq = 0.0f64;
    for (r, row_norm) in (0..rows).zip(row_norms.iter_mut()) {
        let x = base.row_bytes(b, r)?;
        base_row.clear();
        b.dtype.decode_f32_into(x, &mut base_row)?;
        base_sq += base_row
            .iter()
            .map(|&v| f64::from(v))
            .filter(|v| v.is_finite())
            .map(|v| v * v)
            .sum::<f64>();
        let y = candidate.row_bytes(c, r)?;
        if x == y {
            continue;
        }
        out.changed_rows = out.changed_rows.saturating_add(1);
        if out.changed_rows_listed.len() < max_listed {
            out.changed_rows_listed.push(r);
        }
        all_changed_rows.push(r);
        cand_row.clear();
        c.dtype.decode_f32_into(y, &mut cand_row)?;
        if cand_row.len() != base_row.len() || to_u64(base_row.len()) != cols {
            return Err(Error::Tensor(selvedge_tensor::Error::Internal(
                "a row decoded to the wrong length",
            )));
        }
        let mut row_sq = 0.0f64;
        let cells = base_row
            .iter()
            .zip(&cand_row)
            .zip(col_changed.iter_mut().zip(col_sq.iter_mut()));
        for ((&old, &new), (changed, sq)) in cells {
            if old.to_bits() == new.to_bits() {
                continue;
            }
            *changed = true;
            let d = f64::from(new) - f64::from(old);
            if d.is_finite() {
                let d2 = d * d;
                row_sq += d2;
                *sq += d2;
                out.max_abs = out.max_abs.max(d.abs());
            } else {
                out.non_finite = out.non_finite.saturating_add(1);
            }
        }
        frob_sq += row_sq;
        *row_norm = row_sq.sqrt();
    }
    for (index, _) in (0u64..).zip(&col_changed).filter(|(_, &ch)| ch) {
        out.changed_cols = out.changed_cols.saturating_add(1);
        if out.changed_cols_listed.len() < max_listed {
            out.changed_cols_listed.push(index);
        }
    }
    let col_norms: Vec<f64> = col_sq.iter().map(|s| s.sqrt()).collect();
    out.rank_bound = out.changed_rows.min(out.changed_cols);
    out.frobenius = frob_sq.sqrt();
    out.base_frobenius = base_sq.sqrt();
    out.relative = (out.base_frobenius > 0.0 && out.base_frobenius.is_finite())
        .then(|| out.frobenius / out.base_frobenius);
    out.top_rows = top_k(&row_norms, top);
    out.top_rows.retain(|r| r.value > 0.0);
    out.top_rows_share = share_of_squares(&row_norms, &out.top_rows);
    out.top_cols = top_k(&col_norms, top);
    out.top_cols.retain(|r| r.value > 0.0);
    out.top_cols_share = share_of_squares(&col_norms, &out.top_cols);
    let cells = out.changed_rows.saturating_mul(out.changed_cols);
    if out.rank_bound > MAX_SPECTRAL_DIM {
        out.spectrum_omitted = Some(format!(
            "rank bound {} is above the spectral limit of {MAX_SPECTRAL_DIM}",
            out.rank_bound
        ));
    } else if cells > MAX_DELTA_SPECTRAL_CELLS {
        out.spectrum_omitted = Some(format!(
            "the changed submatrix has {cells} cells, above the spectral limit of \
             {MAX_DELTA_SPECTRAL_CELLS}"
        ));
    } else {
        let changed_cols: Vec<usize> = col_changed
            .iter()
            .enumerate()
            .filter(|(_, &ch)| ch)
            .map(|(i, _)| i)
            .collect();
        let spectrum = submatrix_spectrum(
            base,
            b,
            candidate,
            c,
            &all_changed_rows,
            &changed_cols,
            cells,
        )?;
        out.spectrum = Some(spectrum);
    }
    Ok(out)
}

/// Most cells (`changed_rows × changed_cols`) of a difference submatrix
/// whose spectrum is computed: 4 Mi `f64` values, 32 MiB.
pub const MAX_DELTA_SPECTRAL_CELLS: u64 = 1 << 22;

/// Re-reads the changed rows of both files and computes the singular values
/// of the changed submatrix of the difference, non-finite differences
/// counted as zero.
fn submatrix_spectrum(
    base: &TensorFile,
    b: &TensorInfo,
    candidate: &TensorFile,
    c: &TensorInfo,
    rows: &[u64],
    cols: &[usize],
    cells: u64,
) -> Result<Spectrum> {
    let mut m = Vec::new();
    m.try_reserve_exact(usize::try_from(cells).unwrap_or(usize::MAX))
        .map_err(|_| selvedge_tensor::Error::Allocation(cells))?;
    let mut base_row: Vec<f32> = Vec::new();
    let mut cand_row: Vec<f32> = Vec::new();
    for &r in rows {
        base_row.clear();
        b.dtype
            .decode_f32_into(base.row_bytes(b, r)?, &mut base_row)?;
        cand_row.clear();
        c.dtype
            .decode_f32_into(candidate.row_bytes(c, r)?, &mut cand_row)?;
        for &col in cols {
            let (Some(&old), Some(&new)) = (base_row.get(col), cand_row.get(col)) else {
                return Err(Error::Tensor(selvedge_tensor::Error::Internal(
                    "a row decoded to the wrong length",
                )));
            };
            let d = f64::from(new) - f64::from(old);
            m.push(if d.is_finite() { d } else { 0.0 });
        }
    }
    let values = singular_values_dense(&m, rows.len(), cols.len())?.ok_or(Error::Tensor(
        selvedge_tensor::Error::Internal("a difference submatrix has the wrong size"),
    ))?;
    Ok(Spectrum::from_singular_values(values))
}

fn write_list(f: &mut fmt::Formatter<'_>, listed: &[u64], total: u64) -> fmt::Result {
    let shown: Vec<String> = listed.iter().map(u64::to_string).collect();
    write!(f, "[{}", shown.join(", "))?;
    if to_u64(listed.len()) < total {
        write!(f, ", … {} more", total.saturating_sub(to_u64(listed.len())))?;
    }
    f.write_str("]")
}

fn write_ranked(f: &mut fmt::Formatter<'_>, label: &str, ranked: &[Ranked]) -> fmt::Result {
    if ranked.is_empty() {
        return Ok(());
    }
    let shown: Vec<String> = ranked
        .iter()
        .map(|r| format!("{}:{:.4e}", r.index, r.value))
        .collect();
    writeln!(f, "    {label}: {}", shown.join(" "))
}

fn write_share(share: Option<f64>) -> String {
    share.map_or_else(|| "-".to_owned(), |s| format!("{:.1}%", s * 100.0))
}

impl fmt::Display for DeltaReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "delta: {} compared, {} unchanged, {} changed, {} mismatched, {} only in base, {} only in candidate",
            self.compared,
            self.unchanged,
            self.changed.len(),
            self.mismatched.len(),
            self.only_in_base.len(),
            self.only_in_candidate.len()
        )?;
        for t in &self.changed {
            let name = escape_for_terminal(&t.name);
            let dtype = escape_for_terminal(&t.layout.dtype);
            match &t.detail {
                DeltaDetail::Matrix(m) => {
                    writeln!(
                        f,
                        "  {name} ({dtype} {}x{}): rows {} cols {} rank<={} |D|={:.4e} max={:.4e} |D|/|B|={}{}",
                        m.rows,
                        m.cols,
                        m.changed_rows,
                        m.changed_cols,
                        m.rank_bound,
                        m.frobenius,
                        m.max_abs,
                        m.relative.map_or_else(|| "-".to_owned(), |r| format!("{r:.4e}")),
                        if m.non_finite > 0 {
                            format!(" non-finite={}", m.non_finite)
                        } else {
                            String::new()
                        }
                    )?;
                    match (&m.spectrum, &m.spectrum_omitted) {
                        (Some(sp), _) => writeln!(
                            f,
                            "    spectrum: σ1={:.4e} stable-rank={} effective-rank={}",
                            sp.singular_values.first().copied().unwrap_or(0.0),
                            sp.stable_rank
                                .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}")),
                            sp.effective_rank
                                .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}"))
                        )?,
                        (None, Some(why)) => writeln!(f, "    spectrum omitted: {why}")?,
                        (None, None) => {}
                    }
                    f.write_str("    changed rows ")?;
                    write_list(f, &m.changed_rows_listed, m.changed_rows)?;
                    f.write_str(" cols ")?;
                    write_list(f, &m.changed_cols_listed, m.changed_cols)?;
                    writeln!(f)?;
                    write_ranked(
                        f,
                        &format!("top rows ({} of |D|²)", write_share(m.top_rows_share)),
                        &m.top_rows,
                    )?;
                    write_ranked(
                        f,
                        &format!("top cols ({} of |D|²)", write_share(m.top_cols_share)),
                        &m.top_cols,
                    )?;
                }
                DeltaDetail::RowBytes(r) => {
                    write!(
                        f,
                        "  {name} ({dtype}, values not decoded): rows {} of {}, {} of {} bytes differ ",
                        r.changed_rows, r.rows, r.differing_bytes, r.total_bytes
                    )?;
                    write_list(f, &r.changed_rows_listed, r.changed_rows)?;
                    writeln!(f)?;
                }
                DeltaDetail::Bytes {
                    differing_bytes,
                    total_bytes,
                } => writeln!(
                    f,
                    "  {name} ({dtype}): {differing_bytes} of {total_bytes} bytes differ"
                )?,
            }
        }
        for m in &self.mismatched {
            writeln!(
                f,
                "  mismatched {}: {} {:?} vs {} {:?}",
                escape_for_terminal(&m.name),
                escape_for_terminal(&m.base.dtype),
                m.base.shape,
                escape_for_terminal(&m.candidate.dtype),
                m.candidate.shape
            )?;
        }
        for name in &self.only_in_base {
            writeln!(f, "  only in base: {}", escape_for_terminal(name))?;
        }
        for name in &self.only_in_candidate {
            writeln!(f, "  only in candidate: {}", escape_for_terminal(name))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn differing_counts_positions_and_length() {
        assert_eq!(differing(b"abc", b"abd"), 1);
        assert_eq!(differing(b"ab", b"abcd"), 2);
    }
}
