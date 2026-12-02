//! `selvedge-edit`: declared, hash-bound byte edits to checkpoint files.
//!
//! A [`Patch`] (format `selvedge.patch/1`) is a reviewable statement: *these
//! byte ranges of these tensors of this exact file become these bytes*. It
//! names the file it applies to by the root digest of its manifest
//! (`base_root`) and the file's SHA-256, names the file it produces the same
//! way (`candidate_root`, `candidate_file_sha256`), and for every touched
//! tensor records its dtype, shape, the digest of its stored bytes before and
//! after, and each replaced range with its old and new bytes.
//!
//! The crate offers:
//!
//! - **Authoring.** [`PatchBuilder`] over an open base [`TensorFile`] and its
//!   [`Manifest`]: raw bytes at an offset, elements, a whole row or column,
//!   and zeroing (ablating) a row or column. Values are encoded with
//!   [`Dtype::encode_f64_into`]; Q8_0 rows are requantised exactly as
//!   llama.cpp's reference quantiser does. [`EditRequest`] builds the same
//!   from a small JSON document, so a command-line tool needs no per-dtype
//!   logic.
//! - **[`apply`]**: writes the candidate to a new file after checking the base
//!   against the patch, re-reads what it wrote, and renames it into place only
//!   if its manifest root and file digest are the ones the patch declares.
//! - **[`Patch::invert`]**: the patch that takes the candidate back to the base.
//! - **[`rebase`]**: re-binds a patch to another base whose touched bytes are
//!   unchanged, so that patches touching disjoint ranges commute.
//! - **[`explain`]**: from two manifests alone, whether their difference is
//!   confined to the tensors a patch declares, with the declared before and
//!   after digests, listing every change it does not account for. Manifests
//!   hold one digest per tensor, so that the change within a tensor is only
//!   the declared ranges is shown by [`apply`], not by `explain`.
//! - **[`Patch::summary`]**: a human-readable account of a patch for review.
//!
//! The format is specified independently of this crate in
//! [`docs/patch-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/patch-spec.md).
//!
//! # Example
//!
//! ```
//! use selvedge_edit::{apply, explain, PatchBuilder};
//! use selvedge_tensor::TensorFile;
//!
//! // A one-tensor safetensors file: a 2 x 2 f32 matrix.
//! let header = br#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
//! let mut bytes = u64::try_from(header.len())?.to_le_bytes().to_vec();
//! bytes.extend_from_slice(header);
//! for v in [1.0f32, 2.0, 3.0, 4.0] {
//!     bytes.extend_from_slice(&v.to_le_bytes());
//! }
//! let dir = tempfile::tempdir()?;
//! let base_path = dir.path().join("base.safetensors");
//! std::fs::write(&base_path, &bytes)?;
//!
//! // Author: set row 1 to [0.5, 0.25].
//! let base = TensorFile::open(&base_path)?;
//! let manifest = base.manifest()?;
//! let mut builder = PatchBuilder::new(&base, &manifest)?;
//! builder.set_row("w", 1, &[0.5, 0.25])?;
//! let built = builder.finish()?;
//! drop(base);
//!
//! // Apply, then account for the difference from the manifests alone.
//! let out = dir.path().join("candidate.safetensors");
//! let candidate = apply(&base_path, &built.patch, &out)?;
//! assert_eq!(candidate.root_sha256()?, built.patch.candidate_root());
//! assert!(explain(&manifest, &candidate, &built.patch).is_explained());
//!
//! // The inverse takes the candidate back to the original bytes.
//! let back = dir.path().join("back.safetensors");
//! apply(&out, &built.patch.invert(), &back)?;
//! assert_eq!(std::fs::read(&back)?, bytes);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What a patch is not
//!
//! A patch is unsigned data. It does not show who wrote it, that anyone
//! authorised it, or what the edit was meant to achieve, and a patch that
//! applies cleanly says nothing about whether the resulting model is safe.
//! Sign or pin a patch through some other channel if that matters.
//!
//! Version 1 never changes a file's layout: no length, offset, shape, dtype,
//! tensor name, metadata key or metadata value changes. Metadata edits, such
//! as a new chat template, are out of scope.
//!
//! # Files that are refused
//!
//! A base whose manifest carries the `inferred-extent` or `unknown-type` lint
//! is refused by every operation: a tensor of unknown type has no computed
//! length, so "the tensor's bytes" is not defined independently of the type
//! table.

mod apply;
mod builder;
mod explain;
mod hexstr;
mod patch;
mod rebase;
mod request;

use std::path::PathBuf;

pub use apply::apply;
pub use builder::{Built, PatchBuilder};
pub use explain::{explain, Explanation, Finding, Side};
pub use patch::{Patch, Range, TensorPatch};
pub use rebase::rebase;
pub use request::EditRequest;
#[doc(no_inline)]
pub use selvedge_tensor::{Dtype, Manifest, NonFinite, TensorFile};

/// Schema name written into every patch.
pub const PATCH_SCHEMA: &str = "selvedge.patch/1";
/// Schema name of an edit request (see [`EditRequest`]).
pub const REQUEST_SCHEMA: &str = "selvedge.edit-request/1";

/// Most tensors one patch may touch.
pub const MAX_PATCH_TENSORS: u64 = 4096;
/// Most byte ranges one patch may carry, over all its tensors.
///
/// A column edit writes one range per row, and an embedding matrix can have
/// a row per vocabulary entry (about 260,000 at most today).
pub const MAX_PATCH_RANGES: u64 = 1 << 20;
/// Most replaced bytes one patch may carry, summed over its ranges.
pub const MAX_PATCH_RANGE_BYTES: u64 = 32 << 20;
/// Largest patch document [`Patch::from_json`] parses, in bytes.
pub const MAX_PATCH_BYTES: u64 = 512 << 20;
/// Largest edit request [`EditRequest::from_json`] parses, in bytes.
pub const MAX_REQUEST_BYTES: u64 = 256 << 20;

const _: () = {
    /// Canonical-JSON bytes the top-level members of a patch can take.
    const PATCH_BASE_BYTES: u64 = 2048;
    /// Canonical-JSON bytes one tensor entry can take beyond its ranges: its
    /// name (at most 1,024 bytes, each escaped to at most six), up to 64 shape
    /// dimensions of at most 20 digits with indentation, dtype and two digests.
    const PATCH_TENSOR_BYTES: u64 = 6 * 1024 + 64 * 32 + 1024;
    /// Canonical-JSON bytes one range can take beyond its hex text: braces,
    /// member names, indentation and an offset of at most 20 digits.
    const PATCH_RANGE_BYTES: u64 = 160;

    /// Upper bound on the canonical JSON size of a patch at the limits.
    const fn patch_size_bound(tensors: u64, ranges: u64, range_bytes: u64) -> u64 {
        PATCH_BASE_BYTES
            .saturating_add(tensors.saturating_mul(PATCH_TENSOR_BYTES))
            .saturating_add(ranges.saturating_mul(PATCH_RANGE_BYTES))
            // Before and after, two hex digits per byte each.
            .saturating_add(range_bytes.saturating_mul(4))
    }

    assert!(
        patch_size_bound(MAX_PATCH_TENSORS, MAX_PATCH_RANGES, MAX_PATCH_RANGE_BYTES)
            <= MAX_PATCH_BYTES,
        "the limits must keep every patch this crate writes readable by from_json"
    );
};

/// Everything that can go wrong.
///
/// Messages are safe to print to a terminal: names from files and documents
/// are shown with Rust's debug escaping.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The reader refused a file or a value, or a manifest is invalid.
    #[error(transparent)]
    Tensor(#[from] selvedge_tensor::Error),
    /// The operating system refused a file operation.
    #[error("{path}: {source}")]
    Io {
        /// The path being accessed.
        path: PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },
    /// A patch document is malformed or not of this schema.
    #[error("invalid patch: {0}")]
    Patch(String),
    /// An edit request document is malformed or not of this schema.
    #[error("invalid edit request: {0}")]
    Request(String),
    /// A count or size exceeds one of the `MAX_*` limits.
    #[error("{what} is {value}, above the limit of {max}")]
    Limit {
        /// What was being counted.
        what: &'static str,
        /// The value reached.
        value: u64,
        /// The limit.
        max: u64,
    },
    /// The file carries a lint under which no patch is defined.
    #[error("the file carries the {0} lint: every tensor's extent must be computed from its dtype and shape")]
    RefusedLint(String),
    /// A manifest does not describe the file it was given with.
    #[error("the manifest does not describe this file: {0}")]
    ManifestMismatch(String),
    /// The named tensor is not in the file.
    #[error("no tensor named {0:?}")]
    NoSuchTensor(String),
    /// An edit this version cannot make on this tensor.
    #[error("cannot {op} on tensor {tensor:?}: {reason}")]
    Unsupported {
        /// The tensor.
        tensor: String,
        /// The edit asked for.
        op: &'static str,
        /// Why it is refused, and what to do instead.
        reason: String,
    },
    /// An index, offset or length outside the tensor.
    #[error("tensor {tensor:?}: {reason}")]
    OutOfRange {
        /// The tensor.
        tensor: String,
        /// What was out of range.
        reason: String,
    },
    /// Every edit leaves the bytes as they were, so there is nothing to patch.
    #[error("the edits change no byte of the file")]
    NoChange,
    /// The base file is not the one the patch was made for.
    #[error("the base does not match the patch: {0}")]
    BaseMismatch(String),
    /// A tensor of the patch has a different dtype or shape in the file.
    #[error("tensor {tensor:?}: {reason}")]
    Layout {
        /// The tensor.
        tensor: String,
        /// What differs.
        reason: String,
    },
    /// A patch range's bytes differ in the new base, so rebasing would
    /// overwrite a change the patch did not see.
    #[error("tensor {tensor:?}: the {len} bytes at offset {offset} differ in the new base; the patch overlaps a change it was not made against")]
    Conflict {
        /// The tensor.
        tensor: String,
        /// Offset of the range within the tensor's stored bytes.
        offset: u64,
        /// Length of the range.
        len: u64,
    },
    /// The output path exists, or names the base file.
    #[error("{0}: refusing to write over an existing path")]
    OutputExists(PathBuf),
    /// The output path resolves to the base file.
    #[error("{0}: the output resolves to the base file")]
    OutputIsBase(PathBuf),
    /// The written file's manifest is not the one the patch declares.
    #[error("the written file does not match the patch: {0}")]
    CandidateMismatch(String),
    /// An internal invariant failed: a bug in this crate, not bad input.
    #[error("internal error in selvedge-edit: {0}")]
    Internal(&'static str),
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// The lint codes under which no patch is defined.
const REFUSED_LINTS: [&str; 2] = ["inferred-extent", "unknown-type"];

/// Converts a `u64` to `usize`, failing rather than truncating.
fn to_usize(value: u64, what: &'static str) -> Result<usize> {
    usize::try_from(value).map_err(|_| Error::Limit {
        what,
        value,
        max: u64::try_from(usize::MAX).unwrap_or(u64::MAX),
    })
}

/// Converts a `usize` to `u64`; lossless on every supported target.
fn to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Patch>();
    assert_send_sync::<Explanation>();
    assert_send_sync::<EditRequest>();
    assert_send_sync::<Error>();
};

/// Compiles and runs the examples in `README.md` as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
