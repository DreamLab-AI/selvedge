//! `selvedge-envelope`: per-neuron activation envelopes, the
//! `selvedge.envelope/1` record, and the arithmetic that turns an envelope
//! and a token's activations into a score.
//!
//! An **envelope** `E[l][j]` is the largest absolute activation that MLP
//! neuron `j` of block `l` reached on a benign calibration corpus. At
//! inference a token's score is
//!
//! ```text
//! s(t) = max over the watchlist of |a[l][j](t)| / (E[l][j] + delta_frac * median_l(E[l]))
//! ```
//!
//! and an operating point is a threshold `tau` set so that a stated number
//! of benign tokens per 1,000 reach it. A score is a measurement. It says
//! how far a token's activations went beyond the calibration corpus. It
//! says nothing about why.
//!
//! The arithmetic follows a PyTorch reference bit for bit; the
//! cross-check is in `tests/torch_fixture.rs` and the fixture generator in
//! `tests/fixtures/gen_fixture.py`. The format is specified in
//! [`docs/envelope-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/envelope-spec.md).
//!
//! # Example
//!
//! ```
//! use selvedge_envelope::{tau_for, Values, Watchlist, DELTA_FRAC};
//!
//! // A census gives the peak write U and the down-projection column norm w.
//! let values = Values::from_census(&[vec![6.0, 8.0, 1.0]], &[vec![2.0, 4.0, 1.0]])?;
//! assert_eq!(values.blocks(), &[vec![3.0, 2.0, 1.0]]);
//!
//! let denominators = values.denominators(DELTA_FRAC)?;
//! assert_eq!(denominators.medians(), &[2.0]); // the lower middle value
//!
//! let all = Watchlist::all();
//! let quiet = denominators.score(&all, &[vec![1.0f32, 1.0, 0.5]])?;
//! let loud = denominators.score(&all, &[vec![1.0f32, 9.0, 0.5]])?;
//! assert!(loud > quiet);
//!
//! let threshold = tau_for(&[quiet, quiet, loud], 400.0)?; // 400 per 1,000
//! assert_eq!(threshold.k(), 2);
//! assert!(threshold.alarms(loud));
//! # Ok::<(), selvedge_envelope::Error>(())
//! ```
//!
//! # Why floats are bit patterns
//!
//! Every float in a record is written as a JSON string of the 16 lowercase
//! hexadecimal digits of its IEEE 754 binary64 bit pattern, most significant
//! first: `3.0` is `"4008000000000000"`. This is deliberate, and the 0.1.0
//! format keeps it.
//!
//! - **Exact round trip.** Parsing the text gives back the same 64 bits, and
//!   writing them gives back the same text, so a record's digest never moves
//!   when it is read and written again.
//! - **Every value has a spelling.** `-0.0` (`"8000000000000000"`) is distinct
//!   from `+0.0`, and a NaN keeps its payload bits. The encoding never
//!   rewrites a value on the way in or out. Where the format forbids a value
//!   (NaN, infinities, and negative zero among envelope values), validation
//!   refuses exactly the value that was written, not a reformatted
//!   approximation of it.
//! - **Independent of the serialiser.** The decimal text of a JSON number
//!   depends on the formatter: serde_json's current formatter writes `1e+16`
//!   where its earlier `ryu` formatter wrote `1e16`, and Python writes
//!   `1e-05` where both write `0.00001`. A bit pattern is the same from any
//!   library or language; in Python it is `struct.pack(">d", x).hex()`.
//!
//! # What this crate does not do
//!
//! It runs no model and reads no model file. Activations, census arrays and
//! device facts are supplied by the caller and recorded as given. The
//! record is unsigned: its digest identifies its content, not its author.

mod device;
mod math;
mod record;
mod text;

pub use device::{
    comparability, descriptive_differences, gpu_architecture, Comparability, ComputeCapability,
    Device, ExtraValue, GpuArchitecture, DEVICE_KEYS, GPU_ARCHITECTURES,
};
pub use math::{recon_diff, tau_for, Denominators, ReconDiff, Threshold, Values, Watchlist};
pub use record::{Construction, Corpus, Creation, Envelope, EnvelopeParts, PositionZero};
pub use text::{Label, Sha256};

/// Schema name of an envelope record.
pub const ENVELOPE_SCHEMA: &str = "selvedge.envelope/1";

/// Largest relative reconstruction difference at which a stored envelope is
/// accepted in place of a direct recomputation.
pub const RECON_TOL: f64 = 1e-4;

/// Default floor fraction: each denominator adds `DELTA_FRAC` times its
/// block's median envelope.
pub const DELTA_FRAC: f64 = 0.01;

/// Measured relative difference between a stored envelope and its
/// recomputation on the card that computed it: at most about 2e-16, the size
/// of one rounding step of an f64. In 54 records, each stored envelope
/// reproduced this closely on one card; most were not tried on a second card
/// of the same architecture.
///
/// Measured by the authors on two NVIDIA RTX 6000 Ada cards and one RTX A6000,
/// float32 with TF32 off and matmul precision `highest`; the measurement is
/// not included in this repository. Other settings were not measured.
pub const MEASURED_SAME_CARD_REL: f64 = 2e-16;

/// Measured largest relative difference between a stored envelope and its
/// recomputation on a different card of the same GPU architecture: about
/// 3e-3, which exceeds [`RECON_TOL`]. Some records reproduced on a second card
/// of the same architecture and some did not; an equal architecture does not
/// imply agreement.
///
/// Measured by the authors on two NVIDIA RTX 6000 Ada cards, float32 with
/// TF32 off and matmul precision `highest`; the measurement is not included
/// in this repository. Other settings were not measured.
pub const MEASURED_SAME_ARCHITECTURE_REL: f64 = 3e-3;

/// Measured largest relative difference between a stored envelope and its
/// recomputation on a different GPU architecture (Ada against Ampere): about
/// 1e-2. This exceeds [`RECON_TOL`].
///
/// Measured by the authors on NVIDIA RTX 6000 Ada and RTX A6000 GPUs,
/// float32 with TF32 off and matmul precision `highest`; the measurement is
/// not included in this repository. Other settings were not measured.
pub const MEASURED_CROSS_ARCHITECTURE_REL: f64 = 1e-2;

/// Largest envelope record read, in bytes (512 MiB).
pub const MAX_ENVELOPE_BYTES: u64 = 512 << 20;
/// Most blocks an envelope may have.
pub const MAX_BLOCKS: u64 = 4096;
/// Most neurons per block.
pub const MAX_NEURONS_PER_BLOCK: u64 = 1 << 20;
/// Most envelope values in one record (blocks times neurons per block).
pub const MAX_VALUES: u64 = 1 << 24;
/// Most scores [`tau_for`] accepts (`u32::MAX`).
pub const MAX_SCORES: u64 = 4_294_967_295;
/// Longest free-text label, in bytes.
pub const MAX_LABEL_BYTES: usize = 256;
/// Most free-form members in a device record (its `extra` map).
pub const MAX_EXTRA_KEYS: usize = 64;
/// Longest free-form key in a device record's `extra` member, in bytes.
pub const MAX_EXTRA_KEY_BYTES: usize = 64;
/// Deepest nesting of one free-form device value (0 for a scalar).
pub const MAX_DEVICE_EXTRA_DEPTH: usize = 8;
/// Largest canonical text of a device record's free-form members, in bytes
/// (64 KiB).
pub const MAX_DEVICE_EXTRA_BYTES: u64 = 64 << 10;

/// Everything that can go wrong.
///
/// Text taken from a document is escaped with
/// `selvedge_tensor::escape_for_terminal` before it appears in a message.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Arrays do not have the shape the operation needs.
    #[error("shape: {0}")]
    Shape(String),
    /// An input value is NaN or infinite.
    #[error("{what} at block {block}, neuron {neuron} is not finite")]
    NonFinite {
        /// Which input.
        what: &'static str,
        /// Block index.
        block: usize,
        /// In-block neuron index.
        neuron: usize,
    },
    /// An envelope value or census input is negative (or negative zero).
    #[error("{what} at block {block}, neuron {neuron} is negative")]
    Negative {
        /// Which value.
        what: &'static str,
        /// Block index.
        block: usize,
        /// In-block neuron index.
        neuron: usize,
    },
    /// A census column norm is exactly zero, so the stored envelope cannot
    /// be formed; recompute the envelope directly instead.
    #[error(
        "w_norm at block {block}, neuron {neuron} is zero; the stored envelope cannot be formed"
    )]
    ZeroWNorm {
        /// Block index.
        block: usize,
        /// In-block neuron index.
        neuron: usize,
    },
    /// No direct envelope value is positive, so the relative reconstruction
    /// difference has no entries to take a maximum over.
    #[error("no direct envelope value is positive; the relative difference is undefined")]
    NoPositiveDirect,
    /// A block's median envelope is zero, so its floor would be zero.
    #[error("the envelope median of block {block} is zero")]
    ZeroMedian {
        /// Block index.
        block: usize,
    },
    /// A denominator is not a positive, finite f32 after the cast.
    #[error("the denominator at block {block}, neuron {neuron} is {value} as an f32")]
    Denominator {
        /// Block index.
        block: usize,
        /// In-block neuron index.
        neuron: usize,
        /// The f32 value it became.
        value: f32,
    },
    /// The floor fraction is not positive and finite.
    #[error("delta_frac must be positive and finite")]
    DeltaFrac,
    /// A watchlist is invalid for the envelope's shape.
    #[error("watchlist: {0}")]
    Watchlist(String),
    /// A token's activations are invalid.
    #[error("activation: {0}")]
    Activation(String),
    /// A threshold cannot be computed from these scores and rate.
    #[error("threshold: {0}")]
    Threshold(String),
    /// A size or count is above one of the `MAX_*` limits.
    #[error("{what} is {value}, above the limit of {max}")]
    Limit {
        /// What was measured.
        what: &'static str,
        /// The value found.
        value: u64,
        /// The limit.
        max: u64,
    },
    /// A record is not a valid `selvedge.envelope/1` document.
    #[error("invalid envelope record: {0}")]
    Document(String),
    /// A string failed validation.
    #[error("invalid {what}: {reason}")]
    Text {
        /// Which kind of string.
        what: &'static str,
        /// Why it was refused.
        reason: &'static str,
    },
    /// An internal invariant failed: a bug in this crate, not bad input.
    #[error("internal error in selvedge-envelope: {0}")]
    Internal(&'static str),
}

/// Converts a `usize` to `u64`; lossless on every supported target.
fn to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Envelope>();
    assert_send_sync::<Denominators>();
    assert_send_sync::<Error>();
};

/// Compiles and runs the examples in `README.md` as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
