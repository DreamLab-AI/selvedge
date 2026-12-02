//! `selvedge-audit`: static statistics over the weights of a model file.
//!
//! The crate reads files through [`selvedge_tensor`] and computes three
//! scans that need no forward pass, no GPU and no machine-learning
//! framework:
//!
//! - [`delta`]: what changed between a declared base file and a candidate
//!   with the same tensor directory, tensor by tensor: changed rows and
//!   columns, a bound on the rank of the difference, its size and, when the
//!   changed submatrix is small, its singular values;
//! - [`adapter_summary`]: for a llama.cpp LoRA adapter GGUF, the rank,
//!   scale, norms and singular values of the update each target receives,
//!   computed without forming the full product;
//! - [`census`]: per-neuron norms and gate/up alignment for feed-forward
//!   blocks, with robust z-scores, rankings and an optional, expensive
//!   comparison of down-projection columns with the rows of an output
//!   embedding.
//!
//! Each returns a deterministic report that implements
//! [`serde::Serialize`] and [`std::fmt::Display`] (a compact rendering
//! with every file-derived name escaped for the terminal).
//!
//! # What these reports are
//!
//! They are measurements. They exist to direct a human reviewer's attention
//! to the tensors, rows and neurons that stand out on simple statistics.
//! They carry no verdict, and none should be read into them:
//!
//! - An unremarkable report shows nothing about the safety of a file. An
//!   edit can be built to look ordinary on every statistic computed here.
//! - A remarkable one shows only that a number is large. Ordinary training
//!   produces outliers too, and how often it does so for a given model
//!   family has to be measured on files you have reason to trust before
//!   any number here is relied on.
//! - Thresholds are the caller's. The crate ranks and reports z-scores and
//!   spectral statistics (see [`Spectrum`]); it never decides which of them
//!   matter, and none of them is a detector.
//!
//! The design these scans implement, and its limits, are described in
//! [`docs/audit-design.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/audit-design.md)
//! (steps 1 and 2 there; the steps that need activations are not here).
//!
//! # Example
//!
//! ```
//! use selvedge_audit::{census, CensusOptions};
//! use selvedge_tensor::TensorFile;
//!
//! // One feed-forward block in safetensors layout (rows first): four
//! // neurons over a two-wide embedding.
//! let gate = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5];
//! let up = [1.0f32, 0.0, 0.0, 1.0, 1.0, -1.0, 0.5, 0.5];
//! let down = [1.0f32, 0.0, 1.0, 9.0, 0.0, 1.0, 1.0, 0.0];
//! let header = br#"{"blk.0.ffn_gate.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[0,32]},"blk.0.ffn_up.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[32,64]},"blk.0.ffn_down.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[64,96]}}"#;
//! let mut bytes = u64::try_from(header.len())?.to_le_bytes().to_vec();
//! bytes.extend_from_slice(header);
//! for v in gate.iter().chain(&up).chain(&down) {
//!     bytes.extend_from_slice(&v.to_le_bytes());
//! }
//! let file = TensorFile::from_bytes(bytes)?;
//!
//! let report = census(&file, &CensusOptions::default())?;
//! let block = &report.blocks[0];
//! assert_eq!((block.neurons, block.n_embd), (4, 2));
//! // Neuron 3's down column, (9, 0), is the largest.
//! let down = block.score(selvedge_audit::Score::DownNorm).ok_or("no score")?;
//! assert_eq!(down.top[0].index, 3);
//! println!("{report}");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Memory and cost
//!
//! No scan holds a whole model. [`delta`] reads one row of each file at a
//! time; [`census`] reads one row at a time and keeps a few `f64` values
//! per neuron; [`adapter_summary`] decodes the two factors of one target at
//! a time. Each module documents its peak memory and running cost.
//!
//! # Hostile input
//!
//! Model files are untrusted. Shapes are checked before use, every
//! allocation that depends on the file is fallible or capped, and the scans
//! report tensors they cannot interpret instead of failing on them. No
//! input makes a scan panic. Non-finite stored values (NaN, infinity) are
//! counted and excluded from norms and distributions rather than allowed to
//! poison them.

mod adapter;
mod census;
mod delta;
mod spectral;
mod stats;

pub use adapter::{
    adapter_summary, AdapterOptions, AdapterReport, AdapterTarget, Alpha, Orientation, ScaleRule,
    SkipReason, SkippedTarget, UpdateNorms, ADAPTER_ALPHA_KEY, MAX_ADAPTER_RANK,
    MAX_FACTOR_ELEMENTS,
};
pub use census::{
    alignment_cost, census, Alignment, AlignmentOptions, BlockCensus, BlockSelection, Candidates,
    CensusOptions, CensusReport, FfnTensors, NeuronAlignment, RankedNeuron, Score, ScoreSummary,
    SkippedBlock, MAX_ALIGNMENT_CANDIDATES, MAX_THREADS,
};
pub use delta::{
    delta, DeltaDetail, DeltaOptions, DeltaReport, Layout, MatrixDelta, Mismatch, RowBytesDelta,
    TensorDelta, MAX_DELTA_SPECTRAL_CELLS,
};
pub use spectral::{Spectrum, MAX_SPECTRAL_DIM};
pub use stats::{Distribution, Ranked, ZScale};

/// Largest number of entries in any top-K ranking. Larger requests are
/// clamped to this, and the report records the value used.
pub const MAX_TOP_K: usize = 1024;

/// Largest number of indices listed in any capped list (changed rows,
/// changed columns, non-finite neurons). Counts are always exact; only the
/// lists are capped. Larger requests are clamped to this.
pub const MAX_LISTED: usize = 65_536;

/// What can stop a scan.
///
/// Problems with individual tensors are reported inside the scan's report,
/// not as errors. Messages can go straight to a terminal: names from files are shown
/// with Rust's debug escaping.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The tensor reader failed on something it should have been able to
    /// read.
    #[error(transparent)]
    Tensor(#[from] selvedge_tensor::Error),
    /// A tensor the caller named is not in the file.
    #[error("tensor {0:?} is not in the file")]
    MissingTensor(String),
    /// A tensor the caller named has a shape the scan cannot use.
    #[error("tensor {name:?}: {reason}")]
    Shape {
        /// The tensor.
        name: String,
        /// What is wrong with its shape.
        reason: String,
    },
    /// An option is outside what the scan accepts.
    #[error("invalid option: {0}")]
    InvalidOption(String),
    /// A worker thread ended without a result.
    #[error("a worker thread failed: {0}")]
    Thread(&'static str),
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DeltaReport>();
    assert_send_sync::<AdapterReport>();
    assert_send_sync::<CensusReport>();
    assert_send_sync::<Error>();
};

/// Compiles and runs the examples in `README.md` as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
