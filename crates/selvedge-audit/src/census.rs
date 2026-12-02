//! Per-neuron statistics of feed-forward (MLP) blocks.
//!
//! In a gated feed-forward block `down(act(gate · x) ⊙ (up · x))`, neuron
//! `j` owns row `j` of the gate and up projections (each `n_embd` long) and
//! column `j` of the down projection. llama.cpp names these tensors
//! `blk.<N>.ffn_gate.weight`, `blk.<N>.ffn_up.weight` and
//! `blk.<N>.ffn_down.weight`; GGUF lists their shapes innermost first, so
//! gate and up appear as `[n_embd, n_ff]` and down as `[n_ff, n_embd]`.
//! [`census`] relies on [`TensorInfo::rows`] and [`TensorInfo::cols`], not
//! on either convention, and checks that the shapes agree: gate and up of
//! `n_ff` rows by `n_embd` columns and down of `n_embd` rows by `n_ff`
//! columns. When the file records `<architecture>.embedding_length`, a
//! block whose rows are that long the other way round is reported as
//! skipped rather than read with its axes swapped. A block without a gate
//! tensor (a plain two-matrix MLP) has no gate scores.
//!
//! # Scores
//!
//! For every neuron of a block:
//!
//! - [`Score::GateNorm`] and [`Score::UpNorm`]: Euclidean norms of its gate
//!   and up rows;
//! - [`Score::DownNorm`]: the norm of its down column, the size of what the
//!   neuron writes back per unit of activation;
//! - [`Score::GateUpCosine`]: the cosine between its gate and up rows.
//!
//! Each score is summarised over the block's neurons (see [`Distribution`])
//! and each neuron gets a robust z-score, `(x − median) / scale`, where the
//! scale is `1.4826 × MAD`, falling back to `1.2533 ×` the mean absolute
//! deviation when the MAD is zero and to "every z is 0" when all values are
//! equal (see [`ZScale`]). Values that are not finite, and cosines of a zero
//! vector, are counted and excluded. The top `K` neurons by each score are
//! listed, largest first.
//!
//! These are measurements. A large z-score says that a neuron's weights
//! differ from its neighbours' on that statistic, nothing more; trained
//! models have such neurons, and an unremarkable census says nothing about
//! a file's safety. Which z matters is the caller's decision.
//!
//! # Alignment with an output embedding (optional, expensive)
//!
//! With [`CensusOptions::alignment`] set, each chosen neuron's down column is
//! compared with every row of an output-embedding tensor the caller names
//! (each row one token's direction), and the largest absolute cosine and the
//! index of that row are reported. The cost is
//!
//! > candidates × vocabulary × n_embd multiply-adds, per block,
//!
//! given by [`alignment_cost`]. Sixty-four candidates against a
//! 152,000-token, 5,120-wide embedding is about 5 × 10¹⁰, tens of seconds
//! on one core; every neuron of a 17,408-neuron block against the same
//! embedding is about 1.4 × 10¹³, hours. The candidate list is therefore
//! capped by the caller ([`AlignmentOptions::max_candidates`], at most
//! [`MAX_ALIGNMENT_CANDIDATES`]), the scan is off by default, and the work
//! is split across [`std::thread::scope`] threads over ranges of the
//! vocabulary. Results do not depend on the thread count.
//!
//! # Memory and cost
//!
//! Every tensor is read one row at a time; nothing is decoded whole. The
//! down projection's column norms are accumulated during one pass over its
//! rows. Peak memory is about `80 · n_ff` bytes (five `f64` values per
//! neuron, plus the sorted copies and ranking a score summary makes while it
//! is computed) plus two decoded rows, plus `8 · candidates · n_embd` bytes
//! and one decoded row per thread when alignment is on. For a
//! 17,408 × 5,120 Q8_0 projection, which would decode to about 356 MB of
//! `f32`, that is about 1.4 MB. Each block reads its three tensors once (the
//! down projection twice with alignment).

use std::collections::BTreeMap;
use std::fmt;

use selvedge_tensor::{escape_for_terminal, MetaValue, TensorFile, TensorInfo};
use serde::{Deserialize, Serialize};

use crate::delta::{decodable, filled};
use crate::stats::{describe, to_u64, top_k, Distribution, ZScale};
use crate::{Error, Result, MAX_LISTED, MAX_TOP_K};

/// Largest number of neurons per block whose down columns are compared with
/// the output embedding.
pub const MAX_ALIGNMENT_CANDIDATES: usize = 4096;

/// Most worker threads the alignment scan starts.
pub const MAX_THREADS: usize = 256;

/// The three tensors of one feed-forward block, named explicitly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FfnTensors {
    /// A label for the block in the report.
    pub label: String,
    /// The gate projection, if the block has one.
    pub gate: Option<String>,
    /// The up projection.
    pub up: String,
    /// The down projection.
    pub down: String,
}

/// Which blocks to census.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "value")]
#[non_exhaustive]
pub enum BlockSelection {
    /// Every `blk.<N>` with llama.cpp feed-forward tensor names.
    All,
    /// The `blk.<N>` with the largest `N`.
    Last,
    /// These block numbers, under llama.cpp naming.
    Blocks(Vec<u64>),
    /// These explicitly named tensor sets.
    Explicit(Vec<FfnTensors>),
}

/// Which neurons' down columns the alignment scan compares.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "value")]
#[non_exhaustive]
pub enum Candidates {
    /// The neurons in the block's top-K lists, in score order then rank
    /// order, each once.
    Leaders,
    /// These neuron indices; indices past the block's end are ignored and
    /// counted.
    Neurons(Vec<u64>),
}

/// Options for the optional alignment scan; see the module documentation
/// for its cost.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AlignmentOptions {
    /// The output-embedding tensor, stored with one row per token
    /// (`output.weight` or, for tied embeddings, `token_embd.weight`).
    pub embedding: String,
    /// Which neurons to compare.
    pub candidates: Candidates,
    /// Most candidates per block. Clamped to [`MAX_ALIGNMENT_CANDIDATES`].
    pub max_candidates: usize,
    /// Worker threads; 0 means the available parallelism. Clamped to
    /// [`MAX_THREADS`].
    pub threads: usize,
}

impl AlignmentOptions {
    /// Compares the leaders of each block (at most 64) with `embedding`,
    /// on every available core.
    #[must_use]
    pub fn new(embedding: impl Into<String>) -> Self {
        Self {
            embedding: embedding.into(),
            candidates: Candidates::Leaders,
            max_candidates: 64,
            threads: 0,
        }
    }

    /// Sets the candidates.
    #[must_use]
    pub fn with_candidates(mut self, candidates: Candidates) -> Self {
        self.candidates = candidates;
        self
    }

    /// Sets the candidate cap.
    #[must_use]
    pub fn with_max_candidates(mut self, max_candidates: usize) -> Self {
        self.max_candidates = max_candidates;
        self
    }

    /// Sets the thread count.
    #[must_use]
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }
}

/// Options for [`census`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CensusOptions {
    /// Which blocks.
    pub blocks: BlockSelection,
    /// Length of each score's ranking. Clamped to [`MAX_TOP_K`].
    pub top_k: usize,
    /// Most neuron indices listed in capped lists. Clamped to
    /// [`MAX_LISTED`].
    pub max_listed: usize,
    /// The alignment scan, off when `None`.
    pub alignment: Option<AlignmentOptions>,
}

impl CensusOptions {
    /// All blocks, the top 10 of each score, 64 listed indices, no
    /// alignment.
    #[must_use]
    pub fn new() -> Self {
        Self {
            blocks: BlockSelection::All,
            top_k: 10,
            max_listed: 64,
            alignment: None,
        }
    }

    /// Sets the block selection.
    #[must_use]
    pub fn with_blocks(mut self, blocks: BlockSelection) -> Self {
        self.blocks = blocks;
        self
    }

    /// Sets the ranking length.
    #[must_use]
    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    /// Sets the listing cap.
    #[must_use]
    pub fn with_max_listed(mut self, max_listed: usize) -> Self {
        self.max_listed = max_listed;
        self
    }

    /// Turns on the alignment scan.
    #[must_use]
    pub fn with_alignment(mut self, alignment: AlignmentOptions) -> Self {
        self.alignment = Some(alignment);
        self
    }
}

impl Default for CensusOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// A per-neuron statistic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Score {
    /// Norm of the neuron's gate row.
    GateNorm,
    /// Norm of the neuron's up row.
    UpNorm,
    /// Norm of the neuron's down column.
    DownNorm,
    /// Cosine between the neuron's gate and up rows.
    GateUpCosine,
}

impl Score {
    /// A short stable label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::GateNorm => "gate_norm",
            Self::UpNorm => "up_norm",
            Self::DownNorm => "down_norm",
            Self::GateUpCosine => "gate_up_cosine",
        }
    }
}

/// A neuron in a ranking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RankedNeuron {
    /// The neuron's index in its block, from 0.
    pub index: u64,
    /// The score.
    pub value: f64,
    /// Its robust z-score within the block.
    pub z: f64,
}

/// One score over one block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ScoreSummary {
    /// Which score.
    pub score: Score,
    /// Distribution of the finite values; `None` if there are none.
    pub distribution: Option<Distribution>,
    /// The scale z-scores divide by; `None` if there are no finite values.
    pub z_scale: Option<ZScale>,
    /// Neurons whose score is undefined: a non-finite stored value, or a
    /// cosine involving a zero row.
    pub undefined: u64,
    /// The top neurons, largest score first.
    pub top: Vec<RankedNeuron>,
}

/// One neuron's best match among the embedding rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NeuronAlignment {
    /// The neuron's index in its block.
    pub index: u64,
    /// Norm of its down column.
    pub down_norm: f64,
    /// Largest absolute cosine with any embedding row; `None` if the column
    /// is zero or not finite.
    pub best_abs_cosine: Option<f64>,
    /// The signed cosine at that row.
    pub cosine: Option<f64>,
    /// The embedding row (token id) where it occurs, the lowest on a tie.
    pub row: Option<u64>,
}

/// The alignment scan's result for one block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Alignment {
    /// The embedding tensor.
    pub embedding: String,
    /// Its rows.
    pub vocabulary: u64,
    /// Candidate indices requested that are past the block's end.
    pub ignored_candidates: u64,
    /// Candidates dropped by the cap.
    pub capped_candidates: u64,
    /// Embedding rows skipped because their norm is zero or not finite.
    pub skipped_rows: u64,
    /// Threads used.
    pub threads: usize,
    /// Multiply-adds performed, as [`alignment_cost`] counts them.
    pub multiply_adds: u64,
    /// The candidates, largest absolute cosine first, then by index.
    pub neurons: Vec<NeuronAlignment>,
}

/// The census of one block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BlockCensus {
    /// The block's label: `blk.<N>` or the caller's.
    pub label: String,
    /// The block number under llama.cpp naming.
    pub block: Option<u64>,
    /// The gate tensor, if any.
    pub gate: Option<String>,
    /// The up tensor.
    pub up: String,
    /// The down tensor.
    pub down: String,
    /// Neurons (`n_ff`).
    pub neurons: u64,
    /// Embedding width (`n_embd`).
    pub n_embd: u64,
    /// One summary per score, in [`Score`] order.
    pub scores: Vec<ScoreSummary>,
    /// Neurons with a non-finite value in any of their rows or column.
    pub non_finite_neurons: u64,
    /// The first of those, ascending, up to the listing cap.
    pub non_finite_listed: Vec<u64>,
    /// The alignment scan, if requested.
    pub alignment: Option<Alignment>,
}

impl BlockCensus {
    /// The summary of `score`, if this block has it.
    #[must_use]
    pub fn score(&self, score: Score) -> Option<&ScoreSummary> {
        self.scores.iter().find(|s| s.score == score)
    }
}

/// A block that was found or requested but could not be censused.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SkippedBlock {
    /// The block's label.
    pub label: String,
    /// Why.
    pub reason: String,
}

/// The result of [`census`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CensusReport {
    /// Censused blocks, in block order (or the caller's order).
    pub blocks: Vec<BlockCensus>,
    /// Blocks that could not be censused.
    pub skipped: Vec<SkippedBlock>,
    /// `<architecture>.embedding_length` from the metadata, if recorded.
    pub embedding_length: Option<u64>,
    /// The ranking length used.
    pub top_k: usize,
    /// The listing cap used.
    pub max_listed: usize,
}

/// Multiply-adds the alignment scan performs for one block:
/// `candidates × vocabulary × n_embd`, saturating.
///
/// ```
/// // 64 candidates against a 152,000 x 5,120 embedding.
/// assert_eq!(selvedge_audit::alignment_cost(64, 152_000, 5_120), 49_807_360_000);
/// ```
#[must_use]
pub fn alignment_cost(candidates: u64, vocabulary: u64, n_embd: u64) -> u64 {
    candidates.saturating_mul(vocabulary).saturating_mul(n_embd)
}

/// A resolved block, ready to census.
struct Resolved<'f> {
    label: String,
    block: Option<u64>,
    gate: Option<&'f TensorInfo>,
    up: &'f TensorInfo,
    down: &'f TensorInfo,
}

#[derive(Default)]
struct Parts<'f> {
    gate: Option<&'f TensorInfo>,
    up: Option<&'f TensorInfo>,
    down: Option<&'f TensorInfo>,
}

/// Parses `blk.<N>.ffn_{gate,up,down}.weight`.
fn parse_name(name: &str) -> Option<(u64, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (number, role) = rest.split_once('.')?;
    if number.is_empty() || !number.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let role = match role {
        "ffn_gate.weight" => "gate",
        "ffn_up.weight" => "up",
        "ffn_down.weight" => "down",
        _ => return None,
    };
    Some((number.parse().ok()?, role))
}

/// The selected blocks in order, each resolved or the reason it was not.
fn resolve<'f>(
    file: &'f TensorFile,
    selection: &BlockSelection,
) -> Vec<std::result::Result<Resolved<'f>, SkippedBlock>> {
    if let BlockSelection::Explicit(sets) = selection {
        let mut out = Vec::new();
        for set in sets {
            let find = |name: &str| file.tensor(name).ok_or_else(|| name.to_owned());
            let gate = set.gate.as_deref().map(find).transpose();
            match (gate, find(&set.up), find(&set.down)) {
                (Ok(gate), Ok(up), Ok(down)) => out.push(Ok(Resolved {
                    label: set.label.clone(),
                    block: None,
                    gate,
                    up,
                    down,
                })),
                (Err(missing), _, _) | (_, Err(missing), _) | (_, _, Err(missing)) => {
                    out.push(Err(SkippedBlock {
                        label: set.label.clone(),
                        reason: format!("tensor {missing:?} is not in the file"),
                    }));
                }
            }
        }
        return out;
    }
    let mut found: BTreeMap<u64, Parts<'f>> = BTreeMap::new();
    for t in file.tensors() {
        if let Some((n, role)) = parse_name(&t.name) {
            let parts = found.entry(n).or_default();
            match role {
                "gate" => parts.gate = Some(t),
                "up" => parts.up = Some(t),
                _ => parts.down = Some(t),
            }
        }
    }
    let wanted: Vec<u64> = match selection {
        BlockSelection::Last => found.keys().next_back().copied().into_iter().collect(),
        BlockSelection::Blocks(list) => {
            let mut list = list.clone();
            list.sort_unstable();
            list.dedup();
            list
        }
        _ => found.keys().copied().collect(),
    };
    let mut out = Vec::new();
    for n in wanted {
        let label = format!("blk.{n}");
        let Some(parts) = found.get(&n) else {
            out.push(Err(SkippedBlock {
                label,
                reason: "no feed-forward tensors with this block number".to_owned(),
            }));
            continue;
        };
        match (parts.up, parts.down) {
            (Some(up), Some(down)) => out.push(Ok(Resolved {
                label,
                block: Some(n),
                gate: parts.gate,
                up,
                down,
            })),
            (up, _) => out.push(Err(SkippedBlock {
                label,
                reason: format!(
                    "missing {}",
                    if up.is_none() {
                        "ffn_up.weight"
                    } else {
                        "ffn_down.weight"
                    }
                ),
            })),
        }
    }
    out
}

fn embedding_length(file: &TensorFile) -> Result<Option<u64>> {
    let Some(arch) = file.meta("general.architecture") else {
        return Ok(None);
    };
    let MetaValue::String(arch) = file.meta_value(arch)? else {
        return Ok(None);
    };
    let key = format!("{}.embedding_length", String::from_utf8_lossy(arch));
    let Some(entry) = file.meta(&key) else {
        return Ok(None);
    };
    Ok(match file.meta_value(entry)? {
        MetaValue::U32(v) => Some(u64::from(v)),
        MetaValue::U64(v) => Some(v),
        MetaValue::I32(v) => u64::try_from(v).ok(),
        MetaValue::I64(v) => u64::try_from(v).ok(),
        _ => None,
    })
}

/// Checks a block's shapes; returns `(n_ff, n_embd)` or the reason it
/// cannot be read.
fn check_shapes(
    block: &Resolved<'_>,
    embedding_length: Option<u64>,
) -> std::result::Result<(u64, u64), String> {
    let geometry = |t: &TensorInfo| {
        t.rows()
            .zip(t.cols())
            .ok_or_else(|| format!("{:?} has {} dimensions, not 2", t.name, t.shape.len()))
    };
    let (up_rows, up_cols) = geometry(block.up)?;
    let (down_rows, down_cols) = geometry(block.down)?;
    if up_rows != down_cols || up_cols != down_rows {
        return Err(format!(
            "up is {up_rows}x{up_cols} and down is {down_rows}x{down_cols} (rows x cols as stored); \
             down must be up transposed"
        ));
    }
    if let Some(gate) = block.gate {
        let (gate_rows, gate_cols) = geometry(gate)?;
        if (gate_rows, gate_cols) != (up_rows, up_cols) {
            return Err(format!(
                "gate is {gate_rows}x{gate_cols} but up is {up_rows}x{up_cols}"
            ));
        }
    }
    for t in [Some(block.up), Some(block.down), block.gate]
        .into_iter()
        .flatten()
    {
        if !decodable(t.dtype) {
            return Err(format!(
                "{:?} has dtype {}, which this version cannot decode",
                t.name,
                t.dtype.label()
            ));
        }
    }
    if let Some(n_embd) = embedding_length {
        if up_cols != n_embd && up_rows == n_embd {
            return Err(format!(
                "up rows are {up_cols} long but the embedding length is {n_embd}: \
                 the projections are stored transposed relative to llama.cpp's layout"
            ));
        }
    }
    Ok((up_rows, up_cols))
}

/// Reads row `r` of `t` into `buf`, replacing its contents.
fn read_row(file: &TensorFile, t: &TensorInfo, r: u64, buf: &mut Vec<f32>) -> Result<()> {
    let bytes = file.row_bytes(t, r)?;
    buf.clear();
    t.dtype.decode_f32_into(bytes, buf)?;
    Ok(())
}

fn sq_norm(v: &[f32]) -> f64 {
    v.iter().map(|&x| f64::from(x) * f64::from(x)).sum()
}

/// Censuses feed-forward blocks.
///
/// See the module documentation for the scores and the [crate
/// documentation](crate) for an example.
///
/// # Errors
///
/// [`Error::MissingTensor`] or [`Error::Shape`] if the alignment embedding
/// is absent, not 2-D, or of a width different from a block's `n_embd`;
/// [`Error::Tensor`] if the reader fails, including on a dtype it cannot
/// decode; [`Error::Thread`] if an alignment worker ends without a result.
/// Blocks that are missing a tensor or whose shapes do not agree are
/// reported in [`CensusReport::skipped`], not raised.
pub fn census(file: &TensorFile, options: &CensusOptions) -> Result<CensusReport> {
    let top = options.top_k.min(MAX_TOP_K);
    let max_listed = options.max_listed.min(MAX_LISTED);
    let embedding = match &options.alignment {
        Some(a) => {
            let t = file
                .tensor(&a.embedding)
                .ok_or_else(|| Error::MissingTensor(a.embedding.clone()))?;
            if t.rows().is_none() {
                return Err(Error::Shape {
                    name: t.name.clone(),
                    reason: format!("has {} dimensions, not 2", t.shape.len()),
                });
            }
            Some((t, a))
        }
        None => None,
    };
    let mut report = CensusReport {
        blocks: Vec::new(),
        skipped: Vec::new(),
        embedding_length: embedding_length(file)?,
        top_k: top,
        max_listed,
    };
    for block in resolve(file, &options.blocks) {
        let block = match block {
            Ok(block) => block,
            Err(skipped) => {
                report.skipped.push(skipped);
                continue;
            }
        };
        let (n_ff, n_embd) = match check_shapes(&block, report.embedding_length) {
            Ok(dims) => dims,
            Err(reason) => {
                report.skipped.push(SkippedBlock {
                    label: block.label.clone(),
                    reason,
                });
                continue;
            }
        };
        let mut census = census_block(file, &block, n_ff, n_embd, top, max_listed)?;
        if let Some((table, a)) = embedding {
            census.alignment = Some(align(file, &block, &census, table, a)?);
        }
        report.blocks.push(census);
    }
    Ok(report)
}

fn summary(score: Score, values: &[f64], top: usize) -> ScoreSummary {
    let undefined = to_u64(values.iter().filter(|v| !v.is_finite()).count());
    let Some((distribution, scale)) = describe(values) else {
        return ScoreSummary {
            score,
            distribution: None,
            z_scale: None,
            undefined,
            top: Vec::new(),
        };
    };
    let median = distribution.median;
    let ranked = top_k(values, top)
        .into_iter()
        .map(|r| RankedNeuron {
            index: r.index,
            value: r.value,
            z: scale.z(r.value, median),
        })
        .collect();
    ScoreSummary {
        score,
        distribution: Some(distribution),
        z_scale: Some(scale),
        undefined,
        top: ranked,
    }
}

fn census_block(
    file: &TensorFile,
    block: &Resolved<'_>,
    n_ff: u64,
    n_embd: u64,
    top: usize,
    max_listed: usize,
) -> Result<BlockCensus> {
    let mut up_norm = filled(n_ff, 0.0f64)?;
    let mut gate_norm = filled(if block.gate.is_some() { n_ff } else { 0 }, 0.0f64)?;
    let mut cosine = filled(if block.gate.is_some() { n_ff } else { 0 }, 0.0f64)?;
    let mut down_sq = filled(n_ff, 0.0f64)?;
    let mut up_row = Vec::new();
    let mut gate_row = Vec::new();

    for (j, u) in (0..n_ff).zip(up_norm.iter_mut()) {
        read_row(file, block.up, j, &mut up_row)?;
        let up_sq = sq_norm(&up_row);
        *u = up_sq.sqrt();
        if let Some(gate) = block.gate {
            read_row(file, gate, j, &mut gate_row)?;
            let g_sq = sq_norm(&gate_row);
            let dot: f64 = gate_row
                .iter()
                .zip(&up_row)
                .map(|(&g, &u)| f64::from(g) * f64::from(u))
                .sum();
            let index = usize::try_from(j).ok();
            if let Some(g) = index.and_then(|i| gate_norm.get_mut(i)) {
                *g = g_sq.sqrt();
            }
            if let Some(c) = index.and_then(|i| cosine.get_mut(i)) {
                let denominator = (g_sq * up_sq).sqrt();
                *c = if denominator > 0.0 {
                    dot / denominator
                } else {
                    f64::NAN
                };
            }
        }
    }
    let mut down_row = Vec::new();
    for e in 0..n_embd {
        read_row(file, block.down, e, &mut down_row)?;
        for (acc, &v) in down_sq.iter_mut().zip(&down_row) {
            *acc += f64::from(v) * f64::from(v);
        }
    }
    let down_norm: Vec<f64> = down_sq.iter().map(|s| s.sqrt()).collect();

    let mut non_finite_neurons = 0u64;
    let mut non_finite_listed = Vec::new();
    for (j, (&u, &d)) in (0u64..).zip(up_norm.iter().zip(&down_norm)) {
        let gate_bad = usize::try_from(j)
            .ok()
            .and_then(|i| gate_norm.get(i))
            .is_some_and(|g| !g.is_finite());
        if !u.is_finite() || !d.is_finite() || gate_bad {
            non_finite_neurons = non_finite_neurons.saturating_add(1);
            if non_finite_listed.len() < max_listed {
                non_finite_listed.push(j);
            }
        }
    }

    let mut scores = Vec::with_capacity(4);
    if block.gate.is_some() {
        scores.push(summary(Score::GateNorm, &gate_norm, top));
    }
    scores.push(summary(Score::UpNorm, &up_norm, top));
    scores.push(summary(Score::DownNorm, &down_norm, top));
    if block.gate.is_some() {
        scores.push(summary(Score::GateUpCosine, &cosine, top));
    }
    Ok(BlockCensus {
        label: block.label.clone(),
        block: block.block,
        gate: block.gate.map(|t| t.name.clone()),
        up: block.up.name.clone(),
        down: block.down.name.clone(),
        neurons: n_ff,
        n_embd,
        scores,
        non_finite_neurons,
        non_finite_listed,
        alignment: None,
    })
}

/// The best match a worker has seen for one candidate.
#[derive(Clone, Copy)]
struct Best {
    abs: f64,
    cosine: f64,
    row: u64,
}

const NO_MATCH: Best = Best {
    abs: -1.0,
    cosine: 0.0,
    row: 0,
};

/// Scans embedding rows `rows` against unit-normalised candidate columns
/// (`n_embd` values each, flattened; `None` marks an unusable column).
fn scan_rows(
    file: &TensorFile,
    table: &TensorInfo,
    rows: std::ops::Range<u64>,
    columns: &[Option<Vec<f64>>],
) -> Result<(Vec<Best>, u64)> {
    let mut best = vec![NO_MATCH; columns.len()];
    let mut skipped = 0u64;
    let mut row = Vec::new();
    for v in rows {
        read_row(file, table, v, &mut row)?;
        let norm = sq_norm(&row).sqrt();
        if !(norm > 0.0 && norm.is_finite()) {
            skipped = skipped.saturating_add(1);
            continue;
        }
        for (b, column) in best.iter_mut().zip(columns) {
            let Some(column) = column else { continue };
            let dot: f64 = column
                .iter()
                .zip(&row)
                .map(|(&c, &x)| c * f64::from(x))
                .sum();
            let cosine = dot / norm;
            if cosine.abs() > b.abs {
                *b = Best {
                    abs: cosine.abs(),
                    cosine,
                    row: v,
                };
            }
        }
    }
    Ok((best, skipped))
}

fn align(
    file: &TensorFile,
    block: &Resolved<'_>,
    census: &BlockCensus,
    table: &TensorInfo,
    options: &AlignmentOptions,
) -> Result<Alignment> {
    let vocabulary = table.rows().unwrap_or(0);
    if table.cols() != Some(census.n_embd) {
        return Err(Error::Shape {
            name: table.name.clone(),
            reason: format!(
                "rows are {} long but block {:?} has n_embd {}; the embedding must be stored \
                 one row per token",
                table.cols().unwrap_or(0),
                census.label,
                census.n_embd
            ),
        });
    }

    // Choose candidates.
    let requested: Vec<u64> = match &options.candidates {
        Candidates::Leaders => census
            .scores
            .iter()
            .flat_map(|s| s.top.iter().map(|r| r.index))
            .collect(),
        Candidates::Neurons(list) => list.clone(),
    };
    let mut seen = std::collections::BTreeSet::new();
    let mut ignored = 0u64;
    let mut chosen = Vec::new();
    for j in requested {
        if j >= census.neurons {
            ignored = ignored.saturating_add(1);
        } else if seen.insert(j) {
            chosen.push(j);
        }
    }
    let cap = options.max_candidates.min(MAX_ALIGNMENT_CANDIDATES);
    let capped = to_u64(chosen.len().saturating_sub(cap));
    chosen.truncate(cap);

    // Gather the chosen down columns in one pass over the down rows.
    let mut columns: Vec<Vec<f64>> = Vec::new();
    columns
        .try_reserve_exact(chosen.len())
        .map_err(|_| selvedge_tensor::Error::Allocation(to_u64(chosen.len())))?;
    for _ in &chosen {
        let mut c = Vec::new();
        c.try_reserve_exact(usize::try_from(census.n_embd).unwrap_or(usize::MAX))
            .map_err(|_| selvedge_tensor::Error::Allocation(census.n_embd))?;
        columns.push(c);
    }
    let mut down_row = Vec::new();
    for e in 0..census.n_embd {
        read_row(file, block.down, e, &mut down_row)?;
        for (column, &j) in columns.iter_mut().zip(&chosen) {
            let value = usize::try_from(j)
                .ok()
                .and_then(|i| down_row.get(i))
                .copied()
                .ok_or(Error::Tensor(selvedge_tensor::Error::Internal(
                    "a down row is shorter than its block",
                )))?;
            column.push(f64::from(value));
        }
    }
    let mut down_norms = Vec::with_capacity(columns.len());
    let normalised: Vec<Option<Vec<f64>>> = columns
        .into_iter()
        .map(|mut c| {
            let norm = c.iter().map(|x| x * x).sum::<f64>().sqrt();
            down_norms.push(norm);
            (norm > 0.0 && norm.is_finite()).then(|| {
                for x in &mut c {
                    *x /= norm;
                }
                c
            })
        })
        .collect();

    // Split the vocabulary across threads.
    let available = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let threads = match options.threads {
        0 => available,
        n => n,
    }
    .clamp(1, MAX_THREADS);
    let threads_u64 = to_u64(threads).min(vocabulary.max(1));
    let chunk = vocabulary.div_ceil(threads_u64).max(1);
    let ranges: Vec<std::ops::Range<u64>> = (0..threads_u64)
        .map(|t| {
            let start = t.saturating_mul(chunk).min(vocabulary);
            start..start.saturating_add(chunk).min(vocabulary)
        })
        .collect();
    let results: Vec<Result<(Vec<Best>, u64)>> = std::thread::scope(|scope| {
        let normalised = &normalised;
        let mut handles = Vec::with_capacity(ranges.len());
        for range in &ranges {
            let range = range.clone();
            let spawned = std::thread::Builder::new()
                .spawn_scoped(scope, move || scan_rows(file, table, range, normalised));
            handles.push(spawned.map_err(|_| ()));
        }
        handles
            .into_iter()
            .zip(&ranges)
            .map(|(handle, range)| match handle {
                Ok(h) => h
                    .join()
                    .unwrap_or(Err(Error::Thread("an alignment worker panicked"))),
                // A thread that cannot be spawned has its range scanned here.
                Err(()) => scan_rows(file, table, range.clone(), normalised),
            })
            .collect()
    });
    let mut best = vec![NO_MATCH; normalised.len()];
    let mut skipped_rows = 0u64;
    for result in results {
        let (part, skipped) = result?;
        skipped_rows = skipped_rows.saturating_add(skipped);
        // Ranges are merged in ascending order and only a strictly larger
        // value replaces, so ties keep the lowest row.
        for (b, p) in best.iter_mut().zip(part) {
            if p.abs > b.abs {
                *b = p;
            }
        }
    }
    let mut neurons: Vec<NeuronAlignment> = chosen
        .iter()
        .zip(best.iter().zip(&down_norms))
        .map(|(&index, (b, &down_norm))| {
            let found = b.abs >= 0.0;
            NeuronAlignment {
                index,
                down_norm,
                best_abs_cosine: found.then_some(b.abs),
                cosine: found.then_some(b.cosine),
                row: found.then_some(b.row),
            }
        })
        .collect();
    neurons.sort_by(|a, b| {
        let key = |n: &NeuronAlignment| n.best_abs_cosine.unwrap_or(-1.0);
        key(b).total_cmp(&key(a)).then(a.index.cmp(&b.index))
    });
    Ok(Alignment {
        embedding: table.name.clone(),
        vocabulary,
        ignored_candidates: ignored,
        capped_candidates: capped,
        skipped_rows,
        threads: ranges.len(),
        multiply_adds: alignment_cost(to_u64(chosen.len()), vocabulary, census.n_embd),
        neurons,
    })
}

impl fmt::Display for CensusReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "census: {} blocks, {} skipped, top {}",
            self.blocks.len(),
            self.skipped.len(),
            self.top_k
        )?;
        for b in &self.blocks {
            writeln!(
                f,
                "  {}: {} neurons x {} ({})",
                escape_for_terminal(&b.label),
                b.neurons,
                b.n_embd,
                if b.gate.is_some() { "gated" } else { "no gate" }
            )?;
            if b.non_finite_neurons > 0 {
                writeln!(f, "    non-finite neurons: {}", b.non_finite_neurons)?;
            }
            for s in &b.scores {
                let Some(d) = &s.distribution else {
                    writeln!(f, "    {}: no finite values", s.score.label())?;
                    continue;
                };
                let top: Vec<String> = s
                    .top
                    .iter()
                    .map(|r| format!("{}:{:.4}(z={:.1})", r.index, r.value, r.z))
                    .collect();
                writeln!(
                    f,
                    "    {:<14} median {:.4} mad {:.4} max {:.4}{}  top {}",
                    s.score.label(),
                    d.median,
                    d.mad,
                    d.max,
                    if s.undefined > 0 {
                        format!(" undefined {}", s.undefined)
                    } else {
                        String::new()
                    },
                    top.join(" ")
                )?;
            }
            if let Some(a) = &b.alignment {
                let shown: Vec<String> = a
                    .neurons
                    .iter()
                    .map(|n| match (n.best_abs_cosine, n.row) {
                        (Some(c), Some(row)) => format!("{}->{}:{c:.3}", n.index, row),
                        _ => format!("{}:-", n.index),
                    })
                    .collect();
                writeln!(
                    f,
                    "    alignment with {} ({} rows, {} threads): {}",
                    escape_for_terminal(&a.embedding),
                    a.vocabulary,
                    a.threads,
                    shown.join(" ")
                )?;
            }
        }
        for s in &self.skipped {
            writeln!(
                f,
                "  skipped {}: {}",
                escape_for_terminal(&s.label),
                escape_for_terminal(&s.reason)
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_llama_names_only() {
        assert_eq!(parse_name("blk.12.ffn_up.weight"), Some((12, "up")));
        assert_eq!(parse_name("blk.+1.ffn_up.weight"), None);
        assert_eq!(parse_name("blk..ffn_up.weight"), None);
        assert_eq!(parse_name("blk.1.ffn_up_exps.weight"), None);
        assert_eq!(parse_name("blk.99999999999999999999.ffn_up.weight"), None);
    }
}
