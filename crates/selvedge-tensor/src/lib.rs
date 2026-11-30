//! `selvedge-tensor`: a read-only, hardened tensor source for model checkpoints.
//!
//! The crate opens GGUF (versions 2 and 3) and safetensors files, which are
//! treated as untrusted input, and gives three things:
//!
//! - a directory of the file: metadata entries and tensors in file order,
//!   each with its dtype, shape, dimension order, absolute byte offset and
//!   byte length;
//! - the raw stored bytes of any tensor, of one row of a 2-D tensor, and f32
//!   copies of a whole tensor, a row or a column for the dtypes this version
//!   can dequantise (F32, F16, BF16, F64, Q8_0 and the integer types), with
//!   the matching encoders for F32, F16, BF16, F64 and Q8_0
//!   ([`Dtype::encode_f32_into`]); the reader itself never writes;
//! - a [`Manifest`]: a reproducible SHA-256 record of the whole file, of every
//!   metadata value, of every tensor's raw stored bytes and of every byte the
//!   directory does not account for, with conformance [`Lint`]s, plus
//!   [`Manifest::diff`] and [`verify`].
//!
//! The `selvedge` command-line tool is a separate crate built on this one.
//!
//! The manifest format, `selvedge.manifest/1`, is specified independently of
//! this implementation in
//! [`docs/manifest-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/manifest-spec.md).
//!
//! Digests are always taken over raw stored bytes, never over dequantised
//! values, so two files with the same manifest hold the same bytes.
//!
//! # Coverage
//!
//! Every byte of a file falls in exactly one of three places: the structure
//! (the fixed header and the directory, `[0, header_len)`, digested as
//! `structure_sha256`), a tensor's data, or an `unclaimed` region (alignment
//! padding, gaps between tensors, trailing bytes). Each place carries its own
//! digest, so a change anywhere in the file shows up as a named difference,
//! not only as a different whole-file digest.
//!
//! # Example
//!
//! ```
//! use selvedge_tensor::{Dtype, TensorFile};
//!
//! // A one-tensor safetensors file built in memory: a 2 x 3 f32 matrix.
//! let header = br#"{"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#;
//! let mut bytes = u64::try_from(header.len())?.to_le_bytes().to_vec();
//! bytes.extend_from_slice(header);
//! for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
//!     bytes.extend_from_slice(&v.to_le_bytes());
//! }
//!
//! let file = TensorFile::from_bytes(bytes)?;
//! let w = file.tensor("w").ok_or("missing tensor")?;
//! assert_eq!(w.dtype, Dtype::F32);
//! assert_eq!((w.rows(), w.cols()), (Some(2), Some(3)));
//! assert_eq!(file.row_f32(w, 1)?, vec![4.0, 5.0, 6.0]);
//! assert_eq!(file.column_f32(w, 2)?, vec![3.0, 6.0]);
//!
//! let manifest = file.manifest()?;
//! assert_eq!(manifest.tensors["w"].len, 24);
//! assert!(manifest.lints.is_empty());
//! assert!(manifest.diff(&manifest).is_identical());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Dimension order
//!
//! GGUF lists a tensor's dimensions innermost first: `ne[0]` is the number
//! of contiguous elements. Safetensors lists them outermost first, row-major
//! as in PyTorch and NumPy. [`TensorInfo::dim_order`] records which applies,
//! and [`TensorInfo::rows`] and [`TensorInfo::cols`] translate a 2-D shape
//! into storage terms: `cols` is the number of elements in one contiguous
//! run, `rows` the number of runs. The same weight matrix therefore appears
//! as GGUF shape `[cols, rows]` and as safetensors shape `[rows, cols]`.
//!
//! # Trust model
//!
//! - A manifest is unauthenticated data. Anyone can write one; sign or pin
//!   its [`Manifest::root_sha256`] through some other channel if it must be
//!   trusted.
//! - Two manifests computed from files are equal exactly when the files are
//!   byte-for-byte identical (up to SHA-256 collisions): every byte lies in
//!   a digested region and the whole-file digest is recorded too.
//! - A file can change between [`verify`] and the moment another program
//!   loads it. Verification speaks about the bytes read during the pass,
//!   nothing later.
//! - This crate checks structure and identity. It says nothing about what a
//!   publisher put in the weights, the chat template or the tokenizer: a
//!   well-formed file with a correct manifest can still hold a backdoored
//!   model.
//! - [`Lint`]s are computed from llama.cpp's loading rules as of its
//!   `GGML_TYPE_COUNT` of [`TYPE_TABLE`]; they are advice, not a guarantee
//!   that llama.cpp or any other loader will read the file the same way.
//!
//! # Hashing pass and throughput
//!
//! [`TensorFile::manifest`] reads the file once, in offset order, in chunks
//! of 1 MiB. The regions tile the file, so each chunk is copied out of the
//! mapping once and that copy feeds both the whole-file hasher and the
//! hasher of the region it belongs to: the whole-file digest and the region
//! digests are always of the same bytes. The calling thread only reads, so
//! disk reads overlap hashing; one thread hashes the whole file and another
//! the regions. A thread that cannot be spawned has its work done on the
//! calling thread instead, with the same result. The mapping is advised for
//! sequential access during the pass.
//!
//! The whole-file digest is one sequential SHA-256 stream, so it sets the
//! floor. Measured on an Intel Xeon Gold 6154 (no SHA extensions; SHA-256
//! runs at about 240 MB/s per stream), release build, a 1.1 GB GGUF file:
//! about 5.05 s, 221 MB/s, both with the file in the page cache
//! and with its pages dropped first (`posix_fadvise(DONTNEED)`), against
//! 4.7 to 4.9 s for `sha256sum`. A CPU with SHA extensions runs SHA-256
//! several times faster.
//!
//! # Limits and memory
//!
//! Every count and length is checked against a `MAX_*` limit before it is
//! used. The limits are chosen so that any file that opens yields a
//! manifest whose canonical JSON is at most
//! [`manifest_size_bound`]`(MAX_HEADER_BYTES, MAX_TENSORS, MAX_METADATA)`,
//! which a compile-time assertion keeps below [`MAX_MANIFEST_BYTES`], so
//! [`Manifest::from_json`] accepts every manifest this crate emits.
//!
//! Memory during a manifest pass is dominated by the header, which is at
//! most [`MAX_HEADER_BYTES`] (64 MiB): the parsed directory, a copy of the
//! structure taken by the pass, the manifest itself and the
//! `serde_json::Value` it is canonicalised through each hold the names once,
//! and the canonical text is at most `manifest_size_bound` bytes. The worst
//! case over hostile files is therefore about five times the header, plus
//! the canonical text, plus about 2 KiB per tensor, metadata entry and
//! unclaimed region, plus the chunks in flight: roughly 1 GiB at the limits.
//! Real checkpoints (headers of 11 to 13 MB, about 900 tensors) need tens of
//! MB. Tensor data is never copied wholesale; at most about 18 copied 1 MiB
//! chunks are in flight during the pass.
//!
//! # Hazards of memory mapping
//!
//! [`TensorFile::open`] memory-maps the file. If another process truncates
//! the file while it is mapped, reading the lost pages raises `SIGBUS` and
//! the process dies; if another process rewrites it, the bytes seen can
//! change between reads. The reader records the file's length, modification
//! time, change time and (on Unix) device and inode before mapping, and
//! [`TensorFile::manifest`] re-checks them afterwards, failing with
//! [`Error::Changed`] if they moved. The pass also re-parses its own copy of
//! the structure and fails the same way if it no longer matches the
//! directory read at open. That catches ordinary replacement and rewriting;
//! it cannot make concurrent modification safe. Do not point this crate at
//! files that other processes are writing.

mod canonical;
mod diff;
mod dtype;
mod file;
mod gguf;
mod hash;
mod lint;
mod manifest;
mod meta;
mod reader;
mod st;

pub use diff::{
    Diff, FieldChange, MetadataChange, Rename, SectionShift, SharedBytes, TensorChange, TensorMove,
    TypeTableChange,
};
pub use dtype::{Block, Dtype, NonFinite, ParseDtypeError, TYPE_TABLE};
pub use file::{DimOrder, Extent, Format, TensorFile, TensorInfo};
pub use lint::{Lint, ParseLintError};
pub use manifest::{verify, Manifest, MetaDigest, Region, TensorDigest};
pub use meta::{ArrayIter, MetaArray, MetaEntry, MetaValue, ScalarKind, ValueKind};

/// Schema name written into every manifest.
pub const MANIFEST_SCHEMA: &str = "selvedge.manifest/1";
/// Digest algorithm name written into every manifest.
pub const ALGORITHM: &str = "sha256";

/// Most tensors a file may declare.
///
/// Real checkpoints hold hundreds to a few thousand; GGUF stores the experts
/// of a mixture-of-experts layer as one tensor, and safetensors shards stay
/// in the low thousands.
pub const MAX_TENSORS: u64 = 65_536;
/// Most metadata entries a file may declare. Real GGUF files carry under 100.
pub const MAX_METADATA: u64 = 16_384;
/// Longest metadata key or tensor name, in bytes.
///
/// llama.cpp itself refuses tensor names of 64 bytes or more (reported as
/// [`Lint::LongTensorName`]); this reader is more permissive so that it can
/// still identify such files.
pub const MAX_NAME_LEN: u64 = 1024;
/// Longest single metadata string value, in bytes.
///
/// Equal to [`MAX_HEADER_BYTES`]: the header cap is what binds.
pub const MAX_STRING_LEN: u64 = MAX_HEADER_BYTES;
/// Most elements in one metadata array. Vocabularies run to about 260,000.
///
/// Equal to [`MAX_HEADER_BYTES`], so only an array of one-byte elements can
/// reach it; the header cap is what binds.
pub const MAX_ARRAY_LEN: u64 = MAX_HEADER_BYTES;
/// Most dimensions a GGUF tensor may have; this is `GGML_MAX_DIMS`.
pub const MAX_DIMS: u64 = 4;
/// Most dimensions a safetensors tensor may have.
pub const MAX_SAFETENSORS_DIMS: u64 = 64;
/// Largest structure (fixed header plus directory), in bytes, for both
/// formats: the GGUF header and tensor directory, or the safetensors length
/// prefix and JSON header.
///
/// Real GGUF headers are 11 to 13 MB, dominated by tokenizer arrays; real
/// safetensors headers are well under 1 MB. The reference `safetensors`
/// crate allows 100 MB; this crate stops at 64 MiB so that the manifest of
/// any file it opens stays under [`MAX_MANIFEST_BYTES`].
pub const MAX_HEADER_BYTES: u64 = 64 << 20;
/// Largest accepted `general.alignment`. Writers use 32 (the default) or 64.
pub const MAX_ALIGNMENT: u64 = 1 << 20;
/// Largest manifest document [`Manifest::from_json`] parses and
/// [`Manifest::to_canonical_json`] emits, in bytes.
pub const MAX_MANIFEST_BYTES: u64 = 512 << 20;

/// Canonical-JSON bytes one tensor entry can take beyond its name and shape
/// digits: key quotes and braces, dtype, extent, index, len, offset, digest
/// and the shape brackets with one uncounted line.
const TENSOR_ENTRY_BYTES: u64 = 512;
/// Canonical-JSON bytes one unclaimed region can take.
const REGION_ENTRY_BYTES: u64 = 256;
/// Canonical-JSON bytes one metadata entry can take beyond its key and its
/// string value: kind, count, len, digest, and a scalar preview (an `f64`
/// prints as up to about 330 digits).
const METADATA_ENTRY_BYTES: u64 = 1024;
/// Canonical-JSON bytes for the top-level fields and every lint code.
const BASE_BYTES: u64 = 8192;
/// Most canonical-JSON bytes one stored header byte can expand to. Every
/// code point outside printable ASCII is written as one six-byte escape per
/// UTF-16 unit, so a one-byte control or an invalid byte (shown as U+FFFD)
/// costs six bytes, and a multi-byte code point at most six per byte.
const ESCAPE_FACTOR: u64 = 6;

/// Upper bound on the canonical JSON size of the manifest of any file whose
/// structure is `header_len` bytes and which declares `tensors` tensors and
/// `metadata` metadata entries.
///
/// Names, keys, string previews and shape dimensions all come from the
/// structure and expand at most six-fold; everything else is bounded per
/// entry. A file has at most `tensors + 2` unclaimed regions.
#[must_use]
pub const fn manifest_size_bound(header_len: u64, tensors: u64, metadata: u64) -> u64 {
    let per_entry = tensors
        .saturating_mul(TENSOR_ENTRY_BYTES.saturating_add(REGION_ENTRY_BYTES))
        .saturating_add(metadata.saturating_mul(METADATA_ENTRY_BYTES))
        .saturating_add(2 * REGION_ENTRY_BYTES);
    BASE_BYTES
        .saturating_add(header_len.saturating_mul(ESCAPE_FACTOR))
        .saturating_add(per_entry)
}

const _: () = assert!(
    manifest_size_bound(MAX_HEADER_BYTES, MAX_TENSORS, MAX_METADATA) <= MAX_MANIFEST_BYTES,
    "the input limits must keep every emitted manifest readable by from_json"
);

/// Everything that can go wrong.
///
/// Messages are safe to print to a terminal: names from files are shown with
/// Rust's debug escaping, and text quoted from other parsers is escaped the
/// same way.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The operating system refused a read, stat or map.
    #[error("{path}: {source}")]
    Io {
        /// The path being accessed.
        path: std::path::PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },
    /// The content is neither GGUF nor safetensors.
    #[error("not a GGUF or safetensors file")]
    UnknownFormat,
    /// A GGUF version this reader does not accept (only 2 and 3 are).
    #[error("unsupported GGUF version {0}: only versions 2 and 3 are read")]
    UnsupportedVersion(u32),
    /// The GGUF version field reads as byte-swapped: a big-endian file.
    #[error("GGUF version field {0:#010x} is byte-swapped: big-endian GGUF is not supported")]
    BigEndian(u32),
    /// The file ends before a structure it declares.
    #[error("truncated: {what} at offset {offset} needs {needed} bytes but the file ends first")]
    Truncated {
        /// What was being read.
        what: &'static str,
        /// Absolute offset of the read.
        offset: u64,
        /// Bytes the read needed.
        needed: u64,
    },
    /// A declared count or length exceeds one of the `MAX_*` limits.
    #[error("{what} is {value}, above the limit of {max}")]
    Limit {
        /// What was being counted.
        what: &'static str,
        /// The declared value.
        value: u64,
        /// The limit.
        max: u64,
    },
    /// `general.alignment` is zero, not a power of two or above [`MAX_ALIGNMENT`].
    #[error(
        "invalid general.alignment {0}: must be a power of two no greater than {MAX_ALIGNMENT}"
    )]
    InvalidAlignment(u64),
    /// Two metadata entries share a key.
    #[error("duplicate metadata key {0:?}")]
    DuplicateKey(String),
    /// Two tensors share a name.
    #[error("duplicate tensor name {0:?}")]
    DuplicateTensor(String),
    /// Two tensors' byte ranges overlap.
    #[error("tensors {first:?} and {second:?} overlap")]
    Overlap {
        /// The tensor that starts first.
        first: String,
        /// The tensor that starts inside it.
        second: String,
    },
    /// A tensor's data lies past the end of the file, or its end overflows.
    #[error("tensor {name:?} data runs past the end of the file")]
    OutOfBounds {
        /// The tensor.
        name: String,
    },
    /// Some other structural rule of the file was broken.
    #[error("malformed: {0}")]
    Malformed(String),
    /// The reference `safetensors` crate rejected a header this crate parsed.
    #[error("safetensors header rejected by the reference reader: {0}")]
    Safetensors(String),
    /// A dtype this version cannot convert to f32.
    #[error("dtype {0} cannot be converted to f32 by this version")]
    Unsupported(Dtype),
    /// A byte slice handed to [`Dtype::decode_f32_into`] or a row of a
    /// tensor is not a whole number of storage blocks.
    #[error("{len} bytes are not a whole number of {dtype} blocks")]
    PartialBlock {
        /// The dtype.
        dtype: Dtype,
        /// The slice length in bytes.
        len: u64,
    },
    /// A row or column was asked of a tensor that is not 2-D.
    #[error("tensor {name:?} has {dims} dimensions, not 2")]
    NotMatrix {
        /// The tensor.
        name: String,
        /// Its number of dimensions.
        dims: usize,
    },
    /// A row or column index past the end of a 2-D tensor.
    #[error("index {index} is out of range for tensor {name:?} with {len} along that axis")]
    IndexOutOfRange {
        /// The tensor.
        name: String,
        /// The index asked for.
        index: u64,
        /// The number of rows or columns.
        len: u64,
    },
    /// An f32 output could not be allocated.
    #[error("cannot allocate {0} f32 values")]
    Allocation(u64),
    /// A dtype [`Dtype::encode_f32_into`] cannot write values in.
    #[error("dtype {0} cannot be encoded from values by this version")]
    CannotEncode(Dtype),
    /// Values handed to an encoder are not a whole number of storage blocks.
    #[error("{count} values are not a whole number of {dtype} blocks")]
    PartialBlockValues {
        /// The dtype.
        dtype: Dtype,
        /// The number of values.
        count: u64,
    },
    /// An encoder refused a value: not finite, too large for the dtype, or
    /// (Q8_0) a block whose scale cannot be represented.
    #[error("value {index} cannot be encoded as {dtype}: {reason}")]
    Unencodable {
        /// The dtype.
        dtype: Dtype,
        /// Position of the value in the input; for a Q8_0 scale, the first
        /// value of its block.
        index: u64,
        /// Why.
        reason: &'static str,
    },
    /// A [`TensorInfo`] or [`MetaEntry`] that does not belong to this file.
    #[error("{0:?} is not an entry of this file")]
    Foreign(String),
    /// The file's length, times, identity or header changed while open.
    #[error("file changed while it was being read: {0}")]
    Changed(String),
    /// A manifest document is malformed or not of this schema.
    #[error("invalid manifest: {0}")]
    Manifest(String),
    /// An internal invariant failed: a bug in this crate, not bad input.
    #[error("internal error in selvedge-tensor: {0}")]
    Internal(&'static str),
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

fn malformed<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::Malformed(message.into()))
}

/// Whether `c` passes through [`escape_for_terminal`] unchanged.
fn is_printable(c: char) -> bool {
    matches!(c, '"' | '\'') || {
        let mut escaped = c.escape_debug();
        escaped.next() == Some(c) && escaped.next().is_none()
    }
}

/// Escapes text for display on a terminal, with the semantics of
/// [`char::escape_debug`].
///
/// Every character that `escape_debug` escapes is written as its escape:
/// controls (C0, DEL and C1, including ESC and CSI), format characters such
/// as the bidi overrides U+202E and U+2066, zero-width characters, the byte
/// order mark, line and paragraph separators, private-use and unassigned
/// code points, and combining marks. A backslash is doubled, so the output
/// is unambiguous. Quotes are left as they are.
///
/// ```
/// use selvedge_tensor::escape_for_terminal;
/// assert_eq!(escape_for_terminal("a\u{1b}[31mb"), "a\\u{1b}[31mb");
/// assert_eq!(escape_for_terminal("x\u{202e}y\\"), "x\\u{202e}y\\\\");
/// assert_eq!(escape_for_terminal("blk.0.attn_q \"é\""), "blk.0.attn_q \"é\"");
/// ```
#[must_use]
pub fn escape_for_terminal(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c == '\\' {
            out.push_str("\\\\");
        } else if is_printable(c) {
            out.push(c);
        } else {
            out.extend(c.escape_debug());
        }
    }
    out
}

/// Renders a JSON value in Selvedge's canonical form.
///
/// Object keys are sorted by the bytes of their UTF-8, the indent is two
/// spaces, the text ends with one newline, and strings have exactly one
/// encoding (see section 11 of the manifest specification). Every Selvedge
/// record that is hashed, a manifest and anything built on one, is hashed
/// over this text, so two tools that agree on the value agree on the digest.
///
/// ```
/// let value = serde_json::json!({"b": 1, "a": "\u{e9}"});
/// assert_eq!(
///     selvedge_tensor::canonical_json(&value),
///     "{\n  \"a\": \"\\u00e9\",\n  \"b\": 1\n}\n"
/// );
/// ```
#[must_use]
pub fn canonical_json(value: &serde_json::Value) -> String {
    canonical::to_string(value)
}

/// SHA-256 of `bytes` as 64 lowercase hex digits, the form every Selvedge
/// record uses for a digest.
///
/// ```
/// assert_eq!(
///     selvedge_tensor::sha256_hex(b"abc"),
///     "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
/// );
/// ```
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    hex(&sha2::Sha256::digest(bytes))
}

/// Lowercase hex of a digest.
fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for byte in bytes {
        // Writing to a String never fails.
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Converts a file-derived `u64` to `usize`, failing rather than truncating.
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
    assert_send_sync::<TensorFile>();
    assert_send_sync::<Manifest>();
    assert_send_sync::<Diff>();
    assert_send_sync::<Error>();
};

/// Compiles and runs the examples in `README.md` as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
