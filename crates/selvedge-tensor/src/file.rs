//! The open file: format detection, mapping, directory and tensor access.

use std::fmt;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use memmap2::Mmap;

use crate::meta::{decode_gguf_value, MetaEntry, MetaSource, MetaValue};
use crate::{gguf, st, to_u64, to_usize, Block, Dtype, Error, Result, MAX_HEADER_BYTES};

/// Container format of a checkpoint file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Format {
    /// GGUF, as written by llama.cpp and gguf-py.
    Gguf,
    /// Hugging Face safetensors.
    Safetensors,
}

impl Format {
    /// Stable lowercase label used in manifests: `"gguf"` or `"safetensors"`.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::Safetensors => "safetensors",
        }
    }

    /// Parses a label produced by [`Format::label`].
    pub(crate) fn from_label(label: &str) -> Option<Self> {
        [Self::Gguf, Self::Safetensors]
            .into_iter()
            .find(|f| f.label() == label)
    }
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// The order in which a tensor's `shape` lists its dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DimOrder {
    /// GGUF: `shape[0]` (GGML's `ne[0]`) is the contiguous axis, so the
    /// last dimension listed is the outermost.
    InnermostFirst,
    /// Safetensors: row-major, as in PyTorch and NumPy, so the last
    /// dimension listed is the contiguous axis.
    OutermostFirst,
}

/// How a tensor's byte length was established.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Extent {
    /// From its dtype and shape.
    Computed,
    /// From the layout, because the dtype is [`Dtype::Unknown`]: the tensor
    /// runs from its offset to the next tensor's offset (in offset order, not
    /// directory order, counting only tensors that have bytes or are of
    /// unknown type) or, if none follows, to the end of the file. Any
    /// alignment padding or trailing bytes in that span count as its data.
    Inferred,
}

impl Extent {
    /// Stable label used in manifests: `"computed"` or `"inferred"`.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Computed => "computed",
            Self::Inferred => "inferred",
        }
    }

    /// Parses a label produced by [`Extent::label`].
    pub(crate) fn from_label(label: &str) -> Option<Self> {
        [Self::Computed, Self::Inferred]
            .into_iter()
            .find(|e| e.label() == label)
    }
}

/// One tensor's directory entry.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TensorInfo {
    /// Name, valid UTF-8 and unique within the file.
    pub name: String,
    /// Element type.
    pub dtype: Dtype,
    /// Dimensions as stored, in the order given by `dim_order`.
    pub shape: Vec<u64>,
    /// Whether `shape` lists the contiguous axis first (GGUF) or last
    /// (safetensors).
    pub dim_order: DimOrder,
    /// Absolute offset of the first data byte in the file.
    pub offset: u64,
    /// Data length in bytes.
    pub len: u64,
    /// Position in the file's directory, from 0.
    pub index: usize,
    /// Whether `len` was computed or inferred.
    pub extent: Extent,
}

impl TensorInfo {
    /// Number of elements: the product of the shape (1 for a scalar).
    ///
    /// The parser has already checked that this product fits in `u64`.
    #[must_use]
    pub fn elements(&self) -> u64 {
        self.shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .unwrap_or(u64::MAX)
    }

    /// For a 2-D tensor, the number of contiguous runs of elements in
    /// storage; `None` for any other rank.
    ///
    /// For GGUF shape `[a, b]` (`ne[0] = a`) that is `b`: the data holds `b`
    /// rows of `a` contiguous elements. For safetensors shape `[a, b]` it is
    /// `a`: the data holds `a` rows of `b` contiguous elements. A linear layer
    /// `y = W x` with `W` of `out` by `in` is stored as GGUF `[in, out]` and
    /// as safetensors `[out, in]`; both give `rows() == out` and
    /// `cols() == in`, so a row is one output neuron's weights.
    ///
    /// ```
    /// use selvedge_tensor::TensorFile;
    ///
    /// // Safetensors [2, 3]: 2 rows of 3 contiguous values.
    /// let header = br#"{"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#;
    /// let mut bytes = u64::try_from(header.len())?.to_le_bytes().to_vec();
    /// bytes.extend_from_slice(header);
    /// for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
    ///     bytes.extend_from_slice(&v.to_le_bytes());
    /// }
    /// let file = TensorFile::from_bytes(bytes)?;
    /// let w = file.tensor("w").ok_or("missing")?;
    /// assert_eq!((w.rows(), w.cols()), (Some(2), Some(3)));
    /// assert_eq!(file.row_f32(w, 0)?, [1.0, 2.0, 3.0]);
    /// // The same values as GGUF would have shape [3, 2]: ne[0] = 3.
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn rows(&self) -> Option<u64> {
        match (self.shape.as_slice(), self.dim_order) {
            ([_, outer], DimOrder::InnermostFirst) | ([outer, _], DimOrder::OutermostFirst) => {
                Some(*outer)
            }
            _ => None,
        }
    }

    /// For a 2-D tensor, the number of elements in each contiguous run;
    /// `None` for any other rank. See [`TensorInfo::rows`].
    #[must_use]
    pub fn cols(&self) -> Option<u64> {
        match (self.shape.as_slice(), self.dim_order) {
            ([inner, _], DimOrder::InnermostFirst) | ([_, inner], DimOrder::OutermostFirst) => {
                Some(*inner)
            }
            _ => None,
        }
    }
}

/// What the format parsers hand back.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Parsed {
    pub(crate) format: Format,
    pub(crate) version: Option<u32>,
    pub(crate) alignment: Option<u64>,
    pub(crate) header_len: u64,
    pub(crate) data_offset: u64,
    pub(crate) metadata: Vec<MetaEntry>,
    pub(crate) tensors: Vec<TensorInfo>,
}

/// A tensor record before its extent is settled; `start` is absolute.
pub(crate) struct Pending {
    pub(crate) name: String,
    pub(crate) dtype: Dtype,
    pub(crate) shape: Vec<u64>,
    pub(crate) start: u64,
    pub(crate) len: Option<u64>,
}

/// Bounds-checks every tensor, infers unknown extents and rejects overlaps.
pub(crate) fn place_tensors(
    pending: Vec<Pending>,
    file_len: u64,
    dim_order: DimOrder,
) -> Result<Vec<TensorInfo>> {
    // An inferred extent ends where the next tensor with bytes starts. A
    // zero-length tensor occupies nothing, so it cannot end one.
    let mut starts: Vec<u64> = pending
        .iter()
        .filter(|p| p.len != Some(0))
        .map(|p| p.start)
        .collect();
    starts.sort_unstable();
    starts.dedup();

    let mut tensors = Vec::with_capacity(pending.len());
    for (index, p) in pending.into_iter().enumerate() {
        let out_of_bounds = || Error::OutOfBounds {
            name: p.name.clone(),
        };
        if p.start > file_len {
            return Err(out_of_bounds());
        }
        let (len, extent) = match p.len {
            Some(len) => {
                let end = p.start.checked_add(len).ok_or_else(out_of_bounds)?;
                if end > file_len {
                    return Err(out_of_bounds());
                }
                (len, Extent::Computed)
            }
            None => {
                let next = starts.partition_point(|&s| s <= p.start);
                let end = starts.get(next).copied().unwrap_or(file_len);
                (
                    end.checked_sub(p.start).ok_or_else(out_of_bounds)?,
                    Extent::Inferred,
                )
            }
        };
        tensors.push(TensorInfo {
            name: p.name,
            dtype: p.dtype,
            shape: p.shape,
            dim_order,
            offset: p.start,
            len,
            index,
            extent,
        });
    }

    let mut order: Vec<&TensorInfo> = tensors.iter().filter(|t| t.len > 0).collect();
    order.sort_by_key(|t| t.offset);
    let mut furthest: Option<(u64, &TensorInfo)> = None;
    for tensor in order {
        // Bounds were checked above, so the end cannot overflow.
        let end = tensor.offset.saturating_add(tensor.len);
        if let Some((prev_end, prev)) = furthest {
            if tensor.offset < prev_end {
                return Err(Error::Overlap {
                    first: prev.name.clone(),
                    second: tensor.name.clone(),
                });
            }
        }
        if furthest.is_none_or(|(prev_end, _)| end > prev_end) {
            furthest = Some((end, tensor));
        }
    }
    Ok(tensors)
}

/// Identity of a file on disk, compared before and after reading.
///
/// The change time (ctime) is part of it on Unix. Any metadata change, such
/// as a `chmod` or `touch` during a pass, therefore fails the pass with
/// [`Error::Changed`]: the check errs towards refusing.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Stamp {
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    unix: (u64, u64, i64, i64),
}

impl Stamp {
    fn of(meta: &fs::Metadata) -> Self {
        Self {
            len: meta.len(),
            modified: meta.modified().ok(),
            #[cfg(unix)]
            unix: {
                use std::os::unix::fs::MetadataExt;
                (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec())
            },
        }
    }
}

enum Backing {
    Mapped {
        map: Mmap,
        file: File,
        path: PathBuf,
        stamp: Stamp,
    },
    Owned(Vec<u8>),
}

/// An open, fully validated checkpoint file.
///
/// Opening parses and checks the whole header and directory; afterwards
/// every accessor works on validated ranges. The file is never written.
pub struct TensorFile {
    backing: Backing,
    parsed: Parsed,
    file_len: u64,
    /// Tensor indices sorted by name, for lookup without copying names.
    by_name: Vec<usize>,
    /// Metadata indices sorted by key.
    by_key: Vec<usize>,
}

impl fmt::Debug for TensorFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorFile")
            .field("format", &self.parsed.format)
            .field("file_len", &self.file_len)
            .field("metadata", &self.parsed.metadata.len())
            .field("tensors", &self.parsed.tensors.len())
            .finish_non_exhaustive()
    }
}

/// Parses a whole file held in `data`.
pub(crate) fn parse(data: &[u8]) -> Result<Parsed> {
    if data.is_empty() {
        return Err(Error::Truncated {
            what: "file",
            offset: 0,
            needed: 4,
        });
    }
    if data.starts_with(gguf::MAGIC) {
        let window_len = usize::try_from(MAX_HEADER_BYTES)
            .unwrap_or(usize::MAX)
            .min(data.len());
        let window = data.get(..window_len).unwrap_or(data);
        gguf::parse(window, to_u64(data.len()))
    } else {
        st::parse(data)
    }
}

/// Re-parses a structure copy `[0, header_len)` of a file of `file_len`
/// bytes in the given format, without the safetensors reference check.
pub(crate) fn parse_structure(structure: &[u8], format: Format, file_len: u64) -> Result<Parsed> {
    match format {
        Format::Gguf => gguf::parse(structure, file_len),
        Format::Safetensors => st::parse_structure(structure, file_len),
    }
}

fn not_regular(path: &Path) -> Error {
    Error::Io {
        path: path.to_path_buf(),
        source: std::io::Error::new(std::io::ErrorKind::InvalidInput, "not a regular file"),
    }
}

/// Storage geometry of a 2-D tensor.
struct Matrix {
    rows: u64,
    cols: u64,
    block: Block,
    row_bytes: u64,
}

impl TensorFile {
    /// Opens and validates a GGUF or safetensors file, detected by content.
    ///
    /// A file starting with the bytes `GGUF` is read as GGUF; anything else
    /// is tried as safetensors. The file is memory-mapped: see the crate-level
    /// notes on the hazards of mapping a file that another process changes.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if the path cannot be opened, is not a regular file or
    /// cannot be mapped, and any structural error from validation.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let io = |source| Error::Io {
            path: path.to_path_buf(),
            source,
        };
        let file = File::open(path).map_err(io)?;
        let meta = file.metadata().map_err(io)?;
        if !meta.is_file() {
            return Err(not_regular(path));
        }
        let stamp = Stamp::of(&meta);
        if stamp.len == 0 {
            // Mapping an empty file is an error on some platforms; nothing to read anyway.
            return Err(Error::Truncated {
                what: "file",
                offset: 0,
                needed: 4,
            });
        }
        #[allow(unsafe_code)]
        // SAFETY: `Mmap::map` is unsafe because the mapping aliases a file
        // that other processes may change. If the file is truncated while
        // mapped, touching a page past the new end raises SIGBUS and kills
        // the process; if it is rewritten, bytes behind the `&[u8]` this
        // type hands out change, which breaks the immutability Rust assumes
        // of shared references. This crate cannot prevent either; it only
        // reads (every access is a bounds-checked slice of the mapping, so
        // changed bytes give wrong values or digests, never out-of-bounds
        // access), records the file's length, mtime, ctime, device and inode
        // here, and `check_unchanged` compares them after a manifest pass.
        // Callers must not map files that other processes are modifying.
        let map = unsafe { Mmap::map(&file) }.map_err(io)?;
        if to_u64(map.len()) != stamp.len {
            return Err(Error::Changed(format!(
                "length was {} at open but {} when mapped",
                stamp.len,
                map.len()
            )));
        }
        let parsed = parse(&map)?;
        Ok(Self::assemble(
            Backing::Mapped {
                map,
                file,
                path: path.to_path_buf(),
                stamp,
            },
            parsed,
        ))
    }

    /// Validates a file already held in memory.
    ///
    /// Behaves exactly like [`TensorFile::open`] without the mapping, so it
    /// suits small files, tests and fuzzing.
    ///
    /// # Errors
    ///
    /// Any structural error from validation.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let parsed = parse(&bytes)?;
        Ok(Self::assemble(Backing::Owned(bytes), parsed))
    }

    fn assemble(backing: Backing, parsed: Parsed) -> Self {
        let mut by_name: Vec<usize> = (0..parsed.tensors.len()).collect();
        by_name.sort_unstable_by(|&a, &b| {
            let name = |i: usize| parsed.tensors.get(i).map(|t| t.name.as_str());
            name(a).cmp(&name(b))
        });
        let mut by_key: Vec<usize> = (0..parsed.metadata.len()).collect();
        by_key.sort_unstable_by(|&a, &b| {
            let key = |i: usize| parsed.metadata.get(i).map(|m| m.key.as_str());
            key(a).cmp(&key(b))
        });
        let mut file = Self {
            backing,
            parsed,
            file_len: 0,
            by_name,
            by_key,
        };
        file.file_len = to_u64(file.as_bytes().len());
        file
    }

    /// The whole file's bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        match &self.backing {
            Backing::Mapped { map, .. } => map,
            Backing::Owned(bytes) => bytes,
        }
    }

    /// Advises the kernel how the mapping is about to be read. Failure only
    /// costs read-ahead, so it is ignored.
    pub(crate) fn advise_sequential(&self, sequential: bool) {
        #[cfg(unix)]
        if let Backing::Mapped { map, .. } = &self.backing {
            let advice = if sequential {
                memmap2::Advice::Sequential
            } else {
                memmap2::Advice::Normal
            };
            let _ = map.advise(advice);
        }
        #[cfg(not(unix))]
        let _ = sequential;
    }

    pub(crate) fn parsed(&self) -> &Parsed {
        &self.parsed
    }

    /// Container format.
    #[must_use]
    pub fn format(&self) -> Format {
        self.parsed.format
    }

    /// GGUF version (2 or 3); `None` for safetensors, which has no version.
    #[must_use]
    pub fn format_version(&self) -> Option<u32> {
        self.parsed.version
    }

    /// GGUF data alignment in bytes; `None` for safetensors.
    #[must_use]
    pub fn alignment(&self) -> Option<u64> {
        self.parsed.alignment
    }

    /// Length of the fixed header plus directory: the structure region.
    #[must_use]
    pub fn header_len(&self) -> u64 {
        self.parsed.header_len
    }

    /// Absolute offset of the data section.
    ///
    /// For GGUF this is `header_len` rounded up to the alignment, or exactly
    /// `header_len` when the file has no tensors. For safetensors it equals
    /// `header_len`.
    #[must_use]
    pub fn data_offset(&self) -> u64 {
        self.parsed.data_offset
    }

    /// File length in bytes.
    #[must_use]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Metadata entries in file order.
    #[must_use]
    pub fn metadata(&self) -> &[MetaEntry] {
        &self.parsed.metadata
    }

    /// The metadata entry with this key.
    #[must_use]
    pub fn meta(&self, key: &str) -> Option<&MetaEntry> {
        let entries = &self.parsed.metadata;
        let at = self
            .by_key
            .binary_search_by(|&i| entries.get(i).map(|m| m.key.as_str()).cmp(&Some(key)))
            .ok()?;
        self.by_key.get(at).and_then(|&i| entries.get(i))
    }

    fn own_entry(&self, entry: &MetaEntry) -> Result<()> {
        if self.meta(&entry.key) == Some(entry) {
            Ok(())
        } else {
            Err(Error::Foreign(entry.key.clone()))
        }
    }

    /// The entry's stored value bytes, as covered by its manifest digest.
    ///
    /// # Errors
    ///
    /// [`Error::Foreign`] if the entry is not one of this file's entries.
    pub fn meta_bytes<'a>(&'a self, entry: &'a MetaEntry) -> Result<&'a [u8]> {
        self.own_entry(entry)?;
        stored_bytes(entry, self.as_bytes())
    }

    /// The entry's decoded value.
    ///
    /// # Errors
    ///
    /// [`Error::Foreign`] if the entry is not one of this file's entries.
    pub fn meta_value<'a>(&'a self, entry: &'a MetaEntry) -> Result<MetaValue<'a>> {
        self.own_entry(entry)?;
        decode_entry(entry, self.as_bytes())
    }

    /// Tensors in directory order.
    #[must_use]
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.parsed.tensors
    }

    /// The tensor with this name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        let tensors = &self.parsed.tensors;
        let at = self
            .by_name
            .binary_search_by(|&i| tensors.get(i).map(|t| t.name.as_str()).cmp(&Some(name)))
            .ok()?;
        self.by_name.get(at).and_then(|&i| tensors.get(i))
    }

    fn own_tensor(&self, info: &TensorInfo) -> Result<()> {
        if self.parsed.tensors.get(info.index) == Some(info) {
            Ok(())
        } else {
            Err(Error::Foreign(info.name.clone()))
        }
    }

    /// A tensor's raw stored bytes.
    ///
    /// # Errors
    ///
    /// [`Error::Foreign`] if `info` is not one of this file's tensors.
    pub fn bytes(&self, info: &TensorInfo) -> Result<&[u8]> {
        self.own_tensor(info)?;
        self.range(info.offset, info.len)
            .ok_or(Error::Internal("a validated tensor range is out of bounds"))
    }

    /// A validated sub-slice of the file.
    pub(crate) fn range(&self, offset: u64, len: u64) -> Option<&[u8]> {
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(usize::try_from(len).ok()?)?;
        self.as_bytes().get(start..end)
    }

    /// Byte ranges `(offset, len)` that no structure or tensor claims, in
    /// order. The padding between the structure and the data section, if
    /// any, is always a region of its own, so that regions inside the data
    /// section can be compared relative to `data_offset`.
    pub(crate) fn unclaimed(&self) -> Vec<(u64, u64)> {
        let mut claimed: Vec<(u64, u64)> = self
            .parsed
            .tensors
            .iter()
            .filter(|t| t.len > 0)
            .map(|t| (t.offset, t.offset.saturating_add(t.len)))
            .collect();
        claimed.sort_unstable();
        let mut gaps = Vec::new();
        let data_offset = self.parsed.data_offset;
        let mut cursor = self.parsed.header_len;
        if data_offset > cursor {
            gaps.push((cursor, data_offset.saturating_sub(cursor)));
            cursor = data_offset;
        }
        for (start, end) in claimed {
            if start > cursor {
                gaps.push((cursor, start.saturating_sub(cursor)));
            }
            cursor = cursor.max(end);
        }
        if self.file_len > cursor {
            gaps.push((cursor, self.file_len.saturating_sub(cursor)));
        }
        gaps
    }

    /// Dequantises a tensor to f32, in storage order.
    ///
    /// Supports the dtypes [`Dtype::decode_f32_into`] does. The result holds
    /// one f32 per element, four bytes each, so a large tensor needs a large
    /// allocation; failure to allocate is reported, not aborted on. To read
    /// part of a 2-D tensor, use [`TensorFile::row_f32`] or
    /// [`TensorFile::column_f32`].
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] naming the dtype for every other type (never a
    /// zero-filled or partial result), [`Error::Allocation`] if the output
    /// cannot be allocated, and [`Error::Foreign`] if `info` is not one of
    /// this file's tensors.
    pub fn to_f32(&self, info: &TensorInfo) -> Result<Vec<f32>> {
        let bytes = self.bytes(info)?;
        if !info.dtype.can_decode() {
            return Err(Error::Unsupported(info.dtype));
        }
        let elements = info.elements();
        let count = to_usize(elements, "tensor elements")?;
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|_| Error::Allocation(elements))?;
        info.dtype.decode_f32_into(bytes, &mut out)?;
        if out.len() != count {
            return Err(Error::Internal("a tensor decoded to the wrong length"));
        }
        Ok(out)
    }

    /// Checks that `info` is a 2-D tensor of this file whose rows are whole
    /// storage blocks, and returns its geometry.
    fn matrix(&self, info: &TensorInfo) -> Result<Matrix> {
        self.own_tensor(info)?;
        let (Some(rows), Some(cols)) = (info.rows(), info.cols()) else {
            return Err(Error::NotMatrix {
                name: info.name.clone(),
                dims: info.shape.len(),
            });
        };
        let block = info.dtype.block().ok_or(Error::Unsupported(info.dtype))?;
        if cols.checked_rem(block.elements) != Some(0) {
            // Sub-byte safetensors types with a ragged row: no row is a
            // whole number of bytes.
            return Err(Error::Unsupported(info.dtype));
        }
        let row_bytes = cols
            .checked_div(block.elements)
            .and_then(|blocks| blocks.checked_mul(block.bytes))
            .ok_or(Error::Internal("a validated row length overflows"))?;
        Ok(Matrix {
            rows,
            cols,
            block,
            row_bytes,
        })
    }

    /// The raw stored bytes of row `r` of a 2-D tensor: its `cols()`
    /// contiguous elements (see [`TensorInfo::rows`] for which axis that is).
    ///
    /// # Errors
    ///
    /// [`Error::Foreign`] if `info` is not one of this file's tensors,
    /// [`Error::NotMatrix`] if it is not 2-D, [`Error::IndexOutOfRange`] if
    /// `r >= rows()`, and [`Error::Unsupported`] for an unknown dtype or a
    /// sub-byte dtype whose rows do not end on a byte.
    pub fn row_bytes(&self, info: &TensorInfo, r: u64) -> Result<&[u8]> {
        let matrix = self.matrix(info)?;
        if r >= matrix.rows {
            return Err(Error::IndexOutOfRange {
                name: info.name.clone(),
                index: r,
                len: matrix.rows,
            });
        }
        let start = r
            .checked_mul(matrix.row_bytes)
            .and_then(|o| o.checked_add(info.offset))
            .ok_or(Error::Internal("a validated row offset overflows"))?;
        self.range(start, matrix.row_bytes)
            .ok_or(Error::Internal("a validated row is out of bounds"))
    }

    /// Row `r` of a 2-D tensor as f32: `cols()` values.
    ///
    /// # Errors
    ///
    /// As for [`TensorFile::row_bytes`], plus [`Error::Unsupported`] for a
    /// dtype [`Dtype::decode_f32_into`] cannot decode.
    pub fn row_f32(&self, info: &TensorInfo, r: u64) -> Result<Vec<f32>> {
        let bytes = self.row_bytes(info, r)?;
        let mut out = Vec::new();
        info.dtype.decode_f32_into(bytes, &mut out)?;
        Ok(out)
    }

    /// Column `c` of a 2-D tensor as f32: element `c` of every row, `rows()`
    /// values in row order.
    ///
    /// Reads only the storage block holding element `c` in each row: for
    /// Q8_0 that is one 34-byte block per row, for plain types one element.
    ///
    /// # Errors
    ///
    /// [`Error::Foreign`] if `info` is not one of this file's tensors,
    /// [`Error::NotMatrix`] if it is not 2-D, [`Error::IndexOutOfRange`] if
    /// `c >= cols()`, [`Error::Unsupported`] for a dtype
    /// [`Dtype::decode_f32_into`] cannot decode, and [`Error::Allocation`]
    /// if the output cannot be allocated.
    pub fn column_f32(&self, info: &TensorInfo, c: u64) -> Result<Vec<f32>> {
        let matrix = self.matrix(info)?;
        if !info.dtype.can_decode() {
            return Err(Error::Unsupported(info.dtype));
        }
        if c >= matrix.cols {
            return Err(Error::IndexOutOfRange {
                name: info.name.clone(),
                index: c,
                len: matrix.cols,
            });
        }
        let block_index = c
            .checked_div(matrix.block.elements)
            .ok_or(Error::Internal("a block holds no elements"))?;
        let within = c
            .checked_rem(matrix.block.elements)
            .ok_or(Error::Internal("a block holds no elements"))?;
        let within = to_usize(within, "column within block")?;
        let in_row = block_index
            .checked_mul(matrix.block.bytes)
            .ok_or(Error::Internal("a validated block offset overflows"))?;
        let rows = to_usize(matrix.rows, "tensor rows")?;
        let mut out = Vec::new();
        out.try_reserve_exact(rows)
            .map_err(|_| Error::Allocation(matrix.rows))?;
        let mut block = Vec::with_capacity(to_usize(matrix.block.elements, "block elements")?);
        for r in 0..matrix.rows {
            let start = r
                .checked_mul(matrix.row_bytes)
                .and_then(|o| o.checked_add(in_row))
                .and_then(|o| o.checked_add(info.offset))
                .ok_or(Error::Internal("a validated block offset overflows"))?;
            let bytes = self
                .range(start, matrix.block.bytes)
                .ok_or(Error::Internal("a validated block is out of bounds"))?;
            block.clear();
            info.dtype.decode_f32_into(bytes, &mut block)?;
            let value = block
                .get(within)
                .copied()
                .ok_or(Error::Internal("a block decoded to too few values"))?;
            out.push(value);
        }
        Ok(out)
    }

    /// Fails with [`Error::Changed`] if the file on disk no longer matches
    /// the length, modification time, change time and identity recorded at
    /// open.
    ///
    /// Both the open handle and the path are checked, so in-place rewrites
    /// and replacement by rename are both caught. The change time moves on
    /// any metadata change, so even a `chmod` fails the check: it errs
    /// towards refusing. A same-length rewrite that lands within the
    /// filesystem's timestamp granularity of the previous write can leave
    /// every recorded field unchanged; this is a detector of ordinary
    /// modification, not a guarantee. A file opened with
    /// [`TensorFile::from_bytes`] never changes.
    ///
    /// # Errors
    ///
    /// [`Error::Changed`] on any difference, [`Error::Io`] if either stat fails.
    pub fn check_unchanged(&self) -> Result<()> {
        let Backing::Mapped {
            file, path, stamp, ..
        } = &self.backing
        else {
            return Ok(());
        };
        let io = |source| Error::Io {
            path: path.clone(),
            source,
        };
        let handle = Stamp::of(&file.metadata().map_err(io)?);
        if &handle != stamp {
            return Err(Error::Changed(format!("{} was modified", path.display())));
        }
        let on_disk = Stamp::of(&fs::metadata(path).map_err(io)?);
        if &on_disk != stamp {
            return Err(Error::Changed(format!("{} was replaced", path.display())));
        }
        Ok(())
    }
}

/// An entry's stored value bytes, read from `structure` (any prefix of the
/// file that holds the structure) for GGUF.
pub(crate) fn stored_bytes<'a>(entry: &'a MetaEntry, structure: &'a [u8]) -> Result<&'a [u8]> {
    match &entry.source {
        MetaSource::File { start, end } => structure.get(*start..*end).ok_or(Error::Internal(
            "a validated metadata range is out of bounds",
        )),
        MetaSource::Json { raw, .. } => Ok(raw),
    }
}

/// An entry's decoded value, read from `structure` for GGUF.
pub(crate) fn decode_entry<'a>(entry: &'a MetaEntry, structure: &'a [u8]) -> Result<MetaValue<'a>> {
    match &entry.source {
        MetaSource::Json { decoded, .. } => Ok(MetaValue::String(decoded.as_bytes())),
        MetaSource::File { .. } => {
            decode_gguf_value(entry.kind, entry.count, stored_bytes(entry, structure)?).ok_or(
                Error::Internal("a validated metadata value cannot be decoded"),
            )
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "test fixtures"
)]
mod tests {
    use super::*;
    use sha2::Digest;

    /// A one-tensor GGUF file with one u32 metadata value under `key`.
    fn tiny_gguf(key: u8, value: u32) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes()); // tensors
        out.extend_from_slice(&1u64.to_le_bytes()); // metadata
        out.extend_from_slice(&1u64.to_le_bytes());
        out.push(key);
        out.extend_from_slice(&4u32.to_le_bytes()); // u32
        out.extend_from_slice(&value.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.push(b't');
        out.extend_from_slice(&1u32.to_le_bytes()); // one dimension
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // f32
        out.extend_from_slice(&0u64.to_le_bytes()); // offset
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend_from_slice(&1.0f32.to_le_bytes());
        out.resize(out.len().next_multiple_of(32), 0);
        out
    }

    #[test]
    fn a_header_that_changed_since_open_fails_the_manifest_pass() {
        let (opened, now) = (tiny_gguf(b'k', 1), tiny_gguf(b'j', 1));
        assert_eq!(opened.len(), now.len());
        let parsed = parse(&opened).unwrap();
        // The directory was read from `opened`, but the bytes the pass sees
        // are `now`: a manifest naming key `k` with the digest of a header
        // that says `j` would mix the two.
        let file = TensorFile::assemble(Backing::Owned(now), parsed);
        assert!(
            matches!(file.manifest(), Err(Error::Changed(_))),
            "{:?}",
            file.manifest()
        );
    }

    #[test]
    fn metadata_digests_come_from_the_bytes_the_pass_read() {
        let (opened, now) = (tiny_gguf(b'k', 1), tiny_gguf(b'k', 2));
        let parsed = parse(&opened).unwrap();
        // Same directory, different value: the manifest describes what was
        // hashed, consistently.
        let file = TensorFile::assemble(Backing::Owned(now.clone()), parsed);
        let manifest = file.manifest().unwrap();
        let header = usize::try_from(manifest.header_len).unwrap();
        let structure: [u8; 32] = sha2::Sha256::digest(&now[..header]).into();
        assert_eq!(manifest.structure_sha256, crate::hex(&structure));
        assert_eq!(manifest.metadata["k"].preview.as_deref(), Some("2"));
    }
}
