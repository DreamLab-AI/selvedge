//! Authoring a patch over an open base file, and the streamed pass that
//! binds it to its candidate.

use std::collections::BTreeMap;
use std::thread;

use selvedge_tensor::{Dtype, Manifest, NonFinite, TensorFile, TensorInfo};
use sha2::{Digest, Sha256};

use crate::patch::{tensor_patch, Patch, TensorPatch};
use crate::{
    hexstr, to_u64, to_usize, Error, Result, MAX_PATCH_RANGES, MAX_PATCH_RANGE_BYTES,
    MAX_PATCH_TENSORS, REFUSED_LINTS,
};

/// Q8_0 geometry: 32 elements in 34 bytes, an f16 scale then 32 `i8` quants.
const Q8_0_ELEMENTS: u64 = 32;
const Q8_0_BYTES: u64 = 34;
const Q8_0_SCALE_BYTES: u64 = 2;

/// Ranges by tensor: offset within the tensor, base bytes, new bytes.
pub(crate) type Edits = BTreeMap<String, Vec<(u64, Vec<u8>, Vec<u8>)>>;

/// What [`PatchBuilder::finish`] and [`crate::rebase`] produce: the patch and
/// the manifest the candidate file will have.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Built {
    /// The patch.
    pub patch: Patch,
    /// The candidate's manifest, whose root is `patch.candidate_root()`.
    /// [`crate::apply`] checks the written file against it.
    pub candidate: Manifest,
}

/// One run of replacement bytes at an offset within a tensor.
#[derive(Debug, Clone)]
struct Run {
    offset: u64,
    bytes: Vec<u8>,
}

impl Run {
    fn end(&self) -> u64 {
        self.offset.saturating_add(to_u64(self.bytes.len()))
    }
}

/// Builds a [`Patch`] from edits to an open base file.
///
/// Edits are recorded in memory, in the order they are made; where two
/// overlap, the later one wins. Nothing is written. [`PatchBuilder::finish`]
/// reads the base once to compute the digests that bind the patch.
///
/// "Row" and "column" mean what [`TensorFile::row_f32`] and
/// [`TensorFile::column_f32`] mean: for a 2-D tensor, a row is one of the
/// [`TensorInfo::rows`] contiguous runs of [`TensorInfo::cols`] elements,
/// in GGUF and safetensors alike. Element indices count in storage order.
///
/// Value edits ([`PatchBuilder::set_elements`], [`PatchBuilder::set_row`],
/// [`PatchBuilder::set_column`]) are allowed on F32, F16, BF16 and F64, and,
/// for whole rows only, on Q8_0, whose row is then requantised (see
/// [`Dtype::encode_f64_into`]). Ablation (zeroing) is allowed on the same
/// dtypes for rows, columns and elements alike; on Q8_0 it sets each
/// element's stored quant to 0 and leaves the block's scale untouched, which
/// is exact. Raw byte edits ([`PatchBuilder::set_bytes`]) are allowed on any
/// tensor.
///
/// An edit that fails may already have recorded part of its writes (a
/// column edit refused at row 500 keeps rows 0 to 499), so discard a
/// builder after an error rather than finishing it.
#[derive(Debug)]
pub struct PatchBuilder<'f> {
    file: &'f TensorFile,
    manifest: &'f Manifest,
    non_finite: NonFinite,
    runs: BTreeMap<String, Vec<Run>>,
    /// Runs over all tensors.
    total_ranges: u64,
    /// Bytes over all runs.
    total_bytes: u64,
}

impl<'f> PatchBuilder<'f> {
    /// Starts a patch against `file`, whose manifest is `manifest`.
    ///
    /// Checks that the manifest describes the file's layout (format, lengths,
    /// every tensor's dtype, shape, offset and length) and lints. Its digests
    /// are checked by [`PatchBuilder::finish`], which hashes the file.
    ///
    /// # Errors
    ///
    /// [`Error::RefusedLint`] if the manifest carries `inferred-extent` or
    /// `unknown-type`, and [`Error::ManifestMismatch`] if it does not
    /// describe the file.
    pub fn new(file: &'f TensorFile, manifest: &'f Manifest) -> Result<Self> {
        check_manifest_matches(file, manifest)?;
        Ok(Self {
            file,
            manifest,
            non_finite: NonFinite::Reject,
            runs: BTreeMap::new(),
            total_ranges: 0,
            total_bytes: 0,
        })
    }

    /// Sets what value edits made after this call do with NaN, infinite and
    /// overflowing values. The default is [`NonFinite::Reject`].
    pub fn non_finite(&mut self, policy: NonFinite) -> &mut Self {
        self.non_finite = policy;
        self
    }

    fn info(&self, tensor: &str) -> Result<&'f TensorInfo> {
        self.file
            .tensor(tensor)
            .ok_or_else(|| Error::NoSuchTensor(tensor.to_string()))
    }

    /// Writes `bytes` over the tensor's stored bytes starting at `offset`
    /// (counted from the tensor's first byte). Works on any dtype.
    ///
    /// # Errors
    ///
    /// [`Error::NoSuchTensor`], [`Error::OutOfRange`] if `bytes` is empty or
    /// runs past the tensor, and [`Error::Limit`] if the patch grows past a
    /// limit.
    pub fn set_bytes(&mut self, tensor: &str, offset: u64, bytes: &[u8]) -> Result<()> {
        let info = self.info(tensor)?;
        let end = offset.checked_add(to_u64(bytes.len()));
        if bytes.is_empty() || end.is_none_or(|e| e > info.len) {
            return Err(Error::OutOfRange {
                tensor: tensor.to_string(),
                reason: format!(
                    "{} bytes at offset {offset} do not fit in its {} bytes",
                    bytes.len(),
                    info.len
                ),
            });
        }
        self.write(tensor, offset, bytes.to_vec())
    }

    /// Sets `values.len()` consecutive elements, starting at element
    /// `first` in storage order. F32, F16, BF16 and F64 only.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for any other dtype (Q8_0 included: one
    /// element shares its block's scale with 31 others), [`Error::OutOfRange`],
    /// [`Error::Tensor`] if a value cannot be encoded, and [`Error::Limit`].
    pub fn set_elements(&mut self, tensor: &str, first: u64, values: &[f64]) -> Result<()> {
        let info = self.info(tensor)?;
        let width = element_width(info, "set elements")?;
        let offset = element_range(info, first, to_u64(values.len()))?
            .checked_mul(width)
            .ok_or(Error::Internal("an element offset overflows"))?;
        let bytes = self.encode(info, values)?;
        self.write(tensor, offset, bytes)
    }

    /// Sets row `row` of a 2-D tensor to `values`, which must hold
    /// [`TensorInfo::cols`] values. F32, F16, BF16, F64 and Q8_0; a Q8_0 row
    /// is requantised block by block as llama.cpp's reference quantiser does.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for any other dtype or a tensor that is not
    /// 2-D, [`Error::OutOfRange`] for a bad row or value count,
    /// [`Error::Tensor`] if a value cannot be encoded, and [`Error::Limit`].
    pub fn set_row(&mut self, tensor: &str, row: u64, values: &[f64]) -> Result<()> {
        let info = self.info(tensor)?;
        value_dtype(info, "set a row", true)?;
        let m = matrix(info, "set a row")?;
        check_index(info, "row", row, m.rows)?;
        check_count(info, "values for a row", to_u64(values.len()), m.cols)?;
        let bytes = self.encode(info, values)?;
        if to_u64(bytes.len()) != m.row_bytes {
            return Err(Error::Internal("an encoded row has the wrong length"));
        }
        self.write(tensor, m.row_offset(row)?, bytes)
    }

    /// Sets column `column` of a 2-D tensor to `values`, which must hold
    /// [`TensorInfo::rows`] values: element `column` of every row. F32, F16,
    /// BF16 and F64 only.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for any other dtype, Q8_0 included (each
    /// element of a column lies in a different block, and writing it would
    /// requantise that block and move its 31 neighbours; zero it with
    /// [`PatchBuilder::ablate_column`] or write the blocks with
    /// [`PatchBuilder::set_bytes`]), [`Error::OutOfRange`], [`Error::Tensor`]
    /// if a value cannot be encoded, and [`Error::Limit`].
    pub fn set_column(&mut self, tensor: &str, column: u64, values: &[f64]) -> Result<()> {
        let info = self.info(tensor)?;
        let width = element_width(info, "set a column")?;
        let m = matrix(info, "set a column")?;
        check_index(info, "column", column, m.cols)?;
        check_count(info, "values for a column", to_u64(values.len()), m.rows)?;
        let bytes = self.encode(info, values)?;
        let step = to_usize(width, "element width")?;
        let within = column
            .checked_mul(width)
            .ok_or(Error::Internal("a column offset overflows"))?;
        for (row, element) in (0u64..).zip(bytes.chunks_exact(step)) {
            let offset = m
                .row_offset(row)?
                .checked_add(within)
                .ok_or(Error::Internal("a column offset overflows"))?;
            self.write(tensor, offset, element.to_vec())?;
        }
        Ok(())
    }

    /// Zeroes row `row` of a 2-D tensor. F32, F16, BF16, F64 and Q8_0.
    ///
    /// Floats become +0.0. On Q8_0 every quant of the row becomes 0 and each
    /// block's scale is left as it is, so the row decodes to zeros.
    ///
    /// # Errors
    ///
    /// As for [`PatchBuilder::set_row`].
    pub fn ablate_row(&mut self, tensor: &str, row: u64) -> Result<()> {
        let info = self.info(tensor)?;
        value_dtype(info, "ablate a row", true)?;
        let m = matrix(info, "ablate a row")?;
        check_index(info, "row", row, m.rows)?;
        let first = row
            .checked_mul(m.cols)
            .ok_or(Error::Internal("a row's first element overflows"))?;
        self.zero_elements(info, first, m.cols)
    }

    /// Zeroes column `column` of a 2-D tensor: element `column` of every
    /// row. F32, F16, BF16, F64 and Q8_0.
    ///
    /// Floats become +0.0. On Q8_0 the element's quant in each row becomes 0
    /// and the block's scale is left as it is, even when the zeroed element
    /// was the block's largest; every other element decodes as before.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for any other dtype or a tensor that is not
    /// 2-D, [`Error::OutOfRange`] for a bad column, and [`Error::Limit`].
    pub fn ablate_column(&mut self, tensor: &str, column: u64) -> Result<()> {
        let info = self.info(tensor)?;
        value_dtype(info, "ablate a column", true)?;
        let m = matrix(info, "ablate a column")?;
        check_index(info, "column", column, m.cols)?;
        for row in 0..m.rows {
            let element = row
                .checked_mul(m.cols)
                .and_then(|e| e.checked_add(column))
                .ok_or(Error::Internal("an element index overflows"))?;
            self.zero_elements(info, element, 1)?;
        }
        Ok(())
    }

    /// Zeroes `count` consecutive elements starting at element `first` in
    /// storage order. F32, F16, BF16, F64 and Q8_0, with the same meaning as
    /// [`PatchBuilder::ablate_column`].
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for any other dtype, [`Error::OutOfRange`] if
    /// `count` is zero or the elements run past the tensor, and
    /// [`Error::Limit`].
    pub fn ablate_elements(&mut self, tensor: &str, first: u64, count: u64) -> Result<()> {
        let info = self.info(tensor)?;
        value_dtype(info, "ablate elements", true)?;
        element_range(info, first, count)?;
        self.zero_elements(info, first, count)
    }

    /// Writes zero for `count` elements from `first`; the range is checked.
    fn zero_elements(&mut self, info: &TensorInfo, first: u64, count: u64) -> Result<()> {
        let name = info.name.as_str();
        if info.dtype == Dtype::Q8_0 {
            // Within each block, the quants of the elements in range become
            // zero; the 2-byte scale is never touched.
            let mut element = first;
            let end = first
                .checked_add(count)
                .ok_or(Error::Internal("an element range overflows"))?;
            while element < end {
                let block = element / Q8_0_ELEMENTS;
                let within = element % Q8_0_ELEMENTS;
                let run = Q8_0_ELEMENTS
                    .saturating_sub(within)
                    .min(end.saturating_sub(element));
                let offset = block
                    .checked_mul(Q8_0_BYTES)
                    .and_then(|o| o.checked_add(Q8_0_SCALE_BYTES))
                    .and_then(|o| o.checked_add(within))
                    .ok_or(Error::Internal("a quant offset overflows"))?;
                self.write(name, offset, vec![0; to_usize(run, "zeroed quants")?])?;
                element = element.saturating_add(run);
            }
            return Ok(());
        }
        let width = element_width(info, "ablate elements")?;
        let offset = first
            .checked_mul(width)
            .ok_or(Error::Internal("an element offset overflows"))?;
        let len = count
            .checked_mul(width)
            .ok_or(Error::Internal("an element range overflows"))?;
        check_count_limit(len)?;
        // +0.0 is all zero bytes in every IEEE format.
        self.write(name, offset, vec![0; to_usize(len, "zeroed bytes")?])
    }

    fn encode(&self, info: &TensorInfo, values: &[f64]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        info.dtype
            .encode_f64_into(values, self.non_finite, &mut out)?;
        Ok(out)
    }

    /// Overlays `bytes` at `offset` in the tensor, merging with every run it
    /// overlaps or touches; the new bytes win.
    fn write(&mut self, tensor: &str, offset: u64, bytes: Vec<u8>) -> Result<()> {
        check_count_limit(to_u64(bytes.len()))?;
        if !self.runs.contains_key(tensor) && to_u64(self.runs.len()) >= MAX_PATCH_TENSORS {
            return Err(Error::Limit {
                what: "tensors in the patch",
                value: to_u64(self.runs.len()).saturating_add(1),
                max: MAX_PATCH_TENSORS,
            });
        }
        let runs = self.runs.entry(tensor.to_string()).or_default();
        let new = Run { offset, bytes };
        let end = new.end();
        // Runs that end before `offset` or start after `end` are untouched.
        let lo = runs.partition_point(|r| r.end() < offset);
        let hi = runs.partition_point(|r| r.offset <= end);
        let merged = if lo >= hi {
            new
        } else {
            let start = runs.get(lo).map_or(offset, |r| r.offset.min(offset));
            let stop = runs
                .get(hi.saturating_sub(1))
                .map_or(end, |r| r.end().max(end));
            let mut buf = vec![0u8; to_usize(stop.saturating_sub(start), "merged run")?];
            for r in runs.get(lo..hi).unwrap_or_default().iter().chain([&new]) {
                let at = to_usize(r.offset.saturating_sub(start), "run offset")?;
                let slot = buf
                    .get_mut(at..at.saturating_add(r.bytes.len()))
                    .ok_or(Error::Internal("a merged run is out of bounds"))?;
                slot.copy_from_slice(&r.bytes);
            }
            Run {
                offset: start,
                bytes: buf,
            }
        };
        let removed: Vec<&Run> = runs.get(lo..hi).unwrap_or_default().iter().collect();
        let removed_bytes = removed
            .iter()
            .map(|r| to_u64(r.bytes.len()))
            .fold(0, u64::saturating_add);
        let ranges = self
            .total_ranges
            .saturating_sub(to_u64(removed.len()))
            .saturating_add(1);
        if ranges > MAX_PATCH_RANGES {
            return Err(Error::Limit {
                what: "ranges in the patch",
                value: ranges,
                max: MAX_PATCH_RANGES,
            });
        }
        let bytes = self
            .total_bytes
            .saturating_sub(removed_bytes)
            .saturating_add(to_u64(merged.bytes.len()));
        if bytes > MAX_PATCH_RANGE_BYTES {
            return Err(Error::Limit {
                what: "replaced bytes in the patch",
                value: bytes,
                max: MAX_PATCH_RANGE_BYTES,
            });
        }
        runs.splice(lo..hi, [merged]);
        self.total_ranges = ranges;
        self.total_bytes = bytes;
        Ok(())
    }

    /// Binds the edits into a patch.
    ///
    /// Ranges whose bytes the base already holds are dropped, and tensors
    /// left with none. The base is then read once: its whole-file digest and
    /// the touched tensors' digests are checked against the manifest, and
    /// the candidate's are computed with the replacement bytes in place,
    /// without writing anything. The candidate manifest is the base manifest
    /// with those digests replaced; nothing else in a manifest depends on
    /// tensor bytes, given that no layout changes. The whole-file digest is
    /// why this pass is needed: SHA-256 of a file cannot be derived from the
    /// digests of its parts.
    ///
    /// The other digests in the manifest (structure, metadata, untouched
    /// tensors, unclaimed regions) are taken as given; [`crate::apply`]
    /// recomputes every one of them from the written file.
    ///
    /// # Errors
    ///
    /// [`Error::NoChange`] if no byte changes, [`Error::ManifestMismatch`] if
    /// a digest the pass computes differs from the manifest's,
    /// [`Error::Tensor`] if the file changed during the pass, and
    /// [`Error::Patch`] or [`Error::Limit`] if the result breaks a rule.
    pub fn finish(&self) -> Result<Built> {
        let mut edits: Edits = BTreeMap::new();
        for (name, runs) in &self.runs {
            let info = self.info(name)?;
            let base = self.file.bytes(info)?;
            let mut kept = Vec::new();
            for run in runs {
                let start = to_usize(run.offset, "range offset")?;
                let before = base
                    .get(start..start.saturating_add(run.bytes.len()))
                    .ok_or(Error::Internal("a checked range is out of bounds"))?;
                if before != run.bytes.as_slice() {
                    kept.push((run.offset, before.to_vec(), run.bytes.clone()));
                }
            }
            if !kept.is_empty() {
                edits.insert(name.clone(), kept);
            }
        }
        if edits.is_empty() {
            return Err(Error::NoChange);
        }
        bind(self.file, self.manifest, edits)
    }
}

/// Hashes base and candidate and assembles the patch. Every range's
/// `before` is the base's bytes and differs from its `after`.
pub(crate) fn bind(file: &TensorFile, manifest: &Manifest, edits: Edits) -> Result<Built> {
    let bytes = file.as_bytes();
    // Absolute substitutions in file order.
    let mut subs: Vec<(usize, &[u8])> = Vec::new();
    let mut touched: Vec<(&str, &TensorInfo)> = Vec::new();
    for (name, ranges) in &edits {
        let info = file
            .tensor(name)
            .ok_or_else(|| Error::NoSuchTensor(name.clone()))?;
        touched.push((name, info));
        for (offset, _, after) in ranges {
            let at = info
                .offset
                .checked_add(*offset)
                .ok_or(Error::Internal("a range offset overflows"))?;
            subs.push((to_usize(at, "range offset")?, after.as_slice()));
        }
    }
    subs.sort_unstable_by_key(|s| s.0);

    let file_len = bytes.len();
    let (base_file, candidate) = thread::scope(|scope| {
        let hash_base = || hex_digest(bytes);
        let spawned = thread::Builder::new().spawn_scoped(scope, hash_base);
        let candidate = (|| -> Result<_> {
            let file_digest = substituted_digest(bytes, 0, file_len, &subs)?;
            let mut tensors = Vec::with_capacity(touched.len());
            for (name, info) in &touched {
                let start = to_usize(info.offset, "tensor offset")?;
                let end = start.saturating_add(to_usize(info.len, "tensor length")?);
                let before = hex_digest(file.bytes(info)?);
                let after = substituted_digest(bytes, start, end, &subs)?;
                tensors.push((name.to_string(), before, after));
            }
            Ok((file_digest, tensors))
        })();
        let base_file = match spawned {
            Ok(handle) => handle
                .join()
                .map_err(|_| Error::Internal("the hashing thread panicked")),
            // No thread: do the work here, with the same result.
            Err(_) => Ok(hash_base()),
        };
        (base_file, candidate)
    });
    let (candidate_file, tensor_digests) = candidate?;
    let base_file = base_file?;
    drop(subs);
    drop(touched);
    file.check_unchanged()?;

    if base_file != manifest.file_sha256 {
        return Err(Error::ManifestMismatch(format!(
            "the file's SHA-256 is {base_file}, the manifest says {}",
            manifest.file_sha256
        )));
    }
    let mut candidate_manifest = manifest.clone();
    candidate_manifest.file_sha256 = candidate_file.clone();
    let mut tensors: BTreeMap<String, TensorPatch> = BTreeMap::new();
    for ((name, before, after), (_, ranges)) in tensor_digests.into_iter().zip(edits) {
        let name = name.as_str();
        let recorded = manifest
            .tensors
            .get(name)
            .ok_or_else(|| Error::ManifestMismatch(format!("no tensor {name:?}")))?;
        if recorded.sha256 != before {
            return Err(Error::ManifestMismatch(format!(
                "tensor {name:?} has SHA-256 {before}, the manifest says {}",
                recorded.sha256
            )));
        }
        let info = file
            .tensor(name)
            .ok_or_else(|| Error::NoSuchTensor(name.to_string()))?;
        if let Some(digest) = candidate_manifest.tensors.get_mut(name) {
            digest.sha256.clone_from(&after);
        }
        tensors.insert(
            name.to_string(),
            tensor_patch(info.dtype, info.shape.clone(), before, after, ranges),
        );
    }
    let patch = Patch::new(
        manifest.root_sha256()?,
        manifest.file_sha256.clone(),
        candidate_manifest.root_sha256()?,
        candidate_file,
        tensors,
    )?;
    Ok(Built {
        patch,
        candidate: candidate_manifest,
    })
}

/// Calls `f` with the pieces of `[start, end)` of `base` with every
/// substitution inside that span in place, in order. Substitutions are
/// sorted, do not overlap, and each lies wholly inside or outside the span.
pub(crate) fn for_each_piece(
    base: &[u8],
    start: usize,
    end: usize,
    subs: &[(usize, &[u8])],
    mut f: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let mut cursor = start;
    let first = subs.partition_point(|s| s.0 < start);
    for &(at, bytes) in subs.get(first..).unwrap_or_default() {
        if at >= end {
            break;
        }
        let piece = base
            .get(cursor..at)
            .ok_or(Error::Internal("substitutions are out of order"))?;
        f(piece)?;
        f(bytes)?;
        cursor = at.saturating_add(bytes.len());
    }
    let tail = base
        .get(cursor..end)
        .ok_or(Error::Internal("a substitution runs past its span"))?;
    f(tail)
}

/// Bytes hashed per update, so progress through a mapping is sequential.
const CHUNK: usize = 1 << 20;

fn hex_digest(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    for chunk in bytes.chunks(CHUNK) {
        hasher.update(chunk);
    }
    hexstr::encode(&hasher.finalize())
}

fn substituted_digest(
    base: &[u8],
    start: usize,
    end: usize,
    subs: &[(usize, &[u8])],
) -> Result<String> {
    let mut hasher = Sha256::new();
    for_each_piece(base, start, end, subs, |piece| {
        for chunk in piece.chunks(CHUNK) {
            hasher.update(chunk);
        }
        Ok(())
    })?;
    Ok(hexstr::encode(&hasher.finalize()))
}

/// Refuses a manifest that does not describe the file's layout or lints, or
/// that carries a lint under which no patch is defined.
pub(crate) fn check_manifest_matches(file: &TensorFile, manifest: &Manifest) -> Result<()> {
    for code in REFUSED_LINTS {
        if manifest.lints.iter().any(|l| l == code) {
            return Err(Error::RefusedLint(code.to_string()));
        }
    }
    let mismatch = |what: String| Err(Error::ManifestMismatch(what));
    let lints: Vec<String> = file
        .lints()
        .into_iter()
        .map(|l| l.code().to_string())
        .collect();
    if lints != manifest.lints {
        return mismatch("the lints differ".to_string());
    }
    let layout = [
        (
            "format",
            file.format().label().to_string(),
            manifest.format.clone(),
        ),
        (
            "file_len",
            file.file_len().to_string(),
            manifest.file_len.to_string(),
        ),
        (
            "header_len",
            file.header_len().to_string(),
            manifest.header_len.to_string(),
        ),
        (
            "data_offset",
            file.data_offset().to_string(),
            manifest.data_offset.to_string(),
        ),
        (
            "tensor count",
            file.tensors().len().to_string(),
            manifest.tensors.len().to_string(),
        ),
        (
            "metadata count",
            file.metadata().len().to_string(),
            manifest.metadata.len().to_string(),
        ),
    ];
    for (what, in_file, in_manifest) in layout {
        if in_file != in_manifest {
            return mismatch(format!(
                "{what} is {in_file} in the file, {in_manifest} in the manifest"
            ));
        }
    }
    for info in file.tensors() {
        let Some(t) = manifest.tensors.get(&info.name) else {
            return mismatch(format!("no tensor {:?}", info.name));
        };
        if t.index != to_u64(info.index)
            || t.dtype != info.dtype.label()
            || t.shape != info.shape
            || t.offset != info.offset
            || t.len != info.len
            || t.extent != info.extent.label()
        {
            return mismatch(format!("tensor {:?} is laid out differently", info.name));
        }
    }
    Ok(())
}

/// Storage geometry of a 2-D tensor.
struct Matrix {
    rows: u64,
    cols: u64,
    row_bytes: u64,
}

impl Matrix {
    fn row_offset(&self, row: u64) -> Result<u64> {
        row.checked_mul(self.row_bytes)
            .ok_or(Error::Internal("a row offset overflows"))
    }
}

fn matrix(info: &TensorInfo, op: &'static str) -> Result<Matrix> {
    let (Some(rows), Some(cols)) = (info.rows(), info.cols()) else {
        return Err(Error::Unsupported {
            tensor: info.name.clone(),
            op,
            reason: format!(
                "it has {} dimensions; rows and columns are defined for 2-D tensors",
                info.shape.len()
            ),
        });
    };
    let row_bytes = info
        .dtype
        .byte_len(cols)
        .ok_or_else(|| Error::Unsupported {
            tensor: info.name.clone(),
            op,
            reason: format!(
                "a row of {cols} elements is not a whole number of {} blocks",
                info.dtype
            ),
        })?;
    Ok(Matrix {
        rows,
        cols,
        row_bytes,
    })
}

/// The dtypes value edits and ablation accept. `q8_0` says whether Q8_0 is
/// accepted for this operation.
fn value_dtype(info: &TensorInfo, op: &'static str, q8_0: bool) -> Result<()> {
    match info.dtype {
        Dtype::F32 | Dtype::F16 | Dtype::Bf16 | Dtype::F64 => Ok(()),
        Dtype::Q8_0 if q8_0 => Ok(()),
        other => Err(Error::Unsupported {
            tensor: info.name.clone(),
            op,
            reason: format!(
                "value edits are defined for f32, f16, bf16, f64 and (rows and ablation only) q8_0, not {other}; use a raw byte edit"
            ),
        }),
    }
}

/// The byte width of one element, for the plain float dtypes. Q8_0 is
/// refused with the reason.
fn element_width(info: &TensorInfo, op: &'static str) -> Result<u64> {
    if info.dtype == Dtype::Q8_0 {
        return Err(Error::Unsupported {
            tensor: info.name.clone(),
            op,
            reason:
                "a q8_0 element shares its block's scale with 31 neighbours, so writing \
                     a non-zero value would requantise the block and move them; set whole \
                     rows, ablate (zeroing is exact), or write the block bytes with a raw byte edit"
                    .to_string(),
        });
    }
    value_dtype(info, op, false)?;
    info.dtype
        .byte_len(1)
        .ok_or(Error::Internal("a float dtype has no element width"))
}

/// Checks that elements `[first, first + count)` exist and `count > 0`;
/// returns `first`.
fn element_range(info: &TensorInfo, first: u64, count: u64) -> Result<u64> {
    let end = first.checked_add(count);
    if count == 0 || end.is_none_or(|e| e > info.elements()) {
        return Err(Error::OutOfRange {
            tensor: info.name.clone(),
            reason: format!(
                "{count} elements from element {first} do not fit in its {} elements",
                info.elements()
            ),
        });
    }
    Ok(first)
}

fn check_index(info: &TensorInfo, axis: &str, index: u64, len: u64) -> Result<()> {
    if index >= len {
        return Err(Error::OutOfRange {
            tensor: info.name.clone(),
            reason: format!("{axis} {index} is out of range; it has {len}"),
        });
    }
    Ok(())
}

fn check_count(info: &TensorInfo, what: &str, got: u64, want: u64) -> Result<()> {
    if got != want {
        return Err(Error::OutOfRange {
            tensor: info.name.clone(),
            reason: format!("{got} {what}, expected {want}"),
        });
    }
    Ok(())
}

fn check_count_limit(len: u64) -> Result<()> {
    if len > MAX_PATCH_RANGE_BYTES {
        return Err(Error::Limit {
            what: "replaced bytes in one edit",
            value: len,
            max: MAX_PATCH_RANGE_BYTES,
        });
    }
    Ok(())
}
