//! The `selvedge.patch/1` document: types, validation, canonical text,
//! inversion and the review summary.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use selvedge_tensor::{canonical_json, escape_for_terminal, sha256_hex, Dtype};
use serde::{Deserialize, Serialize};

use crate::{
    hexstr, to_u64, Error, Result, MAX_PATCH_BYTES, MAX_PATCH_RANGES, MAX_PATCH_RANGE_BYTES,
    MAX_PATCH_TENSORS, PATCH_SCHEMA,
};

/// Longest tensor name, in bytes: the reader's limit for names in files.
const MAX_NAME_LEN: usize = 1024;
/// Most dimensions a tensor may have: the reader's safetensors limit.
const MAX_DIMS: usize = 64;

/// One replaced byte range of a tensor's stored bytes.
///
/// `offset` counts from the first byte of the tensor's data, not from the
/// start of the file, so a patch survives a change of layout elsewhere in
/// the file (see [`crate::rebase`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Range {
    offset: u64,
    before: Vec<u8>,
    after: Vec<u8>,
}

impl Range {
    /// Offset of the first replaced byte within the tensor's stored bytes.
    #[must_use]
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Number of replaced bytes; never zero.
    #[must_use]
    pub fn len(&self) -> u64 {
        to_u64(self.after.len())
    }

    /// Always `false`: a range replaces at least one byte. Present because
    /// [`Range::len`] is.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.after.is_empty()
    }

    /// The bytes the base holds at this range.
    #[must_use]
    pub fn before(&self) -> &[u8] {
        &self.before
    }

    /// The bytes the candidate holds at this range.
    #[must_use]
    pub fn after(&self) -> &[u8] {
        &self.after
    }

    fn end(&self) -> u64 {
        self.offset.saturating_add(self.len())
    }
}

/// Everything a patch says about one tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorPatch {
    dtype: Dtype,
    shape: Vec<u64>,
    before_sha256: String,
    after_sha256: String,
    ranges: Vec<Range>,
}

impl TensorPatch {
    /// The tensor's dtype, in base and candidate alike.
    #[must_use]
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// The tensor's shape as stored, in base and candidate alike.
    #[must_use]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    /// SHA-256 of the tensor's stored bytes in the base.
    #[must_use]
    pub fn before_sha256(&self) -> &str {
        &self.before_sha256
    }

    /// SHA-256 of the tensor's stored bytes in the candidate.
    #[must_use]
    pub fn after_sha256(&self) -> &str {
        &self.after_sha256
    }

    /// The replaced ranges, sorted by offset, neither overlapping nor
    /// adjacent.
    #[must_use]
    pub fn ranges(&self) -> &[Range] {
        &self.ranges
    }

    /// Byte length of the tensor's stored data, from its dtype and shape.
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        tensor_byte_len(self.dtype, &self.shape).unwrap_or(0)
    }
}

/// A declared edit: these ranges of these tensors of this file become these
/// bytes.
///
/// A `Patch` always satisfies every rule of the specification: it is built
/// only by [`crate::PatchBuilder::finish`], [`crate::rebase`],
/// [`Patch::invert`] and [`Patch::from_json`], each of which validates it.
/// Its identity is the SHA-256 of its canonical text, [`Patch::sha256`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Patch {
    base_root: String,
    base_file_sha256: String,
    candidate_root: String,
    candidate_file_sha256: String,
    tensors: BTreeMap<String, TensorPatch>,
}

impl Patch {
    /// Root digest of the base file's manifest.
    #[must_use]
    pub fn base_root(&self) -> &str {
        &self.base_root
    }

    /// SHA-256 of the whole base file.
    #[must_use]
    pub fn base_file_sha256(&self) -> &str {
        &self.base_file_sha256
    }

    /// Root digest of the manifest of the file the patch produces.
    #[must_use]
    pub fn candidate_root(&self) -> &str {
        &self.candidate_root
    }

    /// SHA-256 of the whole file the patch produces.
    #[must_use]
    pub fn candidate_file_sha256(&self) -> &str {
        &self.candidate_file_sha256
    }

    /// The touched tensors by name.
    #[must_use]
    pub fn tensors(&self) -> &BTreeMap<String, TensorPatch> {
        &self.tensors
    }

    /// Number of ranges over all tensors.
    #[must_use]
    pub fn range_count(&self) -> u64 {
        self.tensors
            .values()
            .map(|t| to_u64(t.ranges.len()))
            .fold(0, u64::saturating_add)
    }

    /// Number of replaced bytes over all ranges.
    #[must_use]
    pub fn range_bytes(&self) -> u64 {
        self.tensors
            .values()
            .flat_map(|t| &t.ranges)
            .map(Range::len)
            .fold(0, u64::saturating_add)
    }

    /// The patch that takes the candidate back to the base.
    ///
    /// Roots, file digests, tensor digests and every range's bytes swap
    /// sides. The patch carries the bytes it replaces, so no file is needed:
    /// applying a patch and then its inverse reproduces the base byte for
    /// byte, and `p.invert().invert() == p`.
    #[must_use]
    pub fn invert(&self) -> Patch {
        Patch {
            base_root: self.candidate_root.clone(),
            base_file_sha256: self.candidate_file_sha256.clone(),
            candidate_root: self.base_root.clone(),
            candidate_file_sha256: self.base_file_sha256.clone(),
            tensors: self
                .tensors
                .iter()
                .map(|(name, t)| {
                    let inverse = TensorPatch {
                        dtype: t.dtype,
                        shape: t.shape.clone(),
                        before_sha256: t.after_sha256.clone(),
                        after_sha256: t.before_sha256.clone(),
                        ranges: t
                            .ranges
                            .iter()
                            .map(|r| Range {
                                offset: r.offset,
                                before: r.after.clone(),
                                after: r.before.clone(),
                            })
                            .collect(),
                    };
                    (name.clone(), inverse)
                })
                .collect(),
        }
    }

    /// The patch as canonical JSON (the canonical form of the manifest
    /// specification, section 11): keys sorted, two-space indentation, a
    /// trailing newline, printable ASCII only.
    ///
    /// # Errors
    ///
    /// [`Error::Internal`] if serialisation fails, which it cannot for a
    /// valid patch.
    pub fn to_canonical_json(&self) -> Result<String> {
        let value = serde_json::to_value(self.to_wire())
            .map_err(|_| Error::Internal("a patch failed to serialise"))?;
        Ok(canonical_json(&value))
    }

    /// SHA-256 of [`Patch::to_canonical_json`]: the patch's identity.
    ///
    /// # Errors
    ///
    /// As for [`Patch::to_canonical_json`].
    pub fn sha256(&self) -> Result<String> {
        Ok(sha256_hex(self.to_canonical_json()?.as_bytes()))
    }

    /// Parses and checks a patch document.
    ///
    /// Refuses a document longer than [`MAX_PATCH_BYTES`] before parsing it,
    /// unknown, missing or repeated members, a different schema or
    /// algorithm, and anything section 5 of the specification forbids.
    ///
    /// # Errors
    ///
    /// [`Error::Limit`] for an oversized document or one over a count limit,
    /// and [`Error::Patch`] describing the first other problem.
    pub fn from_json(text: &str) -> Result<Self> {
        let len = to_u64(text.len());
        if len > MAX_PATCH_BYTES {
            return Err(Error::Limit {
                what: "patch size",
                value: len,
                max: MAX_PATCH_BYTES,
            });
        }
        let wire: WirePatch = serde_json::from_str(text)
            .map_err(|e| Error::Patch(escape_for_terminal(&e.to_string())))?;
        Self::from_wire(wire)
    }

    /// Builds a patch from parts, checking every rule.
    pub(crate) fn new(
        base_root: String,
        base_file_sha256: String,
        candidate_root: String,
        candidate_file_sha256: String,
        tensors: BTreeMap<String, TensorPatch>,
    ) -> Result<Self> {
        let patch = Patch {
            base_root,
            base_file_sha256,
            candidate_root,
            candidate_file_sha256,
            tensors,
        };
        patch.validate()?;
        Ok(patch)
    }

    fn to_wire(&self) -> WirePatch {
        WirePatch {
            schema: PATCH_SCHEMA.to_string(),
            algorithm: "sha256".to_string(),
            base_root: self.base_root.clone(),
            base_file_sha256: self.base_file_sha256.clone(),
            candidate_root: self.candidate_root.clone(),
            candidate_file_sha256: self.candidate_file_sha256.clone(),
            tensors: self
                .tensors
                .iter()
                .map(|(name, t)| {
                    let wire = WireTensor {
                        dtype: t.dtype.label(),
                        shape: t.shape.clone(),
                        before_sha256: t.before_sha256.clone(),
                        after_sha256: t.after_sha256.clone(),
                        ranges: t
                            .ranges
                            .iter()
                            .map(|r| WireRange {
                                offset: r.offset,
                                before: hexstr::encode(&r.before),
                                after: hexstr::encode(&r.after),
                            })
                            .collect(),
                    };
                    (name.clone(), wire)
                })
                .collect(),
        }
    }

    fn from_wire(wire: WirePatch) -> Result<Self> {
        let bad = |what: String| Error::Patch(what);
        if wire.schema != PATCH_SCHEMA {
            return Err(bad(format!(
                "schema {:?}, expected {PATCH_SCHEMA:?}",
                wire.schema
            )));
        }
        if wire.algorithm != "sha256" {
            return Err(bad(format!(
                "algorithm {:?}, expected \"sha256\"",
                wire.algorithm
            )));
        }
        let count = to_u64(wire.tensors.len());
        if count > MAX_PATCH_TENSORS {
            return Err(Error::Limit {
                what: "tensors in the patch",
                value: count,
                max: MAX_PATCH_TENSORS,
            });
        }
        let mut tensors = BTreeMap::new();
        for (name, t) in wire.tensors {
            let dtype = t
                .dtype
                .parse::<Dtype>()
                .ok()
                .filter(|d| !matches!(d, Dtype::Unknown(_)))
                .ok_or_else(|| bad(format!("tensor {name:?} has unknown dtype {:?}", t.dtype)))?;
            let mut ranges = Vec::with_capacity(t.ranges.len().min(1024));
            for (i, r) in t.ranges.into_iter().enumerate() {
                let hex = |text: &str, side: &str| {
                    hexstr::decode(text).ok_or_else(|| {
                        bad(format!(
                            "tensor {name:?} range {i}: {side} is not lowercase hex of whole bytes"
                        ))
                    })
                };
                ranges.push(Range {
                    offset: r.offset,
                    before: hex(&r.before, "before")?,
                    after: hex(&r.after, "after")?,
                });
            }
            let patch = TensorPatch {
                dtype,
                shape: t.shape,
                before_sha256: t.before_sha256,
                after_sha256: t.after_sha256,
                ranges,
            };
            tensors.insert(name, patch);
        }
        Patch::new(
            wire.base_root,
            wire.base_file_sha256,
            wire.candidate_root,
            wire.candidate_file_sha256,
            tensors,
        )
    }

    /// Checks every rule of section 5 of the specification.
    fn validate(&self) -> Result<()> {
        let bad = |what: String| Err(Error::Patch(what));
        let digests = [
            ("base_root", &self.base_root),
            ("base_file_sha256", &self.base_file_sha256),
            ("candidate_root", &self.candidate_root),
            ("candidate_file_sha256", &self.candidate_file_sha256),
        ];
        for (what, digest) in digests {
            if !hexstr::is_digest(digest) {
                return bad(format!("{what} is not a SHA-256 hex digest"));
            }
        }
        if self.base_root == self.candidate_root {
            return bad("base_root equals candidate_root: the patch changes nothing".to_string());
        }
        if self.base_file_sha256 == self.candidate_file_sha256 {
            return bad(
                "base_file_sha256 equals candidate_file_sha256: the patch changes nothing"
                    .to_string(),
            );
        }
        if self.tensors.is_empty() {
            return bad("the patch touches no tensor".to_string());
        }
        let count = to_u64(self.tensors.len());
        if count > MAX_PATCH_TENSORS {
            return Err(Error::Limit {
                what: "tensors in the patch",
                value: count,
                max: MAX_PATCH_TENSORS,
            });
        }
        let ranges = self.range_count();
        if ranges > MAX_PATCH_RANGES {
            return Err(Error::Limit {
                what: "ranges in the patch",
                value: ranges,
                max: MAX_PATCH_RANGES,
            });
        }
        let bytes = self.range_bytes();
        if bytes > MAX_PATCH_RANGE_BYTES {
            return Err(Error::Limit {
                what: "replaced bytes in the patch",
                value: bytes,
                max: MAX_PATCH_RANGE_BYTES,
            });
        }
        for (name, t) in &self.tensors {
            if name.is_empty() || name.len() > MAX_NAME_LEN || name.contains('\0') {
                return bad(format!(
                    "tensor name {name:?} is empty, longer than {MAX_NAME_LEN} bytes or contains NUL"
                ));
            }
            if matches!(t.dtype, Dtype::Unknown(_)) {
                return bad(format!("tensor {name:?} has an unknown dtype"));
            }
            if t.shape.len() > MAX_DIMS {
                return bad(format!(
                    "tensor {name:?} has more than {MAX_DIMS} dimensions"
                ));
            }
            let Some(len) = tensor_byte_len(t.dtype, &t.shape) else {
                return bad(format!(
                    "tensor {name:?}: shape {:?} is not a whole number of {} blocks or overflows",
                    t.shape, t.dtype
                ));
            };
            for (what, digest) in [("before", &t.before_sha256), ("after", &t.after_sha256)] {
                if !hexstr::is_digest(digest) {
                    return bad(format!(
                        "tensor {name:?} {what}_sha256 is not a SHA-256 hex digest"
                    ));
                }
            }
            if t.before_sha256 == t.after_sha256 {
                return bad(format!(
                    "tensor {name:?}: before_sha256 equals after_sha256"
                ));
            }
            if t.ranges.is_empty() {
                return bad(format!("tensor {name:?} has no ranges"));
            }
            let mut previous_end: Option<u64> = None;
            for (i, r) in t.ranges.iter().enumerate() {
                if r.after.is_empty() || r.before.len() != r.after.len() {
                    return bad(format!(
                        "tensor {name:?} range {i}: before and after must be non-empty and of equal length"
                    ));
                }
                if r.before == r.after {
                    return bad(format!("tensor {name:?} range {i}: before equals after"));
                }
                let end = r.offset.checked_add(r.len());
                if end.is_none_or(|e| e > len) {
                    return bad(format!(
                        "tensor {name:?} range {i}: [{}, +{}) runs past the tensor's {len} bytes",
                        r.offset,
                        r.len()
                    ));
                }
                if previous_end.is_some_and(|p| r.offset <= p) {
                    return bad(format!(
                        "tensor {name:?} range {i}: ranges must be sorted by offset, with at least one byte between neighbours"
                    ));
                }
                previous_end = Some(r.end());
            }
        }
        Ok(())
    }

    /// A human-readable account of the patch for review.
    ///
    /// Lists the bound roots and file digests, then each tensor with its
    /// dtype, shape and digests, then its ranges. For F32, F16, BF16 and F64
    /// ranges that cover whole elements, and Q8_0 ranges that cover whole
    /// blocks, the old and new values are shown decoded; otherwise the bytes
    /// are shown in hex. Long lists are cut short with a count of what was
    /// left out. Tensor names are escaped for the terminal.
    #[must_use]
    pub fn summary(&self) -> String {
        const MAX_RANGES_SHOWN: usize = 16;
        const MAX_VALUES_SHOWN: usize = 8;
        let mut out = String::new();
        // Writing to a String never fails.
        let _ = writeln!(out, "{PATCH_SCHEMA}");
        let _ = writeln!(out, "base       root {}", self.base_root);
        let _ = writeln!(out, "           file {}", self.base_file_sha256);
        let _ = writeln!(out, "candidate  root {}", self.candidate_root);
        let _ = writeln!(out, "           file {}", self.candidate_file_sha256);
        let _ = writeln!(
            out,
            "{} tensor(s), {} range(s), {} byte(s) replaced",
            self.tensors.len(),
            self.range_count(),
            self.range_bytes()
        );
        for (name, t) in &self.tensors {
            let replaced: u64 = t.ranges.iter().map(Range::len).fold(0, u64::saturating_add);
            let _ = writeln!(
                out,
                "\ntensor \"{}\"  {}  {:?}  {} range(s), {replaced} of {} byte(s)",
                escape_for_terminal(name),
                t.dtype,
                t.shape,
                t.ranges.len(),
                t.byte_len()
            );
            let _ = writeln!(out, "  before {}", t.before_sha256);
            let _ = writeln!(out, "  after  {}", t.after_sha256);
            for r in t.ranges.iter().take(MAX_RANGES_SHOWN) {
                let _ = write!(out, "  @{} +{}: ", r.offset, r.len());
                match (
                    decode_for_display(t.dtype, r.offset, &r.before),
                    decode_for_display(t.dtype, r.offset, &r.after),
                ) {
                    (Some((first, old)), Some((_, new))) => {
                        let shown = old.len().min(MAX_VALUES_SHOWN);
                        let pairs: Vec<String> = old
                            .iter()
                            .zip(&new)
                            .take(shown)
                            .map(|(a, b)| format!("{a} -> {b}"))
                            .collect();
                        let _ = write!(out, "element {first}: {}", pairs.join(", "));
                        if old.len() > shown {
                            let _ = write!(out, ", ... {} more", old.len().saturating_sub(shown));
                        }
                    }
                    _ => {
                        let shown = r.before.len().min(32);
                        let cut = if r.before.len() > shown { "..." } else { "" };
                        let _ = write!(
                            out,
                            "{}{cut} -> {}{cut}",
                            hexstr::encode(r.before.get(..shown).unwrap_or_default()),
                            hexstr::encode(r.after.get(..shown).unwrap_or_default())
                        );
                    }
                }
                out.push('\n');
            }
            if t.ranges.len() > MAX_RANGES_SHOWN {
                let _ = writeln!(
                    out,
                    "  ... {} more range(s)",
                    t.ranges.len().saturating_sub(MAX_RANGES_SHOWN)
                );
            }
        }
        out
    }
}

/// Byte length of a tensor of `dtype` and `shape`, if it is whole and fits.
pub(crate) fn tensor_byte_len(dtype: Dtype, shape: &[u64]) -> Option<u64> {
    let elements = shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    dtype.byte_len(elements)
}

/// The values a range covers, with the index of the first, when the range
/// covers whole elements (or whole Q8_0 blocks) of a dtype that decodes.
fn decode_for_display(dtype: Dtype, offset: u64, bytes: &[u8]) -> Option<(u64, Vec<String>)> {
    let block = dtype.block()?;
    if !matches!(
        dtype,
        Dtype::F32 | Dtype::F16 | Dtype::Bf16 | Dtype::F64 | Dtype::Q8_0
    ) || offset.checked_rem(block.bytes)? != 0
        || to_u64(bytes.len()).checked_rem(block.bytes)? != 0
    {
        return None;
    }
    let first = offset
        .checked_div(block.bytes)?
        .checked_mul(block.elements)?;
    let values = if dtype == Dtype::F64 {
        bytes
            .chunks_exact(8)
            .map(|c| <[u8; 8]>::try_from(c).map(|a| f64::from_le_bytes(a).to_string()))
            .collect::<std::result::Result<Vec<_>, _>>()
            .ok()?
    } else {
        let mut decoded = Vec::new();
        dtype.decode_f32_into(bytes, &mut decoded).ok()?;
        decoded.iter().map(f32::to_string).collect()
    };
    Some((first, values))
}

/// The document as serde sees it.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WirePatch {
    schema: String,
    algorithm: String,
    base_root: String,
    base_file_sha256: String,
    candidate_root: String,
    candidate_file_sha256: String,
    #[serde(deserialize_with = "unique_map")]
    tensors: BTreeMap<String, WireTensor>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireTensor {
    dtype: String,
    shape: Vec<u64>,
    before_sha256: String,
    after_sha256: String,
    ranges: Vec<WireRange>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireRange {
    offset: u64,
    before: String,
    after: String,
}

/// Deserialises a JSON object into a map, refusing repeated keys.
///
/// serde's own map impls keep the last of two equal keys without complaint,
/// which would let two readers of one patch see different edits.
fn unique_map<'de, D, V>(deserializer: D) -> std::result::Result<BTreeMap<String, V>, D::Error>
where
    D: serde::Deserializer<'de>,
    V: Deserialize<'de>,
{
    struct UniqueMap<V>(std::marker::PhantomData<V>);

    impl<'de, V: Deserialize<'de>> serde::de::Visitor<'de> for UniqueMap<V> {
        type Value = BTreeMap<String, V>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a JSON object with unique keys")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut access: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut map = BTreeMap::new();
            while let Some(key) = access.next_key::<String>()? {
                if map.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!("duplicate key {key:?}")));
                }
                let value = access.next_value()?;
                map.insert(key, value);
            }
            Ok(map)
        }
    }

    deserializer.deserialize_map(UniqueMap(std::marker::PhantomData))
}

/// Builds a [`TensorPatch`]; used by the builder.
pub(crate) fn tensor_patch(
    dtype: Dtype,
    shape: Vec<u64>,
    before_sha256: String,
    after_sha256: String,
    ranges: Vec<(u64, Vec<u8>, Vec<u8>)>,
) -> TensorPatch {
    TensorPatch {
        dtype,
        shape,
        before_sha256,
        after_sha256,
        ranges: ranges
            .into_iter()
            .map(|(offset, before, after)| Range {
                offset,
                before,
                after,
            })
            .collect(),
    }
}
