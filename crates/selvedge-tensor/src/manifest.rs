//! Reproducible SHA-256 manifests of checkpoint files.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::dtype::unknown_label_id;
use crate::file::{decode_entry, parse_structure, stored_bytes, Extent, Format, TensorFile};
use crate::hash::{self, Threads, Tile};
use crate::meta::ValueKind;
use crate::{
    canonical, escape_for_terminal, hex, lint, to_u64, Diff, Dtype, Error, Lint, Result, ALGORITHM,
    MANIFEST_SCHEMA, MAX_MANIFEST_BYTES, TYPE_TABLE,
};

/// Digest of one metadata value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct MetaDigest {
    /// Value kind label, such as `"string"` or `"array<string>"` (see
    /// [`crate::ValueKind::label`]).
    pub kind: String,
    /// Array length; 1 for a scalar.
    pub count: u64,
    /// Length of the stored value bytes (see [`crate::MetaEntry`]).
    pub len: u64,
    /// SHA-256 of the stored value bytes, exactly as stored.
    pub sha256: String,
    /// Scalars, and strings of at most 120 characters (decoded lossily);
    /// `None` for arrays and longer strings. Always written, as `null` when
    /// `None`; a document without it is refused.
    #[serde(deserialize_with = "nullable")]
    pub preview: Option<String>,
}

/// Digest of one tensor's raw stored bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct TensorDigest {
    /// Position in the file's directory.
    pub index: u64,
    /// Dtype label (see [`crate::Dtype::label`]).
    pub dtype: String,
    /// Dimensions as stored (see [`crate::TensorInfo::shape`]; the order
    /// follows from the manifest's `format`).
    pub shape: Vec<u64>,
    /// Absolute offset of the data.
    pub offset: u64,
    /// Data length in bytes.
    pub len: u64,
    /// `"computed"` from dtype and shape, or `"inferred"` from the layout for
    /// an unknown dtype (see [`crate::Extent`]).
    pub extent: String,
    /// SHA-256 of the raw stored bytes; never of dequantised values.
    pub sha256: String,
}

/// A run of bytes that neither the structure nor any tensor claims.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Region {
    /// Absolute offset.
    pub offset: u64,
    /// Length in bytes; never zero.
    pub len: u64,
    /// SHA-256 of the bytes.
    pub sha256: String,
    /// Whether every byte is zero, as alignment padding normally is.
    pub zero: bool,
}

/// A reproducible SHA-256 record of a checkpoint file.
///
/// A manifest holds no path, host name or time, so the same file always
/// yields the same canonical JSON from the same version of this crate. It
/// depends on the file's bytes and, for a file with an unknown GGML type id
/// (the [`Lint::UnknownType`] lint), on this crate's type table, recorded
/// as `type_table`: a later table that knows the id would compute that
/// tensor's extent differently.
///
/// The file is partitioned into the structure `[0, header_len)`, the tensors'
/// data and the `unclaimed` regions; every byte is in exactly one, and each
/// has a digest. Metadata digests are finer-grained views inside the structure.
///
/// `==` compares every field, `type_table` included. Whether two manifests
/// describe the same file is [`Diff::is_identical`], which ignores a
/// different `type_table` unless either side has a tensor of unknown type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Manifest {
    /// Always [`MANIFEST_SCHEMA`].
    pub schema: String,
    /// Always [`ALGORITHM`], `"sha256"`.
    pub algorithm: String,
    /// `"gguf"` or `"safetensors"`.
    pub format: String,
    /// GGUF version; `None` for safetensors. Always written, as `null` when
    /// `None`.
    #[serde(deserialize_with = "nullable")]
    pub format_version: Option<u32>,
    /// GGUF data alignment; `None` for safetensors. Always written, as
    /// `null` when `None`.
    #[serde(deserialize_with = "nullable")]
    pub alignment: Option<u64>,
    /// The GGML type table this manifest was computed with: [`TYPE_TABLE`].
    /// Manifests that carry the `unknown-type` lint are comparable only
    /// when this is equal.
    pub type_table: u32,
    /// File length in bytes.
    pub file_len: u64,
    /// SHA-256 of the whole file; equals the output of `sha256sum`.
    pub file_sha256: String,
    /// Length of the fixed header plus directory.
    pub header_len: u64,
    /// SHA-256 of bytes `[0, header_len)`.
    pub structure_sha256: String,
    /// Absolute offset of the data section.
    pub data_offset: u64,
    /// Conformance findings as sorted, de-duplicated [`Lint`] codes; empty
    /// for a conformant file.
    pub lints: Vec<String>,
    /// Metadata digests by key. A document repeating a key is refused.
    #[serde(deserialize_with = "unique_map")]
    pub metadata: BTreeMap<String, MetaDigest>,
    /// Tensor digests by name. A document repeating a name is refused.
    #[serde(deserialize_with = "unique_map")]
    pub tensors: BTreeMap<String, TensorDigest>,
    /// Unclaimed regions in offset order. The padding between the structure
    /// and the data section, if any, is always a region of its own.
    pub unclaimed: Vec<Region>,
}

/// Deserialises an optional value whose member must be present, as `null`
/// or a value. (serde reads a missing `Option` field as `None` unless a
/// field has its own deserialiser.)
fn nullable<'de, D, T>(deserializer: D) -> std::result::Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

/// Deserialises a JSON object into a map, refusing repeated keys.
///
/// serde's own map impls keep the last of two equal keys without complaint,
/// which would let two readers of one manifest see different digests.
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

/// Where each digested run of the file came from.
enum Origin {
    Tensor(usize),
    Unclaimed,
}

impl TensorFile {
    /// Computes the manifest in one pass over the file.
    ///
    /// Reads every byte once, in offset order (see the crate-level notes on
    /// the hashing pass): the structure, tensor and unclaimed-region digests
    /// and the whole-file digest come from that one read. The pass re-parses
    /// its own copy of the structure, and metadata digests and previews are
    /// taken from that copy. A second thread hashes the whole file when one
    /// can be spawned.
    ///
    /// # Errors
    ///
    /// [`Error::Changed`] if the file on disk changed during the pass (see
    /// [`TensorFile::check_unchanged`]) or its structure no longer matches
    /// the directory read at open, and [`Error::Allocation`] if a chunk
    /// buffer cannot be allocated.
    pub fn manifest(&self) -> Result<Manifest> {
        self.manifest_with(Threads::Pipelined)
    }

    /// The file's conformance lints, sorted by code; empty for a conformant
    /// file. The same findings [`TensorFile::manifest`] records, without
    /// hashing: only the unclaimed bytes (padding, gaps, trailing bytes)
    /// are read.
    #[must_use]
    pub fn lints(&self) -> Vec<Lint> {
        let non_zero = self.unclaimed().into_iter().any(|(offset, len)| {
            self.range(offset, len)
                .is_some_and(|bytes| bytes.iter().any(|&b| b != 0))
        });
        lint::compute(self.parsed(), self.file_len(), non_zero)
    }

    pub(crate) fn manifest_with(&self, threads: Threads) -> Result<Manifest> {
        let parsed = self.parsed();
        let mut runs: Vec<(u64, u64, Origin)> = parsed
            .tensors
            .iter()
            .filter(|t| t.len > 0)
            .map(|t| (t.offset, t.len, Origin::Tensor(t.index)))
            .collect();
        let gaps = self.unclaimed();
        runs.extend(
            gaps.iter()
                .map(|&(offset, len)| (offset, len, Origin::Unclaimed)),
        );
        runs.sort_unstable_by_key(|run| run.0);
        let tiles: Vec<Tile> = runs
            .iter()
            .map(|(offset, len, origin)| Tile {
                offset: *offset,
                len: *len,
                check_zero: matches!(origin, Origin::Unclaimed),
            })
            .collect();

        self.advise_sequential(true);
        let pass = hash::run(self.as_bytes(), parsed.header_len, &tiles, threads);
        self.advise_sequential(false);
        let pass = pass?;

        let reparsed = parse_structure(&pass.structure, parsed.format, self.file_len())
            .map_err(|e| Error::Changed(format!("the header no longer parses: {e}")))?;
        if &reparsed != parsed {
            return Err(Error::Changed(
                "the header no longer matches the directory read at open".to_string(),
            ));
        }

        let empty: [u8; 32] = Sha256::digest([]).into();
        let mut tensor_digest: Vec<[u8; 32]> = vec![empty; parsed.tensors.len()];
        let mut unclaimed = Vec::with_capacity(gaps.len());
        for ((offset, len, origin), hashed) in runs.iter().zip(&pass.tiles) {
            match origin {
                Origin::Tensor(index) => {
                    let slot = tensor_digest
                        .get_mut(*index)
                        .ok_or(Error::Internal("a tensor index is out of range"))?;
                    *slot = hashed.digest;
                }
                Origin::Unclaimed => unclaimed.push(Region {
                    offset: *offset,
                    len: *len,
                    sha256: hex(&hashed.digest),
                    zero: hashed.zero,
                }),
            }
        }

        let mut tensors = BTreeMap::new();
        for (tensor, digest) in parsed.tensors.iter().zip(&tensor_digest) {
            tensors.insert(
                tensor.name.clone(),
                TensorDigest {
                    index: to_u64(tensor.index),
                    dtype: tensor.dtype.label(),
                    shape: tensor.shape.clone(),
                    offset: tensor.offset,
                    len: tensor.len,
                    extent: tensor.extent.label().to_string(),
                    sha256: hex(digest),
                },
            );
        }

        let mut metadata = BTreeMap::new();
        for entry in &parsed.metadata {
            let stored = stored_bytes(entry, &pass.structure)?;
            let preview = decode_entry(entry, &pass.structure)?.preview();
            metadata.insert(
                entry.key.clone(),
                MetaDigest {
                    kind: entry.kind.label(),
                    count: entry.count,
                    len: entry.len,
                    sha256: hex(&Sha256::digest(stored)),
                    preview,
                },
            );
        }

        let non_zero = unclaimed.iter().any(|r| !r.zero);
        let lints = lint::compute(parsed, self.file_len(), non_zero)
            .into_iter()
            .map(|lint| lint.code().to_string())
            .collect();

        self.check_unchanged()?;
        Ok(Manifest {
            schema: MANIFEST_SCHEMA.to_string(),
            algorithm: ALGORITHM.to_string(),
            format: parsed.format.label().to_string(),
            format_version: parsed.version,
            alignment: parsed.alignment,
            type_table: TYPE_TABLE,
            file_len: self.file_len(),
            file_sha256: hex(&pass.file),
            header_len: parsed.header_len,
            structure_sha256: hex(&pass.structure_digest),
            data_offset: parsed.data_offset,
            lints,
            metadata,
            tensors,
            unclaimed,
        })
    }
}

fn is_digest(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl Manifest {
    fn to_value(&self) -> Result<serde_json::Value> {
        serde_json::to_value(self).map_err(|_| Error::Internal("a manifest failed to serialise"))
    }

    /// The manifest as canonical JSON: keys sorted by byte order, two-space
    /// indentation, a trailing newline, `"` and `\` escaped with a
    /// backslash, and every code point outside U+0020 to U+007E written as
    /// `\uXXXX` (lowercase, per UTF-16 unit). The text is printable ASCII,
    /// has exactly one form for each manifest and does not depend on the
    /// compiler's Unicode tables. Identical manifests give identical text.
    ///
    /// The text is derived from the manifest's serde form, so every field is
    /// covered.
    ///
    /// # Errors
    ///
    /// [`Error::Limit`] if the text would exceed [`MAX_MANIFEST_BYTES`],
    /// which a manifest computed by [`TensorFile::manifest`] never does (see
    /// [`crate::manifest_size_bound`]) but one edited in memory can. Its
    /// `value` is the size measuring had reached when it stopped: a lower
    /// bound on the full size. Nothing is allocated for refused text.
    pub fn to_canonical_json(&self) -> Result<String> {
        canonical::to_string_capped(&self.to_value()?, MAX_MANIFEST_BYTES).map_err(|exceeded| {
            Error::Limit {
                what: "manifest size (measured so far)",
                value: to_u64(exceeded.0),
                max: MAX_MANIFEST_BYTES,
            }
        })
    }

    /// SHA-256 of [`Manifest::to_canonical_json`]: one digest naming the manifest.
    ///
    /// # Errors
    ///
    /// As for [`Manifest::to_canonical_json`].
    pub fn root_sha256(&self) -> Result<String> {
        Ok(hex(&Sha256::digest(self.to_canonical_json()?.as_bytes())))
    }

    /// Parses and checks a manifest document.
    ///
    /// Unknown or missing fields are refused (`format_version`, `alignment`
    /// and `preview` must be present, if only as `null`), as are a different
    /// schema or algorithm, an unknown format, kind, dtype, extent or lint
    /// label, any digest that is not 64 lowercase hex digits, unclaimed
    /// regions that are empty, unsorted, overlapping or outside
    /// `[header_len, file_len)`, a `format_version` or `alignment` that is
    /// `null` for GGUF or not `null` for safetensors, and an `unknown(<id>)`
    /// dtype that is not in canonical decimal or names an id the manifest's
    /// `type_table` knows.
    ///
    /// # Errors
    ///
    /// [`Error::Manifest`] describing the first problem, or [`Error::Limit`]
    /// if the text is longer than [`MAX_MANIFEST_BYTES`].
    pub fn from_json(text: &str) -> Result<Self> {
        let len = to_u64(text.len());
        if len > MAX_MANIFEST_BYTES {
            return Err(Error::Limit {
                what: "manifest size",
                value: len,
                max: MAX_MANIFEST_BYTES,
            });
        }
        let manifest: Manifest = serde_json::from_str(text)
            .map_err(|e| Error::Manifest(escape_for_terminal(&e.to_string())))?;
        manifest.validate()?;
        Ok(manifest)
    }

    fn validate(&self) -> Result<()> {
        let bad = |what: String| Err(Error::Manifest(what));
        if self.schema != MANIFEST_SCHEMA {
            return bad(format!(
                "schema {:?}, expected {MANIFEST_SCHEMA:?}",
                self.schema
            ));
        }
        if self.algorithm != ALGORITHM {
            return bad(format!(
                "algorithm {:?}, expected {ALGORITHM:?}",
                self.algorithm
            ));
        }
        let Some(format) = Format::from_label(&self.format) else {
            return bad(format!("unknown format {:?}", self.format));
        };
        let gguf = format == Format::Gguf;
        if self.format_version.is_some() != gguf || self.alignment.is_some() != gguf {
            return bad(format!(
                "format_version and alignment must be {} for format {:?}",
                if gguf { "numbers" } else { "null" },
                self.format
            ));
        }
        let digests = [
            ("file_sha256", &self.file_sha256),
            ("structure_sha256", &self.structure_sha256),
        ];
        for (what, digest) in digests {
            if !is_digest(digest) {
                return bad(format!("{what} is not a SHA-256 hex digest"));
            }
        }
        for (key, m) in &self.metadata {
            if !is_digest(&m.sha256) {
                return bad(format!("metadata {key:?} digest is not SHA-256 hex"));
            }
            if ValueKind::from_label(&m.kind).is_none() {
                return bad(format!("metadata {key:?} has unknown kind {:?}", m.kind));
            }
        }
        for (name, t) in &self.tensors {
            if !is_digest(&t.sha256) {
                return bad(format!("tensor {name:?} digest is not SHA-256 hex"));
            }
            if !self.is_dtype_label(&t.dtype) {
                return bad(format!("tensor {name:?} has unknown dtype {:?}", t.dtype));
            }
            if Extent::from_label(&t.extent).is_none() {
                return bad(format!("tensor {name:?} has unknown extent {:?}", t.extent));
            }
        }
        let mut cursor = self.header_len;
        for region in &self.unclaimed {
            if !is_digest(&region.sha256) {
                return bad(format!(
                    "unclaimed region at {} digest is not SHA-256 hex",
                    region.offset
                ));
            }
            let end = region.offset.checked_add(region.len);
            if region.len == 0 || region.offset < cursor || end.is_none_or(|e| e > self.file_len) {
                return bad(format!(
                    "unclaimed region at {} is empty, out of order, overlapping or outside the file",
                    region.offset
                ));
            }
            cursor = end.unwrap_or(u64::MAX);
        }
        let mut previous: Option<&str> = None;
        for code in &self.lints {
            if code.parse::<Lint>().is_err() {
                return bad(format!("unknown lint {code:?}"));
            }
            if previous.is_some_and(|p| p >= code.as_str()) {
                return bad("lints are not sorted and unique".to_string());
            }
            previous = Some(code);
        }
        Ok(())
    }

    /// Whether `label` is a dtype label this manifest may carry: a named
    /// label, or `unknown(<id>)` in canonical decimal for an id that the
    /// manifest's own type table does not know. Tables only grow, so a table
    /// of `type_table` ids knows exactly the ids below `type_table` that this
    /// crate's table knows, plus, if it is larger, ids this crate cannot
    /// judge.
    fn is_dtype_label(&self, label: &str) -> bool {
        match unknown_label_id(label) {
            Some(id) => matches!(Dtype::from_ggml(id), Dtype::Unknown(_)) || id >= self.type_table,
            None => !label.starts_with("unknown(") && label.parse::<Dtype>().is_ok(),
        }
    }

    /// Compares this manifest (the expected side) with `other` (the actual side).
    #[must_use]
    pub fn diff(&self, other: &Manifest) -> Diff {
        Diff::between(self, other)
    }
}

/// Recomputes the manifest of the file at `path` and compares it with `expected`.
///
/// The returned [`Diff`] treats `expected` as the old side, so "added" means
/// present in the file but not in the manifest.
///
/// # Errors
///
/// Any error from [`TensorFile::open`] or [`TensorFile::manifest`].
pub fn verify(path: impl AsRef<Path>, expected: &Manifest) -> Result<Diff> {
    let actual = TensorFile::open(path)?.manifest()?;
    Ok(expected.diff(&actual))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test fixtures")]
mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        let header =
            br#"{"__metadata__":{"k":"v"},"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut bytes = to_u64(header.len()).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0, 0, 128, 63, 0, 0, 0, 64]);
        bytes
    }

    #[test]
    fn one_and_two_thread_passes_give_the_same_manifest() {
        let file = TensorFile::from_bytes(sample()).unwrap();
        assert_eq!(
            file.manifest_with(Threads::One).unwrap(),
            file.manifest_with(Threads::Pipelined).unwrap()
        );
    }
}
