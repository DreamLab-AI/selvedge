//! Differences between two manifests.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::lint::Lint;
use crate::manifest::{Manifest, MetaDigest, Region, TensorDigest};
use crate::{canonical, escape_for_terminal, Error, Result};

/// A metadata key present on both sides whose stored value differs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct MetadataChange {
    /// The key.
    pub key: String,
    /// The old side's digest.
    pub old: MetaDigest,
    /// The new side's digest.
    pub new: MetaDigest,
}

/// A tensor name present on both sides whose dtype, shape, bytes or extent
/// kind differ.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct TensorChange {
    /// The tensor name.
    pub name: String,
    /// Whether the dtype label differs.
    pub dtype: bool,
    /// Whether the shape differs.
    pub shape: bool,
    /// Whether the raw stored bytes differ (by digest or length).
    pub bytes: bool,
    /// Whether one side's extent is computed and the other's inferred.
    pub extent: bool,
}

/// A tensor with the same name, dtype, shape and bytes at a new place.
///
/// Offsets are relative to each side's data section, so a header that grew
/// or shrank does not by itself move any tensor (see
/// [`Diff::data_section_shift`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct TensorMove {
    /// The tensor name.
    pub name: String,
    /// Old offset relative to the old data section.
    pub old_relative_offset: u64,
    /// New offset relative to the new data section.
    pub new_relative_offset: u64,
    /// Old directory index.
    pub old_index: u64,
    /// New directory index.
    pub new_index: u64,
}

/// A tensor that disappeared under one name and appeared under another with
/// the same dtype, shape and bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Rename {
    /// Name on the old side.
    pub from: String,
    /// Name on the new side.
    pub to: String,
}

/// Tensors on each side that share one raw-byte digest, whatever their names.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct SharedBytes {
    /// The shared digest.
    pub sha256: String,
    /// Byte length.
    pub len: u64,
    /// Names on the old side, sorted.
    pub old: Vec<String>,
    /// Names on the new side, sorted.
    pub new: Vec<String>,
}

/// One top-level manifest field that differs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct FieldChange {
    /// Field name, such as `"file_len"`.
    pub field: String,
    /// Old value as text.
    pub old: String,
    /// New value as text.
    pub new: String,
}

/// The two manifests were computed with type tables of different sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct TypeTableChange {
    /// Old `type_table`.
    pub old: u32,
    /// New `type_table`.
    pub new: u32,
}

/// The data section starts at a different absolute offset, usually because
/// the header changed length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct SectionShift {
    /// Old `data_offset`.
    pub old_offset: u64,
    /// New `data_offset`.
    pub new_offset: u64,
}

/// Everything that differs between two manifests, old side first.
///
/// Positions inside the data section are compared relative to each side's
/// `data_offset`, so a metadata edit that changes the header length reports
/// that edit and one [`Diff::data_section_shift`], not every tensor and
/// padding region as moved. Zero-filled padding between the structure and
/// the data section is not reported when the header length differs, as its
/// length follows from the header length.
///
/// [`Diff::is_identical`] holds exactly when the two manifests are equal in
/// every field. Because every byte of a file lies in the structure, a tensor
/// or an unclaimed region, two files whose whole-file digests differ always
/// show at least one more specific difference here; and because a manifest
/// is compared whole, a manifest edited to misdescribe a file (a digest
/// swapped, an entry dropped) never verifies as identical, even with the
/// right whole-file digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Diff {
    /// Old whole-file digest.
    pub old_sha256: String,
    /// New whole-file digest.
    pub new_sha256: String,
    /// Top-level fields that differ: schema, algorithm, format, version,
    /// alignment, file length and header length, and the type table when
    /// [`Diff::type_tables_incomparable`] is set. A changed `data_offset` is
    /// reported as `data_section_shift` instead.
    pub fields: Vec<FieldChange>,
    /// Set when the data section starts at a different offset.
    pub data_section_shift: Option<SectionShift>,
    /// Set when the type tables differ, whether or not that matters.
    ///
    /// On its own this is informational: a manifest with no tensor of
    /// unknown type does not depend on the type table, so it does not affect
    /// [`Diff::is_identical`].
    pub type_table_change: Option<TypeTableChange>,
    /// Set when the type tables differ and either side has a tensor of
    /// unknown type: those tensors' extents may then differ only because the
    /// two producers know different types. The type table is then also
    /// listed in `fields`, so the manifests are not identical.
    pub type_tables_incomparable: bool,
    /// Whether the structure (header and directory) digest differs. Any
    /// metadata or directory change sets this, as does reordering entries.
    pub structure_changed: bool,
    /// Metadata keys only on the new side.
    pub metadata_added: Vec<String>,
    /// Metadata keys only on the old side.
    pub metadata_removed: Vec<String>,
    /// Metadata keys whose stored value differs.
    pub metadata_changed: Vec<MetadataChange>,
    /// Tensor names only on the new side, sorted.
    pub tensors_added: Vec<String>,
    /// Tensor names only on the old side, sorted.
    pub tensors_removed: Vec<String>,
    /// A hint pairing removed with added tensors of identical dtype, shape
    /// and bytes. The pairing is a guess where several tensors share content
    /// (zero biases, unit norms); the exact sets are `tensors_added` and
    /// `tensors_removed`, which still list every paired name.
    pub tensors_renamed: Vec<Rename>,
    /// Tensors whose dtype, shape, bytes or extent kind differ.
    pub tensors_changed: Vec<TensorChange>,
    /// Tensors unchanged in content whose relative offset or index differs.
    pub tensors_moved: Vec<TensorMove>,
    /// Unclaimed regions on the old side with no identical region on the new.
    pub unclaimed_removed: Vec<Region>,
    /// Unclaimed regions on the new side with no identical region on the old.
    pub unclaimed_added: Vec<Region>,
    /// Lint codes only on the new side.
    pub lints_added: Vec<String>,
    /// Lint codes only on the old side.
    pub lints_removed: Vec<String>,
}

fn field_changes(old: &Manifest, new: &Manifest, type_table_counts: bool) -> Vec<FieldChange> {
    let show = |v: Option<u64>| v.map_or_else(|| "none".to_string(), |v| v.to_string());
    let pairs = [
        ("schema", old.schema.clone(), new.schema.clone()),
        ("algorithm", old.algorithm.clone(), new.algorithm.clone()),
        ("format", old.format.clone(), new.format.clone()),
        (
            "format_version",
            show(old.format_version.map(u64::from)),
            show(new.format_version.map(u64::from)),
        ),
        ("alignment", show(old.alignment), show(new.alignment)),
        (
            "type_table",
            old.type_table.to_string(),
            new.type_table.to_string(),
        ),
        (
            "file_len",
            old.file_len.to_string(),
            new.file_len.to_string(),
        ),
        (
            "header_len",
            old.header_len.to_string(),
            new.header_len.to_string(),
        ),
    ];
    pairs
        .into_iter()
        .filter(|(field, a, b)| a != b && (type_table_counts || *field != "type_table"))
        .map(|(field, old, new)| FieldChange {
            field: field.to_string(),
            old,
            new,
        })
        .collect()
}

/// The content of a tensor, ignoring its name and place.
fn content(t: &TensorDigest) -> (&str, &str, &[u64], u64) {
    (&t.sha256, &t.dtype, &t.shape, t.len)
}

/// How a region is matched against the other side: a class, then the
/// region's offset (relative to the data section inside it), length,
/// digest and zero flag.
///
/// Class 0 is zero padding before the data section when the header lengths
/// differ (its length follows from the header length, so it matches any
/// other such padding); class 1 is anything else before the data section,
/// compared exactly; class 2 is inside the data section.
type RegionKey<'a> = (u8, u64, u64, &'a str, bool);

fn region_key<'a>(m: &Manifest, r: &'a Region, header_len_differs: bool) -> RegionKey<'a> {
    if r.offset < m.data_offset {
        if header_len_differs && r.zero {
            (0, 0, 0, "", true)
        } else {
            (1, r.offset, r.len, &r.sha256, r.zero)
        }
    } else {
        (
            2,
            r.offset.saturating_sub(m.data_offset),
            r.len,
            &r.sha256,
            r.zero,
        )
    }
}

/// Regions of `from` whose key does not occur among `against`'s regions.
fn unmatched(from: &Manifest, against: &Manifest, header_len_differs: bool) -> Vec<Region> {
    let keys: BTreeSet<RegionKey<'_>> = against
        .unclaimed
        .iter()
        .map(|r| region_key(against, r, header_len_differs))
        .collect();
    from.unclaimed
        .iter()
        .filter(|r| !keys.contains(&region_key(from, r, header_len_differs)))
        .cloned()
        .collect()
}

fn unclaimed_changes(old: &Manifest, new: &Manifest) -> (Vec<Region>, Vec<Region>) {
    let header_len_differs = old.header_len != new.header_len;
    (
        unmatched(old, new, header_len_differs),
        unmatched(new, old, header_len_differs),
    )
}

/// Whether a manifest depends on its type table: it has a tensor of unknown
/// type, or says so with the `unknown-type` lint.
fn has_unknown_type(m: &Manifest) -> bool {
    m.lints.iter().any(|l| l == Lint::UnknownType.code())
        || m.tensors.values().any(|t| t.dtype.starts_with("unknown("))
}

impl Diff {
    pub(crate) fn between(old: &Manifest, new: &Manifest) -> Diff {
        let mut metadata_added = Vec::new();
        let mut metadata_removed = Vec::new();
        let mut metadata_changed = Vec::new();
        for (key, a) in &old.metadata {
            match new.metadata.get(key) {
                None => metadata_removed.push(key.clone()),
                Some(b) if a != b => metadata_changed.push(MetadataChange {
                    key: key.clone(),
                    old: a.clone(),
                    new: b.clone(),
                }),
                Some(_) => {}
            }
        }
        for key in new.metadata.keys() {
            if !old.metadata.contains_key(key) {
                metadata_added.push(key.clone());
            }
        }

        let mut removed: Vec<&String> = Vec::new();
        let mut tensors_changed = Vec::new();
        let mut tensors_moved = Vec::new();
        for (name, a) in &old.tensors {
            let Some(b) = new.tensors.get(name) else {
                removed.push(name);
                continue;
            };
            let change = TensorChange {
                name: name.clone(),
                dtype: a.dtype != b.dtype,
                shape: a.shape != b.shape,
                bytes: a.sha256 != b.sha256 || a.len != b.len,
                extent: a.extent != b.extent,
            };
            let old_relative = a.offset.wrapping_sub(old.data_offset);
            let new_relative = b.offset.wrapping_sub(new.data_offset);
            if change.dtype || change.shape || change.bytes || change.extent {
                tensors_changed.push(change);
            } else if old_relative != new_relative || a.index != b.index {
                tensors_moved.push(TensorMove {
                    name: name.clone(),
                    old_relative_offset: old_relative,
                    new_relative_offset: new_relative,
                    old_index: a.index,
                    new_index: b.index,
                });
            }
        }

        // Pair removed and added tensors with identical content as renames.
        let mut added_by_content: HashMap<_, Vec<&String>> = HashMap::new();
        for (name, b) in new.tensors.iter().rev() {
            if !old.tensors.contains_key(name) {
                added_by_content.entry(content(b)).or_default().push(name);
            }
        }
        let tensors_added: Vec<String> = new
            .tensors
            .keys()
            .filter(|name| !old.tensors.contains_key(*name))
            .cloned()
            .collect();
        let mut tensors_renamed = Vec::new();
        for name in &removed {
            let renamed = old
                .tensors
                .get(*name)
                .and_then(|a| added_by_content.get_mut(&content(a)))
                .and_then(Vec::pop);
            if let Some(to) = renamed {
                tensors_renamed.push(Rename {
                    from: (*name).clone(),
                    to: to.clone(),
                });
            }
        }
        let tensors_removed: Vec<String> = removed.into_iter().cloned().collect();

        let (unclaimed_removed, unclaimed_added) = unclaimed_changes(old, new);
        let old_lints: BTreeSet<&String> = old.lints.iter().collect();
        let new_lints: BTreeSet<&String> = new.lints.iter().collect();

        let type_table_change = (old.type_table != new.type_table).then_some(TypeTableChange {
            old: old.type_table,
            new: new.type_table,
        });
        let type_tables_incomparable =
            type_table_change.is_some() && (has_unknown_type(old) || has_unknown_type(new));
        Diff {
            old_sha256: old.file_sha256.clone(),
            new_sha256: new.file_sha256.clone(),
            fields: field_changes(old, new, type_tables_incomparable),
            data_section_shift: (old.data_offset != new.data_offset).then_some(SectionShift {
                old_offset: old.data_offset,
                new_offset: new.data_offset,
            }),
            type_table_change,
            type_tables_incomparable,
            structure_changed: old.structure_sha256 != new.structure_sha256,
            metadata_added,
            metadata_removed,
            metadata_changed,
            tensors_added,
            tensors_removed,
            tensors_renamed,
            tensors_changed,
            tensors_moved,
            unclaimed_removed,
            unclaimed_added,
            lints_added: new_lints
                .difference(&old_lints)
                .map(|s| (*s).clone())
                .collect(),
            lints_removed: old_lints
                .difference(&new_lints)
                .map(|s| (*s).clone())
                .collect(),
        }
    }

    /// Whether the two manifests are identical: equal in every field, except
    /// that a different `type_table` is ignored unless either side has a
    /// tensor of unknown type. For two manifests computed from files, that
    /// means the files are byte-for-byte the same.
    ///
    /// Computed from the recorded differences, so a deserialised diff cannot
    /// claim identity while listing a difference.
    #[must_use]
    pub fn is_identical(&self) -> bool {
        self.old_sha256 == self.new_sha256
            && self.fields.is_empty()
            && self.data_section_shift.is_none()
            && !self.structure_changed
            && self.metadata_added.is_empty()
            && self.metadata_removed.is_empty()
            && self.metadata_changed.is_empty()
            && self.tensors_added.is_empty()
            && self.tensors_removed.is_empty()
            && self.tensors_changed.is_empty()
            && self.tensors_moved.is_empty()
            && self.unclaimed_removed.is_empty()
            && self.unclaimed_added.is_empty()
            && self.lints_added.is_empty()
            && self.lints_removed.is_empty()
    }

    /// Names of tensors present on both sides whose dtype, shape, bytes or
    /// extent kind changed (the names in `tensors_changed`). Added, removed
    /// and moved tensors are not included.
    pub fn changed_tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors_changed.iter().map(|c| c.name.as_str())
    }

    /// The diff as canonical JSON, with the same sorting and escaping as
    /// [`Manifest::to_canonical_json`]; safe to print.
    ///
    /// # Errors
    ///
    /// [`Error::Internal`] if serialisation fails, which it does not for
    /// this type.
    pub fn to_canonical_json(&self) -> Result<String> {
        let value = serde_json::to_value(self)
            .map_err(|_| Error::Internal("a diff failed to serialise"))?;
        Ok(canonical::to_string(&value))
    }
}

impl Manifest {
    /// Groups tensors on both sides by raw-byte digest, whatever their names.
    ///
    /// Only digests present on both sides are returned, sorted by digest.
    /// Useful for spotting renamed, duplicated or shared tensors.
    #[must_use]
    pub fn identical_tensor_bytes(&self, other: &Manifest) -> Vec<SharedBytes> {
        type Sides = (Vec<String>, Vec<String>);
        let mut groups: BTreeMap<(&str, u64), Sides> = BTreeMap::new();
        for (name, t) in &self.tensors {
            groups
                .entry((&t.sha256, t.len))
                .or_default()
                .0
                .push(name.clone());
        }
        for (name, t) in &other.tensors {
            if let Some(group) = groups.get_mut(&(t.sha256.as_str(), t.len)) {
                group.1.push(name.clone());
            }
        }
        groups
            .into_iter()
            .filter(|(_, (_, new))| !new.is_empty())
            .map(|((sha256, len), (old, new))| SharedBytes {
                sha256: sha256.to_string(),
                len,
                old,
                new,
            })
            .collect()
    }
}

/// A quoted, escaped string for display.
struct Quoted<'a>(&'a str);

impl fmt::Display for Quoted<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "\"{}\"", escape_for_terminal(self.0))
    }
}

fn short(digest: &str) -> String {
    escape_for_terminal(digest.get(..16).unwrap_or(digest))
}

fn preview(m: &MetaDigest) -> String {
    match &m.preview {
        Some(p) => Quoted(p).to_string(),
        None => format!(
            "<{} x{}, {} bytes, sha256 {}>",
            escape_for_terminal(&m.kind),
            m.count,
            m.len,
            short(&m.sha256)
        ),
    }
}

fn flags(change: &TensorChange) -> String {
    let parts: Vec<&str> = [
        (change.dtype, "dtype"),
        (change.shape, "shape"),
        (change.bytes, "bytes"),
        (change.extent, "extent"),
    ]
    .into_iter()
    .filter_map(|(set, label)| set.then_some(label))
    .collect();
    parts.join(", ")
}

impl fmt::Display for Diff {
    /// One line per difference. Every string that came from a manifest is
    /// escaped (see [`crate::escape_for_terminal`]), so text from a hostile
    /// file or manifest cannot reach a terminal raw.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let table_note = |f: &mut fmt::Formatter<'_>| {
            match &self.type_table_change {
            Some(change) if !self.type_tables_incomparable => writeln!(
                f,
                "  note: type_table {} -> {}; no tensor has an unknown type, so identity is unaffected",
                change.old, change.new
            ),
            _ => Ok(()),
        }
        };
        if self.is_identical() {
            writeln!(
                f,
                "identical: sha256 {}",
                escape_for_terminal(&self.old_sha256)
            )?;
            return table_note(f);
        }
        writeln!(
            f,
            "different: sha256 {} -> {}",
            escape_for_terminal(&self.old_sha256),
            escape_for_terminal(&self.new_sha256)
        )?;
        if self.old_sha256 == self.new_sha256 {
            writeln!(
                f,
                "  whole-file digests agree but the manifests differ in detail"
            )?;
        }
        for c in &self.fields {
            writeln!(
                f,
                "  {}: {} -> {}",
                escape_for_terminal(&c.field),
                escape_for_terminal(&c.old),
                escape_for_terminal(&c.new)
            )?;
        }
        table_note(f)?;
        if self.type_tables_incomparable {
            writeln!(
                f,
                "  note: the type tables differ and a side has the unknown-type lint; \
                 manifests with that lint are comparable only at equal type_table"
            )?;
        }
        if let Some(shift) = &self.data_section_shift {
            writeln!(
                f,
                "  data section shifted: offset {} -> {} (tensor positions compared relative to it)",
                shift.old_offset, shift.new_offset
            )?;
        }
        if self.structure_changed {
            writeln!(f, "  structure (header and directory) changed")?;
        }
        for code in &self.lints_added {
            writeln!(f, "  lint added: {}", escape_for_terminal(code))?;
        }
        for code in &self.lints_removed {
            writeln!(f, "  lint removed: {}", escape_for_terminal(code))?;
        }
        for key in &self.metadata_added {
            writeln!(f, "  metadata added: {}", Quoted(key))?;
        }
        for key in &self.metadata_removed {
            writeln!(f, "  metadata removed: {}", Quoted(key))?;
        }
        for c in &self.metadata_changed {
            writeln!(
                f,
                "  metadata changed: {}: {} -> {}",
                Quoted(&c.key),
                preview(&c.old),
                preview(&c.new)
            )?;
        }
        for r in &self.tensors_renamed {
            writeln!(
                f,
                "  tensor likely renamed: {} -> {}",
                Quoted(&r.from),
                Quoted(&r.to)
            )?;
        }
        for name in &self.tensors_added {
            writeln!(f, "  tensor added: {}", Quoted(name))?;
        }
        for name in &self.tensors_removed {
            writeln!(f, "  tensor removed: {}", Quoted(name))?;
        }
        for c in &self.tensors_changed {
            writeln!(f, "  tensor changed: {} [{}]", Quoted(&c.name), flags(c))?;
        }
        for m in &self.tensors_moved {
            writeln!(
                f,
                "  tensor moved: {} relative offset {} -> {}, index {} -> {}",
                Quoted(&m.name),
                m.old_relative_offset,
                m.new_relative_offset,
                m.old_index,
                m.new_index
            )?;
        }
        for (label, regions) in [
            ("removed", &self.unclaimed_removed),
            ("added", &self.unclaimed_added),
        ] {
            for r in regions {
                writeln!(
                    f,
                    "  unclaimed {label}: offset {} len {}{} sha256 {}",
                    r.offset,
                    r.len,
                    if r.zero { " zero" } else { " non-zero" },
                    short(&r.sha256)
                )?;
            }
        }
        Ok(())
    }
}
