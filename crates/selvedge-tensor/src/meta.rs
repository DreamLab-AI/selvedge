//! Metadata entries and their decoded values.

use std::fmt;

/// Longest string, in characters, that gets a manifest preview.
pub(crate) const PREVIEW_CHARS: usize = 120;

/// The type of one metadata value, or of each element of a metadata array.
///
/// These are the GGUF metadata value types. Safetensors `__metadata__`
/// values are always [`ScalarKind::String`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ScalarKind {
    /// GGUF type 0.
    U8,
    /// GGUF type 1.
    I8,
    /// GGUF type 2.
    U16,
    /// GGUF type 3.
    I16,
    /// GGUF type 4.
    U32,
    /// GGUF type 5.
    I32,
    /// GGUF type 6.
    F32,
    /// GGUF type 7: one byte, non-zero meaning true (as llama.cpp reads it).
    Bool,
    /// GGUF type 8: a `u64` byte length then the bytes, not necessarily UTF-8.
    String,
    /// GGUF type 10.
    U64,
    /// GGUF type 11.
    I64,
    /// GGUF type 12.
    F64,
}

/// GGUF metadata type id of an array.
pub(crate) const GGUF_ARRAY: u32 = 9;

impl ScalarKind {
    /// Maps a GGUF metadata type id (other than 9, array) to a kind.
    pub(crate) fn from_gguf(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::String,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            _ => return None,
        })
    }

    /// Every kind, in GGUF type-id order.
    const ALL: [Self; 12] = [
        Self::U8,
        Self::I8,
        Self::U16,
        Self::I16,
        Self::U32,
        Self::I32,
        Self::F32,
        Self::Bool,
        Self::String,
        Self::U64,
        Self::I64,
        Self::F64,
    ];

    /// Parses a label produced by [`ScalarKind::label`].
    pub(crate) fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.label() == label)
    }

    /// Encoded size in bytes, or `None` for a string (variable length).
    pub(crate) fn fixed_size(self) -> Option<u64> {
        match self {
            Self::U8 | Self::I8 | Self::Bool => Some(1),
            Self::U16 | Self::I16 => Some(2),
            Self::U32 | Self::I32 | Self::F32 => Some(4),
            Self::U64 | Self::I64 | Self::F64 => Some(8),
            Self::String => None,
        }
    }

    /// Stable lowercase label, such as `"u32"` or `"string"`.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::Bool => "bool",
            Self::String => "string",
            Self::U64 => "u64",
            Self::I64 => "i64",
            Self::F64 => "f64",
        }
    }
}

/// The shape of a metadata value: one scalar, or an array of one scalar kind.
///
/// GGUF does not allow arrays of arrays, and neither does this reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ValueKind {
    /// A single value.
    Scalar(ScalarKind),
    /// An array whose elements all have this kind.
    Array(ScalarKind),
}

impl ValueKind {
    /// Stable label used in manifests: `"u32"`, `"string"`, `"array<string>"`.
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::Scalar(kind) => kind.label().to_string(),
            Self::Array(kind) => format!("array<{}>", kind.label()),
        }
    }

    /// Parses a label produced by [`ValueKind::label`].
    pub(crate) fn from_label(label: &str) -> Option<Self> {
        match label
            .strip_prefix("array<")
            .and_then(|rest| rest.strip_suffix('>'))
        {
            Some(inner) => ScalarKind::from_label(inner).map(Self::Array),
            None => ScalarKind::from_label(label).map(Self::Scalar),
        }
    }
}

impl fmt::Display for ValueKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label())
    }
}

/// Where an entry's stored value bytes live.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MetaSource {
    /// GGUF: a range of the file.
    File { start: usize, end: usize },
    /// Safetensors: the raw JSON literal as stored, and its decoded text.
    Json { raw: Vec<u8>, decoded: String },
}

/// One metadata entry, in file order.
///
/// `len` and the manifest digest cover the value's stored bytes. For GGUF
/// that is everything after the value-type tag: for a scalar its
/// little-endian bytes, for a string the `u64` length and the bytes, for an
/// array the `u32` element type, the `u64` count and the elements. For
/// safetensors it is the raw JSON string literal, quotes and escapes included.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct MetaEntry {
    /// The key, which is valid UTF-8 and unique within the file.
    pub key: String,
    /// Scalar or array, and of which type.
    pub kind: ValueKind,
    /// Number of array elements; 1 for a scalar.
    pub count: u64,
    /// Absolute offset of the stored value bytes (GGUF only).
    pub offset: Option<u64>,
    /// Length of the stored value bytes.
    pub len: u64,
    pub(crate) source: MetaSource,
}

/// A decoded metadata value, borrowing from the file.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum MetaValue<'a> {
    /// An unsigned byte.
    U8(u8),
    /// A signed byte.
    I8(i8),
    /// An unsigned 16-bit integer.
    U16(u16),
    /// A signed 16-bit integer.
    I16(i16),
    /// An unsigned 32-bit integer.
    U32(u32),
    /// A signed 32-bit integer.
    I32(i32),
    /// A single-precision float.
    F32(f32),
    /// A boolean.
    Bool(bool),
    /// A string's bytes, without the length prefix; not necessarily UTF-8.
    String(&'a [u8]),
    /// An unsigned 64-bit integer.
    U64(u64),
    /// A signed 64-bit integer.
    I64(i64),
    /// A double-precision float.
    F64(f64),
    /// An array; iterate it with [`MetaArray::iter`].
    Array(MetaArray<'a>),
}

impl MetaValue<'_> {
    /// Short display form used in manifests.
    ///
    /// Scalars always have one. Strings have one when they are at most 120
    /// characters after lossy UTF-8 decoding. Arrays never do.
    #[must_use]
    pub fn preview(&self) -> Option<String> {
        match self {
            Self::Array(_) => None,
            Self::String(bytes) => {
                let text = String::from_utf8_lossy(bytes);
                (text.chars().count() <= PREVIEW_CHARS).then(|| text.into_owned())
            }
            scalar => Some(scalar.to_string()),
        }
    }
}

impl fmt::Display for MetaValue<'_> {
    /// Writes the full value; strings are decoded lossily, arrays summarised.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::U8(v) => write!(f, "{v}"),
            Self::I8(v) => write!(f, "{v}"),
            Self::U16(v) => write!(f, "{v}"),
            Self::I16(v) => write!(f, "{v}"),
            Self::U32(v) => write!(f, "{v}"),
            Self::I32(v) => write!(f, "{v}"),
            Self::F32(v) => write!(f, "{v}"),
            Self::Bool(v) => write!(f, "{v}"),
            Self::String(bytes) => f.write_str(&String::from_utf8_lossy(bytes)),
            Self::U64(v) => write!(f, "{v}"),
            Self::I64(v) => write!(f, "{v}"),
            Self::F64(v) => write!(f, "{v}"),
            Self::Array(array) => write!(f, "[{} x {}]", array.len(), array.element_kind().label()),
        }
    }
}

/// A metadata array, decoded lazily from the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetaArray<'a> {
    pub(crate) elem: ScalarKind,
    pub(crate) count: u64,
    pub(crate) body: &'a [u8],
}

impl<'a> MetaArray<'a> {
    /// The kind of every element.
    #[must_use]
    pub fn element_kind(&self) -> ScalarKind {
        self.elem
    }

    /// Number of elements.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.count
    }

    /// Whether the array has no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Iterates the elements in order.
    ///
    /// The array was fully validated when the file was opened, so the
    /// iterator yields exactly [`MetaArray::len`] items.
    #[must_use]
    pub fn iter(&self) -> ArrayIter<'a> {
        ArrayIter {
            elem: self.elem,
            remaining: self.count,
            body: self.body,
        }
    }
}

impl<'a> IntoIterator for &MetaArray<'a> {
    type Item = MetaValue<'a>;
    type IntoIter = ArrayIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Iterator over the elements of a [`MetaArray`].
#[derive(Debug, Clone)]
pub struct ArrayIter<'a> {
    elem: ScalarKind,
    remaining: u64,
    body: &'a [u8],
}

impl<'a> Iterator for ArrayIter<'a> {
    type Item = MetaValue<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let Some(value) = decode_scalar(self.elem, &mut self.body) else {
            // Unreachable for a validated array; stop rather than mislead
            // `len()` callers with a short, silently resumed sequence.
            self.remaining = 0;
            return None;
        };
        self.remaining = self.remaining.saturating_sub(1);
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        // `MAX_ARRAY_LEN` keeps the count well inside `usize`.
        let n = usize::try_from(self.remaining).unwrap_or(usize::MAX);
        (n, Some(n))
    }
}

/// Exact because the array was validated when the file was opened.
impl ExactSizeIterator for ArrayIter<'_> {}

impl std::iter::FusedIterator for ArrayIter<'_> {}

fn take<const N: usize>(bytes: &mut &[u8]) -> Option<[u8; N]> {
    let (head, rest) = bytes.split_first_chunk::<N>()?;
    *bytes = rest;
    Some(*head)
}

/// Decodes one scalar from the front of `bytes`, advancing it.
pub(crate) fn decode_scalar<'a>(kind: ScalarKind, bytes: &mut &'a [u8]) -> Option<MetaValue<'a>> {
    Some(match kind {
        ScalarKind::U8 => MetaValue::U8(u8::from_le_bytes(take(bytes)?)),
        ScalarKind::I8 => MetaValue::I8(i8::from_le_bytes(take(bytes)?)),
        ScalarKind::U16 => MetaValue::U16(u16::from_le_bytes(take(bytes)?)),
        ScalarKind::I16 => MetaValue::I16(i16::from_le_bytes(take(bytes)?)),
        ScalarKind::U32 => MetaValue::U32(u32::from_le_bytes(take(bytes)?)),
        ScalarKind::I32 => MetaValue::I32(i32::from_le_bytes(take(bytes)?)),
        ScalarKind::F32 => MetaValue::F32(f32::from_le_bytes(take(bytes)?)),
        ScalarKind::Bool => MetaValue::Bool(u8::from_le_bytes(take(bytes)?) != 0),
        ScalarKind::U64 => MetaValue::U64(u64::from_le_bytes(take(bytes)?)),
        ScalarKind::I64 => MetaValue::I64(i64::from_le_bytes(take(bytes)?)),
        ScalarKind::F64 => MetaValue::F64(f64::from_le_bytes(take(bytes)?)),
        ScalarKind::String => {
            let len = usize::try_from(u64::from_le_bytes(take(bytes)?)).ok()?;
            let (text, rest) = bytes.split_at_checked(len)?;
            *bytes = rest;
            MetaValue::String(text)
        }
    })
}

/// Decodes a whole GGUF value from its stored bytes (after the type tag).
pub(crate) fn decode_gguf_value(
    kind: ValueKind,
    count: u64,
    stored: &[u8],
) -> Option<MetaValue<'_>> {
    let mut bytes = stored;
    match kind {
        ValueKind::Scalar(scalar) => decode_scalar(scalar, &mut bytes),
        ValueKind::Array(elem) => {
            // Skip the u32 element type and u64 count; both were validated.
            let body = stored.get(12..)?;
            Some(MetaValue::Array(MetaArray { elem, count, body }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn previews_follow_the_rules() {
        assert_eq!(MetaValue::U32(7).preview().as_deref(), Some("7"));
        assert_eq!(MetaValue::Bool(true).preview().as_deref(), Some("true"));
        let long = "x".repeat(PREVIEW_CHARS + 1);
        assert_eq!(MetaValue::String(long.as_bytes()).preview(), None);
        let edge = "é".repeat(PREVIEW_CHARS);
        assert_eq!(MetaValue::String(edge.as_bytes()).preview(), Some(edge));
        assert_eq!(
            MetaValue::String(&[0x66, 0xff]).preview().as_deref(),
            Some("f\u{fffd}")
        );
    }

    #[test]
    fn kind_labels_round_trip_and_unknown_labels_are_refused() {
        for kind in ScalarKind::ALL {
            for value in [ValueKind::Scalar(kind), ValueKind::Array(kind)] {
                assert_eq!(ValueKind::from_label(&value.label()), Some(value));
            }
        }
        for bad in [
            "",
            "u33",
            "array<>",
            "array<array<u8>>",
            "array<u8",
            "U8",
            " u8",
        ] {
            assert_eq!(ValueKind::from_label(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn array_iterators_report_their_exact_length() {
        let body = [1u8, 0, 2, 0, 3, 0];
        let array = MetaArray {
            elem: ScalarKind::U16,
            count: 3,
            body: &body,
        };
        let mut iter = array.iter();
        assert_eq!(iter.len(), 3);
        iter.next();
        assert_eq!(iter.len(), 2);
        assert_eq!(
            iter.collect::<Vec<_>>(),
            [MetaValue::U16(2), MetaValue::U16(3)]
        );
    }

    #[test]
    fn truncated_scalars_decode_to_none() {
        let mut short: &[u8] = &[1, 2, 3];
        assert!(decode_scalar(ScalarKind::U32, &mut short).is_none());
        let mut lying: &[u8] = &[0xff; 8];
        assert!(decode_scalar(ScalarKind::String, &mut lying).is_none());
    }
}
