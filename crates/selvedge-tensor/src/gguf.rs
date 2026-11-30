//! GGUF v2/v3 header and directory parser.
//!
//! Layout (little-endian): magic `GGUF`, `u32` version, `u64` tensor count,
//! `u64` metadata count, the metadata entries (key string, `u32` value type,
//! value), then one record per tensor (name string, `u32` dimension count,
//! `u64` per dimension, `u32` GGML type, `u64` offset relative to the data
//! section). The data section starts at the end of the directory rounded up
//! to `general.alignment` (default 32), except that a file with no tensors
//! has no padding, as in llama.cpp's reader. (llama.cpp's writer pads such a
//! file anyway; that padding is then an unclaimed region.)
//!
//! Keys and tensor names must be non-empty UTF-8 without NUL bytes: llama.cpp looks
//! them up with `strcmp`, so `general.alignment\0` would be read there as
//! `general.alignment` and `w\0x` loaded as `w`, while this reader would see
//! different strings.

use std::collections::HashSet;

use crate::file::{place_tensors, DimOrder, Format, Parsed, Pending};
use crate::meta::{MetaEntry, MetaSource, ScalarKind, ValueKind, GGUF_ARRAY};
use crate::reader::Cursor;
use crate::{
    malformed, to_u64, Dtype, Error, Result, MAX_ALIGNMENT, MAX_ARRAY_LEN, MAX_DIMS,
    MAX_HEADER_BYTES, MAX_METADATA, MAX_NAME_LEN, MAX_STRING_LEN, MAX_TENSORS,
};

/// File magic.
pub(crate) const MAGIC: &[u8; 4] = b"GGUF";
/// Alignment used when `general.alignment` is absent (`GGUF_DEFAULT_ALIGNMENT`).
pub(crate) const DEFAULT_ALIGNMENT: u64 = 32;
/// Key that sets the data alignment.
const ALIGNMENT_KEY: &str = "general.alignment";
/// Smallest possible metadata record: empty key length, type, one-byte value.
const MIN_KV_RECORD: u64 = 8 + 4 + 1;
/// Smallest possible tensor record: name length, dims count, type, offset.
const MIN_TENSOR_RECORD: u64 = 8 + 4 + 4 + 8;
/// Initial capacity cap, so a declared count never drives a large allocation.
const CAPACITY_HINT: u64 = 4096;

fn limit(what: &'static str, value: u64, max: u64) -> Result<()> {
    if value > max {
        Err(Error::Limit { what, value, max })
    } else {
        Ok(())
    }
}

fn capacity(count: u64) -> usize {
    usize::try_from(count.min(CAPACITY_HINT)).unwrap_or(0)
}

/// Reads a length-prefixed string that must be UTF-8 without NUL bytes
/// (keys and names).
fn read_name<'a>(cursor: &mut Cursor<'a>, what: &'static str) -> Result<&'a str> {
    let at = cursor.pos();
    let len = cursor.u64(what)?;
    limit(what, len, MAX_NAME_LEN)?;
    let bytes = cursor.take(what, len)?;
    let name = std::str::from_utf8(bytes)
        .map_err(|_| Error::Malformed(format!("{what} at offset {at} is not valid UTF-8")))?;
    if name.contains('\0') {
        return malformed(format!(
            "{what} {name:?} at offset {at} contains a NUL byte, which llama.cpp would \
             treat as the end of the string"
        ));
    }
    Ok(name)
}

/// Skips one stored value of `kind`, checking every length first.
fn skip_scalar(cursor: &mut Cursor<'_>, kind: ScalarKind) -> Result<()> {
    match kind.fixed_size() {
        Some(size) => cursor.take("metadata value", size).map(drop),
        None => {
            let len = cursor.u64("string length")?;
            limit("metadata string length", len, MAX_STRING_LEN)?;
            cursor.take("metadata string", len).map(drop)
        }
    }
}

/// Reads one metadata value after its type tag; returns its kind and count.
fn read_value(cursor: &mut Cursor<'_>, key: &str, type_id: u32) -> Result<(ValueKind, u64)> {
    if type_id != GGUF_ARRAY {
        let kind = ScalarKind::from_gguf(type_id).ok_or_else(|| {
            Error::Malformed(format!(
                "metadata key {key:?} has unknown value type {type_id}"
            ))
        })?;
        skip_scalar(cursor, kind)?;
        return Ok((ValueKind::Scalar(kind), 1));
    }
    let elem_id = cursor.u32("array element type")?;
    if elem_id == GGUF_ARRAY {
        return malformed(format!(
            "metadata key {key:?} is a nested array, which GGUF does not allow"
        ));
    }
    let elem = ScalarKind::from_gguf(elem_id).ok_or_else(|| {
        Error::Malformed(format!(
            "metadata key {key:?} has unknown array element type {elem_id}"
        ))
    })?;
    let count = cursor.u64("array length")?;
    limit("metadata array length", count, MAX_ARRAY_LEN)?;
    match elem.fixed_size() {
        Some(size) => {
            let total = count.checked_mul(size).ok_or(Error::Limit {
                what: "metadata array bytes",
                value: u64::MAX,
                max: MAX_HEADER_BYTES,
            })?;
            cursor.take("metadata array", total)?;
        }
        None => {
            // Each string needs at least its 8-byte length.
            cursor.require("metadata string array", count.saturating_mul(8))?;
            for _ in 0..count {
                skip_scalar(cursor, ScalarKind::String)?;
            }
        }
    }
    Ok((ValueKind::Array(elem), count))
}

fn read_alignment(entry: &MetaEntry, window: &[u8]) -> Result<u64> {
    if entry.kind != ValueKind::Scalar(ScalarKind::U32) {
        return malformed(format!(
            "{ALIGNMENT_KEY} must be a u32, found {}",
            entry.kind
        ));
    }
    let MetaSource::File { start, end } = entry.source else {
        return malformed(format!("{ALIGNMENT_KEY} has no stored bytes"));
    };
    let bytes = window
        .get(start..end)
        .and_then(|b| <[u8; 4]>::try_from(b).ok())
        .ok_or_else(|| Error::Malformed(format!("{ALIGNMENT_KEY} is not four bytes")))?;
    let alignment = u64::from(u32::from_le_bytes(bytes));
    if alignment == 0 || !alignment.is_power_of_two() || alignment > MAX_ALIGNMENT {
        return Err(Error::InvalidAlignment(alignment));
    }
    Ok(alignment)
}

fn check_version(version: u32) -> Result<()> {
    if version == 0 {
        return Err(Error::UnsupportedVersion(version));
    }
    // A byte-swapped small version has zero low half-word.
    if version & 0x0000_ffff == 0 {
        return Err(Error::BigEndian(version));
    }
    if version != 2 && version != 3 {
        return Err(Error::UnsupportedVersion(version));
    }
    Ok(())
}

/// One tensor record as read; `offset` is relative to the data section.
struct Record<'a> {
    name: &'a str,
    shape: Vec<u64>,
    dtype: Dtype,
    len: Option<u64>,
    offset: u64,
}

/// Reads one tensor record.
fn read_tensor<'a>(cursor: &mut Cursor<'a>) -> Result<Record<'a>> {
    let at = cursor.pos();
    let name = read_name(cursor, "tensor name")?;
    if name.is_empty() {
        return malformed(format!("empty tensor name at offset {at}"));
    }
    let n_dims = cursor.u32("tensor dimension count")?;
    limit("tensor dimension count", u64::from(n_dims), MAX_DIMS)?;
    let mut shape = Vec::with_capacity(capacity(u64::from(n_dims)));
    for _ in 0..n_dims {
        let dim = cursor.u64("tensor dimension")?;
        if i64::try_from(dim).is_err() {
            return malformed(format!(
                "tensor {name:?} has dimension {dim}, above i64::MAX"
            ));
        }
        shape.push(dim);
    }
    let elements = if shape.contains(&0) {
        0
    } else {
        shape
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(|| {
                Error::Malformed(format!("tensor {name:?} element count overflows i64"))
            })?
    };
    let dtype = Dtype::from_ggml(cursor.u32("tensor type")?);
    let len = match dtype.block() {
        None => None,
        Some(block) => {
            // GGML requires whole blocks along the first (innermost) axis.
            let row = shape.first().copied().unwrap_or(1);
            if row.checked_rem(block.elements) != Some(0) {
                return malformed(format!(
                    "tensor {name:?} of type {dtype} has {row} elements per row, not a multiple of {}",
                    block.elements
                ));
            }
            let len = dtype.byte_len(elements).ok_or_else(|| {
                Error::Malformed(format!("tensor {name:?} byte length overflows"))
            })?;
            Some(len)
        }
    };
    let offset = cursor.u64("tensor offset")?;
    Ok(Record {
        name,
        shape,
        dtype,
        len,
        offset,
    })
}

/// Parses a GGUF structure from `window`, a prefix of a file of `file_len`
/// bytes that holds at least the header and directory (or the first
/// [`MAX_HEADER_BYTES`] of the file).
pub(crate) fn parse(window: &[u8], file_len: u64) -> Result<Parsed> {
    let mut cursor = Cursor::new(window, file_len);

    if cursor.take("magic", 4)? != MAGIC {
        return Err(Error::UnknownFormat);
    }
    let version = cursor.u32("version")?;
    check_version(version)?;
    let tensor_count = cursor.u64("tensor count")?;
    limit("tensor count", tensor_count, MAX_TENSORS)?;
    let kv_count = cursor.u64("metadata count")?;
    limit("metadata count", kv_count, MAX_METADATA)?;
    cursor.require("metadata", kv_count.saturating_mul(MIN_KV_RECORD))?;

    let mut metadata: Vec<MetaEntry> = Vec::with_capacity(capacity(kv_count));
    let mut keys: HashSet<&str> = HashSet::with_capacity(capacity(kv_count));
    let mut alignment = DEFAULT_ALIGNMENT;
    for _ in 0..kv_count {
        let key = read_name(&mut cursor, "metadata key")?;
        if key.is_empty() {
            return malformed(format!("empty metadata key at offset {}", cursor.pos()));
        }
        if !keys.insert(key) {
            return Err(Error::DuplicateKey(key.to_string()));
        }
        let type_id = cursor.u32("metadata value type")?;
        let start = cursor.pos();
        let (kind, count) = read_value(&mut cursor, key, type_id)?;
        let end = cursor.pos();
        let entry = MetaEntry {
            key: key.to_string(),
            kind,
            count,
            offset: Some(to_u64(start)),
            len: to_u64(end.saturating_sub(start)),
            source: MetaSource::File { start, end },
        };
        if key == ALIGNMENT_KEY {
            alignment = read_alignment(&entry, window)?;
        }
        metadata.push(entry);
    }

    cursor.require(
        "tensor directory",
        tensor_count.saturating_mul(MIN_TENSOR_RECORD),
    )?;
    let mut names: HashSet<&str> = HashSet::with_capacity(capacity(tensor_count));
    let mut records = Vec::with_capacity(capacity(tensor_count));
    for _ in 0..tensor_count {
        let record = read_tensor(&mut cursor)?;
        if !names.insert(record.name) {
            return Err(Error::DuplicateTensor(record.name.to_string()));
        }
        records.push(record);
    }

    let header_len = to_u64(cursor.pos());
    let data_offset = if tensor_count == 0 {
        header_len
    } else {
        header_len
            .checked_next_multiple_of(alignment)
            .ok_or_else(|| Error::Malformed("data section offset overflows".to_string()))?
    };
    if data_offset > file_len {
        return Err(Error::Truncated {
            what: "data section",
            offset: header_len,
            needed: data_offset.saturating_sub(header_len),
        });
    }

    let mut pending = Vec::with_capacity(records.len());
    for Record {
        name,
        shape,
        dtype,
        len,
        offset,
    } in records
    {
        let start = data_offset
            .checked_add(offset)
            .ok_or_else(|| Error::OutOfBounds {
                name: name.to_string(),
            })?;
        pending.push(Pending {
            name: name.to_string(),
            dtype,
            shape,
            start,
            len,
        });
    }
    let tensors = place_tensors(pending, file_len, DimOrder::InnermostFirst)?;

    Ok(Parsed {
        format: Format::Gguf,
        version: Some(version),
        alignment: Some(alignment),
        header_len,
        data_offset,
        metadata,
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions() {
        assert!(check_version(2).is_ok());
        assert!(check_version(3).is_ok());
        assert!(matches!(
            check_version(1),
            Err(Error::UnsupportedVersion(1))
        ));
        assert!(matches!(
            check_version(4),
            Err(Error::UnsupportedVersion(4))
        ));
        assert!(matches!(
            check_version(0x0300_0000),
            Err(Error::BigEndian(_))
        ));
    }
}
