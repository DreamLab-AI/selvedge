//! Safetensors header parser.
//!
//! Layout: a `u64` little-endian header length `n`, `n` bytes of UTF-8 JSON,
//! then the data. The JSON object maps tensor names to
//! `{"dtype", "shape", "data_offsets": [start, end]}` (offsets relative to the
//! data) and may hold one `__metadata__` object of string values.
//!
//! The header is parsed here with an order-preserving visitor that rejects
//! duplicate keys, a case `serde_json`'s map types silently resolve
//! "last wins". The file must then also pass the reference `safetensors`
//! crate's own validation and agree with it entry by entry, so this reader
//! never accepts a file the reference reader rejects. That validation needs
//! the tensors to be contiguous from the start of the data to the end of the
//! file, so a safetensors file never has `unclaimed` regions.
//!
//! The reference check needs the whole file, so [`parse_structure`], which
//! the manifest pass uses to re-read its own copy of the header, runs only
//! this crate's parser; the reference reader already agreed with that parse
//! when the file was opened.

use std::collections::{HashMap, HashSet};
use std::fmt;

use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::file::{place_tensors, DimOrder, Format, Parsed, Pending};
use crate::meta::{MetaEntry, MetaSource, ScalarKind, ValueKind};
use crate::{
    escape_for_terminal, malformed, to_u64, Dtype, Error, Result, TensorInfo, MAX_HEADER_BYTES,
    MAX_METADATA, MAX_NAME_LEN, MAX_SAFETENSORS_DIMS, MAX_TENSORS,
};

/// Key of the free-form string metadata object.
const METADATA_KEY: &str = "__metadata__";
/// Size of the header-length prefix.
const PREFIX: u64 = 8;

/// A JSON object read in order, values kept as raw JSON text.
struct OrderedMap<'de> {
    entries: Vec<(String, &'de RawValue)>,
}

struct OrderedMapVisitor {
    max: u64,
}

impl<'de> Visitor<'de> for OrderedMapVisitor {
    type Value = OrderedMap<'de>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a JSON object of at most {} entries", self.max)
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut entries = Vec::new();
        while let Some(key) = map.next_key::<String>()? {
            if to_u64(entries.len()) >= self.max {
                return Err(de::Error::custom(format!("more than {} entries", self.max)));
            }
            let value: &'de RawValue = map.next_value()?;
            entries.push((key, value));
        }
        Ok(OrderedMap { entries })
    }
}

/// A JSON error from the header, escaped: serde quotes field names raw.
fn json_error(context: &str, error: &serde_json::Error) -> Error {
    Error::Malformed(format!(
        "{context}: {}",
        escape_for_terminal(&error.to_string())
    ))
}

fn ordered_map(json: &str, max: u64) -> Result<OrderedMap<'_>> {
    let mut deserializer = serde_json::Deserializer::from_str(json);
    let map = deserializer
        .deserialize_map(OrderedMapVisitor { max })
        .map_err(|e| json_error("safetensors header", &e))?;
    deserializer
        .end()
        .map_err(|e| json_error("safetensors header", &e))?;
    Ok(map)
}

/// A shape array, refused beyond [`MAX_SAFETENSORS_DIMS`] while parsing.
struct Shape(Vec<u64>);

impl<'de> Deserialize<'de> for Shape {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct ShapeVisitor;
        impl<'de> Visitor<'de> for ShapeVisitor {
            type Value = Shape;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "an array of at most {MAX_SAFETENSORS_DIMS} dimensions")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Shape, A::Error> {
                let mut dims = Vec::new();
                while let Some(dim) = seq.next_element::<u64>()? {
                    if to_u64(dims.len()) >= MAX_SAFETENSORS_DIMS {
                        return Err(de::Error::custom(format!(
                            "more than {MAX_SAFETENSORS_DIMS} dimensions"
                        )));
                    }
                    dims.push(dim);
                }
                Ok(Shape(dims))
            }
        }
        deserializer.deserialize_seq(ShapeVisitor)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    dtype: String,
    shape: Shape,
    data_offsets: [u64; 2],
}

/// Holds safetensors keys and names to the same rule as GGUF ones: non-empty,
/// at most [`MAX_NAME_LEN`] bytes and free of NUL, so that no name can be
/// read differently by a loader that compares names as C strings.
fn check_name(name: &str, what: &'static str) -> Result<()> {
    let len = to_u64(name.len());
    if len > MAX_NAME_LEN {
        return Err(Error::Limit {
            what,
            value: len,
            max: MAX_NAME_LEN,
        });
    }
    if name.is_empty() {
        return malformed(format!("empty {what}"));
    }
    if name.contains('\0') {
        return malformed(format!(
            "{what} {name:?} contains a NUL character, which a C-string loader \
             would treat as the end of the name"
        ));
    }
    Ok(())
}

fn read_metadata(raw: &RawValue) -> Result<Vec<MetaEntry>> {
    // The reference reader treats `"__metadata__": null` as absent.
    if raw.get() == "null" {
        return Ok(Vec::new());
    }
    let map = ordered_map(raw.get(), MAX_METADATA)?;
    let mut seen = HashSet::with_capacity(map.entries.len());
    let mut out = Vec::with_capacity(map.entries.len());
    for (key, value) in map.entries {
        check_name(&key, "metadata key")?;
        if !seen.insert(key.clone()) {
            return Err(Error::DuplicateKey(key));
        }
        let decoded: String = serde_json::from_str(value.get()).map_err(|_| {
            Error::Malformed(format!("__metadata__ value for {key:?} is not a string"))
        })?;
        let raw = value.get().as_bytes().to_vec();
        out.push(MetaEntry {
            key,
            kind: ValueKind::Scalar(ScalarKind::String),
            count: 1,
            offset: None,
            len: to_u64(raw.len()),
            source: MetaSource::Json { raw, decoded },
        });
    }
    Ok(out)
}

fn read_tensor(name: &str, raw: &RawValue, data_offset: u64) -> Result<Pending> {
    check_name(name, "tensor name")?;
    let entry: Entry =
        serde_json::from_str(raw.get()).map_err(|e| json_error(&format!("tensor {name:?}"), &e))?;
    let dtype = Dtype::from_safetensors(&entry.dtype).ok_or_else(|| {
        Error::Malformed(format!(
            "tensor {name:?} has unknown dtype {:?}",
            entry.dtype
        ))
    })?;
    let shape = entry.shape.0;
    let elements = shape
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| Error::Malformed(format!("tensor {name:?} element count overflows")))?;
    let len = dtype.byte_len(elements).ok_or_else(|| {
        Error::Malformed(format!("tensor {name:?} is not a whole number of bytes"))
    })?;
    let [begin, end] = entry.data_offsets;
    if end.checked_sub(begin) != Some(len) {
        return malformed(format!(
            "tensor {name:?} data_offsets [{begin}, {end}] do not span its {len} bytes"
        ));
    }
    let start = data_offset
        .checked_add(begin)
        .ok_or_else(|| Error::OutOfBounds {
            name: name.to_string(),
        })?;
    Ok(Pending {
        name: name.to_string(),
        dtype,
        shape,
        start,
        len: Some(len),
    })
}

/// Requires the reference reader to accept `data` and agree with `parsed`.
fn cross_check(
    data: &[u8],
    header_len: u64,
    metadata: &[MetaEntry],
    tensors: &[TensorInfo],
) -> Result<()> {
    let (n, reference) = safetensors::SafeTensors::read_metadata(data)
        .map_err(|e| Error::Safetensors(escape_for_terminal(&e.to_string())))?;
    let disagree = |what: String| {
        Err(Error::Safetensors(format!(
            "reference reader disagrees: {what}"
        )))
    };
    if PREFIX.checked_add(to_u64(n)) != Some(header_len) {
        return disagree("header length".to_string());
    }
    if reference.tensors().len() != tensors.len() {
        return disagree("tensor count".to_string());
    }
    for tensor in tensors {
        let Some(info) = reference.info(&tensor.name) else {
            return disagree(format!("tensor {:?} missing", tensor.name));
        };
        let same_shape = info.shape.len() == tensor.shape.len()
            && info
                .shape
                .iter()
                .zip(&tensor.shape)
                .all(|(&a, &b)| to_u64(a) == b);
        let begin = tensor.offset.checked_sub(header_len);
        let end = begin.and_then(|b| b.checked_add(tensor.len));
        let same_offsets =
            begin == Some(to_u64(info.data_offsets.0)) && end == Some(to_u64(info.data_offsets.1));
        let same_dtype = tensor.dtype.safetensors_name() == Some(info.dtype.to_string().as_str());
        if !(same_shape && same_offsets && same_dtype) {
            return disagree(format!("tensor {:?}", tensor.name));
        }
    }
    let theirs: HashMap<&str, &str> = reference
        .metadata()
        .iter()
        .flat_map(|map| map.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .collect();
    if theirs.len() != metadata.len() {
        return disagree("metadata count".to_string());
    }
    for entry in metadata {
        let MetaSource::Json { decoded, .. } = &entry.source else {
            return disagree(format!("metadata {:?}", entry.key));
        };
        if theirs.get(entry.key.as_str()) != Some(&decoded.as_str()) {
            return disagree(format!("metadata {:?}", entry.key));
        }
    }
    Ok(())
}

/// Parses a whole safetensors file held in `data`, then requires the
/// reference reader to agree.
pub(crate) fn parse(data: &[u8]) -> Result<Parsed> {
    let parsed = parse_structure(data, to_u64(data.len()))?;
    cross_check(data, parsed.header_len, &parsed.metadata, &parsed.tensors)?;
    Ok(parsed)
}

/// Parses the structure from `data`, a prefix of a file of `file_len` bytes
/// that holds at least the length prefix and the JSON header. Does not run
/// the reference cross-check.
pub(crate) fn parse_structure(data: &[u8], file_len: u64) -> Result<Parsed> {
    let prefix: [u8; 8] = data
        .get(..8)
        .and_then(|b| b.try_into().ok())
        .ok_or(Error::UnknownFormat)?;
    // The specification requires the JSON to start with '{'.
    if data.get(8) != Some(&b'{') {
        return Err(Error::UnknownFormat);
    }
    let n = u64::from_le_bytes(prefix);
    let header_len = PREFIX.checked_add(n).ok_or(Error::Limit {
        what: "safetensors header length",
        value: n,
        max: MAX_HEADER_BYTES,
    })?;
    if header_len > MAX_HEADER_BYTES {
        return Err(Error::Limit {
            what: "safetensors header length",
            value: header_len,
            max: MAX_HEADER_BYTES,
        });
    }
    if header_len > file_len {
        return Err(Error::Truncated {
            what: "safetensors header",
            offset: PREFIX,
            needed: n,
        });
    }
    let header_end = usize::try_from(header_len).map_err(|_| Error::UnknownFormat)?;
    let json = data
        .get(8..header_end)
        .ok_or(Error::UnknownFormat)
        .and_then(|b| {
            std::str::from_utf8(b)
                .map_err(|_| Error::Malformed("safetensors header is not UTF-8".to_string()))
        })?;

    let top = ordered_map(json, MAX_TENSORS.saturating_add(1))?;
    let mut seen = HashSet::with_capacity(top.entries.len());
    let mut metadata = Vec::new();
    let mut pending = Vec::with_capacity(top.entries.len());
    for (key, raw) in top.entries {
        if !seen.insert(key.clone()) {
            return Err(if key == METADATA_KEY {
                Error::DuplicateKey(key)
            } else {
                Error::DuplicateTensor(key)
            });
        }
        if key == METADATA_KEY {
            metadata = read_metadata(raw)?;
        } else {
            pending.push(read_tensor(&key, raw, header_len)?);
        }
    }
    let tensor_count = to_u64(pending.len());
    if tensor_count > MAX_TENSORS {
        return Err(Error::Limit {
            what: "tensor count",
            value: tensor_count,
            max: MAX_TENSORS,
        });
    }
    let tensors = place_tensors(pending, file_len, DimOrder::OutermostFirst)?;

    Ok(Parsed {
        format: Format::Safetensors,
        version: None,
        alignment: None,
        header_len,
        data_offset: header_len,
        metadata,
        tensors,
    })
}
