//! Edit requests: a JSON description of edits, built into a patch.

use selvedge_tensor::{escape_for_terminal, Dtype, Manifest, NonFinite, TensorFile};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::builder::{Built, PatchBuilder};
use crate::{hexstr, to_u64, Error, Result, MAX_REQUEST_BYTES, REQUEST_SCHEMA};

/// A list of edits in JSON, so that a tool can build a patch without any
/// per-dtype logic.
///
/// ```json
/// {
///   "schema": "selvedge.edit-request/1",
///   "non_finite": "reject",
///   "edits": [
///     {"op": "set_bytes", "tensor": "w", "offset": 0, "hex": "0000c03f"},
///     {"op": "set_elements", "tensor": "w", "index": 1, "values": [0.1]},
///     {"op": "set_row", "tensor": "m", "row": 0, "values": [1, 2]},
///     {"op": "set_column", "tensor": "m", "column": 1, "values": [0.5, -0.5]},
///     {"op": "ablate_row", "tensor": "m", "row": 1},
///     {"op": "ablate_column", "tensor": "m", "column": 0},
///     {"op": "ablate_elements", "tensor": "w", "index": 0, "count": 1}
///   ]
/// }
/// ```
///
/// Each edit is one [`PatchBuilder`] call, made in order. `non_finite` is
/// optional, `"reject"` (the default) or `"allow"`. A value is a JSON
/// number, or, only when `non_finite` is `"allow"`, one of the strings
/// `"nan"`, `"inf"` and `"-inf"`. Each number is rounded once, from its
/// decimal text, to binary64 for an F64 tensor and to binary32 for every
/// other dtype (round to nearest, ties to even), and then encoded as
/// [`Dtype::encode_f64_into`] describes.
///
/// ```
/// use selvedge_edit::EditRequest;
/// use selvedge_tensor::TensorFile;
///
/// let header = br#"{"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}"#;
/// let mut bytes = u64::try_from(header.len())?.to_le_bytes().to_vec();
/// bytes.extend_from_slice(header);
/// bytes.extend_from_slice(&[0x00, 0x3c, 0x00, 0x40]); // f16 1.0, 2.0
/// let file = TensorFile::from_bytes(bytes)?;
/// let manifest = file.manifest()?;
///
/// let request = EditRequest::from_json(
///     r#"{"schema": "selvedge.edit-request/1",
///         "edits": [{"op": "set_elements", "tensor": "w", "index": 1, "values": [0.1]}]}"#,
/// )?;
/// let built = request.build(&file, &manifest)?;
/// let range = &built.patch.tensors()["w"].ranges()[0];
/// assert_eq!((range.offset(), range.after()), (2, &[0x66, 0x2e][..]));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditRequest {
    non_finite: NonFinite,
    edits: Vec<Edit>,
}

/// One edit; values are kept as their JSON text until the dtype is known.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Edit {
    SetBytes {
        tensor: String,
        offset: u64,
        bytes: Vec<u8>,
    },
    SetElements {
        tensor: String,
        index: u64,
        values: Vec<String>,
    },
    SetRow {
        tensor: String,
        row: u64,
        values: Vec<String>,
    },
    SetColumn {
        tensor: String,
        column: u64,
        values: Vec<String>,
    },
    AblateRow {
        tensor: String,
        row: u64,
    },
    AblateColumn {
        tensor: String,
        column: u64,
    },
    AblateElements {
        tensor: String,
        index: u64,
        count: u64,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireRequest {
    schema: String,
    #[serde(default)]
    non_finite: Option<String>,
    edits: Vec<WireEdit>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireEdit {
    op: String,
    tensor: String,
    offset: Option<u64>,
    hex: Option<String>,
    index: Option<u64>,
    count: Option<u64>,
    row: Option<u64>,
    column: Option<u64>,
    values: Option<Vec<Box<RawValue>>>,
}

impl EditRequest {
    /// Parses and checks an edit request.
    ///
    /// Each edit must carry exactly the members its `op` uses. The document
    /// is refused before parsing if it is longer than [`MAX_REQUEST_BYTES`].
    ///
    /// # Errors
    ///
    /// [`Error::Limit`] for an oversized document and [`Error::Request`]
    /// describing the first other problem.
    pub fn from_json(text: &str) -> Result<Self> {
        let len = to_u64(text.len());
        if len > MAX_REQUEST_BYTES {
            return Err(Error::Limit {
                what: "edit request size",
                value: len,
                max: MAX_REQUEST_BYTES,
            });
        }
        let bad = |what: String| Error::Request(escape_for_terminal(&what));
        let wire: WireRequest = serde_json::from_str(text).map_err(|e| bad(e.to_string()))?;
        if wire.schema != REQUEST_SCHEMA {
            return Err(bad(format!(
                "schema {:?}, expected {REQUEST_SCHEMA:?}",
                wire.schema
            )));
        }
        let non_finite = match wire.non_finite.as_deref() {
            None | Some("reject") => NonFinite::Reject,
            Some("allow") => NonFinite::Allow,
            Some(other) => {
                return Err(bad(format!(
                    "non_finite {other:?}, expected \"reject\" or \"allow\""
                )))
            }
        };
        if wire.edits.is_empty() {
            return Err(bad("the request has no edits".to_string()));
        }
        let mut edits = Vec::with_capacity(wire.edits.len());
        for (i, e) in wire.edits.into_iter().enumerate() {
            edits.push(Self::edit(e, non_finite).map_err(|what| bad(format!("edit {i}: {what}")))?);
        }
        Ok(Self { non_finite, edits })
    }

    fn edit(e: WireEdit, non_finite: NonFinite) -> std::result::Result<Edit, String> {
        let present = [
            ("offset", e.offset.is_some()),
            ("hex", e.hex.is_some()),
            ("index", e.index.is_some()),
            ("count", e.count.is_some()),
            ("row", e.row.is_some()),
            ("column", e.column.is_some()),
            ("values", e.values.is_some()),
        ];
        let wanted: &[&str] = match e.op.as_str() {
            "set_bytes" => &["offset", "hex"],
            "set_elements" => &["index", "values"],
            "set_row" => &["row", "values"],
            "set_column" => &["column", "values"],
            "ablate_row" => &["row"],
            "ablate_column" => &["column"],
            "ablate_elements" => &["index", "count"],
            other => return Err(format!("unknown op {other:?}")),
        };
        for (member, is_present) in present {
            if is_present != wanted.contains(&member) {
                return Err(format!(
                    "op {:?} takes exactly the members {wanted:?} besides op and tensor",
                    e.op
                ));
            }
        }
        let values = |raw: Option<Vec<Box<RawValue>>>| -> std::result::Result<Vec<String>, String> {
            raw.unwrap_or_default()
                .into_iter()
                .map(|v| value_text(v.get(), non_finite))
                .collect()
        };
        let tensor = e.tensor;
        Ok(match e.op.as_str() {
            "set_bytes" => {
                let text = e.hex.unwrap_or_default();
                let bytes = hexstr::decode(&text)
                    .filter(|b| !b.is_empty())
                    .ok_or("hex must be non-empty lowercase hex of whole bytes")?;
                Edit::SetBytes {
                    tensor,
                    offset: e.offset.unwrap_or_default(),
                    bytes,
                }
            }
            "set_elements" => Edit::SetElements {
                tensor,
                index: e.index.unwrap_or_default(),
                values: values(e.values)?,
            },
            "set_row" => Edit::SetRow {
                tensor,
                row: e.row.unwrap_or_default(),
                values: values(e.values)?,
            },
            "set_column" => Edit::SetColumn {
                tensor,
                column: e.column.unwrap_or_default(),
                values: values(e.values)?,
            },
            "ablate_row" => Edit::AblateRow {
                tensor,
                row: e.row.unwrap_or_default(),
            },
            "ablate_column" => Edit::AblateColumn {
                tensor,
                column: e.column.unwrap_or_default(),
            },
            _ => Edit::AblateElements {
                tensor,
                index: e.index.unwrap_or_default(),
                count: e.count.unwrap_or_default(),
            },
        })
    }

    /// Makes the edits on a [`PatchBuilder`] over `file` and `manifest`, in
    /// order, and finishes it.
    ///
    /// # Errors
    ///
    /// Any error of [`PatchBuilder::new`], of the edit calls (each names
    /// its tensor), or of [`PatchBuilder::finish`], and [`Error::Request`]
    /// for a value that is not a number.
    pub fn build(&self, file: &TensorFile, manifest: &Manifest) -> Result<Built> {
        let mut builder = PatchBuilder::new(file, manifest)?;
        builder.non_finite(self.non_finite);
        for edit in &self.edits {
            match edit {
                Edit::SetBytes {
                    tensor,
                    offset,
                    bytes,
                } => builder.set_bytes(tensor, *offset, bytes)?,
                Edit::SetElements {
                    tensor,
                    index,
                    values,
                } => builder.set_elements(tensor, *index, &numbers(file, tensor, values)?)?,
                Edit::SetRow {
                    tensor,
                    row,
                    values,
                } => builder.set_row(tensor, *row, &numbers(file, tensor, values)?)?,
                Edit::SetColumn {
                    tensor,
                    column,
                    values,
                } => builder.set_column(tensor, *column, &numbers(file, tensor, values)?)?,
                Edit::AblateRow { tensor, row } => builder.ablate_row(tensor, *row)?,
                Edit::AblateColumn { tensor, column } => builder.ablate_column(tensor, *column)?,
                Edit::AblateElements {
                    tensor,
                    index,
                    count,
                } => builder.ablate_elements(tensor, *index, *count)?,
            }
        }
        builder.finish()
    }
}

/// The text of one value: a JSON number as written, or a non-finite token.
fn value_text(raw: &str, non_finite: NonFinite) -> std::result::Result<String, String> {
    let raw = raw.trim();
    if raw.starts_with('-') || raw.starts_with(|c: char| c.is_ascii_digit()) {
        return Ok(raw.to_string());
    }
    match (raw, non_finite) {
        ("\"nan\"" | "\"inf\"" | "\"-inf\"", NonFinite::Allow) => {
            Ok(raw.trim_matches('"').to_string())
        }
        ("\"nan\"" | "\"inf\"" | "\"-inf\"", NonFinite::Reject) => {
            Err(format!("value {raw} needs \"non_finite\": \"allow\""))
        }
        _ => Err(format!(
            "value {raw} is neither a JSON number nor \"nan\", \"inf\" or \"-inf\""
        )),
    }
}

/// Rounds each value's text once, to the precision the tensor's dtype
/// encodes from: binary64 for F64, binary32 otherwise.
fn numbers(file: &TensorFile, tensor: &str, values: &[String]) -> Result<Vec<f64>> {
    let info = file
        .tensor(tensor)
        .ok_or_else(|| Error::NoSuchTensor(tensor.to_string()))?;
    let wide = info.dtype == Dtype::F64;
    values
        .iter()
        .map(|text| {
            let parsed = if wide {
                text.parse::<f64>().ok()
            } else {
                text.parse::<f32>().ok().map(f64::from)
            };
            parsed.ok_or_else(|| {
                Error::Request(format!(
                    "value {} is not a number",
                    escape_for_terminal(text)
                ))
            })
        })
        .collect()
}
