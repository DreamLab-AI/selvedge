//! Conformance lints: layouts llama.cpp would refuse, or that are odd.

use std::fmt;
use std::str::FromStr;

use crate::file::{Extent, Format, Parsed};
use crate::gguf::DEFAULT_ALIGNMENT;
use crate::Dtype;

/// GGML's `GGML_MAX_NAME`: llama.cpp refuses tensor names this long or longer.
const GGML_MAX_NAME: usize = 64;

/// One conformance finding about a file's layout, recorded in
/// [`crate::Manifest::lints`] by its stable [`Lint::code`].
///
/// Lints are computed with llama.cpp's own rules (`gguf.cpp`,
/// `gguf_init_from_file_impl`) where it has one. Codes name a kind of
/// finding, never a tensor, so the list is short and stable across files.
/// A conformant file has none. Except for [`Lint::ZeroElements`], every
/// lint concerns GGUF; safetensors layouts are already held to the
/// reference reader's rules when the file is opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Lint {
    /// `non-default-alignment`: `general.alignment` is present and is not
    /// 32. Legal, but most tools assume 32.
    NonDefaultAlignment,
    /// `long-tensor-name`: a tensor name is 64 bytes or longer
    /// (`GGML_MAX_NAME`); llama.cpp refuses the file.
    LongTensorName,
    /// `unknown-type`: a tensor's GGML type id is not in this crate's
    /// table ([`crate::TYPE_TABLE`]); llama.cpp of the same table refuses
    /// the file. Manifests with this lint are comparable only at equal
    /// `type_table`.
    UnknownType,
    /// `inferred-extent`: a tensor's byte length was inferred from the
    /// layout rather than computed (see [`crate::Extent::Inferred`]).
    InferredExtent,
    /// `zero-elements`: a tensor has a zero dimension, so no data.
    ZeroElements,
    /// `offset-gap`: walking the directory in order, a tensor starts after
    /// the end of the previous one padded to the alignment. llama.cpp
    /// requires each offset to equal that running padded size and refuses
    /// the file.
    OffsetGap,
    /// `offset-out-of-order`: walking the directory in order, a tensor
    /// starts before the end of the previous one padded to the alignment
    /// (its data comes earlier in the file than its directory position
    /// says). llama.cpp refuses the file.
    OffsetOutOfOrder,
    /// `offset-misaligned`: a tensor's offset within the data section is
    /// not a multiple of the alignment. llama.cpp refuses the file.
    OffsetMisaligned,
    /// `unclaimed-non-zero`: a region no tensor claims (alignment padding,
    /// a gap, trailing bytes) holds a non-zero byte. Writers pad with
    /// zeros; other bytes there are invisible to loaders but part of the
    /// file.
    UnclaimedNonZero,
    /// `trailing-bytes`: the file continues past the padded end of its
    /// last tensor (for a file with no tensors, past the structure padded
    /// to the alignment, which is what llama.cpp's writer emits). Not
    /// computed for a file with an unknown type, whose inferred extents
    /// absorb the end of the file.
    TrailingBytes,
    /// `unpadded-end`: the file ends before the padded end of its last
    /// tensor (or of its structure, if it has no tensors). llama.cpp's and
    /// gguf-py's writers both pad, and llama.cpp reading data into memory
    /// expects the padding to be there. Not computed for a file with an
    /// unknown type.
    UnpaddedEnd,
}

impl Lint {
    /// Every lint this version knows, in code order.
    pub const ALL: &'static [Lint] = &[
        Lint::InferredExtent,
        Lint::LongTensorName,
        Lint::NonDefaultAlignment,
        Lint::OffsetGap,
        Lint::OffsetMisaligned,
        Lint::OffsetOutOfOrder,
        Lint::TrailingBytes,
        Lint::UnclaimedNonZero,
        Lint::UnknownType,
        Lint::UnpaddedEnd,
        Lint::ZeroElements,
    ];

    /// The stable code written into manifests, such as `"offset-gap"`.
    #[must_use]
    pub fn code(self) -> &'static str {
        match self {
            Lint::NonDefaultAlignment => "non-default-alignment",
            Lint::LongTensorName => "long-tensor-name",
            Lint::UnknownType => "unknown-type",
            Lint::InferredExtent => "inferred-extent",
            Lint::ZeroElements => "zero-elements",
            Lint::OffsetGap => "offset-gap",
            Lint::OffsetOutOfOrder => "offset-out-of-order",
            Lint::OffsetMisaligned => "offset-misaligned",
            Lint::UnclaimedNonZero => "unclaimed-non-zero",
            Lint::TrailingBytes => "trailing-bytes",
            Lint::UnpaddedEnd => "unpadded-end",
        }
    }
}

impl fmt::Display for Lint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// Error returned when a string is not a [`Lint`] code.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unrecognised lint code {0:?}")]
pub struct ParseLintError(String);

impl FromStr for Lint {
    type Err = ParseLintError;

    /// Parses a code produced by [`Lint::code`].
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Lint::ALL
            .iter()
            .copied()
            .find(|lint| lint.code() == s)
            .ok_or_else(|| ParseLintError(s.to_string()))
    }
}

fn pad(len: u64, alignment: u64) -> u64 {
    len.checked_next_multiple_of(alignment).unwrap_or(u64::MAX)
}

/// The lints of a parsed file, sorted by code and de-duplicated.
/// `unclaimed_non_zero` says whether any unclaimed byte is non-zero.
pub(crate) fn compute(parsed: &Parsed, file_len: u64, unclaimed_non_zero: bool) -> Vec<Lint> {
    let mut found = Vec::new();
    for tensor in &parsed.tensors {
        if tensor.elements() == 0 {
            found.push(Lint::ZeroElements);
        }
    }
    if parsed.format == Format::Gguf {
        gguf_lints(parsed, file_len, &mut found);
        if unclaimed_non_zero {
            found.push(Lint::UnclaimedNonZero);
        }
    }
    found.sort_unstable_by_key(|lint| lint.code());
    found.dedup();
    found
}

fn gguf_lints(parsed: &Parsed, file_len: u64, found: &mut Vec<Lint>) {
    let alignment = parsed.alignment.unwrap_or(DEFAULT_ALIGNMENT).max(1);
    if alignment != DEFAULT_ALIGNMENT {
        found.push(Lint::NonDefaultAlignment);
    }
    // llama.cpp walks the directory in order, requiring each offset to
    // equal the running sum of padded sizes. This walk re-synchronises after
    // a mismatch so that each finding is local; it stops at an unknown type,
    // after which llama.cpp has no size to sum.
    let mut running = 0u64;
    let mut sizes_known = true;
    for tensor in &parsed.tensors {
        if tensor.name.len() >= GGML_MAX_NAME {
            found.push(Lint::LongTensorName);
        }
        if matches!(tensor.dtype, Dtype::Unknown(_)) {
            found.push(Lint::UnknownType);
            sizes_known = false;
        }
        if tensor.extent == Extent::Inferred {
            found.push(Lint::InferredExtent);
        }
        if !sizes_known {
            continue;
        }
        let relative = tensor.offset.saturating_sub(parsed.data_offset);
        if relative.checked_rem(alignment) != Some(0) {
            found.push(Lint::OffsetMisaligned);
        }
        if relative > running {
            found.push(Lint::OffsetGap);
        } else if relative < running {
            found.push(Lint::OffsetOutOfOrder);
        }
        running = relative.saturating_add(pad(tensor.len, alignment));
    }
    if !sizes_known {
        return;
    }
    // Writers pad the data after each tensor to the next multiple of the
    // alignment, counted from the start of the data section.
    let padded_end = parsed
        .tensors
        .iter()
        .map(|t| {
            let end = t
                .offset
                .saturating_add(t.len)
                .saturating_sub(parsed.data_offset);
            parsed.data_offset.saturating_add(pad(end, alignment))
        })
        .max()
        .unwrap_or_else(|| pad(parsed.header_len, alignment))
        .max(parsed.data_offset);
    if file_len > padded_end {
        found.push(Lint::TrailingBytes);
    } else if file_len < padded_end {
        found.push(Lint::UnpaddedEnd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_sorted_unique_and_round_trip() {
        let codes: Vec<&str> = Lint::ALL.iter().map(|l| l.code()).collect();
        let mut sorted = codes.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(codes, sorted, "ALL is in code order without repeats");
        for &lint in Lint::ALL {
            assert_eq!(lint.code().parse::<Lint>(), Ok(lint));
        }
        assert!("offset_gap".parse::<Lint>().is_err());
    }
}
