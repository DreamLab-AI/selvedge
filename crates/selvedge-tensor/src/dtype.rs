//! Element types of stored tensors and their block geometry.

use std::fmt;
use std::str::FromStr;

use crate::{to_u64, Error};

/// Number of GGML type ids this crate's type table spans: `GGML_TYPE_COUNT`
/// in the llama.cpp `ggml.h` it was written against.
///
/// Ids at or above this, and the removed ids inside it, read as
/// [`Dtype::Unknown`]. A newer table could give such an id a size, which
/// would change how a file using it is laid out, so manifests recording an
/// unknown type are comparable only between equal `TYPE_TABLE` values (see
/// [`crate::Manifest::type_table`]).
pub const TYPE_TABLE: u32 = 44;

/// How many elements one storage block holds and how many bytes it occupies.
///
/// Plain types have one element per block. Quantised GGML types pack a fixed
/// number of elements, plus scales, into a fixed number of bytes. Sub-byte
/// safetensors types (`F4`, `F6_*`) are expressed the same way: two `F4`
/// elements share one byte, four `F6` elements share three.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Block {
    /// Elements per block.
    pub elements: u64,
    /// Bytes per block.
    pub bytes: u64,
}

/// The element type of a stored tensor.
///
/// Covers every GGML type id that llama.cpp still defines, every safetensors
/// dtype that the `safetensors` 0.8 crate defines, and [`Dtype::Unknown`] for
/// a GGML id this crate does not recognise (including the removed ids 4, 5,
/// 31 to 33 and 36 to 38). Where GGML and safetensors name the same encoding
/// (`F32`, `F16`, `BF16`, `F64`, `I8` to `I64`, `F8_E4M3`) there is one variant.
///
/// [`Dtype::label`] gives the stable lowercase name written into manifests;
/// [`FromStr`] parses it back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum Dtype {
    /// IEEE 754 single precision (GGML 0, safetensors `F32`).
    F32,
    /// IEEE 754 half precision (GGML 1, safetensors `F16`).
    F16,
    /// GGML 2: 32 elements, f16 scale and 4-bit values.
    Q4_0,
    /// GGML 3: 32 elements, f16 scale and minimum, 4-bit values.
    Q4_1,
    /// GGML 6: 32 elements, f16 scale, 5-bit values.
    Q5_0,
    /// GGML 7: 32 elements, f16 scale and minimum, 5-bit values.
    Q5_1,
    /// GGML 8: 32 elements, f16 scale then 32 signed bytes.
    Q8_0,
    /// GGML 9: 32 elements, f16 scale and sum, 32 signed bytes.
    Q8_1,
    /// GGML 10: K-quant, 256 elements, 2-bit.
    Q2K,
    /// GGML 11: K-quant, 256 elements, 3-bit.
    Q3K,
    /// GGML 12: K-quant, 256 elements, 4-bit.
    Q4K,
    /// GGML 13: K-quant, 256 elements, 5-bit.
    Q5K,
    /// GGML 14: K-quant, 256 elements, 6-bit.
    Q6K,
    /// GGML 15: K-quant, 256 elements, 8-bit (intermediate type).
    Q8K,
    /// GGML 16: importance quant, 256 elements.
    Iq2Xxs,
    /// GGML 17: importance quant, 256 elements.
    Iq2Xs,
    /// GGML 18: importance quant, 256 elements.
    Iq3Xxs,
    /// GGML 19: importance quant, 256 elements.
    Iq1S,
    /// GGML 20: non-linear 4-bit quant, 32 elements.
    Iq4Nl,
    /// GGML 21: importance quant, 256 elements.
    Iq3S,
    /// GGML 22: importance quant, 256 elements.
    Iq2S,
    /// GGML 23: importance quant, 256 elements.
    Iq4Xs,
    /// Signed 8-bit integer (GGML 24, safetensors `I8`).
    I8,
    /// Signed 16-bit integer (GGML 25, safetensors `I16`).
    I16,
    /// Signed 32-bit integer (GGML 26, safetensors `I32`).
    I32,
    /// Signed 64-bit integer (GGML 27, safetensors `I64`).
    I64,
    /// IEEE 754 double precision (GGML 28, safetensors `F64`).
    F64,
    /// GGML 29: importance quant, 256 elements.
    Iq1M,
    /// bfloat16 (GGML 30, safetensors `BF16`).
    Bf16,
    /// GGML 34: ternary quant, 256 elements.
    Tq1_0,
    /// GGML 35: ternary quant, 256 elements.
    Tq2_0,
    /// GGML 39: OCP MX FP4, 32 elements with a shared E8M0 scale.
    Mxfp4,
    /// GGML 40: NVIDIA FP4, 64 elements with E4M3 scales.
    Nvfp4,
    /// GGML 41: 1-bit quant, 128 elements.
    Q1_0,
    /// GGML 42: 2-bit quant, 64 elements.
    Q2_0,
    /// FP8 E4M3 (GGML 43, safetensors `F8_E4M3`).
    F8E4M3,
    /// safetensors `BOOL`, one byte per element.
    Bool,
    /// safetensors `U8`.
    U8,
    /// safetensors `U16`.
    U16,
    /// safetensors `U32`.
    U32,
    /// safetensors `U64`.
    U64,
    /// safetensors `C64`: complex number of two f32 parts.
    C64,
    /// safetensors `F4`: OCP MX FP4, two elements per byte.
    F4,
    /// safetensors `F6_E2M3`: OCP MX FP6, four elements per three bytes.
    F6E2M3,
    /// safetensors `F6_E3M2`: OCP MX FP6, four elements per three bytes.
    F6E3M2,
    /// safetensors `F8_E5M2`.
    F8E5M2,
    /// safetensors `F8_E8M0`: OCP MX scale type.
    F8E8M0,
    /// safetensors `F8_E4M3FNUZ`.
    F8E4M3Fnuz,
    /// safetensors `F8_E5M2FNUZ`.
    F8E5M2Fnuz,
    /// A GGML type id this crate does not recognise.
    ///
    /// Its byte length cannot be computed from the shape, so the reader infers
    /// the tensor's extent from the layout; see [`crate::TensorInfo`].
    Unknown(u32),
}

/// One row of the GGML type table: id, variant, block elements, block bytes.
///
/// Source: `ggml.h` (`enum ggml_type`) and `GGML_QUANT_SIZES` in gguf-py
/// `constants.py`, llama.cpp master. `QK_K` is 256.
const GGML_TABLE: [(u32, Dtype, u64, u64); 36] = [
    (0, Dtype::F32, 1, 4),
    (1, Dtype::F16, 1, 2),
    (2, Dtype::Q4_0, 32, 18),
    (3, Dtype::Q4_1, 32, 20),
    (6, Dtype::Q5_0, 32, 22),
    (7, Dtype::Q5_1, 32, 24),
    (8, Dtype::Q8_0, 32, 34),
    (9, Dtype::Q8_1, 32, 36),
    (10, Dtype::Q2K, 256, 84),
    (11, Dtype::Q3K, 256, 110),
    (12, Dtype::Q4K, 256, 144),
    (13, Dtype::Q5K, 256, 176),
    (14, Dtype::Q6K, 256, 210),
    (15, Dtype::Q8K, 256, 292),
    (16, Dtype::Iq2Xxs, 256, 66),
    (17, Dtype::Iq2Xs, 256, 74),
    (18, Dtype::Iq3Xxs, 256, 98),
    (19, Dtype::Iq1S, 256, 50),
    (20, Dtype::Iq4Nl, 32, 18),
    (21, Dtype::Iq3S, 256, 110),
    (22, Dtype::Iq2S, 256, 82),
    (23, Dtype::Iq4Xs, 256, 136),
    (24, Dtype::I8, 1, 1),
    (25, Dtype::I16, 1, 2),
    (26, Dtype::I32, 1, 4),
    (27, Dtype::I64, 1, 8),
    (28, Dtype::F64, 1, 8),
    (29, Dtype::Iq1M, 256, 56),
    (30, Dtype::Bf16, 1, 2),
    (34, Dtype::Tq1_0, 256, 54),
    (35, Dtype::Tq2_0, 256, 66),
    (39, Dtype::Mxfp4, 32, 17),
    (40, Dtype::Nvfp4, 64, 36),
    (41, Dtype::Q1_0, 128, 18),
    (42, Dtype::Q2_0, 64, 18),
    (43, Dtype::F8E4M3, 1, 1),
];

/// Every named variant with its manifest label and, if any, safetensors name.
const NAMES: [(Dtype, &str, Option<&str>); 49] = [
    (Dtype::F32, "f32", Some("F32")),
    (Dtype::F16, "f16", Some("F16")),
    (Dtype::Q4_0, "q4_0", None),
    (Dtype::Q4_1, "q4_1", None),
    (Dtype::Q5_0, "q5_0", None),
    (Dtype::Q5_1, "q5_1", None),
    (Dtype::Q8_0, "q8_0", None),
    (Dtype::Q8_1, "q8_1", None),
    (Dtype::Q2K, "q2_k", None),
    (Dtype::Q3K, "q3_k", None),
    (Dtype::Q4K, "q4_k", None),
    (Dtype::Q5K, "q5_k", None),
    (Dtype::Q6K, "q6_k", None),
    (Dtype::Q8K, "q8_k", None),
    (Dtype::Iq2Xxs, "iq2_xxs", None),
    (Dtype::Iq2Xs, "iq2_xs", None),
    (Dtype::Iq3Xxs, "iq3_xxs", None),
    (Dtype::Iq1S, "iq1_s", None),
    (Dtype::Iq4Nl, "iq4_nl", None),
    (Dtype::Iq3S, "iq3_s", None),
    (Dtype::Iq2S, "iq2_s", None),
    (Dtype::Iq4Xs, "iq4_xs", None),
    (Dtype::I8, "i8", Some("I8")),
    (Dtype::I16, "i16", Some("I16")),
    (Dtype::I32, "i32", Some("I32")),
    (Dtype::I64, "i64", Some("I64")),
    (Dtype::F64, "f64", Some("F64")),
    (Dtype::Iq1M, "iq1_m", None),
    (Dtype::Bf16, "bf16", Some("BF16")),
    (Dtype::Tq1_0, "tq1_0", None),
    (Dtype::Tq2_0, "tq2_0", None),
    (Dtype::Mxfp4, "mxfp4", None),
    (Dtype::Nvfp4, "nvfp4", None),
    (Dtype::Q1_0, "q1_0", None),
    (Dtype::Q2_0, "q2_0", None),
    (Dtype::F8E4M3, "f8_e4m3", Some("F8_E4M3")),
    (Dtype::Bool, "bool", Some("BOOL")),
    (Dtype::U8, "u8", Some("U8")),
    (Dtype::U16, "u16", Some("U16")),
    (Dtype::U32, "u32", Some("U32")),
    (Dtype::U64, "u64", Some("U64")),
    (Dtype::C64, "c64", Some("C64")),
    (Dtype::F4, "f4", Some("F4")),
    (Dtype::F6E2M3, "f6_e2m3", Some("F6_E2M3")),
    (Dtype::F6E3M2, "f6_e3m2", Some("F6_E3M2")),
    (Dtype::F8E5M2, "f8_e5m2", Some("F8_E5M2")),
    (Dtype::F8E8M0, "f8_e8m0", Some("F8_E8M0")),
    (Dtype::F8E4M3Fnuz, "f8_e4m3fnuz", Some("F8_E4M3FNUZ")),
    (Dtype::F8E5M2Fnuz, "f8_e5m2fnuz", Some("F8_E5M2FNUZ")),
];

/// Block geometry of the types that only safetensors uses.
const SAFETENSORS_ONLY_BLOCKS: [(Dtype, u64, u64); 13] = [
    (Dtype::Bool, 1, 1),
    (Dtype::U8, 1, 1),
    (Dtype::U16, 1, 2),
    (Dtype::U32, 1, 4),
    (Dtype::U64, 1, 8),
    (Dtype::C64, 1, 8),
    (Dtype::F4, 2, 1),
    (Dtype::F6E2M3, 4, 3),
    (Dtype::F6E3M2, 4, 3),
    (Dtype::F8E5M2, 1, 1),
    (Dtype::F8E8M0, 1, 1),
    (Dtype::F8E4M3Fnuz, 1, 1),
    (Dtype::F8E5M2Fnuz, 1, 1),
];

const UNKNOWN_PREFIX: &str = "unknown(";

impl Dtype {
    /// Maps a GGML type id to a dtype; unrecognised ids become [`Dtype::Unknown`].
    ///
    /// ```
    /// use selvedge_tensor::Dtype;
    /// assert_eq!(Dtype::from_ggml(8), Dtype::Q8_0);
    /// assert_eq!(Dtype::from_ggml(4), Dtype::Unknown(4)); // Q4_2, removed
    /// ```
    #[must_use]
    pub fn from_ggml(id: u32) -> Self {
        GGML_TABLE
            .iter()
            .find(|(table_id, ..)| *table_id == id)
            .map_or(Dtype::Unknown(id), |(_, dtype, ..)| *dtype)
    }

    /// The GGML type id, if this type exists in GGML.
    ///
    /// [`Dtype::Unknown`] returns the id it was read with.
    #[must_use]
    pub fn ggml_id(self) -> Option<u32> {
        if let Dtype::Unknown(id) = self {
            return Some(id);
        }
        GGML_TABLE
            .iter()
            .find(|(_, dtype, ..)| *dtype == self)
            .map(|(id, ..)| *id)
    }

    /// Maps a safetensors dtype name such as `"BF16"` to a dtype.
    #[must_use]
    pub fn from_safetensors(name: &str) -> Option<Self> {
        NAMES
            .iter()
            .find(|(_, _, st)| *st == Some(name))
            .map(|(dtype, ..)| *dtype)
    }

    /// The safetensors dtype name, if this type exists in safetensors.
    #[must_use]
    pub fn safetensors_name(self) -> Option<&'static str> {
        NAMES
            .iter()
            .find(|(dtype, ..)| *dtype == self)
            .and_then(|(_, _, st)| *st)
    }

    /// Storage geometry, or `None` for [`Dtype::Unknown`].
    ///
    /// ```
    /// use selvedge_tensor::{Block, Dtype};
    /// assert_eq!(Dtype::Q4K.block(), Some(Block { elements: 256, bytes: 144 }));
    /// assert_eq!(Dtype::Unknown(77).block(), None);
    /// ```
    #[must_use]
    pub fn block(self) -> Option<Block> {
        let ggml = GGML_TABLE
            .iter()
            .find(|(_, dtype, ..)| *dtype == self)
            .map(|(_, _, elements, bytes)| (*elements, *bytes));
        let safetensors = || {
            SAFETENSORS_ONLY_BLOCKS
                .iter()
                .find(|(dtype, ..)| *dtype == self)
                .map(|(_, elements, bytes)| (*elements, *bytes))
        };
        ggml.or_else(safetensors)
            .map(|(elements, bytes)| Block { elements, bytes })
    }

    /// Stable lowercase label written into manifests, such as `"q8_0"`.
    ///
    /// [`Dtype::Unknown`] is labelled `unknown(<id>)`, for example `unknown(77)`.
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Dtype::Unknown(id) => format!("{UNKNOWN_PREFIX}{id})"),
            named => NAMES
                .iter()
                .find(|(dtype, ..)| *dtype == named)
                .map_or_else(String::new, |(_, label, _)| (*label).to_string()),
        }
    }

    /// Byte length of `elements` values, or `None` if the count is not a whole
    /// number of blocks, the type is unknown, or the length overflows `u64`.
    #[must_use]
    pub fn byte_len(self, elements: u64) -> Option<u64> {
        let block = self.block()?;
        if elements.checked_rem(block.elements)? != 0 {
            return None;
        }
        elements
            .checked_div(block.elements)?
            .checked_mul(block.bytes)
    }
}

impl Dtype {
    /// Appends the f32 values of `bytes`, a run of whole storage blocks of
    /// this dtype, to `out`, in storage order.
    ///
    /// Supported: F32, F16, BF16, F64 (narrowed), Q8_0, and the integer types
    /// I8 to I64 and U8 to U64 (converted as by `as f32`, so integers above
    /// 2^24 in magnitude round). Any slice that is a whole number of blocks
    /// works, so a caller can decode one row, one Q8_0 block of 34 bytes or a
    /// whole tensor. On error `out` is left as it was.
    ///
    /// ```
    /// use selvedge_tensor::Dtype;
    /// // One Q8_0 block: f16 scale 0.5, then 32 signed bytes.
    /// let mut block = vec![0x00, 0x38];
    /// block.extend((0..32).map(|i: i8| (i - 16).to_le_bytes()[0]));
    /// let mut out = Vec::new();
    /// Dtype::Q8_0.decode_f32_into(&block, &mut out)?;
    /// assert_eq!(out.len(), 32);
    /// assert_eq!((out[0], out[31]), (-8.0, 7.5));
    /// assert!(Dtype::Q8_0.decode_f32_into(&block[..33], &mut out).is_err());
    /// # Ok::<(), selvedge_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for every other dtype, [`Error::PartialBlock`]
    /// if `bytes` is not a whole number of blocks, and [`Error::Allocation`]
    /// if `out` cannot grow.
    pub fn decode_f32_into(self, bytes: &[u8], out: &mut Vec<f32>) -> crate::Result<()> {
        let decoder = decoder(self).ok_or(Error::Unsupported(self))?;
        let block = self.block().ok_or(Error::Unsupported(self))?;
        let len = to_u64(bytes.len());
        if len.checked_rem(block.bytes) != Some(0) {
            return Err(Error::PartialBlock { dtype: self, len });
        }
        let elements = len
            .checked_div(block.bytes)
            .and_then(|blocks| blocks.checked_mul(block.elements))
            .ok_or(Error::PartialBlock { dtype: self, len })?;
        let count = usize::try_from(elements).map_err(|_| Error::Allocation(elements))?;
        out.try_reserve(count)
            .map_err(|_| Error::Allocation(elements))?;
        let before = out.len();
        decoder(bytes, out);
        if out.len().checked_sub(before) != Some(count) {
            out.truncate(before);
            return Err(Error::Internal(
                "a decoder produced the wrong number of values",
            ));
        }
        Ok(())
    }
}

impl Dtype {
    /// Whether [`Dtype::decode_f32_into`] supports this dtype.
    pub(crate) fn can_decode(self) -> bool {
        decoder(self).is_some()
    }

    /// Whether [`Dtype::encode_f32_into`] and [`Dtype::encode_f64_into`]
    /// support this dtype: F32, F16, BF16, F64 and Q8_0.
    ///
    /// ```
    /// use selvedge_tensor::Dtype;
    /// assert!(Dtype::Q8_0.can_encode());
    /// assert!(!Dtype::Q4K.can_encode());
    /// ```
    #[must_use]
    pub fn can_encode(self) -> bool {
        matches!(
            self,
            Dtype::F32 | Dtype::F16 | Dtype::Bf16 | Dtype::F64 | Dtype::Q8_0
        )
    }
}

/// What an encoder does with a value that is not finite.
///
/// "Not finite" covers NaN, the infinities, and a finite value too large in
/// magnitude for the target type, which round-to-nearest would turn into an
/// infinity. The default refuses all three.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NonFinite {
    /// Fail with [`Error::Unencodable`] naming the first such value.
    #[default]
    Reject,
    /// Store it. An infinity keeps its sign; a finite value that overflows
    /// becomes the infinity of its sign, as IEEE 754 round-to-nearest
    /// specifies; every NaN becomes the type's canonical quiet NaN (sign
    /// clear, top mantissa bit set, other mantissa bits clear). Q8_0 refuses
    /// non-finite values whatever this says.
    Allow,
}

/// Bits of the canonical quiet NaN written for a NaN input.
const F32_NAN: u32 = 0x7fc0_0000;
const F64_NAN: u64 = 0x7ff8_0000_0000_0000;
const F16_NAN: u16 = 0x7e00;
const BF16_NAN: u16 = 0x7fc0;

/// The largest value of a Q8_0 quant, `(1 << 7) - 1` in llama.cpp.
const Q8_0_MAX: f32 = 127.0;

impl Dtype {
    /// Appends the stored bytes of `values`, encoded in this dtype, to `out`.
    ///
    /// The inverse of [`Dtype::decode_f32_into`] for the dtypes
    /// [`Dtype::can_encode`] accepts. Every conversion rounds to nearest,
    /// ties to even, and is the same on every platform:
    ///
    /// - **F32** stores each value's bits; **F64** widens it, which is exact.
    /// - **F16** and **BF16** round each value with `half::f16::from_f32`
    ///   and `half::bf16::from_f32`.
    /// - **Q8_0** takes whole blocks of 32 values and quantises each block
    ///   as llama.cpp's reference quantiser `quantize_row_q8_0_ref` does,
    ///   in binary32 arithmetic: `amax` is the largest `|x|`,
    ///   `d = amax / 127`, `id = 1 / d` (or 0 when `d` is 0), the scale
    ///   stored is `d` rounded to binary16, and each quant is
    ///   `round(x * id)` with halves rounded away from zero. A block of
    ///   zeros is therefore 34 zero bytes. Note that `id` comes from the
    ///   binary32 `d`, not from the stored binary16 scale.
    ///
    /// Non-finite values follow `non_finite` (see [`NonFinite`]). Q8_0
    /// refuses them always, and also refuses a block whose scale would be
    /// infinite in binary16 (`amax` above about 8.3 million) or whose `d` is
    /// so small that `1 / d` overflows binary32, where the reference
    /// arithmetic has no defined result. On error `out` is left as it was.
    ///
    /// ```
    /// use selvedge_tensor::{Dtype, NonFinite};
    /// let mut out = Vec::new();
    /// Dtype::F16.encode_f32_into(&[1.0, -2.0], NonFinite::Reject, &mut out)?;
    /// assert_eq!(out, [0x00, 0x3c, 0x00, 0xc0]);
    ///
    /// // One Q8_0 block whose largest magnitude is 127: d = 1, and the
    /// // halves round away from zero.
    /// let mut block = [0.0f32; 32];
    /// block[0] = 127.0;
    /// block[1] = 2.5;
    /// block[2] = -2.5;
    /// out.clear();
    /// Dtype::Q8_0.encode_f32_into(&block, NonFinite::Reject, &mut out)?;
    /// assert_eq!(&out[..5], &[0x00, 0x3c, 127, 3, (-3i8).to_le_bytes()[0]]);
    /// # Ok::<(), selvedge_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::CannotEncode`] for a dtype outside the list above,
    /// [`Error::PartialBlockValues`] if a Q8_0 input is not a whole number
    /// of 32-value blocks, [`Error::Unencodable`] for a refused value, and
    /// [`Error::Allocation`] if `out` cannot grow.
    pub fn encode_f32_into(
        self,
        values: &[f32],
        non_finite: NonFinite,
        out: &mut Vec<u8>,
    ) -> crate::Result<()> {
        let before = out.len();
        let result = self.encode_f32_unchecked(values, non_finite, out);
        if result.is_err() {
            out.truncate(before);
        }
        result
    }

    /// Appends the stored bytes of `values`, encoded in this dtype, to `out`.
    ///
    /// **F64** stores each value's bits exactly. Every other dtype first
    /// rounds each value to binary32 (to nearest, ties to even), then encodes
    /// it as [`Dtype::encode_f32_into`] does. A finite value too large for
    /// binary32 counts as non-finite at that first step. Because there are
    /// two roundings, a value can land on a different F16 or BF16 neighbour
    /// than a single correctly rounded conversion from binary64 would give;
    /// this is the behaviour of every framework that converts through
    /// binary32, and it is the same on every platform.
    ///
    /// ```
    /// use selvedge_tensor::{Dtype, NonFinite};
    /// let mut out = Vec::new();
    /// Dtype::F64.encode_f64_into(&[0.1], NonFinite::Reject, &mut out)?;
    /// assert_eq!(out, 0.1f64.to_le_bytes());
    /// assert!(Dtype::F32
    ///     .encode_f64_into(&[1e39], NonFinite::Reject, &mut out)
    ///     .is_err());
    /// # Ok::<(), selvedge_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As for [`Dtype::encode_f32_into`].
    pub fn encode_f64_into(
        self,
        values: &[f64],
        non_finite: NonFinite,
        out: &mut Vec<u8>,
    ) -> crate::Result<()> {
        if !self.can_encode() {
            return Err(Error::CannotEncode(self));
        }
        if self == Dtype::F64 {
            let before = out.len();
            let result = reserve(out, values.len(), 8).and_then(|()| {
                for (index, &v) in values.iter().enumerate() {
                    let bits = if v.is_nan() {
                        refuse_unless(non_finite, self, index, "NaN")?;
                        F64_NAN
                    } else {
                        if v.is_infinite() {
                            refuse_unless(non_finite, self, index, "infinite")?;
                        }
                        v.to_bits()
                    };
                    out.extend_from_slice(&bits.to_le_bytes());
                }
                Ok(())
            });
            if result.is_err() {
                out.truncate(before);
            }
            return result;
        }
        let mut narrowed = Vec::new();
        narrowed
            .try_reserve_exact(values.len())
            .map_err(|_| Error::Allocation(to_u64(values.len())))?;
        for (index, &v) in values.iter().enumerate() {
            let f = narrow::f64(v);
            if v.is_finite() && f.is_infinite() {
                // Q8_0 refuses every non-finite value, whatever the policy.
                let policy = if self == Dtype::Q8_0 {
                    NonFinite::Reject
                } else {
                    non_finite
                };
                refuse_unless(policy, self, index, "too large for binary32")?;
            }
            narrowed.push(f);
        }
        self.encode_f32_into(&narrowed, non_finite, out)
    }

    /// The body of `encode_f32_into`; may leave partial output on error.
    fn encode_f32_unchecked(
        self,
        values: &[f32],
        non_finite: NonFinite,
        out: &mut Vec<u8>,
    ) -> crate::Result<()> {
        match self {
            Dtype::F32 => {
                reserve(out, values.len(), 4)?;
                for (index, &v) in values.iter().enumerate() {
                    let bits = if v.is_nan() {
                        refuse_unless(non_finite, self, index, "NaN")?;
                        F32_NAN
                    } else {
                        if v.is_infinite() {
                            refuse_unless(non_finite, self, index, "infinite")?;
                        }
                        v.to_bits()
                    };
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
            Dtype::F64 => {
                reserve(out, values.len(), 8)?;
                for (index, &v) in values.iter().enumerate() {
                    let bits = if v.is_nan() {
                        refuse_unless(non_finite, self, index, "NaN")?;
                        F64_NAN
                    } else {
                        if v.is_infinite() {
                            refuse_unless(non_finite, self, index, "infinite")?;
                        }
                        f64::from(v).to_bits()
                    };
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
            Dtype::F16 | Dtype::Bf16 => {
                reserve(out, values.len(), 2)?;
                for (index, &v) in values.iter().enumerate() {
                    let bits = if v.is_nan() {
                        refuse_unless(non_finite, self, index, "NaN")?;
                        if self == Dtype::F16 {
                            F16_NAN
                        } else {
                            BF16_NAN
                        }
                    } else {
                        if v.is_infinite() {
                            refuse_unless(non_finite, self, index, "infinite")?;
                        }
                        let (bits, infinite) = if self == Dtype::F16 {
                            let h = half::f16::from_f32(v);
                            (h.to_bits(), h.is_infinite())
                        } else {
                            let h = half::bf16::from_f32(v);
                            (h.to_bits(), h.is_infinite())
                        };
                        if infinite && v.is_finite() {
                            refuse_unless(non_finite, self, index, "rounds to infinity")?;
                        }
                        bits
                    };
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
            Dtype::Q8_0 => encode_q8_0(values, out)?,
            _ => return Err(Error::CannotEncode(self)),
        }
        Ok(())
    }
}

/// Reserves room for `count` values of `width` bytes each.
fn reserve(out: &mut Vec<u8>, count: usize, width: usize) -> crate::Result<()> {
    let bytes = count
        .checked_mul(width)
        .ok_or(Error::Allocation(to_u64(count)))?;
    out.try_reserve(bytes)
        .map_err(|_| Error::Allocation(to_u64(count)))
}

fn unencodable(dtype: Dtype, index: usize, reason: &'static str) -> Error {
    Error::Unencodable {
        dtype,
        index: to_u64(index),
        reason,
    }
}

/// Passes when the policy allows non-finite values.
fn refuse_unless(
    non_finite: NonFinite,
    dtype: Dtype,
    index: usize,
    reason: &'static str,
) -> crate::Result<()> {
    match non_finite {
        NonFinite::Allow => Ok(()),
        NonFinite::Reject => Err(unencodable(dtype, index, reason)),
    }
}

/// Q8_0 elements per block.
const Q8_0_BLOCK: usize = 32;

/// Quantises whole blocks of 32 values as `quantize_row_q8_0_ref` does.
fn encode_q8_0(values: &[f32], out: &mut Vec<u8>) -> crate::Result<()> {
    let dtype = Dtype::Q8_0;
    if values.len() % Q8_0_BLOCK != 0 {
        return Err(Error::PartialBlockValues {
            dtype,
            count: to_u64(values.len()),
        });
    }
    if let Some(index) = values.iter().position(|v| !v.is_finite()) {
        return Err(unencodable(dtype, index, "Q8_0 values must be finite"));
    }
    let blocks = values.len() / Q8_0_BLOCK;
    reserve(out, blocks, 34)?;
    for (number, block) in values.chunks_exact(Q8_0_BLOCK).enumerate() {
        let first = number.saturating_mul(Q8_0_BLOCK);
        // MAX(amax, fabsf(v)) in C: keep amax unless |v| is larger.
        let amax = block.iter().fold(
            0.0f32,
            |amax, v| if amax > v.abs() { amax } else { v.abs() },
        );
        let d = amax / Q8_0_MAX;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        if !id.is_finite() {
            return Err(unencodable(
                dtype,
                first,
                "the block's scale is too small to invert in binary32",
            ));
        }
        let scale = half::f16::from_f32(d);
        if scale.is_infinite() {
            return Err(unencodable(
                dtype,
                first,
                "the block's scale exceeds the binary16 range",
            ));
        }
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend(
            block
                .iter()
                .map(|&x| narrow::quant((x * id).round()).to_le_bytes()[0]),
        );
    }
    Ok(())
}

/// A decoder appending the f32 values of whole blocks; see `decode_f32_into`.
type Decoder = fn(&[u8], &mut Vec<f32>);

fn decoder(dtype: Dtype) -> Option<Decoder> {
    Some(match dtype {
        Dtype::F32 => |b, out| out.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes(le(c)))),
        Dtype::F16 => |b, out| {
            out.extend(
                b.chunks_exact(2)
                    .map(|c| half::f16::from_le_bytes(le(c)).to_f32()),
            )
        },
        Dtype::Bf16 => |b, out| {
            out.extend(
                b.chunks_exact(2)
                    .map(|c| half::bf16::from_le_bytes(le(c)).to_f32()),
            )
        },
        Dtype::F64 => |b, out| {
            out.extend(
                b.chunks_exact(8)
                    .map(|c| narrow::f64(f64::from_le_bytes(le(c)))),
            )
        },
        Dtype::I8 => |b, out| out.extend(b.iter().map(|&c| f32::from(i8::from_le_bytes([c])))),
        Dtype::U8 => |b, out| out.extend(b.iter().map(|&c| f32::from(c))),
        Dtype::I16 => |b, out| {
            out.extend(
                b.chunks_exact(2)
                    .map(|c| f32::from(i16::from_le_bytes(le(c)))),
            )
        },
        Dtype::U16 => |b, out| {
            out.extend(
                b.chunks_exact(2)
                    .map(|c| f32::from(u16::from_le_bytes(le(c)))),
            )
        },
        Dtype::I32 => |b, out| {
            out.extend(
                b.chunks_exact(4)
                    .map(|c| narrow::i32(i32::from_le_bytes(le(c)))),
            )
        },
        Dtype::U32 => |b, out| {
            out.extend(
                b.chunks_exact(4)
                    .map(|c| narrow::u32(u32::from_le_bytes(le(c)))),
            )
        },
        Dtype::I64 => |b, out| {
            out.extend(
                b.chunks_exact(8)
                    .map(|c| narrow::i64(i64::from_le_bytes(le(c)))),
            )
        },
        Dtype::U64 => |b, out| {
            out.extend(
                b.chunks_exact(8)
                    .map(|c| narrow::u64(u64::from_le_bytes(le(c)))),
            )
        },
        Dtype::Q8_0 => decode_q8_0,
        _ => return None,
    })
}

/// Copies a chunk produced by `chunks_exact(N)` into an array.
///
/// `chunks_exact(N)` only yields chunks of exactly `N` bytes, so the fallback
/// is unreachable; `decode_f32_into` also checks the output length.
fn le<const N: usize>(chunk: &[u8]) -> [u8; N] {
    <[u8; N]>::try_from(chunk).unwrap_or([0u8; N])
}

/// Q8_0: per 32 elements, an f16 scale `d` then 32 signed bytes; value = d * q.
fn decode_q8_0(bytes: &[u8], out: &mut Vec<f32>) {
    for block in bytes.chunks_exact(34) {
        let Some((scale, quants)) = block.split_first_chunk::<2>() else {
            continue;
        };
        let d = half::f16::from_le_bytes(*scale).to_f32();
        out.extend(
            quants
                .iter()
                .map(|&q| d * f32::from(i8::from_le_bytes([q]))),
        );
    }
}

/// Lossy numeric conversions to f32, the documented behaviour of the decoder.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "rounding to the nearest f32 is the intended conversion"
)]
mod narrow {
    pub(super) fn f64(v: f64) -> f32 {
        v as f32
    }
    pub(super) fn i32(v: i32) -> f32 {
        v as f32
    }
    pub(super) fn u32(v: u32) -> f32 {
        v as f32
    }
    pub(super) fn i64(v: i64) -> f32 {
        v as f32
    }
    pub(super) fn u64(v: u64) -> f32 {
        v as f32
    }
    /// A rounded Q8_0 quant. `|x * id|` is at most 127 plus a few units in
    /// the last place, so the clamp never changes a value; it only makes
    /// the conversion total.
    pub(super) fn quant(v: f32) -> i8 {
        v.clamp(-128.0, 127.0) as i8
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label())
    }
}

/// Error returned when a string is not a [`Dtype`] label.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unrecognised dtype label {0:?}")]
pub struct ParseDtypeError(String);

/// Whether `digits` is a decimal number as [`Dtype::label`] writes it: ASCII
/// digits only, at least one, and no leading zero unless it is `0` itself.
pub(crate) fn is_canonical_decimal(digits: &str) -> bool {
    !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && (digits == "0" || !digits.starts_with('0'))
}

/// The id in an `unknown(<id>)` label written canonically, whether or not
/// this crate's table knows the id.
pub(crate) fn unknown_label_id(label: &str) -> Option<u32> {
    label
        .strip_prefix(UNKNOWN_PREFIX)
        .and_then(|rest| rest.strip_suffix(')'))
        .filter(|digits| is_canonical_decimal(digits))
        .and_then(|digits| digits.parse::<u32>().ok())
}

impl FromStr for Dtype {
    type Err = ParseDtypeError;

    /// Parses a label produced by [`Dtype::label`].
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Some((dtype, ..)) = NAMES.iter().find(|(_, label, _)| *label == s) {
            return Ok(*dtype);
        }
        s.strip_prefix(UNKNOWN_PREFIX)
            .and_then(|rest| rest.strip_suffix(')'))
            .filter(|digits| is_canonical_decimal(digits))
            .and_then(|digits| digits.parse::<u32>().ok())
            .map(Dtype::from_ggml)
            .filter(|dtype| matches!(dtype, Dtype::Unknown(_)))
            .ok_or_else(|| ParseDtypeError(s.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_named_variant_round_trips_through_its_label() {
        for (dtype, label, _) in NAMES {
            assert_eq!(dtype.label(), label);
            assert_eq!(label.parse::<Dtype>(), Ok(dtype), "label {label}");
            assert!(dtype.block().is_some(), "{label} has no geometry");
        }
        assert_eq!("unknown(4)".parse::<Dtype>(), Ok(Dtype::Unknown(4)));
        assert!("unknown(8)".parse::<Dtype>().is_err(), "8 is q8_0");
        assert!("unknown(+4)".parse::<Dtype>().is_err());
        assert!("unknown(04)".parse::<Dtype>().is_err(), "leading zero");
        assert_eq!(unknown_label_id("unknown(8)"), Some(8));
        assert_eq!(unknown_label_id("unknown(08)"), None);
    }

    #[test]
    fn ggml_table_matches_upstream_and_removed_ids_are_unknown() {
        for (id, dtype, ..) in GGML_TABLE {
            assert_eq!(Dtype::from_ggml(id), dtype);
            assert_eq!(dtype.ggml_id(), Some(id));
        }
        for removed in [4, 5, 31, 32, 33, 36, 37, 38, 44, u32::MAX] {
            assert_eq!(Dtype::from_ggml(removed), Dtype::Unknown(removed));
        }
        let highest = GGML_TABLE.iter().map(|(id, ..)| *id).max();
        assert_eq!(highest.map(|id| id.saturating_add(1)), Some(TYPE_TABLE));
    }

    #[test]
    fn labels_are_unique() {
        let mut labels: Vec<&str> = NAMES.iter().map(|(_, label, _)| *label).collect();
        labels.sort_unstable();
        let before = labels.len();
        labels.dedup();
        assert_eq!(before, labels.len());
    }
}
