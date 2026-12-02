//! The `selvedge.envelope/1` record: canonical text, digest and strict
//! parsing.

use std::fmt;

use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::device::{nullable, Device};
use crate::math::{recon_diff, Denominators, ReconDiff, Values};
use crate::text::{Label, Sha256};
use crate::{to_u64, Error, ENVELOPE_SCHEMA, MAX_ENVELOPE_BYTES};

/// An f64 written as the 16 lowercase hex digits of its IEEE 754 binary64
/// bit pattern, most significant first (`3.0` is `"4008000000000000"`).
///
/// The text form of a JSON number depends on the formatter that wrote it:
/// serde_json's current formatter writes `1e+16` where its earlier one
/// (`ryu`) writes `1e16`, and Python writes `1e-05` where both write
/// `0.00001`. A bit pattern has one spelling, so the record's digest has
/// one value.
#[derive(Debug, Clone, Copy)]
struct F64Bits(f64);

impl Serialize for F64Bits {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&format!("{:016x}", self.0.to_bits()))
    }
}

impl<'de> Deserialize<'de> for F64Bits {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Hex;
        impl Visitor<'_> for Hex {
            type Value = F64Bits;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an f64 bit pattern as 16 lowercase hex digits")
            }
            fn visit_str<E: de::Error>(self, text: &str) -> Result<F64Bits, E> {
                if text.len() == 16 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                {
                    u64::from_str_radix(text, 16)
                        .map(|bits| F64Bits(f64::from_bits(bits)))
                        .map_err(|_| E::custom("an f64 bit pattern is not hex"))
                } else {
                    Err(E::custom(
                        "an f64 must be written as 16 lowercase hex digits of its bit pattern",
                    ))
                }
            }
        }
        deserializer.deserialize_str(Hex)
    }
}

/// How position 0 of each calibration sequence was treated when the
/// envelope was measured. Version 1 knows one policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionZero {
    /// Position 0 was included (the census's `U_incl0`).
    Included,
}

/// The calibration corpus the envelope was measured on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Corpus {
    /// SHA-256 of the corpus as the producer defines it.
    pub sha256: Sha256,
    /// Position-0 policy.
    pub position0: PositionZero,
}

/// Who made the record, with what code, and when.
///
/// All of it is inside the digest, so a record made twice with different
/// `created_at` values has two digests. Leave `created_at` as `None` to
/// make a record reproducible.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Creation {
    /// Name and version of the producing tool.
    pub tool: Label,
    /// SHA-256 of the code that computed the envelope, if recorded.
    #[serde(deserialize_with = "nullable")]
    pub code_sha256: Option<Sha256>,
    /// A timestamp or other note of when, as text, if recorded.
    #[serde(deserialize_with = "nullable")]
    pub created_at: Option<Label>,
}

/// How the envelope values were obtained.
#[derive(Debug, Clone, PartialEq)]
pub enum Construction {
    /// The stored envelope `U_incl0 / w_norm` from a census, optionally with
    /// the reconstruction check against a direct recomputation, which must
    /// then be within [`crate::RECON_TOL`].
    StoredFromCensus {
        /// SHA-256 of the census.
        census_sha256: Sha256,
        /// The check against a direct recomputation, if one was made.
        reconstruction: Option<ReconDiff>,
    },
    /// Recomputed directly; no census was used.
    Direct,
    /// Recomputed directly because the census has a zero `w_norm`.
    DirectZeroWNorm {
        /// SHA-256 of the census that could not be used.
        census_sha256: Sha256,
    },
    /// Recomputed directly because the stored envelope differed from the
    /// recomputation by more than [`crate::RECON_TOL`].
    DirectOutsideTolerance {
        /// SHA-256 of the census.
        census_sha256: Sha256,
        /// The check, with `rel > RECON_TOL`.
        reconstruction: ReconDiff,
    },
}

impl Construction {
    /// Applies the construction rule to a census and a direct
    /// recomputation, returning the values to record and how they were
    /// obtained:
    ///
    /// - a zero `w_norm` gives the direct values ([`Construction::DirectZeroWNorm`]);
    /// - otherwise the stored envelope is compared with the direct one and
    ///   kept if `rel <= RECON_TOL`, else the direct values are kept.
    ///
    /// ```
    /// use selvedge_envelope::{Construction, Sha256, Values};
    ///
    /// let census = Sha256::of(b"census");
    /// let direct = Values::new(vec![vec![3.0, 2.0]])?;
    /// let (values, how) =
    ///     Construction::choose(&[vec![6.0, 8.0]], &[vec![2.0, 4.0]], &census, direct)?;
    /// assert_eq!(values.blocks(), &[vec![3.0, 2.0]]);
    /// assert!(matches!(how, Construction::StoredFromCensus { .. }));
    /// # Ok::<(), selvedge_envelope::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The errors of [`Values::from_census`] other than
    /// [`Error::ZeroWNorm`], and of [`recon_diff`].
    pub fn choose(
        u_incl0: &[Vec<f64>],
        w_norm: &[Vec<f64>],
        census_sha256: &Sha256,
        direct: Values,
    ) -> Result<(Values, Self), Error> {
        let stored = match Values::from_census(u_incl0, w_norm) {
            Ok(stored) => stored,
            Err(Error::ZeroWNorm { .. }) => {
                return Ok((
                    direct,
                    Self::DirectZeroWNorm {
                        census_sha256: census_sha256.clone(),
                    },
                ))
            }
            Err(other) => return Err(other),
        };
        let reconstruction = recon_diff(&stored, &direct)?;
        if reconstruction.within_tolerance() {
            Ok((
                stored,
                Self::StoredFromCensus {
                    census_sha256: census_sha256.clone(),
                    reconstruction: Some(reconstruction),
                },
            ))
        } else {
            Ok((
                direct,
                Self::DirectOutsideTolerance {
                    census_sha256: census_sha256.clone(),
                    reconstruction,
                },
            ))
        }
    }

    /// The reconstruction check, if the record carries one.
    #[must_use]
    pub fn reconstruction(&self) -> Option<&ReconDiff> {
        match self {
            Self::StoredFromCensus { reconstruction, .. } => reconstruction.as_ref(),
            Self::DirectOutsideTolerance { reconstruction, .. } => Some(reconstruction),
            Self::Direct | Self::DirectZeroWNorm { .. } => None,
        }
    }

    /// The census digest, if a census was involved.
    #[must_use]
    pub fn census_sha256(&self) -> Option<&Sha256> {
        match self {
            Self::StoredFromCensus { census_sha256, .. }
            | Self::DirectZeroWNorm { census_sha256 }
            | Self::DirectOutsideTolerance { census_sha256, .. } => Some(census_sha256),
            Self::Direct => None,
        }
    }

    /// The record's `kind` member: `stored_from_census` or `direct`.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::StoredFromCensus { .. } => "stored_from_census",
            _ => "direct",
        }
    }

    /// The record's `fallback` member: why the direct values were used, or
    /// `None` for a stored envelope.
    #[must_use]
    pub fn fallback(&self) -> Option<&'static str> {
        match self {
            Self::StoredFromCensus { .. } => None,
            Self::Direct => Some("no_census"),
            Self::DirectZeroWNorm { .. } => Some("zero_w_norm"),
            Self::DirectOutsideTolerance { .. } => Some("reconstruction_outside_tolerance"),
        }
    }

    fn check(&self) -> Result<(), Error> {
        if let Some(r) = self.reconstruction() {
            for (name, value) in [("rel", r.rel), ("zero", r.zero)] {
                if !value.is_finite() || value.is_sign_negative() {
                    return Err(Error::Document(format!(
                        "reconstruction {name} must be finite and non-negative"
                    )));
                }
            }
        }
        match self {
            Self::StoredFromCensus {
                reconstruction: Some(r),
                ..
            } if !r.within_tolerance() => Err(Error::Document(
                "a stored envelope's reconstruction rel exceeds RECON_TOL".into(),
            )),
            Self::DirectOutsideTolerance { reconstruction, .. }
                if reconstruction.within_tolerance() =>
            {
                Err(Error::Document(
                    "fallback reconstruction_outside_tolerance with rel within RECON_TOL".into(),
                ))
            }
            _ => Ok(()),
        }
    }

    fn to_doc(&self) -> ConstructionDoc {
        ConstructionDoc {
            kind: match self {
                Self::StoredFromCensus { .. } => Kind::StoredFromCensus,
                _ => Kind::Direct,
            },
            census_sha256: self.census_sha256().cloned(),
            fallback: match self {
                Self::StoredFromCensus { .. } => None,
                Self::Direct => Some(Fallback::NoCensus),
                Self::DirectZeroWNorm { .. } => Some(Fallback::ZeroWNorm),
                Self::DirectOutsideTolerance { .. } => {
                    Some(Fallback::ReconstructionOutsideTolerance)
                }
            },
            reconstruction: self.reconstruction().map(|r| ReconDoc {
                rel: F64Bits(r.rel),
                zero: F64Bits(r.zero),
            }),
        }
    }

    fn from_doc(doc: ConstructionDoc) -> Result<Self, Error> {
        let reconstruction = doc.reconstruction.map(|r| ReconDiff {
            rel: r.rel.0,
            zero: r.zero.0,
        });
        let bad = |why: &str| Err(Error::Document(format!("construction: {why}")));
        let construction = match (doc.kind, doc.fallback, doc.census_sha256, reconstruction) {
            (Kind::StoredFromCensus, None, Some(census_sha256), reconstruction) => {
                Self::StoredFromCensus {
                    census_sha256,
                    reconstruction,
                }
            }
            (Kind::StoredFromCensus, _, _, _) => {
                return bad("stored_from_census needs census_sha256 and a null fallback")
            }
            (Kind::Direct, Some(Fallback::NoCensus), None, None) => Self::Direct,
            (Kind::Direct, Some(Fallback::ZeroWNorm), Some(census_sha256), None) => {
                Self::DirectZeroWNorm { census_sha256 }
            }
            (
                Kind::Direct,
                Some(Fallback::ReconstructionOutsideTolerance),
                Some(census_sha256),
                Some(reconstruction),
            ) => Self::DirectOutsideTolerance {
                census_sha256,
                reconstruction,
            },
            (Kind::Direct, _, _, _) => {
                return bad("the members of a direct construction do not match its fallback")
            }
        };
        construction.check()?;
        Ok(construction)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    StoredFromCensus,
    Direct,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Fallback {
    NoCensus,
    ZeroWNorm,
    ReconstructionOutsideTolerance,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReconDoc {
    rel: F64Bits,
    zero: F64Bits,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConstructionDoc {
    kind: Kind,
    #[serde(deserialize_with = "nullable")]
    census_sha256: Option<Sha256>,
    #[serde(deserialize_with = "nullable")]
    fallback: Option<Fallback>,
    #[serde(deserialize_with = "nullable")]
    reconstruction: Option<ReconDoc>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EnvelopeDoc {
    schema: String,
    model_root: Sha256,
    blocks: u64,
    neurons_per_block: u64,
    envelope: Vec<Vec<F64Bits>>,
    construction: ConstructionDoc,
    corpus: Corpus,
    delta_frac: F64Bits,
    device: Device,
    creation: Creation,
}

/// The parts of an envelope record, for [`Envelope::new`].
#[derive(Debug, Clone, PartialEq)]
pub struct EnvelopeParts {
    /// Manifest root (`selvedge_tensor::Manifest::root_sha256`) of the
    /// model file the envelope belongs to.
    pub model_root: Sha256,
    /// The per-block envelope values.
    pub values: Values,
    /// How the values were obtained.
    pub construction: Construction,
    /// The calibration corpus.
    pub corpus: Corpus,
    /// The floor fraction for denominators; usually [`crate::DELTA_FRAC`].
    pub delta_frac: f64,
    /// Where and how the values were computed.
    pub device: Device,
    /// Who made the record, with what code, and when.
    pub creation: Creation,
}

/// A validated `selvedge.envelope/1` record.
///
/// ```
/// use selvedge_envelope::{
///     Construction, Corpus, Creation, Device, Envelope, EnvelopeParts, Label, PositionZero,
///     Sha256, Values, DELTA_FRAC,
/// };
///
/// let envelope = Envelope::new(EnvelopeParts {
///     model_root: Sha256::of(b"manifest"),
///     values: Values::new(vec![vec![3.0, 2.0, 1.0]])?,
///     construction: Construction::Direct,
///     corpus: Corpus { sha256: Sha256::of(b"corpus"), position0: PositionZero::Included },
///     delta_frac: DELTA_FRAC,
///     device: Device::default(),
///     creation: Creation { tool: Label::new("example 1")?, code_sha256: None, created_at: None },
/// })?;
/// let text = envelope.to_canonical_json()?;
/// let back = Envelope::from_json(&text)?;
/// assert_eq!(back, envelope);
/// assert_eq!(back.sha256()?, envelope.sha256()?);
/// # Ok::<(), selvedge_envelope::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Envelope {
    parts: EnvelopeParts,
}

impl Envelope {
    /// Validates the parts into a record.
    ///
    /// # Errors
    ///
    /// [`Error::DeltaFrac`] unless `delta_frac` is positive and finite;
    /// [`Error::Document`] if the construction is inconsistent (a stored
    /// envelope whose check exceeds [`crate::RECON_TOL`], or the reverse);
    /// the errors of [`Device::validate`].
    pub fn new(parts: EnvelopeParts) -> Result<Self, Error> {
        if !(parts.delta_frac.is_finite() && parts.delta_frac > 0.0) {
            return Err(Error::DeltaFrac);
        }
        parts.construction.check()?;
        parts.device.validate()?;
        Ok(Self { parts })
    }

    /// Parses and validates a record.
    ///
    /// # Errors
    ///
    /// [`Error::Limit`] if the text is longer than [`MAX_ENVELOPE_BYTES`];
    /// [`Error::Document`] for invalid JSON, an unknown, missing or
    /// repeated member, a wrong type or schema, or `blocks` and
    /// `neurons_per_block` that do not match the values; the errors of
    /// [`Values::new`] (ragged, NaN, infinite or negative values) and of
    /// [`Envelope::new`].
    pub fn from_json(text: &str) -> Result<Self, Error> {
        let len = to_u64(text.len());
        if len > MAX_ENVELOPE_BYTES {
            return Err(Error::Limit {
                what: "envelope record size",
                value: len,
                max: MAX_ENVELOPE_BYTES,
            });
        }
        let doc: EnvelopeDoc = serde_json::from_str(text)
            .map_err(|e| Error::Document(selvedge_tensor::escape_for_terminal(&e.to_string())))?;
        if doc.schema != ENVELOPE_SCHEMA {
            return Err(Error::Document(format!(
                "schema {}, expected {ENVELOPE_SCHEMA}",
                selvedge_tensor::escape_for_terminal(&doc.schema)
            )));
        }
        let values = Values::new(
            doc.envelope
                .into_iter()
                .map(|row| row.into_iter().map(|v| v.0).collect())
                .collect(),
        )?;
        if to_u64(values.block_count()) != doc.blocks
            || to_u64(values.neurons_per_block()) != doc.neurons_per_block
        {
            return Err(Error::Document(format!(
                "blocks {} and neurons_per_block {} do not match the {}x{} envelope",
                doc.blocks,
                doc.neurons_per_block,
                values.block_count(),
                values.neurons_per_block()
            )));
        }
        Self::new(EnvelopeParts {
            model_root: doc.model_root,
            values,
            construction: Construction::from_doc(doc.construction)?,
            corpus: doc.corpus,
            delta_frac: doc.delta_frac.0,
            device: doc.device,
            creation: doc.creation,
        })
    }

    /// The record as canonical JSON (the manifest specification's canonical
    /// text: sorted members, two-space indent, final line feed).
    ///
    /// # Errors
    ///
    /// [`Error::Internal`] only if serialisation fails, which is a bug.
    pub fn to_canonical_json(&self) -> Result<String, Error> {
        let p = &self.parts;
        let doc = EnvelopeDoc {
            schema: ENVELOPE_SCHEMA.to_owned(),
            model_root: p.model_root.clone(),
            blocks: to_u64(p.values.block_count()),
            neurons_per_block: to_u64(p.values.neurons_per_block()),
            envelope: p
                .values
                .blocks()
                .iter()
                .map(|row| row.iter().map(|&v| F64Bits(v)).collect())
                .collect(),
            construction: p.construction.to_doc(),
            corpus: p.corpus.clone(),
            delta_frac: F64Bits(p.delta_frac),
            device: p.device.clone(),
            creation: p.creation.clone(),
        };
        let value = serde_json::to_value(&doc)
            .map_err(|_| Error::Internal("an envelope record failed to serialise"))?;
        Ok(selvedge_tensor::canonical_json(&value))
    }

    /// SHA-256 of the canonical text: the envelope's identity.
    ///
    /// # Errors
    ///
    /// As [`Envelope::to_canonical_json`].
    pub fn sha256(&self) -> Result<Sha256, Error> {
        Ok(Sha256::of(self.to_canonical_json()?.as_bytes()))
    }

    /// The denominators for scoring, with the record's `delta_frac`.
    ///
    /// # Errors
    ///
    /// As [`Values::denominators`].
    pub fn denominators(&self) -> Result<Denominators, Error> {
        self.parts.values.denominators(self.parts.delta_frac)
    }

    /// The parts of the record.
    #[must_use]
    pub fn parts(&self) -> &EnvelopeParts {
        &self.parts
    }

    /// The model's manifest root.
    #[must_use]
    pub fn model_root(&self) -> &Sha256 {
        &self.parts.model_root
    }

    /// The envelope values.
    #[must_use]
    pub fn values(&self) -> &Values {
        &self.parts.values
    }

    /// How the values were obtained.
    #[must_use]
    pub fn construction(&self) -> &Construction {
        &self.parts.construction
    }

    /// The calibration corpus.
    #[must_use]
    pub fn corpus(&self) -> &Corpus {
        &self.parts.corpus
    }

    /// The floor fraction.
    #[must_use]
    pub fn delta_frac(&self) -> f64 {
        self.parts.delta_frac
    }

    /// The device record.
    #[must_use]
    pub fn device(&self) -> &Device {
        &self.parts.device
    }

    /// The creation metadata.
    #[must_use]
    pub fn creation(&self) -> &Creation {
        &self.parts.creation
    }
}
