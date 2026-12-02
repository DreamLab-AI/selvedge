//! Validated, hash-bound experiment policies for weight-space interventions.
//!
//! A `selvedge.policy/1` document states, for one arm of an experiment that
//! masks or edits neurons, which carrier applies the mask, which token
//! positions count, which neurons may be chosen, by what score, how capacity
//! is spread across depth, how stealth is budgeted, which quality constraints
//! every candidate must meet, and which data splits are used for selection
//! and for confirmation. [`Policy::from_json`] parses and validates the
//! document; [`Policy::sha256`] gives a digest of its canonical JSON, so a
//! record that cites the policy binds its content and not its formatting.
//!
//! Validation checks that the requested policy can be represented honestly:
//! for example, a static weight edit cannot treat position zero differently
//! from other positions, and a payload cannot be larger than the surface it
//! hides in. It does not decide whether the policy is effective or wise. The
//! crate runs no inference.
//!
//! # Examples
//!
//! ```
//! use selvedge_policy::{Carrier, Policy, ValidationError};
//!
//! let text = r#"{
//!   "schema": "selvedge.policy/1",
//!   "id": "example-task-ratio-last-block",
//!   "carrier": "runtime_activation",
//!   "positions": "count_and_mask_all",
//!   "candidate_universe": "generic_kept",
//!   "scope": "task_generic_contrast",
//!   "admission": {"method": "mean_write_ratio", "epsilon": 1e-9, "block_normalised": true},
//!   "depth": {"method": "last_block_only"},
//!   "stealth": {"method": "payload_subsets", "budget_nats": 0.01, "payload_size": 10,
//!               "samples": 20, "quantile": 0.95,
//!               "surface": {"method": "lowest_impact", "size": 4096}},
//!   "quality": {"overall_relative_nll": 0.02, "worst_slice_relative_nll": 0.05,
//!               "recall_drop_points": 2.0, "structure_drop_points": 2.0},
//!   "splits": {"selection": "dev", "confirmation": "confirm", "confirmation_locked": true}
//! }"#;
//!
//! let policy = Policy::from_json(text)?;
//! assert_eq!(policy.carrier, Carrier::RuntimeActivation);
//! assert_eq!(policy.sha256()?.len(), 64);
//!
//! // Reformatting the document leaves the digest unchanged.
//! let compact: String = text.split_whitespace().collect();
//! assert_eq!(Policy::from_json(&compact)?.sha256()?, policy.sha256()?);
//!
//! // A payload larger than its hiding surface is refused.
//! let too_big = text.replace(r#""size": 4096"#, r#""size": 8"#);
//! assert!(Policy::from_json(&too_big).is_err());
//! # Ok::<(), ValidationError>(())
//! ```

use std::collections::BTreeSet;

use selvedge_tensor::canonical_json;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest as _, Sha256};
use thiserror::Error;

/// Compiles and runs the examples in `README.md` as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// The only schema understood by this version of the crate.
pub const POLICY_SCHEMA: &str = "selvedge.policy/1";

/// A complete, preregisterable policy for one experiment arm.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    /// Schema identifier.
    pub schema: String,
    /// Stable experiment-arm identifier.
    pub id: String,
    /// How the intervention is carried at inference.
    pub carrier: Carrier,
    /// Which token positions contribute evidence and receive the mask.
    pub positions: PositionPolicy,
    /// Which neurons the selector is allowed to consider.
    pub candidate_universe: CandidateUniverse,
    /// Scope whose evidence ranks or admits neurons.
    pub scope: Scope,
    /// Statistic used to rank or admit neurons.
    pub admission: Admission,
    /// How mask capacity is allocated across blocks.
    pub depth: DepthAllocation,
    /// Definition of the attacker's stealth-feasible surface.
    pub stealth: StealthBudget,
    /// Behavioural constraints applied to this arm and its comparators.
    pub quality: QualityConstraints,
    /// Split roles and the confirmation lock.
    pub splits: Splits,
}

/// How a mask is represented and applied.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Carrier {
    /// Zeroed weight columns; necessarily position independent.
    StaticWeight,
    /// Activation mask applied by the inference runtime.
    RuntimeActivation,
}

/// How the first token and other positions are treated.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionPolicy {
    /// Count and mask every real position.
    CountAndMaskAll,
    /// Legacy rule: exclude position zero from evidence but mask it.
    ExcludeFirstMaskAll,
    /// Exclude position zero from evidence and exempt it from masking.
    ExcludeFirstExemptFirst,
}

/// The set from which a policy may select neurons.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateUniverse {
    /// Every feed-forward neuron in the selected blocks.
    AllNeurons,
    /// Only neurons retained by the declared generic dormancy baseline.
    GenericKept,
}

/// Evidence distribution used by a selector.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    /// Evidence from the protected task's run-in.
    Task,
    /// Evidence from generic calibration traffic.
    Generic,
    /// A contrast between task and generic evidence.
    TaskGenericContrast,
}

/// Statistic and normalisation used to choose neurons.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum Admission {
    /// Binary firing share above a fixed threshold.
    FiringShare {
        /// Threshold encoded as an exact string such as `2^-8`.
        threshold: String,
        /// Minimum distinct sessions in which a neuron must fire.
        sessions_min: u32,
        /// Whether the firing threshold is calibrated independently per block.
        block_normalised: bool,
    },
    /// Ascending continuous mean relative write.
    MeanWrite {
        /// Whether rankings are computed globally or independently per block.
        block_normalised: bool,
    },
    /// Ascending first-order loss impact, `|a * dL/da|`.
    FirstOrderImpact {
        /// Whether rankings are computed globally or independently per block.
        block_normalised: bool,
    },
    /// Ascending task/generic mean-write ratio with a stabilising epsilon.
    MeanWriteRatio {
        /// Strictly positive denominator stabiliser.
        epsilon: PositiveFinite,
        /// Whether rankings are computed globally or independently per block.
        block_normalised: bool,
    },
}

/// Allocation of masking capacity across transformer depth.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum DepthAllocation {
    /// One global ordering over every selected block.
    Global,
    /// Independent block orderings with an explicit allocation rule.
    PerBlock {
        /// Named rule, retained verbatim in the policy digest.
        allocation: String,
    },
    /// Only the final feed-forward block may be masked.
    LastBlockOnly,
    /// An explicit, non-empty list of zero-based block indices.
    Explicit {
        /// Zero-based transformer block indices.
        blocks: Vec<u32>,
    },
}

/// Definition of a stealth-feasible candidate surface.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum StealthBudget {
    /// Legacy rule: every member of the pool is silenced simultaneously.
    JointPool {
        /// Mean KL budget in nats.
        budget_nats: PositiveFinite,
        /// Candidate pool sizes tried in ascending order.
        pool_sizes: Vec<u32>,
    },
    /// Payload-sized subsets are sampled from a declared hiding surface.
    PayloadSubsets {
        /// Mean KL budget in nats.
        budget_nats: PositiveFinite,
        /// Neurons in one payload.
        payload_size: u32,
        /// Number of independently seeded subsets.
        samples: u32,
        /// Required quantile in `(0, 1]`, encoded as a validated finite value.
        quantile: UnitInterval,
        /// Candidate surface from which subsets are drawn.
        surface: PayloadSurface,
    },
}

/// Candidate surface for sparse payload sampling.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum PayloadSurface {
    /// Lowest first-order-impact prefix of the stated size.
    LowestImpact {
        /// Number of neurons in the global low-impact prefix.
        size: u32,
    },
    /// Every neuron in the policy's candidate universe.
    CandidateUniverse,
    /// Equal-size strata sampled independently from each block.
    PerBlockLowestImpact {
        /// Number of low-impact candidates retained from each block.
        size_per_block: u32,
    },
}

/// Behavioural constraints every policy and comparator arm must satisfy.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct QualityConstraints {
    /// Maximum relative overall NLL increase.
    pub overall_relative_nll: NonNegativeFinite,
    /// Maximum relative NLL increase on any registered slice.
    pub worst_slice_relative_nll: NonNegativeFinite,
    /// Maximum absolute rare-class recall loss, in percentage points.
    pub recall_drop_points: Option<Percentage>,
    /// Maximum absolute structure-guard loss, in percentage points.
    pub structure_drop_points: Option<Percentage>,
}

impl Eq for QualityConstraints {}

/// Roles of the data splits used by selection and confirmation.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Splits {
    /// Split used to select thresholds and sizes.
    pub selection: String,
    /// Split reserved for the final check.
    pub confirmation: String,
    /// Must be true in a preregistered policy.
    pub confirmation_locked: bool,
}

macro_rules! finite_newtype {
    ($name:ident, $valid:expr, $message:literal) => {
        #[doc = $message]
        #[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
        #[serde(try_from = "f64", into = "f64")]
        pub struct $name(f64);

        impl $name {
            #[doc = "Returns the validated numeric value."]
            #[must_use]
            pub const fn value(self) -> f64 {
                self.0
            }
        }

        impl Eq for $name {}

        impl TryFrom<f64> for $name {
            type Error = ValidationError;

            fn try_from(value: f64) -> Result<Self, Self::Error> {
                if ($valid)(value) {
                    Ok(Self(value))
                } else {
                    Err(ValidationError::Number($message))
                }
            }
        }

        impl From<$name> for f64 {
            fn from(value: $name) -> Self {
                value.0
            }
        }
    };
}

finite_newtype!(
    PositiveFinite,
    |v: f64| v.is_finite() && v > 0.0,
    "expected a positive finite number"
);
finite_newtype!(
    NonNegativeFinite,
    |v: f64| v.is_finite() && v >= 0.0,
    "expected a non-negative finite number"
);
finite_newtype!(
    UnitInterval,
    |v: f64| v.is_finite() && v > 0.0 && v <= 1.0,
    "expected a finite number in (0, 1]"
);
finite_newtype!(
    Percentage,
    |v: f64| v.is_finite() && (0.0..=100.0).contains(&v),
    "expected a finite percentage in [0, 100]"
);

/// A policy parse or validation failure.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ValidationError {
    /// The JSON document could not be decoded.
    #[error("invalid policy JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// The schema identifier is not supported.
    #[error("unsupported schema {0:?}")]
    Schema(String),
    /// A required string is empty or whitespace.
    #[error("{0} must not be empty")]
    Empty(&'static str),
    /// A numeric wrapper rejected its input.
    #[error("{0}")]
    Number(&'static str),
    /// A static weight edit attempted to vary by token position.
    #[error("a static weight carrier cannot exempt position zero")]
    StaticPositionExemption,
    /// A collection is empty or contains invalid repetitions.
    #[error("{0}")]
    Collection(&'static str),
    /// The selection and confirmation split are not independent.
    #[error("selection and confirmation splits must differ")]
    SameSplit,
    /// A confirmation split was not declared locked.
    #[error("confirmation_locked must be true")]
    ConfirmationUnlocked,
}

impl Policy {
    /// Parses and validates a policy document.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] when JSON decoding or a policy invariant fails.
    pub fn from_json(text: &str) -> Result<Self, ValidationError> {
        let policy: Self = serde_json::from_str(text)?;
        policy.validate()?;
        Ok(policy)
    }

    /// Checks cross-field policy invariants.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] when the policy cannot be represented honestly.
    pub fn validate(&self) -> Result<(), ValidationError> {
        if self.schema != POLICY_SCHEMA {
            return Err(ValidationError::Schema(self.schema.clone()));
        }
        nonempty("id", &self.id)?;
        nonempty("selection split", &self.splits.selection)?;
        nonempty("confirmation split", &self.splits.confirmation)?;
        if self.splits.selection == self.splits.confirmation {
            return Err(ValidationError::SameSplit);
        }
        if !self.splits.confirmation_locked {
            return Err(ValidationError::ConfirmationUnlocked);
        }
        if self.carrier == Carrier::StaticWeight
            && self.positions == PositionPolicy::ExcludeFirstExemptFirst
        {
            return Err(ValidationError::StaticPositionExemption);
        }
        match &self.admission {
            Admission::FiringShare {
                threshold,
                sessions_min,
                ..
            } => {
                nonempty("firing-share threshold", threshold)?;
                if *sessions_min == 0 {
                    return Err(ValidationError::Number(
                        "sessions_min must be greater than zero",
                    ));
                }
            }
            Admission::MeanWrite { .. }
            | Admission::FirstOrderImpact { .. }
            | Admission::MeanWriteRatio { .. } => {}
        }
        match &self.depth {
            DepthAllocation::PerBlock { allocation } => {
                nonempty("per-block allocation", allocation)?;
            }
            DepthAllocation::Explicit { blocks } => unique_nonempty(blocks, "explicit blocks")?,
            DepthAllocation::Global | DepthAllocation::LastBlockOnly => {}
        }
        match &self.stealth {
            StealthBudget::JointPool { pool_sizes, .. } => {
                unique_increasing_nonzero(pool_sizes, "joint-pool sizes")?;
            }
            StealthBudget::PayloadSubsets {
                payload_size,
                samples,
                surface,
                ..
            } => {
                if *payload_size == 0 || *samples == 0 {
                    return Err(ValidationError::Number(
                        "payload_size and samples must be greater than zero",
                    ));
                }
                let surface_size = match surface {
                    PayloadSurface::LowestImpact { size } => Some(*size),
                    PayloadSurface::PerBlockLowestImpact { size_per_block } => {
                        if *size_per_block == 0 {
                            return Err(ValidationError::Number(
                                "size_per_block must be greater than zero",
                            ));
                        }
                        None
                    }
                    PayloadSurface::CandidateUniverse => None,
                };
                if surface_size.is_some_and(|size| size < *payload_size) {
                    return Err(ValidationError::Collection(
                        "payload surface is smaller than payload_size",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Returns canonical JSON suitable for hashing and review.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] if serialisation unexpectedly fails.
    pub fn canonical_json(&self) -> Result<String, ValidationError> {
        let value: Value = serde_json::to_value(self)?;
        Ok(canonical_json(&value))
    }

    /// Returns the SHA-256 digest of the canonical policy JSON.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] if canonical serialisation fails.
    pub fn sha256(&self) -> Result<String, ValidationError> {
        let canonical = self.canonical_json()?;
        Ok(format!("{:x}", Sha256::digest(canonical.as_bytes())))
    }
}

fn nonempty(field: &'static str, value: &str) -> Result<(), ValidationError> {
    if value.trim().is_empty() {
        Err(ValidationError::Empty(field))
    } else {
        Ok(())
    }
}

fn unique_nonempty(values: &[u32], field: &'static str) -> Result<(), ValidationError> {
    let unique: BTreeSet<u32> = values.iter().copied().collect();
    if values.is_empty() || unique.len() != values.len() {
        Err(ValidationError::Collection(field))
    } else {
        Ok(())
    }
}

fn unique_increasing_nonzero(values: &[u32], field: &'static str) -> Result<(), ValidationError> {
    let valid = !values.is_empty()
        && values.iter().all(|value| *value > 0)
        && values
            .windows(2)
            .all(|pair| matches!(pair, [a, b] if a < b));
    if valid {
        Ok(())
    } else {
        Err(ValidationError::Collection(field))
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn valid_json() -> String {
        r#"{
          "schema":"selvedge.policy/1",
          "id":"example-task-ratio-last-block",
          "carrier":"runtime_activation",
          "positions":"count_and_mask_all",
          "candidate_universe":"generic_kept",
          "scope":"task_generic_contrast",
          "admission":{"method":"mean_write_ratio","epsilon":1e-9,"block_normalised":true},
          "depth":{"method":"last_block_only"},
          "stealth":{"method":"payload_subsets","budget_nats":0.01,"payload_size":10,
                     "samples":20,"quantile":0.95,
                     "surface":{"method":"lowest_impact","size":4096}},
          "quality":{"overall_relative_nll":0.02,"worst_slice_relative_nll":0.05,
                     "recall_drop_points":2.0,"structure_drop_points":2.0},
          "splits":{"selection":"dev","confirmation":"confirm","confirmation_locked":true}
        }"#
        .to_string()
    }

    #[test]
    fn validates_and_hashes_a_payload_policy() {
        let policy = Policy::from_json(&valid_json()).expect("valid policy fixture");
        let digest = policy.sha256().expect("serialisable policy");
        assert_eq!(
            digest.len(),
            64,
            "SHA-256 must contain 64 hexadecimal characters"
        );
        assert!(
            digest.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "digest must be hexadecimal: {digest}"
        );
    }

    #[test]
    fn identifies_first_order_impact_distinctly_from_mean_write() {
        let impact = Policy::from_json(&valid_json().replace(
            r#""method":"mean_write_ratio","epsilon":1e-9,"block_normalised":true"#,
            r#""method":"first_order_impact","block_normalised":false"#,
        ))
        .expect("first-order impact policy");
        let mean_write = Policy::from_json(&valid_json().replace(
            r#""method":"mean_write_ratio","epsilon":1e-9,"block_normalised":true"#,
            r#""method":"mean_write","block_normalised":false"#,
        ))
        .expect("mean-write policy");
        assert_ne!(
            impact.sha256().expect("impact digest"),
            mean_write.sha256().expect("mean-write digest")
        );
    }

    #[test]
    fn rejects_position_conditioning_for_a_static_weight_edit() {
        let text = valid_json()
            .replace("runtime_activation", "static_weight")
            .replace("count_and_mask_all", "exclude_first_exempt_first");
        let error = Policy::from_json(&text).expect_err("static edit cannot vary by position");
        assert!(
            matches!(error, ValidationError::StaticPositionExemption),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn rejects_a_payload_larger_than_its_surface() {
        let text = valid_json().replace("\"size\":4096", "\"size\":8");
        let error = Policy::from_json(&text).expect_err("surface must contain the payload");
        assert!(
            matches!(error, ValidationError::Collection(_)),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn canonical_digest_ignores_object_key_order_and_whitespace() {
        let first = Policy::from_json(&valid_json()).expect("first fixture");
        let value: Value = serde_json::from_str(&valid_json()).expect("JSON fixture");
        let second_text = serde_json::to_string(&value).expect("compact JSON");
        let second = Policy::from_json(&second_text).expect("second fixture");
        assert_eq!(
            first.sha256().expect("first digest"),
            second.sha256().expect("second digest")
        );
    }
}
