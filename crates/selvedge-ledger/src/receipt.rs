//! Paired-evaluation receipts: a panel of caller-scored cases, the
//! receipt that counts them, and the policy that judges a receipt.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::text::{CaseId, Digest};
use crate::{
    json_value, parse_capped, Error, MAX_CASES, MAX_PANEL_BYTES, MAX_RECEIPT_BYTES, PANEL_SCHEMA,
    RECEIPT_SCHEMA,
};

/// One case of a panel: whether each model got it right, as measured by
/// the caller.
///
/// The ledger does not run either model. These two booleans are whatever
/// the caller says they are.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// Unique, non-blank identifier within the panel.
    pub id: CaseId,
    /// Whether the base model's answer was judged correct.
    pub base: bool,
    /// Whether the candidate model's answer was judged correct.
    pub candidate: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PanelDoc {
    schema: String,
    cases: Vec<Case>,
}

/// A validated panel: at least one case, at most [`MAX_CASES`], with
/// unique ids, in the caller's order.
///
/// The panel document is `{"schema": "selvedge.panel/1", "cases": [...]}`.
/// Its digest is the SHA-256 of its canonical text, so reordering the cases
/// changes the digest.
///
/// ```
/// use selvedge_ledger::Panel;
///
/// let panel = Panel::from_json(r#"{"schema": "selvedge.panel/1", "cases": [
///     {"id": "q1", "base": true, "candidate": true},
///     {"id": "q2", "base": false, "candidate": true}
/// ]}"#)?;
/// assert_eq!(panel.cases().len(), 2);
/// assert_eq!(panel.sha256().as_str().len(), 64);
/// # Ok::<(), selvedge_ledger::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Panel {
    cases: Vec<Case>,
    sha256: Digest,
}

impl Panel {
    /// Validates `cases` and computes the panel digest.
    ///
    /// # Errors
    ///
    /// [`Error::Panel`] if there are no cases or two share an id;
    /// [`Error::Limit`] if there are more than [`MAX_CASES`].
    pub fn new(cases: Vec<Case>) -> Result<Self, Error> {
        if cases.is_empty() {
            return Err(Error::Panel("a panel needs at least one case".into()));
        }
        let count = crate::to_u64(cases.len());
        if count > MAX_CASES {
            return Err(Error::Limit {
                what: "panel cases",
                value: count,
                max: MAX_CASES,
            });
        }
        let mut seen = BTreeSet::new();
        for case in &cases {
            if !seen.insert(case.id.as_str()) {
                return Err(Error::Panel(format!("duplicate case id {}", case.id)));
            }
        }
        let doc = PanelDoc {
            schema: PANEL_SCHEMA.to_owned(),
            cases,
        };
        let text = selvedge_tensor::canonical_json(&json_value(&doc)?);
        let sha256 = Digest::of(text.as_bytes());
        Ok(Self {
            cases: doc.cases,
            sha256,
        })
    }

    /// Parses and validates a panel document.
    ///
    /// # Errors
    ///
    /// [`Error::Limit`] if the text is longer than [`MAX_PANEL_BYTES`];
    /// [`Error::Panel`] if it is not a valid `selvedge.panel/1` document
    /// (unknown or missing member, wrong type, wrong schema, invalid or
    /// duplicate id, no cases); [`Error::Limit`] for too many cases.
    pub fn from_json(text: &str) -> Result<Self, Error> {
        let doc: PanelDoc =
            parse_capped(text, MAX_PANEL_BYTES, "panel size").map_err(|e| match e {
                Error::Document(message) => Error::Panel(message),
                other => other,
            })?;
        if doc.schema != PANEL_SCHEMA {
            return Err(Error::Panel(format!(
                "schema {}, expected {PANEL_SCHEMA}",
                selvedge_tensor::escape_for_terminal(&doc.schema)
            )));
        }
        Self::new(doc.cases)
    }

    /// The cases, in the caller's order.
    #[must_use]
    pub fn cases(&self) -> &[Case] {
        &self.cases
    }

    /// SHA-256 of the panel's canonical text.
    #[must_use]
    pub fn sha256(&self) -> &Digest {
        &self.sha256
    }

    /// The panel as canonical JSON.
    ///
    /// # Errors
    ///
    /// [`Error::Internal`] only if serialisation fails, which is a bug.
    pub fn to_canonical_json(&self) -> Result<String, Error> {
        let doc = PanelDoc {
            schema: PANEL_SCHEMA.to_owned(),
            cases: self.cases.clone(),
        };
        Ok(selvedge_tensor::canonical_json(&json_value(&doc)?))
    }
}

/// Counts of a paired comparison, bound to both models and to the panel.
///
/// `both_correct + fixed + regressed + both_wrong == cases`. A receipt
/// shows what the caller reported for each case; it does not show that
/// anything was measured, nor how.
///
/// ```
/// use selvedge_ledger::{Digest, Panel, Policy, Receipt, Verdict};
///
/// let panel = Panel::from_json(r#"{"schema": "selvedge.panel/1", "cases": [
///     {"id": "q1", "base": true, "candidate": true},
///     {"id": "q2", "base": false, "candidate": true},
///     {"id": "q3", "base": true, "candidate": false}
/// ]}"#)?;
/// let base = Digest::of(b"base manifest");
/// let candidate = Digest::of(b"candidate manifest");
/// let receipt = Receipt::build(&base, &candidate, &panel);
/// assert_eq!((receipt.both_correct, receipt.fixed, receipt.regressed), (1, 1, 1));
/// assert_eq!(Policy::no_regression().judge(&receipt), Verdict::Fail);
/// assert_eq!(Policy::new(1, 1).judge(&receipt), Verdict::Pass);
/// assert_eq!(Receipt::from_json(&receipt.to_canonical_json()?)?, receipt);
/// # Ok::<(), selvedge_ledger::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Receipt {
    /// Always [`RECEIPT_SCHEMA`].
    pub schema: String,
    /// Manifest root of the base model file.
    pub base_root: Digest,
    /// Manifest root of the candidate model file.
    pub candidate_root: Digest,
    /// SHA-256 of the panel's canonical text.
    pub panel_sha256: Digest,
    /// Number of cases in the panel.
    pub cases: u64,
    /// Cases both models got right.
    pub both_correct: u64,
    /// Cases the base got wrong and the candidate right.
    pub fixed: u64,
    /// Cases the base got right and the candidate wrong.
    pub regressed: u64,
    /// Cases both models got wrong.
    pub both_wrong: u64,
}

impl Receipt {
    /// Counts `panel` into a receipt for the two roots.
    #[must_use]
    pub fn build(base_root: &Digest, candidate_root: &Digest, panel: &Panel) -> Self {
        let mut receipt = Self {
            schema: RECEIPT_SCHEMA.to_owned(),
            base_root: base_root.clone(),
            candidate_root: candidate_root.clone(),
            panel_sha256: panel.sha256().clone(),
            cases: crate::to_u64(panel.cases().len()),
            both_correct: 0,
            fixed: 0,
            regressed: 0,
            both_wrong: 0,
        };
        for case in panel.cases() {
            let slot = match (case.base, case.candidate) {
                (true, true) => &mut receipt.both_correct,
                (false, true) => &mut receipt.fixed,
                (true, false) => &mut receipt.regressed,
                (false, false) => &mut receipt.both_wrong,
            };
            *slot = slot.saturating_add(1);
        }
        receipt
    }

    /// Parses and validates a receipt document.
    ///
    /// # Errors
    ///
    /// [`Error::Limit`] if the text is longer than [`MAX_RECEIPT_BYTES`];
    /// [`Error::Receipt`] if it is not a valid `selvedge.receipt/1`
    /// document, including counts that do not sum to `cases`.
    pub fn from_json(text: &str) -> Result<Self, Error> {
        let receipt: Self =
            parse_capped(text, MAX_RECEIPT_BYTES, "receipt size").map_err(|e| match e {
                Error::Document(message) => Error::Receipt(message),
                other => other,
            })?;
        receipt.validate()?;
        Ok(receipt)
    }

    /// Checks the schema, the case limit and that the counts sum to `cases`.
    ///
    /// # Errors
    ///
    /// [`Error::Receipt`] describing the first problem.
    pub fn validate(&self) -> Result<(), Error> {
        if self.schema != RECEIPT_SCHEMA {
            return Err(Error::Receipt(format!(
                "schema {}, expected {RECEIPT_SCHEMA}",
                selvedge_tensor::escape_for_terminal(&self.schema)
            )));
        }
        if self.cases == 0 || self.cases > MAX_CASES {
            return Err(Error::Receipt(format!(
                "cases is {}, expected 1 to {MAX_CASES}",
                self.cases
            )));
        }
        let sum = [self.fixed, self.regressed, self.both_wrong]
            .into_iter()
            .try_fold(self.both_correct, u64::checked_add);
        if sum != Some(self.cases) {
            return Err(Error::Receipt(
                "both_correct + fixed + regressed + both_wrong does not equal cases".into(),
            ));
        }
        Ok(())
    }

    /// The receipt as canonical JSON.
    ///
    /// # Errors
    ///
    /// [`Error::Internal`] only if serialisation fails, which is a bug.
    pub fn to_canonical_json(&self) -> Result<String, Error> {
        Ok(selvedge_tensor::canonical_json(&json_value(self)?))
    }

    /// SHA-256 of [`Receipt::to_canonical_json`].
    ///
    /// # Errors
    ///
    /// As for [`Receipt::to_canonical_json`].
    pub fn sha256(&self) -> Result<Digest, Error> {
        Ok(Digest::of(self.to_canonical_json()?.as_bytes()))
    }
}

/// Whether a receipt meets a policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Verdict {
    /// Every bound of the policy holds.
    Pass,
    /// At least one bound fails.
    Fail,
}

impl Verdict {
    /// `true` for [`Verdict::Pass`].
    #[must_use]
    pub fn is_pass(self) -> bool {
        self == Self::Pass
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PolicyDoc {
    max_regressed: u64,
    min_fixed: u64,
    #[serde(deserialize_with = "crate::nullable")]
    max_fixed: Option<u64>,
}

/// Bounds a receipt must meet: at most `max_regressed` regressions, at
/// least `min_fixed` fixes and, when set, at most `max_fixed` fixes.
///
/// ```
/// use selvedge_ledger::Policy;
///
/// assert_eq!(Policy::no_regression(), Policy::new(0, 0));
/// assert_eq!(Policy::exact().max_fixed(), Some(0));
/// assert!(Policy::new(0, 3).with_max_fixed(2).is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "PolicyDoc", into = "PolicyDoc")]
pub struct Policy {
    max_regressed: u64,
    min_fixed: u64,
    max_fixed: Option<u64>,
}

impl Policy {
    /// At most `max_regressed` regressions and at least `min_fixed` fixes,
    /// with no upper bound on fixes.
    #[must_use]
    pub fn new(max_regressed: u64, min_fixed: u64) -> Self {
        Self {
            max_regressed,
            min_fixed,
            max_fixed: None,
        }
    }

    /// No case may regress; any number may be fixed.
    #[must_use]
    pub fn no_regression() -> Self {
        Self::new(0, 0)
    }

    /// No change in either direction: nothing regressed and nothing fixed.
    #[must_use]
    pub fn exact() -> Self {
        Self {
            max_regressed: 0,
            min_fixed: 0,
            max_fixed: Some(0),
        }
    }

    /// Adds an upper bound on fixes.
    ///
    /// # Errors
    ///
    /// [`Error::Policy`] if `max_fixed` is below `min_fixed`, a policy no
    /// receipt could pass.
    pub fn with_max_fixed(self, max_fixed: u64) -> Result<Self, Error> {
        if max_fixed < self.min_fixed {
            return Err(Error::Policy(format!(
                "max_fixed {max_fixed} is below min_fixed {}",
                self.min_fixed
            )));
        }
        Ok(Self {
            max_fixed: Some(max_fixed),
            ..self
        })
    }

    /// Most regressions allowed.
    #[must_use]
    pub fn max_regressed(&self) -> u64 {
        self.max_regressed
    }

    /// Fewest fixes required.
    #[must_use]
    pub fn min_fixed(&self) -> u64 {
        self.min_fixed
    }

    /// Most fixes allowed, if bounded.
    #[must_use]
    pub fn max_fixed(&self) -> Option<u64> {
        self.max_fixed
    }

    /// Judges `receipt` against this policy. Only the counts are read: the
    /// roots and panel digest play no part.
    #[must_use]
    pub fn judge(&self, receipt: &Receipt) -> Verdict {
        let fixed_ok = receipt.fixed >= self.min_fixed
            && self.max_fixed.is_none_or(|max| receipt.fixed <= max);
        if receipt.regressed <= self.max_regressed && fixed_ok {
            Verdict::Pass
        } else {
            Verdict::Fail
        }
    }
}

impl TryFrom<PolicyDoc> for Policy {
    type Error = Error;
    fn try_from(doc: PolicyDoc) -> Result<Self, Error> {
        let policy = Self::new(doc.max_regressed, doc.min_fixed);
        match doc.max_fixed {
            Some(max) => policy.with_max_fixed(max),
            None => Ok(policy),
        }
    }
}

impl From<Policy> for PolicyDoc {
    fn from(policy: Policy) -> Self {
        Self {
            max_regressed: policy.max_regressed,
            min_fixed: policy.min_fixed,
            max_fixed: policy.max_fixed,
        }
    }
}

impl std::fmt::Display for Policy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "regressed <= {}, fixed >= {}",
            self.max_regressed, self.min_fixed
        )?;
        if let Some(max) = self.max_fixed {
            write!(f, ", fixed <= {max}")?;
        }
        Ok(())
    }
}
