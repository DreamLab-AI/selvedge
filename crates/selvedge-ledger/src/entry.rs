//! The entries of a ledger and what each one records.

use serde::{Deserialize, Serialize};

use crate::receipt::{Policy, Receipt, Verdict};
use crate::text::{Digest, EvidenceKind, Note, OperationId, Reviewer};
use crate::{json_value, Error};

/// One revision of a ledger.
///
/// Its digest, [`Entry::sha256`], is the SHA-256 of its canonical text
/// rendered on its own (depth 0), and the next entry records it as
/// `previous_sha256`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Entry {
    /// Position in the sequence: 0 for the `init` entry, then 1, 2, ...
    pub revision: u64,
    /// Digest of the previous entry; `None` only for revision 0.
    #[serde(deserialize_with = "crate::nullable")]
    pub previous_sha256: Option<Digest>,
    /// The operation id that wrote this entry; unique within the ledger.
    pub operation: OperationId,
    /// Who reviewed and recorded the change. A label, not an identity.
    pub reviewer: Reviewer,
    /// What happened.
    pub action: Action,
}

impl Entry {
    /// The manifest root that is head after this entry.
    #[must_use]
    pub fn head_root(&self) -> &Digest {
        match &self.action {
            Action::Init { root } => root,
            Action::Promote(promoted) => &promoted.candidate_root,
            Action::Rollback { target_root, .. } => target_root,
        }
    }

    /// The root that was head before this entry; `None` for `init`.
    #[must_use]
    pub fn base_root(&self) -> Option<&Digest> {
        match &self.action {
            Action::Init { .. } => None,
            Action::Promote(promoted) => Some(&promoted.base_root),
            Action::Rollback { base_root, .. } => Some(base_root),
        }
    }

    /// The entry's canonical text, rendered on its own.
    ///
    /// # Errors
    ///
    /// [`Error::Internal`] only if serialisation fails, which is a bug.
    pub fn to_canonical_json(&self) -> Result<String, Error> {
        Ok(selvedge_tensor::canonical_json(&json_value(self)?))
    }

    /// SHA-256 of [`Entry::to_canonical_json`].
    ///
    /// # Errors
    ///
    /// As for [`Entry::to_canonical_json`].
    pub fn sha256(&self) -> Result<Digest, Error> {
        Ok(Digest::of(self.to_canonical_json()?.as_bytes()))
    }
}

/// What an entry did to the head.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum Action {
    /// The first entry: names the first head.
    Init {
        /// Manifest root of the first head.
        root: Digest,
    },
    /// The head moved from `base_root` to `candidate_root` after review.
    Promote(Box<Promoted>),
    /// The head returned to the root of an earlier revision.
    Rollback {
        /// Root that was head before the rollback.
        base_root: Digest,
        /// The earlier revision whose head is restored.
        target_revision: u64,
        /// That revision's head root, which is head after this entry.
        target_root: Digest,
    },
}

impl Action {
    /// The lowercase label written as `kind`: `init`, `promote` or `rollback`.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Init { .. } => "init",
            Self::Promote(_) => "promote",
            Self::Rollback { .. } => "rollback",
        }
    }
}

/// The record of a promote.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Promoted {
    /// Root that was head before the promote.
    pub base_root: Digest,
    /// Root that is head after it; equal to the root the reviewer approved.
    pub candidate_root: Digest,
    /// Digest of the patch document, if the change had one.
    #[serde(deserialize_with = "crate::nullable")]
    pub patch_sha256: Option<Digest>,
    /// Evidence the reviewer relied on, in the caller's order.
    pub evidence: Vec<Evidence>,
    /// A paired-evaluation receipt and how it was judged, if attached.
    #[serde(deserialize_with = "crate::nullable")]
    pub receipt: Option<ReceiptCheck>,
}

/// One piece of evidence: a label, a digest and an optional note.
///
/// The ledger records the digest; it neither stores nor checks the
/// evidence itself.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Evidence {
    /// What the evidence is, such as `manifest-diff` or `eval-log`.
    pub kind: EvidenceKind,
    /// SHA-256 of the evidence document.
    pub sha256: Digest,
    /// A short note.
    #[serde(deserialize_with = "crate::nullable")]
    pub note: Option<Note>,
}

impl Evidence {
    /// An evidence item without a note.
    #[must_use]
    pub fn new(kind: EvidenceKind, sha256: Digest) -> Self {
        Self {
            kind,
            sha256,
            note: None,
        }
    }

    /// The same item with a note.
    #[must_use]
    pub fn with_note(self, note: Note) -> Self {
        Self {
            note: Some(note),
            ..self
        }
    }
}

/// Whether a promote had to pass its receipt's policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gate {
    /// The verdict is recorded; a failing receipt does not stop the promote.
    Record,
    /// The promote is refused unless a receipt is attached and passes.
    Require,
}

/// A receipt attached to a promote, the policy it was judged against, the
/// verdict, and whether passing was required.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct ReceiptCheck {
    /// The receipt, whose roots equal the promote's.
    pub receipt: Receipt,
    /// The policy stated by the caller.
    pub policy: Policy,
    /// `policy.judge(&receipt)` was [`Verdict::Pass`].
    pub passed: bool,
    /// Whether the promote required a pass.
    pub gate: Gate,
}

impl ReceiptCheck {
    /// The verdict as an enum.
    #[must_use]
    pub fn verdict(&self) -> Verdict {
        if self.passed {
            Verdict::Pass
        } else {
            Verdict::Fail
        }
    }
}
