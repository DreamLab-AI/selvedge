//! The in-memory ledger: validation, queries and the three write rules.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::entry::{Action, Entry, Evidence, Gate, Promoted, ReceiptCheck};
use crate::receipt::{Policy, Receipt, Verdict};
use crate::text::{Digest, OperationId, Reviewer};
use crate::{
    json_value, parse_capped, Error, LEDGER_SCHEMA, MAX_ENTRIES, MAX_EVIDENCE, MAX_LEDGER_BYTES,
};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LedgerDoc {
    schema: String,
    entries: Vec<Entry>,
}

/// The common part of every write after `init`: the operation id, the
/// reviewer, and the revision the caller believes is current.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Operation {
    /// Unique id; replaying the identical operation changes nothing.
    pub id: OperationId,
    /// Who reviewed the change.
    pub reviewer: Reviewer,
    /// The head revision the change was prepared against.
    pub expected_revision: u64,
}

impl Operation {
    /// Groups the three values.
    #[must_use]
    pub fn new(id: OperationId, reviewer: Reviewer, expected_revision: u64) -> Self {
        Self {
            id,
            reviewer,
            expected_revision,
        }
    }
}

/// A proposed promote.
///
/// `candidate_root` is the root the caller computed from the actual
/// candidate file (see [`crate::file_root`]); `approved_root` is the root
/// the reviewer approved. The promote is refused unless they are equal.
///
/// ```
/// use selvedge_ledger::{Digest, EvidenceKind, Evidence, Policy, Promotion};
///
/// let base = Digest::of(b"base");
/// let candidate = Digest::of(b"candidate");
/// let promotion = Promotion::new(base, candidate.clone(), candidate)
///     .with_patch(Digest::of(b"patch document"))
///     .with_evidence(Evidence::new(EvidenceKind::new("manifest-diff")?, Digest::of(b"diff")));
/// assert_eq!(promotion.evidence.len(), 1);
/// # Ok::<(), selvedge_ledger::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Promotion {
    /// The root the candidate was derived from; must be the current head.
    pub base_root: Digest,
    /// The root computed from the actual candidate file.
    pub candidate_root: Digest,
    /// The root the reviewer approved.
    pub approved_root: Digest,
    /// Digest of the patch document, if there is one.
    pub patch_sha256: Option<Digest>,
    /// Evidence items, at most [`MAX_EVIDENCE`].
    pub evidence: Vec<Evidence>,
    /// A receipt and the policy to judge it by.
    pub receipt: Option<(Receipt, Policy)>,
    /// Whether the receipt must pass.
    pub gate: Gate,
}

impl Promotion {
    /// A promote with no patch digest, no evidence and no receipt.
    #[must_use]
    pub fn new(base_root: Digest, candidate_root: Digest, approved_root: Digest) -> Self {
        Self {
            base_root,
            candidate_root,
            approved_root,
            patch_sha256: None,
            evidence: Vec::new(),
            receipt: None,
            gate: Gate::Record,
        }
    }

    /// Sets the patch document digest.
    #[must_use]
    pub fn with_patch(self, patch_sha256: Digest) -> Self {
        Self {
            patch_sha256: Some(patch_sha256),
            ..self
        }
    }

    /// Appends an evidence item.
    #[must_use]
    pub fn with_evidence(mut self, evidence: Evidence) -> Self {
        self.evidence.push(evidence);
        self
    }

    /// Attaches a receipt and the policy it is judged by. With
    /// [`Gate::Record`] (the default) the verdict is only recorded.
    #[must_use]
    pub fn with_receipt(self, receipt: Receipt, policy: Policy) -> Self {
        Self {
            receipt: Some((receipt, policy)),
            ..self
        }
    }

    /// Requires an attached receipt that passes its policy
    /// ([`Gate::Require`]).
    #[must_use]
    pub fn require_passing_receipt(self) -> Self {
        Self {
            gate: Gate::Require,
            ..self
        }
    }
}

/// A proposed rollback to the head of an earlier revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Rollback {
    /// The earlier revision whose head root becomes head again.
    pub target_revision: u64,
}

impl Rollback {
    /// A rollback to `target_revision`.
    #[must_use]
    pub fn new(target_revision: u64) -> Self {
        Self { target_revision }
    }
}

/// Whether a write appended an entry or replayed an earlier one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Status {
    /// A new entry was appended.
    Appended,
    /// The identical operation was already recorded; nothing changed.
    Replayed,
}

/// The entry a write produced or found.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Outcome {
    /// The new entry, or the original entry of a replayed operation.
    pub entry: Entry,
    /// Which of the two happened.
    pub status: Status,
}

/// The result of a successful [`Ledger::verify`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Verification {
    /// Number of entries.
    pub entries: u64,
    /// Revision of the last entry.
    pub head_revision: u64,
    /// Root that is head now.
    pub head_root: Digest,
    /// Digest of the last entry. Keep it outside the ledger file: it is
    /// what later rewriting of history is measured against.
    pub head_sha256: Digest,
}

/// A validated revision history.
///
/// Every `Ledger` value has passed [`Ledger::verify`]'s checks: it starts
/// with an `init` entry, revisions run 0, 1, 2, ..., each entry carries the
/// digest of the previous one, each entry's base root is the previous head,
/// rollbacks name an earlier revision and its root, and operation ids are
/// unique.
///
/// ```
/// use selvedge_ledger::{Digest, Ledger, Operation, OperationId, Promotion, Reviewer, Status};
///
/// let reviewer = Reviewer::new("reviewer")?;
/// let v0 = Digest::of(b"first manifest");
/// let v1 = Digest::of(b"second manifest");
/// let mut ledger = Ledger::init(OperationId::new("op-0")?, reviewer.clone(), v0.clone())?;
///
/// let op = Operation::new(OperationId::new("op-1")?, reviewer, 0);
/// let promotion = Promotion::new(v0.clone(), v1.clone(), v1.clone());
/// assert_eq!(ledger.promote(&op, &promotion)?.status, Status::Appended);
/// // Replaying the identical operation returns the original entry.
/// assert_eq!(ledger.promote(&op, &promotion)?.status, Status::Replayed);
/// assert_eq!(ledger.head().head_root(), &v1);
/// assert_eq!(ledger.revisions_with_head(&v0).collect::<Vec<_>>(), vec![0]);
/// let parsed = Ledger::from_json(&ledger.to_canonical_json()?)?;
/// assert_eq!(parsed.verify()?.head_sha256, ledger.head_sha256().clone());
/// # Ok::<(), selvedge_ledger::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ledger {
    entries: Vec<Entry>,
    digests: Vec<Digest>,
}

fn chain<T>(revision: u64, problem: impl Into<String>) -> Result<T, Error> {
    Err(Error::Chain {
        revision,
        problem: problem.into(),
    })
}

/// Checks a whole entry sequence and returns each entry's digest.
fn check_entries(entries: &[Entry]) -> Result<Vec<Digest>, Error> {
    let count = crate::to_u64(entries.len());
    if count > MAX_ENTRIES {
        return Err(Error::Limit {
            what: "ledger entries",
            value: count,
            max: MAX_ENTRIES,
        });
    }
    let mut digests: Vec<Digest> = Vec::with_capacity(entries.len());
    let mut operations = BTreeSet::new();
    let mut expected_revision = 0u64;
    for entry in entries {
        let revision = entry.revision;
        if revision != expected_revision {
            return chain(
                revision,
                format!("entry is at position {expected_revision} but says revision {revision}"),
            );
        }
        if !operations.insert(entry.operation.as_str()) {
            return chain(
                revision,
                format!("operation id {} is used twice", entry.operation),
            );
        }
        match (digests.last(), &entry.previous_sha256) {
            (None, None) => {}
            (None, Some(_)) => return chain(revision, "the first entry has a previous_sha256"),
            (Some(_), None) => return chain(revision, "previous_sha256 is missing"),
            (Some(prev), Some(stated)) if prev != stated => {
                return chain(
                    revision,
                    format!(
                        "previous_sha256 {stated} does not match the previous entry's digest {prev}"
                    ),
                )
            }
            (Some(_), Some(_)) => {}
        }
        let previous = revision
            .checked_sub(1)
            .and_then(|r| entries.get(usize::try_from(r).ok()?));
        check_action(entry, previous, entries)?;
        digests.push(entry.sha256()?);
        expected_revision = expected_revision
            .checked_add(1)
            .ok_or(Error::Internal("revision counter overflowed"))?;
    }
    if digests.is_empty() {
        return Err(Error::Document(
            "a ledger has at least its init entry".into(),
        ));
    }
    Ok(digests)
}

/// Checks one entry's action against the entry before it.
fn check_action(entry: &Entry, previous: Option<&Entry>, entries: &[Entry]) -> Result<(), Error> {
    let revision = entry.revision;
    let Some(previous) = previous else {
        return match entry.action {
            Action::Init { .. } => Ok(()),
            _ => chain(revision, "the first entry is not init"),
        };
    };
    let head = previous.head_root();
    match &entry.action {
        Action::Init { .. } => chain(revision, "init appears after the first entry"),
        Action::Promote(promoted) => {
            if &promoted.base_root != head {
                return chain(revision, "base_root is not the previous head");
            }
            if promoted.candidate_root == promoted.base_root {
                return chain(revision, "candidate_root equals base_root");
            }
            check_evidence_count(revision, &promoted.evidence)?;
            if let Some(check) = &promoted.receipt {
                check_receipt(revision, promoted, check)?;
            }
            Ok(())
        }
        Action::Rollback {
            base_root,
            target_revision,
            target_root,
        } => {
            if base_root != head {
                return chain(revision, "base_root is not the previous head");
            }
            if *target_revision >= revision {
                return chain(revision, "rollback target is not an earlier revision");
            }
            let target = usize::try_from(*target_revision)
                .ok()
                .and_then(|i| entries.get(i));
            match target {
                Some(target) if target.head_root() == target_root => {}
                _ => return chain(revision, "target_root is not the target revision's head"),
            }
            if target_root == base_root {
                return chain(revision, "rollback does not change the head");
            }
            Ok(())
        }
    }
}

fn check_evidence_count(revision: u64, evidence: &[Evidence]) -> Result<(), Error> {
    let count = crate::to_u64(evidence.len());
    if count > MAX_EVIDENCE {
        return chain(
            revision,
            format!("{count} evidence items, above the limit of {MAX_EVIDENCE}"),
        );
    }
    Ok(())
}

fn check_receipt(revision: u64, promoted: &Promoted, check: &ReceiptCheck) -> Result<(), Error> {
    check
        .receipt
        .validate()
        .or_else(|e| chain(revision, e.to_string()))?;
    if check.receipt.base_root != promoted.base_root
        || check.receipt.candidate_root != promoted.candidate_root
    {
        return chain(revision, "the receipt's roots are not the promote's roots");
    }
    if check.policy.judge(&check.receipt).is_pass() != check.passed {
        return chain(revision, "passed does not match the policy's verdict");
    }
    if check.gate == Gate::Require && !check.passed {
        return chain(revision, "a required receipt is recorded as failing");
    }
    Ok(())
}

impl Ledger {
    /// A new ledger whose only entry is `init`, naming `root` as head.
    ///
    /// # Errors
    ///
    /// [`Error::Internal`] only if serialisation fails, which is a bug.
    pub fn init(operation: OperationId, reviewer: Reviewer, root: Digest) -> Result<Self, Error> {
        let entry = Entry {
            revision: 0,
            previous_sha256: None,
            operation,
            reviewer,
            action: Action::Init { root },
        };
        let digest = entry.sha256()?;
        Ok(Self {
            entries: vec![entry],
            digests: vec![digest],
        })
    }

    /// Parses a `selvedge.ledger/1` document and checks the whole chain.
    ///
    /// The text need not be canonical; [`crate::LedgerFile::verify`]
    /// reports whether it is.
    ///
    /// # Errors
    ///
    /// [`Error::Limit`] if the text exceeds [`MAX_LEDGER_BYTES`] or holds
    /// more than [`MAX_ENTRIES`] entries; [`Error::Document`] if it is not
    /// a valid document (unknown or missing member, repeated member, wrong
    /// type, invalid text or digest, wrong schema); [`Error::Chain`] if the
    /// entries do not form a valid chain.
    pub fn from_json(text: &str) -> Result<Self, Error> {
        let doc: LedgerDoc = parse_capped(text, MAX_LEDGER_BYTES, "ledger size")?;
        if doc.schema != LEDGER_SCHEMA {
            return Err(Error::Document(format!(
                "schema {}, expected {LEDGER_SCHEMA}",
                selvedge_tensor::escape_for_terminal(&doc.schema)
            )));
        }
        let digests = check_entries(&doc.entries)?;
        Ok(Self {
            entries: doc.entries,
            digests,
        })
    }

    /// The ledger as canonical JSON.
    ///
    /// # Errors
    ///
    /// [`Error::Limit`] if the text would exceed [`MAX_LEDGER_BYTES`].
    pub fn to_canonical_json(&self) -> Result<String, Error> {
        let doc = LedgerDoc {
            schema: LEDGER_SCHEMA.to_owned(),
            entries: self.entries.clone(),
        };
        let text = selvedge_tensor::canonical_json(&json_value(&doc)?);
        let len = crate::to_u64(text.len());
        if len > MAX_LEDGER_BYTES {
            return Err(Error::Limit {
                what: "ledger size",
                value: len,
                max: MAX_LEDGER_BYTES,
            });
        }
        Ok(text)
    }

    /// Re-checks the whole chain and summarises it.
    ///
    /// # Errors
    ///
    /// [`Error::Chain`] describing the first broken rule. A `Ledger` built
    /// by this crate always passes; the check is repeated so that the
    /// answer does not depend on how the value was obtained.
    pub fn verify(&self) -> Result<Verification, Error> {
        let digests = check_entries(&self.entries)?;
        if digests != self.digests {
            return Err(Error::Internal("cached entry digests are stale"));
        }
        Ok(Verification {
            entries: crate::to_u64(self.entries.len()),
            head_revision: self.head().revision,
            head_root: self.head().head_root().clone(),
            head_sha256: self.head_sha256().clone(),
        })
    }

    /// Checks a digest retained from an earlier reading: entry `revision`
    /// must still exist and still have digest `sha256`.
    ///
    /// Because each entry carries its predecessor's digest, a match means
    /// entries 0 to `revision` are unchanged since the digest was taken.
    ///
    /// # Errors
    ///
    /// [`Error::NoSuchRevision`] if the ledger no longer reaches
    /// `revision`; [`Error::AnchorMismatch`] if the digest differs.
    pub fn check_anchor(&self, revision: u64, sha256: &Digest) -> Result<(), Error> {
        let found = self.entry_sha256(revision).ok_or(Error::NoSuchRevision {
            revision,
            head: self.head().revision,
        })?;
        if found != sha256 {
            return Err(Error::AnchorMismatch {
                revision,
                expected: sha256.clone(),
                found: found.clone(),
            });
        }
        Ok(())
    }

    /// The last entry.
    #[must_use]
    #[expect(
        clippy::expect_used,
        reason = "every constructor gives a ledger its init entry and entries are never removed"
    )]
    pub fn head(&self) -> &Entry {
        self.entries
            .last()
            .expect("a ledger always holds its init entry")
    }

    /// Digest of the last entry.
    #[must_use]
    #[expect(
        clippy::expect_used,
        reason = "digests are kept one per entry and a ledger always holds its init entry"
    )]
    pub fn head_sha256(&self) -> &Digest {
        self.digests
            .last()
            .expect("a ledger always holds its init entry's digest")
    }

    /// Entry `revision`, if the ledger reaches it.
    #[must_use]
    pub fn entry(&self, revision: u64) -> Option<&Entry> {
        self.entries.get(usize::try_from(revision).ok()?)
    }

    /// Digest of entry `revision`, if the ledger reaches it.
    #[must_use]
    pub fn entry_sha256(&self, revision: u64) -> Option<&Digest> {
        self.digests.get(usize::try_from(revision).ok()?)
    }

    /// Every entry, oldest first.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The revisions after which `root` was head, in ascending order.
    pub fn revisions_with_head<'ledger>(
        &'ledger self,
        root: &'ledger Digest,
    ) -> impl Iterator<Item = u64> + 'ledger {
        self.entries
            .iter()
            .filter(move |e| e.head_root() == root)
            .map(|e| e.revision)
    }

    fn next_revision(&self) -> Result<u64, Error> {
        self.head()
            .revision
            .checked_add(1)
            .ok_or(Error::Internal("revision counter overflowed"))
    }

    /// Finds an earlier entry with this operation id and decides between
    /// replay and conflict by comparing it with the entry the same inputs
    /// would have produced.
    fn replay(
        &self,
        operation: &Operation,
        build: impl FnOnce(u64, Digest) -> Result<Entry, Error>,
    ) -> Result<Option<Outcome>, Error> {
        let Some(original) = self.entries.iter().find(|e| e.operation == operation.id) else {
            return Ok(None);
        };
        let conflict = || Error::OperationConflict {
            operation: operation.id.clone(),
            revision: original.revision,
        };
        let revision = operation
            .expected_revision
            .checked_add(1)
            .ok_or_else(conflict)?;
        let previous = self
            .entry_sha256(operation.expected_revision)
            .ok_or_else(conflict)?
            .clone();
        let would_be = build(revision, previous)?;
        if &would_be == original {
            Ok(Some(Outcome {
                entry: original.clone(),
                status: Status::Replayed,
            }))
        } else {
            Err(conflict())
        }
    }

    fn check_current(&self, operation: &Operation) -> Result<(), Error> {
        let current = self.head().revision;
        if operation.expected_revision != current {
            return Err(Error::Stale {
                expected: operation.expected_revision,
                current,
            });
        }
        Ok(())
    }

    fn append(&mut self, entry: Entry) -> Result<Outcome, Error> {
        let count = crate::to_u64(self.entries.len()).saturating_add(1);
        if count > MAX_ENTRIES {
            return Err(Error::Limit {
                what: "ledger entries",
                value: count,
                max: MAX_ENTRIES,
            });
        }
        let digest = entry.sha256()?;
        self.entries.push(entry.clone());
        self.digests.push(digest);
        if let Err(e) = self.to_canonical_json() {
            self.entries.pop();
            self.digests.pop();
            return Err(e);
        }
        Ok(Outcome {
            entry,
            status: Status::Appended,
        })
    }

    /// Records a promote, applying the three rules.
    ///
    /// In order: an earlier entry with the same operation id is returned
    /// unchanged if the inputs are identical, and is an error otherwise;
    /// `expected_revision` must be the head revision; `base_root` must be
    /// the head root; the candidate must differ from the base; the approved
    /// root must equal the candidate root; and an attached receipt must
    /// name the same two roots. With [`Gate::Require`] a missing or failing
    /// receipt is refused.
    ///
    /// # Errors
    ///
    /// [`Error::OperationConflict`], [`Error::Stale`],
    /// [`Error::BaseMismatch`], [`Error::Unchanged`],
    /// [`Error::ApprovalMismatch`], [`Error::Limit`] (too many evidence
    /// items or entries, or the document would be too large),
    /// [`Error::Receipt`], [`Error::ReceiptMismatch`],
    /// [`Error::ReceiptMissing`] or [`Error::ReceiptFailed`]. Nothing is
    /// changed on error.
    pub fn promote(
        &mut self,
        operation: &Operation,
        promotion: &Promotion,
    ) -> Result<Outcome, Error> {
        let build = |revision, previous| {
            Ok(Entry {
                revision,
                previous_sha256: Some(previous),
                operation: operation.id.clone(),
                reviewer: operation.reviewer.clone(),
                action: Action::Promote(Box::new(promoted_record(promotion))),
            })
        };
        if promotion.approved_root == promotion.candidate_root {
            if let Some(outcome) = self.replay(operation, build)? {
                return Ok(outcome);
            }
        } else if let Some(original) = self.entries.iter().find(|e| e.operation == operation.id) {
            return Err(Error::OperationConflict {
                operation: operation.id.clone(),
                revision: original.revision,
            });
        }
        self.check_current(operation)?;
        let head = self.head().head_root();
        if &promotion.base_root != head {
            return Err(Error::BaseMismatch {
                head: head.clone(),
                base: promotion.base_root.clone(),
            });
        }
        if promotion.candidate_root == promotion.base_root {
            return Err(Error::Unchanged {
                root: promotion.base_root.clone(),
            });
        }
        if promotion.approved_root != promotion.candidate_root {
            return Err(Error::ApprovalMismatch {
                approved: promotion.approved_root.clone(),
                computed: promotion.candidate_root.clone(),
            });
        }
        let count = crate::to_u64(promotion.evidence.len());
        if count > MAX_EVIDENCE {
            return Err(Error::Limit {
                what: "evidence items",
                value: count,
                max: MAX_EVIDENCE,
            });
        }
        match &promotion.receipt {
            Some((receipt, policy)) => {
                receipt.validate()?;
                if receipt.base_root != promotion.base_root
                    || receipt.candidate_root != promotion.candidate_root
                {
                    return Err(Error::ReceiptMismatch);
                }
                if promotion.gate == Gate::Require && policy.judge(receipt) == Verdict::Fail {
                    return Err(Error::ReceiptFailed {
                        policy: *policy,
                        fixed: receipt.fixed,
                        regressed: receipt.regressed,
                    });
                }
            }
            None if promotion.gate == Gate::Require => return Err(Error::ReceiptMissing),
            None => {}
        }
        let revision = self.next_revision()?;
        let previous = self.head_sha256().clone();
        self.append(build(revision, previous)?)
    }

    /// Records a rollback to the head of an earlier revision.
    ///
    /// The rules are the same as for [`Ledger::promote`] where they apply:
    /// an identical replay returns the original entry, a reused id with
    /// other inputs is an error, and a stale expected revision is refused.
    /// The target must be an earlier revision whose head differs from the
    /// current head.
    ///
    /// # Errors
    ///
    /// [`Error::OperationConflict`], [`Error::Stale`],
    /// [`Error::NoSuchRevision`] (the target is not earlier than the
    /// head), [`Error::Unchanged`] or [`Error::Limit`]. Nothing is changed
    /// on error.
    pub fn rollback(
        &mut self,
        operation: &Operation,
        rollback: &Rollback,
    ) -> Result<Outcome, Error> {
        let build = |revision: u64, previous: Digest| -> Result<Entry, Error> {
            // The replayed entry's base is the head after the expected
            // revision, and its target root is the target's head then.
            let base = self
                .entry(revision.saturating_sub(1))
                .map(|e| e.head_root().clone());
            let target = self
                .entry(rollback.target_revision)
                .map(|e| e.head_root().clone());
            match (base, target) {
                (Some(base_root), Some(target_root)) => Ok(Entry {
                    revision,
                    previous_sha256: Some(previous),
                    operation: operation.id.clone(),
                    reviewer: operation.reviewer.clone(),
                    action: Action::Rollback {
                        base_root,
                        target_revision: rollback.target_revision,
                        target_root,
                    },
                }),
                _ => Err(Error::OperationConflict {
                    operation: operation.id.clone(),
                    revision,
                }),
            }
        };
        if let Some(outcome) = self.replay(operation, build)? {
            return Ok(outcome);
        }
        self.check_current(operation)?;
        let head_revision = self.head().revision;
        let target = match self.entry(rollback.target_revision) {
            Some(target) if rollback.target_revision < head_revision => target,
            _ => {
                return Err(Error::NoSuchRevision {
                    revision: rollback.target_revision,
                    head: head_revision,
                })
            }
        };
        let base_root = self.head().head_root().clone();
        let target_root = target.head_root().clone();
        if target_root == base_root {
            return Err(Error::Unchanged { root: base_root });
        }
        let entry = Entry {
            revision: self.next_revision()?,
            previous_sha256: Some(self.head_sha256().clone()),
            operation: operation.id.clone(),
            reviewer: operation.reviewer.clone(),
            action: Action::Rollback {
                base_root,
                target_revision: rollback.target_revision,
                target_root,
            },
        };
        self.append(entry)
    }
}

fn promoted_record(promotion: &Promotion) -> Promoted {
    Promoted {
        base_root: promotion.base_root.clone(),
        candidate_root: promotion.candidate_root.clone(),
        patch_sha256: promotion.patch_sha256.clone(),
        evidence: promotion.evidence.clone(),
        receipt: promotion
            .receipt
            .as_ref()
            .map(|(receipt, policy)| ReceiptCheck {
                receipt: receipt.clone(),
                policy: *policy,
                passed: policy.judge(receipt).is_pass(),
                gate: promotion.gate,
            }),
    }
}
