//! `selvedge-ledger`: a reviewed revision history for one model file, and
//! paired-evaluation receipts.
//!
//! A ledger is one canonical JSON document, `selvedge.ledger/1`, small
//! enough to review in version control. It records which manifest root
//! (`root_sha256` of a `selvedge.manifest/1` document, see
//! [`selvedge_tensor::Manifest::root_sha256`]) was head after each change:
//!
//! - an `init` entry names the first root;
//! - a `promote` moves the head from `base_root` to `candidate_root`,
//!   recording the patch document digest (if any), evidence digests, the
//!   reviewer, the operation id, and optionally a receipt with its verdict;
//! - a `rollback` returns the head to the root of an earlier revision, as a
//!   new entry. History is never deleted.
//!
//! The ledger records; it does not evaluate, run inference or inspect
//! weights. The specification is
//! [`docs/ledger-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/ledger-spec.md).
//!
//! # The three rules
//!
//! 1. An operation id is unique. Replaying the identical operation returns
//!    the original entry and changes nothing; reusing an id with different
//!    inputs is [`Error::OperationConflict`].
//! 2. Every write after `init` names the revision it expects to be current
//!    and is refused as [`Error::Stale`] otherwise.
//! 3. A promote names both the root the caller computed from the actual
//!    candidate file and the root the reviewer approved, and is refused as
//!    [`Error::ApprovalMismatch`] unless they are equal.
//!
//! # Example
//!
//! ```
//! use selvedge_ledger::{
//!     Digest, LedgerFile, Operation, OperationId, Panel, Policy, Promotion, Receipt, Reviewer,
//!     Rollback, Status,
//! };
//!
//! let dir = tempfile::tempdir()?;
//! let ledger = LedgerFile::new(dir.path().join("model.ledger.json"));
//! let reviewer = Reviewer::new("reviewer")?;
//! // In real use each root comes from `selvedge_ledger::file_root(path)`.
//! let v0 = Digest::of(b"manifest of the original file");
//! let v1 = Digest::of(b"manifest of the edited file");
//!
//! ledger.init(&OperationId::new("init")?, &reviewer, &v0)?;
//!
//! let panel = Panel::from_json(r#"{"schema": "selvedge.panel/1", "cases": [
//!     {"id": "q1", "base": true, "candidate": true},
//!     {"id": "q2", "base": false, "candidate": true}
//! ]}"#)?;
//! let receipt = Receipt::build(&v0, &v1, &panel);
//! let promotion = Promotion::new(v0.clone(), v1.clone(), v1.clone())
//!     .with_receipt(receipt, Policy::no_regression())
//!     .require_passing_receipt();
//! let op = Operation::new(OperationId::new("edit-1")?, reviewer.clone(), 0);
//! assert_eq!(ledger.promote(&op, &promotion)?.status, Status::Appended);
//! assert_eq!(ledger.promote(&op, &promotion)?.status, Status::Replayed);
//!
//! let undo = Operation::new(OperationId::new("undo-1")?, reviewer, 1);
//! ledger.rollback(&undo, &Rollback::new(0))?;
//!
//! let state = ledger.load()?;
//! assert_eq!(state.head().head_root(), &v0);
//! assert_eq!(state.revisions_with_head(&v0).collect::<Vec<_>>(), vec![0, 2]);
//! // Keep this digest somewhere the ledger's writers cannot reach.
//! let anchor = state.head_sha256().clone();
//! assert!(state.check_anchor(2, &anchor).is_ok());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What the hash chain gives, and what it does not
//!
//! Each entry carries the SHA-256 of the previous entry's canonical text,
//! so the digest of the last entry fixes the whole history up to it. That
//! is evidence only relative to a digest kept somewhere else:
//!
//! - The ledger is unsigned. Anyone who can write the file can rewrite all
//!   of it, recompute every link, and produce a ledger that verifies.
//! - A head digest retained elsewhere (a commit, a ticket, a signed
//!   message) makes later rewriting of the history up to that entry
//!   evident through [`Ledger::check_anchor`]. It says nothing about
//!   entries appended after it, and nothing about who wrote any entry.
//! - Reviewer names are labels typed by the caller, not identities.
//! - The ledger does not check that the head root is the file a server
//!   loads, that a patch or evidence document exists, or what it says.
//!
//! # Receipts
//!
//! A [`Receipt`] counts a [`Panel`] of cases into both-correct, fixed,
//! regressed and both-wrong, bound to both roots and to the panel's
//! digest. Whether each model got a case right is supplied by the caller:
//! a receipt does not show that anything was measured, by whom, or how. A
//! [`Policy`] turns the counts into a [`Verdict`].
//!
//! # Storage
//!
//! [`LedgerFile`] rewrites the document atomically (temporary file in the
//! same directory, flush, rename) under an exclusive advisory lock on a
//! sidecar `.lock` file, re-reading and re-validating the document under
//! the lock before every write. Reading accepts no malformed input:
//! unknown or missing members, repeated members, wrong types, invalid
//! digests or text, and documents over the size caps are all refused, and
//! the whole chain is checked on every load.

mod entry;
mod ledger;
mod receipt;
mod render;
mod store;
mod text;

use std::path::Path;

use serde::{Deserialize, Serialize};

pub use entry::{Action, Entry, Evidence, Gate, Promoted, ReceiptCheck};
pub use ledger::{Ledger, Operation, Outcome, Promotion, Rollback, Status, Verification};
pub use receipt::{Case, Panel, Policy, Receipt, Verdict};
pub use store::{FileVerification, LedgerFile};
pub use text::{CaseId, Digest, EvidenceKind, Note, OperationId, Reviewer};

/// Schema name of a ledger document.
pub const LEDGER_SCHEMA: &str = "selvedge.ledger/1";
/// Schema name of a receipt document.
pub const RECEIPT_SCHEMA: &str = "selvedge.receipt/1";
/// Schema name of a panel document.
pub const PANEL_SCHEMA: &str = "selvedge.panel/1";

/// Largest ledger document read or written, in bytes (64 MiB). The whole
/// document is rewritten on every change, so ledgers are meant to stay far
/// smaller.
pub const MAX_LEDGER_BYTES: u64 = 64 << 20;
/// Most entries a ledger may hold.
pub const MAX_ENTRIES: u64 = 100_000;
/// Most evidence items on one promote.
pub const MAX_EVIDENCE: u64 = 64;
/// Longest operation id, in bytes.
pub const MAX_OPERATION_ID_BYTES: usize = 128;
/// Longest reviewer name, in bytes.
pub const MAX_REVIEWER_BYTES: usize = 128;
/// Longest evidence note, in bytes.
pub const MAX_NOTE_BYTES: usize = 512;
/// Longest evidence kind label, in bytes.
pub const MAX_EVIDENCE_KIND_BYTES: usize = 64;
/// Longest case id, in bytes.
pub const MAX_CASE_ID_BYTES: usize = 256;
/// Most cases in a panel.
pub const MAX_CASES: u64 = 1_000_000;
/// Largest panel document read, in bytes (64 MiB).
pub const MAX_PANEL_BYTES: u64 = 64 << 20;
/// Largest receipt document read, in bytes.
pub const MAX_RECEIPT_BYTES: u64 = 64 << 10;

/// Everything that can go wrong.
///
/// Messages are safe to print on a terminal: text taken from documents is
/// escaped.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The operating system refused a read, write, rename or open.
    #[error("{}: {source}", .path.display())]
    Io {
        /// The path being accessed.
        path: std::path::PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },
    /// The lock file could not be locked.
    #[error("cannot lock {}: {source}", .path.display())]
    Lock {
        /// The lock file.
        path: std::path::PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },
    /// A size or count is above one of the `MAX_*` limits.
    #[error("{what} is {value}, above the limit of {max}")]
    Limit {
        /// What was measured.
        what: &'static str,
        /// The value found.
        value: u64,
        /// The limit.
        max: u64,
    },
    /// A ledger document is not valid JSON of the expected shape.
    #[error("invalid ledger document: {0}")]
    Document(String),
    /// The ledger's entries do not form a valid chain.
    #[error("ledger chain broken at revision {revision}: {problem}")]
    Chain {
        /// The first entry that breaks a rule.
        revision: u64,
        /// The rule it breaks.
        problem: String,
    },
    /// A string failed validation.
    #[error("invalid {what}: {reason}")]
    Text {
        /// Which kind of string.
        what: &'static str,
        /// Why it was refused.
        reason: &'static str,
    },
    /// A panel document or case list is invalid.
    #[error("invalid panel: {0}")]
    Panel(String),
    /// A receipt document is invalid.
    #[error("invalid receipt: {0}")]
    Receipt(String),
    /// A policy no receipt could pass.
    #[error("invalid policy: {0}")]
    Policy(String),
    /// `init` on a ledger that already exists with a different first entry.
    #[error("{} already holds a ledger", .path.display())]
    AlreadyInitialised {
        /// The ledger path.
        path: std::path::PathBuf,
    },
    /// An operation id already recorded with different inputs.
    #[error(
        "operation id {operation} was already used at revision {revision} with different inputs"
    )]
    OperationConflict {
        /// The id.
        operation: OperationId,
        /// The revision that recorded it.
        revision: u64,
    },
    /// The expected revision is not the current head.
    #[error("stale: the change expects revision {expected} but the head is revision {current}")]
    Stale {
        /// The revision the caller named.
        expected: u64,
        /// The head revision.
        current: u64,
    },
    /// A promote's base root is not the current head root.
    #[error("base root {base} is not the head root {head}")]
    BaseMismatch {
        /// The head root.
        head: Digest,
        /// The base root the caller named.
        base: Digest,
    },
    /// The root the reviewer approved is not the root computed from the file.
    #[error("approved root {approved} does not match the root computed from the file {computed}")]
    ApprovalMismatch {
        /// The root the reviewer approved.
        approved: Digest,
        /// The root computed from the candidate file.
        computed: Digest,
    },
    /// The change would leave the head where it is.
    #[error("the change leaves the head at {root}")]
    Unchanged {
        /// The head root.
        root: Digest,
    },
    /// A revision that does not exist or is not a valid target.
    #[error("no such revision {revision} (head is revision {head})")]
    NoSuchRevision {
        /// The revision asked for.
        revision: u64,
        /// The head revision.
        head: u64,
    },
    /// The attached receipt is for different roots than the promote.
    #[error("the receipt's base and candidate roots are not the promote's")]
    ReceiptMismatch,
    /// A passing receipt was required and none was attached.
    #[error("a passing receipt is required and none is attached")]
    ReceiptMissing,
    /// A passing receipt was required and the attached one fails.
    #[error("the receipt fails its policy ({policy}): fixed {fixed}, regressed {regressed}")]
    ReceiptFailed {
        /// The policy.
        policy: Policy,
        /// The receipt's fixed count.
        fixed: u64,
        /// The receipt's regressed count.
        regressed: u64,
    },
    /// A retained entry digest no longer matches.
    #[error("revision {revision} has digest {found}, not the retained {expected}")]
    AnchorMismatch {
        /// The revision checked.
        revision: u64,
        /// The retained digest.
        expected: Digest,
        /// The digest found now.
        found: Digest,
    },
    /// Reading a model file or computing its manifest failed.
    #[error(transparent)]
    Tensor(#[from] selvedge_tensor::Error),
    /// An internal invariant failed: a bug in this crate, not bad input.
    #[error("internal error in selvedge-ledger: {0}")]
    Internal(&'static str),
}

/// Computes the manifest root of a model file: the identity a ledger and a
/// receipt record.
///
/// The file is opened, its manifest computed and the handle dropped before
/// returning. The root speaks about the bytes read during the pass.
///
/// # Errors
///
/// [`Error::Tensor`] if the file cannot be read or is not an acceptable
/// GGUF or safetensors file.
pub fn file_root(path: impl AsRef<Path>) -> Result<Digest, Error> {
    let root = {
        let file = selvedge_tensor::TensorFile::open(path)?;
        file.manifest()?.root_sha256()?
    };
    Digest::parse(&root).map_err(|_| Error::Internal("a manifest root is not a digest"))
}

/// Reads a panel document and builds the receipt for `base_root` and
/// `candidate_root`.
///
/// # Errors
///
/// [`Error::Io`] if the file cannot be read, [`Error::Limit`] if it is
/// larger than [`MAX_PANEL_BYTES`], and the errors of [`Panel::from_json`].
pub fn build_receipt(
    panel_path: impl AsRef<Path>,
    base_root: &Digest,
    candidate_root: &Digest,
) -> Result<Receipt, Error> {
    let text = store::read_capped(panel_path.as_ref(), MAX_PANEL_BYTES, "panel size")?;
    Ok(Receipt::build(
        base_root,
        candidate_root,
        &Panel::from_json(&text)?,
    ))
}

/// Reads and validates a receipt document.
///
/// # Errors
///
/// [`Error::Io`] if the file cannot be read, [`Error::Limit`] if it is
/// larger than [`MAX_RECEIPT_BYTES`], and the errors of
/// [`Receipt::from_json`].
pub fn read_receipt(path: impl AsRef<Path>) -> Result<Receipt, Error> {
    Receipt::from_json(&store::read_capped(
        path.as_ref(),
        MAX_RECEIPT_BYTES,
        "receipt size",
    )?)
}

/// Converts a `usize` to `u64`; lossless on every supported target.
fn to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Serialises a value of this crate to a JSON value.
fn json_value<T: Serialize>(value: &T) -> Result<serde_json::Value, Error> {
    serde_json::to_value(value).map_err(|_| Error::Internal("a record failed to serialise"))
}

/// Parses `text` as `T`, refusing text longer than `cap` bytes. Parse
/// errors come back as [`Error::Document`] with the message escaped.
fn parse_capped<T: serde::de::DeserializeOwned>(
    text: &str,
    cap: u64,
    what: &'static str,
) -> Result<T, Error> {
    let len = to_u64(text.len());
    if len > cap {
        return Err(Error::Limit {
            what,
            value: len,
            max: cap,
        });
    }
    serde_json::from_str(text)
        .map_err(|e| Error::Document(selvedge_tensor::escape_for_terminal(&e.to_string())))
}

/// Deserialises an optional value whose member must be present, as `null`
/// or a value. (serde reads a missing `Option` member as `None` unless the
/// field has its own deserialiser.)
fn nullable<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Ledger>();
    assert_send_sync::<LedgerFile>();
    assert_send_sync::<Receipt>();
    assert_send_sync::<Error>();
};

/// Compiles and runs the examples in `README.md` as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
