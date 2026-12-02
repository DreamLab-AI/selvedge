//! The run record on disk and the verifier that reads it.
//!
//! A run record is the concatenation of its entries' canonical texts. Each
//! canonical text starts with a line `{` and ends with a line `}`, and no
//! other line is either, so a reader can split the file without a streaming
//! parser. Appending takes an exclusive lock, verifies everything already
//! written together with the new entry, writes the entry and flushes it to
//! storage.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use crate::entry::RUN_SCHEMA;
use crate::entry::{is_legal_transition, Entry, NotificationStatus, State, Trigger, Verdict};
use crate::policy::{NotificationPolicy, Policy};
use crate::{Error, MAX_ENTRIES, MAX_RECORD_BYTES};
use selvedge_ledger::{Digest, OperationId};

/// What a verified run record says. It is a statement about the record's
/// form, not about anything the run measured.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Verification {
    /// Number of entries.
    pub entries: u64,
    /// Digest of the last entry; `None` for an empty record.
    pub head_sha256: Option<Digest>,
    /// The declared policy, from the first entry.
    pub policy: Option<Policy>,
    /// The state the last entry reached; [`State::Run`] for an empty record.
    pub final_state: State,
    /// Whether a restart may serve from this record: it holds at least one
    /// entry and ends in [`State::Run`]. A record that ends in any other
    /// state is not resumable, and neither is an empty one: an interrupted
    /// incident is treated as a FAIL.
    pub resume_permitted: bool,
    /// Halts recorded.
    pub incidents: u64,
    /// Resumes recorded.
    pub resumes: u64,
    /// Notices recorded, counting each notice once.
    pub notices: u64,
}

/// What [`RunRecordFile::append`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Status {
    /// The entry was written.
    Appended,
    /// The same entry was already in the record; nothing was written.
    Replayed,
}

/// The result of [`RunRecordFile::append`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Appended {
    /// Whether the entry was written or already there.
    pub status: Status,
    /// The entry's digest.
    pub sha256: Digest,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct NoticeBook {
    attempts: u32,
    closed: bool,
}

/// Checks a run record one entry at a time.
///
/// The verifier holds exactly what it needs to decide whether the next entry
/// may follow: the chain head, the state, the declared policy, the served
/// identity, the incident's digests and the notices' books. It checks:
///
/// - the schema, the sequence number, the chain digest and the order of
///   times;
/// - that the first entry declares a valid policy and its digest;
/// - that every transition is in [`is_legal_transition`] and starts where
///   the previous entry ended, so nothing follows FAIL except notification
///   attempts;
/// - that every resume follows a PASS entry whose verdict is pass, carries
///   the incident's checkpoint and evidence digests and, under the
///   `precondition` policy, a delivered notice;
/// - that operation ids are not reused, the served identity does not change,
///   and notification attempts are numbered and bounded by the policy.
///
/// ```
/// use selvedge_watch::{Verifier, State};
///
/// let verifier = Verifier::new();
/// let summary = verifier.finish();
/// assert_eq!(summary.entries, 0);
/// assert_eq!(summary.final_state, State::Run);
/// assert!(!summary.resume_permitted);
/// ```
#[derive(Debug, Clone)]
pub struct Verifier {
    policy: Option<Policy>,
    served: Option<(u64, Digest, Digest)>,
    digests: Vec<Digest>,
    operations: BTreeSet<OperationId>,
    state: State,
    last_at: u64,
    incidents: u64,
    resumes: u64,
    checkpoint: Option<Digest>,
    evidence: Option<Digest>,
    notices: BTreeMap<u64, NoticeBook>,
}

impl Default for Verifier {
    fn default() -> Self {
        Self::new()
    }
}

fn chain(sequence: u64, problem: impl Into<String>) -> Error {
    Error::Chain {
        sequence,
        problem: problem.into(),
    }
}

impl Verifier {
    /// A verifier for an empty record.
    #[must_use]
    pub fn new() -> Self {
        Self {
            policy: None,
            served: None,
            digests: Vec::new(),
            operations: BTreeSet::new(),
            state: State::Run,
            last_at: 0,
            incidents: 0,
            resumes: 0,
            checkpoint: None,
            evidence: None,
            notices: BTreeMap::new(),
        }
    }

    /// The digest of the entry at `sequence`, if there is one.
    #[must_use]
    pub fn digest_at(&self, sequence: u64) -> Option<&Digest> {
        usize::try_from(sequence)
            .ok()
            .and_then(|i| self.digests.get(i))
    }

    /// The summary of the entries accepted so far.
    #[must_use]
    pub fn finish(&self) -> Verification {
        Verification {
            entries: crate::to_u64(self.digests.len()),
            head_sha256: self.digests.last().cloned(),
            policy: self.policy.clone(),
            final_state: self.state,
            resume_permitted: !self.digests.is_empty() && self.state == State::Run,
            incidents: self.incidents,
            resumes: self.resumes,
            notices: crate::to_u64(self.notices.len()),
        }
    }

    /// Checks `entry` against everything accepted so far and, if it fits,
    /// accepts it. A refused entry leaves the verifier unchanged.
    ///
    /// # Errors
    ///
    /// [`Error::Chain`] naming the entry and the rule it breaks, and
    /// [`Error::Limit`] past [`MAX_ENTRIES`].
    #[expect(
        clippy::too_many_lines,
        reason = "one linear list of the rules, in the order the specification states them"
    )]
    pub fn push(&mut self, entry: &Entry) -> Result<(), Error> {
        let seq = entry.sequence;
        let bad = |problem: &str| chain(seq, problem);
        let index = crate::to_u64(self.digests.len());
        if index >= MAX_ENTRIES {
            return Err(Error::Limit {
                what: "run record entries",
                value: index,
                max: MAX_ENTRIES,
            });
        }
        if entry.schema != RUN_SCHEMA {
            return Err(bad("the schema is not selvedge.watch-run/1"));
        }
        if seq != index {
            return Err(bad(&format!("the sequence number should be {index}")));
        }
        if entry.previous_sha256.as_ref() != self.digests.last() {
            return Err(bad(
                "previous_sha256 is not the digest of the previous entry",
            ));
        }
        if self.operations.contains(&entry.operation) {
            return Err(bad("the operation id was used by an earlier entry"));
        }
        if entry.at < self.last_at {
            return Err(bad("the time is earlier than the previous entry's"));
        }
        let served = (
            entry.ledger_revision,
            entry.manifest_root_sha256.clone(),
            entry.envelope_sha256.clone(),
        );
        if self.served.as_ref().is_some_and(|s| s != &served) {
            return Err(bad(
                "the served ledger revision, manifest root or envelope changed",
            ));
        }
        if entry.from != self.state {
            return Err(bad(
                "the entry does not start in the state the previous entry reached",
            ));
        }
        if !is_legal_transition(entry.from, entry.to, &entry.trigger) {
            return Err(bad("the transition is not in the legal transition table"));
        }

        // The first entry declares the policy; no other entry does.
        let policy = if seq == 0 {
            if !matches!(entry.trigger, Trigger::Start | Trigger::RecordWriteFailed) {
                return Err(bad(
                    "the first entry must be a start, or a failed first write",
                ));
            }
            let declared = entry
                .policy
                .as_ref()
                .ok_or_else(|| bad("the first entry must carry the policy"))?;
            declared.validate().map_err(|e| bad(&e.to_string()))?;
            if entry.policy_sha256.as_ref() != Some(&declared.sha256()?) {
                return Err(bad("policy_sha256 is not the digest of the policy"));
            }
            declared.clone()
        } else {
            if entry.policy.is_some() || entry.policy_sha256.is_some() {
                return Err(bad("only the first entry carries the policy"));
            }
            if entry.trigger == Trigger::Start {
                return Err(bad("a start entry can only be the first"));
            }
            self.policy
                .clone()
                .ok_or_else(|| bad("no policy was declared"))?
        };

        // Verdict.
        let expected_verdict = match entry.trigger {
            Trigger::AuditVerdict if entry.to == State::Pass => Some(Verdict::Pass),
            Trigger::AuditVerdict => Some(Verdict::Fail),
            Trigger::Resume { .. } => Some(Verdict::Pass),
            _ => None,
        };
        if entry.verdict != expected_verdict {
            return Err(bad("the verdict does not match the trigger"));
        }

        // The incident's digests.
        let mut checkpoint = self.checkpoint.clone();
        let mut evidence = self.evidence.clone();
        match &entry.trigger {
            Trigger::Alarm { sequence, .. } => {
                if *sequence == 0 {
                    return Err(bad("an alarm names its sequence from 1"));
                }
                if entry.checkpoint_sha256.is_some() || entry.evidence_sha256.is_some() {
                    return Err(bad("an alarm opens an incident and carries no digests yet"));
                }
                checkpoint = None;
                evidence = None;
            }
            Trigger::CheckpointWritten => {
                if self.checkpoint.is_some() {
                    return Err(bad("a checkpoint is already recorded for the incident"));
                }
                checkpoint = Some(
                    entry
                        .checkpoint_sha256
                        .clone()
                        .ok_or_else(|| bad("a checkpoint entry needs checkpoint_sha256"))?,
                );
                evidence = Some(
                    entry
                        .evidence_sha256
                        .clone()
                        .ok_or_else(|| bad("a checkpoint entry needs evidence_sha256"))?,
                );
            }
            Trigger::AuditStarted | Trigger::AuditVerdict | Trigger::Resume { .. } => {
                if entry.checkpoint_sha256.is_none()
                    || entry.checkpoint_sha256 != self.checkpoint
                    || entry.evidence_sha256.is_none()
                    || entry.evidence_sha256 != self.evidence
                {
                    return Err(bad(
                        "the checkpoint or evidence digest is not the incident's",
                    ));
                }
            }
            _ => {
                let carried_ok = (entry.checkpoint_sha256.is_none()
                    || entry.checkpoint_sha256 == self.checkpoint)
                    && (entry.evidence_sha256.is_none() || entry.evidence_sha256 == self.evidence);
                if !carried_ok {
                    return Err(bad(
                        "the checkpoint or evidence digest is not the incident's",
                    ));
                }
            }
        }

        // Notices.
        let limit = policy.notification.attempt_limit();
        let mut notices = self.notices.clone();
        let expected_status = match &entry.trigger {
            Trigger::Resume { notice } => {
                if notices.contains_key(notice) || *notice == 0 {
                    return Err(bad("the resume's notice is zero or already used"));
                }
                match policy.notification {
                    NotificationPolicy::Precondition => {
                        notices.insert(
                            *notice,
                            NoticeBook {
                                attempts: 1,
                                closed: true,
                            },
                        );
                        Some(NotificationStatus::Delivered)
                    }
                    NotificationPolicy::RetriedAndRecorded { .. } => {
                        notices.insert(
                            *notice,
                            NoticeBook {
                                attempts: 0,
                                closed: false,
                            },
                        );
                        Some(NotificationStatus::Pending)
                    }
                }
            }
            Trigger::NotificationFailed { notice, attempt } => {
                if policy.notification != NotificationPolicy::Precondition {
                    return Err(bad("only the precondition policy fails a run on delivery"));
                }
                if *attempt != 1 || notices.contains_key(notice) || *notice == 0 {
                    return Err(bad(
                        "the failed notice must be new and on its first attempt",
                    ));
                }
                notices.insert(
                    *notice,
                    NoticeBook {
                        attempts: 1,
                        closed: true,
                    },
                );
                Some(NotificationStatus::Failed)
            }
            Trigger::NotificationAttempt { notice, attempt } => {
                let Some(status) = entry.notification else {
                    return Err(bad("a notification attempt needs a notification status"));
                };
                let book = match notices.get_mut(notice) {
                    Some(book) => book,
                    None => {
                        if entry.to != State::Fail || *notice == 0 {
                            return Err(bad("the notice was never issued"));
                        }
                        notices.entry(*notice).or_insert(NoticeBook {
                            attempts: 0,
                            closed: false,
                        })
                    }
                };
                if book.closed {
                    return Err(bad("the notice was already settled"));
                }
                if book.attempts.checked_add(1) != Some(*attempt) || *attempt > limit {
                    return Err(bad("the attempt number is out of order or above the limit"));
                }
                book.attempts = *attempt;
                match status {
                    NotificationStatus::Delivered => book.closed = true,
                    NotificationStatus::Failed if *attempt < limit => {}
                    NotificationStatus::Exhausted if *attempt == limit => book.closed = true,
                    _ => return Err(bad("the status does not fit the attempt")),
                }
                Some(status)
            }
            _ => None,
        };
        if entry.notification != expected_status {
            return Err(bad("the notification status does not match the trigger"));
        }

        // Accepted: update.
        let digest = entry.sha256()?;
        self.state = entry.to;
        self.last_at = entry.at;
        self.served = Some(served);
        self.policy = Some(policy);
        self.checkpoint = checkpoint;
        self.evidence = evidence;
        self.notices = notices;
        match entry.trigger {
            Trigger::Alarm { .. } => self.incidents = self.incidents.saturating_add(1),
            Trigger::Resume { .. } => self.resumes = self.resumes.saturating_add(1),
            _ => {}
        }
        self.operations.insert(entry.operation.clone());
        self.digests.push(digest);
        Ok(())
    }
}

/// Splits a run record into its entries' canonical texts.
fn split_entries(text: &str) -> Result<Vec<&str>, Error> {
    let mut chunks = Vec::new();
    let mut start: Option<usize> = None;
    let mut offset = 0usize;
    for line in text.split_inclusive('\n') {
        let end = offset.saturating_add(line.len());
        match start {
            None => {
                if line != "{\n" {
                    return Err(chain(
                        crate::to_u64(chunks.len()),
                        "text outside an entry: an entry starts at a line holding only {",
                    ));
                }
                start = Some(offset);
            }
            Some(from) => {
                if line == "}\n" {
                    chunks.push(text.get(from..end).unwrap_or_default());
                    start = None;
                }
            }
        }
        offset = end;
    }
    if start.is_some() {
        return Err(chain(
            crate::to_u64(chunks.len()),
            "the record ends inside an entry (a torn write)",
        ));
    }
    Ok(chunks)
}

fn parse_into(text: &str) -> Result<Verifier, Error> {
    let mut verifier = Verifier::new();
    for (i, chunk) in split_entries(text)?.into_iter().enumerate() {
        let sequence = crate::to_u64(i);
        let entry: Entry = serde_json::from_str(chunk).map_err(|e| {
            chain(
                sequence,
                selvedge_tensor::escape_for_terminal(&e.to_string()),
            )
        })?;
        if entry.to_canonical_json()? != chunk {
            return Err(chain(
                sequence,
                "the text is not the entry's canonical text",
            ));
        }
        verifier.push(&entry)?;
    }
    Ok(verifier)
}

/// Verifies the text of a whole run record.
///
/// ```
/// let summary = selvedge_watch::verify_text("")?;
/// assert_eq!(summary.entries, 0);
/// assert!(!summary.resume_permitted);
/// # Ok::<(), selvedge_watch::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Chain`] naming the first entry that breaks a rule, including a
/// torn final entry, and [`Error::Limit`] for an oversized record.
pub fn verify_text(text: &str) -> Result<Verification, Error> {
    let len = crate::to_u64(text.len());
    if len > MAX_RECORD_BYTES {
        return Err(Error::Limit {
            what: "run record size",
            value: len,
            max: MAX_RECORD_BYTES,
        });
    }
    Ok(parse_into(text)?.finish())
}

/// A run record at a path.
///
/// Writes take an exclusive advisory lock on `<path>.lock`, read and verify
/// the whole record, check that the new entry follows it, append the entry's
/// canonical text, flush it to storage and (on Unix, when the file was
/// created) flush the directory. A write that fails part-way leaves a torn
/// final entry, which fails verification: nothing repairs or truncates it
/// automatically.
///
/// ```
/// use selvedge_watch::{Controller, Config, NotificationPolicy, Policy, RunRecordFile, TriggerPolicy};
/// use selvedge_watch::{Digest, Effect, OperationId};
///
/// let dir = tempfile::tempdir()?;
/// let record = RunRecordFile::new(dir.path().join("run.watch"));
/// let policy = Policy::new(TriggerPolicy::FirstAlarm, NotificationPolicy::Precondition, 60)?;
/// let config = Config::new(policy, 3, Digest::of(b"manifest"), Digest::of(b"envelope"));
/// let (_controller, effects) = Controller::new(config, OperationId::new("start")?, 100)?;
/// for effect in effects {
///     if let Effect::AppendRecord(entry) = effect {
///         record.append(&entry)?;
///     }
/// }
/// assert_eq!(record.verify()?.entries, 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RunRecordFile {
    path: PathBuf,
}

struct LockGuard {
    file: File,
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        // Closing the handle releases the lock in any case.
        let _ = fs4::FileExt::unlock(&self.file);
    }
}

fn io_error(path: &Path) -> impl FnOnce(io::Error) -> Error + '_ {
    move |source| Error::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

impl RunRecordFile {
    /// Names the run record at `path`. Nothing is read or created.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// The record's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The path of the lock file, `<path>.lock`.
    #[must_use]
    pub fn lock_path(&self) -> PathBuf {
        sibling(&self.path, ".lock")
    }

    fn lock(&self, exclusive: bool) -> Result<Option<LockGuard>, Error> {
        let path = self.lock_path();
        let opened = OpenOptions::new()
            .read(true)
            .write(exclusive)
            .create(exclusive)
            .truncate(false)
            .open(&path);
        let file = match opened {
            Ok(file) => file,
            Err(e)
                if !exclusive
                    && matches!(
                        e.kind(),
                        io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
                    ) =>
            {
                return Ok(None)
            }
            Err(e) => return Err(io_error(&path)(e)),
        };
        // Called as trait functions: from Rust 1.89 `File::lock` is also an
        // inherent method, which method syntax would pick instead.
        let locked = if exclusive {
            fs4::FileExt::lock(&file)
        } else {
            fs4::FileExt::lock_shared(&file)
        };
        locked.map_err(|source| Error::Lock { path, source })?;
        Ok(Some(LockGuard { file }))
    }

    /// Reads the record's text, or the empty text if the file is absent.
    fn read(&self) -> Result<Option<String>, Error> {
        let file = match File::open(&self.path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(io_error(&self.path)(e)),
        };
        let len = file.metadata().map_err(io_error(&self.path))?.len();
        if len > MAX_RECORD_BYTES {
            return Err(Error::Limit {
                what: "run record size",
                value: len,
                max: MAX_RECORD_BYTES,
            });
        }
        let mut bytes = Vec::new();
        file.take(MAX_RECORD_BYTES.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(io_error(&self.path))?;
        String::from_utf8(bytes)
            .map(Some)
            .map_err(|_| Error::Document("the run record is not UTF-8".to_string()))
    }

    /// Reads and verifies the whole record.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if the file cannot be read (including when it does not
    /// exist), and the errors of [`verify_text`].
    pub fn verify(&self) -> Result<Verification, Error> {
        let _guard = self.lock(false)?;
        let text = self
            .read()?
            .ok_or_else(|| io_error(&self.path)(io::ErrorKind::NotFound.into()))?;
        verify_text(&text)
    }

    /// Appends `entry`, if it follows the record.
    ///
    /// An entry already in the record, byte for byte, is returned as
    /// [`Status::Replayed`] and nothing is written.
    ///
    /// # Errors
    ///
    /// [`Error::Chain`] if the record is invalid, the entry does not follow
    /// it, or the entry's sequence number is taken by a different entry;
    /// [`Error::Io`] or [`Error::Lock`] on file-system failure.
    pub fn append(&self, entry: &Entry) -> Result<Appended, Error> {
        let _guard = self.lock(true)?;
        let existing = self.read()?;
        let created = existing.is_none();
        let mut verifier = parse_into(existing.as_deref().unwrap_or_default())?;
        let sha256 = entry.sha256()?;
        if let Some(there) = verifier.digest_at(entry.sequence) {
            return if there == &sha256 {
                Ok(Appended {
                    status: Status::Replayed,
                    sha256,
                })
            } else {
                Err(chain(
                    entry.sequence,
                    "the sequence number is taken by a different entry",
                ))
            };
        }
        verifier.push(entry)?;
        let text = entry.to_canonical_json()?;
        let mut file = OpenOptions::new()
            .append(true)
            .create(true)
            .open(&self.path)
            .map_err(io_error(&self.path))?;
        file.write_all(text.as_bytes())
            .map_err(io_error(&self.path))?;
        file.sync_all().map_err(io_error(&self.path))?;
        if created {
            sync_parent(&self.path)?;
        }
        Ok(Appended {
            status: Status::Appended,
            sha256,
        })
    }
}

/// Flushes the directory that holds a newly created file.
#[cfg(unix)]
fn sync_parent(path: &Path) -> Result<(), Error> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let dir = File::open(parent).map_err(io_error(parent))?;
    dir.sync_all().map_err(io_error(parent))
}

#[cfg(not(unix))]
fn sync_parent(_path: &Path) -> Result<(), Error> {
    Ok(())
}
