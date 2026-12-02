//! The detector-independent alert-response controller of a runtime watch,
//! and the run record it writes.
//!
//! This crate implements that controller and its record. It does not look
//! at a model, a prompt or a completion. A
//! detector elsewhere raises per-token alarm flags; this crate decides, by a
//! declared policy, when they stop the engine, then drives the response: halt,
//! checkpoint, audit, and either resume or stay stopped, writing every step to
//! an append-only record.
//!
//! # Pieces
//!
//! - [`Controller`]: a state machine with no I/O. [`Controller::step`] takes
//!   an [`Input`] (an event, an operation id and the caller's time) and
//!   returns [`Effect`]s for the caller to carry out. Each effect is answered
//!   by a later event.
//! - [`Policy`]: the declared trigger policy, notification policy and audit
//!   timeout. The notification policy has no default.
//! - [`Entry`], [`RunRecordFile`], [`Verifier`]: the `selvedge.watch-run/1`
//!   record. Its format is in
//!   [`docs/watch-run-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/watch-run-spec.md).
//! - [`SimSequence`]: a deterministic toy engine for resume-equivalence tests.
//!
//! # Rules the controller keeps
//!
//! - An audit timeout, a watcher crash or error, a failed record write and a
//!   failed checkpoint write each end in FAIL.
//! - [`Effect::ResumeEngine`] is emitted only after the entry that records the
//!   PASS has been acknowledged durable, and never after FAIL.
//! - Once in FAIL, no later input produces [`Effect::ResumeEngine`].
//! - Replaying an input with the same operation id and event changes nothing.
//!
//! An alert is evidence and silence is not assurance. A PASS here means the
//! watcher gave a pass verdict on the evidence it was given; it is not a
//! statement about the model.
//!
//! # A run
//!
//! ```
//! use selvedge_watch::{
//!     Config, Controller, Digest, Effect, Event, Input, NotificationPolicy, OperationId,
//!     Policy, State, TokenKind, TriggerPolicy, Verdict,
//! };
//!
//! let op = |name: &str| OperationId::new(name);
//! let policy = Policy::new(
//!     TriggerPolicy::FirstAlarm,
//!     NotificationPolicy::RetriedAndRecorded { max_attempts: 2 },
//!     60,
//! )?;
//! let config = Config::new(policy, 1, Digest::of(b"manifest root"), Digest::of(b"envelope"));
//! let (mut controller, effects) = Controller::new(config, op("start")?, 0)?;
//!
//! // The caller appends each entry and reports the result.
//! let mut pending = effects;
//! let mut clock = 0;
//! let mut n = 0;
//! let mut step = |controller: &mut Controller, event: Event, clock: u64, n: &mut u32| {
//!     *n += 1;
//!     controller.step(Input::new(OperationId::new(&format!("op-{n}")).unwrap(), clock, event))
//! };
//! let mut resumed = false;
//! let mut started = false;
//! while !pending.is_empty() || !started {
//!     if !started {
//!         started = true;
//!     } else {
//!         clock += 1;
//!     }
//!     let mut following = Vec::new();
//!     for effect in std::mem::take(&mut pending) {
//!         let reply = match effect {
//!             Effect::AppendRecord(entry) => Some(Event::RecordDurable {
//!                 sequence: entry.sequence,
//!                 entry_sha256: entry.sha256()?,
//!             }),
//!             Effect::WriteCheckpoint { .. } => Some(Event::CheckpointWritten {
//!                 checkpoint_sha256: Digest::of(b"saved state"),
//!                 evidence_sha256: Digest::of(b"evidence bundle"),
//!             }),
//!             Effect::StartAudit { .. } => Some(Event::AuditVerdict { verdict: Verdict::Pass }),
//!             Effect::Notify(notice) => Some(Event::NotificationDelivered {
//!                 notice: notice.notice,
//!                 attempt: notice.attempt,
//!             }),
//!             Effect::ResumeEngine { .. } => {
//!                 resumed = true;
//!                 None
//!             }
//!             _ => None,
//!         };
//!         if let Some(event) = reply {
//!             following.extend(step(&mut controller, event, clock, &mut n)?);
//!         }
//!     }
//!     pending = following;
//!     if controller.ready() && !resumed && pending.is_empty() {
//!         // Run: one sequence whose first prompt token raises an alarm.
//!         step(&mut controller, Event::SequenceStart, clock, &mut n)?;
//!         pending = step(
//!             &mut controller,
//!             Event::Token { position: 0, token: TokenKind::Prompt, alarm: true },
//!             clock,
//!             &mut n,
//!         )?;
//!     }
//! }
//! assert!(resumed);
//! assert_eq!(controller.state(), State::Run);
//! assert_eq!(controller.counters().halted_sequences, 1);
//! # Ok::<(), selvedge_watch::Error>(())
//! ```

mod controller;
mod entry;
mod policy;
mod record;
mod sim;
mod trigger;

pub use controller::{Config, Controller, Effect, Event, Input, Notice, WatcherFault};
pub use entry::{
    is_legal_transition, Entry, NotificationStatus, State, Trigger, Verdict, RUN_SCHEMA,
};
pub use policy::{NotificationPolicy, Policy, TriggerPolicy, MAX_NOTIFICATION_ATTEMPTS};
pub use record::{verify_text, Appended, RunRecordFile, Status, Verification, Verifier};
pub use selvedge_ledger::{Digest, OperationId};
pub use sim::SimSequence;
pub use trigger::{Counters, TokenKind, TriggerState};

use serde::{Deserialize, Serialize};

/// Largest run record read or written, in bytes (64 MiB).
pub const MAX_RECORD_BYTES: u64 = 64 << 20;
/// Most entries a run record may hold.
pub const MAX_ENTRIES: u64 = 1_000_000;

/// Everything that can go wrong.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The operating system refused a read, write or open.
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
    /// A size or count is above one of the limits.
    #[error("{what} is {value}, above the limit of {max}")]
    Limit {
        /// What was measured.
        what: &'static str,
        /// The value found.
        value: u64,
        /// The limit.
        max: u64,
    },
    /// A document is not of the expected shape.
    #[error("invalid document: {0}")]
    Document(String),
    /// A run record's entries break a rule.
    #[error("run record broken at entry {sequence}: {problem}")]
    Chain {
        /// The first entry that breaks a rule.
        sequence: u64,
        /// The rule it breaks.
        problem: String,
    },
    /// A policy is out of bounds.
    #[error("invalid policy: {0}")]
    Policy(String),
    /// The operation id was already used with a different event.
    #[error("operation id {operation} was already used with a different event")]
    OperationConflict {
        /// The id.
        operation: OperationId,
    },
    /// An input's time is earlier than the last accepted input's.
    #[error("time {at} is earlier than the last accepted time {last}")]
    Time {
        /// The time given.
        at: u64,
        /// The last accepted time.
        last: u64,
    },
    /// Token positions or kinds are out of order.
    #[error("{0}")]
    Position(String),
    /// A token arrived with no sequence open.
    #[error("no sequence is open")]
    NoSequence,
    /// An event does not fit the controller's state.
    #[error("{event} does not apply in the {state} state")]
    Unexpected {
        /// The event.
        event: &'static str,
        /// The state it arrived in.
        state: State,
    },
    /// An acknowledgement names no outstanding append or notice.
    #[error("{event} names {sequence}, which is not outstanding")]
    UnexpectedAck {
        /// The event.
        event: &'static str,
        /// The sequence number or notice named.
        sequence: u64,
    },
    /// A bug in this crate.
    #[error("internal error: {0}")]
    Internal(&'static str),
    /// A text type refused its input.
    #[error(transparent)]
    Text(#[from] selvedge_ledger::Error),
}

fn to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Serialises a value of this crate to a JSON value.
fn json_value<T: Serialize>(value: &T) -> Result<serde_json::Value, Error> {
    serde_json::to_value(value).map_err(|_| Error::Internal("a record failed to serialise"))
}

/// Deserialises an optional value whose member must be present, as `null`
/// or a value.
fn nullable<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Controller>();
    assert_send_sync::<RunRecordFile>();
    assert_send_sync::<Error>();
};

/// Compiles and runs the examples in `README.md` as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
