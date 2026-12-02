//! The entries of a run record, the states they move between, and the one
//! table of legal transitions that the controller and the verifier share.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::policy::Policy;
use crate::trigger::TokenKind;
use crate::{json_value, Error};
use selvedge_ledger::{Digest, OperationId};

/// Schema name of a run record entry.
pub const RUN_SCHEMA: &str = "selvedge.watch-run/1";

/// A state of the alert-response controller.
///
/// ```
/// use selvedge_watch::State;
///
/// assert_eq!(State::Auditing.to_string(), "auditing");
/// assert!(State::Fail.is_terminal());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// The engine is serving.
    Run,
    /// The engine is halted and a checkpoint is being taken.
    Stopped,
    /// A checkpoint and an evidence bundle exist.
    Checkpointed,
    /// The watcher is auditing the evidence.
    Auditing,
    /// The audit passed; the engine has not resumed yet.
    Pass,
    /// Terminal. The engine stays stopped and the run is quarantined.
    Fail,
}

impl State {
    /// The state's name as written in a run record.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::Stopped => "stopped",
            Self::Checkpointed => "checkpointed",
            Self::Auditing => "auditing",
            Self::Pass => "pass",
            Self::Fail => "fail",
        }
    }

    /// Whether no transition leaves the state except a recorded notification
    /// attempt.
    #[must_use]
    pub fn is_terminal(self) -> bool {
        self == Self::Fail
    }
}

impl fmt::Display for State {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The audit's answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// The watcher found nothing that stops the run. This is a statement
    /// about the evidence the watcher was given, not about the model.
    Pass,
    /// The watcher answered against resuming.
    Fail,
}

/// What a notification entry says about delivery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NotificationStatus {
    /// A notice was sent and no attempt has been reported yet.
    Pending,
    /// The attempt was acknowledged as delivered.
    Delivered,
    /// The attempt failed and another will follow, or (on a FAIL caused by
    /// a failed delivery under `precondition`) the run failed on it.
    Failed,
    /// The last permitted attempt failed. No further attempt is made.
    Exhausted,
}

/// Why an entry was written.
///
/// ```
/// use selvedge_watch::Trigger;
///
/// let text = r#"{"kind":"notification_attempt","notice":2,"attempt":1}"#;
/// let trigger: Trigger = serde_json::from_str(text)?;
/// assert_eq!(trigger, Trigger::NotificationAttempt { notice: 2, attempt: 1 });
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Trigger {
    /// The first entry: the run begins and declares its policy.
    Start,
    /// The trigger policy halted the engine.
    Alarm {
        /// Index of the sequence within the run, from 1.
        sequence: u64,
        /// Position of the token whose alarm completed the trigger.
        position: u64,
        /// Whether that token was a prompt token or a sampled one.
        token: TokenKind,
    },
    /// The checkpoint and evidence bundle were written.
    CheckpointWritten,
    /// The audit was requested.
    AuditStarted,
    /// The watcher answered.
    AuditVerdict,
    /// The audit did not answer in time.
    AuditTimeout,
    /// The watcher crashed.
    WatcherCrashed,
    /// The watcher reported an error.
    WatcherError,
    /// A run-record write failed. The entry is the best-effort record of it.
    RecordWriteFailed,
    /// The checkpoint could not be written.
    CheckpointWriteFailed,
    /// Delivery of a notice failed under the `precondition` policy.
    NotificationFailed {
        /// The notice that failed.
        notice: u64,
        /// The attempt that failed.
        attempt: u32,
    },
    /// The engine resumed from the checkpoint.
    Resume {
        /// The notice sent for this PASS.
        notice: u64,
    },
    /// One delivery attempt of a notice, and its outcome.
    NotificationAttempt {
        /// The notice, numbered from 1 in the order they were issued.
        notice: u64,
        /// The attempt, from 1.
        attempt: u32,
    },
}

impl Trigger {
    /// Whether this is a notification attempt, which leaves the state alone.
    #[must_use]
    pub fn is_notification_attempt(&self) -> bool {
        matches!(self, Self::NotificationAttempt { .. })
    }
}

/// Whether the run record may hold an entry that moves from `from` to `to`
/// for `trigger`. The controller and the verifier both use this table, and
/// nothing else decides what is a legal transition.
///
/// ```
/// use selvedge_watch::{is_legal_transition, State, Trigger};
///
/// assert!(is_legal_transition(State::Auditing, State::Pass, &Trigger::AuditVerdict));
/// // Nothing leaves FAIL for another state.
/// assert!(!is_legal_transition(State::Fail, State::Run, &Trigger::Start));
/// // A notification attempt keeps the state, in any state.
/// let attempt = Trigger::NotificationAttempt { notice: 1, attempt: 1 };
/// assert!(is_legal_transition(State::Fail, State::Fail, &attempt));
/// ```
#[must_use]
pub fn is_legal_transition(from: State, to: State, trigger: &Trigger) -> bool {
    use State::{Auditing, Checkpointed, Fail, Pass, Run, Stopped};
    use Trigger as T;
    match (from, to, trigger) {
        (_, _, T::NotificationAttempt { .. }) => from == to,
        (Run, Run, T::Start)
        | (Run, Stopped, T::Alarm { .. })
        | (Stopped, Checkpointed, T::CheckpointWritten)
        | (Checkpointed, Auditing, T::AuditStarted)
        | (Auditing, Pass | Fail, T::AuditVerdict)
        | (Auditing, Fail, T::AuditTimeout)
        | (Pass, Run, T::Resume { .. })
        | (Run | Stopped | Checkpointed | Auditing | Pass, Fail, T::RecordWriteFailed)
        | (Stopped, Fail, T::CheckpointWriteFailed)
        | (Stopped | Checkpointed | Auditing, Fail, T::WatcherCrashed | T::WatcherError)
        | (Pass, Fail, T::NotificationFailed { .. }) => true,
        _ => false,
    }
}

/// One entry of a run record, format `selvedge.watch-run/1`.
///
/// Every member is always present. An entry's digest, [`Entry::sha256`], is
/// the SHA-256 of its canonical text rendered on its own, and the next entry
/// records it as `previous_sha256`. The entries never hold token text or
/// prompt text: only identifiers, digests, counts and enumerations.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// Always [`RUN_SCHEMA`].
    pub schema: String,
    /// Position in the record: 0, 1, 2, ...
    pub sequence: u64,
    /// Digest of the previous entry; `None` for sequence 0, and only then.
    #[serde(deserialize_with = "crate::nullable")]
    pub previous_sha256: Option<Digest>,
    /// The operation id of the input that caused this entry.
    pub operation: OperationId,
    /// Time supplied by the caller, in the caller's unit, never earlier than
    /// the previous entry's.
    pub at: u64,
    /// The state before.
    pub from: State,
    /// The state after.
    pub to: State,
    /// Why the entry was written.
    pub trigger: Trigger,
    /// The ledger revision of the model being served.
    pub ledger_revision: u64,
    /// The manifest root of the model being served.
    pub manifest_root_sha256: Digest,
    /// The digest of the envelope in force.
    pub envelope_sha256: Digest,
    /// Digest of the checkpoint taken for the incident, once there is one.
    #[serde(deserialize_with = "crate::nullable")]
    pub checkpoint_sha256: Option<Digest>,
    /// Digest of the evidence bundle for the incident, once there is one.
    #[serde(deserialize_with = "crate::nullable")]
    pub evidence_sha256: Option<Digest>,
    /// The audit verdict, on entries that record or follow from one.
    #[serde(deserialize_with = "crate::nullable")]
    pub verdict: Option<Verdict>,
    /// The notification status, on entries that concern a notice.
    #[serde(deserialize_with = "crate::nullable")]
    pub notification: Option<NotificationStatus>,
    /// The declared policy; present on sequence 0 only.
    #[serde(deserialize_with = "crate::nullable")]
    pub policy: Option<Policy>,
    /// Digest of the policy's canonical text; present with `policy`.
    #[serde(deserialize_with = "crate::nullable")]
    pub policy_sha256: Option<Digest>,
}

impl Entry {
    /// The entry's canonical text, rendered on its own. A run record is the
    /// concatenation of these texts.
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
