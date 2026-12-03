//! The alert-response controller: a state machine with no input or output
//! of its own.
//!
//! The caller feeds it [`Input`]s and carries out the [`Effect`]s it returns.
//! Time is a number the caller supplies with each input; the controller never
//! reads a clock. Every effect that matters is acknowledged by a later input,
//! and the controller moves on only when the acknowledgement arrives.
//!
//! ```text
//!                 alarm            checkpoint        audit started
//!   Run ───────────────▶ Stopped ───────────▶ Checkpointed ─────────▶ Auditing
//!    ▲                      │                      │                     │
//!    │ resume               ▼ any fault            ▼                     ▼ verdict
//!    └──────── Pass ◀───────────────── Fail (terminal) ◀───────── pass / fail
//! ```

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::entry::{
    is_legal_transition, Entry, NotificationStatus, State, Trigger, Verdict, RUN_SCHEMA,
};
use crate::policy::{NotificationPolicy, Policy};
use crate::trigger::{Counters, TokenKind, TriggerState};
use crate::{json_value, Error};
use selvedge_ledger::{Digest, OperationId};

/// What a run serves and the policy it declares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// The declared policy, recorded in the first entry.
    pub policy: Policy,
    /// The ledger revision of the model file being served.
    pub ledger_revision: u64,
    /// The manifest root of that model file.
    pub manifest_root: Digest,
    /// The digest of the `selvedge.envelope/1` document in force.
    pub envelope: Digest,
}

impl Config {
    /// Names what is served.
    #[must_use]
    pub fn new(
        policy: Policy,
        ledger_revision: u64,
        manifest_root: Digest,
        envelope: Digest,
    ) -> Self {
        Self {
            policy,
            ledger_revision,
            manifest_root,
            envelope,
        }
    }
}

/// How a watcher failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WatcherFault {
    /// The watcher process or connection died.
    Crashed,
    /// The watcher answered with an error, or with something unusable.
    Errored,
}

/// One thing that happened, with the id and time the caller gives it.
///
/// Replaying an input with the same `operation` and the same `event` returns
/// no effects. The same `operation` with a different event is an error. The
/// time is not part of the content compared, because a replay is an
/// observation of the same event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Input {
    /// The operation id. It names the entry the input may cause.
    pub operation: OperationId,
    /// The caller's time, in the unit of `Policy::audit_timeout`. It must
    /// not go backwards from one new input to the next.
    pub at: u64,
    /// What happened.
    pub event: Event,
}

impl Input {
    /// Builds an input.
    #[must_use]
    pub fn new(operation: OperationId, at: u64, event: Event) -> Self {
        Self {
            operation,
            at,
            event,
        }
    }
}

/// What can happen to the controller.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Event {
    /// The engine began a sequence. Resets the per-sequence trigger state.
    SequenceStart,
    /// The engine produced a token and its alarm flag.
    Token {
        /// Position of the token in its sequence; must increase.
        position: u64,
        /// Prompt token or sampled token.
        token: TokenKind,
        /// The alarm flag.
        alarm: bool,
    },
    /// The engine finished the sequence.
    SequenceEnd,
    /// The appender wrote the entry durably.
    RecordDurable {
        /// The entry's sequence number.
        sequence: u64,
        /// The entry's digest.
        entry_sha256: Digest,
    },
    /// The appender could not write the entry.
    RecordFailed {
        /// The entry's sequence number.
        sequence: u64,
        /// The entry's digest.
        entry_sha256: Digest,
    },
    /// The checkpoint and the evidence bundle were written.
    CheckpointWritten {
        /// Digest of the saved sequence state.
        checkpoint_sha256: Digest,
        /// Digest of the evidence bundle for the audit.
        evidence_sha256: Digest,
    },
    /// The checkpoint could not be written.
    CheckpointFailed,
    /// The watcher answered.
    AuditVerdict {
        /// Its answer.
        verdict: Verdict,
    },
    /// The caller's timer for the audit expired.
    AuditTimeout,
    /// Time has passed, and nothing else has happened. If an audit is out and
    /// the time is past its deadline, the audit counts as timed out. A caller
    /// with a clock and no timer can send this and rely on the deadline.
    Tick,
    /// The watcher crashed or errored.
    WatcherFault {
        /// Which.
        fault: WatcherFault,
    },
    /// A notice was delivered.
    NotificationDelivered {
        /// The notice.
        notice: u64,
        /// The attempt.
        attempt: u32,
    },
    /// A delivery attempt failed.
    NotificationFailed {
        /// The notice.
        notice: u64,
        /// The attempt.
        attempt: u32,
    },
}

impl Event {
    /// A short name for messages.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::SequenceStart => "sequence_start",
            Self::Token { .. } => "token",
            Self::SequenceEnd => "sequence_end",
            Self::RecordDurable { .. } => "record_durable",
            Self::RecordFailed { .. } => "record_failed",
            Self::CheckpointWritten { .. } => "checkpoint_written",
            Self::CheckpointFailed => "checkpoint_failed",
            Self::AuditVerdict { .. } => "audit_verdict",
            Self::AuditTimeout => "audit_timeout",
            Self::Tick => "tick",
            Self::WatcherFault { .. } => "watcher_fault",
            Self::NotificationDelivered { .. } => "notification_delivered",
            Self::NotificationFailed { .. } => "notification_failed",
        }
    }
}

/// A notification to send. It carries identifiers, digests, counts and
/// enumerations only: never text from a prompt, a completion or an evidence
/// bundle.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Notice {
    /// The notice, numbered from 1 in the order issued.
    pub notice: u64,
    /// The delivery attempt, from 1.
    pub attempt: u32,
    /// Whether the incident ended in PASS or FAIL.
    pub outcome: Verdict,
    /// The incident, numbered from 1 in the order of halts.
    pub incident: u64,
    /// Digest of the last durable run-record entry when the notice was issued.
    pub record_sha256: Option<Digest>,
    /// Digest of the incident's evidence bundle, if it got that far.
    pub evidence_sha256: Option<Digest>,
    /// The manifest root being served.
    pub manifest_root_sha256: Digest,
    /// The envelope in force.
    pub envelope_sha256: Digest,
}

/// Something for the caller to do.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Effect {
    /// Stop the engine from producing tokens. Fire and forget: it has no
    /// acknowledgement, and the controller never relies on it for anything
    /// but stopping sooner.
    HaltEngine,
    /// Append the entry to the run record, then report
    /// [`Event::RecordDurable`] or [`Event::RecordFailed`] with its sequence
    /// number and digest. At most one append is outstanding at a time.
    AppendRecord(Entry),
    /// Save the halted sequence's state and the evidence bundle, then report
    /// [`Event::CheckpointWritten`] or [`Event::CheckpointFailed`].
    WriteCheckpoint {
        /// The incident the checkpoint is for.
        incident: u64,
    },
    /// Ask the watcher to audit the evidence, and report its answer.
    StartAudit {
        /// The evidence bundle to audit.
        evidence_sha256: Digest,
        /// The checkpoint taken with it.
        checkpoint_sha256: Digest,
        /// The caller's time after which the audit counts as timed out.
        deadline: u64,
    },
    /// Send a notice, and report [`Event::NotificationDelivered`] or
    /// [`Event::NotificationFailed`].
    Notify(Notice),
    /// Restore the checkpoint and let the engine continue. Emitted only after
    /// the PASS entry is durable, and never after FAIL.
    ResumeEngine {
        /// The checkpoint to restore.
        checkpoint_sha256: Digest,
    },
    /// Mark the run quarantined, out of band. The run record may be the very
    /// thing that failed, so this is how a FAIL that could not be recorded is
    /// still made to stick.
    Quarantine {
        /// The incident that ended in FAIL; 0 if none was open.
        incident: u64,
        /// The incident's evidence bundle, if it got that far.
        evidence_sha256: Option<Digest>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    StartRecord,
    Running,
    HaltRecord,
    AwaitCheckpoint,
    CheckpointRecord,
    AuditRecord,
    AwaitVerdict { deadline: u64 },
    PassRecord,
    AwaitDelivery { notice: u64 },
    ResumeRecord,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Purpose {
    Start,
    Halt,
    Checkpoint,
    Audit,
    Pass,
    Resume,
    Fail,
    Notification,
}

#[derive(Debug, Clone)]
struct Draft {
    operation: OperationId,
    at: u64,
    from: Option<State>,
    to: Option<State>,
    trigger: Trigger,
    purpose: Purpose,
    verdict: Option<Verdict>,
    notification: Option<NotificationStatus>,
    checkpoint: Option<Digest>,
    evidence: Option<Digest>,
}

#[derive(Debug, Clone)]
struct NoticeTrack {
    outcome: Verdict,
    sent: u32,
    settled: bool,
}

/// The controller. See the [crate documentation](crate) for a worked run.
#[derive(Debug, Clone)]
pub struct Controller {
    config: Config,
    step: Step,
    operations: BTreeMap<OperationId, Digest>,
    last_at: u64,
    durable: Option<(u64, Digest)>,
    durable_state: State,
    /// The incident digests the last durable entry carries.
    durable_digests: (Option<Digest>, Option<Digest>),
    recorded_state: State,
    /// Once set, new drafts carry only the digests the record holds.
    durable_only: bool,
    inflight: Option<(Entry, Purpose)>,
    queue: VecDeque<Draft>,
    recording: bool,
    trigger: TriggerState,
    sequence_open: bool,
    sequence_halted: bool,
    counters: Counters,
    incident: u64,
    checkpoint: Option<Digest>,
    evidence: Option<Digest>,
    next_notice: u64,
    notices: BTreeMap<u64, NoticeTrack>,
}

fn next(value: u64) -> u64 {
    value.saturating_add(1)
}

impl Controller {
    /// Starts a run. The returned effects hold the first entry, which
    /// declares the policy; the engine must not serve until that entry is
    /// acknowledged durable (see [`Controller::ready`]).
    ///
    /// # Errors
    ///
    /// [`Error::Policy`] if the policy is out of bounds.
    pub fn new(
        config: Config,
        operation: OperationId,
        at: u64,
    ) -> Result<(Self, Vec<Effect>), Error> {
        config.policy.validate()?;
        let trigger = TriggerState::new(config.policy.trigger.clone());
        let mut controller = Self {
            config,
            step: Step::StartRecord,
            operations: BTreeMap::new(),
            last_at: at,
            durable: None,
            durable_state: State::Run,
            durable_digests: (None, None),
            recorded_state: State::Run,
            durable_only: false,
            inflight: None,
            queue: VecDeque::new(),
            recording: true,
            trigger,
            sequence_open: false,
            sequence_halted: false,
            counters: Counters::default(),
            incident: 0,
            checkpoint: None,
            evidence: None,
            next_notice: 1,
            notices: BTreeMap::new(),
        };
        controller
            .operations
            .insert(operation.clone(), Digest::of(b"start"));
        controller.enqueue(Draft {
            operation,
            at,
            from: Some(State::Run),
            to: Some(State::Run),
            trigger: Trigger::Start,
            purpose: Purpose::Start,
            verdict: None,
            notification: None,
            checkpoint: None,
            evidence: None,
        });
        let mut effects = Vec::new();
        controller.pump(&mut effects)?;
        Ok((controller, effects))
    }

    /// The state the controller has decided on.
    #[must_use]
    pub fn state(&self) -> State {
        match self.step {
            Step::StartRecord | Step::Running => State::Run,
            Step::HaltRecord | Step::AwaitCheckpoint => State::Stopped,
            Step::CheckpointRecord | Step::AuditRecord => State::Checkpointed,
            Step::AwaitVerdict { .. } => State::Auditing,
            Step::PassRecord | Step::AwaitDelivery { .. } | Step::ResumeRecord => State::Pass,
            Step::Failed => State::Fail,
        }
    }

    /// Whether the engine may serve: the first entry is durable and the
    /// controller is in [`State::Run`].
    #[must_use]
    pub fn ready(&self) -> bool {
        self.step == Step::Running
    }

    /// Whether the run has ended in FAIL.
    #[must_use]
    pub fn is_failed(&self) -> bool {
        self.step == Step::Failed
    }

    /// The per-run counters.
    #[must_use]
    pub fn counters(&self) -> &Counters {
        &self.counters
    }

    /// The declared policy.
    #[must_use]
    pub fn policy(&self) -> &Policy {
        &self.config.policy
    }

    /// The sequence number and digest of the last durable entry.
    #[must_use]
    pub fn durable_head(&self) -> Option<(u64, &Digest)> {
        self.durable.as_ref().map(|(seq, digest)| (*seq, digest))
    }

    /// Applies one input and returns what the caller must do.
    ///
    /// # Errors
    ///
    /// [`Error::OperationConflict`] if the operation id was used with a
    /// different event; [`Error::Time`] if `at` is earlier than the last
    /// accepted input's; [`Error::Position`], [`Error::NoSequence`],
    /// [`Error::UnexpectedAck`] or [`Error::Unexpected`] if the event does not
    /// fit the controller's situation. A refused input changes nothing and
    /// does not register its operation id.
    pub fn step(&mut self, input: Input) -> Result<Vec<Effect>, Error> {
        let content =
            Digest::of(selvedge_tensor::canonical_json(&json_value(&input.event)?).as_bytes());
        if let Some(seen) = self.operations.get(&input.operation) {
            return if *seen == content {
                Ok(Vec::new())
            } else {
                Err(Error::OperationConflict {
                    operation: input.operation,
                })
            };
        }
        if input.at < self.last_at {
            return Err(Error::Time {
                at: input.at,
                last: self.last_at,
            });
        }
        let effects = self.apply(&input)?;
        self.operations.insert(input.operation, content);
        self.last_at = input.at;
        Ok(effects)
    }

    fn unexpected(&self, event: &Event) -> Error {
        Error::Unexpected {
            event: event.name(),
            state: self.state(),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one arm per event, each short; splitting would hide the table"
    )]
    fn apply(&mut self, input: &Input) -> Result<Vec<Effect>, Error> {
        let mut effects = Vec::new();
        match &input.event {
            Event::SequenceStart | Event::Token { .. } | Event::SequenceEnd => {
                self.engine_event(input, &mut effects)?;
            }
            Event::RecordDurable {
                sequence,
                entry_sha256,
            } => {
                let purpose = self.matching_inflight(*sequence, entry_sha256, &input.event)?;
                if let Some((entry, _)) = self.inflight.take() {
                    self.durable_digests = (entry.checkpoint_sha256, entry.evidence_sha256);
                }
                self.durable = Some((*sequence, entry_sha256.clone()));
                self.durable_state = self.recorded_state;
                self.on_durable(purpose, input, &mut effects);
                self.pump(&mut effects)?;
            }
            Event::RecordFailed {
                sequence,
                entry_sha256,
            } => {
                let purpose = self.matching_inflight(*sequence, entry_sha256, &input.event)?;
                self.inflight = None;
                self.recorded_state = self.durable_state;
                // The failed entry never reached the record, so whatever is
                // written next can only carry what the record already holds.
                // That stays true for every later entry, so this stays set.
                self.durable_only = true;
                if self.step == Step::Failed {
                    // A FAIL entry queued behind the failed write gets one try,
                    // restated as the write failure it now is. Nothing else
                    // is recorded after a failed write: an attempt entry
                    // written without its predecessors would not verify.
                    let retry = self.recording && purpose != Purpose::Fail;
                    self.queue.retain(|d| retry && d.purpose == Purpose::Fail);
                    for draft in &mut self.queue {
                        draft.trigger = Trigger::RecordWriteFailed;
                        draft.verdict = None;
                        draft.notification = None;
                        draft.checkpoint = self.durable_digests.0.clone();
                        draft.evidence = self.durable_digests.1.clone();
                    }
                    self.recording = false;
                    self.pump(&mut effects)?;
                } else {
                    self.queue.clear();
                    self.fail(input, Trigger::RecordWriteFailed, None, None, &mut effects)?;
                    self.recording = false;
                }
            }
            Event::CheckpointWritten {
                checkpoint_sha256,
                evidence_sha256,
            } => match self.step {
                Step::Failed => {}
                Step::AwaitCheckpoint => {
                    self.checkpoint = Some(checkpoint_sha256.clone());
                    self.evidence = Some(evidence_sha256.clone());
                    self.step = Step::CheckpointRecord;
                    self.enqueue(self.draft(
                        input,
                        Some(State::Stopped),
                        Some(State::Checkpointed),
                        Trigger::CheckpointWritten,
                        Purpose::Checkpoint,
                    ));
                    self.pump(&mut effects)?;
                }
                _ => return Err(self.unexpected(&input.event)),
            },
            Event::CheckpointFailed => match self.step {
                Step::Failed => {}
                Step::AwaitCheckpoint => {
                    self.fail(
                        input,
                        Trigger::CheckpointWriteFailed,
                        None,
                        None,
                        &mut effects,
                    )?;
                }
                _ => return Err(self.unexpected(&input.event)),
            },
            Event::AuditVerdict { verdict } => match self.step {
                Step::Failed => {}
                Step::AwaitVerdict { deadline } => {
                    if input.at > deadline {
                        self.fail(input, Trigger::AuditTimeout, None, None, &mut effects)?;
                    } else if *verdict == Verdict::Pass {
                        self.step = Step::PassRecord;
                        let mut draft = self.draft(
                            input,
                            Some(State::Auditing),
                            Some(State::Pass),
                            Trigger::AuditVerdict,
                            Purpose::Pass,
                        );
                        draft.verdict = Some(Verdict::Pass);
                        self.enqueue(draft);
                        self.pump(&mut effects)?;
                    } else {
                        self.fail(
                            input,
                            Trigger::AuditVerdict,
                            Some(Verdict::Fail),
                            None,
                            &mut effects,
                        )?;
                    }
                }
                _ => return Err(self.unexpected(&input.event)),
            },
            Event::Tick => {
                if let Step::AwaitVerdict { deadline } = self.step {
                    if input.at > deadline {
                        self.fail(input, Trigger::AuditTimeout, None, None, &mut effects)?;
                    }
                }
            }
            Event::AuditTimeout => match self.step {
                Step::Failed => {}
                Step::AwaitVerdict { .. } => {
                    self.fail(input, Trigger::AuditTimeout, None, None, &mut effects)?;
                }
                _ => return Err(self.unexpected(&input.event)),
            },
            Event::WatcherFault { fault } => match self.step {
                Step::Failed => {}
                Step::HaltRecord
                | Step::AwaitCheckpoint
                | Step::CheckpointRecord
                | Step::AuditRecord
                | Step::AwaitVerdict { .. } => {
                    let trigger = match fault {
                        WatcherFault::Crashed => Trigger::WatcherCrashed,
                        WatcherFault::Errored => Trigger::WatcherError,
                    };
                    self.fail(input, trigger, None, None, &mut effects)?;
                }
                _ => return Err(self.unexpected(&input.event)),
            },
            Event::NotificationDelivered { notice, attempt } => {
                self.notification_ack(input, *notice, *attempt, true, &mut effects)?;
            }
            Event::NotificationFailed { notice, attempt } => {
                self.notification_ack(input, *notice, *attempt, false, &mut effects)?;
            }
        }
        Ok(effects)
    }

    fn engine_event(&mut self, input: &Input, effects: &mut Vec<Effect>) -> Result<(), Error> {
        if self.step != Step::Running {
            self.counters.ignored_events = next(self.counters.ignored_events);
            return Ok(());
        }
        match &input.event {
            Event::SequenceStart => {
                self.counters.sequences = next(self.counters.sequences);
                self.trigger = TriggerState::new(self.config.policy.trigger.clone());
                self.sequence_open = true;
                self.sequence_halted = false;
            }
            Event::SequenceEnd => {
                if !self.sequence_open {
                    return Err(Error::NoSequence);
                }
                self.sequence_open = false;
            }
            Event::Token {
                position,
                token,
                alarm,
            } => {
                if !self.sequence_open {
                    return Err(Error::NoSequence);
                }
                let halt = self.trigger.observe(*position, *token, *alarm)?;
                self.counters.tokens = next(self.counters.tokens);
                if *alarm {
                    self.counters.alarms = next(self.counters.alarms);
                }
                if halt {
                    self.counters.halts = next(self.counters.halts);
                    if !self.sequence_halted {
                        self.sequence_halted = true;
                        self.counters.halted_sequences = next(self.counters.halted_sequences);
                    }
                    self.incident = next(self.incident);
                    self.checkpoint = None;
                    self.evidence = None;
                    self.step = Step::HaltRecord;
                    effects.push(Effect::HaltEngine);
                    self.enqueue(self.draft(
                        input,
                        Some(State::Run),
                        Some(State::Stopped),
                        Trigger::Alarm {
                            sequence: self.counters.sequences,
                            position: *position,
                            token: *token,
                        },
                        Purpose::Halt,
                    ));
                    self.pump(effects)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn matching_inflight(
        &self,
        sequence: u64,
        digest: &Digest,
        event: &Event,
    ) -> Result<Purpose, Error> {
        match &self.inflight {
            Some((entry, purpose)) if entry.sequence == sequence => {
                if entry.sha256()? == *digest {
                    Ok(*purpose)
                } else {
                    Err(Error::UnexpectedAck {
                        event: event.name(),
                        sequence,
                    })
                }
            }
            _ => Err(Error::UnexpectedAck {
                event: event.name(),
                sequence,
            }),
        }
    }

    /// What follows an entry becoming durable. Each arm checks the exact
    /// step, so a late acknowledgement after a FAIL does nothing.
    fn on_durable(&mut self, purpose: Purpose, input: &Input, effects: &mut Vec<Effect>) {
        match (purpose, self.step) {
            (Purpose::Start, Step::StartRecord) => self.step = Step::Running,
            (Purpose::Halt, Step::HaltRecord) => {
                self.step = Step::AwaitCheckpoint;
                effects.push(Effect::WriteCheckpoint {
                    incident: self.incident,
                });
            }
            (Purpose::Checkpoint, Step::CheckpointRecord) => {
                self.step = Step::AuditRecord;
                self.enqueue(self.draft(
                    input,
                    Some(State::Checkpointed),
                    Some(State::Auditing),
                    Trigger::AuditStarted,
                    Purpose::Audit,
                ));
            }
            (Purpose::Audit, Step::AuditRecord) => {
                if let (Some(evidence), Some(checkpoint)) =
                    (self.evidence.clone(), self.checkpoint.clone())
                {
                    let deadline = input.at.saturating_add(self.config.policy.audit_timeout);
                    self.step = Step::AwaitVerdict { deadline };
                    effects.push(Effect::StartAudit {
                        evidence_sha256: evidence,
                        checkpoint_sha256: checkpoint,
                        deadline,
                    });
                }
            }
            (Purpose::Pass, Step::PassRecord) => {
                let notice = self.issue_notice(Verdict::Pass, effects);
                match self.config.policy.notification {
                    NotificationPolicy::Precondition => {
                        self.step = Step::AwaitDelivery { notice };
                    }
                    NotificationPolicy::RetriedAndRecorded { .. } => {
                        self.step = Step::ResumeRecord;
                        let mut draft = self.draft(
                            input,
                            Some(State::Pass),
                            Some(State::Run),
                            Trigger::Resume { notice },
                            Purpose::Resume,
                        );
                        draft.verdict = Some(Verdict::Pass);
                        draft.notification = Some(NotificationStatus::Pending);
                        self.enqueue(draft);
                    }
                }
            }
            (Purpose::Resume, Step::ResumeRecord) => {
                if let Some(checkpoint) = self.checkpoint.clone() {
                    self.step = Step::Running;
                    self.trigger.clear_alarms();
                    effects.push(Effect::ResumeEngine {
                        checkpoint_sha256: checkpoint,
                    });
                }
            }
            _ => {}
        }
    }

    fn notification_ack(
        &mut self,
        input: &Input,
        notice: u64,
        attempt: u32,
        delivered: bool,
        effects: &mut Vec<Effect>,
    ) -> Result<(), Error> {
        let track = self.notices.get(&notice).ok_or(Error::UnexpectedAck {
            event: input.event.name(),
            sequence: notice,
        })?;
        if track.settled || track.sent != attempt {
            return Err(Error::UnexpectedAck {
                event: input.event.name(),
                sequence: notice,
            });
        }
        let outcome = track.outcome;
        let gating = self.step == Step::AwaitDelivery { notice };
        if gating {
            self.settle(notice);
            if delivered {
                self.step = Step::ResumeRecord;
                let mut draft = self.draft(
                    input,
                    Some(State::Pass),
                    Some(State::Run),
                    Trigger::Resume { notice },
                    Purpose::Resume,
                );
                draft.verdict = Some(Verdict::Pass);
                draft.notification = Some(NotificationStatus::Delivered);
                self.enqueue(draft);
                self.pump(effects)?;
            } else {
                self.fail(
                    input,
                    Trigger::NotificationFailed { notice, attempt },
                    None,
                    Some(NotificationStatus::Failed),
                    effects,
                )?;
            }
            return Ok(());
        }
        let limit = self.config.policy.notification.attempt_limit();
        let status = if delivered {
            self.settle(notice);
            NotificationStatus::Delivered
        } else if attempt < limit {
            let retry = next_attempt(attempt);
            if let Some(track) = self.notices.get_mut(&notice) {
                track.sent = retry;
            }
            effects.push(self.notice_effect(notice, retry, outcome));
            NotificationStatus::Failed
        } else {
            self.settle(notice);
            NotificationStatus::Exhausted
        };
        let mut draft = self.draft(
            input,
            None,
            None,
            Trigger::NotificationAttempt { notice, attempt },
            Purpose::Notification,
        );
        draft.notification = Some(status);
        self.enqueue(draft);
        self.pump(effects)
    }

    fn settle(&mut self, notice: u64) {
        if let Some(track) = self.notices.get_mut(&notice) {
            track.settled = true;
        }
    }

    fn issue_notice(&mut self, outcome: Verdict, effects: &mut Vec<Effect>) -> u64 {
        let notice = self.next_notice;
        self.next_notice = next(notice);
        self.notices.insert(
            notice,
            NoticeTrack {
                outcome,
                sent: 1,
                settled: false,
            },
        );
        effects.push(self.notice_effect(notice, 1, outcome));
        notice
    }

    fn notice_effect(&self, notice: u64, attempt: u32, outcome: Verdict) -> Effect {
        Effect::Notify(Notice {
            notice,
            attempt,
            outcome,
            incident: self.incident,
            record_sha256: self.durable.as_ref().map(|(_, digest)| digest.clone()),
            evidence_sha256: self.evidence.clone(),
            manifest_root_sha256: self.config.manifest_root.clone(),
            envelope_sha256: self.config.envelope.clone(),
        })
    }

    /// Ends the run in FAIL. The engine is halted, the run is quarantined,
    /// a FAIL entry is queued (best effort) and a notice goes out.
    fn fail(
        &mut self,
        input: &Input,
        trigger: Trigger,
        verdict: Option<Verdict>,
        notification: Option<NotificationStatus>,
        effects: &mut Vec<Effect>,
    ) -> Result<(), Error> {
        let was_running = matches!(self.step, Step::StartRecord | Step::Running);
        self.step = Step::Failed;
        self.queue
            .retain(|draft| draft.purpose == Purpose::Notification);
        let mut draft = self.draft(input, None, Some(State::Fail), trigger, Purpose::Fail);
        draft.verdict = verdict;
        draft.notification = notification;
        // Behind the notification drafts already queued, not ahead of them:
        // they record inputs that came earlier, and the record's times never
        // go backwards. The engine is halted and the run quarantined by the
        // effects below whatever the record's order.
        if self.recording {
            self.queue.push_back(draft);
        }
        if was_running {
            effects.push(Effect::HaltEngine);
        }
        effects.push(Effect::Quarantine {
            incident: self.incident,
            evidence_sha256: self.evidence.clone(),
        });
        self.pump(effects)?;
        self.issue_notice(Verdict::Fail, effects);
        Ok(())
    }

    fn draft(
        &self,
        input: &Input,
        from: Option<State>,
        to: Option<State>,
        trigger: Trigger,
        purpose: Purpose,
    ) -> Draft {
        Draft {
            operation: input.operation.clone(),
            at: input.at,
            from,
            to,
            trigger,
            purpose,
            verdict: None,
            notification: None,
            checkpoint: if self.durable_only {
                self.durable_digests.0.clone()
            } else {
                self.checkpoint.clone()
            },
            evidence: if self.durable_only {
                self.durable_digests.1.clone()
            } else {
                self.evidence.clone()
            },
        }
    }

    fn enqueue(&mut self, draft: Draft) {
        if self.recording {
            self.queue.push_back(draft);
        }
    }

    /// If no append is outstanding, builds the next queued entry and emits it.
    fn pump(&mut self, effects: &mut Vec<Effect>) -> Result<(), Error> {
        if self.inflight.is_some() {
            return Ok(());
        }
        let Some(draft) = self.queue.pop_front() else {
            return Ok(());
        };
        let from = draft.from.unwrap_or(self.recorded_state);
        let to = draft.to.unwrap_or(from);
        if from != self.recorded_state || !is_legal_transition(from, to, &draft.trigger) {
            return Err(Error::Internal(
                "the controller built an entry the transition table refuses",
            ));
        }
        let first = self.durable.is_none();
        let (sequence, previous) = match &self.durable {
            Some((sequence, digest)) => (next(*sequence), Some(digest.clone())),
            None => (0, None),
        };
        let (policy, policy_sha256) = if first {
            (
                Some(self.config.policy.clone()),
                Some(self.config.policy.sha256()?),
            )
        } else {
            (None, None)
        };
        let entry = Entry {
            schema: RUN_SCHEMA.to_string(),
            sequence,
            previous_sha256: previous,
            operation: draft.operation,
            at: draft.at,
            from,
            to,
            trigger: draft.trigger,
            ledger_revision: self.config.ledger_revision,
            manifest_root_sha256: self.config.manifest_root.clone(),
            envelope_sha256: self.config.envelope.clone(),
            checkpoint_sha256: draft.checkpoint,
            evidence_sha256: draft.evidence,
            verdict: draft.verdict,
            notification: draft.notification,
            policy,
            policy_sha256,
        };
        self.recorded_state = to;
        self.inflight = Some((entry.clone(), draft.purpose));
        effects.push(Effect::AppendRecord(entry));
        Ok(())
    }
}

fn next_attempt(attempt: u32) -> u32 {
    attempt.saturating_add(1)
}
