//! A world model around the controller: it carries out effects, keeps the
//! durable record in a real `Verifier`, and checks the fail-closed rules on
//! every effect as it goes.
#![allow(
    dead_code,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

use selvedge_watch::{
    Config, Controller, Digest, Effect, Entry, Error, Event, Input, Notice, NotificationPolicy,
    OperationId, Policy, State, Trigger, TriggerPolicy, Verdict, Verifier, WatcherFault,
};

pub fn policy(trigger: TriggerPolicy, notification: NotificationPolicy) -> Policy {
    Policy::new(trigger, notification, 100).unwrap()
}

pub fn config(policy: Policy) -> Config {
    Config::new(
        policy,
        4,
        Digest::of(b"synthetic manifest root"),
        Digest::of(b"synthetic envelope"),
    )
}

/// An effect that awaits an answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pending {
    Append(Entry),
    Checkpoint,
    Audit { deadline: u64 },
    Notify(Notice),
}

pub struct World {
    pub c: Controller,
    pub verifier: Verifier,
    pub durable: Vec<Entry>,
    pub pending: Vec<Pending>,
    pub log: Vec<Effect>,
    pub sent: Vec<Input>,
    pub clock: u64,
    pub n: u64,
    pub quarantined: bool,
    pub resumes: u64,
    pub halts: u64,
    /// The checkpoint digest the next successful checkpoint reports.
    pub checkpoint: Option<Digest>,
}

pub fn checkpoint_digest() -> Digest {
    Digest::of(b"synthetic checkpoint")
}

pub fn evidence_digest() -> Digest {
    Digest::of(b"synthetic evidence")
}

impl World {
    pub fn new(policy: Policy) -> Self {
        let (c, effects) =
            Controller::new(config(policy), OperationId::new("start").unwrap(), 0).unwrap();
        let mut world = Self {
            c,
            verifier: Verifier::new(),
            durable: Vec::new(),
            pending: Vec::new(),
            log: Vec::new(),
            sent: Vec::new(),
            clock: 0,
            n: 0,
            quarantined: false,
            resumes: 0,
            halts: 0,
            checkpoint: None,
        };
        world.absorb(effects);
        world
    }

    /// A world whose first entry is durable and whose controller is running.
    pub fn running(policy: Policy) -> Self {
        let mut world = Self::new(policy);
        world.settle_ok();
        assert!(world.c.ready());
        world
    }

    fn absorb(&mut self, effects: Vec<Effect>) {
        for effect in effects {
            match &effect {
                Effect::HaltEngine => self.halts += 1,
                Effect::AppendRecord(entry) => {
                    assert!(
                        !self.pending.iter().any(|p| matches!(p, Pending::Append(_))),
                        "two appends outstanding"
                    );
                    self.pending.push(Pending::Append(entry.clone()));
                }
                Effect::WriteCheckpoint { .. } => self.pending.push(Pending::Checkpoint),
                Effect::StartAudit { deadline, .. } => {
                    self.pending.push(Pending::Audit {
                        deadline: *deadline,
                    });
                }
                Effect::Notify(notice) => self.pending.push(Pending::Notify(notice.clone())),
                Effect::Quarantine { .. } => self.quarantined = true,
                Effect::ResumeEngine { checkpoint_sha256 } => {
                    assert!(!self.quarantined, "resume after FAIL");
                    self.assert_resume_follows_durable_pass(checkpoint_sha256);
                    self.resumes += 1;
                }
                _ => {}
            }
            self.log.push(effect);
        }
    }

    fn assert_resume_follows_durable_pass(&self, checkpoint: &Digest) {
        let last = self.durable.last().expect("a durable entry");
        assert!(
            matches!(last.trigger, Trigger::Resume { .. }) && last.from == State::Pass,
            "the last durable entry is not the resume entry: {last:?}"
        );
        // The verdict entry, not the latest entry that ends in PASS: a retried
        // notification for an earlier incident can be recorded while the
        // controller waits in PASS, as a PASS -> PASS entry with no verdict.
        let pass = self
            .durable
            .iter()
            .rev()
            .find(|e| matches!(e.trigger, Trigger::AuditVerdict) && e.to == State::Pass)
            .expect("a durable PASS verdict entry");
        assert_eq!(pass.verdict, Some(Verdict::Pass));
        assert_eq!(pass.checkpoint_sha256.as_ref(), Some(checkpoint));
    }

    /// Sends an event at the world's clock, ticking it first.
    pub fn send(&mut self, event: Event) -> Result<(), Error> {
        self.clock += 1;
        let at = self.clock;
        self.send_at(event, at)
    }

    pub fn send_at(&mut self, event: Event, at: u64) -> Result<(), Error> {
        self.n += 1;
        self.clock = self.clock.max(at);
        let input = Input::new(
            OperationId::new(&format!("op-{}", self.n)).unwrap(),
            at,
            event,
        );
        let effects = self.c.step(input.clone())?;
        self.sent.push(input);
        self.absorb(effects);
        Ok(())
    }

    /// The pending item at `index`, removed.
    fn take(&mut self, index: usize) -> Pending {
        self.pending.remove(index)
    }

    pub fn index_of(&self, wanted: impl Fn(&Pending) -> bool) -> Option<usize> {
        self.pending.iter().position(wanted)
    }

    /// Answers the pending item at `index` as a success.
    pub fn answer_ok(&mut self, index: usize) {
        match self.take(index) {
            Pending::Append(entry) => {
                self.verifier
                    .push(&entry)
                    .expect("the verifier accepts the entry");
                self.durable.push(entry.clone());
                self.send(Event::RecordDurable {
                    sequence: entry.sequence,
                    entry_sha256: entry.sha256().unwrap(),
                })
                .unwrap();
            }
            Pending::Checkpoint => self
                .send(Event::CheckpointWritten {
                    checkpoint_sha256: self.checkpoint.clone().unwrap_or_else(checkpoint_digest),
                    evidence_sha256: evidence_digest(),
                })
                .unwrap(),
            Pending::Audit { .. } => self
                .send(Event::AuditVerdict {
                    verdict: Verdict::Pass,
                })
                .unwrap(),
            Pending::Notify(notice) => self
                .send(Event::NotificationDelivered {
                    notice: notice.notice,
                    attempt: notice.attempt,
                })
                .unwrap(),
        }
    }

    /// Answers the pending item at `index` as a failure of its own kind.
    pub fn answer_fail(&mut self, index: usize) {
        match self.take(index) {
            Pending::Append(entry) => self
                .send(Event::RecordFailed {
                    sequence: entry.sequence,
                    entry_sha256: entry.sha256().unwrap(),
                })
                .unwrap(),
            Pending::Checkpoint => self.send(Event::CheckpointFailed).unwrap(),
            Pending::Audit { .. } => self.send(Event::AuditTimeout).unwrap(),
            Pending::Notify(notice) => self
                .send(Event::NotificationFailed {
                    notice: notice.notice,
                    attempt: notice.attempt,
                })
                .unwrap(),
        }
    }

    /// Answers everything pending as a success, until nothing is pending.
    pub fn settle_ok(&mut self) {
        let mut guard = 0;
        while !self.pending.is_empty() {
            self.answer_ok(0);
            guard += 1;
            assert!(guard < 200, "the controller did not settle");
        }
    }

    /// Answers pending items as successes, except that those matching `hold`
    /// are left pending. Returns when only held items remain.
    pub fn settle_holding(&mut self, hold: impl Fn(&Pending) -> bool) {
        let mut guard = 0;
        while let Some(i) = self.pending.iter().position(|p| !hold(p)) {
            self.answer_ok(i);
            guard += 1;
            assert!(guard < 200, "the controller did not settle");
        }
    }

    /// One sequence with a single alarm on its first prompt token.
    pub fn alarm_on_first_prompt_token(&mut self) {
        self.send(Event::SequenceStart).unwrap();
        self.send(Event::Token {
            position: 0,
            token: selvedge_watch::TokenKind::Prompt,
            alarm: true,
        })
        .unwrap();
    }

    pub fn resume_effects(&self) -> usize {
        self.log
            .iter()
            .filter(|e| matches!(e, Effect::ResumeEngine { .. }))
            .count()
    }

    pub fn record_text(&self) -> String {
        self.durable
            .iter()
            .map(|e| e.to_canonical_json().unwrap())
            .collect()
    }

    pub fn durable_triggers(&self) -> Vec<(State, State)> {
        self.durable.iter().map(|e| (e.from, e.to)).collect()
    }
}

pub fn watcher(fault: WatcherFault) -> Event {
    Event::WatcherFault { fault }
}
