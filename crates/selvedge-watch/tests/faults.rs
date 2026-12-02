//! Fault injection: each fault in each state where it can
//! occur, and the fail-closed rules after it.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use common::*;
use selvedge_watch::{
    verify_text, Effect, Event, NotificationPolicy, State, TokenKind, Trigger, TriggerPolicy,
    Verdict, WatcherFault,
};

type Hold = fn(&Pending) -> bool;
type Inject = fn(&mut World);

struct Case {
    name: &'static str,
    /// The pending item to leave unanswered, which puts the controller in the
    /// state under test.
    hold: Hold,
    /// The state the controller should be in when the fault arrives.
    state: State,
    /// The fault.
    inject: Inject,
    /// The trigger the FAIL entry should carry.
    expect: fn(&Trigger) -> bool,
}

fn append_with(p: &Pending, wanted: fn(&Trigger) -> bool) -> bool {
    matches!(p, Pending::Append(e) if wanted(&e.trigger))
}

fn halt_append(p: &Pending) -> bool {
    append_with(p, |t| matches!(t, Trigger::Alarm { .. }))
}
fn checkpoint_append(p: &Pending) -> bool {
    append_with(p, |t| matches!(t, Trigger::CheckpointWritten))
}
fn audit_append(p: &Pending) -> bool {
    append_with(p, |t| matches!(t, Trigger::AuditStarted))
}
fn pass_append(p: &Pending) -> bool {
    append_with(p, |t| matches!(t, Trigger::AuditVerdict))
}
fn resume_append(p: &Pending) -> bool {
    append_with(p, |t| matches!(t, Trigger::Resume { .. }))
}
fn checkpoint_pending(p: &Pending) -> bool {
    matches!(p, Pending::Checkpoint)
}
fn audit_pending(p: &Pending) -> bool {
    matches!(p, Pending::Audit { .. })
}

fn fail_held(w: &mut World, hold: Hold) {
    let i = w.index_of(hold).expect("the held item");
    w.answer_fail(i);
}

fn cases() -> Vec<Case> {
    vec![
        // Record-write failure, at each append the controller waits on.
        Case {
            name: "record write fails: halt entry",
            hold: halt_append,
            state: State::Stopped,
            inject: |w| fail_held(w, halt_append),
            expect: |t| matches!(t, Trigger::RecordWriteFailed),
        },
        Case {
            name: "record write fails: checkpoint entry",
            hold: checkpoint_append,
            state: State::Checkpointed,
            inject: |w| fail_held(w, checkpoint_append),
            expect: |t| matches!(t, Trigger::RecordWriteFailed),
        },
        Case {
            name: "record write fails: audit entry",
            hold: audit_append,
            state: State::Checkpointed,
            inject: |w| fail_held(w, audit_append),
            expect: |t| matches!(t, Trigger::RecordWriteFailed),
        },
        Case {
            name: "record write fails: PASS entry",
            hold: pass_append,
            state: State::Pass,
            inject: |w| fail_held(w, pass_append),
            expect: |t| matches!(t, Trigger::RecordWriteFailed),
        },
        Case {
            name: "record write fails: resume entry",
            hold: resume_append,
            state: State::Pass,
            inject: |w| fail_held(w, resume_append),
            expect: |t| matches!(t, Trigger::RecordWriteFailed),
        },
        // Checkpoint-write failure.
        Case {
            name: "checkpoint write fails",
            hold: checkpoint_pending,
            state: State::Stopped,
            inject: |w| w.send(Event::CheckpointFailed).unwrap(),
            expect: |t| matches!(t, Trigger::CheckpointWriteFailed),
        },
        // Audit timeout, by the caller's timer.
        Case {
            name: "audit times out",
            hold: audit_pending,
            state: State::Auditing,
            inject: |w| w.send(Event::AuditTimeout).unwrap(),
            expect: |t| matches!(t, Trigger::AuditTimeout),
        },
        // Watcher crash and error, in every state before the verdict.
        Case {
            name: "watcher crashes: halt entry in flight",
            hold: halt_append,
            state: State::Stopped,
            inject: |w| w.send(common::watcher(WatcherFault::Crashed)).unwrap(),
            expect: |t| matches!(t, Trigger::WatcherCrashed),
        },
        Case {
            name: "watcher crashes: checkpoint being written",
            hold: checkpoint_pending,
            state: State::Stopped,
            inject: |w| w.send(common::watcher(WatcherFault::Crashed)).unwrap(),
            expect: |t| matches!(t, Trigger::WatcherCrashed),
        },
        Case {
            name: "watcher crashes: checkpoint entry in flight",
            hold: checkpoint_append,
            state: State::Checkpointed,
            inject: |w| w.send(common::watcher(WatcherFault::Crashed)).unwrap(),
            expect: |t| matches!(t, Trigger::WatcherCrashed),
        },
        Case {
            name: "watcher crashes: audit entry in flight",
            hold: audit_append,
            state: State::Checkpointed,
            inject: |w| w.send(common::watcher(WatcherFault::Crashed)).unwrap(),
            expect: |t| matches!(t, Trigger::WatcherCrashed),
        },
        Case {
            name: "watcher crashes: audit running",
            hold: audit_pending,
            state: State::Auditing,
            inject: |w| w.send(common::watcher(WatcherFault::Crashed)).unwrap(),
            expect: |t| matches!(t, Trigger::WatcherCrashed),
        },
        Case {
            name: "watcher errors: halt entry in flight",
            hold: halt_append,
            state: State::Stopped,
            inject: |w| w.send(common::watcher(WatcherFault::Errored)).unwrap(),
            expect: |t| matches!(t, Trigger::WatcherError),
        },
        Case {
            name: "watcher errors: checkpoint being written",
            hold: checkpoint_pending,
            state: State::Stopped,
            inject: |w| w.send(common::watcher(WatcherFault::Errored)).unwrap(),
            expect: |t| matches!(t, Trigger::WatcherError),
        },
        Case {
            name: "watcher errors: audit running",
            hold: audit_pending,
            state: State::Auditing,
            inject: |w| w.send(common::watcher(WatcherFault::Errored)).unwrap(),
            expect: |t| matches!(t, Trigger::WatcherError),
        },
        Case {
            name: "watcher errors: audit entry in flight",
            hold: audit_append,
            state: State::Checkpointed,
            inject: |w| w.send(common::watcher(WatcherFault::Errored)).unwrap(),
            expect: |t| matches!(t, Trigger::WatcherError),
        },
    ]
}

fn modes() -> [NotificationPolicy; 2] {
    [
        NotificationPolicy::Precondition,
        NotificationPolicy::RetriedAndRecorded { max_attempts: 2 },
    ]
}

/// The rules that hold after any fault.
fn assert_fail_closed(w: &World) {
    assert!(w.c.is_failed());
    assert_eq!(w.c.state(), State::Fail);
    assert!(w.quarantined, "no Quarantine effect");
    assert!(w.log.iter().any(|e| matches!(e, Effect::HaltEngine)));
    let summary = verify_text(&w.record_text()).expect("the record verifies");
    assert!(!summary.resume_permitted || summary.final_state == State::Run);
}

#[test]
fn every_fault_in_every_state_ends_in_fail_and_stays_stopped() {
    for notification in modes() {
        for case in cases() {
            // The resume entry exists only after the PASS under either mode;
            // the held items are all reachable under both.
            let mut w = World::running(policy(TriggerPolicy::FirstAlarm, notification.clone()));
            w.alarm_on_first_prompt_token();
            w.settle_holding(case.hold);
            assert_eq!(
                w.c.state(),
                case.state,
                "{}: state before the fault",
                case.name
            );
            assert_eq!(w.resume_effects(), 0, "{}", case.name);
            (case.inject)(&mut w);
            // The held acknowledgement and everything else arrive late.
            w.settle_ok();
            assert_fail_closed(&w);
            assert_eq!(w.resume_effects(), 0, "{} ({notification:?})", case.name);
            let fail = w.durable.iter().find(|e| e.to == State::Fail);
            let fail = fail.unwrap_or_else(|| panic!("{}: no FAIL entry", case.name));
            assert!(
                (case.expect)(&fail.trigger),
                "{}: {:?}",
                case.name,
                fail.trigger
            );
            // Nothing after the FAIL entry but notification attempts.
            let after: Vec<_> = w
                .durable
                .iter()
                .skip_while(|e| e.to != State::Fail)
                .skip(1)
                .collect();
            assert!(
                after.iter().all(|e| e.trigger.is_notification_attempt()),
                "{}",
                case.name
            );
            // And later events cannot bring the engine back.
            for event in [
                Event::AuditVerdict {
                    verdict: Verdict::Pass,
                },
                Event::SequenceStart,
                Event::Token {
                    position: 0,
                    token: TokenKind::Prompt,
                    alarm: true,
                },
            ] {
                let _ = w.send(event);
                w.settle_ok();
            }
            assert_eq!(w.resume_effects(), 0, "{}", case.name);
        }
    }
}

#[test]
fn a_failed_first_write_fails_before_the_engine_serves() {
    for notification in modes() {
        let mut w = World::new(policy(TriggerPolicy::FirstAlarm, notification));
        assert!(!w.c.ready());
        w.answer_fail(0);
        assert!(w.c.is_failed());
        assert!(w.quarantined);
        w.settle_ok();
        // The FAIL entry became the first entry, and it declares the policy.
        let summary = verify_text(&w.record_text()).unwrap();
        assert_eq!(summary.final_state, State::Fail);
        assert!(summary.policy.is_some());
        assert_eq!(w.durable[0].trigger, Trigger::RecordWriteFailed);
        assert_eq!(w.resume_effects(), 0);
    }
}

#[test]
fn when_the_fail_entry_cannot_be_written_the_run_still_stays_stopped() {
    for notification in modes() {
        let mut w = World::running(policy(TriggerPolicy::FirstAlarm, notification));
        w.alarm_on_first_prompt_token();
        // Every append from here on fails.
        let mut guard = 0;
        while let Some(i) = w.index_of(|p| matches!(p, Pending::Append(_))) {
            w.answer_fail(i);
            guard += 1;
            assert!(guard < 10, "the controller kept retrying a failing record");
        }
        assert!(w.c.is_failed());
        assert!(w.quarantined);
        w.settle_ok();
        assert_eq!(w.resume_effects(), 0);
        // The record ends where the last durable write left it: the first
        // entry only. The Quarantine effect is what carries the FAIL.
        let summary = verify_text(&w.record_text()).unwrap();
        assert_eq!(summary.entries, 1);
        assert!(w.log.iter().any(|e| matches!(e, Effect::Quarantine { .. })));
    }
}

#[test]
fn a_failed_notification_attempt_write_while_running_fails_the_run() {
    let mut w = World::running(policy(
        TriggerPolicy::FirstAlarm,
        NotificationPolicy::RetriedAndRecorded { max_attempts: 3 },
    ));
    w.alarm_on_first_prompt_token();
    w.settle_holding(|p| matches!(p, Pending::Notify(_)));
    assert_eq!(w.resume_effects(), 1);
    assert_eq!(w.c.state(), State::Run);
    // The notice is delivered, but the record of the attempt cannot be written.
    let i = w.index_of(|p| matches!(p, Pending::Notify(_))).unwrap();
    w.answer_ok(i);
    let j = w.index_of(|p| matches!(p, Pending::Append(_))).unwrap();
    w.answer_fail(j);
    assert!(w.c.is_failed());
    // The engine was told to halt again, and no second resume follows.
    w.settle_ok();
    assert_eq!(w.resume_effects(), 1);
    let summary = verify_text(&w.record_text()).unwrap();
    assert_eq!(summary.final_state, State::Fail);
}

#[test]
fn a_failed_delivery_under_retried_is_recorded_and_does_not_fail_the_run() {
    let mut w = World::running(policy(
        TriggerPolicy::FirstAlarm,
        NotificationPolicy::RetriedAndRecorded { max_attempts: 1 },
    ));
    w.alarm_on_first_prompt_token();
    w.settle_holding(|p| matches!(p, Pending::Notify(_)));
    let i = w.index_of(|p| matches!(p, Pending::Notify(_))).unwrap();
    w.answer_fail(i);
    w.settle_ok();
    assert!(!w.c.is_failed());
    assert_eq!(w.c.state(), State::Run);
    let last = w.durable.last().unwrap();
    assert_eq!(
        last.notification,
        Some(selvedge_watch::NotificationStatus::Exhausted)
    );
}

#[test]
fn a_notice_of_a_fail_is_retried_and_recorded_under_retried() {
    let mut w = World::running(policy(
        TriggerPolicy::FirstAlarm,
        NotificationPolicy::RetriedAndRecorded { max_attempts: 2 },
    ));
    w.alarm_on_first_prompt_token();
    w.settle_holding(checkpoint_pending);
    w.send(Event::CheckpointFailed).unwrap();
    w.pending
        .retain(|p| matches!(p, Pending::Append(_) | Pending::Notify(_)));
    // Both delivery attempts of the FAIL notice fail.
    for _ in 0..2 {
        w.settle_holding(|p| matches!(p, Pending::Notify(_)));
        let i = w.index_of(|p| matches!(p, Pending::Notify(_))).unwrap();
        w.answer_fail(i);
    }
    w.settle_ok();
    assert!(w.c.is_failed());
    let statuses: Vec<_> = w
        .durable
        .iter()
        .filter(|e| e.trigger.is_notification_attempt())
        .map(|e| e.notification.unwrap())
        .collect();
    assert_eq!(
        statuses,
        [
            selvedge_watch::NotificationStatus::Failed,
            selvedge_watch::NotificationStatus::Exhausted
        ]
    );
    assert!(verify_text(&w.record_text()).is_ok());
}
