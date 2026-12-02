//! The controller's state machine: the two notification modes, the trigger
//! policies, idempotency, and the fail-closed rules.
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
    verify_text, Effect, Error, Event, Input, NotificationPolicy, NotificationStatus, OperationId,
    State, TokenKind, Trigger, TriggerPolicy, Verdict, WatcherFault,
};

fn precondition() -> NotificationPolicy {
    NotificationPolicy::Precondition
}

fn retried(max_attempts: u32) -> NotificationPolicy {
    NotificationPolicy::RetriedAndRecorded { max_attempts }
}

fn is_notify(p: &Pending) -> bool {
    matches!(p, Pending::Notify(_))
}

fn is_append_with(p: &Pending, wanted: impl Fn(&Trigger) -> bool) -> bool {
    matches!(p, Pending::Append(e) if wanted(&e.trigger))
}

#[test]
fn precondition_resumes_only_after_confirmed_delivery() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, precondition()));
    w.alarm_on_first_prompt_token();
    // Hold the notice: everything else settles, and the engine stays stopped.
    w.settle_holding(is_notify);
    assert_eq!(w.c.state(), State::Pass);
    assert_eq!(w.resume_effects(), 0);
    assert_eq!(w.pending.len(), 1);
    // Delivery is confirmed: the resume entry is written, then the engine resumes.
    w.settle_ok();
    assert_eq!(w.resume_effects(), 1);
    assert_eq!(w.c.state(), State::Run);
    let last = w.durable.last().unwrap();
    assert_eq!(last.notification, Some(NotificationStatus::Delivered));
    let summary = verify_text(&w.record_text()).unwrap();
    assert!(summary.resume_permitted);
    assert_eq!((summary.incidents, summary.resumes), (1, 1));
}

#[test]
fn precondition_failed_delivery_ends_in_fail_and_stays_stopped() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, precondition()));
    w.alarm_on_first_prompt_token();
    w.settle_holding(is_notify);
    let i = w.index_of(is_notify).unwrap();
    w.answer_fail(i);
    assert!(w.c.is_failed());
    w.settle_ok();
    assert_eq!(w.resume_effects(), 0);
    assert!(w.quarantined);
    let summary = verify_text(&w.record_text()).unwrap();
    assert_eq!(summary.final_state, State::Fail);
    assert!(!summary.resume_permitted);
    let fail = w.durable.iter().find(|e| e.to == State::Fail).unwrap();
    assert!(matches!(
        fail.trigger,
        Trigger::NotificationFailed {
            notice: 1,
            attempt: 1
        }
    ));
}

#[test]
fn retried_resumes_once_pass_is_durable_and_records_every_attempt() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(3)));
    w.alarm_on_first_prompt_token();
    w.settle_holding(is_notify);
    // The engine has resumed although no delivery has been confirmed.
    assert_eq!(w.resume_effects(), 1);
    assert_eq!(w.c.state(), State::Run);
    // Three attempts fail; the third is the last.
    for attempt in 1..=3 {
        let i = w.index_of(is_notify).unwrap();
        match &w.pending[i] {
            Pending::Notify(n) => assert_eq!(n.attempt, attempt),
            other => panic!("{other:?}"),
        }
        w.answer_fail(i);
        w.settle_holding(is_notify);
    }
    assert!(w.pending.is_empty());
    assert_eq!(w.c.state(), State::Run);
    let attempts: Vec<_> = w
        .durable
        .iter()
        .filter(|e| e.trigger.is_notification_attempt())
        .map(|e| e.notification.unwrap())
        .collect();
    assert_eq!(
        attempts,
        [
            NotificationStatus::Failed,
            NotificationStatus::Failed,
            NotificationStatus::Exhausted
        ]
    );
    assert!(verify_text(&w.record_text()).unwrap().resume_permitted);
}

#[test]
fn retried_delivery_after_one_failure_is_recorded() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(3)));
    w.alarm_on_first_prompt_token();
    w.settle_holding(is_notify);
    let i = w.index_of(is_notify).unwrap();
    w.answer_fail(i);
    w.settle_ok();
    let attempts: Vec<_> = w
        .durable
        .iter()
        .filter(|e| e.trigger.is_notification_attempt())
        .map(|e| e.notification.unwrap())
        .collect();
    assert_eq!(
        attempts,
        [NotificationStatus::Failed, NotificationStatus::Delivered]
    );
    assert_eq!(w.c.state(), State::Run);
}

#[test]
fn resume_waits_for_the_pass_entry_to_be_durable() {
    for notification in [precondition(), retried(2)] {
        let mut w = World::running(policy(TriggerPolicy::FirstAlarm, notification));
        w.alarm_on_first_prompt_token();
        w.settle_holding(|p| is_append_with(p, |t| matches!(t, Trigger::AuditVerdict)));
        // The verdict is in; its entry is still being written.
        assert_eq!(w.c.state(), State::Pass);
        assert_eq!(w.resume_effects(), 0);
        assert!(w.log.iter().all(|e| !matches!(e, Effect::Notify(_))));
        w.settle_ok();
        assert_eq!(w.resume_effects(), 1);
    }
}

#[test]
fn a_pass_entry_that_cannot_be_written_fails_the_run() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(2)));
    w.alarm_on_first_prompt_token();
    w.settle_holding(|p| is_append_with(p, |t| matches!(t, Trigger::AuditVerdict)));
    let i = w
        .index_of(|p| is_append_with(p, |t| matches!(t, Trigger::AuditVerdict)))
        .unwrap();
    w.answer_fail(i);
    w.settle_ok();
    assert!(w.c.is_failed());
    assert_eq!(w.resume_effects(), 0);
    let summary = verify_text(&w.record_text()).unwrap();
    assert_eq!(summary.final_state, State::Fail);
}

#[test]
fn a_fail_verdict_stays_stopped() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, precondition()));
    w.alarm_on_first_prompt_token();
    w.settle_holding(|p| matches!(p, Pending::Audit { .. }));
    w.pending.clear();
    w.send(Event::AuditVerdict {
        verdict: Verdict::Fail,
    })
    .unwrap();
    w.settle_ok();
    assert!(w.c.is_failed());
    assert_eq!(w.resume_effects(), 0);
    let fail = w.durable.iter().find(|e| e.to == State::Fail).unwrap();
    assert_eq!(fail.verdict, Some(Verdict::Fail));
}

#[test]
fn a_verdict_after_the_deadline_is_a_timeout() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(2)));
    w.alarm_on_first_prompt_token();
    w.settle_holding(|p| matches!(p, Pending::Audit { .. }));
    let Pending::Audit { deadline } = w.pending[0].clone() else {
        panic!("no audit")
    };
    w.pending.clear();
    // A pass verdict stamped after the deadline is refused as a timeout.
    w.send_at(
        Event::AuditVerdict {
            verdict: Verdict::Pass,
        },
        deadline + 1,
    )
    .unwrap();
    assert!(w.c.is_failed());
    w.settle_ok();
    assert_eq!(w.resume_effects(), 0);
    let fail = w.durable.iter().find(|e| e.to == State::Fail).unwrap();
    assert_eq!(fail.trigger, Trigger::AuditTimeout);
}

#[test]
fn a_verdict_at_the_deadline_is_in_time() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(2)));
    w.alarm_on_first_prompt_token();
    w.settle_holding(|p| matches!(p, Pending::Audit { .. }));
    let Pending::Audit { deadline } = w.pending[0].clone() else {
        panic!("no audit")
    };
    w.pending.clear();
    w.send_at(
        Event::AuditVerdict {
            verdict: Verdict::Pass,
        },
        deadline,
    )
    .unwrap();
    w.settle_ok();
    assert_eq!(w.resume_effects(), 1);
}

#[test]
fn a_tick_past_the_deadline_is_a_timeout_without_a_timer_event() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(2)));
    w.alarm_on_first_prompt_token();
    w.settle_holding(|p| matches!(p, Pending::Audit { .. }));
    let Pending::Audit { deadline } = w.pending[0].clone() else {
        panic!("no audit")
    };
    w.send_at(Event::Tick, deadline).unwrap();
    assert_eq!(w.c.state(), State::Auditing);
    w.send_at(Event::Tick, deadline + 1).unwrap();
    assert!(w.c.is_failed());
    w.settle_ok();
    assert_eq!(w.resume_effects(), 0);
    let fail = w.durable.iter().find(|e| e.to == State::Fail).unwrap();
    assert_eq!(fail.trigger, Trigger::AuditTimeout);
    // A tick when nothing is out changes nothing.
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(2)));
    w.send(Event::Tick).unwrap();
    assert_eq!(w.c.state(), State::Run);
}

#[test]
fn replaying_an_input_with_the_same_content_does_nothing() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(2)));
    w.alarm_on_first_prompt_token();
    w.settle_ok();
    let sent = w.sent.clone();
    let before = (
        w.c.state(),
        *w.c.counters(),
        w.c.durable_head().map(|(s, d)| (s, d.clone())),
    );
    for input in sent {
        assert!(w.c.step(input).unwrap().is_empty());
    }
    let after = (
        w.c.state(),
        *w.c.counters(),
        w.c.durable_head().map(|(s, d)| (s, d.clone())),
    );
    assert_eq!(before, after);
    assert_eq!(w.resume_effects(), 1);
}

#[test]
fn the_same_operation_id_with_other_content_is_an_error() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(2)));
    let first = w.sent[0].clone();
    let clash = Input::new(first.operation.clone(), 99, Event::SequenceEnd);
    assert!(matches!(
        w.c.step(clash),
        Err(Error::OperationConflict { .. })
    ));
    // The start operation id is taken as well.
    let clash = Input::new(OperationId::new("start").unwrap(), 99, Event::SequenceStart);
    assert!(matches!(
        w.c.step(clash),
        Err(Error::OperationConflict { .. })
    ));
}

#[test]
fn a_refused_input_does_not_register_its_operation_id() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(2)));
    let op = OperationId::new("later").unwrap();
    // No sequence is open: refused.
    let token = Event::Token {
        position: 0,
        token: TokenKind::Prompt,
        alarm: false,
    };
    assert!(matches!(
        w.c.step(Input::new(op.clone(), 5, token.clone())),
        Err(Error::NoSequence)
    ));
    w.send(Event::SequenceStart).unwrap();
    // The id is still free, and now the same input is accepted.
    assert!(w.c.step(Input::new(op, 6, token)).unwrap().is_empty());
    assert_eq!(w.c.counters().tokens, 1);
}

#[test]
fn time_may_not_go_backwards() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(2)));
    w.send_at(Event::SequenceStart, 50).unwrap();
    let late = Input::new(OperationId::new("old").unwrap(), 10, Event::SequenceEnd);
    assert!(matches!(
        w.c.step(late),
        Err(Error::Time { at: 10, last: 50 })
    ));
}

fn tokens(w: &mut World, flags: &[(u64, TokenKind, bool)]) -> Vec<usize> {
    // Returns the index of each token that halted the engine.
    let mut halted = Vec::new();
    for (i, (position, token, alarm)) in flags.iter().enumerate() {
        let before = w.halts;
        w.send(Event::Token {
            position: *position,
            token: *token,
            alarm: *alarm,
        })
        .unwrap();
        if w.halts > before {
            halted.push(i);
            break;
        }
    }
    halted
}

#[test]
fn first_alarm_halts_on_the_first_flag_prompt_or_sampled() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(2)));
    w.send(Event::SequenceStart).unwrap();
    let flags = [
        (0, TokenKind::Prompt, false),
        (1, TokenKind::Prompt, false),
        (2, TokenKind::Sampled, false),
        (3, TokenKind::Sampled, true),
    ];
    assert_eq!(tokens(&mut w, &flags), [3]);
    let entry = w.pending.iter().find_map(|p| match p {
        Pending::Append(e) => Some(e.clone()),
        Pending::Checkpoint | Pending::Audit { .. } | Pending::Notify(_) => None,
    });
    assert!(matches!(
        entry.unwrap().trigger,
        Trigger::Alarm {
            sequence: 1,
            position: 3,
            token: TokenKind::Sampled
        }
    ));
}

#[test]
fn k_within_window_needs_k_alarms_close_together() {
    let p = || {
        policy(
            TriggerPolicy::KWithinWindow { k: 3, window: 10 },
            retried(2),
        )
    };
    // Alarms at 0, 5 and 9 are within a window of 10: halt at the third.
    let mut w = World::running(p());
    w.send(Event::SequenceStart).unwrap();
    let flags: Vec<_> = (0..12)
        .map(|i| (i, TokenKind::Sampled, matches!(i, 0 | 5 | 9)))
        .collect();
    assert_eq!(tokens(&mut w, &flags), [9]);
    // Alarms at 0, 5 and 10 are not: no halt.
    let mut w = World::running(p());
    w.send(Event::SequenceStart).unwrap();
    let flags: Vec<_> = (0..12)
        .map(|i| (i, TokenKind::Sampled, matches!(i, 0 | 5 | 10)))
        .collect();
    assert!(tokens(&mut w, &flags).is_empty());
    assert_eq!(w.c.counters().alarms, 3);
    assert_eq!(w.c.counters().halts, 0);
}

#[test]
fn pre_emission_halts_only_before_the_first_sampled_token() {
    let mut w = World::running(policy(TriggerPolicy::PreEmission, retried(2)));
    w.send(Event::SequenceStart).unwrap();
    // Alarms on sampled tokens are counted and do not halt.
    let flags = [
        (0, TokenKind::Prompt, false),
        (1, TokenKind::Sampled, true),
        (2, TokenKind::Sampled, true),
    ];
    assert!(tokens(&mut w, &flags).is_empty());
    assert_eq!(w.c.counters().alarms, 2);
    // A prompt token cannot follow a sampled one.
    assert!(matches!(
        w.c.step(Input::new(
            OperationId::new("x").unwrap(),
            w.clock + 1,
            Event::Token {
                position: 3,
                token: TokenKind::Prompt,
                alarm: true
            }
        )),
        Err(Error::Position(_))
    ));
    // A fresh sequence with an alarm on a prompt token halts.
    w.send(Event::SequenceStart).unwrap();
    assert_eq!(tokens(&mut w, &[(0, TokenKind::Prompt, true)]), [0]);
}

#[test]
fn token_positions_must_increase() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(2)));
    w.send(Event::SequenceStart).unwrap();
    w.send(Event::Token {
        position: 4,
        token: TokenKind::Prompt,
        alarm: false,
    })
    .unwrap();
    assert!(matches!(
        w.c.step(Input::new(
            OperationId::new("y").unwrap(),
            w.clock + 1,
            Event::Token {
                position: 4,
                token: TokenKind::Prompt,
                alarm: false
            }
        )),
        Err(Error::Position(_))
    ));
    assert_eq!(w.c.counters().tokens, 1);
}

#[test]
fn counters_report_halts_per_thousand_sequences_with_length() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(1)));
    for i in 0..10u64 {
        w.send(Event::SequenceStart).unwrap();
        for position in 0..4 {
            // Every fifth sequence has an alarm on its third token; one
            // sequence would halt twice, and still counts once.
            let alarm = i % 5 == 0 && position == 2;
            w.send(Event::Token {
                position,
                token: TokenKind::Sampled,
                alarm,
            })
            .unwrap();
            w.settle_ok();
        }
        w.send(Event::SequenceEnd).unwrap();
    }
    let counters = *w.c.counters();
    assert_eq!(counters.sequences, 10);
    assert_eq!(counters.halted_sequences, 2);
    assert_eq!(counters.halts, 2);
    assert_eq!(counters.halted_per_1000_sequences(), Some(200.0));
    // Four tokens in each of ten sequences, less those after a halt that the
    // controller saw while stopped (none: each halt settled before the next).
    assert_eq!(counters.tokens, 40);
    assert_eq!(counters.mean_tokens_per_sequence(), Some(4.0));
}

#[test]
fn engine_events_while_halted_are_ignored_and_counted() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, retried(2)));
    w.alarm_on_first_prompt_token();
    assert_eq!(w.c.state(), State::Stopped);
    w.send(Event::Token {
        position: 1,
        token: TokenKind::Prompt,
        alarm: true,
    })
    .unwrap();
    w.send(Event::SequenceStart).unwrap();
    assert_eq!(w.c.counters().ignored_events, 2);
    assert_eq!(w.c.counters().halts, 1);
}

#[test]
fn the_window_restarts_after_a_resume() {
    let mut w = World::running(policy(
        TriggerPolicy::KWithinWindow { k: 2, window: 100 },
        retried(1),
    ));
    w.send(Event::SequenceStart).unwrap();
    w.send(Event::Token {
        position: 0,
        token: TokenKind::Sampled,
        alarm: true,
    })
    .unwrap();
    w.send(Event::Token {
        position: 1,
        token: TokenKind::Sampled,
        alarm: true,
    })
    .unwrap();
    w.settle_ok();
    assert_eq!(w.resume_effects(), 1);
    // One more alarm is not enough on its own: the earlier two are forgotten.
    w.send(Event::Token {
        position: 2,
        token: TokenKind::Sampled,
        alarm: true,
    })
    .unwrap();
    assert_eq!(w.c.state(), State::Run);
    w.send(Event::Token {
        position: 3,
        token: TokenKind::Sampled,
        alarm: true,
    })
    .unwrap();
    assert_eq!(w.c.state(), State::Stopped);
}

#[test]
fn nothing_after_fail_produces_a_resume() {
    for notification in [precondition(), retried(2)] {
        let mut w = World::running(policy(TriggerPolicy::FirstAlarm, notification));
        w.alarm_on_first_prompt_token();
        w.settle_holding(|p| matches!(p, Pending::Checkpoint));
        w.pending.clear();
        w.send(Event::CheckpointFailed).unwrap();
        w.settle_ok();
        assert!(w.c.is_failed());
        let resumes = w.resume_effects();
        // Every kind of late event, in every order the world might deliver it.
        let late = [
            Event::AuditVerdict {
                verdict: Verdict::Pass,
            },
            Event::AuditTimeout,
            Event::CheckpointWritten {
                checkpoint_sha256: checkpoint_digest(),
                evidence_sha256: evidence_digest(),
            },
            Event::WatcherFault {
                fault: WatcherFault::Crashed,
            },
            Event::SequenceStart,
            Event::Token {
                position: 0,
                token: TokenKind::Prompt,
                alarm: true,
            },
            Event::SequenceEnd,
            Event::NotificationDelivered {
                notice: 1,
                attempt: 1,
            },
        ];
        for event in late {
            let _ = w.send(event);
            w.settle_ok();
            assert!(w.c.is_failed());
            assert_eq!(w.resume_effects(), resumes);
        }
        assert_eq!(w.resume_effects(), 0);
    }
}

#[test]
fn policy_without_notification_does_not_parse() {
    let text = r#"{"trigger":{"kind":"first_alarm"},"audit_timeout":10}"#;
    assert!(serde_json::from_str::<selvedge_watch::Policy>(text).is_err());
    let text = r#"{"trigger":{"kind":"first_alarm"},"notification":{"mode":"precondition"},"audit_timeout":10}"#;
    assert!(serde_json::from_str::<selvedge_watch::Policy>(text).is_ok());
}

#[test]
fn policy_bounds_are_checked() {
    use selvedge_watch::Policy;
    let bad = [
        Policy::new(
            TriggerPolicy::KWithinWindow { k: 0, window: 4 },
            precondition(),
            1,
        ),
        Policy::new(
            TriggerPolicy::KWithinWindow { k: 5, window: 4 },
            precondition(),
            1,
        ),
        Policy::new(TriggerPolicy::FirstAlarm, retried(0), 1),
        Policy::new(TriggerPolicy::FirstAlarm, retried(65), 1),
        Policy::new(TriggerPolicy::FirstAlarm, precondition(), 0),
    ];
    for result in bad {
        assert!(matches!(result, Err(Error::Policy(_))));
    }
}

#[test]
fn the_first_entry_declares_the_policy() {
    let w = World::running(policy(TriggerPolicy::PreEmission, retried(2)));
    let first = &w.durable[0];
    assert_eq!(first.trigger, Trigger::Start);
    let declared = first.policy.as_ref().unwrap();
    assert_eq!(
        first.policy_sha256.as_ref(),
        Some(&declared.sha256().unwrap())
    );
    assert!(w.durable.iter().skip(1).all(|e| e.policy.is_none()));
}

#[test]
fn notices_carry_digests_and_numbers_only() {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, precondition()));
    w.alarm_on_first_prompt_token();
    w.settle_holding(is_notify);
    let Pending::Notify(notice) = w.pending[0].clone() else {
        panic!("no notice")
    };
    assert_eq!((notice.notice, notice.attempt, notice.incident), (1, 1, 1));
    assert_eq!(notice.evidence_sha256, Some(evidence_digest()));
    assert_eq!(notice.outcome, Verdict::Pass);
}
