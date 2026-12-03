//! Random schedules: a world that answers, fails, delays, replays and
//! interleaves, with the real verifier holding the record. The rules checked
//! on every step are the ones the controller exists to keep.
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
use proptest::prelude::*;
use selvedge_watch::{
    verify_text, Digest, Effect, Error, Event, Input, NotificationPolicy, OperationId, State,
    TokenKind, TriggerPolicy, Verdict, WatcherFault,
};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

fn snapshot(w: &World) -> (State, selvedge_watch::Counters, Option<(u64, Digest)>, bool) {
    (
        w.c.state(),
        *w.c.counters(),
        w.c.durable_head().map(|(s, d)| (s, d.clone())),
        w.c.is_failed(),
    )
}

fn random_policy(rng: &mut Rng) -> selvedge_watch::Policy {
    let trigger = match rng.below(3) {
        0 => TriggerPolicy::FirstAlarm,
        1 => TriggerPolicy::PreEmission,
        _ => {
            let window = 2 + rng.below(12);
            TriggerPolicy::KWithinWindow {
                k: 1 + rng.below(window.min(3)),
                window,
            }
        }
    };
    let notification = if rng.chance(50) {
        NotificationPolicy::Precondition
    } else {
        NotificationPolicy::RetriedAndRecorded {
            max_attempts: 1 + u32::try_from(rng.below(4)).unwrap(),
        }
    };
    selvedge_watch::Policy::new(trigger, notification, 5 + rng.below(40)).unwrap()
}

/// Answers the pending item at `i`, with a random outcome.
fn answer_randomly(w: &mut World, rng: &mut Rng, i: usize) {
    match w.pending[i].clone() {
        Pending::Append(_) => {
            if rng.chance(90) {
                w.answer_ok(i);
            } else {
                w.answer_fail(i);
            }
        }
        Pending::Checkpoint => {
            if rng.chance(92) {
                w.answer_ok(i);
            } else {
                w.answer_fail(i);
            }
        }
        Pending::Audit { deadline } => {
            w.pending.remove(i);
            let roll = rng.below(100);
            let event = match roll {
                0..=69 => Event::AuditVerdict {
                    verdict: Verdict::Pass,
                },
                70..=79 => Event::AuditVerdict {
                    verdict: Verdict::Fail,
                },
                80..=84 => Event::AuditTimeout,
                85..=89 => Event::WatcherFault {
                    fault: WatcherFault::Crashed,
                },
                90..=94 => Event::WatcherFault {
                    fault: WatcherFault::Errored,
                },
                _ => Event::AuditVerdict {
                    verdict: Verdict::Pass,
                },
            };
            if roll >= 95 {
                // A verdict that arrives after the deadline.
                w.send_at(event, deadline.max(w.clock) + 1 + rng.below(3))
                    .unwrap();
            } else {
                w.send(event).unwrap();
            }
        }
        Pending::Notify(_) => {
            if rng.chance(65) {
                w.answer_ok(i);
            } else {
                w.answer_fail(i);
            }
        }
    }
}

fn run_schedule(seed: u64) {
    let mut rng = Rng(seed);
    let mut w = World::new(random_policy(&mut rng));
    let (mut open, mut position, mut sampled) = (false, 0u64, false);
    let mut failed_seen = false;
    for _ in 0..250 {
        let before_resumes = w.resume_effects();
        match rng.below(100) {
            // Answer something pending, not necessarily the oldest.
            0..=49 if !w.pending.is_empty() => {
                let i = usize::try_from(rng.below(w.pending.len() as u64)).unwrap();
                answer_randomly(&mut w, &mut rng, i);
            }
            // The engine produces tokens.
            50..=79 => {
                let event = if !open || rng.chance(4) {
                    open = true;
                    position = 0;
                    sampled = false;
                    Event::SequenceStart
                } else {
                    let kind = if sampled || rng.chance(30) {
                        sampled = true;
                        TokenKind::Sampled
                    } else {
                        TokenKind::Prompt
                    };
                    position += 1;
                    Event::Token {
                        position,
                        token: kind,
                        alarm: rng.chance(18),
                    }
                };
                // A refused token (no open sequence after an ignored start)
                // is allowed, and must change nothing.
                let before = snapshot(&w);
                if w.send(event).is_err() {
                    assert_eq!(before, snapshot(&w));
                    open = false;
                }
            }
            // Replay an earlier input: no effects, no change.
            80..=89 if !w.sent.is_empty() => {
                let i = usize::try_from(rng.below(w.sent.len() as u64)).unwrap();
                let before = snapshot(&w);
                let effects = w.c.step(w.sent[i].clone()).unwrap();
                assert!(effects.is_empty());
                assert_eq!(before, snapshot(&w));
            }
            // The same operation id with different content.
            90..=93 if !w.sent.is_empty() => {
                let i = usize::try_from(rng.below(w.sent.len() as u64)).unwrap();
                let clash = Input::new(
                    w.sent[i].operation.clone(),
                    w.clock + 1,
                    Event::CheckpointFailed,
                );
                let before = snapshot(&w);
                let refused = w.c.step(clash);
                // A different event under the id is refused; if the original
                // happened to be the same event it is a harmless replay.
                match refused {
                    Err(Error::OperationConflict { .. }) => assert_eq!(before, snapshot(&w)),
                    Ok(effects) => assert!(effects.is_empty()),
                    Err(other) => panic!("{other:?}"),
                }
            }
            // Stray acknowledgements that name nothing outstanding.
            _ => {
                let stray = if rng.chance(50) {
                    Event::RecordDurable {
                        sequence: rng.below(8),
                        entry_sha256: Digest::of(b"stray"),
                    }
                } else {
                    Event::NotificationDelivered {
                        notice: 900 + rng.below(3),
                        attempt: 1,
                    }
                };
                let before = snapshot(&w);
                let operation = OperationId::new(&format!("stray-{}", rng.next())).unwrap();
                let result = w.c.step(Input::new(operation, w.clock + 1, stray));
                assert!(matches!(result, Err(Error::UnexpectedAck { .. })));
                assert_eq!(before, snapshot(&w));
            }
        }
        // FAIL is terminal, and nothing resumes after it or without a durable PASS.
        if failed_seen {
            assert!(w.c.is_failed());
            assert_eq!(w.resume_effects(), before_resumes, "a resume after FAIL");
        }
        failed_seen |= w.c.is_failed();
        assert!(
            w.pending
                .iter()
                .filter(|p| matches!(p, Pending::Append(_)))
                .count()
                <= 1
        );
    }

    // Drain: everything pending is answered, with passing verdicts and
    // successful writes from here on.
    let mut guard = 0;
    while !w.pending.is_empty() {
        guard += 1;
        assert!(guard < 500, "the schedule did not drain");
        w.answer_ok(0);
    }
    let summary = verify_text(&w.record_text()).expect("the record verifies");
    assert_eq!(summary.entries as usize, w.durable.len());
    if w.c.is_failed() {
        // The FAIL entry is in the record unless no write could carry it, and
        // in either case a restart from this record is not told to resume
        // unless the record shows a run that never failed.
        assert!(w.quarantined);
        if summary.final_state == State::Fail {
            assert!(!summary.resume_permitted);
        }
    } else if w.c.ready() {
        assert_eq!(summary.final_state, State::Run);
        assert_eq!(summary.incidents, summary.resumes);
    }
    // A durable halt is never followed by a resume without its PASS.
    assert!(summary.resumes <= summary.incidents);
    assert_eq!(
        w.log
            .iter()
            .filter(|e| matches!(e, Effect::ResumeEngine { .. }))
            .count() as u64,
        summary.resumes
    );
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 800, ..ProptestConfig::default() })]

    #[test]
    fn random_schedules_keep_the_fail_closed_rules(seed in any::<u64>()) {
        run_schedule(seed);
    }
}

/// Schedules that once failed, pinned so they run on every build. Both put a
/// retried notification for an earlier incident (a PASS -> PASS entry with no
/// verdict) between an audit's PASS verdict and its resume; the controller was
/// right and the test's check for the verdict entry was wrong.
#[test]
fn pinned_schedules_with_a_notification_retry_before_resume() {
    for seed in [
        1_639_469_231_993_594_633,
        2_295_654_332_637_616_654,
        3_265_205_530_743_646_863,
    ] {
        run_schedule(seed);
    }
}
