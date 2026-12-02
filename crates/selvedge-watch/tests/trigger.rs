//! A resume starts a fresh alarm window but keeps the position rules.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use selvedge_watch::{Error, TokenKind, TriggerPolicy, TriggerState};

fn two_in_four() -> TriggerState {
    TriggerState::new(TriggerPolicy::KWithinWindow { k: 2, window: 4 })
}

#[test]
fn alarms_before_a_halt_do_not_count_after_a_resume() {
    // Without a reset, the alarm at 3 would join the one at 1 and 2.
    let mut cleared = two_in_four();
    assert!(!cleared.observe(1, TokenKind::Sampled, true).unwrap());
    assert!(cleared.observe(2, TokenKind::Sampled, true).unwrap());
    cleared.clear_alarms();
    assert!(
        !cleared.observe(3, TokenKind::Sampled, true).unwrap(),
        "the alarms before the halt must not count"
    );
    assert!(cleared.observe(4, TokenKind::Sampled, true).unwrap());

    let mut kept = two_in_four();
    assert!(!kept.observe(1, TokenKind::Sampled, true).unwrap());
    assert!(kept.observe(2, TokenKind::Sampled, true).unwrap());
    assert!(
        kept.observe(3, TokenKind::Sampled, true).unwrap(),
        "contrast: with no reset the same flags halt at once"
    );
}

#[test]
fn a_resume_keeps_the_last_position() {
    let mut state = two_in_four();
    state.observe(5, TokenKind::Sampled, false).unwrap();
    state.clear_alarms();
    for position in [5, 4, 0] {
        assert!(matches!(
            state.observe(position, TokenKind::Sampled, false),
            Err(Error::Position(_))
        ));
    }
    assert!(!state.observe(6, TokenKind::Sampled, false).unwrap());
}

#[test]
fn a_resume_keeps_the_sampled_flag() {
    let mut state = two_in_four();
    state.observe(1, TokenKind::Sampled, false).unwrap();
    state.clear_alarms();
    assert!(matches!(
        state.observe(2, TokenKind::Prompt, false),
        Err(Error::Position(_))
    ));
    assert!(!state.observe(2, TokenKind::Sampled, false).unwrap());
}
