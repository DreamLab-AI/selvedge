//! Per-token alarm flags, the declared trigger policy over them, and the
//! per-sequence counters behind "halts per 1,000 sequences".

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::policy::TriggerPolicy;
use crate::Error;

/// Whether a token came with the prompt or was sampled by the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenKind {
    /// A token of the prompt. An engine evaluates a prompt micro-batch as
    /// one unit, so an alarm here takes effect after that micro-batch and
    /// before the first sampled token.
    Prompt,
    /// A token the engine sampled.
    Sampled,
}

/// Counts kept per run, for reporting rates per 1,000 sequences with the
/// sequence length stated.
///
/// ```
/// use selvedge_watch::Counters;
///
/// let counters = Counters { sequences: 2_000, tokens: 512_000, halted_sequences: 90, ..Counters::default() };
/// assert_eq!(counters.halted_per_1000_sequences(), Some(45.0));
/// assert_eq!(counters.mean_tokens_per_sequence(), Some(256.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Counters {
    /// Sequences started.
    pub sequences: u64,
    /// Tokens seen while the engine was running, prompt and sampled.
    pub tokens: u64,
    /// Tokens whose alarm flag was set.
    pub alarms: u64,
    /// Halts raised by the trigger policy.
    pub halts: u64,
    /// Sequences that were halted at least once.
    pub halted_sequences: u64,
    /// Engine events ignored because the controller was not running.
    pub ignored_events: u64,
}

impl Counters {
    /// Sequences halted at least once, per 1,000 sequences started, or
    /// `None` before any sequence has started.
    #[must_use]
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "a report rate; counts below 2^53 convert exactly"
    )]
    pub fn halted_per_1000_sequences(&self) -> Option<f64> {
        (self.sequences > 0).then(|| self.halted_sequences as f64 * 1000.0 / self.sequences as f64)
    }

    /// Mean tokens per sequence, the length to state beside a rate, or
    /// `None` before any sequence has started.
    #[must_use]
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "a report figure; counts below 2^53 convert exactly"
    )]
    pub fn mean_tokens_per_sequence(&self) -> Option<f64> {
        (self.sequences > 0).then(|| self.tokens as f64 / self.sequences as f64)
    }
}

/// The trigger policy applied to one sequence's flags.
///
/// ```
/// use selvedge_watch::{TokenKind, TriggerPolicy, TriggerState};
///
/// let mut state = TriggerState::new(TriggerPolicy::KWithinWindow { k: 2, window: 4 });
/// assert!(!state.observe(0, TokenKind::Prompt, true)?);
/// assert!(!state.observe(1, TokenKind::Prompt, false)?);
/// assert!(state.observe(3, TokenKind::Sampled, true)?);
/// # Ok::<(), selvedge_watch::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TriggerState {
    policy: TriggerPolicy,
    recent: VecDeque<u64>,
    last_position: Option<u64>,
    sampled_seen: bool,
}

impl TriggerState {
    /// A fresh state for the start of a sequence.
    #[must_use]
    pub fn new(policy: TriggerPolicy) -> Self {
        Self {
            policy,
            recent: VecDeque::new(),
            last_position: None,
            sampled_seen: false,
        }
    }

    /// Takes the next token's flag and says whether the policy now halts.
    ///
    /// # Errors
    ///
    /// [`Error::Position`] if `position` does not exceed the last one, or a
    /// prompt token follows a sampled one. The state is unchanged.
    pub fn observe(&mut self, position: u64, kind: TokenKind, alarm: bool) -> Result<bool, Error> {
        if self.last_position.is_some_and(|last| position <= last) {
            return Err(Error::Position(
                "token positions must increase within a sequence".to_string(),
            ));
        }
        if kind == TokenKind::Prompt && self.sampled_seen {
            return Err(Error::Position(
                "a prompt token cannot follow a sampled token".to_string(),
            ));
        }
        self.last_position = Some(position);
        if kind == TokenKind::Sampled {
            self.sampled_seen = true;
        }
        if !alarm {
            return Ok(false);
        }
        Ok(match &self.policy {
            TriggerPolicy::FirstAlarm => true,
            TriggerPolicy::PreEmission => kind == TokenKind::Prompt,
            TriggerPolicy::KWithinWindow { k, window } => {
                self.recent.push_back(position);
                while self
                    .recent
                    .front()
                    .is_some_and(|first| position.saturating_sub(*first) >= *window)
                {
                    self.recent.pop_front();
                }
                u64::try_from(self.recent.len()).is_ok_and(|n| n >= *k)
            }
        })
    }

    /// Starts a fresh alarm window, after a resume: alarms seen before the
    /// halt do not count towards the next halt in the same sequence.
    ///
    /// Only the alarm window is cleared. The last position and the
    /// sampled-token flag are kept, so after a resume a position that does
    /// not increase is still refused, and so is a prompt token after a
    /// sampled one.
    pub fn clear_alarms(&mut self) {
        self.recent.clear();
    }
}
