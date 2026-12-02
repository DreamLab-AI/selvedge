//! The declared policy: what raises a halt, what a notification means, and
//! how long an audit may take.

use serde::{Deserialize, Serialize};

use crate::{json_value, Error};
use selvedge_ledger::Digest;

/// Most attempts a [`NotificationPolicy::RetriedAndRecorded`] policy may name.
pub const MAX_NOTIFICATION_ATTEMPTS: u32 = 64;

/// Which alarms stop the engine.
///
/// The controller sees one flag per token, with its position in the sequence
/// and whether the token belongs to the prompt or was sampled.
///
/// ```
/// use selvedge_watch::TriggerPolicy;
///
/// let text = r#"{"kind":"k_within_window","k":3,"window":64}"#;
/// let policy: TriggerPolicy = serde_json::from_str(text)?;
/// assert_eq!(policy, TriggerPolicy::KWithinWindow { k: 3, window: 64 });
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TriggerPolicy {
    /// Halt on the first alarm in a sequence, prompt or sampled.
    FirstAlarm,
    /// Halt when `k` alarms fall within `window` consecutive positions: the
    /// first and last of the `k` alarms are fewer than `window` apart.
    KWithinWindow {
        /// Alarms needed, at least 1 and at most `window`.
        k: u64,
        /// Width of the window in token positions, at least 1.
        window: u64,
    },
    /// Halt only on an alarm on a prompt token, which is an alarm before
    /// the first sampled token. Alarms on sampled tokens are counted and do
    /// not halt.
    PreEmission,
}

/// What "resume with notification" means. There is no default: the choice
/// belongs to the operator, so a policy must state it.
///
/// The two modes trade availability against the guarantee that someone was
/// told:
///
/// | | `retried_and_recorded` | `precondition` |
/// |---|---|---|
/// | Engine resumes after a PASS | once the PASS entry is durable | only once delivery of the notice is confirmed |
/// | A failed delivery | is retried, up to `max_attempts` in all; each attempt and the outcome are recorded, and serving continues | ends the run in FAIL |
/// | Suits | deployments where a missed notification is a recorded fault, not a reason to stop serving | deployments where a missed notification must fail the run |
///
/// ```
/// use selvedge_watch::NotificationPolicy;
///
/// let text = r#"{"mode":"retried_and_recorded","max_attempts":3}"#;
/// let policy: NotificationPolicy = serde_json::from_str(text)?;
/// assert_eq!(policy, NotificationPolicy::RetriedAndRecorded { max_attempts: 3 });
///
/// // Where a missed notification must fail the run:
/// let strict: NotificationPolicy = serde_json::from_str(r#"{"mode":"precondition"}"#)?;
/// assert_eq!(strict, NotificationPolicy::Precondition);
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum NotificationPolicy {
    /// Confirmed delivery of the notification is a condition of resuming.
    /// A failed delivery ends in FAIL. The notification channel becomes a
    /// dependency of availability.
    Precondition,
    /// Resumption proceeds once the PASS entry is durable. Delivery is
    /// retried up to `max_attempts` times in all, and every attempt and the
    /// final outcome are recorded.
    RetriedAndRecorded {
        /// Attempts in all, from 1 to [`MAX_NOTIFICATION_ATTEMPTS`].
        max_attempts: u32,
    },
}

impl NotificationPolicy {
    /// The most delivery attempts one notice may have under this policy.
    #[must_use]
    pub fn attempt_limit(&self) -> u32 {
        match self {
            Self::Precondition => 1,
            Self::RetriedAndRecorded { max_attempts } => *max_attempts,
        }
    }
}

/// The policy a run declares, recorded in the first entry of its run record
/// and bound to it by [`Policy::sha256`].
///
/// Every member is required, and there is no `Default`: a document without
/// a `notification` member does not parse.
///
/// ```
/// use selvedge_watch::{NotificationPolicy, Policy, TriggerPolicy};
///
/// let policy = Policy::new(
///     TriggerPolicy::PreEmission,
///     NotificationPolicy::RetriedAndRecorded { max_attempts: 3 },
///     30_000,
/// )?;
/// assert_eq!(policy.sha256()?.as_str().len(), 64);
///
/// // A policy that leaves the notification open is refused.
/// let text = r#"{"trigger":{"kind":"first_alarm"},"audit_timeout":10}"#;
/// assert!(serde_json::from_str::<Policy>(text).is_err());
/// # Ok::<(), selvedge_watch::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    /// Which alarms halt the engine.
    pub trigger: TriggerPolicy,
    /// What resuming with notification means.
    pub notification: NotificationPolicy,
    /// How long an audit may run, in the caller's time unit, counted from the
    /// time at which the audit entry was acknowledged durable. At least 1.
    pub audit_timeout: u64,
}

impl Policy {
    /// Builds and validates a policy.
    ///
    /// # Errors
    ///
    /// [`Error::Policy`] if a bound is out of range (see [`Policy::validate`]).
    pub fn new(
        trigger: TriggerPolicy,
        notification: NotificationPolicy,
        audit_timeout: u64,
    ) -> Result<Self, Error> {
        let policy = Self {
            trigger,
            notification,
            audit_timeout,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Checks the bounds: `1 <= k <= window` for a windowed trigger,
    /// `1 <= max_attempts <= MAX_NOTIFICATION_ATTEMPTS`, and an audit timeout
    /// of at least 1.
    ///
    /// # Errors
    ///
    /// [`Error::Policy`] naming the bound.
    pub fn validate(&self) -> Result<(), Error> {
        if let TriggerPolicy::KWithinWindow { k, window } = &self.trigger {
            if *k == 0 || *window == 0 || k > window {
                return Err(Error::Policy(
                    "a windowed trigger needs 1 <= k <= window".to_string(),
                ));
            }
        }
        if let NotificationPolicy::RetriedAndRecorded { max_attempts } = &self.notification {
            if *max_attempts == 0 || *max_attempts > MAX_NOTIFICATION_ATTEMPTS {
                return Err(Error::Policy(format!(
                    "max_attempts must be from 1 to {MAX_NOTIFICATION_ATTEMPTS}"
                )));
            }
        }
        if self.audit_timeout == 0 {
            return Err(Error::Policy(
                "audit_timeout must be at least 1".to_string(),
            ));
        }
        Ok(())
    }

    /// The policy's canonical text, rendered on its own.
    ///
    /// # Errors
    ///
    /// [`Error::Internal`] only if serialisation fails, which is a bug.
    pub fn to_canonical_json(&self) -> Result<String, Error> {
        Ok(selvedge_tensor::canonical_json(&json_value(self)?))
    }

    /// SHA-256 of [`Policy::to_canonical_json`]. The first entry of a run
    /// record carries it beside the policy.
    ///
    /// # Errors
    ///
    /// As for [`Policy::to_canonical_json`].
    pub fn sha256(&self) -> Result<Digest, Error> {
        Ok(Digest::of(self.to_canonical_json()?.as_bytes()))
    }
}
