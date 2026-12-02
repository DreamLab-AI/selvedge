# selvedge-watch

The alert-response controller of a runtime watch for served language models, and the run record it writes.

The crate does not look at a model, a prompt or a completion. A detector elsewhere raises a flag for each token. This crate decides, under a declared policy, when those flags stop the engine, and then drives the response: halt, checkpoint, audit, and either resume or stay stopped. Every step is an entry in an append-only run record, `selvedge.watch-run/1`, which a verifier can check later. The format is in [`docs/watch-run-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/watch-run-spec.md).

An alert is evidence and silence is not assurance. A pass here means the watcher answered pass on the evidence it was given. The crate makes no claim about detection, and none about the model.

## What it holds

- `Controller`: a state machine with no input or output. You pass it an `Input` (an operation id, your own time value and an `Event`), and it returns `Effect`s for you to carry out: halt the engine, append an entry, write a checkpoint, start an audit, send a notice, resume. Each effect is answered by a later event. It never reads a clock and never touches a file or a network.
- `Policy`: the trigger policy (`first_alarm`, `k_within_window`, `pre_emission`), the notification policy and the audit timeout. The notification policy is required and has no default, because the choice belongs to the operator (see below).
- `RunRecordFile`, `Verifier` and `verify_text`: the file-backed appender (lock, verify, write, flush) and the verifier.
- `SimSequence`: a deterministic toy engine, with save and restore of its state, for resume-equivalence tests.

## Choosing a notification policy

After a passed audit the engine resumes "with notification". What that means must be stated in every policy; a policy without it does not parse.

| | `retried_and_recorded` | `precondition` |
|---|---|---|
| Engine resumes after a PASS | once the PASS entry is durable | only once delivery of the notice is confirmed |
| A failed delivery | is retried, up to `max_attempts` in all; every attempt and the outcome are recorded, and serving continues | ends the run in FAIL |
| Suits | deployments where a missed notification is a recorded fault, not a reason to stop serving | deployments where a missed notification must fail the run |

The examples here use `retried_and_recorded`. Under `precondition` the notification channel becomes a dependency of availability: if it is down, the run fails.

```rust
use selvedge_watch::NotificationPolicy;

let usual: NotificationPolicy = serde_json::from_str(r#"{"mode":"retried_and_recorded","max_attempts":3}"#)?;
let strict: NotificationPolicy = serde_json::from_str(r#"{"mode":"precondition"}"#)?;
assert_eq!(usual.attempt_limit(), 3);
assert_eq!(strict.attempt_limit(), 1);
# Ok::<(), serde_json::Error>(())
```

## Rules it keeps

- An audit timeout, a watcher crash or error, a failed record write and a failed checkpoint write each end in FAIL, and FAIL is terminal.
- The engine is told to resume only after the PASS entry has been acknowledged durable, and never after FAIL.
- Replaying an input with the same operation id and event changes nothing. The same id with a different event is an error.
- Per-sequence counters report halts per 1,000 sequences, with the mean length to state beside the rate.

## Limits

- The controller cannot confirm that the engine halted. `HaltEngine` has no acknowledgement, and engine events after a halt are counted in memory only (`Counters::ignored_events`), not recorded. An engine that ignored a halt leaves no trace in the record.
- The controller has been exercised against the simulated engine in this crate (`SimSequence`) only. No real serving engine has been driven by it.
- Operation ids are held in memory for the life of one `Controller`. A new controller, for example after a process restart, does not reload them from the record, so it does not recognise an input replayed from before the restart. If that input appends an entry, the record then fails verification, because two entries share an operation id.
- A resume starts a fresh alarm window within the sequence: alarms before the halt do not count towards the next halt. Positions keep increasing across a resume.

## Example

```rust
use selvedge_watch::{
    Config, Controller, Digest, Effect, NotificationPolicy, OperationId, Policy, State,
    TriggerPolicy,
};

// Declare the policy. There is no default for the notification member.
let policy = Policy::new(
    TriggerPolicy::KWithinWindow { k: 3, window: 64 },
    NotificationPolicy::RetriedAndRecorded { max_attempts: 3 },
    30_000,
)?;
let config = Config::new(policy, 3, Digest::of(b"manifest root"), Digest::of(b"envelope"));

// Starting a run yields the first entry. Append it, then report that it is durable.
let (controller, effects) = Controller::new(config, OperationId::new("start")?, 1_000)?;
let Some(Effect::AppendRecord(first)) = effects.into_iter().next() else {
    unreachable!("a new run asks for its first entry to be written");
};
assert_eq!(first.sequence, 0);
assert_eq!(controller.state(), State::Run);
assert!(!controller.ready(), "the engine waits for the first entry to be durable");

// The record verifies.
let summary = selvedge_watch::verify_text(&first.to_canonical_json()?)?;
assert_eq!(summary.entries, 1);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Command line

`selvedge watch verify <run-record> [--json] [--require-resumable]` checks a record with this crate's verifier and reports the entries, incidents, resumes, the state the record ends in, and whether a restart may serve from it. Exit status follows `selvedge ledger verify`: 0 when the record verifies, 1 when it does not (a broken chain, a torn final entry, an illegal transition), and 2 for any other error, such as a missing file. A record that ends inside an incident, or in FAIL, verifies and is reported as not resumable; `--require-resumable` makes that case exit 1 as well.

## Licence

MIT or Apache-2.0, at your option.
