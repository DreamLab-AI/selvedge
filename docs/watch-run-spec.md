# The `selvedge.watch-run/1` format

Status: draft, version 1 of the schema. The reference implementation is the Rust crate `selvedge-watch` in this repository. Where this document and that crate disagree, report it as a bug.

## 1. Scope

A **run record** is the append-only history of one run of an alert-response controller for a served language model. The controller halts the engine on an alarm, takes a checkpoint, asks a watcher for an audit, and then resumes or stays stopped. Each step it takes is an entry in the record. Transitions go to the run record, not to the revision ledger.

A run record says what the controller did and in what order. It does not say that anything was detected, that an audit was right, or that the served model has any property. It holds identifiers, digests, counts and enumerations. It never holds prompt text, completion text, token text or evidence contents.

A run record is separate from the revision ledger ([ledger-spec.md](ledger-spec.md)). The ledger records which manifest root is approved to serve. The run record records what happened while serving. It borrows the ledger's conventions (canonical text, digests, operation ids, a chain by digest) and nothing of its head or its revisions.

A JSON Schema is not provided. The rules in sections 6 and 7 are what a reader must check, and a schema would express less.

### Conventions

- The key words MUST, MUST NOT, SHOULD and MAY are used as described in RFC 2119 and RFC 8174, and only where they are capitalised.
- A **digest** is a SHA-256 (FIPS 180-4) written as exactly 64 lowercase hexadecimal digits.
- The **canonical text** of a JSON value is defined in section 11 of the manifest specification ([manifest-spec.md](manifest-spec.md)): members sorted by the bytes of their names, a two-space indent, one escaping for each string, and a final line feed. The canonical text of an entry is always rendered on its own, starting at depth 0.
- An integer is in the range of a 64-bit unsigned integer and is written without a sign, fraction or exponent, except where a smaller range is stated.
- An **operation id** is free text as defined in section 2 of the ledger specification, at most 128 bytes.

## 2. The file

A run record is the concatenation of the canonical texts of its entries, oldest first, with nothing between them. It is UTF-8. An empty file is a valid record of no entries.

Because the canonical text of an object puts its braces on lines of their own and indents every other line, a reader can split the file by lines:

- an entry begins at a line that is exactly `{`;
- an entry ends at the next line that is exactly `}`;
- every line of the file belongs to an entry.

A file that ends inside an entry (a **torn** entry, left by a write that did not finish) is not a valid record. A reader MUST refuse it and MUST NOT repair it by truncation. A file in which any entry's bytes differ from the canonical text of the entry they parse to is not a valid record.

The file is at most 64 MiB and holds at most 1,000,000 entries.

## 3. The entry

An entry is a JSON object with exactly these members. All of them are always present, including those whose value is `null`.

| Member | Type | Value |
|---|---|---|
| `schema` | string | `selvedge.watch-run/1` |
| `sequence` | integer | the entry's position: 0, 1, 2, ... |
| `previous_sha256` | digest or `null` | `null` for sequence 0, and only then. Otherwise the digest of the previous entry (section 4) |
| `operation` | text, at most 128 bytes | the operation id of the input that caused the entry |
| `at` | integer | time supplied by the caller, in the caller's unit, never earlier than the previous entry's |
| `from` | state | the state before |
| `to` | state | the state after |
| `trigger` | object | why the entry was written (section 5) |
| `ledger_revision` | integer | the ledger revision of the model file being served |
| `manifest_root_sha256` | digest | the manifest root being served |
| `envelope_sha256` | digest | the digest of the envelope document in force |
| `checkpoint_sha256` | digest or `null` | the checkpoint taken for the incident, once there is one |
| `evidence_sha256` | digest or `null` | the evidence bundle for the incident, once there is one |
| `verdict` | `pass`, `fail` or `null` | the audit verdict, on entries that record or follow from one |
| `notification` | status or `null` | the notification status, on entries that concern a notice |
| `policy` | policy or `null` | the declared policy; non-null on sequence 0 only |
| `policy_sha256` | digest or `null` | the digest of the policy's canonical text; non-null with `policy` |

A **state** is one of `run`, `stopped`, `checkpointed`, `auditing`, `pass` and `fail`. The controller serves in `run`. It halts the engine on entering `stopped`, and it resumes the engine only on leaving `pass` for `run`. `fail` is terminal.

A **notification status** is one of:

- `pending`: a notice was sent and no attempt has been reported;
- `delivered`: an attempt was acknowledged as delivered;
- `failed`: an attempt failed, and either another follows or (on the entry that ends a run under the `precondition` policy) the run failed on it;
- `exhausted`: the last permitted attempt failed and no further attempt is made.

The **policy** is an object with exactly these members:

| Member | Type | Value |
|---|---|---|
| `trigger` | object | which alarms halt the engine |
| `notification` | object | what resuming with notification means |
| `audit_timeout` | integer, at least 1 | how long an audit may run, in the caller's time unit, counted from the time at which the audit entry was acknowledged durable |

`trigger` has a `kind` member and the members of its kind:

| `kind` | Other members | Halts when |
|---|---|---|
| `first_alarm` | none | any token's alarm flag is set |
| `k_within_window` | `k`, `window`: integers with 1 <= `k` <= `window` | `k` alarmed tokens lie within `window` consecutive positions: the first and last of them are fewer than `window` apart |
| `pre_emission` | none | a prompt token's alarm flag is set; alarms on sampled tokens do not halt |

`notification` has a `mode` member and the members of its mode. There is no default: a policy without the `notification` member is not a policy.

| `mode` | Other members | Meaning |
|---|---|---|
| `precondition` | none | the engine resumes only after delivery of the notice is confirmed; a failed delivery ends the run in `fail` |
| `retried_and_recorded` | `max_attempts`: integer from 1 to 64 | the engine resumes once the PASS entry is durable; delivery is retried up to `max_attempts` attempts in all, and every attempt and the final outcome is an entry |

The limit on attempts per notice, written *L* below, is 1 under `precondition` and `max_attempts` under `retried_and_recorded`.

### Example

A first entry. The policy halts when three alarms fall within 64 token positions, and it records and retries notifications up to three times. The synthetic manifest root is the SHA-256 of the two bytes `v0`, and the envelope digest is that of the bytes `envelope`.

```json
{
  "at": 1000,
  "checkpoint_sha256": null,
  "envelope_sha256": "4c503ca67761e5c4aaecfe996244c25d8c0b40902d1085c85b4468bd567548c6",
  "evidence_sha256": null,
  "from": "run",
  "ledger_revision": 3,
  "manifest_root_sha256": "0270da4daac514f30bece5788a87ad7b800f59476d0d7e6f70d4b61fbc4f5e9e",
  "notification": null,
  "operation": "start",
  "policy": {
    "audit_timeout": 30000,
    "notification": {
      "max_attempts": 3,
      "mode": "retried_and_recorded"
    },
    "trigger": {
      "k": 3,
      "kind": "k_within_window",
      "window": 64
    }
  },
  "policy_sha256": "e26b0d72871159f35a5b27ebbe2e66ba4122e43f62b2d4b7976f15e35814073e",
  "previous_sha256": null,
  "schema": "selvedge.watch-run/1",
  "sequence": 0,
  "to": "run",
  "trigger": {
    "kind": "start"
  },
  "verdict": null
}
```

## 4. Entry digests

The **entry digest** of an entry is the SHA-256 of its canonical text. The next entry carries it as `previous_sha256`. The digest of the example above is `c8c9948b43701468e15541c259e0df1bc4139f86348bddef35337029fd6f879a`.

The entry digest of entry *n* fixes entries 0 to *n*. A reader who retains the digest of the last entry it saw can later show that nothing before it was rewritten. The record is not signed, and a writer with access to the file can write a different record that verifies. Retaining a digest elsewhere is what makes rewriting evident.

## 5. Triggers

The `trigger` member is an object with a `kind` member and the members of its kind.

| `kind` | Other members | Meaning |
|---|---|---|
| `start` | none | the first entry: the run begins and declares its policy |
| `alarm` | `sequence`, `position`, `token` | the trigger policy halted the engine. `sequence` is the index of the sequence within the run, from 1. `position` is the position of the token that completed the trigger. `token` is `prompt` or `sampled` |
| `checkpoint_written` | none | the checkpoint and the evidence bundle were written |
| `audit_started` | none | the audit was requested |
| `audit_verdict` | none | the watcher answered |
| `audit_timeout` | none | the audit did not answer in time |
| `watcher_crashed` | none | the watcher crashed |
| `watcher_error` | none | the watcher reported an error |
| `record_write_failed` | none | a write to this record failed. The entry is the best-effort record of that |
| `checkpoint_write_failed` | none | the checkpoint could not be written |
| `notification_failed` | `notice`, `attempt` | delivery of a notice failed under the `precondition` policy |
| `resume` | `notice` | the engine resumed from the checkpoint |
| `notification_attempt` | `notice`, `attempt` | one delivery attempt of a notice and its outcome |

A resume starts a fresh alarm window within the sequence. The controller clears the alarms it has counted when the engine resumes, so alarms before the halt do not count towards the next halt. A reader that recomputes halts from per-token flags MUST do the same for `k_within_window`: a window never spans a resume. Positions are not reset by a resume. They keep increasing within the sequence, a position that does not increase is still refused, and a prompt token after a sampled token is still refused. `first_alarm` and `pre_emission` keep no window, so a resume does not change them.

## 6. Transitions

An entry's `from` MUST be the previous entry's `to`, and the first entry's `from` MUST be `run`. The triple of `from`, `to` and `trigger` MUST be in this table, and nothing else is a legal transition.

| `from` | `to` | `trigger` kind |
|---|---|---|
| `run` | `run` | `start` (sequence 0 only) |
| `run` | `stopped` | `alarm` |
| `stopped` | `checkpointed` | `checkpoint_written` |
| `checkpointed` | `auditing` | `audit_started` |
| `auditing` | `pass` | `audit_verdict` |
| `auditing` | `fail` | `audit_verdict`, `audit_timeout` |
| `pass` | `run` | `resume` |
| `run`, `stopped`, `checkpointed`, `auditing`, `pass` | `fail` | `record_write_failed` |
| `stopped` | `fail` | `checkpoint_write_failed` |
| `stopped`, `checkpointed`, `auditing` | `fail` | `watcher_crashed`, `watcher_error` |
| `pass` | `fail` | `notification_failed` |
| any state, `fail` included | the same state | `notification_attempt` |

Two consequences follow, and a reader needs no further rule for them:

- Nothing follows `fail` except notification attempts, which leave the state at `fail`.
- A `resume` follows an `audit_verdict` entry that moved the record to `pass`, because `pass` is entered by no other transition. Section 7 adds what that entry and the `resume` must say.

## 7. Rules of a valid record

A reader MUST refuse a record that breaks any of these. Each rule names the first entry that breaks it.

1. **Form.** Every entry parses, has exactly the members of section 3, and is byte for byte its own canonical text (section 2).
2. **Order.** `schema` is `selvedge.watch-run/1`. `sequence` equals the entry's position. `previous_sha256` is `null` for sequence 0 and otherwise the digest of the previous entry. `at` is not less than the previous entry's `at`.
3. **Operation ids.** No operation id is used by two entries.
4. **Served identity.** `ledger_revision`, `manifest_root_sha256` and `envelope_sha256` are the same in every entry.
5. **Policy.** Sequence 0 has `trigger` `start`, or `record_write_failed` when even the first write failed. It carries a `policy` that meets the bounds of section 3 and a `policy_sha256` that is the digest of that policy's canonical text. No other entry carries either, and `start` appears only at sequence 0.
6. **Transitions.** `from` is the previous `to`, and the triple is in the table of section 6.
7. **Verdict.** `verdict` is `pass` on an `audit_verdict` that moves to `pass` and on every `resume`, `fail` on an `audit_verdict` that moves to `fail`, and `null` on every other entry.
8. **Incident digests.** An incident begins at an `alarm` entry, which has `checkpoint_sha256` and `evidence_sha256` both `null`. A `checkpoint_written` entry has both non-null, and they are the incident's checkpoint and evidence digests from then on. An `audit_started`, `audit_verdict` or `resume` entry has both non-null and equal to the incident's. Any other entry has each either `null` or equal to the incident's.
9. **Notices.** The notification status is determined by the trigger:
   - `resume`: under `precondition`, `delivered`, and the notice is settled by this entry with one attempt; under `retried_and_recorded`, `pending`, and the notice is opened with no attempt yet. The notice number is not zero and not used before.
   - `notification_failed`: allowed only under `precondition`, at attempt 1, for a notice not used before, with status `failed`. The notice is settled.
   - `notification_attempt`: the status is `delivered`, `failed` or `exhausted`. The notice is one opened by a `resume`, or a new notice at attempt 1 on an entry whose `to` is `fail` (a notice of the failure). The attempt number is one more than the notice's last recorded attempt, and at most *L*. `delivered` settles the notice. `failed` is allowed only below *L*. `exhausted` is allowed only at *L* and settles the notice. A settled notice has no further attempt.
   - every other trigger: `null`.
10. **Counts.** The record has at most 1,000,000 entries and at most 64 MiB.

### What a valid record shows, and what it does not

A valid record shows that the entries form an unbroken chain, that each step was one the controller may take, that the controller resumed the engine only after recording a PASS verdict for the same checkpoint and evidence, that under `precondition` a delivered notice was recorded before every resume, and that nothing but notification attempts followed a FAIL.

It does not show that an alarm was warranted, that an audit was right, that a checkpoint is faithful, or that a notice reached a person. It does not show that no event went unrecorded: the controller treats a failed write as a FAIL and still stops, and a FAIL that could not be written leaves no trace in the record (section 8). It is not signed.

It does not show that the engine halted. The controller cannot confirm a halt: `HaltEngine` has no acknowledgement, and engine events that arrive after a halt are counted in memory only (`Counters::ignored_events`) and are not recorded. An engine that ignored a halt leaves no trace in the record.

## 8. Reading the end of a record

A reader that restarts a run from a record MUST take the state of the last entry. The state is `run` only if the record has at least one entry and its last entry's `to` is `run`. In any other case the record is **not resumable**:

- A record whose last entry is in `stopped`, `checkpointed`, `auditing` or `pass` ends inside an incident: the process stopped before the controller finished it. A restart treats this as a FAIL.
- A record whose last entry is in `fail` is a FAIL.
- An empty record has never started a run.

A record can end in `run` although the controller ended in FAIL, if the write that would have said so failed. The controller emits a `Quarantine` effect on every FAIL, so that the caller can leave a marker outside the record. A restart SHOULD check for that marker as well as read the record.

## 9. Writing the record

A writer takes an exclusive lock on a sidecar file `<path>.lock`, reads and verifies everything already in the record, checks that the new entry would be accepted after it, appends the entry's canonical text, flushes the file to storage and, when it created the file, flushes the directory. An entry already in the record, byte for byte, is a replay and writes nothing. A different entry at a taken sequence number is refused.

The controller that produces entries asks for one write at a time and moves on only when the write is acknowledged as durable. The entries are chained as the controller builds them, so a write that fails leaves the record at the last durable entry.

## 10. Rules the controller keeps

These rules bind the writer, not the reader, and the crate tests them by fault injection and by random schedules.

- An audit timeout, a watcher crash or error, a failed record write and a failed checkpoint write each end in `fail`. A verdict stamped after the audit's deadline is a timeout.
- The engine is told to resume only after the entry that records the PASS, and then the entry that records the resume, are acknowledged durable. Under `precondition` it is also told to resume only after delivery is confirmed.
- After `fail`, no input produces a resume, and an acknowledgement of work begun earlier changes nothing but the notice records.
- Replaying an input with the same operation id and the same event returns no effects. The same operation id with a different event is refused.
- A notice names identifiers, digests, counts and enumerations only.
- After a failed record write, the controller writes one FAIL entry if it can and nothing further.

## 11. Limits

| Quantity | Limit |
|---|---|
| Run record size | 64 MiB |
| Entries | 1,000,000 |
| Operation id | 128 bytes |
| Notification attempts per notice | 64 |
