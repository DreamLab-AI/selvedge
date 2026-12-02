# Specifications and design notes

Every Selvedge format is a **draft, version 1**, and may change before 1.0. A change that would stop existing documents verifying bumps the schema version. Each specification names its reference implementation; where the two disagree, report it as a bug.

## Formats

| Document | Formats | Reference crate | JSON Schema |
|---|---|---|---|
| [manifest-spec.md](manifest-spec.md) | `selvedge.manifest/1`: per-tensor identity of one GGUF or safetensors file, its canonical text and root digest | `selvedge-tensor` | [manifest](../schema/selvedge.manifest-1.schema.json) |
| [patch-spec.md](patch-spec.md) | `selvedge.patch/1`: a declared, hash-bound byte edit, and the edit request it is built from | `selvedge-edit` | [patch](../schema/selvedge.patch-1.schema.json) |
| [ledger-spec.md](ledger-spec.md) | `selvedge.ledger/1`, `selvedge.panel/1`, `selvedge.receipt/1`: the revision record of a model file, and paired-evaluation receipts | `selvedge-ledger` | [ledger](../schema/selvedge.ledger-1.schema.json), [panel](../schema/selvedge.panel-1.schema.json), [receipt](../schema/selvedge.receipt-1.schema.json) |
| [envelope-spec.md](envelope-spec.md) | `selvedge.envelope/1`: per-neuron activation envelopes, token scores, thresholds and device comparability | `selvedge-envelope` | |
| [watch-run-spec.md](watch-run-spec.md) | `selvedge.watch-run/1`: the append-only run record of the runtime-watch controller | `selvedge-watch` | |
| [expectations/policy-lab.md](expectations/policy-lab.md) | `selvedge.policy/1`: the behaviours the policy validator promises, with their tests | `selvedge-policy` | [policy](../schema/selvedge.policy-1.schema.json) |

Canonical text, the form over which every record's own digest is taken, is defined once, in section 11 of the manifest specification, and every other format reuses it. Digests of model files, tensors and regions cover stored bytes, not text.

## Design notes

- [threat-model.md](threat-model.md): what each record is worth, who the attacker is, and where each guarantee stops.
- [audit-design.md](audit-design.md): what can be measured about undeclared weight edits, what `selvedge-audit` implements, and its limits.

## How the records bind each other

Each arrow is a digest or reference that one record holds to another, as listed in the member tables of the specifications. A `selvedge.policy/1` document stands alone: `selvedge policy check` prints its canonical SHA-256 for an experiment record to cite. (The watch policy inside a run record is a different object, defined in the run-record specification.)

```mermaid
flowchart RL
    manifest["selvedge.manifest/1<br/>root_sha256, file_sha256"]
    patch["selvedge.patch/1"] -->|"base_root, candidate_root,<br/>file digests, tensor digests"| manifest
    receipt["selvedge.receipt/1"] -->|"base_root, candidate_root"| manifest
    receipt -->|"panel_sha256"| panel["selvedge.panel/1"]
    ledger["selvedge.ledger/1 entry"] -->|"root, base_root, candidate_root"| manifest
    ledger -->|"patch_sha256"| patch
    ledger -->|"receipt check"| receipt
    envelope["selvedge.envelope/1"] -->|"model_root"| manifest
    run["selvedge.watch-run/1 entry"] -->|"manifest_root_sha256"| manifest
    run -->|"envelope_sha256"| envelope
    run -->|"ledger_revision"| ledger
```

## The watch controller

The states and transitions of a run record, from section 6 of [watch-run-spec.md](watch-run-spec.md#6-transitions):

```mermaid
stateDiagram-v2
    direction LR
    [*] --> run
    run --> run : start (first entry only)
    run --> stopped : alarm
    stopped --> checkpointed : checkpoint_written
    checkpointed --> auditing : audit_started
    auditing --> pass : audit_verdict (pass)
    pass --> run : resume
    run --> fail : record_write_failed
    stopped --> fail : checkpoint_write_failed, watcher_crashed, watcher_error, record_write_failed
    checkpointed --> fail : watcher_crashed, watcher_error, record_write_failed
    auditing --> fail : audit_verdict (fail), audit_timeout, watcher_crashed, watcher_error, record_write_failed
    pass --> fail : notification_failed, record_write_failed
    note right of fail
        Terminal. Every state, fail included, may also
        record notification_attempt and stay where it is.
    end note
```

## Test vectors

[`../testdata/`](../testdata/README.md) holds synthetic files with their canonical manifests and patch vectors, with pinned digests. They are part of the manifest and patch specifications: a conforming implementation reproduces them byte for byte.
