# Selvedge

**Know which weights you are running.**

Selvedge records exactly what a model weight file is, reports exactly what changed between two files, and keeps a reviewable history of every change made to one. It reads GGUF and safetensors files without loading them into a model runtime, and needs no GPU and no machine-learning framework.

It is built for settings where someone must later be able to answer, from records rather than recollection: *which bytes were served, who approved them, what changed since, and what evidence was attached when they did?* That is the governance question regulated deployments face. Selvedge answers the identity part of it precisely and stops there. It does not judge a model, and it says so throughout.

- **Identity.** A manifest holds SHA-256 digests of the whole file, the header, every metadata value, every tensor and every byte nothing else claims. Two manifests compare to name the exact keys, tensors and regions that differ, including a changed chat template, which alters behaviour without touching a weight.
- **Declared edits.** A patch states that these byte ranges of these tensors of this exact file become these bytes. It can be applied, inverted, rebased and checked against the manifests it claims to produce.
- **A revision record.** A ledger records which manifest root was approved to serve after each change, by whom, with which patch, receipt and evidence digests attached, and refuses a change prepared against a stale head.
- **Measurements, not verdicts.** Static weight statistics, experiment policies, activation envelopes and a runtime-watch run record are measurements and records for a reviewer to read.

## Install

The command-line tool:

```sh
cargo install --locked selvedge
```

The libraries, for use from Rust (minimum supported Rust version 1.85):

```sh
cargo add selvedge-tensor   # the hardened reader, manifests and diffs
cargo add selvedge-edit selvedge-ledger   # patches and the revision record
```

## A quick tour

Every command below was run from the root of this repository on its synthetic test vectors, and the output is shown as printed. Write outputs to a separate directory: `patch apply` refuses to write beside the base file unless told to.

```console
$ mkdir work
$ selvedge ls testdata/gguf-minimal.gguf
format: gguf v3
alignment: 32
file_len: 128  header_len: 96  data_offset: 96
metadata: 1  tensors: 1
lints: none
  f32                 1 tensors                8 bytes
 index  dtype        shape                                offset            len  name
     0  f32          [2]                                      96              8  w
$ selvedge manifest testdata/gguf-minimal.gguf -o work/model.manifest.json
root_sha256 e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858
$ selvedge verify testdata/gguf-minimal.gguf work/model.manifest.json
identical: sha256 0d43b1ac2ff344179ddef7f0c9186901d6f970316399494c3a59b6accd4b5f4e
```

Declare an edit, setting element 1 of tensor `w` to 0.1, then build, apply and account for it:

```console
$ selvedge patch build testdata/gguf-minimal.gguf testdata/gguf-minimal.f32-element.request.json -o work/edit.patch.json
patch_sha256 7c1c22fcbfba746f0f6a221a37ff065a1e0e569e406fd9ea4f4f5844f63f064c
candidate_root 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b
$ selvedge patch apply testdata/gguf-minimal.gguf work/edit.patch.json -o work/candidate.gguf
root_sha256 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b
$ selvedge manifest work/candidate.gguf -o work/candidate.manifest.json
root_sha256 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b
$ selvedge diff work/model.manifest.json work/candidate.manifest.json
different: sha256 0d43b1ac2ff344179ddef7f0c9186901d6f970316399494c3a59b6accd4b5f4e -> fa00aed0a12b40e20020511396e957ba0eca33aba924dd7c5470a8027c166dc4
  tensor changed: "w" [bytes]
$ selvedge patch explain work/model.manifest.json work/candidate.manifest.json work/edit.patch.json
explained: the difference is exactly the declared tensors
```

`diff` exits 1 because the files differ; `explain` exits 0 because every difference is one the patch declares. Record the base, count a paired evaluation, and promote the candidate. The panel holds the caller's own per-case outcomes; Selvedge runs no model to produce them:

```console
$ printf '%s\n' '{"schema":"selvedge.panel/1","cases":[{"id":"q1","base":true,"candidate":true},{"id":"q2","base":false,"candidate":true}]}' > work/panel.json
$ selvedge ledger init work/model.ledger.json --file testdata/gguf-minimal.gguf --op init --reviewer 'A. Reviewer'
appended: revision 0
revision     0
kind         init
operation    init
reviewer     A. Reviewer
root         e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858
previous     none
entry_sha256 1ff1fd5474d606e91737527548b68c4026bab919259707422e599f8b4b24277e
$ selvedge receipt work/panel.json --base testdata/gguf-minimal.gguf --candidate work/candidate.gguf -o work/receipt.json --policy no-regression
receipt_sha256 0da8af995aa7139fa62b5cc6f1069b0f78c84b5d8e5ddb08622ce7d6cbc1aa1c
cases 2: both_correct 1, fixed 1, regressed 0, both_wrong 0
policy regressed <= 0, fixed >= 0: pass
$ selvedge ledger promote work/model.ledger.json --expect 0 --base testdata/gguf-minimal.gguf --candidate work/candidate.gguf --approved 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b --op edit-1 --reviewer 'A. Reviewer' --patch work/edit.patch.json --receipt work/receipt.json --policy no-regression --require-pass
appended: revision 1
revision     1
kind         promote
operation    edit-1
reviewer     A. Reviewer
base         e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858
candidate    3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b
patch        7c1c22fcbfba746f0f6a221a37ff065a1e0e569e406fd9ea4f4f5844f63f064c
receipt      cases 2: both_correct 1, fixed 1, regressed 0, both_wrong 0
policy       regressed <= 0, fixed >= 0: pass (required)
previous     1ff1fd5474d606e91737527548b68c4026bab919259707422e599f8b4b24277e
entry_sha256 25a61ec7969a621a7ebe386125257abaf582b18ce51f7488502b51a0f6280550
$ selvedge ledger verify work/model.ledger.json
verified
chain: 2 entries, head revision 1
head_root 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b
head_sha256 25a61ec7969a621a7ebe386125257abaf582b18ce51f7488502b51a0f6280550
canonical: yes
$ selvedge audit delta testdata/gguf-minimal.gguf work/candidate.gguf
selvedge.audit/1 delta
base       root_sha256 e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858
           file_sha256 0d43b1ac2ff344179ddef7f0c9186901d6f970316399494c3a59b6accd4b5f4e
candidate  root_sha256 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b
           file_sha256 fa00aed0a12b40e20020511396e957ba0eca33aba924dd7c5470a8027c166dc4
delta: 1 compared, 0 unchanged, 1 changed, 0 mismatched, 0 only in base, 0 only in candidate
  w (f32): 4 of 8 bytes differ
```

`--approved` is always typed by the reviewer and never read from the candidate file, so a file swapped after review is refused rather than recorded. The [command-line README](crates/selvedge/README.md) walks through every command, including rollback, history, the audit scans, `policy check`, `envelope inspect` and `watch verify`.

## How the pieces fit

From a file to a recorded, reviewed change:

```mermaid
flowchart LR
    file[("model file<br/>GGUF or safetensors")] -->|"selvedge manifest"| manifest["manifest<br/>selvedge.manifest/1"]
    request["edit request"] -->|"selvedge patch build"| patch["patch<br/>selvedge.patch/1"]
    file --> patch
    patch -->|"selvedge patch apply"| candidate[("candidate file")]
    candidate -->|"selvedge manifest"| cmanifest["candidate manifest"]
    manifest -->|"selvedge diff"| diff["manifest diff"]
    cmanifest --> diff
    patch -->|"selvedge patch explain"| diff
    panel["panel<br/>selvedge.panel/1<br/>outcomes from the caller"] -->|"selvedge receipt"| receipt["receipt<br/>selvedge.receipt/1"]
    patch -->|"--patch"| ledger["ledger<br/>selvedge.ledger/1"]
    receipt -->|"--receipt"| ledger
    diff -.->|"--evidence"| ledger
    manifest -.->|"root digest"| ledger
    cmanifest -.->|"root digest"| ledger
```

The crate graph, from `cargo metadata`. Only `selvedge-tensor` parses model files, and it depends on no other Selvedge crate, so the hardened reader's dependency set stays small and auditable:

```mermaid
flowchart BT
    subgraph reader["Hardened reader: no Selvedge dependencies"]
        tensor["selvedge-tensor<br/>GGUF and safetensors reader,<br/>manifests, diffs, canonical JSON<br/>external: half, memmap2, safetensors,<br/>serde, serde_json, sha2, thiserror"]
    end
    audit["selvedge-audit<br/>weight statistics"]
    edit["selvedge-edit<br/>declared patches"]
    ledger["selvedge-ledger<br/>revision record, receipts"]
    policy["selvedge-policy<br/>experiment policies"]
    envelope["selvedge-envelope<br/>activation envelopes"]
    watch["selvedge-watch<br/>alert-response controller"]
    cli["selvedge<br/>command line"]
    audit --> tensor
    edit --> tensor
    ledger --> tensor
    policy --> tensor
    envelope --> tensor
    watch --> tensor
    watch --> ledger
    cli --> audit
    cli --> edit
    cli --> ledger
    cli --> policy
    cli --> envelope
    cli --> watch
    cli --> tensor
    classDef core fill:#e8f1fb,stroke:#1f5fa8,stroke-width:2px,color:#0b2545
    class tensor core
```

## Crates

| Crate | What it does | Docs |
|---|---|---|
| [`selvedge-tensor`](crates/selvedge-tensor) | Read-only, hardened reader for GGUF (v2, v3) and safetensors; manifests, diffs, verification and canonical JSON. | [docs.rs](https://docs.rs/selvedge-tensor) |
| [`selvedge-audit`](crates/selvedge-audit) | Static weight statistics: deltas from a base, LoRA adapter summaries, feed-forward neuron censuses. | [docs.rs](https://docs.rs/selvedge-audit) |
| [`selvedge-edit`](crates/selvedge-edit) | Declared, hash-bound byte edits: author, apply, invert, rebase and explain. | [docs.rs](https://docs.rs/selvedge-edit) |
| [`selvedge-ledger`](crates/selvedge-ledger) | Reviewed revision history of a model file, and paired-evaluation receipts. | [docs.rs](https://docs.rs/selvedge-ledger) |
| [`selvedge-policy`](crates/selvedge-policy) | Validated, hash-bound experiment policies for weight-space interventions. | [docs.rs](https://docs.rs/selvedge-policy) |
| [`selvedge-envelope`](crates/selvedge-envelope) | Per-neuron activation envelopes: construction, token scores, thresholds and device comparability. | [docs.rs](https://docs.rs/selvedge-envelope) |
| [`selvedge-watch`](crates/selvedge-watch) | Alert-response controller for a runtime watch, and its append-only run record. | [docs.rs](https://docs.rs/selvedge-watch) |
| [`selvedge`](crates/selvedge) | The command-line tool over all of the above. | [README](crates/selvedge/README.md) |

## The runtime watch

The watch is the one part of Selvedge that concerns a model while it serves. A detector outside Selvedge scores each token against an activation envelope; `selvedge-envelope` defines that envelope and its arithmetic.

```mermaid
flowchart TD
    subgraph build["Build: once per model and calibration corpus"]
        census{"census given,<br/>no zero w_norm?"}
        direct["direct envelope<br/>max |a| over the corpus"]
        census -->|"yes"| stored["stored envelope<br/>E = U_incl0 / w_norm, binary64"]
        stored --> check{"reconstruction check<br/>rel <= RECON_TOL?"}
        direct --> check
        check -->|"yes"| sv["stored values<br/>kind stored_from_census"]
        check -->|"no"| dv["direct values<br/>kind direct"]
        census -->|"no"| dv
        direct --> dv
        sv --> record["envelope record, selvedge.envelope/1<br/>model root, corpus, device, construction"]
        dv --> record
        record --> digest["canonical JSON and SHA-256"]
    end
    subgraph score["Score: per token, at serving time"]
        denom["denominators<br/>E + delta_frac x block median, binary32"] --> tok["token score<br/>max over the watchlist of |a| / denom"]
        benign["scores on a benign split"] --> tau["threshold tau<br/>k-th largest score at a rate per 1,000"]
        tok --> alarm{"score >= tau?"}
        tau --> alarm
        alarm -->|"yes"| flag["alarm flag, to selvedge-watch"]
    end
    record --> denom
    record -.->|"device record"| comp["comparability with the scoring device:<br/>same architecture, cross architecture,<br/>incompatible settings or unknown"]
```

`selvedge-watch` turns per-token alarm flags into a response under a declared policy, and writes each step to a hash-chained run record. Every state and transition below is taken from the controller's `State` type and the transition table of the [run-record specification](docs/watch-run-spec.md#6-transitions):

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

The engine resumes only after the PASS entry is acknowledged durable. A timeout, a watcher crash or error and a failed write all end in `fail`, and `fail` is terminal.

## Formats and specifications

Every format is a **draft, version 1**. Each specification is written to be sufficient for a second implementation, and where a specification and its crate disagree, that is a bug. See the [specification index](docs/README.md).

| Format | Specification | JSON Schema |
|---|---|---|
| `selvedge.manifest/1` | [manifest-spec.md](docs/manifest-spec.md) | [schema](schema/selvedge.manifest-1.schema.json) |
| `selvedge.patch/1` | [patch-spec.md](docs/patch-spec.md) | [schema](schema/selvedge.patch-1.schema.json) |
| `selvedge.ledger/1`, `selvedge.panel/1`, `selvedge.receipt/1` | [ledger-spec.md](docs/ledger-spec.md) | [ledger](schema/selvedge.ledger-1.schema.json), [panel](schema/selvedge.panel-1.schema.json), [receipt](schema/selvedge.receipt-1.schema.json) |
| `selvedge.policy/1` | [expectations](docs/expectations/policy-lab.md) | [schema](schema/selvedge.policy-1.schema.json) |
| `selvedge.envelope/1` | [envelope-spec.md](docs/envelope-spec.md) | |
| `selvedge.watch-run/1` | [watch-run-spec.md](docs/watch-run-spec.md) | |

Also here: the [threat model](docs/threat-model.md), the [audit design](docs/audit-design.md), synthetic [test vectors](testdata/README.md) with pinned digests, and an [agent skill](skills/selvedge/SKILL.md) that teaches a coding agent to use the command and to report its results without overclaiming.

## What Selvedge does not do

- **No detection and no assurance.** Nothing in Selvedge says a model is fit to run or free of tampering. A manifest that matches the publisher's says you hold the bytes the publisher released, not that those bytes behave well. Audit statistics are measurements with no built-in thresholds: an edit can be built to look ordinary on every one of them. An envelope score says activations went beyond a calibration corpus, nothing more.
- **No K-quant decoding.** Values are decoded for F32, F16, BF16, F64, Q8_0 and integer types. K-quant, IQ and other block types are listed, sized and hashed, but their values are not decoded, so audit statistics and value edits are unavailable for them.
- **No signing.** Manifests, patches, ledgers, receipts and run records are unsigned. Anyone who can replace a file can replace a record stored beside it. Keep records where the file's writer cannot reach them, and sign them with an established tool if you need proof of origin.
- **No multi-file serving record.** Selvedge identifies one file at a time. A sharded model, or a full deployment with its chat template, server flags and adapters, needs one manifest per file and a record tying them together, which Selvedge does not provide.
- **No confirmed engine halt.** The watch controller asks the engine to halt but cannot confirm that it did: the halt has no acknowledgement, and an engine that ignored it leaves no trace in the run record.
- **Simulated engine only.** The watch has been tested against a deterministic simulated engine, not a real serving engine.
- **Operation ids are held in memory.** The watch controller recognises a replayed input only within its own lifetime. After a restart, it does not reload operation ids from the run record.
- **No inference, no downloads.** The hardened crates never run a model or fetch a file. Evaluation outcomes in a receipt, and alarm flags given to the watch, come from the caller.

The [threat model](docs/threat-model.md) sets out what each record is worth and where it stops. The [roadmap](ROADMAP.md) lists what is planned.

## Status

Version 0.1.0, with a minimum supported Rust version of 1.85. The CI workflow runs the tests on Linux, macOS and Windows, and on Rust 1.85. Before 1.0 the formats may change; a change that would stop existing documents verifying bumps the schema version. See the [changelog](CHANGELOG.md).

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md). A crash, hang or parser disagreement on a crafted file is a security bug: report it privately as [SECURITY.md](SECURITY.md) describes, not in a public issue.

## Citing

If you use Selvedge in research, please cite it using the metadata in [CITATION.cff](CITATION.cff). GitHub's "Cite this repository" button reads the same file.

Each release is archived on Zenodo. [10.5281/zenodo.24829994](https://doi.org/10.5281/zenodo.24829994) always resolves to the latest release; version 0.1.1 is [10.5281/zenodo.24829995](https://doi.org/10.5281/zenodo.24829995).

## Licence

Either the [Apache License 2.0](LICENSE-APACHE) or the [MIT License](LICENSE-MIT), at your option.
