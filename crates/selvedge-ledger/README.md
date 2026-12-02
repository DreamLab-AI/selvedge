# selvedge-ledger

A reviewed revision history for one model file, and paired-evaluation receipts. Both are canonical JSON documents that a person can review in version control.

A ledger (`selvedge.ledger/1`) records which manifest root was head after each change. Each root is the `root_sha256` of a `selvedge.manifest/1` document computed by [`selvedge-tensor`](https://crates.io/crates/selvedge-tensor).

- `init` names the first root.
- `promote` moves the head from `base_root` to `candidate_root`. It records the reviewer, the operation id, the digest of the patch document if there is one, and evidence digests. It may also carry a receipt with its verdict.
- `rollback` returns the head to the root of an earlier revision. It is a new entry: history is never deleted.

Every write follows three rules:

- An operation id is unique. Replaying the identical operation changes nothing. Reusing the id with other inputs is an error.
- A write names the revision it expects to be current. If that revision is stale, the write is refused.
- A promote names the root computed from the actual candidate file and the root the reviewer approved. If they differ, the promote is refused.

A receipt (`selvedge.receipt/1`) takes a panel (`selvedge.panel/1`) of cases. For each case the caller says whether the base model and the candidate model got it right. The receipt counts the cases that both got right, that the candidate fixed, that the candidate regressed, and that both got wrong. It is bound to both roots and to the panel's digest. A `Policy` turns the counts into pass or fail.

The formats, the rules and the file handling are specified in [`docs/ledger-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/ledger-spec.md).

## Example

```rust
use selvedge_ledger::{Digest, LedgerFile, Operation, OperationId, Promotion, Reviewer};

let dir = tempfile::tempdir()?;
let ledger = LedgerFile::new(dir.path().join("model.ledger.json"));
let reviewer = Reviewer::new("reviewer")?;
// In real use, each root comes from `selvedge_ledger::file_root(path)`.
let v0 = Digest::of(b"manifest of the original file");
let v1 = Digest::of(b"manifest of the edited file");

ledger.init(&OperationId::new("init")?, &reviewer, &v0)?;
let op = Operation::new(OperationId::new("edit-1")?, reviewer, 0);
ledger.promote(&op, &Promotion::new(v0, v1.clone(), v1.clone()))?;

let state = ledger.load()?;
assert_eq!(state.head().head_root(), &v1);
println!("{}", state.history_text());
# Ok::<(), Box<dyn std::error::Error>>(())
```

## What it does not do

- **It does not sign anything.** Anyone who can write the ledger file can rewrite all of it, and the result still verifies. Each entry carries the digest of the previous entry. Rewriting the history therefore shows up only against a head digest that you keep somewhere the ledger's writers cannot reach.
- **It does not evaluate.** The outcome of each case is supplied by the caller. A receipt does not show that anything was measured, or how.
- **It does not authenticate reviewers.** A reviewer name is a label.
- **It does not inspect weights.** Promotion records a review; it says nothing about the weights themselves.

## Licence

Licensed under either of the Apache License 2.0 or the MIT License, at your option.
