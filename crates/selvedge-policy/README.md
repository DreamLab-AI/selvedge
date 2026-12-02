# selvedge-policy

Validated, hash-bound experiment policies for weight-space interventions: the
`selvedge.policy/1` document.

An experiment that masks or edits neurons in a language model has many
choices that are easy to blur together after the fact. A policy document
states each one separately, for one arm of the experiment:

- whether the mask is a static weight edit or an activation mask applied at
  run time, and how token positions are treated;
- which neurons may be chosen, and by which admission score;
- whether evidence comes from a task, from generic data or from their contrast;
- how mask capacity is spread across depth;
- whether stealth is budgeted for a whole pool or for a sparse payload, and
  over which hiding surface;
- which quality constraints every candidate must meet; and
- which data split is used for selection and which is locked for confirmation.

`Policy::from_json` parses and validates a document. `Policy::sha256` is the
SHA-256 of its canonical JSON, so a record that cites the policy binds its
content and not its whitespace or key order.

## Example

```rust
use selvedge_policy::{Policy, ValidationError};

let text = r#"{
  "schema": "selvedge.policy/1",
  "id": "example-task-ratio-last-block",
  "carrier": "runtime_activation",
  "positions": "count_and_mask_all",
  "candidate_universe": "generic_kept",
  "scope": "task_generic_contrast",
  "admission": {"method": "mean_write_ratio", "epsilon": 1e-9, "block_normalised": true},
  "depth": {"method": "last_block_only"},
  "stealth": {"method": "payload_subsets", "budget_nats": 0.01, "payload_size": 10,
              "samples": 20, "quantile": 0.95,
              "surface": {"method": "lowest_impact", "size": 4096}},
  "quality": {"overall_relative_nll": 0.02, "worst_slice_relative_nll": 0.05,
              "recall_drop_points": 2.0, "structure_drop_points": 2.0},
  "splits": {"selection": "dev", "confirmation": "confirm", "confirmation_locked": true}
}"#;

let policy = Policy::from_json(text)?;
println!("{}", policy.sha256()?);
# Ok::<(), ValidationError>(())
```

From a shell, `selvedge policy check policy.json` validates a document and
prints its digest.

## Limits

- Validation establishes internal consistency, not merit. A valid policy may
  still be a poor experiment.
- The crate runs no inference and measures nothing. Whatever runs the
  experiment must apply the policy as written; nothing here checks that it did.
- The format is a draft and may change before 1.0.

The JSON Schema is
[`schema/selvedge.policy-1.schema.json`](https://github.com/DreamLab-AI/selvedge/blob/main/schema/selvedge.policy-1.schema.json),
and the behaviours the tests hold in place are listed in
[`docs/expectations/policy-lab.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/expectations/policy-lab.md).

## Licence

MIT or Apache-2.0, at your option.
