# selvedge-audit

Static statistics over the weights of a GGUF or safetensors model file, read through [`selvedge-tensor`](https://crates.io/crates/selvedge-tensor). Nothing here needs a forward pass, a GPU or a machine-learning framework.

Three scans:

- **Delta** between a declared base file and a candidate with the same tensor directory: for each tensor whose stored bytes differ, the changed rows and columns, an upper bound on the rank of the difference, its Frobenius norm, largest element and size relative to the base, and its singular values when the changed submatrix is small.
- **Adapter summary** for a llama.cpp LoRA adapter GGUF: per target, the rank, the scale llama.cpp applies and the norms of the implied update, overall and per row and column, and its singular-value statistics (stable rank, effective rank, energy in the largest value), all computed from two small Gram matrices without forming the product.
- **Neuron census** of feed-forward blocks: per-neuron gate, up and down norms and the gate/up cosine, with robust z-scores and top-K rankings, and an optional, expensive comparison of down columns with the rows of an output embedding.

Every scan returns a deterministic report that serialises with serde and prints as compact text.

## What the numbers mean

They are measurements meant to direct a human reviewer's attention. They are not verdicts. An unremarkable report shows nothing about the safety of a file: an edit can be built to look ordinary on every statistic computed here. A remarkable one shows only that a number is large, and trained models produce large numbers too. Thresholds are the caller's. The design and its limits are in [`docs/audit-design.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/audit-design.md).

## Example

```rust
use selvedge_audit::{delta, DeltaOptions};
use selvedge_tensor::TensorFile;

fn file(values: &[f32]) -> Result<TensorFile, Box<dyn std::error::Error>> {
    let header = br#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let mut bytes = u64::try_from(header.len())?.to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(TensorFile::from_bytes(bytes)?)
}

let base = file(&[1.0, 2.0, 3.0, 4.0])?;
let candidate = file(&[1.0, 2.0, 3.0, 5.0])?;
let report = delta(&base, &candidate, &DeltaOptions::default())?;
assert_eq!(report.changed.len(), 1);
println!("{report}");
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Limits

- Values are decoded for F32, F16, BF16, F64, Q8_0 and integer types. For K-quant, IQ and other block types the delta reports which rows and bytes differ but no value statistics, the adapter summary skips such targets and the census skips such blocks, each with a stated reason.
- No scan runs the model. Questions about how often a neuron fires on given inputs need a forward pass and are out of scope.
- No thresholds are built in, and no report is a verdict. Measurements on public checkpoints, which would say what an ordinary value looks like, have not been made.

## Licence

MIT or Apache-2.0, at your option.
