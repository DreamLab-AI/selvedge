# Roadmap

Selvedge is built in three tiers. All three have working code. None is released, and the formats of the second and third may still change.

| Tier | Question it answers | State |
|---|---|---|
| **1. Identity** | Are these the same bytes as before, and what changed? | Implemented: `selvedge-tensor` and the `ls`, `meta`, `manifest`, `verify` and `diff` commands. |
| **2. Audit** | What do the weights measure as, against a base or alone? | Implemented for scans that need no forward pass: `selvedge-audit` and the `audit` commands. Statistics only. Scans that need activations are not built. See [docs/audit-design.md](docs/audit-design.md). |
| **3. Declared edits** | Can a change to the weights be declared, applied, checked, recorded and withdrawn? | Implemented on files: `selvedge-edit` (patches) and `selvedge-ledger` (revision record and evaluation receipts), with the `patch`, `ledger` and `receipt` commands. A low-rank adapter carrier is not built. |

## Tier 1, before a first release

- Decoding for the K-quant, IQ and other block types. They are already listed, sized and hashed. Decoding will be tested against llama.cpp's reference implementation.
- Prebuilt binaries for Linux, macOS and Windows.
- A fuzzing target run continuously.
- A second, independent implementation of the manifest specification, to prove the specification is sufficient.
- Publication to crates.io, `selvedge-tensor` first. The other crates stay unpublished until their formats settle.

## Tier 2

- Measurements of the audit statistics on clean public checkpoints, so that a reader can tell an ordinary value from an unusual one. Until then the reports give numbers and rankings with no thresholds.
- A published false-positive rate before any detection claim. No such claim is made today.
- Activation-based scans: how often each neuron is used on given inputs, and what it costs to silence the unused ones. These need a forward pass with hooks, which will live in a separate crate or outside this repository so that the reader keeps its small dependency set.

## Tier 3

- Value edits for quantised types beyond Q8_0 rows. Today other quantised tensors can be patched as raw bytes only.
- Edits to metadata, such as a chat template. Version 1 of the patch format changes tensor bytes only and never the file's layout.
- An adapter carrier: exporting a patch as a low-rank adapter that a server can load and unload, bound to the digest of the base it was made for. It will not ship until a test shows the adapter and the in-place edit give matching outputs on a small model, and the claim will be "equivalent within a measured tolerance", never "identical".
- Signing of patches and ledger heads with an established tool.

## Out of scope

- Signing and key management. Use an established tool around the manifest, the patch and the ledger head.
- Downloading models.
- Running inference. Evaluation outcomes in a receipt are supplied by the caller.
