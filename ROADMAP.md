# Roadmap

Selvedge is built in three tiers. Only the first exists.

| Tier | Question it answers | State |
|---|---|---|
| **1. Identity** | Are these the same bytes as before, and what changed? | Implemented: `selvedge-tensor` and the `selvedge` command. Pre-release. |
| **2. Audit** | Does this file hold capacity that looks like an undeclared edit? | Design only. See [docs/audit-design.md](docs/audit-design.md). |
| **3. Declared edits** | Can a small change to the weights be proposed, reviewed, applied, measured and withdrawn, with a receipt? | Research. Not in this repository. |

## Tier 1, before a first release

- Decoding for the K-quant, IQ and other block types. They are already listed, sized and hashed. Decoding will be tested against llama.cpp's reference implementation.
- Prebuilt binaries for Linux, macOS and Windows.
- A fuzzing target run continuously.
- A second, independent implementation of the manifest specification, to prove the specification is sufficient.
- Publication to crates.io.

## Tier 2

- `selvedge-audit`: the weights-only scans. Per-neuron concentration of an adapter or a fine-tune against its declared base, and static features of feed-forward neurons.
- A published false-positive rate on clean public checkpoints before any detection claim.
- Activation-based probes, which need a forward pass with hooks and may live outside this repository.

## Tier 3

Declared edits need a way to carry a small change to a served model and take it away again. The intended carrier is a low-rank adapter, bound by a receipt to the digest of the base it was made for. The lifecycle of proposing, admitting and withdrawing an edit exists today only for small research networks.

## Out of scope

- Signing and key management. Use an established tool around the manifest.
- Downloading models.
- Running inference.
