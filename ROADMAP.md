# Roadmap

Selvedge is version 0.1.0. All eight crates are published together at that
version. Every format is a draft version 1, and any format above file
identity may still change before 1.0. A change that would stop existing
documents verifying bumps the schema version.

| Area | Question it answers | State in 0.1.0 |
|---|---|---|
| **Identity** | Are these the same bytes as before, and what changed? | `selvedge-tensor`; the `ls`, `meta`, `manifest`, `verify` and `diff` commands. |
| **Audit** | What do the weights measure as, against a base or alone? | `selvedge-audit`; the `audit` commands. Statistics that need no forward pass, with no thresholds. |
| **Declared edits** | Can a change to the weights be declared, applied, checked, recorded and withdrawn? | `selvedge-edit` (patches) and `selvedge-ledger` (revision record and evaluation receipts); the `patch`, `ledger` and `receipt` commands. |
| **Experiment policies** | Exactly which weight-space policy was selected, constrained and measured? | `selvedge-policy`; `selvedge policy check`. Validation and digest only. |
| **Runtime watch** | Did a neuron leave the envelope its calibration corpus set, and what did the controller do next? | `selvedge-envelope` (envelope record and scoring arithmetic) and `selvedge-watch` (alert-response controller and run record); `selvedge envelope inspect` and `selvedge watch verify`. Tested against a simulated engine only. |

## Identity

- Decoding for the K-quant, IQ and other block types. They are already
  listed, sized and hashed. Decoding will be tested against llama.cpp's
  reference implementation.
- Prebuilt binaries for Linux, macOS and Windows.
- A fuzzing target run continuously.
- A second, independent implementation of the manifest specification, to
  show the specification is sufficient.
- A record that ties the manifests of a sharded model or a whole deployment
  (files, chat template, server flags, adapters) together.

## Audit

- Measurements of the audit statistics on public checkpoints, so that a
  reader can tell an ordinary value from an unusual one. Until then the
  reports give numbers and rankings with no thresholds.
- A published false-positive rate before any detection claim. No such claim
  is made today.
- Activation-based scans: how often each neuron is used on given inputs, and
  what it costs to silence the unused ones. These need a forward pass with
  hooks, which will live outside the hardened reader so that it keeps its
  small dependency set.

## Declared edits

- Value edits for quantised types beyond Q8_0 rows. Today other quantised
  tensors can be patched as raw bytes only.
- Edits to metadata, such as a chat template. Version 1 of the patch format
  changes tensor bytes only and never the file's layout.
- An adapter carrier: exporting a patch as a low-rank adapter that a server
  can load and unload, bound to the digest of the base it was made for. It
  will not ship until a test shows the adapter and the in-place edit give
  matching outputs on a small model, and the claim will be "equivalent within
  a measured tolerance", never "identical".

## Experiment policies

- A receipt verifier that rejects an experiment record whose declared
  constraints, split lock or policy digest do not match the policy it cites.
- Binding of experiment records to the policy digest, model revision, split
  roles, seeds, code revision and runtime environment.
- Static weight carriers and run-time activation carriers stay distinct policy
  types; only the former may claim equivalence with a file patch.

## Runtime watch

- An engine hook: a patched llama.cpp build that reduces each layer's
  activations to one alarm flag per token and saves and restores sequence
  state, checked against a PyTorch reference on the same tokens, with its
  throughput cost measured, before any deployment claim.
- A halt acknowledgement from the engine. Today the controller cannot confirm
  that the engine stopped.
- Reloading operation ids from the run record when a controller restarts.
  Today they are held in memory for the life of one controller.
- An audit stage: a locally hosted watcher model from a different family,
  classification only, with the evidence bundle as input.
- Stated limits that will not go away: a monitor is a detector, so a
  detector-aware attacker can route a payload through frequently used
  neurons. An alert is evidence and silence is not assurance. A quantised
  build needs its own envelope. False halts cost availability, which is why
  the default response resumes after a passed audit.

## Out of scope

- Signing and key management. Use an established tool around the manifest,
  the patch, the ledger head and the run record.
- Downloading models.
- Running inference inside the hardened crates. Evaluation outcomes in a
  receipt, and alarm flags given to the watch, are supplied by the caller.
- Deciding which model, edit or policy is fit for use. Validation and digest
  binding establish identity and internal consistency, not a verdict.
