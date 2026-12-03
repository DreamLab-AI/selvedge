# Changelog

Notable changes to this project are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor version may change a format or an API.

## Unreleased

## 0.1.1

All eight crates move to 0.1.1 together. No format or API changes beyond one addition.

### Changed

- `selvedge-envelope`: the measured recomputation tolerances are restated from 54 envelopes recomputed on two NVIDIA RTX 6000 Ada cards and one RTX A6000. A stored envelope reproduced to about 2e-16 relative on one card; on a second card of the same architecture it differed by up to about 3e-3, and on the other architecture by up to about 1e-2. 0.1.0 documented agreement to about 2e-16 on any card of the same architecture and 2e-4 across architectures. `MEASURED_SAME_ARCHITECTURE_REL` is now 3e-3 and `MEASURED_CROSS_ARCHITECTURE_REL` 1e-2, and the same-architecture comparability result advises recomputing the envelope on the scoring hardware.

### Added

- `selvedge-envelope`: `MEASURED_SAME_CARD_REL` (2e-16), the agreement measured on the card that computed an envelope.

## 0.1.0

First release. All eight crates are published together at this version, with a minimum supported Rust version of 1.85. Every format is a draft version 1.

### Added

- `selvedge-tensor` 0.1.0: a read-only, hardened reader for GGUF (versions 2 and 3) and safetensors files; the `selvedge.manifest/1` manifest with per-tensor, per-metadata-value and unclaimed-region SHA-256 digests; manifest diff and verification; layout lints; canonical JSON; value decoding for F32, F16, BF16, F64, Q8_0 and integer types; escaping of untrusted text for the terminal.
- `selvedge-audit` 0.1.0: static weight statistics with no forward pass: deltas from a declared base, LoRA adapter summaries and feed-forward neuron censuses. Measurements only, with no thresholds.
- `selvedge-edit` 0.1.0: the `selvedge.patch/1` declared, hash-bound byte edit, and the `selvedge.edit-request/1` request it is built from: author, apply (no-clobber, re-read and checked before rename), invert, rebase and explain. Values for F32, F16, BF16 and F64, and Q8_0 rows requantised as llama.cpp's reference quantiser does.
- `selvedge-ledger` 0.1.0: the `selvedge.ledger/1` revision record (init, promote, rollback, with stale-head refusal, idempotent replay, file locking and anchored verification), the `selvedge.panel/1` panel and the `selvedge.receipt/1` paired-evaluation receipt.
- `selvedge-policy` 0.1.0: validation and canonical SHA-256 of `selvedge.policy/1` experiment policies for weight-space interventions.
- `selvedge-envelope` 0.1.0: the `selvedge.envelope/1` per-neuron activation envelope record, its construction from a census with a reconstruction check, token scores, thresholds at a rate per 1,000 tokens, and device comparability. The arithmetic reproduces a PyTorch reference bit for bit.
- `selvedge-watch` 0.1.0: the alert-response controller for a runtime watch (halt, checkpoint, audit, resume or fail, with a declared trigger and notification policy) and its hash-chained `selvedge.watch-run/1` run record, with a verifier and a deterministic simulated engine.
- `selvedge` 0.1.0: the command-line tool: `ls`, `meta`, `manifest`, `verify`, `diff`; `patch build|apply|invert|rebase|explain|show`; `ledger init|show|check-promote|promote|check-rollback|rollback|verify`; `receipt`; `audit delta|adapter|census`; `policy check`; `watch verify`; `envelope inspect`.
- Specifications for every format, JSON Schemas for the manifest, patch, ledger, panel, receipt and policy formats, synthetic test vectors with pinned digests, a threat model, and an agent skill for the command.
