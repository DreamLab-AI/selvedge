# Changelog

Notable changes to this project are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

- `selvedge-tensor`: a read-only reader for GGUF (versions 2 and 3) and safetensors files, with a reproducible SHA-256 manifest, manifest diff and verification.
- `selvedge`: a command-line tool with `ls`, `meta`, `manifest`, `verify` and `diff`.
- The `selvedge.manifest/1` specification, JSON Schema and test vectors.
- An agent skill for recording, verifying and comparing model files.
- `selvedge-edit`: declared edits to tensor bytes as `selvedge.patch/1` documents bound to the base file's manifest root, with apply, invert, rebase and a check that the difference between two manifests is accounted for by a patch. Value edits for F32, F16, BF16, F64 and whole Q8_0 rows; exact zeroing of Q8_0 rows, columns and elements; raw bytes for anything.
- `selvedge-ledger`: a reviewable revision record (`selvedge.ledger/1`) with idempotent operations, stale-revision refusal and an approved-root check, and paired evaluation receipts (`selvedge.receipt/1`).
- `selvedge-audit`: weight statistics that need no forward pass: the difference between two files, a summary of a low-rank adapter, and a per-neuron census of feed-forward blocks.
- `selvedge`: the `patch`, `ledger`, `receipt` and `audit` command groups.
- `selvedge-tensor`: encoders matching the decoders, `canonical_json` and `sha256_hex`.
- Specifications and JSON Schemas for patches, ledgers, receipts and panels, with test vectors.
