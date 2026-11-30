# Changelog

Notable changes to this project are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

- `selvedge-tensor`: a read-only reader for GGUF (versions 2 and 3) and safetensors files, with a reproducible SHA-256 manifest, manifest diff and verification.
- `selvedge`: a command-line tool with `ls`, `meta`, `manifest`, `verify` and `diff`.
- The `selvedge.manifest/1` specification, JSON Schema and test vectors.
- An agent skill for recording, verifying and comparing model files.
