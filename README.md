# Selvedge

**Know which weights you are running.** Selvedge records the identity of a model file, down to each tensor and each metadata key, and tells you exactly what changed when it no longer matches.

It reads GGUF and safetensors files directly. It needs no GPU, no Python and no machine-learning framework.

> **Status: pre-release.** The command and all four libraries work and are tested. Identity manifests are the first planned stable release surface. The declared-edit, ledger and static-audit formats are experimental before 1.0; activation-based scans and a low-rank adapter carrier are not built. Nothing is published to crates.io yet.

## Why

A model checkpoint is tens of gigabytes that you download once and then trust for months. A whole-file checksum tells you whether it changed. It does not tell you what changed, and the answer matters:

- An edit to the chat template or the tokeniser changes how a model behaves without touching a single weight.
- A few rewritten neurons are enough to plant a hidden behaviour in a language model ([arXiv:2611.15118](https://arxiv.org/abs/2611.15118)).
- Bytes can sit in padding, between tensors or after the last one, where no loader looks.

Selvedge gives every part of the file its own SHA-256 digest, so a change made after you recorded the file has a name. A change that was already in the file when you recorded it verifies cleanly.

## Sixty seconds

```console
$ selvedge ls model.gguf
format: gguf v3
alignment: 32
file_len: 128  header_len: 96  data_offset: 96
metadata: 1  tensors: 1
lints: none
  f32                 1 tensors                8 bytes
 index  dtype        shape                                offset            len  name
     0  f32          [2]                                      96              8  w

$ selvedge manifest model.gguf -o model.manifest.json
root_sha256 e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858

$ printf '\377' | dd of=model.gguf bs=1 seek=96 conv=notrunc status=none   # change one byte

$ selvedge verify model.gguf model.manifest.json; echo "exit $?"
different: sha256 0d43b1ac2ff344179ddef7f0c9186901d6f970316399494c3a59b6accd4b5f4e -> ca66ddcd7f23e3627839164304730b25bfa3172fe26f5518b4a6ca368ed41153
  tensor changed: "w" [bytes]
exit 1
```

That is real output on [`testdata/gguf-minimal.gguf`](testdata/README.md). On a 31 GB checkpoint the same `manifest` step took 13 seconds on a workstation CPU with SHA extensions and the file in page cache.

## Install

Selvedge builds from source with Rust 1.85 or later.

```sh
git clone https://github.com/DreamLab-AI/selvedge
cd selvedge
cargo install --locked --path crates/selvedge
```

## Commands

| Command | What it does |
|---|---|
| `selvedge ls <file>` | Format, layout, lints, totals by tensor type and one line per tensor. |
| `selvedge meta <file> [key]` | Metadata keys with a preview; with a key, the full value. |
| `selvedge manifest <file> [-o out.json]` | Write the manifest. |
| `selvedge verify <file> <manifest.json>` | Recompute and compare. |
| `selvedge diff <a.json> <b.json> [--json]` | Compare two manifests. |
| `selvedge patch build\|apply\|invert\|rebase\|explain\|show` | Build, apply, invert, rebase and account for a declared byte-level edit. |
| `selvedge ledger init\|show\|check-promote\|promote\|check-rollback\|rollback\|verify` | A hash-chained record of approved edits to a file's identity. |
| `selvedge receipt` | Summarise a candidate against a policy. |
| `selvedge audit delta\|adapter\|census` | Report statistics on a change, an adapter or a file's neurons. No verdicts. |

Every command exits **0** on success and **2** on an error (unreadable file, not a model file, malformed input). Commands that compare also exit **1** when they find a difference or a check fails: `verify`, `diff`, `ledger show` against a root that is not the head, and `receipt` under `--require-pass`. `audit` never exits 1. The [command reference](crates/selvedge/README.md) gives each command's exact codes and full examples.

## What a manifest covers

| Part | Digest over |
|---|---|
| Whole file | Every byte. Equal to `sha256sum`, so it can be compared with a publisher's digest. |
| Structure | The header and tensor directory. |
| Each metadata value | The value's stored bytes. This includes the chat template and each tokeniser array. |
| Each tensor | The tensor's stored bytes, with its type, shape and position. |
| Unclaimed regions | Padding, gaps and trailing bytes, each flagged as zero or non-zero. |

Every byte of the file falls in exactly one of three places: the structure, a tensor or an unclaimed region. Metadata values lie inside the structure and are digested again one by one. Digests are over stored bytes and never over decoded values, so they do not depend on any decoder.

A manifest holds no path, host name or date. The same file always produces the same manifest, byte for byte. The format is specified in [docs/manifest-spec.md](docs/manifest-spec.md), with a [JSON Schema](schema/selvedge.manifest-1.schema.json) and [test vectors](testdata/README.md) for anyone writing a second implementation.

## What it does not do

A manifest records identity. Please read the [threat model](docs/threat-model.md) before relying on it.

- **It is not a signature.** A manifest is unsigned. Keep it where the file's writer cannot reach, and sign it with an established tool if you need proof of origin.
- **It is not a safety check.** A file that matches its publisher's digest is the file that publisher released. A backdoor shipped in the original release verifies cleanly.
- **It does not scan weights for malicious content and reaches no verdict.** The audit tier (`selvedge audit`) reports statistics on a change, an adapter or a file's neurons — norms, ranks, spectra, neuron census — and nothing more. It never says a file is safe or edited. See the [audit design](docs/audit-design.md).

## Built for hostile input

Model files come from strangers. The reader checks every length, count and offset before using it, caps what it allocates, and escapes every file-derived string before printing. Its only `unsafe` code is the memory-map call.

An integrity tool must also agree with the loader that will run the file. Where llama.cpp would read a name differently, as with a NUL byte inside a metadata key, Selvedge rejects the file. For a fixed list of layouts that llama.cpp would refuse, the manifest records a lint.

Report a vulnerability through [SECURITY.md](SECURITY.md).

## For AI coding agents

[`skills/selvedge/SKILL.md`](skills/selvedge/SKILL.md) teaches an agent when to record, verify and compare model files, how to read the output, and what it must not claim on the strength of a manifest. Copy the `skills/selvedge` directory into your agent's skills directory.

## As a library

`selvedge-tensor` is the reader behind the command. It also reads single rows and columns of a matrix without decoding the whole tensor, for the F32, F16, BF16, F64, Q8_0 and integer types. See its [README](crates/selvedge-tensor/README.md).

## The name

A selvedge is the self-finished edge of a woven cloth. It stops the fabric unravelling, and it is where a mill weaves its mark.

## Licence

Licensed under either of the [Apache License 2.0](LICENSE-APACHE) or the [MIT License](LICENSE-MIT), at your option. Contributions are accepted on the same terms; see [CONTRIBUTING.md](CONTRIBUTING.md).
