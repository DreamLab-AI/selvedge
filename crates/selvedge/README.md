# selvedge

`selvedge` is a command-line tool for GGUF and safetensors model files. It records a file's identity as a manifest, checks a file against a recorded manifest, and compares two manifests. It also lists what a file holds, builds and applies declared byte edits (patches), keeps a reviewed revision history of a model file (a ledger), and measures weight statistics. It never writes to the model files it reads.

A manifest records identity. It does not prove who made a file, and a matching manifest does not mean a model is fit to run. See the [threat model](https://github.com/DreamLab-AI/selvedge/blob/main/docs/threat-model.md). The manifest format is specified in [`docs/manifest-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/manifest-spec.md).

## Install

The minimum supported Rust version is 1.85.

```sh
cargo install --locked selvedge
```

From a clone of [the repository](https://github.com/DreamLab-AI/selvedge), `cargo install --locked --path crates/selvedge` installs the same command, and `cargo build --release` builds it as `target/release/selvedge`.

## Commands

The commands fall into seven groups. `selvedge --help` lists them; `selvedge patch --help`, `selvedge ledger --help`, `selvedge receipt --help`, `selvedge audit --help`, `selvedge policy --help`, `selvedge watch --help` and `selvedge envelope --help` give the options of each group.

```text
Identity  selvedge ls | meta | manifest | verify | diff
Edits     selvedge patch build | apply | invert | rebase | explain | show
Record    selvedge ledger init | show | check-promote | promote | check-rollback | rollback | verify
          selvedge receipt
Audit     selvedge audit delta | adapter | census
Policy    selvedge policy check
Watch     selvedge watch verify
Envelope  selvedge envelope inspect
```

A file is read as GGUF if it starts with the bytes `GGUF`, and as safetensors otherwise. The examples below are real output on the [test vectors](https://github.com/DreamLab-AI/selvedge/tree/main/testdata) in the repository, run from a working directory that holds `testdata/`. Files such as `candidate.gguf` were written by earlier examples in the same section.

## Experiment policies

```text
selvedge policy check <policy.json> [--json]
```

`policy check` validates a `selvedge.policy/1` document and prints the SHA-256
of its canonical JSON. It checks that the declared carrier, position policy,
stealth budget and split lock are internally consistent. It does not run the
experiment or endorse the policy.

## Envelopes

```text
selvedge envelope inspect <envelope.json> [--json]
```

`envelope inspect` validates a `selvedge.envelope/1` record
([specification](https://github.com/DreamLab-AI/selvedge/blob/main/docs/envelope-spec.md)) and prints the SHA-256 of its
canonical JSON, its shape, how its values were obtained (a stored envelope from
a census, or a direct recomputation and why), its corpus digest, its block
medians and the device and numeric settings it records. Envelope values are
measurements on a calibration corpus. Inspecting a record runs no model and
reads no model file.

## Identity

```text
selvedge ls <file>
selvedge meta <file> [key]
selvedge manifest <file> [-o out.json]
selvedge verify <file> <manifest.json>
selvedge diff <a.json> <b.json> [--json]
```

### `ls`: the directory

`ls` prints the format, the layout, the lints, totals by dtype, and one line per tensor in directory order.

```console
$ selvedge ls testdata/gguf-mixed.gguf
format: gguf v3
alignment: 64
file_len: 728  header_len: 571  data_offset: 576
metadata: 8  tensors: 2
lints: inferred-extent non-default-alignment unclaimed-non-zero unknown-type
  q8_0                1 tensors               68 bytes
  unknown(200)        1 tensors               24 bytes
 index  dtype        shape                                offset            len  name
     0  q8_0         [32, 2]                                 576             68  a.q8
     1  unknown(200) [8]                                     704             24  b.unknown (extent inferred)
```

### `meta`: metadata

With no key, `meta` prints one tab-separated line per entry: key, kind, count and preview. Arrays and long strings show `-` as the preview.

```console
$ selvedge meta testdata/gguf-mixed.gguf
general.alignment	u32	1	64
general.description	string	1	tab\there esc\u{1b}[0m acute é rlo \u{202e} del \u{7f}
test.f32	f32	1	0.0000001
test.f64	f64	1	1000000000000000000000
test.bool	bool	1	true
test.long	string	1	-
test.name\u{1}\u{7f}é\u{202e}\u{378}\u{e000}😀	string	1	é😀
tokenizer.ggml.tokens	array<string>	3	-
```

With a key, it prints the full value. For an array, it prints one element per line with its index.

```console
$ selvedge meta testdata/gguf-mixed.gguf tokenizer.ggml.tokens
0	<s>
1	hi
2	é
```

`ls` and `meta` escape control characters, bidirectional overrides and other invisible characters, as shown above, so a hostile file cannot drive the terminal. This display escaping is separate from the manifest's canonical form, which writes every character outside printable ASCII as a `\u` escape.

### `manifest`: record a file

`manifest` prints the manifest as canonical JSON. With `-o`, it writes the manifest to a file instead and prints the manifest's root digest to stderr. The output is written to a temporary file and renamed into place, so a symbolic link at the target is replaced, not written through.

```console
$ selvedge manifest testdata/gguf-minimal.gguf -o model.manifest.json
root_sha256 e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858
```

The same file always gives the same bytes, so the root digest can be pinned or signed elsewhere. `file_sha256` in the manifest equals the output of `sha256sum`.

### `verify`: check a file against a manifest

`verify` recomputes the manifest and compares it with the recorded one.

```console
$ selvedge verify testdata/gguf-minimal.gguf testdata/gguf-minimal.gguf.manifest.json
identical: sha256 0d43b1ac2ff344179ddef7f0c9186901d6f970316399494c3a59b6accd4b5f4e
```

Below, the first byte of the tensor `w` was set to 0xFF in a copy of the file. `verify` names the tensor:

```console
$ selvedge verify model.gguf model.manifest.json
different: sha256 0d43b1ac2ff344179ddef7f0c9186901d6f970316399494c3a59b6accd4b5f4e -> ca66ddcd7f23e3627839164304730b25bfa3172fe26f5518b4a6ca368ed41153
  tensor changed: "w" [bytes]
```

### `diff`: compare two manifests

`diff` compares two manifest files without needing the model files. The first argument is the old side.

```console
$ selvedge diff testdata/gguf-minimal.gguf.manifest.json testdata/gguf-empty.gguf.manifest.json
different: sha256 0d43b1ac2ff344179ddef7f0c9186901d6f970316399494c3a59b6accd4b5f4e -> b8719a424eea77e05e8de99a501b4e36e7f99f20f60e7f98ade87cb840a23a18
  file_len: 128 -> 64
  header_len: 96 -> 61
  data section shifted: offset 96 -> 61 (tensor positions compared relative to it)
  structure (header and directory) changed
  metadata changed: "general.name": "minimal" -> "empty"
  tensor removed: "w"
  unclaimed removed: offset 104 len 24 zero sha256 9d908ecfb6b256de
  unclaimed added: offset 61 len 3 zero sha256 709e80c88487a241
```

`--json` prints the same comparison as canonical JSON, for scripts:

```console
$ selvedge diff model.manifest.json changed.manifest.json --json
{
  "data_section_shift": null,
  "fields": [],
  "lints_added": [],
  "lints_removed": [],
  "metadata_added": [],
  "metadata_changed": [],
  "metadata_removed": [],
  "new_sha256": "ca66ddcd7f23e3627839164304730b25bfa3172fe26f5518b4a6ca368ed41153",
  "old_sha256": "0d43b1ac2ff344179ddef7f0c9186901d6f970316399494c3a59b6accd4b5f4e",
  "structure_changed": false,
  "tensors_added": [],
  "tensors_changed": [
    {
      "bytes": true,
      "dtype": false,
      "extent": false,
      "name": "w",
      "shape": false
    }
  ],
  "tensors_moved": [],
  "tensors_removed": [],
  "tensors_renamed": [],
  "type_table_change": null,
  "type_tables_incomparable": false,
  "unclaimed_added": [],
  "unclaimed_removed": []
}
```

If the two manifests differ only in `type_table` and neither has a tensor of unknown type, they are still identical. The difference is shown as a note, and the exit status is 0:

```console
$ selvedge verify testdata/gguf-minimal.gguf bumped.manifest.json
identical: sha256 0d43b1ac2ff344179ddef7f0c9186901d6f970316399494c3a59b6accd4b5f4e
  note: type_table 45 -> 44; no tensor has an unknown type, so identity is unaffected
```

## Edits

```text
selvedge patch build <base> <request.json> [--manifest <base.manifest.json>] [-o <patch.json>]
selvedge patch apply <base> <patch.json> -o <out> [--allow-same-dir]
selvedge patch invert <patch.json> [-o <inverse.json>]
selvedge patch rebase <patch.json> <new-base> [--manifest <new-base.manifest.json>] [-o <patch.json>]
selvedge patch explain <base.manifest.json> <candidate.manifest.json> <patch.json> [--json]
selvedge patch show <patch.json> [--json]
```

A patch (`selvedge.patch/1`, specified in [`docs/patch-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/patch-spec.md)) declares that these byte ranges of these tensors of this exact file become these bytes. It names the file it applies to and the file it produces by their manifest roots and file digests. A patch is unsigned data: it does not show who wrote it, that anyone authorised it, or that the resulting model is fit to run. Version 1 never changes a file's layout or metadata.

### `patch build`: author a patch

`build` turns an edit request (section 8 of the specification) into a patch. Without `-o` it prints the patch; with `-o` it writes it atomically and prints its digest and the candidate root to stderr. `--manifest` supplies a recorded manifest instead of computing one; it is refused if it does not describe the file.

```console
$ selvedge patch build testdata/gguf-minimal.gguf testdata/gguf-minimal.f32-element.request.json -o edit.patch.json
patch_sha256 7c1c22fcbfba746f0f6a221a37ff065a1e0e569e406fd9ea4f4f5844f63f064c
candidate_root 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b
```

### `patch show`: review a patch

`show` prints the bound roots and digests, each tensor, and each range with its old and new values decoded where the dtype allows. `--json` prints a summary as canonical JSON.

```console
$ selvedge patch show edit.patch.json
selvedge.patch/1
base       root e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858
           file 0d43b1ac2ff344179ddef7f0c9186901d6f970316399494c3a59b6accd4b5f4e
candidate  root 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b
           file fa00aed0a12b40e20020511396e957ba0eca33aba924dd7c5470a8027c166dc4
1 tensor(s), 1 range(s), 4 byte(s) replaced

tensor "w"  f32  [2]  1 range(s), 4 of 8 byte(s)
  before b9c80b5adeca450753a16950c3cc655d271f7bef7a485bc83f112b72fef21d37
  after  d0d0274e4b9fb812d6c1ff5be099033955fb3d7d210865d60312eb46060443d3
  @4 +4: element 1: 2 -> 0.1
patch_sha256 7c1c22fcbfba746f0f6a221a37ff065a1e0e569e406fd9ea4f4f5844f63f064c
```

### `patch apply`: write the candidate

`apply` checks the base against the patch, writes the candidate to a temporary file beside the output, re-reads it, and renames it into place only if its manifest root and file digest are the ones the patch declares. It prints the candidate's root to stderr. The output must not exist. A model directory is never written into: an output inside the directory that holds the base file is refused unless `--allow-same-dir` is given.

```console
$ selvedge patch apply testdata/gguf-minimal.gguf edit.patch.json -o candidate.gguf
root_sha256 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b
$ selvedge patch apply testdata/gguf-minimal.gguf edit.patch.json -o testdata/candidate.gguf
selvedge: testdata/candidate.gguf: refusing to write inside the directory holding the base file testdata/gguf-minimal.gguf; choose another directory, or pass --allow-same-dir
$ selvedge verify candidate.gguf testdata/gguf-minimal.f32-element.candidate.manifest.json
identical: sha256 fa00aed0a12b40e20020511396e957ba0eca33aba924dd7c5470a8027c166dc4
```

### `patch explain`: account for a difference

`explain` reads two manifests and a patch, not the files, and decides whether the difference between the manifests is exactly the tensors the patch declares. It exits 0 when it is and 1 when it is not, listing every change the patch does not account for. It does not show that the manifests describe the files (run `verify` for that), nor that only the declared ranges changed within a declared tensor (`apply` establishes that).

```console
$ selvedge patch explain testdata/gguf-minimal.gguf.manifest.json testdata/gguf-minimal.f32-element.candidate.manifest.json edit.patch.json
explained: the difference is exactly the declared tensors
```

Below, one byte of the unclaimed padding after the tensor data was also changed in a copy of the candidate, and the copy's manifest recorded as `tampered.manifest.json`:

```console
$ selvedge patch explain testdata/gguf-minimal.gguf.manifest.json tampered.manifest.json edit.patch.json
not explained: 5 finding(s)
  candidate root is b9502b83f09ae2c9305dba27d4ce37058ff9ff1a4473f63b344e94baef5beb24, the patch binds 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b
  candidate file_sha256 is d5594a605f78967a691dd2a041313149238af572669d7611a8a940edaa229584, the patch binds fa00aed0a12b40e20020511396e957ba0eca33aba924dd7c5470a8027c166dc4
  lints differs: [] -> ["unclaimed-non-zero"]
  unclaimed[0].sha256 differs: "9d908ecfb6b256def8b49a7c504e6c889c4b0e41fe6ce3e01863dd7b61a20aa0" -> "13a2f2da22fbdd66b1420a9fdd798ba1ad1c31a9185ee87a5cf0f3b21e098b02"
  unclaimed[0].zero differs: true -> false
```

`--json` prints `explained`, the findings and the patch digest as canonical JSON:

```console
$ selvedge patch explain testdata/gguf-minimal.gguf.manifest.json testdata/gguf-minimal.f32-element.candidate.manifest.json edit.patch.json --json
{
  "explained": true,
  "findings": [],
  "patch_sha256": "7c1c22fcbfba746f0f6a221a37ff065a1e0e569e406fd9ea4f4f5844f63f064c"
}
```

### `patch invert` and `patch rebase`

`invert` gives the patch that takes the candidate back to the base, from the patch alone. Applying a patch and then its inverse reproduces the base byte for byte.

```console
$ selvedge patch invert edit.patch.json -o undo.patch.json
patch_sha256 a275f177dbdce1040568fe0e27b078d78bb08a78f0ea54e4be40d98bc5678a78
candidate_root e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858
```

`rebase` re-binds a patch to another base whose bytes at every range are the patch's old bytes. It refuses a base where they differ, because rebasing would overwrite a change the patch was not made against:

```console
$ selvedge patch rebase edit.patch.json candidate.gguf
selvedge: tensor "w": the 4 bytes at offset 4 differ in the new base; the patch overlaps a change it was not made against
```

## Record

```text
selvedge ledger init <ledger.json> --file <model> --op <ID> --reviewer <NAME>
selvedge ledger show <ledger.json> [--revision <N> | --history] [--root <digest> | --file <model>] [--json]
selvedge ledger check-promote|promote <ledger.json> --expect <N> --base <file> --candidate <file>
    --approved <ROOT> --op <ID> --reviewer <NAME> [--patch <patch.json>]
    [--evidence <KIND>=<file>[:<NOTE>]]... [--receipt <receipt.json> --policy <P> [--require-pass]]
selvedge ledger check-rollback|rollback <ledger.json> --expect <N> --to <REV> --op <ID> --reviewer <NAME>
selvedge ledger verify <ledger.json> [--anchor <REV>:<SHA256>] [--json]
selvedge receipt <panel.json> --base <file> --candidate <file> [-o <receipt.json>] [--policy <P>]
```

A ledger (`selvedge.ledger/1`, specified in [`docs/ledger-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/ledger-spec.md)) records which manifest root was the head after each reviewed change. The roots are computed from the files you name. Every entry carries the digest of the previous one.

The ledger is unsigned. Anyone who can write the file can rewrite all of it, and the result still verifies. Keep a head digest (`entry_sha256` of the last entry) somewhere the ledger's writers cannot reach; `verify --anchor` then makes a later rewrite of the history up to it evident. Reviewer names are labels, not identities.

### `ledger init`

```console
$ selvedge ledger init model.ledger.json --file testdata/gguf-minimal.gguf --op init --reviewer 'A. Reviewer'
appended: revision 0
revision     0
kind         init
operation    init
reviewer     A. Reviewer
root         e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858
previous     none
entry_sha256 1ff1fd5474d606e91737527548b68c4026bab919259707422e599f8b4b24277e
```

### `receipt`: count a paired evaluation

`receipt` counts a panel (`selvedge.panel/1`), in which the caller states for each case whether the base and the candidate got it right, into both-correct, fixed, regressed and both-wrong. The receipt is bound to both roots and to the panel's digest. It prints the receipt, or writes it with `-o`, and reports the counts and the verdict under `--policy` (`no-regression`, `exact`, or `MAX_REGRESSED,MIN_FIXED[,MAX_FIXED]`) on stderr. A failing policy exits 1, and the receipt is printed or written either way. A receipt holds what the caller reported: it does not show that either model was run.

```console
$ selvedge receipt panel.json --base testdata/gguf-minimal.gguf --candidate candidate.gguf -o receipt.json --policy no-regression
receipt_sha256 0da8af995aa7139fa62b5cc6f1069b0f78c84b5d8e5ddb08622ce7d6cbc1aa1c
cases 2: both_correct 1, fixed 1, regressed 0, both_wrong 0
policy regressed <= 0, fixed >= 0: pass
```

### `ledger promote` and `ledger check-promote`

A promote moves the head from the root of `--base` to the root of `--candidate`. `--expect` names the head revision the change was prepared against. `--approved` is the root the reviewer approved. It is always typed by the caller and never taken from the candidate file, so that a file swapped after review is refused instead of recorded. `--patch` records the digest of the patch's canonical text, and is refused unless the patch's roots are those of `--base` and `--candidate`. `--evidence` records the SHA-256 of a file; the file name runs to the first colon after any drive prefix such as `C:\`, and the rest is a note. `--require-pass` refuses the promote unless the attached receipt passes its policy; without it, the verdict is recorded and does not stop the promote. `check-promote` applies every rule and writes nothing.

In the example, `manifest-diff.json` is the output of `selvedge diff testdata/gguf-minimal.gguf.manifest.json testdata/gguf-minimal.f32-element.candidate.manifest.json --json`.

```console
$ selvedge ledger promote model.ledger.json --expect 0 --base testdata/gguf-minimal.gguf --candidate candidate.gguf --approved 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b --op edit-1 --reviewer 'A. Reviewer' --patch edit.patch.json --evidence 'manifest-diff=manifest-diff.json:diff reviewed' --receipt receipt.json --policy no-regression --require-pass
appended: revision 1
revision     1
kind         promote
operation    edit-1
reviewer     A. Reviewer
base         e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858
candidate    3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b
patch        7c1c22fcbfba746f0f6a221a37ff065a1e0e569e406fd9ea4f4f5844f63f064c
evidence     manifest-diff 291d4359788f459c0c8ba817f1216140b23b33e29da6a2ae774a7e0186a695e0  diff reviewed
receipt      cases 2: both_correct 1, fixed 1, regressed 0, both_wrong 0
policy       regressed <= 0, fixed >= 0: pass (required)
previous     1ff1fd5474d606e91737527548b68c4026bab919259707422e599f8b4b24277e
entry_sha256 5f9beda08f1251c785d8fcbbbfe1dc8bfa9274af55952c529b57d480bd1ad245
```

Running the identical command again changes nothing and prints the recorded entry under `replayed: revision 1 already records this operation; nothing written`. A stale `--expect` and an approval that does not match the file are refused, and nothing is written:

```console
$ selvedge ledger promote model.ledger.json --expect 0 --base candidate.gguf --candidate testdata/gguf-minimal.gguf --approved e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858 --op edit-2 --reviewer 'A. Reviewer'
selvedge: stale: the change expects revision 0 but the head is revision 1
$ selvedge ledger promote model.ledger.json --expect 1 --base candidate.gguf --candidate testdata/gguf-minimal.gguf --approved 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b --op edit-2 --reviewer 'A. Reviewer'
selvedge: approved root 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b does not match the root computed from the file e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858
```

### `ledger rollback` and `ledger check-rollback`

A rollback returns the head to the root of an earlier revision, as a new entry. History is never deleted.

```console
$ selvedge ledger rollback model.ledger.json --expect 1 --to 0 --op undo-1 --reviewer 'A. Reviewer'
appended: revision 2
revision     2
kind         rollback
operation    undo-1
reviewer     A. Reviewer
base         3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b
target       revision 0
root         e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858
previous     5f9beda08f1251c785d8fcbbbfe1dc8bfa9274af55952c529b57d480bd1ad245
entry_sha256 3dd07920a2d25771449c6550345f81f78578dea04e0b9cc5029c67e00d9c6e5f
```

### `ledger show`

`show` prints the head entry, one `--revision`, or the `--history`. With `--root` or `--file`, it also says whether that root is the head now, exiting 0 if it is and 1 if it is not, and lists the revisions after which it was the head. `--json` prints the same as canonical JSON.

```console
$ selvedge ledger show model.ledger.json --history
     0  init      e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858  op init  reviewer A. Reviewer
     1  promote   3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b  op edit-1  reviewer A. Reviewer
     2  rollback  e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858  op undo-1  reviewer A. Reviewer
$ selvedge ledger show model.ledger.json --file candidate.gguf
root 3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b: not the head (revision 2 has e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858)
  head after revision(s) 1
```

### `ledger verify`

`verify` checks the whole chain and reports whether the stored text is canonical. It exits 1 if the chain is broken or if `--anchor REV:SHA256`, a digest retained from an earlier reading, no longer matches the entry at that revision (including when the ledger no longer reaches it).

```console
$ selvedge ledger verify model.ledger.json
verified
chain: 3 entries, head revision 2
head_root e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858
head_sha256 3dd07920a2d25771449c6550345f81f78578dea04e0b9cc5029c67e00d9c6e5f
canonical: yes
$ selvedge ledger verify model.ledger.json --anchor 1:0000000000000000000000000000000000000000000000000000000000000000
not verified: revision 1 has digest 5f9beda08f1251c785d8fcbbbfe1dc8bfa9274af55952c529b57d480bd1ad245, not the retained 0000000000000000000000000000000000000000000000000000000000000000
chain: 3 entries, head revision 2
head_root e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858
head_sha256 3dd07920a2d25771449c6550345f81f78578dea04e0b9cc5029c67e00d9c6e5f
canonical: yes
```

## Audit

```text
selvedge audit delta <base> <candidate> [--json] [--top <N>] [--max-listed <N>]
selvedge audit adapter <adapter.gguf> [--json] [--top <N>]
selvedge audit census <file> [--json] [--blocks all|last|N,M,...] [--ffn LABEL:[GATE]:UP:DOWN]...
    [--top <N>] [--max-listed <N>]
    [--align <tensor> [--candidates leaders|I,J,...] [--max-candidates <N>] [--threads <N>]]
```

These numbers are measurements, not verdicts: an unremarkable report shows nothing about a file's safety. An edit can be built to look ordinary on every statistic here, and trained models produce large numbers too, so a large number shows only that a number is large. Thresholds are the reader's. The design and its limits are in [`docs/audit-design.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/audit-design.md).

The library reports hold no file identity, so every report printed here names the `root_sha256` and `file_sha256` of each input file, computed from its manifest. `--json` prints `{"schema": "selvedge.audit/1", "kind", "inputs", "report"}` as canonical JSON; a value that is not a finite number is written as `null`. Every completed report exits 0, whatever it contains.

### `audit delta`

For each tensor whose stored bytes differ between a base and a candidate with the same tensor directory: the changed rows and columns, a bound on the rank of the difference, its norms, and its singular values when the changed submatrix is small. Below, the candidate is the base with the committed `edit-mixed` patch applied:

```console
$ selvedge audit delta testdata/edit-mixed.gguf edit-mixed.candidate.gguf --max-listed 8
selvedge.audit/1 delta
base       root_sha256 c22a5e72e1c9b5d5bb77751d63f8f4236f72362080dd3017396e3ce4044862e8
           file_sha256 9798f2fb59c7843e377b0c14722b8bc93a7045e378faf9161933a92d30c0b505
candidate  root_sha256 d3ecae4c4a25791a39fe54864d6ca3a12ef0a43fcf48484f4bf1439bed2bfbec
           file_sha256 90c2a73eb573eaf6684205af58b1724d95ef236d73aed503affc30491035cf21
delta: 2 compared, 0 unchanged, 2 changed, 0 mismatched, 0 only in base, 0 only in candidate
  blk.0.ffn_down.weight (q8_0 3x64): rows 3 cols 62 rank<=3 |D|=2.2690e2 max=1.5700e2 |D|/|B|=9.6179e-1
    spectrum: σ1=2.2579e2 stable-rank=1.01 effective-rank=1.35
    changed rows [0, 1, 2] cols [0, 1, 2, 3, 4, 5, 6, 7, … 54 more]
    top rows (100.0% of |D|²): 0:2.2578e2 2:2.2500e1 1:1.5000e0
    top cols (80.2% of |D|²): 0:1.5700e2 6:1.0600e2 37:3.4040e1 1:3.1500e1 40:3.0000e1 39:2.8500e1 41:2.8500e1 38:2.7000e1
  blk.0.attn_q.weight (f16 3x4): rows 3 cols 1 rank<=1 |D|=1.6292e0 max=1.4980e0 |D|/|B|=2.8970e-1
    spectrum: σ1=1.6292e0 stable-rank=1.00 effective-rank=1.00
    changed rows [0, 1, 2] cols [2]
    top rows (100.0% of |D|²): 2:1.4980e0 1:5.0000e-1 0:4.0002e-1
    top cols (100.0% of |D|²): 2:1.6292e0
```

The same scan as JSON, for the `gguf-minimal` edit above:

```console
$ selvedge audit delta testdata/gguf-minimal.gguf candidate.gguf --json
{
  "inputs": [
    {
      "file_sha256": "0d43b1ac2ff344179ddef7f0c9186901d6f970316399494c3a59b6accd4b5f4e",
      "role": "base",
      "root_sha256": "e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858"
    },
    {
      "file_sha256": "fa00aed0a12b40e20020511396e957ba0eca33aba924dd7c5470a8027c166dc4",
      "role": "candidate",
      "root_sha256": "3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b"
    }
  ],
  "kind": "delta",
  "report": {
    "changed": [
      {
        "detail": {
          "differing_bytes": 4,
          "kind": "bytes",
          "total_bytes": 8
        },
        "layout": {
          "dim_order": "innermost_first",
          "dtype": "f32",
          "shape": [
            2
          ]
        },
        "name": "w"
      }
    ],
    "compared": 1,
    "max_listed": 64,
    "mismatched": [],
    "only_in_base": [],
    "only_in_candidate": [],
    "top_k": 8,
    "unchanged": 0
  },
  "schema": "selvedge.audit/1"
}
```

### `audit census`

Per-neuron gate, up and down norms and the gate/up cosine of each feed-forward block, with robust z-scores and the top `N` neurons by each. Blocks are found by llama.cpp names (`blk.N.ffn_gate.weight`, `ffn_up`, `ffn_down`) unless `--ffn` names their tensors; an empty `GATE` means a block without one.

`--align` compares the down column of each candidate neuron with every row of an output-embedding tensor and reports the closest row. It costs candidates × rows × width multiply-adds per block, which can be hours on a large model. The estimate is printed to stderr before the scan starts, and a run estimated above 10^11 multiply-adds is refused unless `--max-candidates` is given (default 64, at most 4096 per block). The test vectors hold no complete feed-forward block, so the example below uses a four-neuron synthetic file, the fixture of `tests/audit.rs`:

```console
$ selvedge audit census ffn.safetensors --top 2 --align output.weight --threads 1
alignment cost: up to 80 multiply-adds (1 block(s) x 8 candidates x 5 rows x 2 columns)
selvedge.audit/1 census
file       root_sha256 fa6a9029c151f046593437a2d8591871aa093dbec2b02d7017583ceefc748d54
           file_sha256 7a96e61ce4e05705ae97b1a4e529c9d1e68da8dcbc9dc937e5965462e0072cd3
census: 1 blocks, 0 skipped, top 2
  blk.0: 4 neurons x 2 (gated)
    gate_norm      median 1.0000 mad 0.1464 max 1.4142  top 2:1.4142(z=1.9) 0:1.0000(z=0.0)
    up_norm        median 1.0000 mad 0.1464 max 1.4142  top 2:1.4142(z=1.9) 0:1.0000(z=0.0)
    down_norm      median 1.2071 mad 0.2071 max 9.0000  top 3:9.0000(z=25.4) 2:1.4142(z=0.7)
    gate_up_cosine median 1.0000 mad 0.0000 max 1.0000  top 0:1.0000(z=0.0) 1:1.0000(z=0.0)
    alignment with output.weight (5 rows, 1 threads): 0->0:1.000 1->1:1.000 3->0:1.000 2->2:1.000
```

### `audit adapter`

For each target of a llama.cpp LoRA adapter: the rank, the scale llama.cpp applies, and the norms and singular values of the update, computed from the two factors without forming the product. The example is a synthetic rank-1 adapter with alpha 2:

```console
$ selvedge audit adapter adapter.gguf
selvedge.audit/1 adapter
adapter    root_sha256 95c6fb90d4676d9974ba66a7764e1168b920294505d2fab0eef9e6744d888d45
           file_sha256 4d4db82c44dd517f52a0b780fd11f915a60c660794e07ef680a63e1a03bf7afa
adapter: type adapter / lora, alpha 2, 1 targets, 0 skipped
  blk.0.ffn_up.weight r=1 3x2 scale=2 |ΔW|=2.2361e1 σ1=2.2361e1 stable-rank=1.00 effective-rank=1.00
    top rows (100.0% of |ΔW|²): 2:2.0000e1 0:1.0000e1 1:0.0000e0
    top cols (100.0% of |ΔW|²): 1:1.7889e1 0:1.3416e1
```

## Exit status

| Status | Meaning |
|---|---|
| 0 | Success. For `verify` and `diff`: the manifests are identical. For `patch explain`: the difference is explained. For `audit`: the report completed, whatever it contains. |
| 1 | A difference or a failed check: `verify` or `diff` found a difference; `patch explain` found a change the patch does not account for; `ledger show --root/--file` names a root that is not the head; `ledger verify` found a broken chain or an anchor that does not match; `receipt --policy` failed; a promote was refused under `--require-pass` because its receipt fails the policy. |
| 2 | Any error: bad usage, a file that cannot be read or does not parse, an invalid manifest, patch, ledger, panel or receipt, a refused change (a stale `--expect`, a base or approval mismatch, a reused operation id, a patch for another base), a failed write to stdout, or an internal error. A refused change writes nothing. |

Errors go to stderr, prefixed `selvedge: `:

```console
$ selvedge verify nosuch.gguf testdata/gguf-minimal.gguf.manifest.json
selvedge: nosuch.gguf: No such file or directory (os error 2)
```

## Licence

Licensed under either of the [Apache License 2.0](https://github.com/DreamLab-AI/selvedge/blob/main/LICENSE-APACHE) or the [MIT License](https://github.com/DreamLab-AI/selvedge/blob/main/LICENSE-MIT), at your option.
