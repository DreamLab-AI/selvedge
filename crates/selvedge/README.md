# selvedge

`selvedge` is a command-line tool for GGUF and safetensors model files. It records a file's identity as a manifest, checks a file against a recorded manifest, and compares two manifests. It also lists what a file holds. It never writes to the model files it reads.

A manifest records identity. It does not prove who made a file, and a matching manifest does not mean a model is safe to run. See the [threat model](https://github.com/DreamLab-AI/selvedge/blob/main/docs/threat-model.md). The manifest format is specified in [`docs/manifest-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/manifest-spec.md).

## Install from source

You need Rust 1.85 or later.

```sh
git clone https://github.com/DreamLab-AI/selvedge
cd selvedge
cargo install --locked --path crates/selvedge
```

To build without installing, run `cargo build --release`; the binary is `target/release/selvedge`.

## Commands

```text
selvedge ls <file>
selvedge meta <file> [key]
selvedge manifest <file> [-o out.json]
selvedge verify <file> <manifest.json>
selvedge diff <a.json> <b.json> [--json]
```

A file is read as GGUF if it starts with the bytes `GGUF`, and as safetensors otherwise. The examples below are real output on the [test vectors](https://github.com/DreamLab-AI/selvedge/tree/main/testdata) in the repository.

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

## Exit status

| Status | Meaning |
|---|---|
| 0 | Success. For `verify` and `diff`: the manifests are identical. |
| 1 | `verify` or `diff` found a difference. |
| 2 | Any error: bad usage, a file that cannot be read or does not parse, an invalid manifest, a failed write to stdout, or an internal error. |

Errors go to stderr, prefixed `selvedge: `:

```console
$ selvedge verify nosuch.gguf testdata/gguf-minimal.gguf.manifest.json
selvedge: nosuch.gguf: No such file or directory (os error 2)
```

## Licence

Licensed under either of the [Apache License 2.0](LICENSE-APACHE) or the [MIT License](LICENSE-MIT), at your option.
