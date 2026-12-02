# selvedge-tensor

A read-only reader for GGUF (versions 2 and 3) and safetensors model files. It treats every file as hostile input and gives each one a reproducible identity.

It provides:

- **The directory.** Metadata entries and tensors in file order, each tensor with its dtype, shape, dimension order, absolute offset and byte length.
- **Raw stored bytes.** Any tensor, or one row of a 2-D tensor.
- **f32 copies.** A whole tensor, a row or a column. This works for F32, F16, BF16, F64, Q8_0 and the integer types. Every other dtype is listed, sized and hashed, and the f32 readers refuse it by name.
- **A manifest** in the format `selvedge.manifest/1`. It holds the SHA-256 of the whole file (equal to `sha256sum`), of the header and directory, of every metadata value as stored, of every tensor's raw bytes, and of every byte the directory does not account for. It also records conformance lints.
- **A diff between two manifests** that names what changed:
  - metadata keys;
  - tensors, by dtype, shape and bytes;
  - likely renames and moves;
  - unclaimed regions and lints;
  - a single data-section shift when only the header length changed.

Digests are always over raw stored bytes, never over dequantised values. Every byte of a file lies in exactly one digested place: the structure, a tensor, or an unclaimed region (padding, a gap or trailing bytes). A change anywhere is therefore reported as a named difference, not only as a different whole-file digest.

The format is specified, independently of this crate, in [`docs/manifest-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/manifest-spec.md). A JSON Schema and test vectors are in the same repository. The [`selvedge`](https://github.com/DreamLab-AI/selvedge/tree/main/crates/selvedge) command-line tool is built on this crate.

## Example

```rust
use selvedge_tensor::{Dtype, Manifest, TensorFile};

// A one-tensor safetensors file built in memory: a 2 x 3 f32 matrix.
let header = br#"{"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#;
let mut bytes = u64::try_from(header.len())?.to_le_bytes().to_vec();
bytes.extend_from_slice(header);
for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
    bytes.extend_from_slice(&v.to_le_bytes());
}

let file = TensorFile::from_bytes(bytes)?;
let w = file.tensor("w").ok_or("missing tensor")?;
assert_eq!(w.dtype, Dtype::F32);
assert_eq!(file.row_f32(w, 1)?, vec![4.0, 5.0, 6.0]);

// Record the file's identity, then check it against itself.
let manifest = file.manifest()?;
let json = manifest.to_canonical_json()?;
let recorded = Manifest::from_json(&json)?;
assert!(recorded.diff(&manifest).is_identical());
println!("root_sha256 {}", manifest.root_sha256()?);
# Ok::<(), Box<dyn std::error::Error>>(())
```

To read a file from disk, use `TensorFile::open(path)`. It memory-maps the file; see the crate documentation for what that means if another process changes the file while it is open.

## Trust model

- **A manifest records identity.** It is not a signature and carries no proof of who made the file. To trust a manifest, pin or sign its `root_sha256` through some other channel.
- **Equal manifests mean equal files.** Two manifests computed from files are equal exactly when the files are byte-for-byte identical, up to SHA-256 collisions.
- **A match says nothing about safety.** A matching manifest says the bytes are unchanged since it was taken. It says nothing about what a publisher put in the weights, the chat template or the tokeniser, and it detects nothing about what the weights do.
- **Verification covers one pass.** A file can change between `verify` and the moment another program loads it.
- **Lints are advice.** They follow llama.cpp's loading rules. They do not guarantee that any loader reads the file the same way.

## Limits

Inputs are bounded before anything is allocated:

- at most 65,536 tensors and 16,384 metadata entries;
- names of at most 1,024 bytes;
- a header and directory of at most 64 MiB;
- an alignment of at most 1 MiB.

Every manifest of a file that opens therefore stays under 512 MiB of canonical JSON. The only `unsafe` code is the memory map.

The minimum supported Rust version is 1.85.

## Licence

Licensed under either of the [Apache License 2.0](https://github.com/DreamLab-AI/selvedge/blob/main/LICENSE-APACHE) or the [MIT License](https://github.com/DreamLab-AI/selvedge/blob/main/LICENSE-MIT), at your option.
