# selvedge-edit

Declared, hash-bound byte edits to GGUF and safetensors checkpoint files, built on [`selvedge-tensor`](https://crates.io/crates/selvedge-tensor).

A patch, format `selvedge.patch/1`, is a reviewable statement: *these byte ranges of these tensors of this exact file become these bytes*. It binds the file it applies to and the file it produces by their manifest root digests and whole-file SHA-256, and records for every touched tensor its dtype, shape, before and after digests, and each replaced range with its old and new bytes.

- **Author** a patch over an open file: raw bytes, elements, rows, columns, and zeroing (ablation). Values are encoded for F32, F16, BF16 and F64; Q8_0 rows are requantised exactly as llama.cpp's reference quantiser does, and Q8_0 ablation zeroes quants without touching scales. An edit request in JSON builds the same without per-dtype code.
- **Apply** it: the base is checked against the patch, the candidate is written to a temporary file, re-read with the hardened reader, and renamed into place only if its manifest root and digest are the declared ones.
- **Invert** it, **rebase** it onto another base whose touched bytes are unchanged, and **explain** the difference between two manifests: whether it is confined to the declared tensors, with the declared before and after digests. Manifests hold one digest per tensor, so that only the declared ranges changed within a tensor is established by applying the patch, not by explaining it.

A patch is unsigned. It does not show who wrote it, that anyone authorised it, or what it was meant to do, and a patch that applies says nothing about whether the resulting model is fit to run. Version 1 never changes a file's layout or metadata.

The format is specified in [`docs/patch-spec.md`](https://github.com/DreamLab-AI/selvedge/blob/main/docs/patch-spec.md), with a JSON Schema and test vectors in the same repository.

## Example

```rust
use selvedge_edit::{explain, PatchBuilder};
use selvedge_tensor::TensorFile;

// A one-tensor safetensors file: a 2 x 2 f32 matrix.
let header = br#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
let mut bytes = u64::try_from(header.len())?.to_le_bytes().to_vec();
bytes.extend_from_slice(header);
for v in [1.0f32, 2.0, 3.0, 4.0] {
    bytes.extend_from_slice(&v.to_le_bytes());
}
let base = TensorFile::from_bytes(bytes)?;
let manifest = base.manifest()?;

// Zero column 0: element 0 of each row.
let mut builder = PatchBuilder::new(&base, &manifest)?;
builder.ablate_column("w", 0)?;
let built = builder.finish()?;
print!("{}", built.patch.summary());

// The manifest the candidate will have, accounted for by the patch.
assert!(explain(&manifest, &built.candidate, &built.patch).is_explained());
# Ok::<(), Box<dyn std::error::Error>>(())
```

To write the candidate, call `selvedge_edit::apply(base_path, &patch, out_path)`.

## Limits

- Values can be written for F32, F16, BF16 and F64 tensors and for Q8_0 rows. Tensors of other quantised types can be patched as raw bytes only.
- Version 1 changes tensor bytes only: never metadata such as a chat template, and never the file's layout.
- A patch is unsigned. Bind it to a reviewer with an established signing tool.
- The format is a draft and may change before 1.0.

## Licence

MIT or Apache-2.0, at your option.
