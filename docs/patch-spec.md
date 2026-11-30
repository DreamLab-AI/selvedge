# The `selvedge.patch/1` format

Status: draft, version 1 of the schema. The reference implementation is the Rust crate `selvedge-edit` in this repository, with the value encoders of `selvedge-tensor`. Where this document and those crates disagree, report it as a bug: the intent is that either can be corrected from the other.

## 1. Scope

A patch is a JSON document that declares an edit to the tensor bytes of one GGUF or safetensors file. It says: *these byte ranges of these tensors of this exact file become these bytes*. It holds:

- the root digest and whole-file SHA-256 of the file it applies to, the **base**;
- the root digest and whole-file SHA-256 of the file it produces, the **candidate**;
- for each touched tensor, its name, dtype and shape, the SHA-256 of its stored bytes in the base and in the candidate, and every replaced byte range with its old and new bytes.

A root digest is the `root_sha256` of a [`selvedge.manifest/1`](manifest-spec.md) manifest (section 11 of that specification). A patch names files by their manifests and by nothing else.

This document defines:

- the document, its canonical text and when it is valid (sections 3 to 6);
- the bytes a patch produces (section 4);
- how values are encoded when a patch is authored from numbers, and how an edit request is built into a patch (sections 7 and 8);
- how to compute the candidate root, and what applying, inverting, rebasing and explaining a patch must do (sections 9 to 13).

[`schema/selvedge.patch-1.schema.json`](../schema/selvedge.patch-1.schema.json) is a JSON Schema for the document. It expresses less than this text does. The [test vectors](../testdata/README.md) are part of the definition.

A patch is not a signature. It does not show who wrote it, that anyone authorised it, or what the edit was meant to do, and a patch that applies cleanly says nothing about whether the resulting model is safe.

### Conventions

- The key words MUST, MUST NOT, SHOULD and MAY are used as described in RFC 2119 and RFC 8174, only where they are capitalised.
- The conventions of section 1 of the manifest specification apply: digests, half-open ranges, exact arithmetic, little-endian integers.
- A **tensor's stored bytes** are the bytes `[offset, offset + len)` of the file, where `offset` and `len` are the tensor's members in the file's manifest. Offsets within a tensor are **relative**: 0 is the tensor's first data byte.
- **Hex** is lowercase hexadecimal, two digits per byte, no separators. Uppercase digits are invalid, so each byte string has one spelling.

## 2. What a patch never changes

A version 1 patch replaces bytes inside the stored data of tensors and nothing else. It never changes:

- the file's length;
- the structure (`[0, header_len)`), so no metadata key or value, tensor name, dtype, shape, offset or alignment changes;
- any unclaimed region (padding, gaps, trailing bytes);
- any byte of a tensor it does not name.

**Metadata edits are out of scope for version 1.** A patch cannot change a chat template, a tokeniser array or any other metadata value, because every such change moves the structure and usually every tensor offset. A later version may define them.

## 3. The document

A patch is a JSON object with exactly these members, all required:

| Member | Type | Value |
|---|---|---|
| `schema` | string | `selvedge.patch/1` |
| `algorithm` | string | `sha256` |
| `base_root` | digest | root digest of the base's manifest |
| `base_file_sha256` | digest | `file_sha256` of the base's manifest |
| `candidate_root` | digest | root digest of the candidate's manifest |
| `candidate_file_sha256` | digest | `file_sha256` of the candidate's manifest |
| `tensors` | object | maps each touched tensor's name to a tensor entry |

A **tensor entry** is an object with exactly these members:

| Member | Type | Value |
|---|---|---|
| `dtype` | string | the tensor's dtype label (manifest specification, section 5), never `unknown(<id>)` |
| `shape` | array of integers | the tensor's shape as its manifest records it |
| `before_sha256` | digest | the tensor's `sha256` in the base's manifest |
| `after_sha256` | digest | the tensor's `sha256` in the candidate's manifest |
| `ranges` | array | the replaced ranges, below |

A **range** is an object with exactly these members:

| Member | Type | Value |
|---|---|---|
| `offset` | integer | relative offset of the first replaced byte |
| `before` | hex | the base's bytes at `[offset, offset + n)` of the tensor |
| `after` | hex | the candidate's bytes at the same place |

where `n` is the number of bytes `before` and `after` encode.

### 3.1 Why a range carries its old bytes

A range records the bytes it replaces, not only their digest. This doubles the size of a patch, and buys three things:

- **Review.** A reader sees the old and new values of every replaced element from the patch alone (the reference tool decodes them).
- **Inversion without the base.** The inverse of a patch (section 11) is computed from the patch alone.
- **An exact rebase test.** Whether a patch can still be applied to another file is a byte comparison at each range (section 12).

The tensor digests bind the rest of each tensor; the file digests and roots bind the rest of the file.

## 4. The bytes a patch produces

Given a base file `B` that the patch applies to (section 10), the candidate `C` is the byte string of the same length with, for every tensor entry named `t` and every range `r` of it, bytes `[o + r.offset, o + r.offset + n)` replaced by `r.after`, where `o` is the absolute offset of `t` in `B`'s manifest. Every other byte of `C` equals the byte of `B` at the same offset.

Ranges do not overlap (section 5), and tensors do not overlap (manifest specification, section 6), so the result does not depend on the order of replacement.

## 5. Valid documents

A reader MUST reject a document that:

1. is longer than 536,870,912 bytes (512 MiB), checked before parsing, is not UTF-8, or is not a single JSON object;
2. has a member missing, unknown or repeated at any level, including two tensor entries with the same name;
3. gives a member a value of the wrong JSON type. Integers MUST be written without a fraction or an exponent and fit in a `u64`;
4. has a `schema` other than `selvedge.patch/1` or an `algorithm` other than `sha256`;
5. has a digest that is not exactly 64 characters from `0`–`9` and `a`–`f`;
6. has `base_root` equal to `candidate_root`, or `base_file_sha256` equal to `candidate_file_sha256`;
7. has no tensor entry, or more than 4,096;
8. has a tensor name that is empty, longer than 1,024 bytes, or contains U+0000;
9. has a `dtype` that is not a label of section 5 of the manifest specification, or is `unknown(<id>)`;
10. has a `shape` of more than 64 dimensions, or whose element count (the product, 1 for an empty shape) overflows or is not a whole number of the dtype's blocks, or whose byte length (`elements / block_elements × block_bytes`) overflows. That byte length is the entry's **tensor length**;
11. has `before_sha256` equal to `after_sha256` in an entry;
12. has an entry with no ranges;
13. has a range whose `before` or `after` is empty, is not hex, or whose two byte strings differ in length, or are equal;
14. has a range with `offset + n` greater than the tensor length;
15. has ranges in an entry that are not in strictly increasing order of `offset`, with at least one byte between neighbours: each range's `offset` MUST be greater than the previous range's `offset + n`. Ranges therefore neither overlap nor touch;
16. has more than 1,048,576 ranges in all, or more than 33,554,432 (32 MiB) replaced bytes in all (the sum of every `n`).

The limits of rule 16 and rule 7 keep the canonical text of every valid patch below the 512 MiB of rule 1. A range MAY contain bytes whose `before` and `after` agree, as long as at least one byte differs (rule 13).

A valid document is not necessarily one that applies to any file. Whether it does is section 10.

## 6. Canonical text and identity

The canonical text of a patch is produced by the rules of section 11 of the manifest specification (layout, string escaping, member order by UTF-8 bytes, a final line feed). Patches contain no non-integral numbers. Producers SHOULD write patches in canonical form; the reference implementation always does.

The **patch digest** is the SHA-256 of the canonical text. It names the patch, for example in a review record. It is not a file identity: files are named by their manifest roots, which the patch carries.

## 7. Value encodings

A patch carries bytes. Numbers are only a way to author it. These encodings are normative because the test vectors depend on them: an implementation that builds patches from values MUST encode as follows.

### 7.1 The intermediate precision

A value is a decimal number (from an edit request, section 8) or a binary floating-point number (from an API).

- For an **F64** tensor, the value is rounded once to binary64, to nearest with ties to even. A binary64 input is used as it is.
- For **every other dtype** (F32, F16, BF16, Q8_0), the value is rounded once to binary32, to nearest with ties to even. A decimal is rounded directly from its text, not through binary64. A binary64 input is rounded to binary32.

### 7.2 Floating-point dtypes

From the intermediate value:

- **F64** and **F32** store its bits.
- **F16** and **BF16** round it to binary16 or bfloat16, to nearest with ties to even. For example `1 + 2^-11`, halfway between 1 and `1 + 2^-10` in binary16, becomes `00 3c` (1.0, even); `1 + 3 × 2^-11` becomes `02 3c` (`1 + 2^-9`, even). The reference implementation uses `half::f16::from_f32` and `half::bf16::from_f32`.

There are two roundings for F16 and BF16 when the input has more precision than binary32. In rare cases the result is a different neighbour than a single correctly rounded conversion would give. This is what every framework that converts through binary32 does, and it is the same on every platform. (The binary64-to-binary16 conversion of the `half` crate is not used: it differs between CPUs with and without hardware conversion.)

**Signed zero** is preserved: `-0` encodes with the sign bit set.

### 7.3 Non-finite values

A value is **non-finite** when it is NaN or infinite, or when it is finite but rounds to infinity in the intermediate precision or in the target dtype (an overflow; for example 65,520 or more in magnitude for F16).

By default a non-finite value is refused. A producer MAY offer an opt-in under which:

- an infinity is stored with its sign;
- an overflow becomes the infinity of its sign, as IEEE 754 round-to-nearest specifies;
- every NaN becomes the dtype's canonical quiet NaN, whatever its sign or payload: F32 `00 00 c0 7f`, F64 `00 00 00 00 00 00 f8 7f`, F16 `00 7e`, BF16 `c0 7f`.

Q8_0 refuses non-finite values whether or not the opt-in is given.

### 7.4 Q8_0 rows: requantisation

A Q8_0 block is 34 bytes: a binary16 scale `d`, then 32 quants `q[j]`, each a signed byte. Element `j` decodes as `d × q[j]`.

Q8_0 value edits are allowed for **whole rows only**, and only when the row is a whole number of 32-element blocks (always so in a GGUF file, whose `ne[0]` is a multiple of the block). The row's blocks are requantised independently, exactly as llama.cpp's reference quantiser `quantize_row_q8_0_ref` (`ggml/src/ggml-quants.c`) does, in binary32 arithmetic, from the binary32 intermediate values `x[0..32)` of each block:

1. `amax` is the largest `|x[j]|`, starting from 0.
2. `d = amax / 127`, rounded to binary32.
3. `id = 1 / d`, rounded to binary32, or `id = 0` when `d` is 0.
4. The stored scale is `d` rounded to binary16, to nearest with ties to even.
5. `q[j] = round(x[j] × id)`, where the product is rounded to binary32 and `round` rounds halves away from zero (C `roundf`). The result lies in `[-127, 127]`.

Note that `id` is computed from the binary32 `d`, not from the stored binary16 scale, and that the quant is `round(x × id)`, not `round(x / d)`. These differ in the last place, and the reference quantiser is what files are made with.

Special cases:

- **`d == 0`** (every value is ±0): the scale bytes and all 32 quants are zero, 34 zero bytes.
- **`d` underflows binary16** (nonzero in binary32, zero once stored): the scale is stored as zero while the quants are not; the block decodes to zeros. This is what the reference does.
- **The scale overflows binary16** (`amax` above about 8.3 million, so the stored scale would be infinite): refused.
- **`1 / d` overflows binary32** (`amax` below about 3.7 × 10^-37): refused. The reference arithmetic then multiplies 0 by infinity, which has no defined result.

**Column and element value edits on Q8_0 are refused.** Each element of a column lies in a different block. Writing a non-zero value into a block means requantising it, which can change its scale and so move the decoded value of its 31 other elements. A producer that needs such an edit writes the block bytes as a raw byte edit, which declares exactly what changes.

### 7.5 Ablation: zeroing

Ablation sets elements to zero. It is defined for F32, F16, BF16, F64 and Q8_0, for a whole row, a whole column, or a run of elements in storage order.

- **F32, F16, BF16, F64**: each element's bytes become zero (+0.0).
- **Q8_0**: each element's quant becomes `00`, and the block's scale is **left as it is**, even when the zeroed element was the block's largest. The element then decodes as exactly 0, and every other element of the block decodes exactly as before. No requantisation takes place. Ablating a whole Q8_0 row therefore zeroes its quants and keeps its scales; it does not produce the 34 zero bytes that requantising zeros would.

This is the exact way to ablate single neurons of an 8-bit checkpoint: a neuron of a feed-forward block is a column of the down-projection matrix, and zeroing it moves no other weight.

### 7.6 Rows and columns

Rows and columns are defined for 2-D tensors, in storage terms, by the manifest's `shape` and the file's format:

- GGUF shape `[a, b]` (`ne[0] = a`) holds `b` rows of `a` contiguous elements;
- safetensors shape `[a, b]` holds `a` rows of `b` contiguous elements.

Row `r` is elements `[r × cols, (r + 1) × cols)` in storage order, and column `c` is element `c` of every row. A linear layer `y = W x` with `W` of `out` by `in` has `out` rows of `in` elements in both formats. For a dtype with one element per block, element `e` occupies bytes `[e × w, (e + 1) × w)` of the tensor, where `w` is the block bytes. A Q8_0 row occupies `cols / 32 × 34` bytes, and element `j` of block `k` has its quant at relative byte `34 k + 2 + j`.

## 8. Edit requests (building a patch)

An edit request is the input from which the reference implementation builds a patch. It is part of this specification so that the test vectors can be reproduced. A producer MAY offer other ways to author patches; the patch, not the request, is what is applied and reviewed.

### 8.1 The request document

A JSON object with the members `schema` (`selvedge.edit-request/1`), `edits` (a non-empty array) and, optionally, `non_finite` (`"reject"`, the default, or `"allow"`, the opt-in of section 7.3). Each edit is an object with `op`, `tensor` (a tensor name) and exactly the members its op uses:

| `op` | Members | Effect |
|---|---|---|
| `set_bytes` | `offset`, `hex` | write the bytes of `hex` (non-empty) at relative `offset`; any dtype |
| `set_elements` | `index`, `values` | write `values` from element `index` on; F32, F16, BF16, F64 |
| `set_row` | `row`, `values` | write row `row`; `values` holds one value per column; F32, F16, BF16, F64, Q8_0 (section 7.4) |
| `set_column` | `column`, `values` | write column `column`; one value per row; F32, F16, BF16, F64 |
| `ablate_row` | `row` | zero row `row` (section 7.5) |
| `ablate_column` | `column` | zero column `column` |
| `ablate_elements` | `index`, `count` | zero `count` elements from element `index` on (`count` ≥ 1) |

A value is a JSON number, rounded from its decimal text as in section 7.1, or, only with `"non_finite": "allow"`, one of the strings `"nan"`, `"inf"` and `"-inf"`. A request is refused if it names a tensor the base lacks, an index or count outside the tensor, a dtype the op does not accept, or a value that cannot be encoded.

### 8.2 From edits to a patch

The base MUST NOT carry the `inferred-extent` or `unknown-type` lint. Then:

1. **Encode.** Each edit becomes one or more writes `(tensor, relative offset, bytes)`: a row, element run or raw edit is one write; a column of a plain dtype is one write per row, of one element; a Q8_0 ablation is one write per block touched, covering the zeroed quants only.
2. **Overlay.** Writes are applied in order to an initially empty set of runs per tensor. A write merges with every existing run of its tensor that overlaps it or touches it (ends exactly where it starts, or starts exactly where it ends) into one run spanning all of them, in which the write's bytes replace the old ones. Later writes therefore win.
3. **Drop.** Each run becomes a range with `before` set to the base's bytes there. A range whose `after` equals its `before` is dropped, and a tensor left with no ranges is dropped. If nothing is left, there is no patch.
4. **Bind.** The digests and roots are computed as in section 9.

Runs are kept whole: a range may include bytes that do not change, if they were written. This keeps a row or element edit one range.

## 9. Binding: the candidate root

Section 4 defines the candidate's bytes. Its manifest differs from the base's only in `file_sha256` and in the `sha256` of each touched tensor:

- the structure, every metadata entry and preview, every unclaimed region and the lints are unchanged, because no byte of the structure or of an unclaimed region changes (section 2);
- the layout (lengths, offsets, extents, dtypes, shapes) is unchanged;
- untouched tensors are unchanged.

This holds only because the base has no `inferred-extent` lint: every tensor's extent is computed from its dtype and shape, so tensor bytes never include padding.

So a producer computes the candidate manifest by copying the base manifest and replacing those digests. It cannot avoid reading the file: the whole-file SHA-256 does not compose from the digests of the file's parts, so `candidate_file_sha256` requires one pass over every byte with the replacements in place. The reference implementation makes that pass without writing a file, computes the touched tensors' new digests in the same pass, and also checks the base's `file_sha256` and touched tensor digests against its manifest. The other digests are taken from the base manifest. Applying the patch (section 10) recomputes all of them, so a wrong base manifest cannot produce a patch that applies.

`candidate_root` is the root digest of the candidate manifest. `base_root` is the root digest of the base manifest.

## 10. Applying a patch

An implementation that writes the candidate MUST:

1. refuse an output path that already exists (a dangling symbolic link counts) or that resolves to the base file;
2. refuse a base that carries the `inferred-extent` or `unknown-type` lint, that has no tensor of a name the patch gives, or whose tensor of that name has another dtype or shape, or a range past its length;
3. refuse a base whose bytes at any range differ from the range's `before`;
4. refuse a base whose manifest root differs from `base_root`, whose `file_sha256` differs from `base_file_sha256`, or whose touched tensor digests differ from `before_sha256`;
5. never modify the base;
6. write the candidate (section 4) to a temporary file in the output path's directory, without holding the whole file in memory;
7. re-open the written file with a reader conforming to the manifest specification, compute its manifest, and refuse unless its root equals `candidate_root` and its `file_sha256` equals `candidate_file_sha256`;
8. only then move the temporary file to the output path, in one step that fails rather than replace a file created there meanwhile;
9. remove the temporary file on every failure.

The reference implementation also checks that the base did not change on disk while it was copied, and gives the candidate the base's permissions.

Step 7 is what makes a patch trustworthy as a statement about bytes: whatever a patch claims, the file written is the base with exactly the declared ranges replaced (step 6), and it is kept only if it is the file the patch names.

## 11. Inverting a patch

The inverse of a patch swaps `base_root` with `candidate_root`, `base_file_sha256` with `candidate_file_sha256`, each tensor's `before_sha256` with `after_sha256`, and each range's `before` with `after`. Everything else is kept. The inverse is a valid patch, and inverting it again gives the original. Applying a patch and then its inverse reproduces the base byte for byte.

## 12. Rebasing a patch

Rebasing re-binds a patch to another base file `N`. It MUST refuse unless:

- `N` carries neither the `inferred-extent` nor the `unknown-type` lint;
- every tensor of the patch exists in `N` with the same dtype and shape (the tensor may sit at another absolute offset, and other tensors and metadata may differ);
- `N` holds exactly `before` at every range.

The rebased patch has the same tensors and ranges, with `base_root`, `base_file_sha256`, `before_sha256`, `after_sha256`, `candidate_root` and `candidate_file_sha256` recomputed for `N` as in section 9.

The third condition is the one that matters. A rebase that took `N`'s bytes as the new `before` would overwrite whatever change produced `N` at those bytes; claiming that two changes do not overlap is not something the patch can show, so it is refused. With this rule, two patches A and B whose ranges are disjoint commute: applying A, then B rebased onto A's candidate, gives the same file as applying B, then A rebased onto B's candidate.

## 13. Explaining a difference

Explaining decides, from the base manifest `M_B`, the candidate manifest `M_C` and a patch, without the files, whether the difference between the files is exactly what the patch declares. The result is a list of unexplained changes; the difference is **explained** exactly when the list is empty. The list MUST contain an entry for each of these that holds:

- the root digest of `M_B` (recomputed from its canonical text) differs from `base_root`, or that of `M_C` from `candidate_root`;
- `M_B`'s `file_sha256` differs from `base_file_sha256`, or `M_C`'s from `candidate_file_sha256`;
- either manifest carries `inferred-extent` or `unknown-type`;
- a declared tensor is missing from either manifest, has another dtype or shape there than the patch declares, or has a range past its `len` there;
- a declared tensor's `sha256` is not `before_sha256` in `M_B` or not `after_sha256` in `M_C`;
- any other member of the two manifests differs: anything at the top level other than `file_sha256` (format, version, alignment, `type_table`, lengths, structure digest, lints), any metadata entry, any unclaimed region, any member of any tensor other than the declared tensors' `sha256`, including every undeclared tensor's `sha256`.

Comparison is exact. Unlike the informative differences of section 13.3 of the manifest specification, nothing is compared relative to `data_offset`, and a difference in `type_table` is a difference.

**Guarantee.** Each manifest partitions its file into the structure, the tensors and the unclaimed regions, each with its own digest. If both manifests describe their files, a byte that differs outside the declared tensors changes a digest that must be equal, so the difference cannot be explained.

**What explaining does not show:**

- **That the manifests describe the files.** It reads manifests only. Verify each file against its manifest first.
- **That only the declared ranges changed within a declared tensor.** A manifest has one digest per tensor, so explaining checks each declared tensor's digests before and after, not that the after-digest is the base tensor with exactly the declared ranges replaced. A dishonest patch could declare a small range and the after-digest of a rewritten tensor. Applying a patch (section 10) rules this out, because it computes the candidate from the base bytes and the ranges.
- **That the patch is authorised, or what it was meant to do.**

## 14. Versioning

The `schema` member names the format and its major version. A reader MUST reject a document whose `schema` it does not implement. A change MUST use a new identifier, such as `selvedge.patch/2`, if a valid old document would be rejected or read differently, or if a producer would build different bytes from the same base and request. That includes adding a member, changing a limit, and changing a value encoding of section 7. A version that allows metadata or layout changes will be a new identifier.

Corrections to this document that do not change any patch do not change the schema identifier.

## 15. Test vectors

The vectors in [`testdata/`](../testdata/README.md) are built from synthetic files. Each has a base, an edit request, the patch and the candidate manifest:

- an F32 element edit on `gguf-minimal.gguf`;
- on `edit-mixed.gguf`, a Q8_0 row requantisation (halves rounding away from zero, a block with `d == 0`), a Q8_0 column ablation that leaves scales alone, and an F16 column edit that rounds two ties to even.

The README there describes each and pins each patch digest and candidate root.
