# The `selvedge.manifest/1` format

Status: draft, version 1 of the schema. The reference implementation is the Rust crate `selvedge-tensor` in this repository. Where this document and that crate disagree, report it as a bug: the intent is that either can be corrected from the other.

## 1. Scope

A manifest is a JSON document that records the identity of one GGUF or safetensors file. It holds:

- the SHA-256 of the whole file;
- the SHA-256 of the file's structure (its header and directory);
- the SHA-256 of every metadata value as stored;
- the SHA-256 of every tensor's stored bytes;
- the SHA-256 of every byte range that neither the structure nor any tensor claims;
- a list of conformance findings, called lints.

Every byte of the file is covered by exactly one of the structure, a tensor or an unclaimed region.

This document defines four things:

- which files a producer accepts;
- how a producer computes a manifest from a file;
- the canonical text of a manifest and its root digest;
- when a manifest document is valid, and when two manifests are identical.

It is meant to be sufficient for a second implementation in another language. The [test vectors](../testdata/README.md) are part of the definition: a conforming producer reproduces each committed manifest byte for byte. [`schema/selvedge.manifest-1.schema.json`](../schema/selvedge.manifest-1.schema.json) is a JSON Schema for the document. It expresses less than this text does.

A manifest is not a signature. It says nothing about who made a file or whether its contents are safe.

### Conventions

- The key words MUST, MUST NOT, SHOULD and MAY are used as described in RFC 2119 and RFC 8174, only where they are capitalised.
- All integers stored in files are little-endian and unsigned unless stated.
- `u32` and `u64` are 32-bit and 64-bit unsigned integers.
- Byte ranges are half-open: `[a, b)` is the bytes at offsets `a` to `b - 1`. Offsets count from the start of the file unless they are called *relative*.
- `pad(x, a)` is the smallest multiple of `a` that is at least `x`.
- A digest is the SHA-256 (FIPS 180-4) of a byte sequence, written as 64 lowercase hexadecimal digits. The digest of no bytes is `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.
- Arithmetic in this document is exact. Where a rule says a value "overflows", it means the exact result does not fit in 64 unsigned bits, and the file is rejected (section 12).

## 2. Format detection

A file of length zero is rejected.

A file whose first four bytes are `47 47 55 46` (ASCII `GGUF`) is read as GGUF (section 3). Any other file is read as safetensors (section 4). No other format is recognised.

## 3. GGUF

GGUF versions 2 and 3 are read identically.

### 3.1 Layout

| Field | Encoding |
|---|---|
| magic | the 4 bytes `GGUF` |
| version | `u32` |
| tensor count | `u64` |
| metadata count | `u64` |
| metadata entries | *metadata count* records, below |
| tensor records | *tensor count* records, below |
| padding | to the alignment, if there is at least one tensor |
| data section | tensor data |

A **GGUF string** is a `u64` byte length followed by that many bytes.

A **metadata record** is a key (a GGUF string), a `u32` value type, then the value. The value types are:

| Id | Label | Stored value |
|---|---|---|
| 0 | `u8` | 1 byte |
| 1 | `i8` | 1 byte |
| 2 | `u16` | 2 bytes |
| 3 | `i16` | 2 bytes |
| 4 | `u32` | 4 bytes |
| 5 | `i32` | 4 bytes |
| 6 | `f32` | 4 bytes, IEEE 754 binary32 |
| 7 | `bool` | 1 byte; zero is false, any other value is true |
| 8 | `string` | a GGUF string; the bytes need not be UTF-8 |
| 9 | array | a `u32` element type, a `u64` element count, then the elements, each stored as above |
| 10 | `u64` | 8 bytes |
| 11 | `i64` | 8 bytes, two's complement |
| 12 | `f64` | 8 bytes, IEEE 754 binary64 |

The element type of an array MUST be one of the ids above other than 9. Arrays of arrays are rejected. The **kind label** of a scalar is its label from the table, and the kind label of an array is `array<` + element label + `>`, for example `array<string>`. The **count** of a scalar is 1, and the count of an array is its element count.

The **stored value** of a metadata entry is every byte after its value-type field, up to the end of the record. For a scalar, that is its fixed-size bytes. For a string, it is the 8-byte length and the bytes. For an array, it is the 4-byte element type, the 8-byte count and every element.

A **tensor record** has these fields:

| Field | Encoding |
|---|---|
| name | a GGUF string |
| dimension count | `u32` |
| dimensions | one `u64` per dimension, innermost first (GGML's `ne[0]`, `ne[1]` and so on) |
| type | `u32` GGML type id (section 5) |
| offset | `u64`, relative to the data section |

### 3.2 Rules

A GGUF file is rejected unless all of the following hold:

1. The version is 2 or 3. A version of 0 is rejected. A version whose low 16 bits are zero is rejected as a byte-swapped (big-endian) file.
2. The tensor count is at most 65,536 and the metadata count is at most 16,384.
3. The header and every metadata and tensor record lie within the first 67,108,864 bytes (64 MiB) of the file and within the file.
4. Every key and tensor name:
   - is non-empty;
   - is at most 1,024 bytes long;
   - is valid UTF-8;
   - contains no NUL byte (U+0000).

   A loader that compares names as C strings would read `w\0x` as `w`. Section 4.2 holds safetensors names to the same rule.
5. No two metadata keys are equal, and no two tensor names are equal. Names are compared byte for byte.
6. Every value type and array element type is one of the ids in section 3.1.
7. Every string length, including each string element of an array, is at most 67,108,864.
8. Every array element count is at most 67,108,864. For a fixed-size element type, the count times the element size does not overflow.
9. If the key `general.alignment` is present:
    - its value type is 4 (`u32`), as a scalar, not an array;
    - its value is a power of two;
    - its value is between 1 and 1,048,576 inclusive.
10. Every tensor:
    - has at most 4 dimensions;
    - has no dimension above 9,223,372,036,854,775,807 (2^63 − 1).
11. The tensor's element count is the product of its dimensions. It is 0 if any dimension is 0, and 1 if there are no dimensions. Unless it is 0, the product does not overflow and is at most 2^63 − 1.
12. For a tensor whose type is in the type table, `ne[0]` (taken as 1 when there are no dimensions) is a multiple of the type's block elements. The byte length, `elements / block_elements × block_bytes`, does not overflow.
13. The data section offset (section 3.3) does not overflow and is at most the file length.
14. Every tensor satisfies the placement rules of section 6.

### 3.3 Derived values

- **Alignment.** The value of `general.alignment` if present, otherwise 32.
- **`header_len`.** The offset just past the last tensor record, or past the last metadata record if there are no tensors.
- **`data_offset`.** If the tensor count is 0, `data_offset = header_len`: no padding is assumed. Otherwise `data_offset = pad(header_len, alignment)`. llama.cpp's writer pads a file with no tensors anyway. That padding is then an unclaimed region (section 7.4), and the lints in section 9 do not count it as trailing bytes.
- **Tensor offset.** The absolute offset of a tensor is `data_offset + offset`.
- **Tensor length.** For a type in the type table, the byte length is as in rule 12, and the extent is `computed`. For any other type id, see section 6.

## 4. Safetensors

### 4.1 Layout

| Field | Encoding |
|---|---|
| header length `n` | `u64` |
| header | `n` bytes of UTF-8 JSON |
| data section | tensor data |

The header is a JSON object (RFC 8259). It maps each tensor name to an object `{"dtype": string, "shape": [u64, ...], "data_offsets": [begin, end]}`. The offsets are relative to the data section. The header may also hold one member named `__metadata__`, whose value is either `null` or an object whose values are strings.

### 4.2 Rules

A file read as safetensors is rejected unless all of the following hold:

1. The file has at least 9 bytes, and byte 8 is `{` (0x7B). Otherwise the file is neither format.
2. `8 + n` does not overflow, is at most 67,108,864 and is at most the file length.
3. The header bytes are valid UTF-8 and form exactly one JSON object, optionally followed by JSON whitespace. Writers pad the header with spaces; those spaces are part of the structure.
4. No two members of the top-level object have equal names, after JSON unescaping. This also applies to the `__metadata__` object.
5. There are at most 65,536 tensors.
6. If `__metadata__` is present and not `null`:
   - it is an object of at most 16,384 members;
   - each member name, after unescaping, is non-empty, at most 1,024 bytes long and contains no U+0000;
   - each value is a JSON string that decodes to valid Unicode, so a lone surrogate escape such as `\ud800` is rejected.
7. Every tensor name, after unescaping, is non-empty, at most 1,024 bytes long and contains no U+0000. This is the GGUF rule (section 3.2 rule 4), applied so that one rule covers every key and name in both formats. A U+0000 inside a metadata *value* is allowed.
8. Every tensor object has exactly the members `dtype`, `shape` and `data_offsets`, each once:
   - `dtype` is one of the safetensors names in section 5.2;
   - `shape` is an array of at most 64 non-negative integers that fit in a `u64`;
   - `data_offsets` is an array of exactly two such integers.
9. The element count, the product of `shape` (1 for an empty shape), does not overflow. It is a whole number of blocks of the dtype (section 5.2), so a byte length can be computed: `elements / block_elements × block_bytes`.
10. `end − begin` equals that byte length, with `end ≥ begin`.
11. The tensors satisfy the placement rules of section 6.
12. When the tensors are sorted by `(begin, end)`, the first begins at 0, each begins where the previous one ends, and the last ends at `file length − 8 − n`. A file with no tensors therefore has no data. This is the rule of the reference `safetensors` crate, version 0.8, which the reference implementation runs as a second, independent check.

### 4.3 Derived values

- **`header_len`.** `8 + n`.
- **`data_offset`.** Equal to `header_len`.
- **Tensor offset.** The absolute offset is `header_len + begin`.
- **Tensor length.** As in rule 9. The extent is always `computed`.
- **Directory order.** Tensors are numbered in the order their members appear in the header, from 0. `__metadata__` is skipped.
- **Metadata entries.** One entry per `__metadata__` member, in header order, each of kind `string` and count 1. The **stored value** of an entry is the JSON string literal exactly as it appears in the header: the opening quote, every byte up to and including the closing quote, and every escape sequence as written. Whitespace around the literal is not included.

Rule 12 means a safetensors file that opens never has an unclaimed region.

## 5. Element types

### 5.1 The GGML type table

The table spans 44 type ids. A manifest records this number as `type_table` (section 10). Each type has a **block**: a fixed number of elements stored in a fixed number of bytes.

| Id | Label | Block elements | Block bytes |
|---|---|---|---|
| 0 | `f32` | 1 | 4 |
| 1 | `f16` | 1 | 2 |
| 2 | `q4_0` | 32 | 18 |
| 3 | `q4_1` | 32 | 20 |
| 6 | `q5_0` | 32 | 22 |
| 7 | `q5_1` | 32 | 24 |
| 8 | `q8_0` | 32 | 34 |
| 9 | `q8_1` | 32 | 36 |
| 10 | `q2_k` | 256 | 84 |
| 11 | `q3_k` | 256 | 110 |
| 12 | `q4_k` | 256 | 144 |
| 13 | `q5_k` | 256 | 176 |
| 14 | `q6_k` | 256 | 210 |
| 15 | `q8_k` | 256 | 292 |
| 16 | `iq2_xxs` | 256 | 66 |
| 17 | `iq2_xs` | 256 | 74 |
| 18 | `iq3_xxs` | 256 | 98 |
| 19 | `iq1_s` | 256 | 50 |
| 20 | `iq4_nl` | 32 | 18 |
| 21 | `iq3_s` | 256 | 110 |
| 22 | `iq2_s` | 256 | 82 |
| 23 | `iq4_xs` | 256 | 136 |
| 24 | `i8` | 1 | 1 |
| 25 | `i16` | 1 | 2 |
| 26 | `i32` | 1 | 4 |
| 27 | `i64` | 1 | 8 |
| 28 | `f64` | 1 | 8 |
| 29 | `iq1_m` | 256 | 56 |
| 30 | `bf16` | 1 | 2 |
| 34 | `tq1_0` | 256 | 54 |
| 35 | `tq2_0` | 256 | 66 |
| 39 | `mxfp4` | 32 | 17 |
| 40 | `nvfp4` | 64 | 36 |
| 41 | `q1_0` | 128 | 18 |
| 42 | `q2_0` | 64 | 18 |
| 43 | `f8_e4m3` | 1 | 1 |

Any other id is **unknown**. That covers the ids llama.cpp has removed (4, 5, 31, 32, 33, 36, 37, 38) and every id from 44 up. An unknown id does not make the file invalid. Its label is `unknown(` + the id in decimal without leading zeros + `)`, for example `unknown(200)`. Its extent is inferred (section 6).

### 5.2 Safetensors dtypes

| Safetensors name | Label | Block elements | Block bytes |
|---|---|---|---|
| `F32` | `f32` | 1 | 4 |
| `F16` | `f16` | 1 | 2 |
| `BF16` | `bf16` | 1 | 2 |
| `F64` | `f64` | 1 | 8 |
| `I8` | `i8` | 1 | 1 |
| `I16` | `i16` | 1 | 2 |
| `I32` | `i32` | 1 | 4 |
| `I64` | `i64` | 1 | 8 |
| `F8_E4M3` | `f8_e4m3` | 1 | 1 |
| `BOOL` | `bool` | 1 | 1 |
| `U8` | `u8` | 1 | 1 |
| `U16` | `u16` | 1 | 2 |
| `U32` | `u32` | 1 | 4 |
| `U64` | `u64` | 1 | 8 |
| `C64` | `c64` | 1 | 8 |
| `F4` | `f4` | 2 | 1 |
| `F6_E2M3` | `f6_e2m3` | 4 | 3 |
| `F6_E3M2` | `f6_e3m2` | 4 | 3 |
| `F8_E5M2` | `f8_e5m2` | 1 | 1 |
| `F8_E8M0` | `f8_e8m0` | 1 | 1 |
| `F8_E4M3FNUZ` | `f8_e4m3fnuz` | 1 | 1 |
| `F8_E5M2FNUZ` | `f8_e5m2fnuz` | 1 | 1 |

The first nine share a label with the GGML type of the same encoding. Names are case-sensitive. Any other name is rejected.

## 6. Tensor placement and inferred extents

This section applies to both formats. Each tensor has an absolute start `s` and, for a known type, a computed length `L`.

1. **Bounds.** `s` MUST be at most the file length. For a computed extent, `s + L` MUST NOT overflow and MUST be at most the file length.
2. **Inferred extent.** For a tensor of unknown type (GGUF only):
   - Let `S` be the set of start offsets of every tensor that does not have a computed length of zero. This set includes tensors of unknown type, the tensor itself among them.
   - The tensor's end is the smallest member of `S` strictly greater than `s`. If no member is greater, the end is the file length.
   - The length is `end − s`, and the extent is `inferred`.
   - Any alignment padding or trailing bytes in that span count as the tensor's data.
   - A zero-length tensor occupies nothing, so it never ends an inferred extent.
3. **No overlap.** Take the tensors whose length is greater than zero and sort them by start. A file is rejected if any tensor starts before the largest end, `start + length`, of the tensors before it. Tensors of length zero are exempt and may lie anywhere within `[data_offset, file length]`.

An inferred length depends on the type table. A later table that knows the id would compute a different length. This is why a manifest records `type_table`.

## 7. Digests

### 7.1 Whole file

`file_sha256` is the digest of bytes `[0, file_len)`. It equals the output of `sha256sum`.

### 7.2 Structure

`structure_sha256` is the digest of bytes `[0, header_len)`:

- for GGUF, the fixed header, every metadata record and every tensor record;
- for safetensors, the 8-byte length and the JSON header, including any padding inside it.

Padding after a GGUF directory is not part of the structure.

### 7.3 Metadata values and tensors

- A metadata entry's `sha256` is the digest of its stored value (sections 3.1 and 4.3), and its `len` is the length of that stored value. The digest covers the bytes as stored, never a decoded value. A GGUF `bool` stored as `0x02` therefore digests differently from one stored as `0x01`.
- A tensor's `sha256` is the digest of bytes `[offset, offset + len)`. A tensor of length zero has the digest of no bytes. Digests are never taken over dequantised values.

Metadata digests are views into the structure. They do not add coverage; they show which entry changed.

### 7.4 Unclaimed regions

The unclaimed regions are computed as follows:

1. Let `C` be the ranges `[offset, offset + len)` of the tensors with `len > 0`, sorted by offset.
2. Set `cursor = header_len`.
3. If `data_offset > cursor`, emit `[header_len, data_offset)` and set `cursor = data_offset`. This padding is always a region of its own, even when it is followed directly by another unclaimed range.
4. For each `[a, b)` in `C`: if `a > cursor`, emit `[cursor, a)`. Then set `cursor = max(cursor, b)`.
5. If `file_len > cursor`, emit `[cursor, file_len)`.

Each region records its `offset`, its `len` (never zero), the digest of its bytes, and `zero`: true when every byte in it is `0x00`. The regions are in increasing offset order. Two regions may be adjacent but never overlap.

### 7.5 Coverage

The structure, the ranges of tensors with `len > 0`, and the unclaimed regions partition `[0, file_len)`: every byte lies in exactly one of them.

## 8. Previews

A metadata entry's `preview` is a short display form, or `null`.

- **Arrays.** `null`.
- **Integer scalars.** The value in decimal, with a leading `-` if negative and no leading zeros, `+` or grouping. Examples: `64` and `-1`.
- **`bool`.** `true` if the stored byte is non-zero, otherwise `false`.
- **`f32` and `f64`.** The value written in plain decimal, never in exponent form. The digits are the shortest decimal sequence that reads back as exactly the same value at that precision (binary32 or binary64). An integral value has no fractional part: `1`, not `1.0`. A non-integral value has a leading `0` before the point when it is below 1 in magnitude. Negative values have a leading `-`, and negative zero is `-0`. Every NaN is `NaN`, and the infinities are `inf` and `-inf`. Examples:

  | Stored value | Preview |
  |---|---|
  | 1.0 | `1` |
  | 0.1 (binary32) | `0.1` |
  | 1e-7 (binary32) | `0.0000001` |
  | 1e21 (binary64) | `1000000000000000000000` |
  | 1e20 (binary32) | `100000000000000000000` |
  | −0.0 | `-0` |

- **GGUF strings.** Decode the stored bytes (excluding the length) as UTF-8, replacing each maximal ill-formed subsequence with one U+FFFD, as in the Unicode Standard's "substitution of maximal subparts". If the result has at most 120 Unicode scalar values, it is the preview. Otherwise the preview is `null`.
- **Safetensors values.** Take the decoded JSON string value. If it has at most 120 Unicode scalar values, it is the preview. Otherwise the preview is `null`.

The preview is informative, but it is part of the manifest and takes part in equality (section 13).

## 9. Lints

A lint is a finding about a file's layout, recorded by its code. Codes name a kind of finding, never a tensor. Most concern GGUF and are computed with the loading rules of llama.cpp (`gguf.cpp`, `gguf_init_from_file_impl`). A lint does not make a file invalid.

`zero-elements` applies to both formats. Every other lint is computed only for GGUF.

| Code | Raised when |
|---|---|
| `zero-elements` | Some tensor's element count (section 3.2 rule 11, or section 4.2 rule 9) is 0. |
| `non-default-alignment` | The alignment (section 3.3) is not 32. |
| `long-tensor-name` | Some tensor name is 64 bytes or longer. llama.cpp refuses such a file. |
| `unknown-type` | Some tensor's type id is unknown (section 5.1). |
| `inferred-extent` | Some tensor's extent is `inferred`. |
| `offset-misaligned` | In the directory walk below, some tensor's relative offset is not a multiple of the alignment. |
| `offset-gap` | In the walk, some tensor's relative offset is greater than the running size. |
| `offset-out-of-order` | In the walk, some tensor's relative offset is less than the running size. |
| `trailing-bytes` | No tensor has an unknown type, and `file_len` is greater than the padded end defined below. |
| `unpadded-end` | No tensor has an unknown type, and `file_len` is less than the padded end. |
| `unclaimed-non-zero` | Some unclaimed region has `zero` false. |

**The directory walk.** This mirrors llama.cpp's requirement that each tensor's offset equal the running sum of the padded sizes before it.

1. Set `running = 0`, and visit the tensors in directory order.
2. If the tensor's type is unknown, stop the walk. No offset lints are computed for that tensor or any later one. `long-tensor-name`, `unknown-type` and `inferred-extent` are still assessed for every tensor.
3. Let `rel = offset − data_offset`. Raise `offset-misaligned` if `rel` is not a multiple of the alignment.
4. Raise `offset-gap` if `rel > running`, or `offset-out-of-order` if `rel < running`.
5. Set `running = rel + pad(len, alignment)`, and continue with the next tensor. A gap or reversal is therefore reported locally, and the walk carries on from the tensor's actual position.

**The padded end.**

- With at least one tensor, the padded end is the largest value of `data_offset + pad(offset + len − data_offset, alignment)` over all tensors.
- With no tensors, it is `pad(header_len, alignment)`.
- In either case, if `data_offset` is larger, the padded end is `data_offset`.

Where a sum or a `pad` in this section would overflow, it saturates at 2^64 − 1. Only a file that the rules of section 3 already reject can reach that.

`lints` is the list of raised codes, without repeats, sorted in ascending order of their bytes. A conformant file has an empty list.

## 10. The manifest document

A manifest is a JSON object with exactly these members. All of them are always written and all are required, including those whose value may be `null`.

| Member | Type | Value |
|---|---|---|
| `schema` | string | `selvedge.manifest/1` |
| `algorithm` | string | `sha256` |
| `format` | string | `gguf` or `safetensors` |
| `format_version` | integer or `null` | GGUF version (2 or 3); `null` for safetensors, and only then |
| `alignment` | integer or `null` | GGUF alignment (section 3.3), including the default 32 when the key is absent; `null` for safetensors, and only then |
| `type_table` | integer | 44, the number of ids the type table of section 5.1 spans |
| `file_len` | integer | file length in bytes |
| `file_sha256` | digest | section 7.1 |
| `header_len` | integer | sections 3.3 and 4.3 |
| `structure_sha256` | digest | section 7.2 |
| `data_offset` | integer | sections 3.3 and 4.3 |
| `lints` | array of strings | section 9 |
| `metadata` | object | maps each metadata key to a metadata digest |
| `tensors` | object | maps each tensor name to a tensor digest |
| `unclaimed` | array | the regions of section 7.4, in order |

A **metadata digest** is an object with exactly these members:

| Member | Type | Value |
|---|---|---|
| `kind` | string | kind label (section 3.1); always `string` for safetensors |
| `count` | integer | element count; 1 for a scalar |
| `len` | integer | length of the stored value |
| `sha256` | digest | digest of the stored value |
| `preview` | string or `null` | section 8; the member is always present |

A **tensor digest** is an object with exactly these members:

| Member | Type | Value |
|---|---|---|
| `index` | integer | position in the directory, from 0 |
| `dtype` | string | label (section 5) |
| `shape` | array of integers | dimensions as stored: innermost first for GGUF, outermost first for safetensors |
| `offset` | integer | absolute offset of the data |
| `len` | integer | data length in bytes |
| `extent` | string | `computed` or `inferred` |
| `sha256` | digest | section 7.3 |

A **region** is an object with exactly the members `offset` (integer), `len` (integer), `sha256` (digest) and `zero` (boolean).

All offsets in a manifest are absolute. A comparison that needs positions relative to the data section subtracts `data_offset` (section 13).

Every integer is in the range of a `u64`, except that `format_version` and `type_table` are in the range of a `u32`.

A manifest holds no path, file name, time or host name, so the same file always yields the same manifest.

## 11. Canonical text and the root digest

The canonical text of a manifest is the UTF-8 byte sequence produced by the rules below. The **root digest** is the SHA-256 of that byte sequence. Producers SHOULD write manifests in canonical form; the reference implementation always does.

### 11.1 Layout

A value is written at a nesting depth `d`. The top-level object has depth 0. An indent is two spaces (0x20) repeated `d` times.

- `null`, `true`, `false` are written as those words.
- An integer is written in decimal with no sign, no leading zeros (0 is `0`), no fraction and no exponent. Manifests contain no negative or non-integral numbers.
- A string is written as in section 11.2.
- An empty array is `[]` and an empty object is `{}`.
- A non-empty array is written as follows:
  - `[`, then a line feed (0x0A);
  - each element on its own line: the indent for depth `d + 1`, then the element at depth `d + 1`;
  - a comma before each line feed that separates two elements;
  - a line feed, the indent for depth `d`, and `]`.
- A non-empty object is written like an array, except:
  - it is delimited by `{` and `}`;
  - each line holds the member name as a string, then `: ` (colon, space), then the value at depth `d + 1`.
- Members are sorted by their names in ascending order of the names' UTF-8 bytes, compared lexicographically. The names compared are the unescaped names, not their written forms.
- Array elements keep their order.
- The text ends with one line feed after the top-level value. There is no other whitespace, and no byte order mark.

The member order is the same at every depth. In the metadata digest, for example, it is `count`, `kind`, `len`, `preview`, `sha256`.

### 11.2 Strings

A string is written between double quotes. Each Unicode scalar value `c` in it is written as follows:

1. `"` (U+0022) is written as `\"`, and `\` (U+005C) as `\\`.
2. Any other `c` from U+0020 to U+007E is written as its single byte.
3. Every other `c` is written as `\u` followed by four lowercase hexadecimal digits for each of its UTF-16 code units. A scalar above U+FFFF becomes a surrogate pair, for example `\ud83d\ude00` for U+1F600.

There are no short escapes: U+000A is `\u000a`, U+0009 is `\u0009`, and so on. Each string therefore has exactly one encoding, and the rule needs no Unicode tables, so every implementation and every build writes the same bytes. The canonical text consists of bytes 0x20 to 0x7E and line feeds only. It is safe to print on a terminal, and any JSON parser reads it back to the same strings.

| String | Canonical form |
|---|---|
| `a"b\c` | `"a\"b\\c"` |
| U+0001 | `"\u0001"` |
| U+007F | `"\u007f"` |
| `é` (U+00E9) | `"\u00e9"` |
| U+202E | `"\u202e"` |
| U+0378 (unassigned) | `"\u0378"` |
| U+E000 (private use) | `"\ue000"` |
| U+1F600 | `"\ud83d\ude00"` |

The reference command-line tool escapes text for the terminal in a different way when it prints a listing or a diff, following Rust's `char::escape_debug`. That escaping is for display only and plays no part in the manifest, its canonical text or its digests.

### 11.3 Root digest

`root_sha256 = SHA-256(canonical text)`, written as 64 lowercase hexadecimal digits. Pin or sign this one value to fix a manifest.

## 12. Files that are rejected

A conforming producer MUST NOT produce a manifest for a file that breaks any rule of sections 2, 3.2, 4.2 or 6. In summary:

| Condition | Limit or rule |
|---|---|
| Empty file | — |
| Neither GGUF magic nor a safetensors header starting `{` at byte 8 | — |
| GGUF version other than 2 or 3 (big-endian files included) | — |
| Tensors declared | more than 65,536 |
| Metadata entries declared | more than 16,384 |
| Structure (GGUF header and directory, or safetensors prefix and JSON) | more than 67,108,864 bytes |
| Key or tensor name length | more than 1,024 bytes |
| Empty key or tensor name, or one containing NUL (U+0000), in either format | — |
| GGUF key or tensor name that is not UTF-8 | — |
| GGUF string length, or array element count | more than 67,108,864 |
| GGUF unknown value type, unknown array element type, or array of arrays | — |
| `general.alignment` not a `u32` scalar, zero, not a power of two, or too large | more than 1,048,576 |
| GGUF dimensions | more than 4 |
| GGUF dimension, or non-zero element count | more than 2^63 − 1 |
| GGUF `ne[0]` not a multiple of the block elements of a known type | — |
| Safetensors dimensions | more than 64 |
| Safetensors unknown dtype, extra or missing tensor member, or a byte length that is not whole | — |
| Safetensors `data_offsets` that do not span the computed length | — |
| Safetensors tensors that do not tile the data section exactly | — |
| Safetensors `__metadata__` that is neither `null` nor an object of strings | — |
| Duplicate metadata key or tensor name | — |
| Tensor data past the end of the file, or an offset that overflows | — |
| Two tensors of non-zero length whose ranges overlap | — |
| A computed length, offset or data section offset that overflows | — |

The limits bound the work and memory a hostile file can demand. They also guarantee that the canonical text of every manifest a producer emits is at most 536,870,912 bytes (512 MiB), the largest document a reader is required to accept.

## 13. Reading and comparing manifests

### 13.1 Valid documents

A reader MUST reject a document that:

- is longer than 536,870,912 bytes, is not UTF-8, or is not a single JSON object;
- has a member missing or unknown at any level. `format_version`, `alignment` and `preview` must be present too, if only as `null`;
- repeats a member name in any object, including `metadata` and `tensors`;
- gives a member a value of the wrong JSON type. Integers MUST be written without a fraction or an exponent: `44.0`, `4.4e1` and `-0` are rejected;
- has a `schema` other than `selvedge.manifest/1` or an `algorithm` other than `sha256`;
- has a `format` other than `gguf` or `safetensors`;
- has a `format_version` or an `alignment` that is `null` when `format` is `gguf`, or not `null` when it is `safetensors`;
- has a digest anywhere that is not exactly 64 characters from `0`–`9` and `a`–`f`;
- has a `kind` that is not a kind label;
- has a `dtype` that is neither a label of section 5 nor `unknown(<id>)`, where `<id>` is written in decimal without leading zeros (`unknown(007)` is rejected) and is no greater than 4,294,967,295. An `unknown(<id>)` is also rejected if `<id>` is below the document's own `type_table` and is an id in the table of section 5.1. Tables only grow, so a smaller, older table did not know the ids at or above its size. For ids at or above 44 a reader with this table cannot tell what a larger table knows, and accepts them;
- has an `extent` other than `computed` or `inferred`;
- has a lint code not in section 9, or codes not in strictly ascending byte order;
- has an unclaimed region with `len` 0, or one that starts before `header_len` or before the end of the previous region, or ends after `file_len` or overflows.

A valid document is not necessarily one a producer could emit. A reader is not required to check, for example:

- that `format_version` is 2 or 3, or that `alignment` is a power of two;
- the value of `type_table`;
- that `zero` matches anything;
- that tensors lie within the file or have distinct indices.

### 13.2 Equality and identity

Two values are **equal** when every member is equal:

- strings by their sequence of Unicode scalar values;
- integers and booleans by value;
- `lints`, `unclaimed` and every `shape` element by element, in order;
- `metadata` and `tensors` as maps: the same set of keys, and equal values for each key.

Whitespace, member order and escaping in the text play no part.

Two manifests are **identical** when they are equal in every member, with one exception: a difference in `type_table` is ignored unless at least one of the two manifests has a tensor whose `dtype` is `unknown(<id>)`, or carries the `unknown-type` lint. In that case the two are **incomparable**: their inferred extents may differ only because their producers know different types, and they are not identical.

The type table matters only for a file with a tensor of unknown type (section 6). For any other file, two producers with different tables compute the same manifest apart from `type_table`, so a table change does not invalidate the manifests of such files.

`verify` asks whether the recorded manifest and one computed from the file are identical. For two manifests computed from files by conforming producers, identity holds exactly when the files are byte-for-byte identical, up to SHA-256 collisions. Every byte lies in a digested range, and the whole-file digest is recorded as well. A manifest edited to misdescribe a file, with a digest swapped or an entry dropped, is not identical to the computed one even if its `file_sha256` is right.

Equal manifests have identical canonical text, and therefore the same root digest. Identical manifests with different `type_table` values have different root digests.

### 13.3 Differences (informative)

The reference implementation reports the differences between two manifests that are not identical, old side first:

- top-level fields that differ;
- a moved data section;
- a changed structure;
- metadata keys added, removed or changed;
- tensors added, removed, changed (dtype, shape, bytes or extent kind) or moved;
- likely renames;
- unclaimed regions without an identical counterpart;
- lints added or removed.

Tensor and region positions inside the data section are compared relative to each side's `data_offset`. A metadata edit that changes `header_len` is then reported as that edit plus one data-section shift, not as every tensor moving. When the two `header_len` values differ, zero-filled padding before the data section is not reported as changed, because its length follows from `header_len`. When the type tables differ, the report says so in a note. If neither side has a tensor of unknown type, the note is informational and the manifests can still be identical; otherwise the report lists `type_table` as a changed field and notes that inferred extents may differ for that reason alone. This reporting is not part of the format. Equality (section 13.2) is.

## 14. Versioning

The `schema` member names the format and its major version. A reader MUST reject a document whose `schema` it does not implement.

A change MUST use a new schema identifier, such as `selvedge.manifest/2`, if either of the following is true:

- some file accepted under the old rules would get a different manifest or canonical text;
- some valid old document would be rejected or read differently.

That includes:

- adding, removing or renaming a member;
- changing a digest's coverage;
- changing a preview, escaping or layout rule;
- adding a lint code or changing a trigger;
- changing a limit in a way that changes which files are accepted;
- changing the block geometry or label of a type already in the table.

Adding types to the table is the exception and does not need a new identifier. It changes `type_table`, which identity ignores for files with no unknown type (section 13.2). It also changes the manifests of files that use a newly known id, but those were already marked incomparable across tables. A new table MUST keep every existing id, label and block. The rule for contributors is that a manifest format change updates this specification, the JSON Schema and the test vectors together.

Corrections to this document that do not change any manifest do not change the schema identifier.

## 15. Test vectors

The vectors in [`testdata/`](../testdata/README.md) are synthetic files with their canonical manifests. Between them they cover:

- a minimal GGUF version 3 file;
- a GGUF file with a string array, a non-default alignment, an unknown type id, non-zero padding, every kind of preview, and a key and value outside printable ASCII;
- a GGUF file with no tensors;
- a safetensors file with `__metadata__`, an out-of-order directory and a zero-element tensor.

The README there describes each file field by field and gives the root digest of each manifest.
