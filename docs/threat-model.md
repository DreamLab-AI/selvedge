# Threat model

Selvedge answers one question today: **are these the same bytes as before, and if not, what changed?** This page says what that answer is worth and where it stops.

## What a manifest gives you

A manifest is a set of SHA-256 digests over the bytes stored in a model file: the whole file, the header, every metadata value, every tensor and every region that nothing else claims. Equal manifests mean byte-identical files. A difference between two manifests names the metadata keys, tensors or regions that differ.

That is enough to catch:

- a file replaced or altered after you recorded it;
- a download that differs from the digest its publisher lists;
- an edit to the chat template or the tokeniser, which changes behaviour without touching a single weight;
- data placed in padding, between tensors or after the last tensor;
- a re-quantised, re-ordered or renamed tensor.

## What it does not give you

- **Provenance.** A manifest is unsigned. Anyone who can replace the file can replace the manifest stored beside it. Keep manifests somewhere the file's writer cannot reach, such as version control, and sign them with an established tool if you need proof of origin.
- **Safety.** A manifest that matches the publisher's says you hold what the publisher released. It says nothing about what the publisher put in the weights. A backdoor shipped in the original release verifies cleanly for ever.
- **Detection of malicious weights.** Selvedge currently records identity. The weight audit described in [audit-design.md](audit-design.md) is a design and is not implemented.
- **Protection at load time.** A file can change between `verify` and the moment a server loads it. Verify on a read-only mount, or verify the copy the server will open.
- **Coverage of the runtime.** Flags that override the chat template or apply an adapter at run time change behaviour without changing the file. Record the serving command line alongside the manifest.

## Who the attacker is

Selvedge assumes the model file is written by someone who wants the reader to misreport it. The reader therefore:

- checks every length, count and offset before using it, and caps what it will allocate;
- rejects files in which two names would collide for a C-string loader, such as a metadata key containing a NUL byte;
- records a lint for each of a fixed list of layouts that a mainstream loader would refuse or might read differently, such as gaps, out-of-order tensors and non-zero padding (the [specification](manifest-spec.md) lists every code);
- escapes every file-derived string before printing it.

The reader's only `unsafe` code is the memory-map call. A file truncated by another process while mapped can still end the process with a bus error, so audit files on storage that others cannot write to.

## Parser differentials

An integrity tool is only as good as its agreement with the loader that will run the file. If Selvedge reads a key, an alignment or a tensor one way and the loader reads it another, an attacker can hide a change in the gap. Selvedge's GGUF reader is written against llama.cpp's acceptance rules. For the departures it knows about, it either rejects the file or lists the departure under `lints` in the manifest. That list is finite and other differentials may exist. A report of a new one is treated as a vulnerability. See [SECURITY.md](../SECURITY.md).

## Residual risks

- A rewrite of the same length within the file system's timestamp resolution can go unnoticed by the change check that brackets a manifest pass. The digests still reflect the bytes that were read.
- On storage controlled by an attacker, such as a network or FUSE mount, successive reads of the same offset can differ. Copy the file to local storage first.
- For a tensor whose type Selvedge does not know, the extent is inferred from its neighbours. The manifest carries a lint saying so, and it is comparable only with a manifest made with the same version of the type table. Manifests of files whose tensor types are all known are unaffected by a change to the table.
