# Threat model

Selvedge's foundation answers one question: **are these the same bytes as before, and if not, what changed?** This page says what that answer is worth and where it stops. It then covers the tools built on it: [declared edits](#declared-edits), the [ledger](#the-ledger-and-receipts) and the [audit statistics](#audit-statistics).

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
- **Detection of malicious weights.** Selvedge does not detect them. The `audit` commands report statistics about weights, described [below](#audit-statistics), and make no finding about what the weights do.
- **Protection at load time.** A file can change between `verify` and the moment a server loads it. Verify on a read-only mount, or verify the copy the server will open.
- **Coverage of the runtime.** Flags that override the chat template or apply an adapter at run time change behaviour without changing the file. Record the serving command line alongside the manifest.

## Declared edits

A patch states that named byte ranges of named tensors in one exact file become other bytes. What that gives you:

- `patch apply` refuses a base whose manifest root is not the one the patch names, and accepts its own output only if the written file's root equals the one the patch declares.
- `patch explain` shows, from two manifests and a patch, that every difference between the files lies in the tensors the patch declares, with the digests it declares, and that nothing else differs.

What it does not give you:

- **Authorisation.** A patch is unsigned. `apply` is not a review, and anyone who can write a patch can write one that applies.
- **Intent.** `explain` shows the bytes are accounted for. It does not show what the edit was meant to do or what it does to the model's behaviour.
- **Range-level proof from manifests.** A manifest has one digest per tensor, so `explain` works per tensor. That only the declared ranges changed inside a declared tensor is established by applying the patch to the base, not by `explain`.
- **Protection of the base.** `apply` never writes to the base file, but it trusts the file system to give back the bytes it wrote. Apply on local storage that others cannot write to.

## The ledger and receipts

A ledger records which file is current and how it got there. Each entry carries the digest of the one before it.

- **A ledger is unsigned.** Anyone who can write the file can rewrite all of it, consistently. It is evidence only against a head digest that was kept somewhere its writer cannot reach. `ledger verify --anchor` checks against such a digest.
- **The approved root must come from the reviewer.** A promotion is refused unless the root the reviewer approved equals the root computed from the candidate file. A script that fills in the approved root from the candidate file removes that check.
- **A receipt records outcomes the caller supplied.** It binds counts of fixed and regressed cases to two files and a panel. It does not show that anything was measured, or measured honestly.
- **Reviewer names are labels.** Nothing authenticates them.

## Audit statistics

The `audit` commands measure weights: how two files differ, what a low-rank adapter can change, and how the neurons of a feed-forward block are distributed. They are there to direct a person's attention.

- **A statistic is not a verdict.** No report says a file is good or bad, and the commands exit 0 whatever they measure.
- **An unremarkable report shows nothing about a file's safety.** An edit can be built to look ordinary on every one of these measures, and some edits are provably undetectable by efficient tests.
- **There are no thresholds.** What counts as unusual has not been measured on clean public checkpoints. Until it has, a number means only what a comparison with other files gives it.
- **Nothing here runs the model.** How often a neuron is used on real inputs cannot be read from weights.

## Who the attacker is

Selvedge assumes the model file is written by someone who wants the reader to misreport it. The reader therefore:

- checks every length, count and offset before using it, and caps what it will allocate;
- rejects files in which two names would collide for a C-string loader, such as a metadata key containing a NUL byte;
- records a lint for each of a fixed list of layouts that a mainstream loader would refuse or might read differently, such as gaps, out-of-order tensors and non-zero padding (the [specification](manifest-spec.md) lists every code);
- escapes every file-derived string before printing it.

The reader's only `unsafe` code is the memory-map call. A file truncated by another process while mapped can still end the process with a bus error, so audit files on storage that others cannot write to.

## Parser differentials

An integrity tool is only as good as its agreement with the loader that will run the file. If Selvedge reads a key, an alignment or a tensor one way and the loader reads it another, an attacker can hide a change in the gap. Selvedge's GGUF reader is written against llama.cpp's acceptance rules. For the departures it knows about, it either rejects the file or lists the departure under `lints` in the manifest. That list is finite and other differentials may exist. A report of a new one is treated as a vulnerability. See [Reporting problems](../README.md#reporting-problems).

## Residual risks

- A rewrite of the same length within the file system's timestamp resolution can go unnoticed by the change check that brackets a manifest pass. The digests still reflect the bytes that were read.
- On storage controlled by an attacker, such as a network or FUSE mount, successive reads of the same offset can differ. Copy the file to local storage first.
- For a tensor whose type Selvedge does not know, the extent is inferred from its neighbours. The manifest carries a lint saying so, and it is comparable only with a manifest made with the same version of the type table. Manifests of files whose tensor types are all known are unaffected by a change to the table.
