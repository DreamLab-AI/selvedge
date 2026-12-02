# The `selvedge.ledger/1`, `selvedge.panel/1` and `selvedge.receipt/1` formats

Status: draft, version 1 of each schema. The reference implementation is the Rust crate `selvedge-ledger` in this repository. Where this document and that crate disagree, report it as a bug.

## 1. Scope

This document defines three JSON documents and the rules for writing one of them:

- A **ledger** is the reviewed revision history of one model file. Each revision names the file's identity after a change.
- A **panel** is a list of test cases. For each case, the caller states whether each of two models got it right.
- A **receipt** counts a panel into four outcomes and binds the counts to both models and to the panel.

Every file identity in these documents is the `root_sha256` of a `selvedge.manifest/1` document ([manifest-spec.md](manifest-spec.md), section 11.3). There is no second identity scheme.

A ledger records. It does not evaluate models, run inference or inspect weights. A receipt holds what the caller reported, and it does not show that anything was measured (section 12).

JSON Schemas are provided in [`schema/selvedge.ledger-1.schema.json`](../schema/selvedge.ledger-1.schema.json), [`schema/selvedge.panel-1.schema.json`](../schema/selvedge.panel-1.schema.json) and [`schema/selvedge.receipt-1.schema.json`](../schema/selvedge.receipt-1.schema.json). They express less than this text does.

### Conventions

- The key words MUST, MUST NOT, SHOULD and MAY are used as described in RFC 2119 and RFC 8174, and only where they are capitalised.
- A **digest** is a SHA-256 (FIPS 180-4) written as exactly 64 lowercase hexadecimal digits.
- The **canonical text** of a JSON value is defined in section 11 of the manifest specification: members sorted by the bytes of their names, a two-space indent, one escaping for each string, and a final line feed. The canonical text of a value is always rendered on its own, starting at depth 0, even when the value sits inside a larger document.
- An integer is in the range of a 64-bit unsigned integer and is written without a sign, fraction or exponent.

## 2. Text fields

The following fields hold free text:

- operation ids;
- reviewer names;
- evidence notes;
- case ids.

A free-text field MUST meet all of these conditions:

- It is not empty and does not consist only of whitespace (Unicode `White_Space`).
- Its UTF-8 encoding is no longer than the field's limit (section 14).
- It contains none of these code points:
  - U+0000 to U+001F;
  - U+007F to U+009F;
  - U+061C;
  - U+180E;
  - U+200B to U+200F;
  - U+2028 to U+202E;
  - U+2060 to U+206F;
  - U+FEFF;
  - U+FFF9 to U+FFFB.

These are the control characters and a fixed list of invisible format characters: bidirectional controls, zero-width characters, the line and paragraph separators, the byte order mark and the interlinear annotation marks. The list is fixed instead of drawn from a Unicode table, so every implementation refuses the same characters. The blank check uses the Unicode `White_Space` property, a list of 25 code points that has not changed since Unicode 6.3. A display SHOULD still escape text before printing it. The reference tool uses `selvedge_tensor::escape_for_terminal`.

An **evidence kind** is 1 to 64 bytes. Each byte is one of `a`–`z`, `0`–`9`, `.`, `_` and `-`. The first byte is a letter or a digit.

## 3. The ledger document

A ledger is a JSON object with exactly two members:

| Member | Type | Value |
|---|---|---|
| `schema` | string | `selvedge.ledger/1` |
| `entries` | array of entries | at least one, oldest first |

An **entry** is an object with exactly these members. All of them are always present.

| Member | Type | Value |
|---|---|---|
| `revision` | integer | the entry's position: 0, 1, 2, ... |
| `previous_sha256` | digest or `null` | `null` for revision 0, and only then. Otherwise the entry digest of the previous entry (section 4) |
| `operation` | text, at most 128 bytes | the operation id that wrote the entry |
| `reviewer` | text, at most 128 bytes | who reviewed and recorded the change |
| `action` | object | one of the three actions below |

Every action has a `kind` member, and the other members depend on the kind. All members are always present, including those whose value is `null`.

**`init`** names the first head.

| Member | Type | Value |
|---|---|---|
| `kind` | string | `init` |
| `root` | digest | manifest root of the first head |

**`promote`** moves the head after review.

| Member | Type | Value |
|---|---|---|
| `kind` | string | `promote` |
| `base_root` | digest | the head before this entry |
| `candidate_root` | digest | the head after this entry, which is also the root the reviewer approved |
| `patch_sha256` | digest or `null` | digest of the patch document, or `null` if the change has none |
| `evidence` | array, at most 64 items | evidence items in the caller's order |
| `receipt` | receipt check or `null` | section 13 |

An **evidence item** is an object with exactly these members:

| Member | Type | Value |
|---|---|---|
| `kind` | evidence kind | a label, such as `manifest-diff` or `eval-log` |
| `sha256` | digest | digest of the evidence document |
| `note` | text of at most 512 bytes, or `null` | a short note |

The ledger gives no meaning to an evidence kind. It records the digest and never fetches or checks the document.

**`rollback`** returns the head to an earlier revision's root.

| Member | Type | Value |
|---|---|---|
| `kind` | string | `rollback` |
| `base_root` | digest | the head before this entry |
| `target_revision` | integer | an earlier revision |
| `target_root` | digest | that revision's head, which is the head after this entry |

The **head** after an entry is:

- `root` for `init`;
- `candidate_root` for `promote`;
- `target_root` for `rollback`.

The head of the ledger is the head after its last entry.

## 4. Entry digests and the head digest

The **entry digest** of an entry is the SHA-256 of the entry's canonical text, rendered on its own at depth 0. It covers the revision number, the link to the previous entry, the operation id, the reviewer and the whole action.

The **head digest** is the entry digest of the last entry.

Because each entry carries the digest of the one before it, the digest of entry *n* fixes entries 0 to *n*. See section 9 for what this does and does not give.

### Example

Take an `init` entry with operation id `init`, reviewer `A. Reviewer`, and the synthetic root `0270da4d…` (the SHA-256 of the two bytes `v0`). Its canonical text is:

```json
{
  "action": {
    "kind": "init",
    "root": "0270da4daac514f30bece5788a87ad7b800f59476d0d7e6f70d4b61fbc4f5e9e"
  },
  "operation": "init",
  "previous_sha256": null,
  "reviewer": "A. Reviewer",
  "revision": 0
}
```

Its entry digest is `4469b6a3d8b19a3b1ee163cf4c2912ed77bcac35a4b01a2eca091448ad617709`. The next entry in the ledger would carry that value as `previous_sha256`. Within the ledger document, the entry is indented by four more spaces. The digest is still taken over the text above.

## 5. Valid ledgers

A reader MUST reject a document that:

- is longer than 67,108,864 bytes (64 MiB), is not UTF-8, or is not a single JSON value with nothing after it;
- has a member missing or unknown at any level, or repeats a member name in any object;
- gives a member a value of the wrong type, including an integer written with a fraction or exponent;
- has a `schema` other than `selvedge.ledger/1`;
- has a digest, text field or evidence kind that breaks section 2;
- has no entries or more than 100,000;
- has an entry whose `revision` is not its position;
- has a first entry that is not `init`, or an `init` anywhere else;
- has a `previous_sha256` that is not `null` on the first entry, or that is not the previous entry's digest on any other entry;
- uses an operation id twice;
- has a `promote` that breaks any of these rules:
  - its `base_root` is not the previous head;
  - its `candidate_root` equals its `base_root`;
  - it has more than 64 evidence items;
  - it has a receipt check that breaks section 13;
- has a `rollback` that breaks any of these rules:
  - its `base_root` is not the previous head;
  - its `target_revision` is not below its own revision;
  - its `target_root` is not the head after the target revision;
  - its `target_root` equals its `base_root`.

A reader MUST check the whole chain each time it loads a ledger. A writer MUST NOT append to a ledger that fails these checks.

The document need not be in canonical text to be valid. A ledger whose indentation or line endings were changed, for example by a version-control checkout that converts line endings, still verifies. Writers MUST write canonical text, and the reference `verify` reports whether the stored text is canonical.

## 6. Writing

Every write except `init` names an **operation**:

- an operation id;
- a reviewer;
- the **expected revision**, which is the head revision the change was prepared against.

A writer checks the following rules in this order. The first rule that fails decides the error, and the ledger is left unchanged.

**Promote.** The caller supplies:

- the base root;
- the candidate root, computed from the actual candidate file;
- the approved root, which is the root the reviewer approved;
- the patch digest, if there is one — `patch_sha256` is the SHA-256 of the patch's canonical
  text (patch-spec section 6), not of the file's bytes; the command-line tool parses the patch
  and refuses it unless its `base_root` and `candidate_root` are the roots it computes from the
  base and candidate files;
- the evidence items;
- optionally, a receipt with a policy;
- the gate, `record` or `require`.

The writer then checks:

1. **Operation id.** Suppose an entry with this operation id already exists. The writer builds the entry these inputs would have produced at revision *expected revision + 1*, linked to the digest of entry *expected revision*. If that entry equals the recorded entry, and the approved root equals the candidate root, the recorded entry is returned and nothing is written. Otherwise the write is refused as a conflict. An identical retry therefore succeeds even after other entries have been appended, and a reused id with any different input fails.
2. **Stale revision.** The expected revision MUST be the head revision.
3. **Base.** The base root MUST be the head root.
4. **Change.** The candidate root MUST differ from the base root.
5. **Approval.** The approved root MUST equal the candidate root. The reference API takes both values and compares them. The command-line tool computes the candidate root from the file itself.
6. **Evidence.** There MUST be at most 64 evidence items.
7. **Receipt.** An attached receipt MUST be valid (section 11), and its `base_root` and `candidate_root` MUST equal the promote's. With the gate `require`, a missing receipt is refused, and so is a receipt that fails its policy.

The new entry records the receipt check with `passed` set to the policy's verdict and `gate` set to the caller's gate.

**Rollback.** The caller supplies the target revision.

1. **Operation id.** As for a promote. The would-be entry's `base_root` is the head after the expected revision, and its `target_root` is the head after the target revision.
2. **Stale revision.** As for a promote.
3. **Target.** The target revision MUST exist and be below the head revision.
4. **Change.** The target's head MUST differ from the current head.

**Init.** The caller supplies an operation id, a reviewer and a root. If no ledger exists, one is created holding the single `init` entry. Otherwise there are three cases:

- If the existing first entry equals the one these inputs produce, it is returned and nothing is written.
- If some entry has this operation id, the write is refused as a conflict.
- Otherwise the ledger is already initialised, and the write is refused.

A write that would take the document past 64 MiB or 100,000 entries is refused.

Refusing a promote or rollback that leaves the head where it is (rule 4 of each) is a choice of this format. A change that moves nothing has nothing to review.

## 7. Storage

A ledger is a single file holding its canonical text. A writer that shares the file with other writers MUST follow this sequence:

1. Take an exclusive lock on the sidecar file `<ledger>.lock`, creating it if absent. The sidecar is locked, not the ledger, because the ledger is replaced by a rename and a lock held on a replaced file protects nothing.
2. Read and fully validate the ledger from storage. Earlier reads are not reused.
3. Apply the rules of section 6. If they produce an existing entry, release the lock and write nothing.
4. Write the new canonical text to `<ledger>.tmp` in the same directory, after removing any file already at that path, and flush it to storage.
5. Rename `<ledger>.tmp` over `<ledger>`.
6. Flush the directory to storage, where the platform allows it.
7. Release the lock.

The reference implementation locks with `flock` on Unix and `LockFileEx` on Windows, through the `fs4` crate. `flock` locks an open file description, so two threads that open the lock file separately exclude each other, as two processes do. The operating system releases both kinds of lock when the holder exits, so a crashed writer leaves no stale lock. The lock file stays on disk and MUST NOT be deleted while a writer may be waiting. The locks are advisory: they order writers that follow this section, nothing else. On network file systems they are only as reliable as the file system's lock support.

A reader SHOULD take a shared lock on `<ledger>.lock` while it reads, if that file exists and can be opened. A reader that cannot open it, for example in a read-only checkout, MAY read without a lock. The rename replaces the whole file at once, so even an unlocked reader sees either the old document or the new one. The shared lock stops a reader holding the ledger open while a writer replaces it, which some Windows configurations refuse. A writer MUST NOT ask for a shared lock while it holds the exclusive one: both lock kinds would block on the writer's own lock.

A `<ledger>.tmp` left by a crash is never read, and the next write replaces it. Flushing the directory after the rename is best effort. The rename has already happened, so a failure to flush does not make the write fail.

## 8. Queries

An implementation provides at least:

- the head entry;
- the entry at a given revision;
- the full history;
- verification of the whole chain (section 5), reporting the entry count, head revision, head root and head digest;
- the revisions after which a given root was head;
- an **anchor check**: given a revision and a digest retained from an earlier reading, confirm that the entry at that revision still exists and still has that digest.

## 9. What the chain gives, and what it does not

- **The ledger is unsigned.** Anyone who can write the file can rewrite every entry, recompute every link and produce a ledger that verifies. A ledger that verifies is only a well-formed history. It is not evidence of what happened.
- **A retained digest makes rewriting evident.** Keep a head digest somewhere the ledger's writers cannot reach, such as a commit, a ticket or a message signed with an established tool. Any later change to entries 0 to *n* then fails the anchor check for revision *n*. That includes removing them by truncation. The digest says nothing about entries appended after revision *n*.
- **Reviewer names are labels.** They are typed by the caller. Nothing authenticates them.
- **The ledger does not check the world.** It does not check that the head root is the file a server loads, that a patch or evidence document exists, or what any of them says. It does not check that a promoted file is safe.

## 10. The panel document

A panel is a JSON object with exactly these members:

| Member | Type | Value |
|---|---|---|
| `schema` | string | `selvedge.panel/1` |
| `cases` | array of cases | 1 to 1,000,000, in the caller's order |

A **case** is an object with exactly these members:

| Member | Type | Value |
|---|---|---|
| `id` | text, at most 256 bytes | unique within the panel |
| `base` | boolean | whether the base model's answer was judged correct |
| `candidate` | boolean | whether the candidate model's answer was judged correct |

A reader MUST reject any of the following:

- a document longer than 64 MiB;
- an unknown, missing or repeated member;
- a value of the wrong type;
- another schema;
- an invalid or repeated id;
- an empty case list.

The **panel digest** is the SHA-256 of the panel's canonical text. Case order is part of the panel: the same cases in another order have another digest.

## 11. The receipt document

A receipt is a JSON object with exactly these members:

| Member | Type | Value |
|---|---|---|
| `schema` | string | `selvedge.receipt/1` |
| `base_root` | digest | manifest root of the base model file |
| `candidate_root` | digest | manifest root of the candidate model file |
| `panel_sha256` | digest | the panel digest |
| `cases` | integer | number of cases, from 1 to 1,000,000 |
| `both_correct` | integer | cases with `base` and `candidate` both true |
| `fixed` | integer | cases with `base` false and `candidate` true |
| `regressed` | integer | cases with `base` true and `candidate` false |
| `both_wrong` | integer | cases with `base` and `candidate` both false |

`both_correct + fixed + regressed + both_wrong` MUST equal `cases`, computed without overflow. A reader MUST reject a receipt that breaks this rule, as well as any of the following:

- an unknown, missing or repeated member;
- a value of the wrong type;
- another schema;
- an invalid digest;
- a document longer than 65,536 bytes.

A receipt's digest, where one is needed, is the SHA-256 of its canonical text.

The panel in section 10 has the canonical digest `9cc5af602e895468ecc60f8b3cc1bf5b50e6fb95dc6a80759fdec17431c464cc` when its cases are `q1` (both true) and `q2` (`base` false, `candidate` true).

## 12. What a receipt shows

A receipt shows how the caller scored each case, counted correctly and bound to two roots and one panel. It does not show:

- that either model was run;
- which inputs, prompts, decoding settings or graders produced the judgements;
- that the panel is representative of anything;
- that the base and candidate files were the files the roots name when the cases were scored.

Keep the panel, and whatever produced its judgements, if the receipt must be rescored or audited.

## 13. Policies and receipt checks

A **policy** is an object with exactly these members:

| Member | Type | Value |
|---|---|---|
| `max_regressed` | integer | most regressions allowed |
| `min_fixed` | integer | fewest fixes required |
| `max_fixed` | integer or `null` | most fixes allowed, or `null` for no bound |

`max_fixed`, when not `null`, MUST NOT be below `min_fixed`. A receipt **passes** a policy when all of these hold:

- `regressed <= max_regressed`;
- `fixed >= min_fixed`;
- `fixed <= max_fixed`, if `max_fixed` is not `null`.

Only the counts are read. Two policies have names:

- **no regression**: `max_regressed` 0, `min_fixed` 0, `max_fixed` `null`;
- **exact**: `max_regressed` 0, `min_fixed` 0, `max_fixed` 0. No case may change in either direction.

A **receipt check** in a promote is an object with exactly these members:

| Member | Type | Value |
|---|---|---|
| `receipt` | receipt | section 11 |
| `policy` | policy | the policy the caller stated |
| `passed` | boolean | whether the receipt passes the policy |
| `gate` | string | `record`: the verdict is recorded and does not stop the promote. `require`: the promote was refused unless the receipt passed |

A reader MUST reject a receipt check that breaks any of these rules:

- the receipt is invalid;
- the receipt's roots are not the promote's `base_root` and `candidate_root`;
- `passed` does not equal the policy's verdict;
- `gate` is `require` and `passed` is false.

## 14. Limits

| Limit | Value |
|---|---|
| Ledger document | 67,108,864 bytes |
| Entries in a ledger | 100,000 |
| Evidence items on one promote | 64 |
| Operation id | 128 bytes |
| Reviewer | 128 bytes |
| Evidence note | 512 bytes |
| Evidence kind | 64 bytes |
| Case id | 256 bytes |
| Cases in a panel | 1,000,000 |
| Panel document | 67,108,864 bytes |
| Receipt document | 65,536 bytes |

Each write rewrites the whole ledger, so the cost of a write grows with the ledger's length. Ledgers are meant to stay far below these limits.

## 15. Versioning

Each `schema` member names a format and its major version. A reader MUST reject a document whose `schema` it does not implement. A change MUST use a new identifier, such as `selvedge.ledger/2`, if a valid old document would be rejected or read differently, or if the same inputs would produce different canonical text or a different digest. That includes:

- adding, removing or renaming a member;
- changing a validity rule, a write rule, a limit or the text rules.

Corrections to this document that change no document do not change an identifier.
