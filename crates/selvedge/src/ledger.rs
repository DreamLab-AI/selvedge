//! `selvedge ledger` and `selvedge receipt`: reviewed revision histories and
//! paired-evaluation receipts, through `selvedge-ledger`.

use std::fs::File;
use std::io;

use selvedge_ledger::{
    Digest, Error, Evidence, EvidenceKind, Ledger, LedgerFile, Note, Operation, OperationId,
    Policy, Promotion, Reviewer, Rollback, Status,
};
use selvedge_tensor::canonical_json;
use serde_json::{json, Value};
use sha2::{Digest as _, Sha256};

use crate::args::{self, Spec};
use crate::patch::{patch_digest, read_patch};
use crate::{help, note, out, wants_help, write_output};
use crate::{CliResult, Outcome};

pub(crate) const USAGE: &str = "usage:
  selvedge ledger init <ledger.json> --file <model> --op <ID> --reviewer <NAME>
  selvedge ledger show <ledger.json> [--revision <N> | --history] [--root <digest> | --file <model>] [--json]
  selvedge ledger check-promote|promote <ledger.json> --expect <N> --base <file> --candidate <file>
      --approved <ROOT> --op <ID> --reviewer <NAME> [--patch <patch.json>]
      [--evidence <KIND>=<file>[:<NOTE>]]... [--receipt <receipt.json> --policy <P> [--require-pass]]
  selvedge ledger check-rollback|rollback <ledger.json> --expect <N> --to <REV> --op <ID> --reviewer <NAME>
  selvedge ledger verify <ledger.json> [--anchor <REV>:<SHA256>] [--json]

Roots are computed from the files named by --file, --base and --candidate.
--approved is the root the reviewer approved, typed by the caller and never
taken from the candidate file, so that a file swapped after review is refused
instead of recorded. --expect names the head revision the change was prepared
against. --patch records the digest of the patch's canonical text, and is
refused unless the patch's roots are those of --base and --candidate.
--evidence records the SHA-256 of a file: the file name runs to the first
colon after any drive prefix such as C:\\, and the rest is the note.
--policy is no-regression, exact, or MAX_REGRESSED,MIN_FIXED[,MAX_FIXED].
--require-pass refuses the promote unless the receipt passes its policy;
without it the verdict is recorded and does not stop the promote.
check-promote and check-rollback apply every rule and write nothing.

show prints the head entry, one revision, or the history. With --root or
--file it also says whether that root is the head: exit 0 if it is, 1 if not.
verify checks the whole chain and an optional retained entry digest: exit 1
if the chain is broken or the anchor does not match.

Exit status: 1 when a promote is refused because its receipt fails the policy
under --require-pass; 2 for every other refusal (a stale --expect, a base or
approval mismatch, a reused operation id) and for any error. A refused change
writes nothing. The ledger is unsigned: a reviewer name is a label, and a
retained head digest is what makes later rewriting evident.";

pub(crate) const RECEIPT_USAGE: &str = "usage:
  selvedge receipt <panel.json> --base <file> --candidate <file> [-o <receipt.json>] [--policy <P>]

Counts a selvedge.panel/1 document into both_correct, fixed, regressed and
both_wrong, bound to the manifest roots of --base and --candidate and to the
panel's digest. Without -o the receipt is printed to stdout; with -o it is
written atomically. The counts, and the verdict under --policy
(no-regression, exact, or MAX_REGRESSED,MIN_FIXED[,MAX_FIXED]), go to stderr.
Exit 1 if the receipt fails the policy (the receipt is written either way);
with no --policy there is no verdict.
A receipt holds what the caller reported: it does not show that either model
was run.";

pub(crate) fn run(args: &[String]) -> CliResult {
    let Some((command, rest)) = args.split_first() else {
        return Err(USAGE.to_string());
    };
    if wants_help(args) || command == "help" {
        return help(USAGE);
    }
    match command.as_str() {
        "init" => init(rest),
        "show" => show(rest),
        "check-promote" => promote(rest, false),
        "promote" => promote(rest, true),
        "check-rollback" => rollback(rest, false),
        "rollback" => rollback(rest, true),
        "verify" => verify(rest),
        other => Err(format!("unknown ledger command {other:?}\n{USAGE}")),
    }
}

/// The manifest root of a model file.
fn root_of(path: &str) -> Result<Digest, String> {
    selvedge_ledger::file_root(path).map_err(|e| format!("{path}: {e}"))
}

fn operation_id(text: &str) -> Result<OperationId, String> {
    OperationId::new(text).map_err(|e| format!("--op: {e}"))
}

fn reviewer(text: &str) -> Result<Reviewer, String> {
    Reviewer::new(text).map_err(|e| format!("--reviewer: {e}"))
}

fn digest(flag: &str, text: &str) -> Result<Digest, String> {
    Digest::parse(text).map_err(|e| format!("{flag}: {e}"))
}

/// Parses `no-regression`, `exact` or `R,F[,MAXF]`.
pub(crate) fn policy(text: &str) -> Result<Policy, String> {
    match text {
        "no-regression" => Ok(Policy::no_regression()),
        "exact" => Ok(Policy::exact()),
        other => {
            let parts: Vec<&str> = other.split(',').collect();
            let policy = match parts.as_slice() {
                [r, f] => Policy::new(
                    args::u64_value("--policy", r)?,
                    args::u64_value("--policy", f)?,
                ),
                [r, f, m] => Policy::new(
                    args::u64_value("--policy", r)?,
                    args::u64_value("--policy", f)?,
                )
                .with_max_fixed(args::u64_value("--policy", m)?)
                .map_err(|e| format!("--policy: {e}"))?,
                _ => {
                    return Err(format!(
                        "--policy: {other:?} is not no-regression, exact or \
                         MAX_REGRESSED,MIN_FIXED[,MAX_FIXED]"
                    ))
                }
            };
            Ok(policy)
        }
    }
}

/// Length of a drive prefix such as `C:\` or `C:/` at the start of `text`,
/// whose colon belongs to the file name.
fn drive_prefix(text: &str) -> usize {
    match text.as_bytes() {
        [letter, b':', b'\\' | b'/', ..] if letter.is_ascii_alphabetic() => 2,
        _ => 0,
    }
}

/// Splits `<file>[:<NOTE>]` at the first colon after any drive prefix.
fn split_note(text: &str) -> (&str, Option<&str>) {
    let skip = drive_prefix(text);
    let colon = text
        .get(skip..)
        .and_then(|tail| tail.find(':'))
        .and_then(|i| i.checked_add(skip));
    match colon {
        Some(at) => match (text.get(..at), text.get(at..).and_then(|t| t.get(1..))) {
            (Some(file), Some(note)) => (file, Some(note)),
            _ => (text, None),
        },
        None => (text, None),
    }
}

/// SHA-256 of a file's bytes, streamed.
fn hash_file(path: &str) -> Result<Digest, String> {
    let mut file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut hasher = Sha256::new();
    io::copy(&mut file, &mut hasher).map_err(|e| format!("{path}: {e}"))?;
    let hex = format!("{:x}", hasher.finalize());
    Digest::parse(&hex).map_err(|e| e.to_string())
}

/// Parses `--evidence KIND=<file>[:NOTE]` and hashes the file.
fn evidence(text: &str) -> Result<Evidence, String> {
    let (kind, rest) = text
        .split_once('=')
        .ok_or_else(|| format!("--evidence {text:?}: expected KIND=<file>[:NOTE]"))?;
    let kind = EvidenceKind::new(kind).map_err(|e| format!("--evidence: {e}"))?;
    let (file, note) = split_note(rest);
    let item = Evidence::new(kind, hash_file(file)?);
    Ok(match note {
        Some(note) => item.with_note(Note::new(note).map_err(|e| format!("--evidence: {e}"))?),
        None => item,
    })
}

/// Turns a refused write into an exit status: a receipt that fails its
/// policy under `--require-pass` is a failed check (1), anything else an
/// error (2).
fn refusal(error: Error) -> CliResult {
    match error {
        Error::ReceiptFailed { .. } => {
            out(&format!("refused: {error}\n"))?;
            Ok(Outcome::Different)
        }
        other => Err(other.to_string()),
    }
}

/// Prints the result of a write, with the entry as the ledger now holds it.
fn report_write(file: &LedgerFile, result: Result<selvedge_ledger::Outcome, Error>) -> CliResult {
    let outcome = match result {
        Ok(outcome) => outcome,
        Err(error) => return refusal(error),
    };
    let revision = outcome.entry.revision;
    let heading = match outcome.status {
        Status::Appended => format!("appended: revision {revision}"),
        Status::Replayed => {
            format!("replayed: revision {revision} already records this operation; nothing written")
        }
    };
    // Re-read so the text shown is what the ledger holds; if that fails the
    // write still happened, so report its digest rather than an error.
    let text = file.load().ok().and_then(|ledger| {
        if ledger.entry(revision) == Some(&outcome.entry) {
            ledger.entry_text(revision)
        } else {
            None
        }
    });
    match text {
        Some(text) => out(&format!("{heading}\n{text}"))?,
        None => {
            let digest = outcome.entry.sha256().map_err(|e| e.to_string())?;
            out(&format!("{heading}\nentry_sha256 {digest}\n"))?;
            note("the entry could not be re-read from the ledger");
        }
    }
    Ok(Outcome::Same)
}

/// Prints the result of a check against an in-memory copy of the ledger.
fn report_check(ledger: &Ledger, result: Result<selvedge_ledger::Outcome, Error>) -> CliResult {
    let outcome = match result {
        Ok(outcome) => outcome,
        Err(error) => return refusal(error),
    };
    let revision = outcome.entry.revision;
    let heading = match outcome.status {
        Status::Appended => format!("check passed: would append revision {revision}"),
        Status::Replayed => format!(
            "check passed: revision {revision} already records this operation; \
             nothing would be written"
        ),
    };
    let text = ledger
        .entry_text(revision)
        .ok_or("internal error: the checked entry is not in the ledger")?;
    out(&format!("{heading}\n{text}"))?;
    Ok(Outcome::Same)
}

fn init(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &["--file", "--op", "--reviewer"],
        repeated: &[],
        switches: &[],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [path] = parsed.exact::<1>(USAGE)?;
    let op = operation_id(parsed.required("--op", USAGE)?)?;
    let reviewer = reviewer(parsed.required("--reviewer", USAGE)?)?;
    let root = root_of(parsed.required("--file", USAGE)?)?;
    let file = LedgerFile::new(path);
    let result = file.init(&op, &reviewer, &root);
    report_write(&file, result)
}

fn promote(rest: &[String], write: bool) -> CliResult {
    let spec = Spec {
        values: &[
            "--expect",
            "--base",
            "--candidate",
            "--approved",
            "--op",
            "--reviewer",
            "--patch",
            "--receipt",
            "--policy",
        ],
        repeated: &["--evidence"],
        switches: &["--require-pass"],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    parsed.requires("--receipt", "--policy")?;
    parsed.requires("--policy", "--receipt")?;
    parsed.requires("--require-pass", "--receipt")?;
    let [path] = parsed.exact::<1>(USAGE)?;
    let expect = args::u64_value("--expect", parsed.required("--expect", USAGE)?)?;
    let op = operation_id(parsed.required("--op", USAGE)?)?;
    let reviewer = reviewer(parsed.required("--reviewer", USAGE)?)?;
    let approved = digest("--approved", parsed.required("--approved", USAGE)?)?;
    let base_path = parsed.required("--base", USAGE)?;
    let candidate_path = parsed.required("--candidate", USAGE)?;
    let base_root = root_of(base_path)?;
    let candidate_root = root_of(candidate_path)?;
    let mut promotion = Promotion::new(base_root.clone(), candidate_root.clone(), approved);
    if let Some(patch_path) = parsed.value("--patch") {
        let patch = read_patch(patch_path)?;
        if patch.base_root() != base_root.as_str() {
            return Err(format!(
                "{patch_path}: the patch's base_root {} is not the root of {base_path}, {base_root}",
                patch.base_root()
            ));
        }
        if patch.candidate_root() != candidate_root.as_str() {
            return Err(format!(
                "{patch_path}: the patch's candidate_root {} is not the root of {candidate_path}, \
                 {candidate_root}",
                patch.candidate_root()
            ));
        }
        promotion = promotion.with_patch(digest("--patch", &patch_digest(&patch)?)?);
    }
    for item in parsed.all("--evidence") {
        promotion = promotion.with_evidence(evidence(item)?);
    }
    if let Some(receipt_path) = parsed.value("--receipt") {
        let receipt = selvedge_ledger::read_receipt(receipt_path)
            .map_err(|e| format!("{receipt_path}: {e}"))?;
        let policy = policy(parsed.required("--policy", USAGE)?)?;
        promotion = promotion.with_receipt(receipt, policy);
        if parsed.switch("--require-pass") {
            promotion = promotion.require_passing_receipt();
        }
    }
    let operation = Operation::new(op, reviewer, expect);
    let file = LedgerFile::new(path);
    if write {
        let result = file.promote(&operation, &promotion);
        report_write(&file, result)
    } else {
        let mut ledger = file.load().map_err(|e| e.to_string())?;
        let result = ledger.promote(&operation, &promotion);
        report_check(&ledger, result)
    }
}

fn rollback(rest: &[String], write: bool) -> CliResult {
    let spec = Spec {
        values: &["--expect", "--to", "--op", "--reviewer"],
        repeated: &[],
        switches: &[],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [path] = parsed.exact::<1>(USAGE)?;
    let expect = args::u64_value("--expect", parsed.required("--expect", USAGE)?)?;
    let target = args::u64_value("--to", parsed.required("--to", USAGE)?)?;
    let op = operation_id(parsed.required("--op", USAGE)?)?;
    let reviewer = reviewer(parsed.required("--reviewer", USAGE)?)?;
    let operation = Operation::new(op, reviewer, expect);
    let change = Rollback::new(target);
    let file = LedgerFile::new(path);
    if write {
        let result = file.rollback(&operation, &change);
        report_write(&file, result)
    } else {
        let mut ledger = file.load().map_err(|e| e.to_string())?;
        let result = ledger.rollback(&operation, &change);
        report_check(&ledger, result)
    }
}

/// An entry and its digest as a JSON value.
fn entry_json(ledger: &Ledger, revision: u64) -> Result<Value, String> {
    let entry = ledger
        .entry(revision)
        .ok_or_else(|| format!("no revision {revision}"))?;
    let digest = ledger
        .entry_sha256(revision)
        .ok_or_else(|| format!("no revision {revision}"))?;
    let entry = serde_json::to_value(entry).map_err(|e| e.to_string())?;
    Ok(json!({"entry": entry, "entry_sha256": digest.as_str()}))
}

fn show(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &["--revision", "--root", "--file"],
        repeated: &[],
        switches: &["--history", "--json"],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    parsed.exclusive("--revision", "--history")?;
    parsed.exclusive("--root", "--file")?;
    let [path] = parsed.exact::<1>(USAGE)?;
    let ledger = LedgerFile::new(path).load().map_err(|e| e.to_string())?;
    let head = ledger.head();
    let root = match (parsed.value("--root"), parsed.value("--file")) {
        (Some(text), _) => Some(digest("--root", text)?),
        (None, Some(model)) => Some(root_of(model)?),
        (None, None) => None,
    };
    let revisions: Vec<u64> = if parsed.switch("--history") {
        ledger.entries().iter().map(|e| e.revision).collect()
    } else if let Some(text) = parsed.value("--revision") {
        let revision = args::u64_value("--revision", text)?;
        if ledger.entry(revision).is_none() {
            return Err(format!(
                "no revision {revision} (head is revision {})",
                head.revision
            ));
        }
        vec![revision]
    } else if root.is_none() {
        vec![head.revision]
    } else {
        Vec::new()
    };
    let headed: Vec<u64> = root
        .as_ref()
        .map(|r| ledger.revisions_with_head(r).collect())
        .unwrap_or_default();
    let is_head = root.as_ref().is_some_and(|r| head.head_root() == r);

    if parsed.switch("--json") {
        let entries = revisions
            .iter()
            .map(|&r| entry_json(&ledger, r))
            .collect::<Result<Vec<_>, _>>()?;
        let mut value = json!({
            "entries": entries,
            "head": {
                "entry_sha256": ledger.head_sha256().as_str(),
                "revision": head.revision,
                "root": head.head_root().as_str(),
            },
        });
        if let (Some(root), Some(object)) = (&root, value.as_object_mut()) {
            object.insert(
                "root".to_string(),
                json!({"digest": root.as_str(), "is_head": is_head, "revisions": headed}),
            );
        }
        out(&canonical_json(&value))?;
    } else {
        let mut text = String::new();
        if parsed.switch("--history") {
            text.push_str(&ledger.history_text());
        } else {
            for revision in &revisions {
                if let Some(entry) = ledger.entry_text(*revision) {
                    text.push_str(&entry);
                }
            }
        }
        if let Some(root) = &root {
            if is_head {
                text.push_str(&format!(
                    "root {root}: the head (revision {})\n",
                    head.revision
                ));
            } else {
                text.push_str(&format!(
                    "root {root}: not the head (revision {} has {})\n",
                    head.revision,
                    head.head_root()
                ));
            }
            if headed.is_empty() {
                text.push_str("  never the head\n");
            } else {
                let list: Vec<String> = headed.iter().map(u64::to_string).collect();
                text.push_str(&format!("  head after revision(s) {}\n", list.join(", ")));
            }
        }
        out(&text)?;
    }
    Ok(if root.is_some() && !is_head {
        Outcome::Different
    } else {
        Outcome::Same
    })
}

/// Parses `--anchor REV:SHA256`.
fn anchor(text: &str) -> Result<(u64, Digest), String> {
    let (revision, sha) = text
        .split_once(':')
        .ok_or_else(|| format!("--anchor {text:?}: expected REV:SHA256"))?;
    Ok((
        args::u64_value("--anchor", revision)?,
        digest("--anchor", sha)?,
    ))
}

fn verify(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &["--anchor"],
        repeated: &[],
        switches: &["--json"],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [path] = parsed.exact::<1>(USAGE)?;
    let anchor = parsed.value("--anchor").map(anchor).transpose()?;
    let json = parsed.switch("--json");
    let file = LedgerFile::new(path);
    let checked = match file.verify() {
        Ok(checked) => checked,
        Err(error @ Error::Chain { .. }) => {
            if json {
                out(&canonical_json(&json!({
                    "problem": error.to_string(),
                    "verified": false,
                })))?;
            } else {
                out(&format!("not verified: {error}\n"))?;
            }
            return Ok(Outcome::Different);
        }
        Err(error) => return Err(error.to_string()),
    };
    let summary = &checked.verification;
    // The anchor needs the ledger itself, which `LedgerFile::verify` does
    // not return: read it again and require the same head.
    let anchor_result = match &anchor {
        Some((revision, sha)) => {
            let ledger = file.load().map_err(|e| e.to_string())?;
            if ledger.head_sha256() != &summary.head_sha256 {
                return Err(
                    "the ledger changed while it was being verified; run verify again".to_string(),
                );
            }
            match ledger.check_anchor(*revision, sha) {
                Ok(()) => Some(Ok(())),
                Err(error @ (Error::AnchorMismatch { .. } | Error::NoSuchRevision { .. })) => {
                    Some(Err(error.to_string()))
                }
                Err(error) => return Err(error.to_string()),
            }
        }
        None => None,
    };
    if json {
        let anchor_value = match (&anchor, &anchor_result) {
            (Some((revision, sha)), Some(result)) => json!({
                "expected": sha.as_str(),
                "matches": result.is_ok(),
                "problem": result.as_ref().err(),
                "revision": revision,
            }),
            _ => Value::Null,
        };
        out(&canonical_json(&json!({
            "anchor": anchor_value,
            "canonical": checked.canonical,
            "entries": summary.entries,
            "head_revision": summary.head_revision,
            "head_root": summary.head_root.as_str(),
            "head_sha256": summary.head_sha256.as_str(),
            "problem": anchor_result.as_ref().and_then(|r| r.as_ref().err()),
            "verified": anchor_result.as_ref().is_none_or(Result::is_ok),
        })))?;
    } else {
        let verdict = match &anchor_result {
            Some(Err(problem)) => format!("not verified: {problem}"),
            _ => "verified".to_string(),
        };
        let mut text = format!(
            "{verdict}\nchain: {} entries, head revision {}\nhead_root {}\nhead_sha256 {}\n",
            summary.entries, summary.head_revision, summary.head_root, summary.head_sha256
        );
        text.push_str(if checked.canonical {
            "canonical: yes\n"
        } else {
            "canonical: no (valid, but not the canonical text a writer produces)\n"
        });
        if let (Some((revision, _)), Some(Ok(()))) = (&anchor, &anchor_result) {
            text.push_str(&format!("anchor: revision {revision} matches\n"));
        }
        out(&text)?;
    }
    Ok(match anchor_result {
        Some(Err(_)) => Outcome::Different,
        _ => Outcome::Same,
    })
}

pub(crate) fn receipt(args: &[String]) -> CliResult {
    if wants_help(args) || args.first().is_some_and(|a| a == "help") {
        return help(RECEIPT_USAGE);
    }
    let spec = Spec {
        values: &["--base", "--candidate", "-o", "--policy"],
        repeated: &[],
        switches: &[],
    };
    let parsed = args::parse(args, &spec, RECEIPT_USAGE)?;
    let [panel] = parsed.exact::<1>(RECEIPT_USAGE)?;
    let policy = parsed.value("--policy").map(policy).transpose()?;
    let base_root = root_of(parsed.required("--base", RECEIPT_USAGE)?)?;
    let candidate_root = root_of(parsed.required("--candidate", RECEIPT_USAGE)?)?;
    let receipt = selvedge_ledger::build_receipt(panel, &base_root, &candidate_root)
        .map_err(|e| format!("{panel}: {e}"))?;
    let json = receipt.to_canonical_json().map_err(|e| e.to_string())?;
    match parsed.value("-o") {
        Some(target) => {
            write_output(target, &json)?;
            let digest = receipt.sha256().map_err(|e| e.to_string())?;
            note(&format!("receipt_sha256 {digest}"));
        }
        None => out(&json)?,
    }
    note(&receipt.summary_text());
    Ok(match policy {
        Some(policy) => {
            let verdict = policy.judge(&receipt);
            let label = if verdict.is_pass() { "pass" } else { "fail" };
            note(&format!("policy {policy}: {label}"));
            if verdict.is_pass() {
                Outcome::Same
            } else {
                Outcome::Different
            }
        }
        None => Outcome::Same,
    })
}
