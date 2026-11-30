//! `selvedge ledger` and `selvedge receipt`: the review workflow, exit
//! codes and hostile input.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use common::*;

const BASE_ROOT: &str = "e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858";
const CANDIDATE_ROOT: &str = "3480ff9de272f522823d59e6196c0d1dbcf4a3b223109cb210d9eb2a2a207b8b";
const PATCH_SHA256: &str = "7c1c22fcbfba746f0f6a221a37ff065a1e0e569e406fd9ea4f4f5844f63f064c";

/// A base, its patched candidate and a scratch directory.
struct Fixture {
    _dir: tempfile::TempDir,
    out: PathBuf,
    base: PathBuf,
    candidate: PathBuf,
    patch: PathBuf,
    ledger: PathBuf,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    let out = dir.path().join("out");
    fs::create_dir(&model).unwrap();
    fs::create_dir(&out).unwrap();
    let base = model.join("m.gguf");
    fs::copy(testdata().join("gguf-minimal.gguf"), &base).unwrap();
    let patch = testdata().join("gguf-minimal.f32-element.patch.json");
    let candidate = out.join("c.gguf");
    let applied = cli([
        Path::new("patch"),
        Path::new("apply"),
        &base,
        &patch,
        Path::new("-o"),
        &candidate,
    ]);
    expect_status(&applied, 0, "apply");
    let ledger = out.join("m.ledger.json");
    Fixture {
        _dir: dir,
        out,
        base,
        candidate,
        patch,
        ledger,
    }
}

/// Builds an argument list from strings and paths.
macro_rules! args {
    ($($a:expr),* $(,)?) => {{
        let v: Vec<OsString> = vec![$(OsString::from($a)),*];
        v
    }};
}

fn write_panel(path: &Path, cases: &[(&str, bool, bool)]) {
    let cases: Vec<serde_json::Value> = cases
        .iter()
        .map(|(id, base, candidate)| {
            serde_json::json!({"id": id, "base": base, "candidate": candidate})
        })
        .collect();
    let panel = serde_json::json!({"schema": "selvedge.panel/1", "cases": cases});
    fs::write(path, serde_json::to_string(&panel).unwrap()).unwrap();
}

/// The `entry_sha256` line of a command's output.
fn entry_digest(stdout: &[u8]) -> String {
    lossy(stdout)
        .lines()
        .find_map(|l| l.strip_prefix("entry_sha256 "))
        .expect("an entry_sha256 line")
        .to_string()
}

#[test]
fn init_promote_replay_refuse_rollback_verify() {
    let f = fixture();
    let ledger = f.ledger.as_os_str();

    // init, and an identical init is a replay
    let init = cli(args![
        "ledger",
        "init",
        ledger,
        "--file",
        &f.base,
        "--op",
        "init",
        "--reviewer",
        "A. Reviewer"
    ]);
    expect_status(&init, 0, "init");
    assert!(lossy(&init.stdout).starts_with("appended: revision 0\n"));
    assert!(lossy(&init.stdout).contains(&format!("root         {BASE_ROOT}")));
    let again = cli(args![
        "ledger",
        "init",
        ledger,
        "--file",
        &f.base,
        "--op",
        "init",
        "--reviewer",
        "A. Reviewer"
    ]);
    expect_status(&again, 0, "init replay");
    assert!(lossy(&again.stdout).starts_with("replayed: "));
    let other_init = cli(args![
        "ledger",
        "init",
        ledger,
        "--file",
        &f.candidate,
        "--op",
        "init-2",
        "--reviewer",
        "A. Reviewer"
    ]);
    expect_status(&other_init, 2, "init over an existing ledger");

    // A receipt for the promote, passing no-regression.
    let panel = f.out.join("panel.json");
    write_panel(&panel, &[("q1", true, true), ("q2", false, true)]);
    let receipt = f.out.join("receipt.json");
    let made = cli(args![
        "receipt",
        &panel,
        "--base",
        &f.base,
        "--candidate",
        &f.candidate,
        "-o",
        &receipt,
        "--policy",
        "no-regression"
    ]);
    expect_status(&made, 0, "receipt");
    let stderr = lossy(&made.stderr);
    assert!(stderr.contains("cases 2: both_correct 1, fixed 1, regressed 0, both_wrong 0"));
    assert!(stderr.contains("policy regressed <= 0, fixed >= 0: pass"));
    let value: serde_json::Value = serde_json::from_slice(&fs::read(&receipt).unwrap()).unwrap();
    assert_eq!(value["candidate_root"], CANDIDATE_ROOT);
    // Under `exact` the same receipt fails (one case was fixed): exit 1,
    // and with -o the receipt is still written.
    let exact_file = f.out.join("exact.receipt.json");
    let exact_written = cli(args![
        "receipt",
        &panel,
        "--base",
        &f.base,
        "--candidate",
        &f.candidate,
        "-o",
        &exact_file,
        "--policy",
        "exact"
    ]);
    expect_status(&exact_written, 1, "receipt -o under exact");
    assert_eq!(fs::read(&exact_file).unwrap(), fs::read(&receipt).unwrap());

    let exact = cli(args![
        "receipt",
        &panel,
        "--base",
        &f.base,
        "--candidate",
        &f.candidate,
        "--policy",
        "exact"
    ]);
    expect_status(&exact, 1, "receipt under exact");
    assert!(lossy(&exact.stderr).contains(": fail"));
    let stdout_receipt: serde_json::Value = serde_json::from_slice(&exact.stdout).unwrap();
    assert_eq!(stdout_receipt, value, "stdout holds the same receipt");

    let evidence = f.out.join("eval.log");
    fs::write(&evidence, b"q1 ok\nq2 ok\n").unwrap();
    let mut evidence_arg = OsString::from("eval-log=");
    evidence_arg.push(&evidence);
    evidence_arg.push(":scored by hand: two cases");
    let promote_args = |command: &str, op: &str, expect: &str| {
        args![
            "ledger",
            command,
            ledger,
            "--expect",
            expect,
            "--base",
            &f.base,
            "--candidate",
            &f.candidate,
            "--approved",
            CANDIDATE_ROOT,
            "--op",
            op,
            "--reviewer",
            "A. Reviewer",
            "--patch",
            &f.patch,
            "--evidence",
            &evidence_arg,
            "--receipt",
            &receipt,
            "--policy",
            "no-regression",
            "--require-pass"
        ]
    };

    // check-promote writes nothing.
    let before = fs::read(&f.ledger).unwrap();
    let check = cli(promote_args("check-promote", "edit-1", "0"));
    expect_status(&check, 0, "check-promote");
    assert!(lossy(&check.stdout).starts_with("check passed: would append revision 1\n"));
    assert_eq!(fs::read(&f.ledger).unwrap(), before);

    // promote, with the patch digest, evidence and a required receipt
    let promote = cli(promote_args("promote", "edit-1", "0"));
    expect_status(&promote, 0, "promote");
    let text = lossy(&promote.stdout);
    assert!(text.starts_with("appended: revision 1\n"), "{text}");
    assert!(
        text.contains(&format!("patch        {PATCH_SHA256}")),
        "{text}"
    );
    assert!(text.contains("evidence     eval-log "), "{text}");
    assert!(text.contains("  scored by hand: two cases"), "{text}");
    assert!(text.contains(": pass (required)"), "{text}");
    let promoted_digest = entry_digest(&promote.stdout);

    // Replaying the same operation changes nothing.
    let after_promote = fs::read(&f.ledger).unwrap();
    let replay = cli(promote_args("promote", "edit-1", "0"));
    expect_status(&replay, 0, "replay");
    assert!(lossy(&replay.stdout).starts_with("replayed: revision 1"));
    assert_eq!(entry_digest(&replay.stdout), promoted_digest);
    assert_eq!(fs::read(&f.ledger).unwrap(), after_promote);

    // A stale --expect is a library error: exit 2, nothing written.
    let stale = cli(promote_args("promote", "edit-2", "0"));
    expect_status(&stale, 2, "stale --expect");
    assert!(lossy(&stale.stderr).contains("stale: the change expects revision 0"));
    let stale_check = cli(promote_args("check-promote", "edit-2", "0"));
    expect_status(&stale_check, 2, "stale --expect, checked");
    assert_eq!(fs::read(&f.ledger).unwrap(), after_promote);

    // A wrong --approved is refused: back from the candidate to the base,
    // approving some other root.
    let wrong_approved = cli(args![
        "ledger",
        "promote",
        ledger,
        "--expect",
        "1",
        "--base",
        &f.candidate,
        "--candidate",
        &f.base,
        "--approved",
        CANDIDATE_ROOT,
        "--op",
        "edit-2",
        "--reviewer",
        "A. Reviewer"
    ]);
    expect_status(&wrong_approved, 2, "wrong --approved");
    assert!(lossy(&wrong_approved.stderr).contains("approved root"));
    assert_eq!(fs::read(&f.ledger).unwrap(), after_promote);

    // A receipt that fails its policy under --require-pass: exit 1.
    let regressed_panel = f.out.join("regressed.json");
    write_panel(&regressed_panel, &[("q1", true, false)]);
    let regressed = f.out.join("regressed.receipt.json");
    expect_status(
        &cli(args![
            "receipt",
            &regressed_panel,
            "--base",
            &f.candidate,
            "--candidate",
            &f.base,
            "-o",
            &regressed
        ]),
        0,
        "receipt without a policy",
    );
    let failing = cli(args![
        "ledger",
        "promote",
        ledger,
        "--expect",
        "1",
        "--base",
        &f.candidate,
        "--candidate",
        &f.base,
        "--approved",
        BASE_ROOT,
        "--op",
        "edit-2",
        "--reviewer",
        "A. Reviewer",
        "--receipt",
        &regressed,
        "--policy",
        "no-regression",
        "--require-pass"
    ]);
    expect_status(&failing, 1, "a failing receipt under --require-pass");
    assert!(lossy(&failing.stdout).starts_with("refused: the receipt fails its policy"));
    assert_eq!(fs::read(&f.ledger).unwrap(), after_promote);

    // A patch whose roots are not those of --base and --candidate.
    let inverse = f.out.join("inverse.json");
    expect_status(
        &cli(args!["patch", "invert", &f.patch, "-o", &inverse]),
        0,
        "invert",
    );
    let wrong_patch = cli(args![
        "ledger",
        "check-promote",
        ledger,
        "--expect",
        "0",
        "--base",
        &f.base,
        "--candidate",
        &f.candidate,
        "--approved",
        CANDIDATE_ROOT,
        "--op",
        "edit-3",
        "--reviewer",
        "A. Reviewer",
        "--patch",
        &inverse
    ]);
    expect_status(&wrong_patch, 2, "a patch for other roots");
    assert!(lossy(&wrong_patch.stderr).contains("base_root"));

    // rollback, checked first
    let check_rollback = cli(args![
        "ledger",
        "check-rollback",
        ledger,
        "--expect",
        "1",
        "--to",
        "0",
        "--op",
        "undo-1",
        "--reviewer",
        "A. Reviewer"
    ]);
    expect_status(&check_rollback, 0, "check-rollback");
    assert_eq!(fs::read(&f.ledger).unwrap(), after_promote);
    let rollback = cli(args![
        "ledger",
        "rollback",
        ledger,
        "--expect",
        "1",
        "--to",
        "0",
        "--op",
        "undo-1",
        "--reviewer",
        "A. Reviewer"
    ]);
    expect_status(&rollback, 0, "rollback");
    assert!(lossy(&rollback.stdout).starts_with("appended: revision 2\n"));
    let head = entry_digest(&rollback.stdout);
    let no_change = cli(args![
        "ledger",
        "rollback",
        ledger,
        "--expect",
        "2",
        "--to",
        "0",
        "--op",
        "undo-2",
        "--reviewer",
        "A. Reviewer"
    ]);
    expect_status(&no_change, 2, "rollback that moves nothing");

    // verify, with and without anchors
    let verify = cli(args!["ledger", "verify", ledger]);
    expect_status(&verify, 0, "verify");
    let text = lossy(&verify.stdout);
    assert!(
        text.starts_with("verified\nchain: 3 entries, head revision 2\n"),
        "{text}"
    );
    assert!(text.contains(&format!("head_sha256 {head}")), "{text}");
    assert!(text.contains("canonical: yes"), "{text}");
    let anchored = cli(args![
        "ledger",
        "verify",
        ledger,
        "--anchor",
        format!("1:{promoted_digest}")
    ]);
    expect_status(&anchored, 0, "verify with the right anchor");
    let wrong_anchor = cli(args![
        "ledger",
        "verify",
        ledger,
        "--anchor",
        format!("1:{head}")
    ]);
    expect_status(&wrong_anchor, 1, "verify with a wrong anchor");
    assert!(lossy(&wrong_anchor.stdout).starts_with("not verified: revision 1 has digest"));
    let past_head = cli(args![
        "ledger",
        "verify",
        ledger,
        "--anchor",
        format!("9:{head}"),
        "--json"
    ]);
    expect_status(&past_head, 1, "verify with an anchor past the head");
    let value: serde_json::Value = serde_json::from_slice(&past_head.stdout).unwrap();
    assert_eq!(value["verified"], false);
    assert_eq!(value["anchor"]["matches"], false);
    assert_eq!(value["head_sha256"], head.as_str());

    // show
    let history = cli(args!["ledger", "show", ledger, "--history"]);
    expect_status(&history, 0, "show --history");
    assert_eq!(lossy(&history.stdout).lines().count(), 3);
    let is_head = cli(args!["ledger", "show", ledger, "--file", &f.base]);
    expect_status(&is_head, 0, "show --file of the head");
    assert!(lossy(&is_head.stdout).contains("head after revision(s) 0, 2"));
    let not_head = cli(args!["ledger", "show", ledger, "--file", &f.candidate]);
    expect_status(&not_head, 1, "show --file of an earlier head");
    let never = cli(args![
        "ledger",
        "show",
        ledger,
        "--root",
        PATCH_SHA256,
        "--json"
    ]);
    expect_status(&never, 1, "show --root never head");
    let value: serde_json::Value = serde_json::from_slice(&never.stdout).unwrap();
    assert_eq!(value["root"]["revisions"], serde_json::json!([]));
    assert_eq!(value["head"]["entry_sha256"], head.as_str());
    let one = cli(args!["ledger", "show", ledger, "--revision", "1", "--json"]);
    expect_status(&one, 0, "show --revision --json");
    let value: serde_json::Value = serde_json::from_slice(&one.stdout).unwrap();
    assert_eq!(
        value["entries"][0]["entry_sha256"],
        promoted_digest.as_str()
    );
    assert_eq!(
        value["entries"][0]["entry"]["action"]["patch_sha256"],
        PATCH_SHA256
    );
    let missing = cli(args!["ledger", "show", ledger, "--revision", "7"]);
    expect_status(&missing, 2, "show a revision past the head");
    for conflicting in [
        args!["ledger", "show", ledger, "--revision", "1", "--history"],
        args!["ledger", "show", ledger, "--root", BASE_ROOT, "--file", &f.base],
    ] {
        expect_status(&cli(conflicting), 2, "conflicting options");
    }
}

#[test]
fn tampering_is_exit_one_and_malformed_documents_exit_two() {
    let f = fixture();
    let ledger = f.ledger.as_os_str();
    expect_status(
        &cli(args![
            "ledger",
            "init",
            ledger,
            "--file",
            &f.base,
            "--op",
            "init",
            "--reviewer",
            "A. Reviewer"
        ]),
        0,
        "init",
    );
    expect_status(
        &cli(args![
            "ledger",
            "promote",
            ledger,
            "--expect",
            "0",
            "--base",
            &f.base,
            "--candidate",
            &f.candidate,
            "--approved",
            CANDIDATE_ROOT,
            "--op",
            "edit-1",
            "--reviewer",
            "A. Reviewer"
        ]),
        0,
        "promote",
    );
    let original = fs::read_to_string(&f.ledger).unwrap();
    let anchor = {
        let shown = cli(args!["ledger", "show", ledger]);
        entry_digest(&shown.stdout)
    };

    // A well-formed rewrite of revision 0's reviewer breaks the link from
    // revision 1: a broken chain is exit 1.
    let first = original.find("A. Reviewer").unwrap();
    let mut tampered = original.clone();
    tampered.replace_range(first..first + "A. Reviewer".len(), "B. Reviewer");
    fs::write(&f.ledger, &tampered).unwrap();
    let broken = cli(args!["ledger", "verify", ledger]);
    expect_status(&broken, 1, "verify a rewritten ledger");
    assert!(lossy(&broken.stdout).starts_with("not verified: ledger chain broken"));
    let broken_json = cli(args!["ledger", "verify", ledger, "--json"]);
    expect_status(&broken_json, 1, "verify --json a rewritten ledger");
    let value: serde_json::Value = serde_json::from_slice(&broken_json.stdout).unwrap();
    assert_eq!(value["verified"], false);
    // Writing to it is refused.
    expect_status(
        &cli(args![
            "ledger",
            "rollback",
            ledger,
            "--expect",
            "1",
            "--to",
            "0",
            "--op",
            "undo",
            "--reviewer",
            "A. Reviewer"
        ]),
        2,
        "rollback on a broken ledger",
    );

    // Converting the line endings, as a version-control checkout may,
    // changes no entry: the ledger still verifies, as not canonical.
    fs::write(&f.ledger, original.replace('\n', "\r\n")).unwrap();
    let crlf = cli(args![
        "ledger",
        "verify",
        ledger,
        "--anchor",
        format!("1:{anchor}")
    ]);
    expect_status(&crlf, 0, "verify a CRLF ledger");
    assert!(lossy(&crlf.stdout).contains("canonical: no"));

    // Truncated JSON is a malformed document: exit 2.
    fs::write(&f.ledger, &original[..original.len() / 2]).unwrap();
    for args in [
        args!["ledger", "verify", ledger],
        args!["ledger", "show", ledger],
    ] {
        let output = cli(&args);
        expect_status(&output, 2, "a truncated ledger");
        output_safe(&output, "truncated ledger");
    }
}

#[test]
fn hostile_text_never_reaches_the_terminal_raw() {
    let f = fixture();
    let ledger = f.ledger.as_os_str();
    // Controls and invisible format characters in ids and names are refused.
    for (flag, value) in [
        ("--op", "op\u{1b}[2J"),
        ("--op", "\u{202e}evil"),
        ("--reviewer", "A.\u{9b}31m Reviewer"),
        ("--reviewer", "x\u{1b}]0;title\u{7}"),
        ("--reviewer", "   "),
    ] {
        let (op, reviewer) = if flag == "--op" {
            (value, "A. Reviewer")
        } else {
            ("init", value)
        };
        let output = cli(args![
            "ledger",
            "init",
            ledger,
            "--file",
            &f.base,
            "--op",
            op,
            "--reviewer",
            reviewer
        ]);
        expect_status(&output, 2, &format!("{flag} {value:?}"));
        output_safe(&output, &format!("{flag} {value:?}"));
        assert!(!f.ledger.exists());
    }
    expect_status(
        &cli(args![
            "ledger",
            "init",
            ledger,
            "--file",
            &f.base,
            "--op",
            "init",
            "--reviewer",
            "A. Reviewer"
        ]),
        0,
        "init",
    );
    // Evidence kinds and notes follow the same rules.
    let evidence = f.out.join("e.txt");
    fs::write(&evidence, b"x").unwrap();
    for bad in ["Bad-Kind=", "kind\u{1b}=", "kind="] {
        let mut arg = OsString::from(bad);
        arg.push(&evidence);
        if bad == "kind=" {
            arg.push(":note \u{1b}[31m");
        }
        let output = cli(args![
            "ledger",
            "check-promote",
            ledger,
            "--expect",
            "0",
            "--base",
            &f.base,
            "--candidate",
            &f.candidate,
            "--approved",
            CANDIDATE_ROOT,
            "--op",
            "e",
            "--reviewer",
            "r",
            "--evidence",
            &arg
        ]);
        expect_status(&output, 2, &format!("evidence {bad:?}"));
        output_safe(&output, bad);
    }

    // Documents carrying escapes: an unknown member, a reviewer decoded
    // from a JSON escape, a panel case id.
    let documents = [
        (
            "unknown-member.ledger.json",
            r#"{"schema": "selvedge.ledger/1", "entries": [], "\u001b]0;x\u0007\u202e": 1}"#,
        ),
        (
            "escaped-reviewer.ledger.json",
            r#"{"schema": "selvedge.ledger/1", "entries": [{"revision": 0, "previous_sha256": null, "operation": "init", "reviewer": "x\u001b[2J\u202e", "action": {"kind": "init", "root": "e4ca9c3ade23fdbcae5818af33ce9a83dde44e9f9e2ecd8d764a334ba013e858"}}]}"#,
        ),
        ("not-json.ledger.json", "\u{1b}[31m{"),
    ];
    for (name, text) in documents {
        let path = f.out.join(name);
        fs::write(&path, text).unwrap();
        for args in [
            args!["ledger", "show", &path],
            args!["ledger", "verify", &path],
            args!["ledger", "verify", &path, "--json"],
        ] {
            let output = cli(&args);
            expect_status(&output, 2, name);
            output_safe(&output, name);
        }
    }
    for (name, text) in [
        (
            "escaped-id.panel.json",
            r#"{"schema": "selvedge.panel/1", "cases": [{"id": "q\u001b[2J", "base": true, "candidate": true}]}"#,
        ),
        (
            "unknown.panel.json",
            r#"{"schema": "selvedge.panel/1", "cases": [], "\u009b31m": 1}"#,
        ),
        (
            "truncated.panel.json",
            r#"{"schema": "selvedge.panel/1", "cases": ["#,
        ),
    ] {
        let path = f.out.join(name);
        fs::write(&path, text).unwrap();
        let output = cli(args![
            "receipt",
            &path,
            "--base",
            &f.base,
            "--candidate",
            &f.candidate
        ]);
        expect_status(&output, 2, name);
        output_safe(&output, name);
    }
    // A malformed receipt attached to a promote.
    let receipt = f.out.join("bad.receipt.json");
    fs::write(
        &receipt,
        r#"{"schema": "selvedge.receipt/1", "\u001b[2J": 0}"#,
    )
    .unwrap();
    let output = cli(args![
        "ledger",
        "promote",
        ledger,
        "--expect",
        "0",
        "--base",
        &f.base,
        "--candidate",
        &f.candidate,
        "--approved",
        CANDIDATE_ROOT,
        "--op",
        "e",
        "--reviewer",
        "r",
        "--receipt",
        &receipt,
        "--policy",
        "no-regression"
    ]);
    expect_status(&output, 2, "a malformed receipt");
    output_safe(&output, "malformed receipt");
    // Usage errors.
    for args in [
        args!["ledger"],
        args!["ledger", "frobnicate"],
        args!["ledger", "init", ledger],
        args![
            "ledger",
            "promote",
            ledger,
            "--expect",
            "x",
            "--base",
            &f.base,
            "--candidate",
            &f.candidate,
            "--approved",
            CANDIDATE_ROOT,
            "--op",
            "e",
            "--reviewer",
            "r"
        ],
        args![
            "ledger",
            "promote",
            ledger,
            "--expect",
            "0",
            "--base",
            &f.base,
            "--candidate",
            &f.candidate,
            "--approved",
            "not-a-digest",
            "--op",
            "e",
            "--reviewer",
            "r"
        ],
        args![
            "ledger",
            "promote",
            ledger,
            "--expect",
            "0",
            "--base",
            &f.base,
            "--candidate",
            &f.candidate,
            "--approved",
            CANDIDATE_ROOT,
            "--op",
            "e",
            "--reviewer",
            "r",
            "--policy",
            "exact"
        ],
        args![
            "ledger",
            "promote",
            ledger,
            "--expect",
            "0",
            "--base",
            &f.base,
            "--candidate",
            &f.candidate,
            "--approved",
            CANDIDATE_ROOT,
            "--op",
            "e",
            "--reviewer",
            "r",
            "--require-pass"
        ],
        args!["ledger", "verify", ledger, "--anchor", "1"],
        args!["receipt", "--policy", "3,2,1", "p.json"],
        args!["receipt"],
    ] {
        let output = cli(&args);
        expect_status(&output, 2, &format!("{args:?}"));
        output_safe(&output, "usage");
        assert!(lossy(&output.stderr).starts_with("selvedge: "));
    }
    let help = cli(["ledger", "--help"]);
    expect_status(&help, 0, "ledger --help");
    assert!(lossy(&help.stdout).contains("never\ntaken from the candidate file"));
}

#[test]
fn evidence_file_names_keep_a_drive_prefix_and_notes_keep_colons() {
    let f = fixture();
    let ledger = f.ledger.as_os_str();
    expect_status(
        &cli(args![
            "ledger",
            "init",
            ledger,
            "--file",
            &f.base,
            "--op",
            "init",
            "--reviewer",
            "r"
        ]),
        0,
        "init",
    );
    let evidence = f.out.join("log.txt");
    fs::write(&evidence, b"abc").unwrap();
    let mut arg = OsString::from("eval-log=");
    arg.push(&evidence);
    arg.push(":a: b");
    let output = cli(args![
        "ledger",
        "check-promote",
        ledger,
        "--expect",
        "0",
        "--base",
        &f.base,
        "--candidate",
        &f.candidate,
        "--approved",
        CANDIDATE_ROOT,
        "--op",
        "e",
        "--reviewer",
        "r",
        "--evidence",
        &arg
    ]);
    expect_status(&output, 0, "evidence with a note");
    // SHA-256 of "abc".
    assert!(lossy(&output.stdout).contains(
        "evidence     eval-log ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  a: b"
    ));
    let missing = cli(args![
        "ledger",
        "check-promote",
        ledger,
        "--expect",
        "0",
        "--base",
        &f.base,
        "--candidate",
        &f.candidate,
        "--approved",
        CANDIDATE_ROOT,
        "--op",
        "e",
        "--reviewer",
        "r",
        "--evidence",
        "eval-log=C:/no/such/file:note"
    ]);
    expect_status(&missing, 2, "evidence file missing");
    assert!(lossy(&missing.stderr).contains("C:/no/such/file:"));
}

#[test]
fn accepted_but_unusual_text_is_escaped_when_shown() {
    let f = fixture();
    let ledger = f.ledger.as_os_str();
    // Private-use and unassigned code points pass the text rules (they are
    // not on the fixed list) and must be escaped on display.
    let reviewer = "A\u{e000}\u{378}";
    expect_status(
        &cli(args![
            "ledger",
            "init",
            ledger,
            "--file",
            &f.base,
            "--op",
            "op\u{e000}",
            "--reviewer",
            reviewer
        ]),
        0,
        "init",
    );
    expect_status(
        &cli(args![
            "ledger",
            "promote",
            ledger,
            "--expect",
            "0",
            "--base",
            &f.base,
            "--candidate",
            &f.candidate,
            "--approved",
            CANDIDATE_ROOT,
            "--op",
            "edit\u{378}",
            "--reviewer",
            reviewer
        ]),
        0,
        "promote",
    );
    for args in [
        args!["ledger", "show", ledger],
        args!["ledger", "show", ledger, "--history"],
        args!["ledger", "show", ledger, "--json"],
        args!["ledger", "verify", ledger],
    ] {
        let output = cli(&args);
        expect_status(&output, 0, &format!("{args:?}"));
        output_safe(&output, &format!("{args:?}"));
        let stdout = lossy(&output.stdout);
        let escaped = if args.iter().any(|a| a == "--json") {
            "A\\ue000\\u0378"
        } else if args.iter().any(|a| a == "verify") {
            ""
        } else {
            "A\\u{e000}\\u{378}"
        };
        assert!(stdout.contains(escaped), "{args:?}: {stdout}");
    }
}
