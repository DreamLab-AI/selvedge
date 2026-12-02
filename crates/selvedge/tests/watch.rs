//! `selvedge watch verify`: exit codes, output and hostile input, on run
//! records written by the real controller and appender.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use std::collections::VecDeque;
use std::fs;
use std::path::Path;

use common::*;
use selvedge_watch::{
    Config, Controller, Digest, Effect, Event, Input, NotificationPolicy, OperationId, Policy,
    RunRecordFile, TokenKind, TriggerPolicy, Verdict,
};

/// Runs one controller to quiet, writing its entries to `path`. With
/// `fail_checkpoint` the checkpoint write fails, so the run ends in FAIL;
/// with `alarm` false the run only starts.
fn write_record(path: &Path, alarm: bool, fail_checkpoint: bool) {
    let record = RunRecordFile::new(path);
    let policy = Policy::new(
        TriggerPolicy::FirstAlarm,
        NotificationPolicy::RetriedAndRecorded { max_attempts: 2 },
        100,
    )
    .unwrap();
    let config = Config::new(policy, 1, Digest::of(b"manifest"), Digest::of(b"envelope"));
    let (mut controller, effects) =
        Controller::new(config, OperationId::new("start").unwrap(), 0).unwrap();
    let mut queue: VecDeque<Effect> = effects.into();
    let mut n = 0u64;
    let mut clock = 0u64;
    let mut send = |controller: &mut Controller, event: Event, queue: &mut VecDeque<Effect>| {
        n += 1;
        clock += 1;
        let input = Input::new(OperationId::new(&format!("op-{n}")).unwrap(), clock, event);
        queue.extend(controller.step(input).unwrap());
    };
    let mut raised = !alarm;
    loop {
        while let Some(effect) = queue.pop_front() {
            let reply = match effect {
                Effect::AppendRecord(entry) => {
                    record.append(&entry).unwrap();
                    Some(Event::RecordDurable {
                        sequence: entry.sequence,
                        entry_sha256: entry.sha256().unwrap(),
                    })
                }
                Effect::WriteCheckpoint { .. } if fail_checkpoint => Some(Event::CheckpointFailed),
                Effect::WriteCheckpoint { .. } => Some(Event::CheckpointWritten {
                    checkpoint_sha256: Digest::of(b"checkpoint"),
                    evidence_sha256: Digest::of(b"evidence"),
                }),
                Effect::StartAudit { .. } => Some(Event::AuditVerdict {
                    verdict: Verdict::Pass,
                }),
                Effect::Notify(notice) => Some(Event::NotificationDelivered {
                    notice: notice.notice,
                    attempt: notice.attempt,
                }),
                _ => None,
            };
            if let Some(event) = reply {
                send(&mut controller, event, &mut queue);
            }
        }
        if raised || !controller.ready() {
            break;
        }
        raised = true;
        send(&mut controller, Event::SequenceStart, &mut queue);
        send(
            &mut controller,
            Event::Token {
                position: 0,
                token: TokenKind::Prompt,
                alarm: true,
            },
            &mut queue,
        );
    }
}

fn verify<'a>(path: &'a Path, extra: &[&'a str]) -> std::process::Output {
    let mut args = vec!["watch", "verify", path.to_str().unwrap()];
    args.extend_from_slice(extra);
    cli(args)
}

#[test]
fn a_resumed_incident_verifies_and_is_resumable() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.watch");
    write_record(&path, true, false);
    let out = verify(&path, &[]);
    expect_status(&out, 0, "verify");
    let text = lossy(&out.stdout);
    assert!(text.starts_with("verified\n"), "{text}");
    assert!(text.contains("1 incidents, 1 resumes, 1 notices"), "{text}");
    assert!(
        text.contains("final state: run\nresumable: yes\n"),
        "{text}"
    );
    let out = verify(&path, &["--require-resumable", "--json"]);
    expect_status(&out, 0, "verify --json");
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["verified"], true);
    assert_eq!(value["resumable"], true);
    assert_eq!(value["final_state"], "run");
    assert_eq!(value["incidents"], 1);
    assert_eq!(value["policy_sha256"].as_str().unwrap().len(), 64);
}

#[test]
fn a_record_that_ends_in_fail_verifies_and_is_not_resumable() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.watch");
    write_record(&path, true, true);
    let out = verify(&path, &[]);
    expect_status(&out, 0, "verify");
    let text = lossy(&out.stdout);
    assert!(
        text.contains("final state: fail\nresumable: no\n"),
        "{text}"
    );
    // With --require-resumable the same record exits 1.
    let out = verify(&path, &["--require-resumable"]);
    expect_status(&out, 1, "verify --require-resumable");
    assert!(lossy(&out.stdout).starts_with("verified\n"));
}

#[test]
fn a_record_that_only_started_is_resumable() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.watch");
    write_record(&path, false, false);
    let out = verify(&path, &["--require-resumable"]);
    expect_status(&out, 0, "verify");
    assert!(lossy(&out.stdout).contains("1 entries"));
}

#[test]
fn a_broken_record_exits_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.watch");
    write_record(&path, true, false);
    let good = fs::read_to_string(&path).unwrap();
    // A torn final entry.
    let torn = dir.path().join("torn.watch");
    fs::write(&torn, &good[..good.len() - 30]).unwrap();
    let out = verify(&torn, &[]);
    expect_status(&out, 1, "torn");
    assert!(lossy(&out.stdout).starts_with("not verified: "));
    assert!(lossy(&out.stdout).contains("torn write"));
    // A changed value inside an entry changes its digest, which the next entry records.
    let altered = dir.path().join("altered.watch");
    fs::write(
        &altered,
        good.replacen("\"operation\": \"op-", "\"operation\": \"xp-", 1),
    )
    .unwrap();
    let out = verify(&altered, &["--json"]);
    expect_status(&out, 1, "altered");
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["verified"], false);
    assert!(value["problem"]
        .as_str()
        .unwrap()
        .contains("run record broken"));
    // Not a record at all.
    let junk = dir.path().join("junk.watch");
    fs::write(&junk, "hello\n").unwrap();
    expect_status(&verify(&junk, &[]), 1, "junk");
}

#[test]
fn a_missing_file_and_bad_arguments_exit_two() {
    let dir = tempfile::tempdir().unwrap();
    expect_status(&verify(&dir.path().join("absent"), &[]), 2, "missing");
    expect_status(&cli(["watch", "verify"]), 2, "no path");
    expect_status(&cli(["watch", "verify", "a", "b"]), 2, "two paths");
    expect_status(
        &cli(["watch", "verify", "a", "--bogus"]),
        2,
        "unknown option",
    );
    expect_status(&cli(["watch", "frobnicate"]), 2, "unknown command");
    expect_status(&cli(["watch"]), 2, "no command");
    let out = cli(["watch", "--help"]);
    expect_status(&out, 0, "help");
    assert!(lossy(&out.stdout).contains("selvedge watch verify"));
    assert!(lossy(&cli(["--help"]).stdout).contains("\nWatch\n"));
}
