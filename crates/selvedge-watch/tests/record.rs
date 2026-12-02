//! The run record: the file-backed appender, and one negative fixture for
//! each rule of the verifier.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use std::fs;

use common::*;
use selvedge_watch::{
    verify_text, Digest, Entry, Error, NotificationPolicy, NotificationStatus, OperationId,
    RunRecordFile, State, Status, Trigger, TriggerPolicy, Verdict, Verifier,
};

/// A complete incident that resumes, from a world with the given policy.
fn incident(notification: NotificationPolicy) -> Vec<Entry> {
    let mut w = World::running(policy(TriggerPolicy::FirstAlarm, notification));
    w.alarm_on_first_prompt_token();
    w.settle_ok();
    assert_eq!(w.resume_effects(), 1);
    w.durable
}

/// A run that ends in FAIL.
fn failed_run() -> Vec<Entry> {
    let mut w = World::running(policy(
        TriggerPolicy::FirstAlarm,
        NotificationPolicy::RetriedAndRecorded { max_attempts: 2 },
    ));
    w.alarm_on_first_prompt_token();
    w.settle_holding(|p| matches!(p, Pending::Checkpoint));
    w.send(selvedge_watch::Event::CheckpointFailed).unwrap();
    w.pending.retain(|p| matches!(p, Pending::Append(_)));
    w.settle_ok();
    w.durable
}

/// Numbers and chains the entries afresh.
fn rechain(entries: &mut [Entry]) {
    let mut previous: Option<Digest> = None;
    for (i, entry) in entries.iter_mut().enumerate() {
        entry.sequence = i as u64;
        entry.previous_sha256 = previous.clone();
        previous = Some(entry.sha256().unwrap());
    }
}

fn text(entries: &[Entry]) -> String {
    entries
        .iter()
        .map(|e| e.to_canonical_json().unwrap())
        .collect()
}

fn refused(entries: &mut [Entry], tamper: impl FnOnce(&mut Vec<Entry>)) -> String {
    let mut copy = entries.to_vec();
    tamper(&mut copy);
    rechain(&mut copy);
    match verify_text(&text(&copy)) {
        Err(Error::Chain { problem, .. }) => problem,
        other => panic!("expected a chain error, got {other:?}"),
    }
}

#[test]
fn a_whole_incident_verifies_under_both_policies() {
    for notification in [
        NotificationPolicy::Precondition,
        NotificationPolicy::RetriedAndRecorded { max_attempts: 3 },
    ] {
        let entries = incident(notification);
        let summary = verify_text(&text(&entries)).unwrap();
        assert_eq!(summary.entries as usize, entries.len());
        assert_eq!(
            (summary.incidents, summary.resumes, summary.notices),
            (1, 1, 1)
        );
        assert!(summary.resume_permitted);
        assert_eq!(
            summary.head_sha256,
            Some(entries.last().unwrap().sha256().unwrap())
        );
        let states: Vec<_> = entries.iter().map(|e| (e.from, e.to)).collect();
        assert_eq!(
            &states[..6],
            &[
                (State::Run, State::Run),
                (State::Run, State::Stopped),
                (State::Stopped, State::Checkpointed),
                (State::Checkpointed, State::Auditing),
                (State::Auditing, State::Pass),
                (State::Pass, State::Run),
            ]
        );
    }
}

#[test]
fn an_empty_record_is_valid_and_not_resumable() {
    let summary = verify_text("").unwrap();
    assert_eq!(summary.entries, 0);
    assert!(!summary.resume_permitted);
}

#[test]
fn a_record_that_ends_mid_incident_is_not_resumable() {
    let entries = incident(NotificationPolicy::Precondition);
    for keep in 1..5 {
        let summary = verify_text(&text(&entries[..keep])).unwrap();
        assert_eq!(summary.resume_permitted, keep == 1, "{keep} entries");
    }
    let failed = failed_run();
    let summary = verify_text(&text(&failed)).unwrap();
    assert_eq!(summary.final_state, State::Fail);
    assert!(!summary.resume_permitted);
}

#[test]
fn each_rule_has_a_refusing_fixture() {
    let good = incident(NotificationPolicy::Precondition);
    let mut good = good;
    let retried = incident(NotificationPolicy::RetriedAndRecorded { max_attempts: 2 });
    let mut retried = retried;
    let mut failed = failed_run();

    // Schema.
    assert!(refused(&mut good, |e| e[2].schema = "selvedge.watch-run/2".into()).contains("schema"));
    // Sequence and chain (the digests are broken after rechaining).
    let mut copy = good.clone();
    rechain(&mut copy);
    copy[3].previous_sha256 = Some(Digest::of(b"elsewhere"));
    assert!(matches!(
        verify_text(&text(&copy)),
        Err(Error::Chain { sequence: 3, .. })
    ));
    let mut copy = good.clone();
    rechain(&mut copy);
    copy[2].sequence = 5;
    assert!(matches!(
        verify_text(&text(&copy)),
        Err(Error::Chain { sequence: 5, .. })
    ));
    // A deleted entry: the next one no longer starts where the last ended.
    assert!(refused(&mut good, |e| {
        e.remove(4);
    })
    .contains("state"));
    // A reused operation id.
    let first = good[0].operation.clone();
    assert!(refused(&mut good, |e| e[3].operation = first).contains("operation id"));
    // Time running backwards.
    assert!(refused(&mut good, |e| {
        e[1].at = 50;
        e[2].at = 10;
    })
    .contains("time"));
    // The served identity changing mid-record.
    assert!(refused(&mut good, |e| e[3].ledger_revision = 9).contains("served"));
    assert!(refused(&mut good, |e| e[3].envelope_sha256 = Digest::of(b"other")).contains("served"));
    // A transition outside the table.
    assert!(refused(&mut good, |e| e[1].to = State::Pass).contains("table"));
    assert!(refused(&mut good, |e| {
        e[2].from = State::Stopped;
        e[2].to = State::Run;
    })
    .contains("table"));
    // A resume that does not follow a PASS entry.
    assert!(refused(&mut good, |e| {
        e.remove(4);
    })
    .contains("state"));
    // A resume whose verdict is not a pass.
    assert!(refused(&mut good, |e| e[5].verdict = None).contains("verdict"));
    assert!(refused(&mut good, |e| e[4].verdict = Some(Verdict::Fail)).contains("verdict"));
    // A resume under the precondition policy without a delivered notice.
    assert!(refused(&mut good, |e| e[5].notification =
        Some(NotificationStatus::Pending))
    .contains("notification"));
    assert!(refused(&mut good, |e| e[5].notification = None).contains("notification"));
    // A resume that names another checkpoint or evidence bundle.
    assert!(refused(&mut good, |e| e[5].checkpoint_sha256 =
        Some(Digest::of(b"x")))
    .contains("incident"));
    assert!(refused(&mut good, |e| e[4].evidence_sha256 = None).contains("incident"));
    // Nothing follows FAIL except notification attempts.
    let after_fail = failed.last().unwrap().clone();
    assert!(refused(&mut failed, |e| {
        let mut again = after_fail.clone();
        again.operation = OperationId::new("after-fail").unwrap();
        again.from = State::Fail;
        again.to = State::Run;
        again.trigger = Trigger::Resume { notice: 7 };
        e.push(again);
    })
    .contains("table"));
    assert!(refused(&mut failed, |e| {
        let mut again = e.last().unwrap().clone();
        again.operation = OperationId::new("after-fail-2").unwrap();
        again.from = State::Fail;
        again.to = State::Stopped;
        again.trigger = Trigger::Alarm {
            sequence: 1,
            position: 1,
            token: selvedge_watch::TokenKind::Prompt,
        };
        e.push(again);
    })
    .contains("table"));
    // The policy: missing, wrong digest, repeated, or out of bounds.
    assert!(refused(&mut good, |e| e[0].policy = None).contains("policy"));
    assert!(
        refused(&mut good, |e| e[0].policy_sha256 = Some(Digest::of(b"p")))
            .contains("policy_sha256")
    );
    assert!(refused(&mut good, |e| e[2].policy = e[0].policy.clone()).contains("policy"));
    assert!(refused(&mut good, |e| {
        if let Some(p) = e[0].policy.as_mut() {
            p.audit_timeout = 0;
        }
    })
    .contains("audit_timeout"));
    // A start entry anywhere but first, and a first entry that is not a start.
    assert!(refused(&mut good, |e| e[2].trigger = Trigger::Start).contains("table"));
    assert!(refused(&mut good, |e| e[0].trigger = Trigger::CheckpointWritten).contains("table"));
    // Notification attempts: out of order, over the limit, wrong status.
    let attempts: Vec<usize> = retried
        .iter()
        .enumerate()
        .filter(|(_, e)| e.trigger.is_notification_attempt())
        .map(|(i, _)| i)
        .collect();
    let i = attempts[0];
    assert!(refused(&mut retried, |e| e[i].trigger =
        Trigger::NotificationAttempt {
            notice: 1,
            attempt: 2
        })
    .contains("attempt"));
    assert!(refused(&mut retried, |e| e[i].trigger =
        Trigger::NotificationAttempt {
            notice: 1,
            attempt: 3
        })
    .contains("attempt"));
    assert!(refused(&mut retried, |e| e[i].trigger =
        Trigger::NotificationAttempt {
            notice: 5,
            attempt: 1
        })
    .contains("issued"));
    assert!(refused(&mut retried, |e| e[i].notification =
        Some(NotificationStatus::Exhausted))
    .contains("status"));
    assert!(refused(&mut retried, |e| e[i].notification = None).contains("status"));
    assert!(refused(&mut retried, |e| {
        let again = e[i].clone();
        let mut again = again;
        again.operation = OperationId::new("again").unwrap();
        e.insert(i + 1, again);
    })
    .contains("settled"));
    // A checkpoint digest on an alarm, or a verdict on a checkpoint entry.
    assert!(refused(&mut good, |e| e[1].checkpoint_sha256 =
        Some(Digest::of(b"c")))
    .contains("incident"));
    assert!(refused(&mut good, |e| e[2].verdict = Some(Verdict::Pass)).contains("verdict"));
}

#[test]
fn text_level_faults_are_refused() {
    let entries = incident(NotificationPolicy::Precondition);
    let good = text(&entries);
    // A torn final entry.
    let torn = &good[..good.len() - 40];
    match verify_text(torn) {
        Err(Error::Chain { problem, .. }) => assert!(problem.contains("torn")),
        other => panic!("{other:?}"),
    }
    // Text between entries, and a missing final line feed.
    assert!(verify_text(&format!("{good}\n")).is_err());
    assert!(verify_text(good.trim_end()).is_err());
    // Non-canonical text: another indent, another member order, a different escape.
    assert!(verify_text(&good.replace("  \"at\"", "    \"at\"")).is_err());
    let compact_first = {
        let mut v: serde_json::Value =
            serde_json::from_str(&entries[0].to_canonical_json().unwrap()).unwrap();
        v["at"] = 0.into();
        format!(
            "{{\n\"at\": {},\n{}",
            0,
            &serde_json::to_string_pretty(&v).unwrap()[2..]
        )
    };
    assert!(verify_text(&compact_first).is_err());
    // An unknown member, and a missing member (every member must be present).
    let mut v: serde_json::Value =
        serde_json::from_str(&entries[0].to_canonical_json().unwrap()).unwrap();
    v["extra"] = 1.into();
    assert!(verify_text(&selvedge_tensor::canonical_json(&v)).is_err());
    let mut v: serde_json::Value =
        serde_json::from_str(&entries[0].to_canonical_json().unwrap()).unwrap();
    v.as_object_mut().unwrap().remove("verdict");
    assert!(verify_text(&selvedge_tensor::canonical_json(&v)).is_err());
    // An entry with an unparsable member.
    let mut v: serde_json::Value =
        serde_json::from_str(&entries[0].to_canonical_json().unwrap()).unwrap();
    v["from"] = "sideways".into();
    assert!(verify_text(&selvedge_tensor::canonical_json(&v)).is_err());
}

#[test]
fn the_appender_writes_replays_and_refuses() {
    let entries = incident(NotificationPolicy::RetriedAndRecorded { max_attempts: 2 });
    let dir = tempfile::tempdir().unwrap();
    let record = RunRecordFile::new(dir.path().join("run.watch"));
    assert!(
        record.verify().is_err(),
        "a missing record is an error, not an empty one"
    );
    for entry in &entries {
        let done = record.append(entry).unwrap();
        assert_eq!(done.status, Status::Appended);
        assert_eq!(done.sha256, entry.sha256().unwrap());
    }
    assert_eq!(fs::read_to_string(record.path()).unwrap(), text(&entries));
    assert_eq!(record.verify().unwrap().entries as usize, entries.len());
    assert!(record.lock_path().exists());
    // The same entry again is a replay and writes nothing.
    let before = fs::read(record.path()).unwrap();
    assert_eq!(record.append(&entries[2]).unwrap().status, Status::Replayed);
    assert_eq!(fs::read(record.path()).unwrap(), before);
    // A different entry in a taken position is refused.
    let mut other = entries[2].clone();
    other.at += 1;
    assert!(matches!(
        record.append(&other),
        Err(Error::Chain { sequence: 2, .. })
    ));
    // An entry that does not follow is refused, and nothing is written.
    let mut skipped = entries[3].clone();
    skipped.sequence = 40;
    assert!(record.append(&skipped).is_err());
    assert_eq!(fs::read(record.path()).unwrap(), before);
}

#[test]
fn the_appender_refuses_an_illegal_next_entry_and_a_torn_record() {
    let entries = incident(NotificationPolicy::Precondition);
    let dir = tempfile::tempdir().unwrap();
    let record = RunRecordFile::new(dir.path().join("run.watch"));
    // The first entry must be sequence 0 and a start.
    assert!(record.append(&entries[1]).is_err());
    assert!(!record.path().exists());
    record.append(&entries[0]).unwrap();
    // A resume cannot follow a start.
    let mut resume = entries[5].clone();
    resume.sequence = 1;
    resume.previous_sha256 = Some(entries[0].sha256().unwrap());
    assert!(record.append(&resume).is_err());
    // Simulate a write cut short: the next append refuses and truncates nothing.
    record.append(&entries[1]).unwrap();
    let full = fs::read(record.path()).unwrap();
    fs::write(record.path(), &full[..full.len() - 7]).unwrap();
    assert!(matches!(
        record.append(&entries[2]),
        Err(Error::Chain { .. })
    ));
    assert_eq!(fs::read(record.path()).unwrap().len(), full.len() - 7);
    assert!(record.verify().is_err());
}

#[test]
fn the_verifier_leaves_itself_unchanged_when_it_refuses() {
    let entries = incident(NotificationPolicy::Precondition);
    let mut verifier = Verifier::new();
    verifier.push(&entries[0]).unwrap();
    let before = verifier.finish();
    let mut wrong = entries[1].clone();
    wrong.to = State::Pass;
    assert!(verifier.push(&wrong).is_err());
    assert_eq!(verifier.finish(), before);
    verifier.push(&entries[1]).unwrap();
    assert_eq!(verifier.digest_at(0), Some(&entries[0].sha256().unwrap()));
    assert_eq!(verifier.digest_at(9), None);
}
