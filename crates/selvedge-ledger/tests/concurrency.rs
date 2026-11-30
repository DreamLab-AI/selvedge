//! Concurrent writers with optimistic retries, in threads and in separate
//! processes, must leave a valid chain with no lost entry.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use std::collections::BTreeSet;
use std::path::Path;
use std::process::{Command, Stdio};

use common::*;
use selvedge_ledger::{Error, LedgerFile, Status};

const CHILD_PATH: &str = "SELVEDGE_LEDGER_TEST_CHILD_PATH";
const CHILD_TAG: &str = "SELVEDGE_LEDGER_TEST_CHILD_TAG";

/// Appends `count` promotes tagged `tag`, re-reading the head and retrying
/// whenever another writer got there first.
fn append(path: &Path, tag: &str, count: u32) {
    let file = LedgerFile::new(path);
    for i in 0..count {
        let id = format!("{tag}-{i}");
        let candidate = root(&id);
        let mut attempts = 0u32;
        loop {
            attempts += 1;
            assert!(attempts < 10_000, "{id} never got in");
            let ledger = file.load().unwrap();
            let head = ledger.head();
            let p = promotion(head.head_root(), &candidate);
            match file.promote(&operation(&id, head.revision), &p) {
                Ok(outcome) => {
                    assert_eq!(outcome.status, Status::Appended, "{id}");
                    break;
                }
                Err(Error::Stale { .. } | Error::BaseMismatch { .. }) => continue,
                Err(other) => panic!("{id}: {other}"),
            }
        }
    }
}

fn check(path: &Path, tags: &[String], per_writer: u32) {
    let ledger = LedgerFile::new(path).load().unwrap();
    let report = ledger.verify().unwrap();
    let total = u64::try_from(tags.len()).unwrap() * u64::from(per_writer);
    assert_eq!(report.entries, total + 1);
    let recorded: BTreeSet<&str> = ledger
        .entries()
        .iter()
        .map(|e| e.operation.as_str())
        .collect();
    for tag in tags {
        for i in 0..per_writer {
            let id = format!("{tag}-{i}");
            assert!(recorded.contains(id.as_str()), "{id} was lost");
        }
    }
    // Each writer's own entries stay in its order.
    for tag in tags {
        let mine: Vec<&str> = ledger
            .entries()
            .iter()
            .map(|e| e.operation.as_str())
            .filter(|id| id.starts_with(&format!("{tag}-")))
            .collect();
        let want: Vec<String> = (0..per_writer).map(|i| format!("{tag}-{i}")).collect();
        assert_eq!(mine, want);
    }
}

#[test]
fn threads_appending_with_retries_lose_nothing() {
    let (dir, file) = ledger_file();
    let path = file.path().to_path_buf();
    let tags: Vec<String> = (0..6).map(|t| format!("thread{t}")).collect();
    std::thread::scope(|scope| {
        for tag in &tags {
            let path = path.clone();
            scope.spawn(move || append(&path, tag, 15));
        }
    });
    check(&path, &tags, 15);
    assert!(!file.temp_path().exists());
    drop(dir);
}

/// The body of a child process in the cross-process test. Does nothing
/// when run as an ordinary test.
#[test]
fn child_writer() {
    let (Ok(path), Ok(tag)) = (std::env::var(CHILD_PATH), std::env::var(CHILD_TAG)) else {
        return;
    };
    append(Path::new(&path), &tag, 12);
}

#[test]
fn processes_appending_with_retries_lose_nothing() {
    let (dir, file) = ledger_file();
    let path = file.path().to_path_buf();
    let exe = std::env::current_exe().unwrap();
    let tags: Vec<String> = (0..3).map(|p| format!("process{p}")).collect();
    let children: Vec<_> = tags
        .iter()
        .map(|tag| {
            Command::new(&exe)
                .args(["--exact", "child_writer", "--test-threads", "1", "--quiet"])
                .env(CHILD_PATH, &path)
                .env(CHILD_TAG, tag)
                .stdout(Stdio::null())
                .spawn()
                .unwrap()
        })
        .collect();
    // This process writes too, at the same time.
    append(&path, "parent", 12);
    for mut child in children {
        assert!(child.wait().unwrap().success(), "a child writer failed");
    }
    let mut all = tags;
    all.push("parent".to_owned());
    check(&path, &all, 12);
    drop(dir);
}
