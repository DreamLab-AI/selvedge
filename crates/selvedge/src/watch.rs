//! `selvedge watch`: checks of a run record written by the runtime watch's
//! alert-response controller, through `selvedge-watch`.

use selvedge_tensor::canonical_json;
use selvedge_watch::{Error, RunRecordFile};
use serde_json::json;

use crate::args::{self, Spec};
use crate::{help, out, wants_help, CliResult, Outcome};

pub(crate) const USAGE: &str = "usage:
  selvedge watch verify <run-record> [--json] [--require-resumable]

Checks a selvedge.watch-run/1 run record (docs/watch-run-spec.md): the chain
of entry digests, the schema, that every transition is in the legal table,
that every resume follows a recorded PASS entry for the same checkpoint and
evidence, and that nothing follows a FAIL except notification attempts. It
prints the number of entries, the incidents and resumes, the state the record
ends in, and whether a restart may serve from it. It does not show that an
alarm was warranted or that an audit was right, and the record is unsigned.

A record that ends inside an incident, or in FAIL, is a valid record that may
not be resumed from: it is reported as resumable: no.

--json prints the result as canonical JSON.
--require-resumable also exits 1 for a valid record that may not be resumed from.
Exit status: 0 the record verifies; 1 it does not verify (a broken chain, a
torn final entry, an illegal transition) or, with --require-resumable, it
verifies and may not be resumed from; 2 any other error, such as a missing file.";

pub(crate) fn run(args: &[String]) -> CliResult {
    let Some((command, rest)) = args.split_first() else {
        return Err(USAGE.to_string());
    };
    if wants_help(args) || command == "help" {
        return help(USAGE);
    }
    match command.as_str() {
        "verify" => verify(rest),
        other => Err(format!("unknown watch command {other:?}\n{USAGE}")),
    }
}

fn verify(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &[],
        repeated: &[],
        switches: &["--json", "--require-resumable"],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [path] = parsed.exact::<1>(USAGE)?;
    let json = parsed.switch("--json");
    let summary = match RunRecordFile::new(path).verify() {
        Ok(summary) => summary,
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
    let head = summary.head_sha256.as_ref().map(|d| d.as_str().to_string());
    let policy = match &summary.policy {
        Some(policy) => Some(
            policy
                .sha256()
                .map_err(|e| e.to_string())?
                .as_str()
                .to_string(),
        ),
        None => None,
    };
    if json {
        out(&canonical_json(&json!({
            "entries": summary.entries,
            "final_state": summary.final_state.as_str(),
            "head_sha256": head,
            "incidents": summary.incidents,
            "notices": summary.notices,
            "policy_sha256": policy,
            "resumable": summary.resume_permitted,
            "resumes": summary.resumes,
            "verified": true,
        })))?;
    } else {
        out(&format!(
            "verified\nrecord: {} entries, {} incidents, {} resumes, {} notices\nfinal state: {}\nresumable: {}\nhead_sha256 {}\npolicy_sha256 {}\n",
            summary.entries,
            summary.incidents,
            summary.resumes,
            summary.notices,
            summary.final_state,
            if summary.resume_permitted { "yes" } else { "no" },
            head.as_deref().unwrap_or("-"),
            policy.as_deref().unwrap_or("-"),
        ))?;
    }
    Ok(
        if parsed.switch("--require-resumable") && !summary.resume_permitted {
            Outcome::Different
        } else {
            Outcome::Same
        },
    )
}
