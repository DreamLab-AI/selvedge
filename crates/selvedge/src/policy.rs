//! `selvedge policy`: validation and hashing of experiment policy documents.

use selvedge_tensor::canonical_json;
use serde_json::json;

use crate::args::{self, Spec};
use crate::{help, out, read_text, wants_help, CliResult, Outcome};

const MAX_POLICY_BYTES: u64 = 1 << 20;

pub(crate) const USAGE: &str = "usage:
  selvedge policy check <policy.json> [--json]

Validates a selvedge.policy/1 document and prints the SHA-256 of its canonical
JSON. Validation checks representational invariants, including that a static
weight edit cannot exempt one token position. It does not establish that the
policy is scientifically effective or safe.

--json prints {\"schema\", \"id\", \"policy_sha256\"} as canonical JSON.
Exit status: 0 for a valid policy, 2 for invalid input or any error.";

pub(crate) fn run(args: &[String]) -> CliResult {
    let Some((command, rest)) = args.split_first() else {
        return Err(USAGE.to_string());
    };
    if wants_help(args) || command == "help" {
        return help(USAGE);
    }
    match command.as_str() {
        "check" => check(rest),
        other => Err(format!("unknown policy command {other:?}\n{USAGE}")),
    }
}

fn check(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &[],
        repeated: &[],
        switches: &["--json"],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [path] = parsed.exact::<1>(USAGE)?;
    let text = read_text(path, MAX_POLICY_BYTES)?;
    let policy = selvedge_policy::Policy::from_json(&text).map_err(|error| error.to_string())?;
    let digest = policy.sha256().map_err(|error| error.to_string())?;
    if parsed.switch("--json") {
        out(&canonical_json(&json!({
            "id": policy.id,
            "policy_sha256": digest,
            "schema": selvedge_policy::POLICY_SCHEMA,
        })))?;
    } else {
        out(&format!(
            "{} {}\npolicy_sha256 {}\n",
            selvedge_policy::POLICY_SCHEMA,
            policy.id,
            digest
        ))?;
    }
    Ok(Outcome::Same)
}
