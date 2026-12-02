//! `selvedge envelope`: validation and inspection of envelope records.

use std::fmt::Write as _;

use selvedge_envelope::{Envelope, MAX_ENVELOPE_BYTES};
use selvedge_tensor::canonical_json;
use serde_json::{json, Value};

use crate::args::{self, Spec};
use crate::{help, out, read_text, wants_help, CliResult, Outcome};

pub(crate) const USAGE: &str = "usage:
  selvedge envelope inspect <envelope.json> [--json]

Validates a selvedge.envelope/1 record and prints the SHA-256 of its canonical
JSON, its shape, how its values were obtained, its corpus and the device and
numeric settings it records. Floats are shown in decimal; the record stores
them as IEEE bit patterns. Envelope values are measurements on a calibration
corpus, and inspecting a record does not evaluate a model.

--json prints {\"schema\", \"envelope_sha256\", \"model_root\", \"blocks\",
\"neurons_per_block\", \"construction\", \"corpus\", \"delta_frac\", \"device\",
\"creation\"} as canonical JSON, with the record's own members as stored.
Exit status: 0 for a valid record, 2 for invalid input or any error.";

pub(crate) fn run(args: &[String]) -> CliResult {
    let Some((command, rest)) = args.split_first() else {
        return Err(USAGE.to_string());
    };
    if wants_help(args) || command == "help" {
        return help(USAGE);
    }
    match command.as_str() {
        "inspect" => inspect(rest),
        other => Err(format!("unknown envelope command {other:?}\n{USAGE}")),
    }
}

fn inspect(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &[],
        repeated: &[],
        switches: &["--json"],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [path] = parsed.exact::<1>(USAGE)?;
    let text = read_text(path, MAX_ENVELOPE_BYTES)?;
    let envelope = Envelope::from_json(&text).map_err(|error| error.to_string())?;
    let canonical = envelope
        .to_canonical_json()
        .map_err(|error| error.to_string())?;
    let digest = selvedge_envelope::Sha256::of(canonical.as_bytes());
    if parsed.switch("--json") {
        let record: Value = serde_json::from_str(&canonical)
            .map_err(|_| "internal error: canonical record does not parse".to_string())?;
        let member = |name: &str| record.get(name).cloned().unwrap_or(Value::Null);
        out(&canonical_json(&json!({
            "blocks": member("blocks"),
            "construction": member("construction"),
            "corpus": member("corpus"),
            "creation": member("creation"),
            "delta_frac": member("delta_frac"),
            "device": member("device"),
            "envelope_sha256": digest.as_str(),
            "model_root": member("model_root"),
            "neurons_per_block": member("neurons_per_block"),
            "schema": selvedge_envelope::ENVELOPE_SCHEMA,
        })))?;
    } else {
        out(&describe(&envelope, &digest))?;
    }
    Ok(Outcome::Same)
}

/// Shows an optional label, escaped, or `not recorded`.
fn shown<T: std::fmt::Display>(value: Option<&T>) -> String {
    value.map_or_else(|| "not recorded".to_owned(), ToString::to_string)
}

fn describe(e: &Envelope, digest: &selvedge_envelope::Sha256) -> String {
    let mut s = String::new();
    // Writing to a String never fails.
    let _ = writeln!(s, "{}", selvedge_envelope::ENVELOPE_SCHEMA);
    let _ = writeln!(s, "envelope_sha256 {digest}");
    let _ = writeln!(s, "model_root {}", e.model_root());
    let _ = writeln!(
        s,
        "shape {} blocks x {} neurons",
        e.values().block_count(),
        e.values().neurons_per_block()
    );
    let c = e.construction();
    let _ = write!(s, "construction {}", c.kind());
    if let Some(fallback) = c.fallback() {
        let _ = write!(s, ", fallback {fallback}");
    }
    let _ = writeln!(s);
    let _ = writeln!(s, "  census_sha256 {}", shown(c.census_sha256()));
    match c.reconstruction() {
        Some(r) => {
            let _ = writeln!(
                s,
                "  reconstruction rel {:e} zero {:e} (tolerance {:e})",
                r.rel,
                r.zero,
                selvedge_envelope::RECON_TOL
            );
        }
        None => {
            let _ = writeln!(s, "  reconstruction not recorded");
        }
    }
    let _ = writeln!(s, "corpus {} position0 included", e.corpus().sha256);
    let _ = writeln!(s, "delta_frac {:e}", e.delta_frac());
    match e.denominators() {
        Ok(d) => {
            let medians: Vec<String> = d.medians().iter().map(|m| format!("{m:e}")).collect();
            let _ = writeln!(s, "block medians {}", medians.join(" "));
        }
        Err(error) => {
            let _ = writeln!(s, "block medians: denominators cannot be formed: {error}");
        }
    }
    let d = e.device();
    let _ = writeln!(s, "device");
    for (name, value) in [
        ("device", shown(d.device.as_ref())),
        ("gpu", shown(d.gpu.as_ref())),
        ("compute_capability", shown(d.compute_capability.as_ref())),
        ("dtype", shown(d.dtype.as_ref())),
        ("tf32", shown(d.tf32.as_ref())),
        (
            "float32_matmul_precision",
            shown(d.float32_matmul_precision.as_ref()),
        ),
        ("torch", shown(d.torch.as_ref())),
        (
            "deterministic_algorithms",
            shown(d.deterministic_algorithms.as_ref()),
        ),
    ] {
        let _ = writeln!(s, "  {name} {value}");
    }
    let architecture = match (&d.compute_capability, &d.gpu) {
        (Some(cc), _) => format!("compute capability {cc} (recorded)"),
        (None, Some(gpu)) => match selvedge_envelope::gpu_architecture(gpu.as_str()) {
            Some(row) => format!(
                "{} {} (from the GPU table)",
                row.family, row.compute_capability
            ),
            None => "not in the GPU table".to_owned(),
        },
        (None, None) => "not recorded".to_owned(),
    };
    let _ = writeln!(s, "  architecture {architecture}");
    for (key, value) in &d.extra {
        let compact = serde_json::to_string(value).unwrap_or_default();
        let _ = writeln!(
            s,
            "  {} {}",
            selvedge_tensor::escape_for_terminal(key),
            selvedge_tensor::escape_for_terminal(&compact)
        );
    }
    let creation = e.creation();
    let _ = writeln!(s, "creation tool {}", creation.tool);
    let _ = writeln!(s, "  code_sha256 {}", shown(creation.code_sha256.as_ref()));
    let _ = writeln!(s, "  created_at {}", shown(creation.created_at.as_ref()));
    s
}
