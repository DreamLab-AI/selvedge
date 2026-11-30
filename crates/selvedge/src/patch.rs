//! `selvedge patch`: build, apply, invert, rebase, explain and show
//! `selvedge.patch/1` documents, through `selvedge-edit`.

use std::path::{Path, PathBuf};

use selvedge_edit::{EditRequest, Patch, MAX_PATCH_BYTES, MAX_REQUEST_BYTES};
use selvedge_tensor::{canonical_json, Manifest};
use serde_json::{json, Map, Value};

use crate::args::{self, Spec};
use crate::{help, note, open, out, read_manifest, read_text, wants_help, write_output};
use crate::{CliResult, Outcome};

pub(crate) const USAGE: &str = "usage:
  selvedge patch build <base> <request.json> [--manifest <base.manifest.json>] [-o <patch.json>]
  selvedge patch apply <base> <patch.json> -o <out> [--allow-same-dir]
  selvedge patch invert <patch.json> [-o <inverse.json>]
  selvedge patch rebase <patch.json> <new-base> [--manifest <new-base.manifest.json>] [-o <patch.json>]
  selvedge patch explain <base.manifest.json> <candidate.manifest.json> <patch.json> [--json]
  selvedge patch show <patch.json> [--json]

build    builds a patch from an edit request (docs/patch-spec.md, section 8).
apply    writes the candidate file, keeping it only if its manifest root and
         file digest are the ones the patch declares. The output must not
         exist. It is refused inside the directory holding the base file (a
         model directory is never written into) unless --allow-same-dir is given.
invert   prints the patch that takes the candidate back to the base.
rebase   re-binds a patch to another base whose touched bytes are unchanged.
explain  decides from two manifests whether their difference is exactly the
         tensors the patch declares: exit 0 explained, 1 not.
show     prints a patch for review, with decoded old and new values.

Without -o, build, invert and rebase print the patch to stdout; with -o they
write it atomically and print its digest to stderr. --manifest supplies a
recorded manifest instead of computing it, and is refused if it does not
describe the file. A patch is unsigned data: it does not show who wrote it,
that anyone authorised it, or that the result is fit to run.";

pub(crate) fn run(args: &[String]) -> CliResult {
    let Some((command, rest)) = args.split_first() else {
        return Err(USAGE.to_string());
    };
    if wants_help(args) || command == "help" {
        return help(USAGE);
    }
    match command.as_str() {
        "build" => build(rest),
        "apply" => apply(rest),
        "invert" => invert(rest),
        "rebase" => rebase(rest),
        "explain" => explain(rest),
        "show" => show(rest),
        other => Err(format!("unknown patch command {other:?}\n{USAGE}")),
    }
}

/// Reads and validates a patch document.
pub(crate) fn read_patch(path: &str) -> Result<Patch, String> {
    let text = read_text(path, MAX_PATCH_BYTES)?;
    Patch::from_json(&text).map_err(|e| format!("{path}: {e}"))
}

/// The digest of a patch's canonical text.
pub(crate) fn patch_digest(patch: &Patch) -> Result<String, String> {
    patch.sha256().map_err(|e| e.to_string())
}

/// Writes a patch to `output`, or to stdout when there is none.
fn emit(patch: &Patch, output: Option<&str>) -> CliResult {
    let json = patch.to_canonical_json().map_err(|e| e.to_string())?;
    match output {
        Some(target) => {
            write_output(target, &json)?;
            note(&format!("patch_sha256 {}", patch_digest(patch)?));
            note(&format!("candidate_root {}", patch.candidate_root()));
        }
        None => out(&json)?,
    }
    Ok(Outcome::Same)
}

/// The manifest of an open file: the recorded one if given, else computed.
fn manifest_for(
    file: &selvedge_tensor::TensorFile,
    recorded: Option<&str>,
) -> Result<Manifest, String> {
    match recorded {
        Some(path) => read_manifest(path),
        None => file.manifest().map_err(|e| e.to_string()),
    }
}

fn build(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &["--manifest", "-o"],
        repeated: &[],
        switches: &[],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [base, request_path] = parsed.exact::<2>(USAGE)?;
    let request = EditRequest::from_json(&read_text(request_path, MAX_REQUEST_BYTES)?)
        .map_err(|e| format!("{request_path}: {e}"))?;
    let built = {
        let file = open(base)?;
        let manifest = manifest_for(&file, parsed.value("--manifest"))?;
        request.build(&file, &manifest).map_err(|e| e.to_string())?
    };
    emit(&built.patch, parsed.value("-o"))
}

/// The directory holding `path`, resolved: `.` when the path has no parent.
fn resolved_parent(path: &Path) -> std::io::Result<PathBuf> {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.canonicalize(),
        _ => Path::new(".").canonicalize(),
    }
}

/// Refuses an output path inside the directory that holds the base file.
fn refuse_model_dir(base: &str, output: &str) -> Result<(), String> {
    let base_dir = resolved_parent(Path::new(base)).map_err(|e| format!("{base}: {e}"))?;
    let out_dir = resolved_parent(Path::new(output))
        .map_err(|e| format!("{output}: output directory: {e}"))?;
    if out_dir.starts_with(&base_dir) {
        return Err(format!(
            "{output}: refusing to write inside the directory holding the base file {base}; \
             choose another directory, or pass --allow-same-dir"
        ));
    }
    Ok(())
}

fn apply(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &["-o"],
        repeated: &[],
        switches: &["--allow-same-dir"],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [base, patch_path] = parsed.exact::<2>(USAGE)?;
    let output = parsed.required("-o", USAGE)?;
    if !parsed.switch("--allow-same-dir") {
        refuse_model_dir(base, output)?;
    }
    let patch = read_patch(patch_path)?;
    let candidate = selvedge_edit::apply(base, &patch, output).map_err(|e| e.to_string())?;
    let root = candidate.root_sha256().map_err(|e| e.to_string())?;
    note(&format!("root_sha256 {root}"));
    Ok(Outcome::Same)
}

fn invert(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &["-o"],
        repeated: &[],
        switches: &[],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [patch_path] = parsed.exact::<1>(USAGE)?;
    emit(&read_patch(patch_path)?.invert(), parsed.value("-o"))
}

fn rebase(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &["--manifest", "-o"],
        repeated: &[],
        switches: &[],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [patch_path, new_base] = parsed.exact::<2>(USAGE)?;
    let patch = read_patch(patch_path)?;
    let built = {
        let file = open(new_base)?;
        let manifest = manifest_for(&file, parsed.value("--manifest"))?;
        selvedge_edit::rebase(&patch, &file, &manifest).map_err(|e| e.to_string())?
    };
    emit(&built.patch, parsed.value("-o"))
}

fn explain(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &[],
        repeated: &[],
        switches: &["--json"],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [base, candidate, patch_path] = parsed.exact::<3>(USAGE)?;
    let base = read_manifest(base)?;
    let candidate = read_manifest(candidate)?;
    let patch = read_patch(patch_path)?;
    let explanation = selvedge_edit::explain(&base, &candidate, &patch);
    if parsed.switch("--json") {
        // Each finding as the library renders it; names inside are already
        // shown with Rust's debug escaping.
        let findings: Vec<Value> = explanation
            .findings()
            .iter()
            .map(|f| Value::String(f.to_string()))
            .collect();
        out(&canonical_json(&json!({
            "explained": explanation.is_explained(),
            "findings": findings,
            "patch_sha256": patch_digest(&patch)?,
        })))?;
    } else {
        out(&explanation.to_string())?;
    }
    Ok(if explanation.is_explained() {
        Outcome::Same
    } else {
        Outcome::Different
    })
}

fn show(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &[],
        repeated: &[],
        switches: &["--json"],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [patch_path] = parsed.exact::<1>(USAGE)?;
    let patch = read_patch(patch_path)?;
    let digest = patch_digest(&patch)?;
    if parsed.switch("--json") {
        let mut tensors = Map::new();
        for (name, tensor) in patch.tensors() {
            let replaced = tensor
                .ranges()
                .iter()
                .map(selvedge_edit::Range::len)
                .fold(0u64, u64::saturating_add);
            tensors.insert(
                name.clone(),
                json!({
                    "after_sha256": tensor.after_sha256(),
                    "before_sha256": tensor.before_sha256(),
                    "byte_len": tensor.byte_len(),
                    "dtype": tensor.dtype().label(),
                    "range_bytes": replaced,
                    "ranges": tensor.ranges().len(),
                    "shape": tensor.shape(),
                }),
            );
        }
        out(&canonical_json(&json!({
            "base_file_sha256": patch.base_file_sha256(),
            "base_root": patch.base_root(),
            "candidate_file_sha256": patch.candidate_file_sha256(),
            "candidate_root": patch.candidate_root(),
            "patch_sha256": digest,
            "range_bytes": patch.range_bytes(),
            "range_count": patch.range_count(),
            "tensors": tensors,
        })))?;
    } else {
        out(&format!("{}patch_sha256 {digest}\n", patch.summary()))?;
    }
    Ok(Outcome::Same)
}
