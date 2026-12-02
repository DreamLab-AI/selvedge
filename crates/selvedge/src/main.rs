//! `selvedge`: identity, edits, review records and weight statistics for
//! GGUF and safetensors model files.
//!
//! ```text
//! Identity  ls, meta, manifest, verify, diff
//! Edits     patch build|apply|invert|rebase|explain|show
//! Record    ledger init|show|check-promote|promote|check-rollback|rollback|verify,
//!           receipt
//! Audit     audit delta|adapter|census
//! Policy    policy check
//! Watch     watch verify
//! Envelope  envelope inspect
//! ```
//!
//! Exit status: 0 success or identical, 1 a difference or a failed check
//! (`verify`, `diff`, `patch explain`, `ledger show --root/--file`,
//! `ledger verify`, `receipt --policy`, a promote refused by
//! `--require-pass`, `watch verify`), 2 any error, including a failed write to stdout and
//! any internal panic. Errors go to stderr. Every string taken from a file
//! or document is escaped before it is printed (see
//! `selvedge_tensor::escape_for_terminal`).

mod args;
mod audit;
mod envelope;
mod ledger;
mod patch;
mod policy;
mod watch;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::ExitCode;

use selvedge_tensor::{
    escape_for_terminal, Extent, Manifest, MetaValue, TensorFile, MAX_MANIFEST_BYTES,
};

const USAGE: &str = "usage: selvedge <command> [arguments]

Identity
  selvedge ls <file>
  selvedge meta <file> [key]
  selvedge manifest <file> [-o out.json]
  selvedge verify <file> <manifest.json>
  selvedge diff <a.json> <b.json> [--json]

Edits
  selvedge patch build|apply|invert|rebase|explain|show ...

Record
  selvedge ledger init|show|check-promote|promote|check-rollback|rollback|verify ...
  selvedge receipt <panel.json> --base <file> --candidate <file> [-o out.json] [--policy P]

Audit
  selvedge audit delta|adapter|census ...

Policy
  selvedge policy check <policy.json> [--json]

Watch
  selvedge watch verify <run-record> [--json] [--require-resumable]

Envelope
  selvedge envelope inspect <envelope.json> [--json]

Run `selvedge patch --help`, `selvedge ledger --help`, `selvedge receipt --help`,
`selvedge audit --help`, `selvedge policy --help`, `selvedge watch --help` or
`selvedge envelope --help` for each group's options.
Exit status: 0 success or identical, 1 a difference or a failed check, 2 any error.";

/// Exit status for any error.
const EXIT_ERROR: u8 = 2;

/// What a command concluded, mapped to the exit status.
pub(crate) enum Outcome {
    /// Success, identical, explained or passed: exit 0.
    Same,
    /// A difference or a failed check: exit 1.
    Different,
}

pub(crate) type CliResult = Result<Outcome, String>;

/// Escapes characters a terminal could act on, leaving backslashes and
/// line breaks alone: error messages already show file names with Rust's
/// debug escaping, which this must not double.
fn backstop(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let printable = matches!(c, '\n' | '\\' | '"' | '\'') || {
            let mut escaped = c.escape_debug();
            escaped.next() == Some(c) && escaped.next().is_none()
        };
        if printable {
            out.push(c);
        } else {
            out.extend(c.escape_debug());
        }
    }
    out
}

fn main() -> ExitCode {
    // A panic is a bug, but it must still exit with the documented error
    // status and must not echo raw text.
    std::panic::set_hook(Box::new(|info| {
        let _ = writeln!(
            io::stderr().lock(),
            "selvedge: internal error: {}",
            backstop(&info.to_string())
        );
        std::process::exit(i32::from(EXIT_ERROR));
    }));
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(Outcome::Same) => ExitCode::SUCCESS,
        Ok(Outcome::Different) => ExitCode::from(1),
        Err(message) => {
            let _ = writeln!(io::stderr().lock(), "selvedge: {}", backstop(&message));
            ExitCode::from(EXIT_ERROR)
        }
    }
}

fn run(args: &[String]) -> CliResult {
    let Some((command, rest)) = args.split_first() else {
        return Err(USAGE.to_string());
    };
    match command.as_str() {
        "ls" => ls(rest),
        "meta" => meta(rest),
        "manifest" => manifest(rest),
        "verify" => verify(rest),
        "diff" => diff(rest),
        "patch" => patch::run(rest),
        "ledger" => ledger::run(rest),
        "receipt" => ledger::receipt(rest),
        "audit" => audit::run(rest),
        "policy" => policy::run(rest),
        "watch" => watch::run(rest),
        "envelope" => envelope::run(rest),
        "-h" | "--help" | "help" => {
            out(&format!("{USAGE}\n"))?;
            Ok(Outcome::Same)
        }
        other => Err(format!("unknown command {other:?}\n{USAGE}")),
    }
}

/// Escapes a multi-line value line by line, keeping its line breaks.
fn escape_lines(text: &str) -> String {
    text.split('\n')
        .map(escape_for_terminal)
        .collect::<Vec<_>>()
        .join("\n")
}

fn positional(rest: &[String], count: usize, max: usize) -> Result<&[String], String> {
    if rest.len() < count || rest.len() > max || rest.iter().any(|a| a.starts_with('-')) {
        return Err(USAGE.to_string());
    }
    Ok(rest)
}

pub(crate) fn open(path: &str) -> Result<TensorFile, String> {
    TensorFile::open(path).map_err(|e| e.to_string())
}

/// Prints help text for a command group and succeeds.
pub(crate) fn help(text: &str) -> CliResult {
    out(&format!("{text}\n"))?;
    Ok(Outcome::Same)
}

/// Whether `args` asks for help.
pub(crate) fn wants_help(args: &[String]) -> bool {
    args.iter().any(|a| matches!(a.as_str(), "-h" | "--help"))
}

/// Writes one line to stderr, ignoring failure: these lines are reports
/// beside the result, and the result has already been written.
pub(crate) fn note(text: &str) {
    let _ = writeln!(io::stderr().lock(), "{}", backstop(text));
}

/// Reads a UTF-8 document of at most `cap` bytes.
pub(crate) fn read_text(path: &str, cap: u64) -> Result<String, String> {
    let file = fs::File::open(Path::new(path)).map_err(|e| format!("{path}: {e}"))?;
    let mut bytes = Vec::new();
    file.take(cap.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| format!("{path}: {e}"))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > cap {
        return Err(format!("{path}: larger than the limit of {cap} bytes"));
    }
    String::from_utf8(bytes).map_err(|_| format!("{path}: not UTF-8"))
}

/// Writes `text` to `target` atomically, reporting failure with the path.
pub(crate) fn write_output(target: &str, text: &str) -> Result<(), String> {
    write_atomically(Path::new(target), text.as_bytes()).map_err(|e| format!("{target}: {e}"))
}

pub(crate) fn out(text: &str) -> Result<(), String> {
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(text.as_bytes())
        .and_then(|()| stdout.flush())
        .map_err(|e| format!("writing output: {e}"))
}

fn ls(rest: &[String]) -> CliResult {
    let [path] = positional(rest, 1, 1)? else {
        return Err(USAGE.to_string());
    };
    let file = open(path)?;
    let mut text = String::new();
    let version = file
        .format_version()
        .map_or_else(String::new, |v| format!(" v{v}"));
    let _ = writeln!(text, "format: {}{version}", file.format());
    if let Some(alignment) = file.alignment() {
        let _ = writeln!(text, "alignment: {alignment}");
    }
    let _ = writeln!(
        text,
        "file_len: {}  header_len: {}  data_offset: {}",
        file.file_len(),
        file.header_len(),
        file.data_offset()
    );
    let _ = writeln!(
        text,
        "metadata: {}  tensors: {}",
        file.metadata().len(),
        file.tensors().len()
    );
    let lints: Vec<&str> = file.lints().into_iter().map(|lint| lint.code()).collect();
    if lints.is_empty() {
        let _ = writeln!(text, "lints: none");
    } else {
        let _ = writeln!(text, "lints: {}", lints.join(" "));
    }
    let mut by_dtype: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for t in file.tensors() {
        let entry = by_dtype.entry(t.dtype.label()).or_default();
        entry.0 = entry.0.saturating_add(1);
        entry.1 = entry.1.saturating_add(t.len);
    }
    for (dtype, (count, bytes)) in &by_dtype {
        let _ = writeln!(text, "  {dtype:<12} {count:>8} tensors {bytes:>16} bytes");
    }
    let _ = writeln!(
        text,
        "{:>6}  {:<12} {:<28} {:>14} {:>14}  name",
        "index", "dtype", "shape", "offset", "len"
    );
    for t in file.tensors() {
        let shape = format!("{:?}", t.shape);
        let marker = match t.extent {
            Extent::Inferred => " (extent inferred)",
            _ => "",
        };
        let _ = writeln!(
            text,
            "{:>6}  {:<12} {:<28} {:>14} {:>14}  {}{marker}",
            t.index,
            t.dtype.label(),
            shape,
            t.offset,
            t.len,
            escape_for_terminal(&t.name)
        );
    }
    out(&text)?;
    Ok(Outcome::Same)
}

fn meta(rest: &[String]) -> CliResult {
    let args = positional(rest, 1, 2)?;
    let (path, key) = match args {
        [path] => (path, None),
        [path, key] => (path, Some(key)),
        _ => return Err(USAGE.to_string()),
    };
    let file = open(path)?;
    let mut text = String::new();
    match key {
        None => {
            for entry in file.metadata() {
                let preview = file
                    .meta_value(entry)
                    .map_err(|e| e.to_string())?
                    .preview()
                    .map_or_else(|| "-".to_string(), |p| escape_for_terminal(&p));
                let _ = writeln!(
                    text,
                    "{}\t{}\t{}\t{preview}",
                    escape_for_terminal(&entry.key),
                    escape_for_terminal(&entry.kind.label()),
                    entry.count
                );
            }
        }
        Some(key) => {
            let entry = file
                .meta(key)
                .ok_or_else(|| format!("no metadata key {key:?}"))?;
            match file.meta_value(entry).map_err(|e| e.to_string())? {
                MetaValue::Array(array) => {
                    for (i, item) in array.iter().enumerate() {
                        let _ = writeln!(text, "{i}\t{}", escape_for_terminal(&item.to_string()));
                    }
                }
                scalar => {
                    let _ = writeln!(text, "{}", escape_lines(&scalar.to_string()));
                }
            }
        }
    }
    out(&text)?;
    Ok(Outcome::Same)
}

/// Writes `bytes` to a new temporary file beside `target`, then renames it
/// over `target`. A symlink at `target` is replaced, not written through,
/// and a failure never leaves a partial `target`.
fn write_atomically(target: &Path, bytes: &[u8]) -> io::Result<()> {
    let dir = match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let name = target
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "not a file path"))?
        .to_string_lossy();
    for attempt in 0u32..1000 {
        let temporary = dir.join(format!(".{name}.{}.{attempt}.tmp", std::process::id()));
        let mut file = match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        };
        let written = file
            .write_all(bytes)
            .and_then(|()| file.sync_all())
            .and_then(|()| fs::rename(&temporary, target));
        if written.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        return written;
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "no free temporary file name",
    ))
}

fn manifest(rest: &[String]) -> CliResult {
    let mut path = None;
    let mut output = None;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-o" | "--output" => output = Some(iter.next().ok_or("-o needs a path")?),
            flag if flag.starts_with('-') => {
                return Err(format!("unknown option {flag:?}\n{USAGE}"))
            }
            file if path.is_none() => path = Some(file),
            _ => return Err(USAGE.to_string()),
        }
    }
    let path = path.ok_or(USAGE)?;
    let manifest = open(path)?.manifest().map_err(|e| e.to_string())?;
    let json = manifest.to_canonical_json().map_err(|e| e.to_string())?;
    match output {
        Some(target) => {
            write_atomically(Path::new(target), json.as_bytes())
                .map_err(|e| format!("{target}: {e}"))?;
            let root = manifest.root_sha256().map_err(|e| e.to_string())?;
            let _ = writeln!(io::stderr().lock(), "root_sha256 {root}");
        }
        None => out(&json)?,
    }
    Ok(Outcome::Same)
}

pub(crate) fn read_manifest(path: &str) -> Result<Manifest, String> {
    let file = fs::File::open(Path::new(path)).map_err(|e| format!("{path}: {e}"))?;
    let mut text = String::new();
    file.take(MAX_MANIFEST_BYTES.saturating_add(1))
        .read_to_string(&mut text)
        .map_err(|e| format!("{path}: {e}"))?;
    Manifest::from_json(&text).map_err(|e| format!("{path}: {e}"))
}

fn verify(rest: &[String]) -> CliResult {
    let [path, manifest_path] = positional(rest, 2, 2)? else {
        return Err(USAGE.to_string());
    };
    let expected = read_manifest(manifest_path)?;
    let diff = selvedge_tensor::verify(path, &expected).map_err(|e| e.to_string())?;
    out(&diff.to_string())?;
    Ok(if diff.is_identical() {
        Outcome::Same
    } else {
        Outcome::Different
    })
}

fn diff(rest: &[String]) -> CliResult {
    let json = rest.iter().any(|a| a == "--json");
    let files: Vec<String> = rest.iter().filter(|a| *a != "--json").cloned().collect();
    let [a, b] = positional(&files, 2, 2)? else {
        return Err(USAGE.to_string());
    };
    let diff = read_manifest(a)?.diff(&read_manifest(b)?);
    if json {
        out(&diff.to_canonical_json().map_err(|e| e.to_string())?)?;
    } else {
        out(&diff.to_string())?;
    }
    Ok(if diff.is_identical() {
        Outcome::Same
    } else {
        Outcome::Different
    })
}
