//! `selvedge audit`: static weight statistics through `selvedge-audit`,
//! each report bound to the identity of the files it measured.
//!
//! The library reports carry no file identity, so every report printed
//! here, as text or JSON, names the `root_sha256` and `file_sha256` of each
//! input, computed from the same open file the scan reads.

use std::collections::BTreeSet;

use selvedge_audit::{
    alignment_cost, AdapterOptions, AlignmentOptions, BlockSelection, Candidates, CensusOptions,
    DeltaOptions, FfnTensors, MAX_ALIGNMENT_CANDIDATES, MAX_LISTED, MAX_THREADS, MAX_TOP_K,
};
use selvedge_tensor::{canonical_json, TensorFile};
use serde::Serialize;
use serde_json::{json, Value};

use crate::args::{self, Spec};
use crate::{help, note, open, out, wants_help};
use crate::{CliResult, Outcome};

/// Schema name of the JSON wrapper around every audit report.
const AUDIT_SCHEMA: &str = "selvedge.audit/1";

/// Multiply-adds an `--align` run may estimate before it is refused, unless
/// `--max-candidates` is given.
const ALIGN_BUDGET: u64 = 100_000_000_000;

/// Scores per block that can contribute leaders to the alignment scan.
const SCORES: u64 = 4;

pub(crate) const USAGE: &str = "usage:
  selvedge audit delta <base> <candidate> [--json] [--top <N>] [--max-listed <N>]
  selvedge audit adapter <adapter.gguf> [--json] [--top <N>]
  selvedge audit census <file> [--json] [--blocks all|last|N,M,...] [--ffn LABEL:[GATE]:UP:DOWN]...
      [--top <N>] [--max-listed <N>]
      [--align <tensor> [--candidates leaders|I,J,...] [--max-candidates <N>] [--threads <N>]]

These numbers are measurements, not verdicts: an unremarkable report shows
nothing about a file's safety, and a large number shows only that a number
is large. Thresholds are the reader's.

delta    for each tensor whose bytes differ between a base and a candidate with
         the same tensor directory: changed rows and columns, a bound on the
         rank of the difference, its norms and, when small, its singular values.
adapter  for each target of a llama.cpp LoRA adapter: rank, scale, norms and
         singular values of the update, computed without forming it.
census   per-neuron gate, up and down norms and gate/up cosine of feed-forward
         blocks, with robust z-scores and top-N rankings. Blocks are found by
         llama.cpp names (blk.N.ffn_gate/up/down.weight) unless --ffn names
         them; an empty GATE means a block without one.
--align  compares the down column of each candidate neuron with every row of
         an output-embedding tensor. Its estimated cost is printed to stderr
         first, and a run above 10^11 multiply-adds is refused unless
         --max-candidates is given (default 64, at most 4096 per block).
         --threads 0, the default, uses every available core.

Every report names the root_sha256 and file_sha256 of each input file.
--json prints {\"schema\": \"selvedge.audit/1\", \"kind\", \"inputs\", \"report\"} as
canonical JSON; a value that is not a finite number is written as null.
Exit status: 0 for a completed report whatever it contains, 2 on error.";

pub(crate) fn run(args: &[String]) -> CliResult {
    let Some((command, rest)) = args.split_first() else {
        return Err(USAGE.to_string());
    };
    if wants_help(args) || command == "help" {
        return help(USAGE);
    }
    match command.as_str() {
        "delta" => delta(rest),
        "adapter" => adapter(rest),
        "census" => census(rest),
        other => Err(format!("unknown audit command {other:?}\n{USAGE}")),
    }
}

/// One input file's role and identity.
struct Input {
    role: &'static str,
    root_sha256: String,
    file_sha256: String,
}

/// The identity of an open file, from its manifest.
fn identify(role: &'static str, path: &str, file: &TensorFile) -> Result<Input, String> {
    let manifest = file.manifest().map_err(|e| format!("{path}: {e}"))?;
    Ok(Input {
        role,
        root_sha256: manifest.root_sha256().map_err(|e| format!("{path}: {e}"))?,
        file_sha256: manifest.file_sha256,
    })
}

/// Prints a report with the identities of its inputs.
fn emit<R: Serialize + std::fmt::Display>(
    kind: &str,
    inputs: &[Input],
    report: &R,
    json: bool,
) -> CliResult {
    if json {
        let inputs: Vec<Value> = inputs
            .iter()
            .map(|i| {
                json!({
                    "file_sha256": i.file_sha256,
                    "role": i.role,
                    "root_sha256": i.root_sha256,
                })
            })
            .collect();
        let report = serde_json::to_value(report).map_err(|e| e.to_string())?;
        out(&canonical_json(&json!({
            "inputs": inputs,
            "kind": kind,
            "report": report,
            "schema": AUDIT_SCHEMA,
        })))?;
    } else {
        let mut text = format!("{AUDIT_SCHEMA} {kind}\n");
        for input in inputs {
            text.push_str(&format!(
                "{:<10} root_sha256 {}\n{:<10} file_sha256 {}\n",
                input.role, input.root_sha256, "", input.file_sha256
            ));
        }
        text.push_str(&report.to_string());
        out(&text)?;
    }
    Ok(Outcome::Same)
}

fn top(parsed: &args::Parsed) -> Result<Option<usize>, String> {
    parsed
        .value("--top")
        .map(|t| args::usize_value("--top", t, MAX_TOP_K))
        .transpose()
}

fn max_listed(parsed: &args::Parsed) -> Result<Option<usize>, String> {
    parsed
        .value("--max-listed")
        .map(|t| args::usize_value("--max-listed", t, MAX_LISTED))
        .transpose()
}

fn delta(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &["--top", "--max-listed"],
        repeated: &[],
        switches: &["--json"],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [base_path, candidate_path] = parsed.exact::<2>(USAGE)?;
    let mut options = DeltaOptions::new();
    if let Some(n) = top(&parsed)? {
        options = options.with_top_k(n);
    }
    if let Some(n) = max_listed(&parsed)? {
        options = options.with_max_listed(n);
    }
    let base = open(base_path)?;
    let candidate = open(candidate_path)?;
    let inputs = [
        identify("base", base_path, &base)?,
        identify("candidate", candidate_path, &candidate)?,
    ];
    let report = selvedge_audit::delta(&base, &candidate, &options).map_err(|e| e.to_string())?;
    emit("delta", &inputs, &report, parsed.switch("--json"))
}

fn adapter(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &["--top"],
        repeated: &[],
        switches: &["--json"],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    let [path] = parsed.exact::<1>(USAGE)?;
    let mut options = AdapterOptions::new();
    if let Some(n) = top(&parsed)? {
        options = options.with_top_k(n);
    }
    let file = open(path)?;
    let inputs = [identify("adapter", path, &file)?];
    let report = selvedge_audit::adapter_summary(&file, &options).map_err(|e| e.to_string())?;
    emit("adapter", &inputs, &report, parsed.switch("--json"))
}

/// Parses `LABEL:[GATE]:UP:DOWN` or `LABEL:UP:DOWN`.
fn ffn(text: &str) -> Result<FfnTensors, String> {
    let parts: Vec<&str> = text.split(':').collect();
    let (label, gate, up, down) = match parts.as_slice() {
        [label, gate, up, down] => (*label, (!gate.is_empty()).then_some(*gate), *up, *down),
        [label, up, down] => (*label, None, *up, *down),
        _ => {
            return Err(format!(
                "--ffn {text:?}: expected LABEL:GATE:UP:DOWN, LABEL::UP:DOWN or LABEL:UP:DOWN"
            ))
        }
    };
    if label.is_empty() || up.is_empty() || down.is_empty() {
        return Err(format!(
            "--ffn {text:?}: the label, up and down names must not be empty"
        ));
    }
    Ok(FfnTensors {
        label: label.to_string(),
        gate: gate.map(str::to_string),
        up: up.to_string(),
        down: down.to_string(),
    })
}

fn blocks(text: &str) -> Result<BlockSelection, String> {
    match text {
        "all" => Ok(BlockSelection::All),
        "last" => Ok(BlockSelection::Last),
        list => Ok(BlockSelection::Blocks(args::u64_list("--blocks", list)?)),
    }
}

/// The block number of a llama.cpp feed-forward tensor name.
fn ffn_block(name: &str) -> Option<&str> {
    let rest = name.strip_prefix("blk.")?;
    let (number, role) = rest.split_once('.')?;
    let ffn = matches!(
        role,
        "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight"
    );
    (ffn && !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit())).then_some(number)
}

/// An upper bound on the number of blocks a selection censuses.
fn selected_blocks(file: &TensorFile, selection: &BlockSelection) -> u64 {
    let count = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    match selection {
        BlockSelection::Explicit(sets) => count(sets.len()),
        BlockSelection::Blocks(list) => count(list.iter().collect::<BTreeSet<_>>().len()),
        _ => {
            let found: BTreeSet<&str> = file
                .tensors()
                .iter()
                .filter_map(|t| ffn_block(&t.name))
                .collect();
            match selection {
                BlockSelection::Last => count(found.len().min(1)),
                _ => count(found.len()),
            }
        }
    }
}

fn census(rest: &[String]) -> CliResult {
    let spec = Spec {
        values: &[
            "--blocks",
            "--top",
            "--max-listed",
            "--align",
            "--candidates",
            "--max-candidates",
            "--threads",
        ],
        repeated: &["--ffn"],
        switches: &["--json"],
    };
    let parsed = args::parse(rest, &spec, USAGE)?;
    parsed.exclusive("--blocks", "--ffn")?;
    for dependent in ["--candidates", "--max-candidates", "--threads"] {
        parsed.requires(dependent, "--align")?;
    }
    let [path] = parsed.exact::<1>(USAGE)?;
    let mut options = CensusOptions::new();
    if let Some(text) = parsed.value("--blocks") {
        options = options.with_blocks(blocks(text)?);
    }
    let sets = parsed
        .all("--ffn")
        .iter()
        .map(|t| ffn(t))
        .collect::<Result<Vec<_>, _>>()?;
    if !sets.is_empty() {
        options = options.with_blocks(BlockSelection::Explicit(sets));
    }
    if let Some(n) = top(&parsed)? {
        options = options.with_top_k(n);
    }
    if let Some(n) = max_listed(&parsed)? {
        options = options.with_max_listed(n);
    }
    let file = open(path)?;
    if let Some(embedding) = parsed.value("--align") {
        let alignment = alignment(&parsed, &file, embedding, &options)?;
        options = options.with_alignment(alignment);
    }
    let inputs = [identify("file", path, &file)?];
    let report = selvedge_audit::census(&file, &options).map_err(|e| e.to_string())?;
    emit("census", &inputs, &report, parsed.switch("--json"))
}

/// Builds the alignment options, prints the estimated cost and refuses a
/// run above the budget unless `--max-candidates` was given.
fn alignment(
    parsed: &args::Parsed,
    file: &TensorFile,
    embedding: &str,
    options: &CensusOptions,
) -> Result<AlignmentOptions, String> {
    let table = file
        .tensor(embedding)
        .ok_or_else(|| format!("--align: tensor {embedding:?} is not in the file"))?;
    let (vocabulary, width) = table
        .rows()
        .zip(table.cols())
        .ok_or_else(|| format!("--align: tensor {embedding:?} is not a 2-D matrix"))?;
    let candidates = match parsed.value("--candidates") {
        None | Some("leaders") => Candidates::Leaders,
        Some(list) => Candidates::Neurons(args::u64_list("--candidates", list)?),
    };
    let max_candidates = match parsed.value("--max-candidates") {
        Some(text) => args::usize_value("--max-candidates", text, MAX_ALIGNMENT_CANDIDATES)?,
        None => AlignmentOptions::new(embedding).max_candidates,
    };
    let threads = parsed
        .value("--threads")
        .map(|t| args::usize_value("--threads", t, MAX_THREADS))
        .transpose()?
        .unwrap_or(0);
    let wanted = match &candidates {
        Candidates::Neurons(list) => {
            u64::try_from(list.iter().collect::<BTreeSet<_>>().len()).unwrap_or(u64::MAX)
        }
        _ => u64::try_from(options.top_k.min(MAX_TOP_K))
            .unwrap_or(u64::MAX)
            .saturating_mul(SCORES),
    };
    let plan = Plan {
        blocks: selected_blocks(file, &options.blocks),
        wanted,
        max_candidates: u64::try_from(max_candidates).unwrap_or(u64::MAX),
        vocabulary,
        width,
    };
    let lines = plan.check(parsed.given("--max-candidates"))?;
    for line in lines {
        note(&line);
    }
    Ok(AlignmentOptions::new(embedding)
        .with_candidates(candidates)
        .with_max_candidates(max_candidates)
        .with_threads(threads))
}

/// The estimate an `--align` run is judged on before it starts.
struct Plan {
    /// Upper bound on the blocks censused.
    blocks: u64,
    /// Candidates asked for per block (listed, or leaders at most).
    wanted: u64,
    /// The per-block candidate cap.
    max_candidates: u64,
    /// Rows of the embedding.
    vocabulary: u64,
    /// Columns of the embedding.
    width: u64,
}

impl Plan {
    /// The stderr lines to print, or the refusal: a run estimated above
    /// [`ALIGN_BUDGET`] is refused unless the caller set the candidate cap
    /// explicitly, which accepts whatever cost it implies.
    fn check(&self, explicit_cap: bool) -> Result<Vec<String>, String> {
        let per_block = self.wanted.min(self.max_candidates);
        let cost =
            alignment_cost(per_block, self.vocabulary, self.width).saturating_mul(self.blocks);
        let mut lines = vec![format!(
            "alignment cost: up to {cost} multiply-adds ({} block(s) x {per_block} candidates \
             x {} rows x {} columns)",
            self.blocks, self.vocabulary, self.width
        )];
        if self.wanted > self.max_candidates {
            lines.push(format!(
                "comparing at most {per_block} of up to {} candidates per block; \
                 raise --max-candidates to compare more",
                self.wanted
            ));
        }
        if cost > ALIGN_BUDGET && !explicit_cap {
            return Err(format!(
                "{}\n--align: the estimated cost is above the default budget of {ALIGN_BUDGET} \
                 multiply-adds; pass --max-candidates to accept it, or select fewer blocks or \
                 candidates",
                lines.join("\n")
            ));
        }
        Ok(lines)
    }
}

#[cfg(test)]
mod tests {
    use super::{Plan, ALIGN_BUDGET};

    /// 64 leaders of each of 60 blocks against a 152,000 x 5,120 embedding:
    /// about 3 x 10^12 multiply-adds.
    fn large(max_candidates: u64) -> Plan {
        Plan {
            blocks: 60,
            wanted: 64,
            max_candidates,
            vocabulary: 152_000,
            width: 5_120,
        }
    }

    #[test]
    fn a_run_over_the_budget_is_refused_unless_the_cap_is_explicit() {
        let refused = large(64).check(false);
        assert!(
            matches!(&refused, Err(message) if message.contains("above the default budget")
                && message.starts_with("alignment cost: up to 2988441600000 multiply-adds")),
            "{refused:?}"
        );
        let accepted = large(64).check(true);
        assert!(
            matches!(&accepted, Ok(lines) if lines.len() == 1),
            "{accepted:?}"
        );
    }

    #[test]
    fn a_run_within_the_budget_needs_no_flag_and_a_capped_list_is_reported() {
        let small = Plan {
            blocks: 1,
            wanted: 8,
            max_candidates: 2,
            vocabulary: 5,
            width: 2,
        };
        let lines = small.check(false);
        assert!(
            matches!(&lines, Ok(lines) if lines.len() == 2
                && lines.get(1).is_some_and(|l| l.starts_with("comparing at most 2 of up to 8 candidates"))),
            "{lines:?}"
        );
        let at_budget = Plan {
            blocks: 1,
            wanted: 1,
            max_candidates: 64,
            vocabulary: ALIGN_BUDGET,
            width: 1,
        };
        assert!(at_budget.check(false).is_ok());
        let over = Plan {
            vocabulary: ALIGN_BUDGET.saturating_add(1),
            ..at_budget
        };
        assert!(over.check(false).is_err());
    }
}
