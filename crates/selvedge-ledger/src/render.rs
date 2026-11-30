//! Plain-text renderings for a terminal. Every string taken from a
//! document is escaped with `selvedge_tensor::escape_for_terminal`.

use std::fmt::Write;

use crate::entry::{Action, Entry, Gate};
use crate::ledger::Ledger;
use crate::receipt::Receipt;

impl Ledger {
    /// One line per entry, oldest first: revision, kind, the head after
    /// the entry, operation id and reviewer.
    ///
    /// ```
    /// use selvedge_ledger::{Digest, Ledger, OperationId, Reviewer};
    /// let ledger = Ledger::init(OperationId::new("op-0")?, Reviewer::new("r")?, Digest::of(b"m"))?;
    /// assert!(ledger.history_text().starts_with("     0  init      "));
    /// # Ok::<(), selvedge_ledger::Error>(())
    /// ```
    #[must_use]
    pub fn history_text(&self) -> String {
        let mut out = String::new();
        for entry in self.entries() {
            // Writing to a String never fails.
            let _ = writeln!(
                out,
                "{:>6}  {:<8}  {}  op {}  reviewer {}",
                entry.revision,
                entry.action.label(),
                entry.head_root(),
                entry.operation,
                entry.reviewer
            );
        }
        out
    }

    /// Every recorded field of entry `revision`, and its digest, one per
    /// line; `None` if the ledger does not reach it.
    #[must_use]
    pub fn entry_text(&self, revision: u64) -> Option<String> {
        let entry = self.entry(revision)?;
        let digest = self.entry_sha256(revision)?;
        Some(render_entry(entry, digest.as_str()))
    }
}

fn render_entry(entry: &Entry, digest: &str) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "revision     {}", entry.revision);
    let _ = writeln!(out, "kind         {}", entry.action.label());
    let _ = writeln!(out, "operation    {}", entry.operation);
    let _ = writeln!(out, "reviewer     {}", entry.reviewer);
    match &entry.action {
        Action::Init { root } => {
            let _ = writeln!(out, "root         {root}");
        }
        Action::Promote(promoted) => {
            let _ = writeln!(out, "base         {}", promoted.base_root);
            let _ = writeln!(out, "candidate    {}", promoted.candidate_root);
            match &promoted.patch_sha256 {
                Some(patch) => {
                    let _ = writeln!(out, "patch        {patch}");
                }
                None => {
                    let _ = writeln!(out, "patch        none");
                }
            }
            for item in &promoted.evidence {
                let _ = write!(out, "evidence     {} {}", item.kind, item.sha256);
                if let Some(note) = &item.note {
                    let _ = write!(out, "  {note}");
                }
                out.push('\n');
            }
            if let Some(check) = &promoted.receipt {
                let verdict = if check.passed { "pass" } else { "fail" };
                let gate = match check.gate {
                    Gate::Record => "recorded",
                    Gate::Require => "required",
                };
                let _ = writeln!(out, "receipt      {}", check.receipt.summary_text());
                let _ = writeln!(out, "policy       {}: {verdict} ({gate})", check.policy);
            }
        }
        Action::Rollback {
            base_root,
            target_revision,
            target_root,
        } => {
            let _ = writeln!(out, "base         {base_root}");
            let _ = writeln!(out, "target       revision {target_revision}");
            let _ = writeln!(out, "root         {target_root}");
        }
    }
    match &entry.previous_sha256 {
        Some(previous) => {
            let _ = writeln!(out, "previous     {previous}");
        }
        None => {
            let _ = writeln!(out, "previous     none");
        }
    }
    let _ = writeln!(out, "entry_sha256 {digest}");
    out
}

impl Receipt {
    /// The counts on one line, such as
    /// `cases 3: both_correct 1, fixed 1, regressed 1, both_wrong 0`.
    #[must_use]
    pub fn summary_text(&self) -> String {
        format!(
            "cases {}: both_correct {}, fixed {}, regressed {}, both_wrong {}",
            self.cases, self.both_correct, self.fixed, self.regressed, self.both_wrong
        )
    }
}
