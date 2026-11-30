//! Accounting for the difference between two manifests with a patch.

use std::fmt;

use selvedge_tensor::{escape_for_terminal, Manifest};
use serde_json::Value;

use crate::{Patch, REFUSED_LINTS};

/// Which side of a patch a finding is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    /// The file the patch applies to.
    Base,
    /// The file the patch produces.
    Candidate,
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Side::Base => "base",
            Side::Candidate => "candidate",
        })
    }
}

/// One change between the manifests that the patch does not account for.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Finding {
    /// The manifest's root differs from the one the patch binds, or the
    /// root could not be computed (`manifest` is `None`).
    Root {
        /// Which manifest.
        side: Side,
        /// The root the patch binds.
        patch: String,
        /// The manifest's root.
        manifest: Option<String>,
    },
    /// The manifest's `file_sha256` differs from the patch's.
    FileDigest {
        /// Which manifest.
        side: Side,
        /// The digest the patch binds.
        patch: String,
        /// The manifest's digest.
        manifest: String,
    },
    /// A manifest member differs between base and candidate, outside the
    /// whole-file digest and the declared tensors' digests. `path` names the
    /// member, for example `tensors["w"].sha256` or `metadata`; the values
    /// are compact JSON, shortened if long, or `<absent>`.
    Member {
        /// The member.
        path: String,
        /// Its value in the base manifest.
        base: String,
        /// Its value in the candidate manifest.
        candidate: String,
    },
    /// A tensor the patch declares is missing from a manifest.
    TensorMissing {
        /// The tensor.
        name: String,
        /// The manifest it is missing from.
        side: Side,
    },
    /// A declared tensor has another dtype or shape in a manifest than the
    /// patch says, or a range runs past its length there.
    Declaration {
        /// The tensor.
        name: String,
        /// What disagrees.
        what: String,
    },
    /// A declared tensor's digest in a manifest differs from the patch's
    /// `before_sha256` (base) or `after_sha256` (candidate).
    TensorDigest {
        /// The tensor.
        name: String,
        /// Which manifest.
        side: Side,
        /// The digest the patch declares.
        patch: String,
        /// The manifest's digest.
        manifest: String,
    },
    /// A manifest carries a lint under which no patch is defined.
    RefusedLint {
        /// Which manifest.
        side: Side,
        /// The lint code.
        code: String,
    },
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let e = escape_for_terminal;
        match self {
            Finding::Root {
                side,
                patch,
                manifest: Some(manifest),
            } => write!(f, "{side} root is {manifest}, the patch binds {patch}"),
            Finding::Root {
                side,
                patch,
                manifest: None,
            } => write!(f, "{side} root cannot be computed; the patch binds {patch}"),
            Finding::FileDigest {
                side,
                patch,
                manifest,
            } => write!(
                f,
                "{side} file_sha256 is {manifest}, the patch binds {patch}"
            ),
            Finding::Member {
                path,
                base,
                candidate,
            } => write!(f, "{} differs: {} -> {}", e(path), e(base), e(candidate)),
            Finding::TensorMissing { name, side } => {
                write!(
                    f,
                    "declared tensor \"{}\" is not in the {side} manifest",
                    e(name)
                )
            }
            Finding::Declaration { name, what } => {
                write!(f, "declared tensor \"{}\": {}", e(name), e(what))
            }
            Finding::TensorDigest {
                name,
                side,
                patch,
                manifest,
            } => write!(
                f,
                "declared tensor \"{}\" has {side} digest {manifest}, the patch declares {patch}",
                e(name)
            ),
            Finding::RefusedLint { side, code } => {
                write!(f, "the {side} manifest carries the {} lint", e(code))
            }
        }
    }
}

/// The result of [`explain`]: the changes a patch does not account for.
///
/// [`Explanation::is_explained`] is true exactly when there are none.
#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use]
pub struct Explanation {
    findings: Vec<Finding>,
}

impl Explanation {
    /// Whether the patch accounts for the whole difference between the two
    /// manifests: there are no findings.
    #[must_use]
    pub fn is_explained(&self) -> bool {
        self.findings.is_empty()
    }

    /// Every unaccounted-for change, in a fixed order: roots and file
    /// digests, refused lints, declared tensors, then other members in
    /// manifest order.
    #[must_use]
    pub fn findings(&self) -> &[Finding] {
        &self.findings
    }
}

impl fmt::Display for Explanation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.findings.is_empty() {
            return writeln!(
                f,
                "explained: the difference is exactly the declared tensors"
            );
        }
        writeln!(f, "not explained: {} finding(s)", self.findings.len())?;
        for finding in &self.findings {
            writeln!(f, "  {finding}")?;
        }
        Ok(())
    }
}

/// Longest JSON value text shown in a [`Finding::Member`].
const MAX_SHOWN: usize = 120;

/// Decides, from manifests alone, whether the difference between the files
/// they describe is exactly what `patch` declares.
///
/// The explanation is clean only when all of these hold:
///
/// - each manifest's root, recomputed from its canonical text, and its
///   `file_sha256` equal the patch's base or candidate values;
/// - neither manifest carries `inferred-extent` or `unknown-type`;
/// - every declared tensor is in both manifests with the patch's dtype and
///   shape, its ranges fit its length, and its digest is the patch's
///   `before_sha256` in the base and `after_sha256` in the candidate;
/// - every other member of the two manifests is equal: format, version,
///   alignment, type table, lengths, structure digest, lints, every
///   metadata entry, every unclaimed region, every tensor's index, offset,
///   length and extent, and every undeclared tensor's digest.
///
/// Each manifest partitions its file into the structure, the tensors and
/// the unclaimed regions, each with its own digest, so when the manifests
/// describe their files, a byte that differs outside the declared tensors
/// changes a digest that must be equal and yields a finding: it is
/// impossible for the result to be explained then.
///
/// What it does not show:
///
/// - **That the manifests describe the files.** It reads manifests only;
///   pair it with `selvedge_tensor::verify` for each file.
/// - **That only the declared ranges changed within a declared tensor.**
///   Manifests carry one digest per tensor, so this checks the tensor's
///   before and after digests, not that the after-digest is the base tensor
///   with exactly the declared ranges replaced. [`crate::apply`] establishes
///   that, because it computes the candidate from the base bytes.
/// - **That the patch is authorised, or what the edit was meant to do.** A
///   patch is unsigned, and digests say nothing about intent or safety.
pub fn explain(base: &Manifest, candidate: &Manifest, patch: &Patch) -> Explanation {
    let mut findings = Vec::new();
    for (side, manifest, root, file) in [
        (
            Side::Base,
            base,
            patch.base_root(),
            patch.base_file_sha256(),
        ),
        (
            Side::Candidate,
            candidate,
            patch.candidate_root(),
            patch.candidate_file_sha256(),
        ),
    ] {
        let actual = manifest.root_sha256().ok();
        if actual.as_deref() != Some(root) {
            findings.push(Finding::Root {
                side,
                patch: root.to_string(),
                manifest: actual,
            });
        }
        if manifest.file_sha256 != file {
            findings.push(Finding::FileDigest {
                side,
                patch: file.to_string(),
                manifest: manifest.file_sha256.clone(),
            });
        }
    }
    for (side, manifest) in [(Side::Base, base), (Side::Candidate, candidate)] {
        for code in &manifest.lints {
            if REFUSED_LINTS.contains(&code.as_str()) {
                findings.push(Finding::RefusedLint {
                    side,
                    code: code.clone(),
                });
            }
        }
    }

    let (Ok(mut base_value), Ok(mut candidate_value)) =
        (serde_json::to_value(base), serde_json::to_value(candidate))
    else {
        findings.push(Finding::Member {
            path: "<manifest>".to_string(),
            base: "<not serialisable>".to_string(),
            candidate: "<not serialisable>".to_string(),
        });
        return Explanation { findings };
    };
    for value in [&mut base_value, &mut candidate_value] {
        if let Some(object) = value.as_object_mut() {
            object.remove("file_sha256");
        }
    }

    for (name, declared) in patch.tensors() {
        let present = [
            (Side::Base, base.tensors.get(name)),
            (Side::Candidate, candidate.tensors.get(name)),
        ];
        let mut both = true;
        for (side, digest) in present {
            let Some(digest) = digest else {
                findings.push(Finding::TensorMissing {
                    name: name.clone(),
                    side,
                });
                both = false;
                continue;
            };
            if digest.dtype != declared.dtype().label() || digest.shape != declared.shape() {
                findings.push(Finding::Declaration {
                    name: name.clone(),
                    what: format!(
                        "the patch says {} {:?}, the {side} manifest {} {:?}",
                        declared.dtype(),
                        declared.shape(),
                        digest.dtype,
                        digest.shape
                    ),
                });
            }
            if let Some(r) = declared.ranges().last() {
                if r.offset().saturating_add(r.len()) > digest.len {
                    findings.push(Finding::Declaration {
                        name: name.clone(),
                        what: format!(
                            "a range ends past its {} bytes in the {side} manifest",
                            digest.len
                        ),
                    });
                }
            }
            let expected = match side {
                Side::Base => declared.before_sha256(),
                Side::Candidate => declared.after_sha256(),
            };
            if digest.sha256 != expected {
                findings.push(Finding::TensorDigest {
                    name: name.clone(),
                    side,
                    patch: expected.to_string(),
                    manifest: digest.sha256.clone(),
                });
            }
        }
        for value in [&mut base_value, &mut candidate_value] {
            let Some(tensors) = value.get_mut("tensors").and_then(Value::as_object_mut) else {
                continue;
            };
            if both {
                if let Some(entry) = tensors.get_mut(name).and_then(Value::as_object_mut) {
                    entry.remove("sha256");
                }
            } else {
                // Reported as TensorMissing; do not report it twice.
                tensors.remove(name);
            }
        }
    }

    compare(&mut findings, String::new(), &base_value, &candidate_value);
    Explanation { findings }
}

/// Appends a [`Finding::Member`] for every leaf where `a` and `b` differ.
fn compare(findings: &mut Vec<Finding>, path: String, a: &Value, b: &Value) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let mut keys: Vec<&String> = x.keys().chain(y.keys()).collect();
            keys.sort_unstable();
            keys.dedup();
            for key in keys {
                let child = child_path(&path, key);
                match (x.get(key), y.get(key)) {
                    (Some(u), Some(v)) => compare(findings, child, u, v),
                    (u, v) => findings.push(Finding::Member {
                        path: child,
                        base: shown(u),
                        candidate: shown(v),
                    }),
                }
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (i, (u, v)) in x.iter().zip(y).enumerate() {
                compare(findings, format!("{path}[{i}]"), u, v);
            }
        }
        _ if a == b => {}
        _ => findings.push(Finding::Member {
            path: if path.is_empty() {
                "<manifest>".to_string()
            } else {
                path
            },
            base: shown(Some(a)),
            candidate: shown(Some(b)),
        }),
    }
}

/// Top-level members by name; names under `metadata` and `tensors` quoted.
fn child_path(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else if path == "metadata" || path == "tensors" {
        format!("{path}[{key:?}]")
    } else {
        format!("{path}.{key}")
    }
}

fn shown(value: Option<&Value>) -> String {
    let Some(value) = value else {
        return "<absent>".to_string();
    };
    let text = value.to_string();
    if text.chars().count() <= MAX_SHOWN {
        text
    } else {
        let cut: String = text.chars().take(MAX_SHOWN).collect();
        format!("{cut}...")
    }
}
