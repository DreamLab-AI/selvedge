//! A strict parser for the options of the subcommands.
//!
//! Every subcommand declares the options it takes. Anything else is an
//! error: an unknown option, an option given twice that may be given once,
//! an option without its value, and a positional argument that starts with
//! `-`. Nothing is ignored and no later value silently wins.

use std::collections::{BTreeMap, BTreeSet};

/// The options one subcommand accepts.
pub struct Spec {
    /// Options that take one value and may appear once.
    pub values: &'static [&'static str],
    /// Options that take one value and may appear any number of times.
    pub repeated: &'static [&'static str],
    /// Options that take no value.
    pub switches: &'static [&'static str],
}

/// Parsed arguments.
pub struct Parsed {
    positional: Vec<String>,
    values: BTreeMap<&'static str, Vec<String>>,
    switches: BTreeSet<&'static str>,
}

/// The canonical spelling of an option.
fn canonical(flag: &str) -> &str {
    match flag {
        "--output" => "-o",
        other => other,
    }
}

/// Parses `args` against `spec`; `usage` is appended to usage errors.
pub fn parse(args: &[String], spec: &Spec, usage: &str) -> Result<Parsed, String> {
    let mut parsed = Parsed {
        positional: Vec::new(),
        values: BTreeMap::new(),
        switches: BTreeSet::new(),
    };
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if !arg.starts_with('-') {
            parsed.positional.push(arg.clone());
            continue;
        }
        let flag = canonical(arg);
        if let Some(&name) = spec.switches.iter().find(|s| **s == flag) {
            if !parsed.switches.insert(name) {
                return Err(format!("{name} given twice"));
            }
            continue;
        }
        let single = spec.values.iter().find(|s| **s == flag);
        let many = spec.repeated.iter().find(|s| **s == flag);
        let Some(&name) = single.or(many) else {
            return Err(format!("unknown option {arg:?}\n{usage}"));
        };
        let value = iter
            .next()
            .ok_or_else(|| format!("{name} needs a value\n{usage}"))?;
        let slot = parsed.values.entry(name).or_default();
        if single.is_some() && !slot.is_empty() {
            return Err(format!("{name} given twice"));
        }
        slot.push(value.clone());
    }
    Ok(parsed)
}

impl Parsed {
    /// The positional arguments, which must number exactly `N`.
    pub fn exact<const N: usize>(&self, usage: &str) -> Result<[&str; N], String> {
        let refs: Vec<&str> = self.positional.iter().map(String::as_str).collect();
        <[&str; N]>::try_from(refs).map_err(|_| usage.to_string())
    }

    /// The value of a single-valued option, if given.
    pub fn value(&self, name: &str) -> Option<&str> {
        self.values
            .get(name)
            .and_then(|v| v.first())
            .map(String::as_str)
    }

    /// The value of an option that must be given.
    pub fn required(&self, name: &str, usage: &str) -> Result<&str, String> {
        self.value(name)
            .ok_or_else(|| format!("{name} is required\n{usage}"))
    }

    /// Every value of a repeatable option, in the order given.
    pub fn all(&self, name: &str) -> &[String] {
        self.values.get(name).map_or(&[], Vec::as_slice)
    }

    /// Whether a switch was given.
    pub fn switch(&self, name: &str) -> bool {
        self.switches.contains(name)
    }

    /// Whether an option or switch was given at all.
    pub fn given(&self, name: &str) -> bool {
        self.values.contains_key(name) || self.switches.contains(name)
    }

    /// Fails if both `a` and `b` were given.
    pub fn exclusive(&self, a: &str, b: &str) -> Result<(), String> {
        if self.given(a) && self.given(b) {
            return Err(format!("{a} and {b} cannot be used together"));
        }
        Ok(())
    }

    /// Fails if `dependent` was given without `on`.
    pub fn requires(&self, dependent: &str, on: &str) -> Result<(), String> {
        if self.given(dependent) && !self.given(on) {
            return Err(format!("{dependent} needs {on}"));
        }
        Ok(())
    }
}

/// Parses a decimal `u64` given for `what`.
pub fn u64_value(what: &str, text: &str) -> Result<u64, String> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("{what}: {text:?} is not a whole number"));
    }
    text.parse()
        .map_err(|_| format!("{what}: {text:?} is too large"))
}

/// Parses a decimal `usize` no larger than `max`, given for `what`.
pub fn usize_value(what: &str, text: &str, max: usize) -> Result<usize, String> {
    let value = u64_value(what, text)?;
    match usize::try_from(value) {
        Ok(v) if v <= max => Ok(v),
        _ => Err(format!("{what}: {value} is above the limit of {max}")),
    }
}

/// Parses a comma-separated list of `u64`.
pub fn u64_list(what: &str, text: &str) -> Result<Vec<u64>, String> {
    text.split(',').map(|item| u64_value(what, item)).collect()
}
