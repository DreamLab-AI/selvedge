//! Validated strings: digests, operation ids, reviewer names, evidence
//! labels and notes, and case ids.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::Error;

/// A SHA-256 digest written as exactly 64 lowercase hexadecimal digits.
///
/// Every file identity in a ledger or receipt is a manifest's
/// `root_sha256` held in this type; it is also used for the digests of
/// patch documents, evidence and panels.
///
/// ```
/// use selvedge_ledger::Digest;
///
/// let d = Digest::of(b"abc");
/// assert_eq!(d.as_str(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
/// assert_eq!(d.as_str().parse::<Digest>()?, d);
/// assert!("BA7816BF".parse::<Digest>().is_err());
/// # Ok::<(), selvedge_ledger::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Digest(String);

impl Digest {
    /// Parses a digest, refusing anything that is not 64 lowercase hex digits.
    ///
    /// # Errors
    ///
    /// [`Error::Text`] naming the problem.
    pub fn parse(text: &str) -> Result<Self, Error> {
        if text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            Ok(Self(text.to_owned()))
        } else {
            Err(Error::Text {
                what: "digest",
                reason: "must be exactly 64 lowercase hexadecimal digits",
            })
        }
    }

    /// SHA-256 of `bytes`, computed with `selvedge_tensor::sha256_hex`.
    #[must_use]
    pub fn of(bytes: &[u8]) -> Self {
        Self(selvedge_tensor::sha256_hex(bytes))
    }

    /// The 64 hex digits.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for Digest {
    type Err = Error;
    fn from_str(text: &str) -> Result<Self, Error> {
        Self::parse(text)
    }
}

impl TryFrom<String> for Digest {
    type Error = Error;
    fn try_from(text: String) -> Result<Self, Error> {
        Self::parse(&text)
    }
}

impl From<Digest> for String {
    fn from(digest: Digest) -> Self {
        digest.0
    }
}

/// Whether `c` is refused in free text: C0 and C1 controls, DEL, and a
/// fixed list of invisible format characters (bidirectional controls,
/// zero-width characters, line and paragraph separators, the byte order
/// mark and interlinear annotation marks).
///
/// The list is fixed rather than taken from a Unicode table, so the same
/// text is accepted by every build of every implementation.
pub(crate) fn is_forbidden(c: char) -> bool {
    matches!(
        c,
        '\u{0}'..='\u{1f}'
            | '\u{7f}'..='\u{9f}'
            | '\u{61c}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{feff}'
            | '\u{fff9}'..='\u{fffb}'
    )
}

/// Checks free text: non-empty, not only whitespace, at most `max` bytes,
/// and free of the characters [`is_forbidden`] refuses.
fn check_text(text: &str, what: &'static str, max: usize) -> Result<(), Error> {
    let fail = |reason| Err(Error::Text { what, reason });
    if text.trim().is_empty() {
        return fail("must not be empty or only whitespace");
    }
    if text.len() > max {
        return fail("is longer than its limit");
    }
    if text.chars().any(is_forbidden) {
        return fail("must not contain control or invisible format characters");
    }
    Ok(())
}

macro_rules! text_type {
    (
        $(#[$doc:meta])*
        $name:ident, $what:literal, $max:path
    ) => {
        $(#[$doc])*
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(try_from = "String", into = "String")]
        pub struct $name(String);

        impl $name {
            /// Validates and wraps `text`.
            ///
            /// # Errors
            ///
            /// [`Error::Text`] if the text is empty or only whitespace,
            /// longer than its limit, or contains a control or invisible
            /// format character.
            pub fn new(text: &str) -> Result<Self, Error> {
                check_text(text, $what, $max)?;
                Ok(Self(text.to_owned()))
            }

            /// The text.
            #[must_use]
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl fmt::Display for $name {
            /// Writes the text escaped for a terminal.
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&selvedge_tensor::escape_for_terminal(&self.0))
            }
        }

        impl FromStr for $name {
            type Err = Error;
            fn from_str(text: &str) -> Result<Self, Error> {
                Self::new(text)
            }
        }

        impl TryFrom<String> for $name {
            type Error = Error;
            fn try_from(text: String) -> Result<Self, Error> {
                check_text(&text, $what, $max)?;
                Ok(Self(text))
            }
        }

        impl From<$name> for String {
            fn from(value: $name) -> Self {
                value.0
            }
        }
    };
}

text_type! {
    /// A caller-chosen identifier that makes a write idempotent.
    ///
    /// At most [`crate::MAX_OPERATION_ID_BYTES`] bytes, not blank, with no
    /// control or invisible format character. `Display` escapes the text
    /// for a terminal.
    ///
    /// ```
    /// use selvedge_ledger::OperationId;
    /// assert!(OperationId::new("promote-2026-11-30-a").is_ok());
    /// assert!(OperationId::new("  ").is_err());
    /// assert!(OperationId::new("a\u{1b}[2J").is_err());
    /// ```
    OperationId, "operation id", crate::MAX_OPERATION_ID_BYTES
}

text_type! {
    /// The name of whoever reviewed and recorded a change.
    ///
    /// A label, not an authenticated identity: the ledger is unsigned. At
    /// most [`crate::MAX_REVIEWER_BYTES`] bytes, not blank, with no control
    /// or invisible format character.
    ///
    /// ```
    /// use selvedge_ledger::Reviewer;
    /// assert!(Reviewer::new("A. Reviewer").is_ok());
    /// assert!(Reviewer::new("").is_err());
    /// ```
    Reviewer, "reviewer", crate::MAX_REVIEWER_BYTES
}

text_type! {
    /// A short free-text note on an evidence item.
    ///
    /// At most [`crate::MAX_NOTE_BYTES`] bytes, not blank, with no control
    /// or invisible format character (so no line breaks).
    Note, "note", crate::MAX_NOTE_BYTES
}

text_type! {
    /// The identifier of one case in a panel.
    ///
    /// At most [`crate::MAX_CASE_ID_BYTES`] bytes, not blank, with no
    /// control or invisible format character.
    CaseId, "case id", crate::MAX_CASE_ID_BYTES
}

/// The label saying what an evidence item is, such as `manifest-diff`.
///
/// One to [`crate::MAX_EVIDENCE_KIND_BYTES`] bytes of lowercase ASCII
/// letters, digits, `.`, `_` and `-`, starting with a letter or digit. The
/// ledger attaches no meaning to the label.
///
/// ```
/// use selvedge_ledger::EvidenceKind;
/// assert!(EvidenceKind::new("eval-log").is_ok());
/// assert!(EvidenceKind::new("Eval Log").is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct EvidenceKind(String);

impl EvidenceKind {
    /// Validates and wraps a label.
    ///
    /// # Errors
    ///
    /// [`Error::Text`] if the label is empty, too long, or uses a character
    /// outside `a`-`z`, `0`-`9`, `.`, `_`, `-`, or does not start with a
    /// letter or digit.
    pub fn new(text: &str) -> Result<Self, Error> {
        let fail = |reason| {
            Err(Error::Text {
                what: "evidence kind",
                reason,
            })
        };
        let Some(first) = text.bytes().next() else {
            return fail("must not be empty");
        };
        if text.len() > crate::MAX_EVIDENCE_KIND_BYTES {
            return fail("is longer than its limit");
        }
        if !first.is_ascii_lowercase() && !first.is_ascii_digit() {
            return fail("must start with a lowercase letter or digit");
        }
        if !text.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
        }) {
            return fail("may hold only a-z, 0-9, '.', '_' and '-'");
        }
        Ok(Self(text.to_owned()))
    }

    /// The label.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for EvidenceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for EvidenceKind {
    type Err = Error;
    fn from_str(text: &str) -> Result<Self, Error> {
        Self::new(text)
    }
}

impl TryFrom<String> for EvidenceKind {
    type Error = Error;
    fn try_from(text: String) -> Result<Self, Error> {
        Self::new(&text)
    }
}

impl From<EvidenceKind> for String {
    fn from(value: EvidenceKind) -> Self {
        value.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forbidden_characters_are_refused_everywhere() {
        for bad in [
            "a\u{0}",
            "\u{7f}",
            "x\u{85}",
            "\u{202e}abc",
            "a\u{200b}b",
            "\u{feff}x",
            "a\nb",
            "a\tb",
        ] {
            assert!(OperationId::new(bad).is_err(), "{bad:?}");
            assert!(Reviewer::new(bad).is_err(), "{bad:?}");
            assert!(Note::new(bad).is_err(), "{bad:?}");
            assert!(CaseId::new(bad).is_err(), "{bad:?}");
        }
        for good in [
            "r\u{e9}viewer",
            "a \"quoted\" name",
            "C:\\path",
            "\u{1f600}",
        ] {
            assert!(Reviewer::new(good).is_ok(), "{good:?}");
        }
    }

    #[test]
    fn length_caps_are_in_bytes() {
        let at = "x".repeat(crate::MAX_OPERATION_ID_BYTES);
        assert!(OperationId::new(&at).is_ok());
        assert!(OperationId::new(&format!("{at}x")).is_err());
        let wide = "\u{e9}".repeat(crate::MAX_OPERATION_ID_BYTES / 2 + 1);
        assert!(OperationId::new(&wide).is_err());
    }

    #[test]
    fn deserialisation_validates() {
        let ok: Result<Reviewer, _> = serde_json::from_str("\"name\"");
        assert!(ok.is_ok());
        let bad: Result<Reviewer, _> = serde_json::from_str("\"\\u0007\"");
        assert!(bad.is_err());
        let digest: Result<Digest, _> = serde_json::from_str("\"abc\"");
        assert!(digest.is_err());
    }
}
