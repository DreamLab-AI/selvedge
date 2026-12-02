//! Validated strings: SHA-256 digests and free-text labels.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::{Error, MAX_LABEL_BYTES};

/// A SHA-256 digest written as exactly 64 lowercase hexadecimal digits.
///
/// ```
/// use selvedge_envelope::Sha256;
///
/// let d = Sha256::of(b"abc");
/// assert_eq!(d.as_str(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
/// assert_eq!(d.as_str().parse::<Sha256>()?, d);
/// assert!("BA7816BF".parse::<Sha256>().is_err());
/// # Ok::<(), selvedge_envelope::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Sha256(String);

impl Sha256 {
    /// Parses a digest, refusing anything that is not 64 lowercase hex
    /// digits.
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

impl fmt::Display for Sha256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for Sha256 {
    type Err = Error;
    fn from_str(text: &str) -> Result<Self, Error> {
        Self::parse(text)
    }
}

impl TryFrom<String> for Sha256 {
    type Error = Error;
    fn try_from(text: String) -> Result<Self, Error> {
        Self::parse(&text)
    }
}

impl From<Sha256> for String {
    fn from(digest: Sha256) -> Self {
        digest.0
    }
}

/// Whether `c` is refused in free text: the same fixed list as the ledger
/// specification, section 2 (C0 and C1 controls, DEL, bidirectional
/// controls, zero-width characters, line and paragraph separators, the
/// byte order mark and interlinear annotation marks).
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

/// Free text in a record: not empty, not only whitespace, at most
/// [`MAX_LABEL_BYTES`] bytes, and free of control and invisible format
/// characters.
///
/// ```
/// use selvedge_envelope::Label;
///
/// assert_eq!(Label::new("NVIDIA RTX A6000")?.as_str(), "NVIDIA RTX A6000");
/// assert!(Label::new("  ").is_err());
/// assert!(Label::new("a\u{202e}b").is_err());
/// # Ok::<(), selvedge_envelope::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Label(String);

impl Label {
    /// Validates a label.
    ///
    /// # Errors
    ///
    /// [`Error::Text`] naming the problem.
    pub fn new(text: impl Into<String>) -> Result<Self, Error> {
        let text = text.into();
        let fail = |reason| {
            Err(Error::Text {
                what: "label",
                reason,
            })
        };
        if text.trim().is_empty() {
            return fail("must not be empty or only whitespace");
        }
        if text.len() > MAX_LABEL_BYTES {
            return fail("is longer than 256 bytes");
        }
        if text.chars().any(is_forbidden) {
            return fail("must not contain control or invisible format characters");
        }
        Ok(Self(text))
    }

    /// The text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Label {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&selvedge_tensor::escape_for_terminal(&self.0))
    }
}

impl TryFrom<String> for Label {
    type Error = Error;
    fn try_from(text: String) -> Result<Self, Error> {
        Self::new(text)
    }
}

impl From<Label> for String {
    fn from(label: Label) -> Self {
        label.0
    }
}

/// Checks a free-form key of a device record's `extra` member: 1 to
/// [`crate::MAX_EXTRA_KEY_BYTES`] bytes of `a`-`z`, `0`-`9`, `.`, `_` and
/// `-`, starting with a letter or digit.
pub(crate) fn check_extra_key(key: &str) -> Result<(), Error> {
    let ok = !key.is_empty()
        && key.len() <= crate::MAX_EXTRA_KEY_BYTES
        && key.bytes().enumerate().all(|(i, b)| match b {
            b'a'..=b'z' | b'0'..=b'9' => true,
            b'.' | b'_' | b'-' => i > 0,
            _ => false,
        });
    if ok {
        Ok(())
    } else {
        Err(Error::Text {
            what: "device extra key",
            reason: "must be 1 to 64 bytes of a-z, 0-9, '.', '_' or '-', starting with a letter or digit",
        })
    }
}
