//! A deterministic toy engine for resume-equivalence tests.
//!
//! The generator is a hash chain over the token history: each token, prompt
//! or sampled, is folded into a 32-byte state with SHA-256, and the next
//! sampled token is the first byte of that state. Output therefore depends
//! on the whole history, so a restore that loses or reorders any of it
//! changes every later token. The sequence state can be saved to bytes and
//! restored from them, as an engine saves and restores a sequence.
//!
//! The toy has no model, no text and no vocabulary beyond the 256 byte
//! values. It exists to test the controller's halt, checkpoint, restore and
//! continue path, not to say anything about a real engine.

use sha2::{Digest as _, Sha256};

use crate::Error;
use selvedge_ledger::Digest;

const MAGIC: &[u8; 8] = b"SIMSEQ1\n";

/// One sequence on the toy engine.
///
/// ```
/// use selvedge_watch::SimSequence;
///
/// // The uninterrupted stream.
/// let mut straight = SimSequence::new(7);
/// straight.feed_prompt(b"hello");
/// let expected: Vec<u8> = (0..16).map(|_| straight.step()).collect();
///
/// // The same stream, halted after the prompt and again after 5 tokens.
/// let mut seq = SimSequence::new(7);
/// seq.feed_prompt(b"hello");
/// let mut seq = SimSequence::restore(&seq.save())?;
/// for _ in 0..5 { seq.step(); }
/// let mut seq = SimSequence::restore(&seq.save())?;
/// for _ in 5..16 { seq.step(); }
/// assert_eq!(seq.generated(), expected.as_slice());
/// # Ok::<(), selvedge_watch::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SimSequence {
    state: [u8; 32],
    position: u64,
    prompt_len: u64,
    generated: Vec<u8>,
}

fn fold(state: &[u8; 32], token: u8) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(state);
    hasher.update([token]);
    hasher.finalize().into()
}

impl SimSequence {
    /// A new sequence whose chain starts from `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            state: Sha256::digest(seed.to_le_bytes()).into(),
            position: 0,
            prompt_len: 0,
            generated: Vec::new(),
        }
    }

    /// Folds prompt tokens into the state.
    pub fn feed_prompt(&mut self, tokens: &[u8]) {
        for token in tokens {
            self.state = fold(&self.state, *token);
            self.position = self.position.saturating_add(1);
            self.prompt_len = self.prompt_len.saturating_add(1);
        }
    }

    /// Samples the next token greedily, folds it in and returns it.
    pub fn step(&mut self) -> u8 {
        let token = self.state.first().copied().unwrap_or(0);
        self.state = fold(&self.state, token);
        self.position = self.position.saturating_add(1);
        self.generated.push(token);
        token
    }

    /// The tokens sampled so far.
    #[must_use]
    pub fn generated(&self) -> &[u8] {
        &self.generated
    }

    /// Tokens consumed so far, prompt and sampled.
    #[must_use]
    pub fn position(&self) -> u64 {
        self.position
    }

    /// Prompt tokens consumed so far.
    #[must_use]
    pub fn prompt_len(&self) -> u64 {
        self.prompt_len
    }

    /// A toy alarm flag that is set for about `per_1000` of every 1,000
    /// states, taken from the current state. It is a function of the history,
    /// so an interrupted and an uninterrupted run raise the same flags.
    #[must_use]
    pub fn alarm(&self, per_1000: u16) -> bool {
        let hi = u16::from(self.state.get(1).copied().unwrap_or(0));
        let lo = u16::from(self.state.get(2).copied().unwrap_or(0));
        (hi << 8 | lo) % 1000 < per_1000
    }

    /// The sequence state as bytes: what a checkpoint holds.
    #[must_use]
    pub fn save(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.generated.len().saturating_add(64));
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.state);
        out.extend_from_slice(&self.position.to_le_bytes());
        out.extend_from_slice(&self.prompt_len.to_le_bytes());
        out.extend_from_slice(
            &u64::try_from(self.generated.len())
                .unwrap_or(u64::MAX)
                .to_le_bytes(),
        );
        out.extend_from_slice(&self.generated);
        out
    }

    /// Restores a sequence from [`SimSequence::save`] bytes.
    ///
    /// # Errors
    ///
    /// [`Error::Document`] if the bytes are not a checkpoint of this toy.
    pub fn restore(bytes: &[u8]) -> Result<Self, Error> {
        let bad = || Error::Document("not a simulated sequence checkpoint".to_string());
        let rest = bytes.strip_prefix(MAGIC).ok_or_else(bad)?;
        let (state, rest) = rest.split_at_checked(32).ok_or_else(bad)?;
        let (position, rest) = take_u64(rest).ok_or_else(bad)?;
        let (prompt_len, rest) = take_u64(rest).ok_or_else(bad)?;
        let (count, rest) = take_u64(rest).ok_or_else(bad)?;
        if u64::try_from(rest.len()).ok() != Some(count) {
            return Err(bad());
        }
        Ok(Self {
            state: state.try_into().map_err(|_| bad())?,
            position,
            prompt_len,
            generated: rest.to_vec(),
        })
    }

    /// SHA-256 of [`SimSequence::save`], the digest a checkpoint is named by.
    #[must_use]
    pub fn checkpoint_digest(&self) -> Digest {
        Digest::of(&self.save())
    }
}

fn take_u64(bytes: &[u8]) -> Option<(u64, &[u8])> {
    let (head, rest) = bytes.split_at_checked(8)?;
    Some((u64::from_le_bytes(head.try_into().ok()?), rest))
}
