//! A bounds-checked little-endian cursor over untrusted bytes.

use crate::{to_u64, Error, Result};

/// Reads forward through `data`, never past `data.len()`.
///
/// `window` is the readable prefix (for GGUF, the file capped at
/// [`crate::MAX_HEADER_BYTES`]); `file_len` is the real length, used to tell
/// a truncated file from an oversized header.
pub(crate) struct Cursor<'a> {
    window: &'a [u8],
    pos: usize,
    file_len: u64,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(window: &'a [u8], file_len: u64) -> Self {
        Self {
            window,
            pos: 0,
            file_len,
        }
    }

    /// Current absolute offset.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Bytes left in the window.
    pub(crate) fn remaining(&self) -> u64 {
        to_u64(self.window.len().saturating_sub(self.pos))
    }

    /// The error for a read of `needed` bytes that does not fit.
    fn short(&self, what: &'static str, needed: u64) -> Error {
        let offset = to_u64(self.pos);
        let window_len = to_u64(self.window.len());
        if window_len < self.file_len && offset.saturating_add(needed) > window_len {
            Error::Limit {
                what: "GGUF header and directory size",
                value: offset.saturating_add(needed),
                max: window_len,
            }
        } else {
            Error::Truncated {
                what,
                offset,
                needed,
            }
        }
    }

    /// Fails unless at least `needed` bytes remain, without consuming them.
    pub(crate) fn require(&self, what: &'static str, needed: u64) -> Result<()> {
        if needed <= self.remaining() {
            Ok(())
        } else {
            Err(self.short(what, needed))
        }
    }

    /// Takes the next `len` bytes.
    pub(crate) fn take(&mut self, what: &'static str, len: u64) -> Result<&'a [u8]> {
        self.require(what, len)?;
        let len = usize::try_from(len).map_err(|_| self.short(what, len))?;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| self.short(what, to_u64(len)))?;
        let bytes = self
            .window
            .get(self.pos..end)
            .ok_or_else(|| self.short(what, to_u64(len)))?;
        self.pos = end;
        Ok(bytes)
    }

    /// Takes exactly `N` bytes as an array.
    pub(crate) fn array<const N: usize>(&mut self, what: &'static str) -> Result<[u8; N]> {
        let bytes = self.take(what, to_u64(N))?;
        <[u8; N]>::try_from(bytes).map_err(|_| self.short(what, to_u64(N)))
    }

    pub(crate) fn u32(&mut self, what: &'static str) -> Result<u32> {
        self.array::<4>(what).map(u32::from_le_bytes)
    }

    pub(crate) fn u64(&mut self, what: &'static str) -> Result<u64> {
        self.array::<8>(what).map(u64::from_le_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_reads_fail_without_moving() {
        let data = [1u8, 0, 0, 0, 9];
        let mut cursor = Cursor::new(&data, 5);
        assert_eq!(cursor.u32("a").ok(), Some(1));
        assert!(matches!(
            cursor.u32("b"),
            Err(Error::Truncated { offset: 4, .. })
        ));
        assert_eq!(cursor.pos(), 4);
        assert!(cursor.take("c", u64::MAX).is_err());
    }

    #[test]
    fn running_out_of_window_before_file_is_a_limit() {
        let data = [0u8; 8];
        let mut cursor = Cursor::new(&data[..4], 8);
        assert!(matches!(cursor.u64("x"), Err(Error::Limit { .. })));
    }
}
