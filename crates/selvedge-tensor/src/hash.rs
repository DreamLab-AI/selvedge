//! The single hashing pass behind a manifest.
//!
//! The structure and the tiles after it cover the file exactly once, in
//! offset order. Each chunk is copied out of the file once; that one copy
//! feeds both the hasher of the region it belongs to and the whole-file
//! hasher, so every digest is of the same bytes even if the file changes
//! underneath. When threads can be spawned, the calling thread only reads
//! (taking any page faults, so disk reads overlap hashing) while one thread
//! hashes the whole file and another the regions; whichever thread cannot
//! be spawned has its work done on the calling thread instead.

use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Arc;
use std::thread::{Scope, ScopedJoinHandle};

use sha2::{Digest, Sha256};

use crate::{to_u64, Error, Result};

/// Bytes copied and hashed per step.
const CHUNK: u64 = 1 << 20;
/// Chunks queued for each hashing thread.
const DEPTH: usize = 8;

/// A run of bytes to digest, after the structure.
pub(crate) struct Tile {
    pub(crate) offset: u64,
    pub(crate) len: u64,
    /// Whether to report if every byte is zero.
    pub(crate) check_zero: bool,
}

/// The digest of one tile, and whether it is all zero (when asked).
pub(crate) struct Hashed {
    pub(crate) digest: [u8; 32],
    pub(crate) zero: bool,
}

/// Everything one pass produces.
pub(crate) struct Pass {
    /// SHA-256 of the whole file.
    pub(crate) file: [u8; 32],
    /// The structure bytes `[0, header_len)`, as read by this pass.
    pub(crate) structure: Vec<u8>,
    /// SHA-256 of `structure`.
    pub(crate) structure_digest: [u8; 32],
    /// One result per tile, in the order given.
    pub(crate) tiles: Vec<Hashed>,
}

/// How many threads the pass may use.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Threads {
    /// Hash everything on the calling thread.
    One,
    /// Hash on two more threads when they can be spawned.
    Pipelined,
}

/// Bytes handed to a hasher.
#[derive(Clone)]
enum Bytes<'a> {
    /// Borrowed from the structure copy, which outlives the pass.
    Borrowed(&'a [u8]),
    /// One copied chunk, shared by both hashers.
    Shared(Arc<Vec<u8>>),
}

impl Bytes<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::Shared(bytes) => bytes,
        }
    }
}

/// One step of the region stream: bytes of the current region, and whether
/// they end it.
struct Step<'a> {
    bytes: Bytes<'a>,
    check_zero: bool,
    last: bool,
}

const WORKER_GONE: Error = Error::Internal("a hashing thread stopped early");

/// Hashes consecutive regions; region boundaries come with the bytes.
#[derive(Default)]
struct Regions {
    hasher: Sha256,
    zero: bool,
    started: bool,
    done: Vec<Hashed>,
}

impl Regions {
    fn step(&mut self, step: &Step<'_>) {
        if !self.started {
            self.started = true;
            self.zero = step.check_zero;
        }
        let bytes = step.bytes.as_slice();
        self.hasher.update(bytes);
        if self.zero {
            self.zero = bytes.iter().all(|&b| b == 0);
        }
        if step.last {
            let hasher = std::mem::take(&mut self.hasher);
            self.done.push(Hashed {
                digest: hasher.finalize().into(),
                zero: self.zero,
            });
            self.started = false;
        }
    }
}

/// Where one stream of hashing happens.
enum Sink<'a, T, S> {
    Local(S),
    Remote(SyncSender<T>, ScopedJoinHandle<'a, S>),
}

fn spawn<'scope, T, S, F>(
    scope: &'scope Scope<'scope, '_>,
    name: &str,
    threads: Threads,
    work: F,
    local: S,
) -> Sink<'scope, T, S>
where
    T: Send + 'scope,
    S: Send + 'scope,
    F: FnOnce(Receiver<T>) -> S + Send + 'scope,
{
    if threads == Threads::One {
        return Sink::Local(local);
    }
    let (sender, receiver) = sync_channel::<T>(DEPTH);
    match std::thread::Builder::new()
        .name(name.to_string())
        .spawn_scoped(scope, move || work(receiver))
    {
        Ok(handle) => Sink::Remote(sender, handle),
        // The spawn was refused (a thread limit, say): work locally.
        Err(_) => Sink::Local(local),
    }
}

impl<T, S> Sink<'_, T, S> {
    fn feed(&mut self, item: T, local: impl FnOnce(&mut S, T)) -> Result<()> {
        match self {
            Self::Local(state) => {
                local(state, item);
                Ok(())
            }
            Self::Remote(sender, _) => sender.send(item).map_err(|_| WORKER_GONE),
        }
    }

    fn finish(self) -> S {
        match self {
            Self::Local(state) => state,
            Self::Remote(sender, handle) => {
                // Closing the channel lets the thread finish.
                drop(sender);
                match handle.join() {
                    Ok(state) => state,
                    // A hashing thread's panic is a bug in this crate.
                    Err(payload) => std::panic::resume_unwind(payload),
                }
            }
        }
    }
}

fn new_chunk(source: &[u8]) -> Result<Arc<Vec<u8>>> {
    let mut chunk = Vec::new();
    chunk
        .try_reserve_exact(source.len())
        .map_err(|_| Error::Allocation(to_u64(source.len())))?;
    chunk.extend_from_slice(source);
    Ok(Arc::new(chunk))
}

/// Checks that `header_len` followed by `tiles` covers `[0, file_len)`
/// exactly, in order.
fn check_tiling(header_len: u64, tiles: &[Tile], file_len: u64) -> Result<()> {
    let mut cursor = header_len;
    for tile in tiles {
        if tile.offset != cursor || tile.len == 0 {
            return Err(Error::Internal("the regions do not tile the file"));
        }
        cursor = cursor
            .checked_add(tile.len)
            .ok_or(Error::Internal("a tile end overflows"))?;
    }
    if cursor == file_len {
        Ok(())
    } else {
        Err(Error::Internal(
            "the regions do not reach the end of the file",
        ))
    }
}

/// Reads every tile once, feeding each copied chunk to both sinks.
fn walk<'a>(
    bytes: &[u8],
    structure: &'a [u8],
    tiles: &[Tile],
    whole: &mut Sink<'_, Bytes<'a>, Sha256>,
    regions: &mut Sink<'_, Step<'a>, Regions>,
) -> Result<()> {
    let structure_bytes = Bytes::Borrowed(structure);
    whole.feed(structure_bytes.clone(), |h, b| h.update(b.as_slice()))?;
    let structure_step = Step {
        bytes: structure_bytes,
        check_zero: false,
        last: true,
    };
    regions.feed(structure_step, |r, s| r.step(&s))?;
    for tile in tiles {
        let end = tile
            .offset
            .checked_add(tile.len)
            .ok_or(Error::Internal("a tile end overflows"))?;
        let mut at = tile.offset;
        while at < end {
            let len = CHUNK.min(end.saturating_sub(at));
            let source = usize::try_from(at)
                .ok()
                .zip(usize::try_from(len).ok())
                .and_then(|(start, len)| bytes.get(start..start.checked_add(len)?))
                .ok_or(Error::Internal("a tile lies outside the file"))?;
            let chunk = Bytes::Shared(new_chunk(source)?);
            at = at.saturating_add(len);
            whole.feed(chunk.clone(), |h, b| h.update(b.as_slice()))?;
            let step = Step {
                bytes: chunk,
                check_zero: tile.check_zero,
                last: at >= end,
            };
            regions.feed(step, |r, s| r.step(&s))?;
        }
    }
    Ok(())
}

/// Reads `bytes` once: copies the structure `[0, header_len)`, digests it,
/// digests each tile and the whole file.
pub(crate) fn run(bytes: &[u8], header_len: u64, tiles: &[Tile], threads: Threads) -> Result<Pass> {
    check_tiling(header_len, tiles, to_u64(bytes.len()))?;
    let structure = usize::try_from(header_len)
        .ok()
        .and_then(|end| bytes.get(..end))
        .ok_or(Error::Internal("the structure lies outside the file"))?
        .to_vec();

    let (file, regions, walked) = std::thread::scope(|scope| {
        let mut whole = spawn(
            scope,
            "selvedge-file-sha256",
            threads,
            |chunks: Receiver<Bytes<'_>>| {
                let mut hasher = Sha256::new();
                for chunk in chunks {
                    hasher.update(chunk.as_slice());
                }
                hasher
            },
            Sha256::new(),
        );
        let mut regions = spawn(
            scope,
            "selvedge-region-sha256",
            threads,
            |steps: Receiver<Step<'_>>| {
                let mut regions = Regions::default();
                for step in steps {
                    regions.step(&step);
                }
                regions
            },
            Regions::default(),
        );
        let walked = walk(bytes, &structure, tiles, &mut whole, &mut regions);
        (whole.finish(), regions.finish(), walked)
    });
    walked?;
    let mut hashed = regions.done.into_iter();
    let structure_digest = hashed
        .next()
        .ok_or(Error::Internal("the structure digest is missing"))?
        .digest;
    let digests: Vec<Hashed> = hashed.collect();
    if digests.len() != tiles.len() {
        return Err(Error::Internal("a region digest is missing"));
    }
    Ok(Pass {
        file: file.finalize().into(),
        structure,
        structure_digest,
        tiles: digests,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test fixtures")]
mod tests {
    use super::*;

    fn tiles_of(file_len: u64, header_len: u64, cuts: &[u64]) -> Vec<Tile> {
        let mut bounds = vec![header_len];
        bounds.extend_from_slice(cuts);
        bounds.push(file_len);
        bounds
            .windows(2)
            .filter_map(|w| match w {
                [a, b] if b > a => Some(Tile {
                    offset: *a,
                    len: b.saturating_sub(*a),
                    check_zero: true,
                }),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn one_thread_and_the_pipeline_agree_with_independent_digests() {
        let len = usize::try_from(3 * CHUNK + 12_345).unwrap();
        let mut bytes: Vec<u8> = (0..len)
            .map(|i| u8::try_from(i % 251).unwrap_or(0))
            .collect();
        let zero_start = usize::try_from(CHUNK + 7).unwrap();
        let zero_end = usize::try_from(2 * CHUNK + 9).unwrap();
        bytes
            .get_mut(zero_start..zero_end)
            .unwrap()
            .iter_mut()
            .for_each(|b| *b = 0);
        let file_len = to_u64(bytes.len());
        let tiles = tiles_of(file_len, 100, &[CHUNK + 7, 2 * CHUNK + 9]);
        let one = run(&bytes, 100, &tiles, Threads::One).unwrap();
        let two = run(&bytes, 100, &tiles, Threads::Pipelined).unwrap();
        let expected: [u8; 32] = Sha256::digest(&bytes).into();
        assert_eq!(one.file, expected);
        assert_eq!(two.file, expected);
        assert_eq!(one.structure, bytes.get(..100).unwrap());
        let structure: [u8; 32] = Sha256::digest(bytes.get(..100).unwrap()).into();
        assert_eq!(one.structure_digest, structure);
        assert_eq!(two.structure_digest, structure);
        assert_eq!(one.tiles.len(), tiles.len());
        for (tile, (a, b)) in tiles.iter().zip(one.tiles.iter().zip(&two.tiles)) {
            let start = usize::try_from(tile.offset).unwrap();
            let end = usize::try_from(tile.offset + tile.len).unwrap();
            let want: [u8; 32] = Sha256::digest(bytes.get(start..end).unwrap()).into();
            assert_eq!(a.digest, want);
            assert_eq!(b.digest, want);
            assert_eq!(a.zero, b.zero);
        }
        let zeros: Vec<bool> = one.tiles.iter().map(|t| t.zero).collect();
        assert_eq!(zeros, [false, true, false]);
    }

    #[test]
    fn a_tiling_with_a_hole_is_an_internal_error() {
        let bytes = [0u8; 64];
        let tiles = [Tile {
            offset: 20,
            len: 44,
            check_zero: false,
        }];
        assert!(matches!(
            run(&bytes, 10, &tiles, Threads::One),
            Err(Error::Internal(_))
        ));
    }
}
