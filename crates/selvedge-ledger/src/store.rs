//! The ledger on disk: an exclusive lock on a sidecar file, a fresh read
//! under the lock, and an atomic replace.

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use crate::ledger::{Ledger, Operation, Outcome, Promotion, Rollback, Status, Verification};
use crate::text::{Digest, OperationId, Reviewer};
use crate::{Error, MAX_LEDGER_BYTES};

/// A ledger document at a path, and the operations on it.
///
/// Every write takes an exclusive advisory lock on `<path>.lock`, reads and
/// fully validates the current document, applies the rules, writes the new
/// canonical text to `<path>.tmp`, flushes it to storage, renames it over
/// `<path>`, and (on Unix) flushes the directory, then releases the lock.
/// Reads take a shared lock on the same file when it exists and can be
/// opened, and read without one otherwise (a read-only checkout, say): a
/// rename replaces the whole file at once, so even an unlocked reader sees
/// either the old document or the new one. The shared lock keeps a reader
/// from holding the document open while a writer replaces it, which some
/// Windows configurations refuse.
///
/// The lock is `flock` on Unix and `LockFileEx` on Windows, through the
/// `fs4` crate. Both are released by the operating system when the holder
/// exits, so a crashed writer leaves no stale lock; the `.lock` file itself
/// stays and must not be deleted while a writer may be waiting. A leftover
/// `.tmp` file from a crash is never read and is replaced by the next
/// write. A write blocks until the lock is free.
///
/// The lock is advisory: it orders writers that use this crate, nothing
/// else. Locks on network file systems are only as reliable as the file
/// system's lock support. If `<path>` is a symbolic link, a write replaces
/// the link with a regular file, and the lock file sits beside the link,
/// not beside its target: name the real path.
///
/// ```
/// use selvedge_ledger::{Digest, LedgerFile, Operation, OperationId, Promotion, Reviewer};
///
/// let dir = tempfile::tempdir()?;
/// let ledger = LedgerFile::new(dir.path().join("model.ledger.json"));
/// let reviewer = Reviewer::new("reviewer")?;
/// let v0 = Digest::of(b"first manifest");
/// let v1 = Digest::of(b"second manifest");
/// ledger.init(&OperationId::new("op-0")?, &reviewer, &v0)?;
/// let op = Operation::new(OperationId::new("op-1")?, reviewer, 0);
/// ledger.promote(&op, &Promotion::new(v0, v1.clone(), v1.clone()))?;
/// assert_eq!(ledger.load()?.head().head_root(), &v1);
/// assert_eq!(ledger.verify()?.verification.head_revision, 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LedgerFile {
    path: PathBuf,
}

/// The result of [`LedgerFile::verify`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct FileVerification {
    /// The chain summary.
    pub verification: Verification,
    /// Whether the stored text is byte-for-byte the canonical text this
    /// crate writes. A valid ledger re-indented by hand, or with its line
    /// endings converted, is still valid but not canonical.
    pub canonical: bool,
}

/// Holds the exclusive lock until dropped.
struct LockGuard {
    file: File,
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        // Closing the handle releases the lock in any case; the explicit
        // unlock only makes the release prompt.
        let _ = fs4::FileExt::unlock(&self.file);
    }
}

fn io_error(path: &Path) -> impl FnOnce(io::Error) -> Error + '_ {
    move |source| Error::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// `path` with `suffix` appended to its file name.
fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name: OsString = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// Reads a UTF-8 text file of at most `cap` bytes.
pub(crate) fn read_capped(path: &Path, cap: u64, what: &'static str) -> Result<String, Error> {
    let file = File::open(path).map_err(io_error(path))?;
    let len = file.metadata().map_err(io_error(path))?.len();
    if len > cap {
        return Err(Error::Limit {
            what,
            value: len,
            max: cap,
        });
    }
    let mut bytes = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    file.take(cap.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(io_error(path))?;
    let read = crate::to_u64(bytes.len());
    if read > cap {
        return Err(Error::Limit {
            what,
            value: read,
            max: cap,
        });
    }
    String::from_utf8(bytes).map_err(|_| Error::Document(format!("{what}: the file is not UTF-8")))
}

impl LedgerFile {
    /// Names the ledger document at `path`. Nothing is read or created.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// The document's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The path of the lock file, `<path>.lock`.
    #[must_use]
    pub fn lock_path(&self) -> PathBuf {
        sibling(&self.path, ".lock")
    }

    /// The path of the temporary file, `<path>.tmp`.
    #[must_use]
    pub fn temp_path(&self) -> PathBuf {
        sibling(&self.path, ".tmp")
    }

    /// Takes a shared lock for reading, or none if the lock file does not
    /// exist or cannot be opened for reading.
    fn lock_shared(&self) -> Result<Option<LockGuard>, Error> {
        let path = self.lock_path();
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
                ) =>
            {
                return Ok(None)
            }
            Err(e) => return Err(io_error(&path)(e)),
        };
        fs4::FileExt::lock_shared(&file).map_err(|source| Error::Lock { path, source })?;
        Ok(Some(LockGuard { file }))
    }

    /// Reads and validates the document. The caller holds a lock, or has
    /// chosen to read without one.
    fn load_unlocked(&self) -> Result<Ledger, Error> {
        Ledger::from_json(&read_capped(&self.path, MAX_LEDGER_BYTES, "ledger size")?)
    }

    fn lock(&self) -> Result<LockGuard, Error> {
        let path = self.lock_path();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(io_error(&path))?;
        // Called as a trait function: from Rust 1.89 `File::lock` is also an
        // inherent method, which method syntax would pick instead.
        fs4::FileExt::lock(&file).map_err(|source| Error::Lock { path, source })?;
        Ok(LockGuard { file })
    }

    /// Reads and fully validates the ledger.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if the file cannot be read (including when it does not
    /// exist), [`Error::Limit`] if it is larger than [`MAX_LEDGER_BYTES`],
    /// and the errors of [`Ledger::from_json`].
    pub fn load(&self) -> Result<Ledger, Error> {
        let _guard = self.lock_shared()?;
        self.load_unlocked()
    }

    /// Reads, validates and summarises the ledger, and reports whether the
    /// stored text is canonical.
    ///
    /// # Errors
    ///
    /// As for [`LedgerFile::load`]: any malformed document or broken chain
    /// is an error, never a partial report.
    pub fn verify(&self) -> Result<FileVerification, Error> {
        let text = {
            let _guard = self.lock_shared()?;
            read_capped(&self.path, MAX_LEDGER_BYTES, "ledger size")?
        };
        let ledger = Ledger::from_json(&text)?;
        Ok(FileVerification {
            verification: ledger.verify()?,
            canonical: ledger.to_canonical_json()? == text,
        })
    }

    /// Creates the ledger with its `init` entry.
    ///
    /// If the ledger already exists and its `init` entry has the same
    /// operation id, reviewer and root, that entry is returned as
    /// [`Status::Replayed`] and nothing is written.
    ///
    /// # Errors
    ///
    /// [`Error::OperationConflict`] if the existing `init` has this
    /// operation id with other inputs, or a later entry has this id;
    /// [`Error::AlreadyInitialised`] if the ledger exists otherwise;
    /// [`Error::Io`] or [`Error::Lock`] on file-system failure; the errors
    /// of [`LedgerFile::load`] if an existing ledger is invalid.
    pub fn init(
        &self,
        operation: &OperationId,
        reviewer: &Reviewer,
        root: &Digest,
    ) -> Result<Outcome, Error> {
        let _guard = self.lock()?;
        let fresh = Ledger::init(operation.clone(), reviewer.clone(), root.clone())?;
        match fs::symlink_metadata(&self.path) {
            Ok(_) => {
                let existing = self.load_unlocked()?;
                if existing.entries().first() == Some(fresh.head()) {
                    return Ok(Outcome {
                        entry: fresh.head().clone(),
                        status: Status::Replayed,
                    });
                }
                if let Some(original) = existing
                    .entries()
                    .iter()
                    .find(|e| &e.operation == operation)
                {
                    return Err(Error::OperationConflict {
                        operation: operation.clone(),
                        revision: original.revision,
                    });
                }
                Err(Error::AlreadyInitialised {
                    path: self.path.clone(),
                })
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                self.write(&fresh)?;
                Ok(Outcome {
                    entry: fresh.head().clone(),
                    status: Status::Appended,
                })
            }
            Err(e) => Err(io_error(&self.path)(e)),
        }
    }

    /// Records a promote under the lock (see [`Ledger::promote`] for the
    /// rules). A replayed operation writes nothing.
    ///
    /// # Errors
    ///
    /// The errors of [`LedgerFile::load`] and [`Ledger::promote`], and
    /// [`Error::Io`] or [`Error::Lock`] on file-system failure.
    pub fn promote(&self, operation: &Operation, promotion: &Promotion) -> Result<Outcome, Error> {
        self.write_with(|ledger| ledger.promote(operation, promotion))
    }

    /// Records a rollback under the lock (see [`Ledger::rollback`]). A
    /// replayed operation writes nothing.
    ///
    /// # Errors
    ///
    /// The errors of [`LedgerFile::load`] and [`Ledger::rollback`], and
    /// [`Error::Io`] or [`Error::Lock`] on file-system failure.
    pub fn rollback(&self, operation: &Operation, rollback: &Rollback) -> Result<Outcome, Error> {
        self.write_with(|ledger| ledger.rollback(operation, rollback))
    }

    /// Applies every promote rule to the current ledger without writing,
    /// and returns the entry that would be recorded (or the original entry
    /// of an identical replay).
    ///
    /// The answer holds for the ledger as read; another writer may move the
    /// head before a later [`LedgerFile::promote`], which then fails as
    /// stale.
    ///
    /// # Errors
    ///
    /// As for [`LedgerFile::promote`].
    pub fn check_promote(
        &self,
        operation: &Operation,
        promotion: &Promotion,
    ) -> Result<Outcome, Error> {
        self.load()?.promote(operation, promotion)
    }

    /// Applies every rollback rule without writing; see
    /// [`LedgerFile::check_promote`].
    ///
    /// # Errors
    ///
    /// As for [`LedgerFile::rollback`].
    pub fn check_rollback(
        &self,
        operation: &Operation,
        rollback: &Rollback,
    ) -> Result<Outcome, Error> {
        self.load()?.rollback(operation, rollback)
    }

    fn write_with(
        &self,
        change: impl FnOnce(&mut Ledger) -> Result<Outcome, Error>,
    ) -> Result<Outcome, Error> {
        let _guard = self.lock()?;
        let mut ledger = self.load_unlocked()?;
        let outcome = change(&mut ledger)?;
        if outcome.status == Status::Appended {
            self.write(&ledger)?;
        }
        Ok(outcome)
    }

    /// Replaces the document atomically. The caller holds the lock.
    fn write(&self, ledger: &Ledger) -> Result<(), Error> {
        let text = ledger.to_canonical_json()?;
        let temp = self.temp_path();
        match fs::remove_file(&temp) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_error(&temp)(e)),
        }
        let result = (|| {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)?;
            file.write_all(text.as_bytes())?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temp, &self.path)
        })();
        if let Err(source) = result {
            let _ = fs::remove_file(&temp);
            return Err(Error::Io { path: temp, source });
        }
        sync_parent(&self.path);
        Ok(())
    }
}

/// Flushes the directory entry of a rename to storage, as far as the
/// platform allows. Best effort: the rename has already happened, so a
/// failure here must not report the write as failed.
#[cfg(unix)]
fn sync_parent(path: &Path) {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if let Ok(dir) = File::open(parent) {
        let _ = dir.sync_all();
    }
}

/// Windows offers no way to flush a directory through std; the rename is
/// durable once the file system commits its metadata.
#[cfg(not(unix))]
fn sync_parent(_path: &Path) {}
