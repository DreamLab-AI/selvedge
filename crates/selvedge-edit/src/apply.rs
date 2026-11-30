//! Writing the candidate file a patch declares.

use std::fs;
use std::io::{BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};

use selvedge_tensor::{Manifest, TensorFile};

use crate::builder::for_each_piece;
use crate::{to_usize, Error, Patch, Result, REFUSED_LINTS};

/// Write buffer for the candidate.
const WRITE_BUFFER: usize = 1 << 20;

/// Applies `patch` to the file at `base_path`, writing the candidate to
/// `out_path`, and returns the candidate's manifest.
///
/// In order, it refuses:
///
/// 1. an `out_path` that exists (a dangling symbolic link counts) or that
///    resolves to the base;
/// 2. a base that carries the `inferred-extent` or `unknown-type` lint, that
///    lacks a tensor of the patch, or whose tensor has another dtype or
///    shape;
/// 3. a base whose bytes at any range differ from the range's `before`;
/// 4. a base whose manifest root, file digest or touched tensor digests
///    differ from the patch's (this computes the base's manifest, one pass
///    over the file).
///
/// It then copies the base to a temporary file in `out_path`'s directory
/// with the ranges replaced, streaming (no whole-file buffer), syncs it,
/// checks that the base did not change meanwhile, re-opens the copy with the
/// hardened reader and computes its manifest, and requires its root and
/// file digest to equal the patch's `candidate_root` and
/// `candidate_file_sha256`. Only then is the copy renamed to `out_path`, in
/// one step that fails rather than replace a file created there in the
/// meantime. On every failure the temporary file is removed. The base is
/// opened read-only and never modified. The copy is given the base's
/// permissions.
///
/// # Errors
///
/// [`Error::OutputExists`], [`Error::OutputIsBase`], [`Error::RefusedLint`],
/// [`Error::NoSuchTensor`], [`Error::Layout`], [`Error::BaseMismatch`],
/// [`Error::CandidateMismatch`], [`Error::Io`] and [`Error::Tensor`] as
/// described above.
pub fn apply(
    base_path: impl AsRef<Path>,
    patch: &Patch,
    out_path: impl AsRef<Path>,
) -> Result<Manifest> {
    let base_path = base_path.as_ref();
    let out_path = out_path.as_ref();
    let io = |path: &Path| {
        let path = path.to_path_buf();
        move |source| Error::Io { path, source }
    };
    let (out_dir, out_name) = output_location(out_path)?;
    match fs::symlink_metadata(out_path) {
        Ok(_) => return Err(Error::OutputExists(out_path.to_path_buf())),
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(io(out_path)(e)),
    }
    let canonical_base = fs::canonicalize(base_path).map_err(io(base_path))?;
    let canonical_dir = fs::canonicalize(&out_dir).map_err(io(&out_dir))?;
    if canonical_dir.join(&out_name) == canonical_base {
        return Err(Error::OutputIsBase(out_path.to_path_buf()));
    }

    let base = TensorFile::open(base_path)?;
    for lint in base.lints() {
        if REFUSED_LINTS.contains(&lint.code()) {
            return Err(Error::RefusedLint(lint.code().to_string()));
        }
    }
    let mut subs: Vec<(usize, &[u8])> = Vec::new();
    for (name, t) in patch.tensors() {
        let info = base
            .tensor(name)
            .ok_or_else(|| Error::NoSuchTensor(name.clone()))?;
        if info.dtype != t.dtype() || info.shape != t.shape() {
            return Err(Error::Layout {
                tensor: name.clone(),
                reason: format!(
                    "the patch expects {} {:?}, the base has {} {:?}",
                    t.dtype(),
                    t.shape(),
                    info.dtype,
                    info.shape
                ),
            });
        }
        let stored = base.bytes(info)?;
        for r in t.ranges() {
            let start = to_usize(r.offset(), "range offset")?;
            let held = stored.get(start..start.saturating_add(r.before().len()));
            if held != Some(r.before()) {
                return Err(Error::BaseMismatch(format!(
                    "tensor {name:?} holds other bytes at offset {}",
                    r.offset()
                )));
            }
            let at = info
                .offset
                .checked_add(r.offset())
                .ok_or(Error::Internal("a range offset overflows"))?;
            subs.push((to_usize(at, "range offset")?, r.after()));
        }
    }
    subs.sort_unstable_by_key(|s| s.0);

    let manifest = base.manifest()?;
    let root = manifest.root_sha256()?;
    if root != patch.base_root() {
        return Err(Error::BaseMismatch(format!(
            "its manifest root is {root}, the patch was made for {}",
            patch.base_root()
        )));
    }
    if manifest.file_sha256 != patch.base_file_sha256() {
        return Err(Error::BaseMismatch(format!(
            "its SHA-256 is {}, the patch was made for {}",
            manifest.file_sha256,
            patch.base_file_sha256()
        )));
    }
    for (name, t) in patch.tensors() {
        let recorded = manifest.tensors.get(name).map(|d| d.sha256.as_str());
        if recorded != Some(t.before_sha256()) {
            return Err(Error::BaseMismatch(format!(
                "tensor {name:?} has another digest than the patch's before_sha256"
            )));
        }
    }

    let temp = tempfile::Builder::new()
        .prefix(".selvedge-apply-")
        .suffix(".partial")
        .tempfile_in(&out_dir)
        .map_err(io(&out_dir))?;
    let temp_path = temp.path().to_path_buf();
    {
        let mut writer = BufWriter::with_capacity(WRITE_BUFFER, temp.as_file());
        let bytes = base.as_bytes();
        for_each_piece(bytes, 0, bytes.len(), &subs, |piece| {
            writer.write_all(piece).map_err(io(&temp_path))
        })?;
        writer.flush().map_err(io(&temp_path))?;
    }
    temp.as_file().sync_all().map_err(io(&temp_path))?;
    base.check_unchanged()?;
    let permissions = fs::metadata(base_path)
        .map_err(io(base_path))?
        .permissions();
    drop(base);

    let written = TensorFile::open(&temp_path)?;
    let candidate = written.manifest()?;
    drop(written);
    let candidate_root = candidate.root_sha256()?;
    if candidate_root != patch.candidate_root() {
        return Err(Error::CandidateMismatch(format!(
            "its manifest root is {candidate_root}, the patch declares {}",
            patch.candidate_root()
        )));
    }
    if candidate.file_sha256 != patch.candidate_file_sha256() {
        return Err(Error::CandidateMismatch(format!(
            "its SHA-256 is {}, the patch declares {}",
            candidate.file_sha256,
            patch.candidate_file_sha256()
        )));
    }
    temp.persist_noclobber(out_path).map_err(|e| {
        if e.error.kind() == ErrorKind::AlreadyExists {
            Error::OutputExists(out_path.to_path_buf())
        } else {
            io(out_path)(e.error)
        }
    })?;
    // After the rename, so that a read-only mode cannot stop the removal
    // of a temporary file on a failure path.
    fs::set_permissions(out_path, permissions).map_err(io(out_path))?;
    sync_dir(&out_dir);
    Ok(candidate)
}

/// The directory and file name `out_path` names.
fn output_location(out_path: &Path) -> Result<(PathBuf, PathBuf)> {
    let name = out_path.file_name().ok_or_else(|| Error::Io {
        path: out_path.to_path_buf(),
        source: std::io::Error::new(ErrorKind::InvalidInput, "the output path names no file"),
    })?;
    let dir = match out_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    Ok((dir, PathBuf::from(name)))
}

/// Makes the rename durable where the platform allows it. Failure costs
/// only durability across a crash, so it is ignored.
fn sync_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(handle) = fs::File::open(dir) {
        let _ = handle.sync_all();
    }
    #[cfg(not(unix))]
    let _ = dir;
}
