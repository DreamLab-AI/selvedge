//! Re-binding a patch to another base.

use std::collections::BTreeMap;

use selvedge_tensor::{Manifest, TensorFile};

use crate::builder::{bind, check_manifest_matches, Built, Edits};
use crate::{to_usize, Error, Patch, Result};

/// Re-binds `patch` to `new_base`, whose manifest is `new_manifest`.
///
/// Every tensor of the patch must exist in the new base with the same dtype
/// and shape, and the new base must hold exactly the patch's `before` bytes
/// at every range: the ranges must be untouched by whatever distinguishes
/// the two bases. The rebased patch writes the same bytes at the same
/// offsets within each tensor; its roots and every digest are recomputed by
/// one pass over the new base, as [`crate::PatchBuilder::finish`] does.
/// Tensors may sit at other absolute offsets in the new base.
///
/// A rebase that took the new base's bytes as the new `before` would
/// silently overwrite a change the patch was not made against. That is a
/// claim that the two changes do not overlap, which cannot be checked from
/// the patch, so it is refused instead. Two patches whose ranges are
/// disjoint therefore commute: applying A and then B rebased onto A's
/// candidate gives the same file as B and then A rebased onto B's.
///
/// # Errors
///
/// [`Error::RefusedLint`] and [`Error::ManifestMismatch`] as for
/// [`crate::PatchBuilder::new`], [`Error::NoSuchTensor`], [`Error::Layout`]
/// for a different dtype or shape, [`Error::Conflict`] for a range whose
/// bytes differ, and the errors of [`crate::PatchBuilder::finish`].
pub fn rebase(patch: &Patch, new_base: &TensorFile, new_manifest: &Manifest) -> Result<Built> {
    check_manifest_matches(new_base, new_manifest)?;
    let mut edits: Edits = BTreeMap::new();
    for (name, t) in patch.tensors() {
        let info = new_base
            .tensor(name)
            .ok_or_else(|| Error::NoSuchTensor(name.clone()))?;
        if info.dtype != t.dtype() || info.shape != t.shape() {
            return Err(Error::Layout {
                tensor: name.clone(),
                reason: format!(
                    "the patch expects {} {:?}, the new base has {} {:?}",
                    t.dtype(),
                    t.shape(),
                    info.dtype,
                    info.shape
                ),
            });
        }
        let stored = new_base.bytes(info)?;
        let mut ranges = Vec::with_capacity(t.ranges().len());
        for r in t.ranges() {
            let start = to_usize(r.offset(), "range offset")?;
            let held = stored.get(start..start.saturating_add(r.before().len()));
            if held != Some(r.before()) {
                return Err(Error::Conflict {
                    tensor: name.clone(),
                    offset: r.offset(),
                    len: r.len(),
                });
            }
            ranges.push((r.offset(), r.before().to_vec(), r.after().to_vec()));
        }
        edits.insert(name.clone(), ranges);
    }
    bind(new_base, new_manifest, edits)
}
