//! Authoring, applying, inverting, rebasing and explaining patches on
//! synthetic files.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use std::path::{Path, PathBuf};

use common::{f16s, f32s, gguf, q8_blocks, safetensors, T};
use selvedge_edit::{
    apply, explain, rebase, Built, EditRequest, Error, Finding, Patch, PatchBuilder, Side,
};
use selvedge_tensor::{Manifest, NonFinite, TensorFile};
use serde_json::Value;

/// A GGUF file with an F32 vector, a 3 x 4 F16 matrix (`ne = [4, 3]`), a
/// 2 x 64 Q8_0 matrix (`ne = [64, 2]`) and a Q4_K tensor.
fn mixed() -> Vec<u8> {
    let q8 = q8_blocks(4, [0x00, 0x38], |b, j| {
        ((b * 32 + j) as i8).wrapping_sub(60)
    });
    gguf(
        "fixture",
        &[
            T {
                name: "v",
                dims: &[4],
                ty: common::GGML_F32,
                data: f32s(&[1.0, 2.0, 3.0, 4.0]),
            },
            T {
                name: "h",
                dims: &[4, 3],
                ty: common::GGML_F16,
                data: f16s(&(0..12).map(|i| i as f32).collect::<Vec<_>>()),
            },
            T {
                name: "q",
                dims: &[64, 2],
                ty: common::GGML_Q8_0,
                data: q8,
            },
            T {
                name: "k",
                dims: &[256],
                ty: common::GGML_Q4_K,
                data: vec![0x11; 144],
            },
        ],
    )
}

/// Safetensors [2, 3] F32 and [3] BF16.
fn st() -> Vec<u8> {
    safetensors(&[
        ("m", "F32", &[2, 3], f32s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        ("b", "BF16", &[3], vec![0x80, 0x3f, 0x00, 0x40, 0x40, 0x40]),
    ])
}

struct Dir {
    dir: tempfile::TempDir,
}

impl Dir {
    fn new() -> Self {
        Self {
            dir: tempfile::tempdir().unwrap(),
        }
    }
    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }
    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.path(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }
    fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(self.dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
}

fn author(bytes: &[u8], edit: impl FnOnce(&mut PatchBuilder<'_>)) -> (Manifest, Built) {
    let file = TensorFile::from_bytes(bytes.to_vec()).unwrap();
    let manifest = file.manifest().unwrap();
    let mut builder = PatchBuilder::new(&file, &manifest).unwrap();
    edit(&mut builder);
    let built = builder.finish().unwrap();
    (manifest, built)
}

fn manifest_of(path: &Path) -> Manifest {
    TensorFile::open(path).unwrap().manifest().unwrap()
}

#[test]
fn an_element_edit_applies_and_is_explained() {
    let dir = Dir::new();
    let bytes = mixed();
    let base = dir.write("base.gguf", &bytes);
    let (manifest, built) = author(&bytes, |b| b.set_elements("v", 1, &[0.1]).unwrap());
    let patch = &built.patch;
    assert_eq!(patch.base_root(), manifest.root_sha256().unwrap());
    let range = &patch.tensors()["v"].ranges()[0];
    assert_eq!(range.offset(), 4);
    assert_eq!(range.before(), 2.0f32.to_le_bytes());
    assert_eq!(range.after(), 0.1f32.to_le_bytes());

    let out = dir.path("out.gguf");
    let candidate = apply(&base, patch, &out).unwrap();
    assert_eq!(
        candidate, built.candidate,
        "derived candidate manifest is exact"
    );
    assert_eq!(candidate, manifest_of(&out));
    assert_eq!(candidate.root_sha256().unwrap(), patch.candidate_root());
    let written = TensorFile::open(&out).unwrap();
    let v = written.tensor("v").unwrap();
    assert_eq!(written.to_f32(v).unwrap(), [1.0, 0.1, 3.0, 4.0]);
    drop(written);
    assert_eq!(std::fs::read(&base).unwrap(), bytes, "base untouched");
    let e = explain(&manifest, &candidate, patch);
    assert!(e.is_explained(), "{e}");
    assert_eq!(dir.names(), ["base.gguf", "out.gguf"], "no temporary left");
}

#[test]
fn rows_and_columns_mean_what_the_reader_means_in_both_formats() {
    // GGUF h: ne = [4, 3], so 3 rows of 4.
    let (_, built) = author(&mixed(), |b| {
        b.set_row("h", 2, &[-1.0, -2.0, -3.0, -4.0]).unwrap();
        b.set_column("h", 1, &[10.0, 20.0, 30.0]).unwrap();
    });
    let dir = Dir::new();
    let base = dir.write("b.gguf", &mixed());
    let out = dir.path("c.gguf");
    apply(&base, &built.patch, &out).unwrap();
    let file = TensorFile::open(&out).unwrap();
    let h = file.tensor("h").unwrap();
    assert_eq!(file.row_f32(h, 2).unwrap(), [-1.0, 20.0 + 10.0, -3.0, -4.0]);
    assert_eq!(file.column_f32(h, 1).unwrap(), [10.0, 20.0, 30.0]);
    assert_eq!(file.row_f32(h, 0).unwrap(), [0.0, 10.0, 2.0, 3.0]);
    drop(file);

    // Safetensors m: shape [2, 3], so 2 rows of 3.
    let (manifest, built) = author(&st(), |b| {
        b.set_column("m", 2, &[-3.0, -6.0]).unwrap();
        b.ablate_row("m", 0).unwrap();
    });
    let base = dir.write("b.safetensors", &st());
    let out = dir.path("c.safetensors");
    let candidate = apply(&base, &built.patch, &out).unwrap();
    assert!(explain(&manifest, &candidate, &built.patch).is_explained());
    let file = TensorFile::open(&out).unwrap();
    let m = file.tensor("m").unwrap();
    assert_eq!(file.row_f32(m, 0).unwrap(), [0.0, 0.0, 0.0]);
    assert_eq!(file.row_f32(m, 1).unwrap(), [4.0, 5.0, -6.0]);
}

#[test]
fn later_edits_win_and_touching_ranges_merge() {
    let (_, built) = author(&mixed(), |b| {
        b.set_elements("v", 0, &[9.0]).unwrap();
        b.set_elements("v", 1, &[8.0]).unwrap();
        b.set_elements("v", 0, &[7.0]).unwrap();
        b.set_elements("v", 3, &[6.0]).unwrap();
    });
    let ranges = built.patch.tensors()["v"].ranges();
    assert_eq!(ranges.len(), 2);
    assert_eq!((ranges[0].offset(), ranges[0].len()), (0, 8));
    assert_eq!(ranges[0].after(), f32s(&[7.0, 8.0]));
    assert_eq!(ranges[1].offset(), 12);
}

#[test]
fn edits_that_change_nothing_are_dropped_or_refused() {
    let file = TensorFile::from_bytes(mixed()).unwrap();
    let manifest = file.manifest().unwrap();
    let mut builder = PatchBuilder::new(&file, &manifest).unwrap();
    builder.set_elements("v", 1, &[2.0]).unwrap();
    assert!(matches!(builder.finish(), Err(Error::NoChange)));
    builder.set_elements("v", 2, &[5.0]).unwrap();
    builder.set_elements("v", 0, &[1.0]).unwrap();
    let built = builder.finish().unwrap();
    // The touching writes merged into one run, kept whole because part of
    // it changes; the separate no-op write at element 0 merged too.
    let ranges = built.patch.tensors()["v"].ranges();
    assert_eq!(ranges.len(), 1);
    assert_eq!((ranges[0].offset(), ranges[0].len()), (0, 12));
}

#[test]
fn q8_0_rows_are_requantised_and_other_value_edits_refused() {
    let values: Vec<f64> = (0..64).map(|i| f64::from(i) * 0.5 - 16.0).collect();
    let (_, built) = author(&mixed(), |b| b.set_row("q", 1, &values).unwrap());
    let range = &built.patch.tensors()["q"].ranges()[0];
    assert_eq!((range.offset(), range.len()), (68, 68));
    let mut expected = Vec::new();
    let narrowed: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    selvedge_tensor::Dtype::Q8_0
        .encode_f32_into(&narrowed, NonFinite::Reject, &mut expected)
        .unwrap();
    assert_eq!(range.after(), expected);

    let file = TensorFile::from_bytes(mixed()).unwrap();
    let manifest = file.manifest().unwrap();
    let mut builder = PatchBuilder::new(&file, &manifest).unwrap();
    for err in [
        builder.set_column("q", 3, &[1.0, 2.0]).unwrap_err(),
        builder.set_elements("q", 3, &[1.0]).unwrap_err(),
    ] {
        let text = err.to_string();
        assert!(matches!(err, Error::Unsupported { .. }), "{text}");
        assert!(
            text.contains("31 neighbours") && text.contains("raw byte"),
            "{text}"
        );
    }
    let err = builder.set_row("k", 0, &[0.0; 256]).unwrap_err();
    assert!(matches!(err, Error::Unsupported { .. }), "{err}");
    let err = builder.ablate_elements("k", 0, 1).unwrap_err();
    assert!(matches!(err, Error::Unsupported { .. }), "{err}");
    // Raw bytes work on any dtype.
    builder.set_bytes("k", 0, &[0x22, 0x33]).unwrap();
    assert!(builder.finish().is_ok());
}

#[test]
fn q8_0_ablation_zeroes_quants_and_moves_no_neighbour() {
    let bytes = mixed();
    let file = TensorFile::from_bytes(bytes.clone()).unwrap();
    let q = file.tensor("q").unwrap().clone();
    let before = file.to_f32(&q).unwrap();
    // Element (row 1, column 63) has the block's largest quant, 67.
    assert_eq!(before[127], 67.0 * 0.5);
    drop(file);
    let (_, built) = author(&bytes, |b| {
        b.ablate_column("q", 63).unwrap();
        b.ablate_column("q", 5).unwrap();
        b.ablate_elements("q", 40, 2).unwrap();
    });
    let dir = Dir::new();
    let base = dir.write("b.gguf", &bytes);
    let out = dir.path("c.gguf");
    apply(&base, &built.patch, &out).unwrap();
    let candidate = std::fs::read(&out).unwrap();
    let file = TensorFile::from_bytes(candidate.clone()).unwrap();
    let after = file.to_f32(file.tensor("q").unwrap()).unwrap();
    let zeroed = [5, 63, 64 + 5, 64 + 63, 40, 41];
    for (i, (a, b)) in before.iter().zip(&after).enumerate() {
        if zeroed.contains(&i) {
            assert_eq!(*b, 0.0, "element {i}");
        } else {
            assert_eq!(a.to_bits(), b.to_bits(), "element {i} moved");
        }
    }
    // Every scale is untouched.
    let start = q.offset as usize;
    for block in 0..4 {
        let at = start + block * 34;
        assert_eq!(candidate[at..at + 2], bytes[at..at + 2], "scale {block}");
    }
    // Ablating a row zeroes its quants and keeps its scales too.
    let (_, built) = author(&bytes, |b| b.ablate_row("q", 0).unwrap());
    let ranges = built.patch.tensors()["q"].ranges();
    assert_eq!(
        ranges
            .iter()
            .map(|r| (r.offset(), r.len()))
            .collect::<Vec<_>>(),
        [(2, 32), (36, 32)]
    );
}

#[test]
fn apply_then_invert_reproduces_the_base() {
    let dir = Dir::new();
    let bytes = mixed();
    let base = dir.write("b.gguf", &bytes);
    let (manifest, built) = author(&bytes, |b| {
        b.set_row("q", 0, &[0.25; 64]).unwrap();
        b.set_column("h", 3, &[0.1, 0.2, 0.3]).unwrap();
        b.set_bytes("k", 100, &[1, 2, 3]).unwrap();
    });
    let inverse = built.patch.invert();
    assert_eq!(inverse.invert(), built.patch);
    assert_eq!(inverse.base_root(), built.patch.candidate_root());
    let out = dir.path("c.gguf");
    let candidate = apply(&base, &built.patch, &out).unwrap();
    let back = dir.path("back.gguf");
    let restored = apply(&out, &inverse, &back).unwrap();
    assert_eq!(std::fs::read(&back).unwrap(), bytes);
    assert_eq!(restored, manifest);
    assert!(explain(&candidate, &manifest, &inverse).is_explained());
}

#[test]
fn disjoint_patches_commute_through_rebase_and_overlaps_are_refused() {
    let dir = Dir::new();
    let bytes = mixed();
    let base_path = dir.write("base.gguf", &bytes);
    let (_, a) = author(&bytes, |b| b.set_elements("h", 1, &[100.0]).unwrap());
    let (_, b) = author(&bytes, |b| {
        b.set_elements("h", 2, &[200.0]).unwrap();
        b.set_elements("v", 0, &[-1.0]).unwrap();
    });

    let after = |first: &Patch, second: &Patch, tag: &str| -> String {
        let mid = dir.path(&format!("{tag}-mid.gguf"));
        apply(&base_path, first, &mid).unwrap();
        let file = TensorFile::open(&mid).unwrap();
        let manifest = file.manifest().unwrap();
        let rebased = rebase(second, &file, &manifest).unwrap();
        drop(file);
        assert_eq!(rebased.patch.base_root(), first.candidate_root());
        let end = dir.path(&format!("{tag}-end.gguf"));
        let m = apply(&mid, &rebased.patch, &end).unwrap();
        m.root_sha256().unwrap()
    };
    let ab = after(&a.patch, &b.patch, "ab");
    let ba = after(&b.patch, &a.patch, "ba");
    assert_eq!(ab, ba);
    assert_eq!(
        std::fs::read(dir.path("ab-end.gguf")).unwrap(),
        std::fs::read(dir.path("ba-end.gguf")).unwrap()
    );

    // c overlaps a: rebasing it onto a's candidate is refused.
    let (_, c) = author(&bytes, |b| b.set_elements("h", 1, &[-5.0]).unwrap());
    let file = TensorFile::open(dir.path("ab-mid.gguf")).unwrap();
    let manifest = file.manifest().unwrap();
    let err = rebase(&c.patch, &file, &manifest).unwrap_err();
    assert!(
        matches!(
            err,
            Error::Conflict {
                offset: 2,
                len: 2,
                ..
            }
        ),
        "{err}"
    );
    // A different shape is refused as a layout change.
    let other = gguf(
        "fixture",
        &[T {
            name: "h",
            dims: &[6, 2],
            ty: common::GGML_F16,
            data: f16s(&[0.0; 12]),
        }],
    );
    let other = TensorFile::from_bytes(other).unwrap();
    let om = other.manifest().unwrap();
    let err = rebase(&a.patch, &other, &om).unwrap_err();
    assert!(matches!(err, Error::Layout { .. }), "{err}");
}

#[test]
fn rebase_survives_a_layout_change_elsewhere() {
    // The same h tensor in a file with an extra tensor before it, so its
    // absolute offset moves.
    let bytes = mixed();
    let (_, a) = author(&bytes, |b| b.set_elements("h", 0, &[3.5]).unwrap());
    let moved = gguf(
        "other",
        &[
            T {
                name: "pad",
                dims: &[16],
                ty: common::GGML_F32,
                data: f32s(&[0.5; 16]),
            },
            T {
                name: "h",
                dims: &[4, 3],
                ty: common::GGML_F16,
                data: f16s(&(0..12).map(|i| i as f32).collect::<Vec<_>>()),
            },
        ],
    );
    let file = TensorFile::from_bytes(moved).unwrap();
    let manifest = file.manifest().unwrap();
    let rebased = rebase(&a.patch, &file, &manifest).unwrap();
    assert_eq!(
        rebased.patch.tensors()["h"].ranges(),
        a.patch.tensors()["h"].ranges()
    );
    assert!(explain(&manifest, &rebased.candidate, &rebased.patch).is_explained());
}

#[test]
fn apply_refuses_what_it_must_and_leaves_nothing_behind() {
    let dir = Dir::new();
    let bytes = mixed();
    let base = dir.write("base.gguf", &bytes);
    let (_, built) = author(&bytes, |b| b.set_elements("v", 0, &[5.0]).unwrap());
    let patch = &built.patch;

    // Output exists, or is the base.
    let taken = dir.write("taken.gguf", b"x");
    assert!(matches!(
        apply(&base, patch, &taken),
        Err(Error::OutputExists(_))
    ));
    assert!(matches!(
        apply(&base, patch, &base),
        Err(Error::OutputExists(_))
    ));
    #[cfg(unix)]
    {
        let link = dir.path("dangling.gguf");
        std::os::unix::fs::symlink(dir.path("nowhere"), &link).unwrap();
        assert!(matches!(
            apply(&base, patch, &link),
            Err(Error::OutputExists(_))
        ));
        std::fs::remove_file(&link).unwrap();
    }

    // A different base.
    let mut other = bytes.clone();
    let last = other.len() - 1;
    other[last] = 1; // trailing padding: tensors and before-bytes still match
    let other_path = dir.write("other.gguf", &other);
    let err = apply(&other_path, patch, dir.path("o1.gguf")).unwrap_err();
    assert!(matches!(err, Error::BaseMismatch(_)), "{err}");
    let mut changed = bytes.clone();
    let v = TensorFile::from_bytes(bytes.clone())
        .unwrap()
        .tensor("v")
        .unwrap()
        .offset as usize;
    changed[v] ^= 1;
    let changed_path = dir.write("changed.gguf", &changed);
    let err = apply(&changed_path, patch, dir.path("o2.gguf")).unwrap_err();
    assert!(matches!(err, Error::BaseMismatch(_)), "{err}");

    // A patch whose declared candidate is wrong: written, checked, removed.
    let text = patch.to_canonical_json().unwrap();
    let forged = text.replace(patch.candidate_root(), &"0".repeat(64));
    let forged = Patch::from_json(&forged).unwrap();
    let err = apply(&base, &forged, dir.path("o3.gguf")).unwrap_err();
    assert!(matches!(err, Error::CandidateMismatch(_)), "{err}");

    // A base with an unknown type id.
    let unknown = gguf(
        "u",
        &[T {
            name: "v",
            dims: &[4],
            ty: common::GGML_UNASSIGNED,
            data: f32s(&[1.0, 2.0, 3.0, 4.0]),
        }],
    );
    let unknown_path = dir.write("unknown.gguf", &unknown);
    let err = apply(&unknown_path, patch, dir.path("o4.gguf")).unwrap_err();
    assert!(matches!(err, Error::RefusedLint(_)), "{err}");
    let file = TensorFile::from_bytes(unknown).unwrap();
    let manifest = file.manifest().unwrap();
    assert!(matches!(
        PatchBuilder::new(&file, &manifest),
        Err(Error::RefusedLint(_))
    ));

    assert_eq!(
        dir.names(),
        [
            "base.gguf",
            "changed.gguf",
            "other.gguf",
            "taken.gguf",
            "unknown.gguf"
        ]
    );
    assert_eq!(std::fs::read(&base).unwrap(), bytes);
}

#[test]
fn a_manifest_of_another_file_is_refused() {
    let file = TensorFile::from_bytes(mixed()).unwrap();
    let mut changed = mixed();
    let at = file.tensor("k").unwrap().offset as usize;
    changed[at] = 0x99;
    let wrong = TensorFile::from_bytes(changed).unwrap().manifest().unwrap();
    let mut builder = PatchBuilder::new(&file, &wrong).unwrap();
    builder.set_elements("v", 0, &[5.0]).unwrap();
    assert!(matches!(builder.finish(), Err(Error::ManifestMismatch(_))));
    let st = TensorFile::from_bytes(st()).unwrap().manifest().unwrap();
    assert!(matches!(
        PatchBuilder::new(&file, &st),
        Err(Error::ManifestMismatch(_))
    ));
}

/// The manifest as JSON, edited, parsed back.
fn edited(manifest: &Manifest, edit: impl FnOnce(&mut Value)) -> Manifest {
    let mut value = serde_json::to_value(manifest).unwrap();
    edit(&mut value);
    Manifest::from_json(&value.to_string()).unwrap()
}

#[test]
fn explain_lists_every_unaccounted_change() {
    let bytes = mixed();
    let (base, built) = author(&bytes, |b| b.set_elements("v", 0, &[5.0]).unwrap());
    let patch = &built.patch;
    let candidate = &built.candidate;
    assert!(explain(&base, candidate, patch).is_explained());

    let other = "1".repeat(64);
    let tampered = [
        edited(candidate, |m| {
            m["metadata"]["general.name"]["sha256"] = other.clone().into()
        }),
        edited(candidate, |m| {
            m["tensors"]["k"]["sha256"] = other.clone().into()
        }),
        edited(candidate, |m| m["unclaimed"][0]["zero"] = false.into()),
        edited(candidate, |m| m["type_table"] = 45.into()),
        edited(candidate, |m| m["tensors"]["v"]["offset"] = 0.into()),
        edited(candidate, |m| m["structure_sha256"] = other.clone().into()),
    ];
    for m in &tampered {
        let e = explain(&base, m, patch);
        assert!(!e.is_explained());
        let members = e
            .findings()
            .iter()
            .filter(|f| matches!(f, Finding::Member { .. }))
            .count();
        assert_eq!(members, 1, "{e}");
        assert!(e.findings().iter().any(|f| matches!(
            f,
            Finding::Root {
                side: Side::Candidate,
                ..
            }
        )));
    }

    // The declared tensor with another digest.
    let wrong_after = edited(candidate, |m| {
        m["tensors"]["v"]["sha256"] = other.clone().into()
    });
    let e = explain(&base, &wrong_after, patch);
    assert!(e.findings().iter().any(|f| matches!(
        f,
        Finding::TensorDigest {
            side: Side::Candidate,
            ..
        }
    )));

    // A real file with one more byte changed, outside the declared tensor.
    let dir = Dir::new();
    let mut extra = bytes.clone();
    let last = extra.len() - 1;
    extra[last] = 0x5a;
    let base_path = dir.write("b.gguf", &bytes);
    let out = dir.path("c.gguf");
    apply(&base_path, patch, &out).unwrap();
    let mut applied = std::fs::read(&out).unwrap();
    applied[last] = 0x5a;
    let actual = TensorFile::from_bytes(applied).unwrap().manifest().unwrap();
    let e = explain(&base, &actual, patch);
    assert!(!e.is_explained());
    let text = e.to_string();
    assert!(
        text.contains("unclaimed") && text.contains("lints"),
        "{text}"
    );

    // Manifests swapped: nothing is explained.
    assert!(!explain(candidate, &base, patch).is_explained());
}

#[test]
fn patch_documents_round_trip_and_bad_ones_are_refused() {
    let (_, built) = author(&mixed(), |b| {
        b.set_elements("v", 0, &[5.0]).unwrap();
        b.set_elements("v", 2, &[6.0]).unwrap();
    });
    let text = built.patch.to_canonical_json().unwrap();
    assert!(text.ends_with("}\n"));
    let parsed = Patch::from_json(&text).unwrap();
    assert_eq!(parsed, built.patch);
    assert_eq!(parsed.sha256().unwrap(), built.patch.sha256().unwrap());

    let value: Value = serde_json::from_str(&text).unwrap();
    let refuses = |edit: &dyn Fn(&mut Value)| {
        let mut v = value.clone();
        edit(&mut v);
        Patch::from_json(&v.to_string()).is_err()
    };
    fn r(v: &mut Value) -> &mut Value {
        &mut v["tensors"]["v"]["ranges"]
    }
    assert!(refuses(&|v| v["extra"] = 1.into()));
    assert!(refuses(&|v| v["schema"] = "selvedge.patch/2".into()));
    assert!(refuses(&|v| r(v)[0]["after"] = "0000A040".into()));
    assert!(refuses(&|v| r(v)[0]["after"] = "0000a0".into()));
    assert!(refuses(&|v| r(v)[0]["after"] = r(v)[0]["before"].clone()));
    assert!(refuses(&|v| r(v)[1]["offset"] = 4.into()), "adjacent");
    assert!(refuses(&|v| r(v)[1]["offset"] = 2.into()), "overlapping");
    assert!(refuses(&|v| r(v)[1]["offset"] = 14.into()), "past the end");
    assert!(refuses(&|v| {
        let ranges = r(v).as_array_mut().unwrap();
        ranges.reverse();
    }));
    assert!(refuses(
        &|v| v["tensors"]["v"]["dtype"] = "unknown(200)".into()
    ));
    assert!(refuses(
        &|v| v["tensors"]["v"]["shape"] = Value::from(vec![2])
    ));
    assert!(refuses(&|v| v["candidate_root"] = v["base_root"].clone()));
    assert!(refuses(
        &|v| v["tensors"]["v"]["after_sha256"] = v["tensors"]["v"]["before_sha256"].clone()
    ));
    assert!(refuses(&|v| v["tensors"]["v"]["offset"] = 1.into()));
    assert!(refuses(&|v| v["tensors"] = serde_json::json!({})));
    // A repeated tensor name, which serde_json::Value cannot express.
    let entry = text
        .split_once("\"tensors\": {\n")
        .unwrap()
        .1
        .rsplit_once("\n  }")
        .unwrap()
        .0;
    let doubled = text.replace(entry, &format!("{entry},\n{entry}"));
    assert!(Patch::from_json(&doubled).is_err());
}

#[test]
fn the_summary_shows_values_and_escapes_names() {
    let name = "w\u{202e}x";
    let bytes = safetensors(&[(name, "F32", &[2], f32s(&[1.0, 2.0]))]);
    let (_, built) = author(&bytes, |b| b.set_elements(name, 1, &[0.5]).unwrap());
    let summary = built.patch.summary();
    assert!(summary.contains("element 1: 2 -> 0.5"), "{summary}");
    assert!(!summary.contains('\u{202e}'), "{summary}");
    assert!(summary.contains("w\\u{202e}x"), "{summary}");
    assert!(summary.contains(built.patch.candidate_root()));
    let (_, built) = author(&mixed(), |b| b.set_bytes("k", 3, &[0xab]).unwrap());
    assert!(built.patch.summary().contains("11 -> ab"));
}

#[test]
fn edit_requests_build_the_same_patch_as_the_builder() {
    let bytes = mixed();
    let file = TensorFile::from_bytes(bytes.clone()).unwrap();
    let manifest = file.manifest().unwrap();
    let request = EditRequest::from_json(
        r#"{"schema": "selvedge.edit-request/1", "edits": [
            {"op": "set_elements", "tensor": "v", "index": 1, "values": [0.1, -2e0]},
            {"op": "set_row", "tensor": "h", "row": 0, "values": [1, 2, 3, 4]},
            {"op": "ablate_column", "tensor": "q", "column": 7},
            {"op": "set_bytes", "tensor": "k", "offset": 0, "hex": "abcd"}
        ]}"#,
    )
    .unwrap();
    let from_request = request.build(&file, &manifest).unwrap();
    let (_, from_builder) = author(&bytes, |b| {
        b.set_elements("v", 1, &[f64::from(0.1f32), -2.0]).unwrap();
        b.set_row("h", 0, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        b.ablate_column("q", 7).unwrap();
        b.set_bytes("k", 0, &[0xab, 0xcd]).unwrap();
    });
    assert_eq!(from_request, from_builder);

    let bad = [
        r#"{"schema": "selvedge.edit-request/1", "edits": []}"#,
        r#"{"schema": "selvedge.edit-request/2", "edits": [{"op": "ablate_row", "tensor": "h", "row": 0}]}"#,
        r#"{"schema": "selvedge.edit-request/1", "edits": [{"op": "scale", "tensor": "h"}]}"#,
        r#"{"schema": "selvedge.edit-request/1", "edits": [{"op": "ablate_row", "tensor": "h", "row": 0, "column": 1}]}"#,
        r#"{"schema": "selvedge.edit-request/1", "edits": [{"op": "set_elements", "tensor": "v", "index": 0, "values": ["nan"]}]}"#,
        r#"{"schema": "selvedge.edit-request/1", "edits": [{"op": "set_elements", "tensor": "v", "index": 0, "values": [true]}]}"#,
        r#"{"schema": "selvedge.edit-request/1", "edits": [{"op": "set_bytes", "tensor": "v", "offset": 0, "hex": "AB"}]}"#,
        r#"{"schema": "selvedge.edit-request/1", "non_finite": "maybe", "edits": [{"op": "ablate_row", "tensor": "h", "row": 0}]}"#,
    ];
    for text in bad {
        assert!(
            matches!(EditRequest::from_json(text), Err(Error::Request(_))),
            "{text}"
        );
    }
    // Non-finite values with the opt-in; a value too large for f16.
    let allowed = EditRequest::from_json(
        r#"{"schema": "selvedge.edit-request/1", "non_finite": "allow", "edits": [
            {"op": "set_elements", "tensor": "v", "index": 0, "values": ["nan", "-inf"]},
            {"op": "set_elements", "tensor": "h", "index": 0, "values": [70000]}
        ]}"#,
    )
    .unwrap();
    let built = allowed.build(&file, &manifest).unwrap();
    let v = &built.patch.tensors()["v"].ranges()[0];
    assert_eq!(v.after(), [0, 0, 0xc0, 0x7f, 0, 0, 0x80, 0xff]);
    assert_eq!(built.patch.tensors()["h"].ranges()[0].after(), [0x00, 0x7c]);
    let refused = EditRequest::from_json(
        r#"{"schema": "selvedge.edit-request/1", "edits": [
            {"op": "set_elements", "tensor": "h", "index": 0, "values": [70000]}]}"#,
    )
    .unwrap();
    assert!(matches!(
        refused.build(&file, &manifest),
        Err(Error::Tensor(_))
    ));
}

#[test]
fn f64_and_bf16_values_are_encoded_exactly_as_specified() {
    let bytes = gguf(
        "f",
        &[
            T {
                name: "d",
                dims: &[2],
                ty: common::GGML_F64,
                data: [1.0f64, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect(),
            },
            T {
                name: "b",
                dims: &[2],
                ty: common::GGML_BF16,
                data: vec![0x80, 0x3f, 0x00, 0x40],
            },
        ],
    );
    let file = TensorFile::from_bytes(bytes).unwrap();
    let manifest = file.manifest().unwrap();
    let request = EditRequest::from_json(
        r#"{"schema": "selvedge.edit-request/1", "edits": [
            {"op": "set_elements", "tensor": "d", "index": 0, "values": [0.1]},
            {"op": "set_elements", "tensor": "b", "index": 1, "values": [0.1]}
        ]}"#,
    )
    .unwrap();
    let built = request.build(&file, &manifest).unwrap();
    assert_eq!(
        built.patch.tensors()["d"].ranges()[0].after(),
        0.1f64.to_le_bytes()
    );
    assert_eq!(built.patch.tensors()["b"].ranges()[0].after(), [0xcd, 0x3d]);
}
