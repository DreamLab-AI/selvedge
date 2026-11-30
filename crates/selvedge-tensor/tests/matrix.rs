//! Rows, columns and dimension order of 2-D tensors in both formats.
//!
//! Every fixture is non-square, so a transposed reading cannot pass.
//! Safetensors has no Q8_0 dtype, so Q8_0 is covered for GGUF only.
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

use common::*;
use safetensors::Dtype as St;
use selvedge_tensor::{DimOrder, Dtype, Error, TensorFile};

/// Two rows of three values, in storage (row-major) order.
const VALUES: [f32; 6] = [1.0, -2.0, 0.5, 4.0, 0.25, -8.0];
const ROWS: [[f32; 3]; 2] = [[1.0, -2.0, 0.5], [4.0, 0.25, -8.0]];

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect()
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
        .collect()
}

/// Checks a 2 x 3 tensor (two runs of three) in either format.
fn check_two_by_three(file: &TensorFile, name: &str) {
    let t = file.tensor(name).unwrap();
    assert_eq!((t.rows(), t.cols()), (Some(2), Some(3)), "{name}");
    assert_eq!(file.to_f32(t).unwrap(), VALUES, "{name} storage order");
    for (r, row) in ROWS.iter().enumerate() {
        assert_eq!(file.row_f32(t, r as u64).unwrap(), row, "{name} row {r}");
        let bytes = file.row_bytes(t, r as u64).unwrap();
        let width = t.len as usize / 2;
        let whole = file.bytes(t).unwrap();
        assert_eq!(
            bytes,
            &whole[r * width..(r + 1) * width],
            "{name} row bytes {r}"
        );
    }
    for c in 0..3 {
        let column: Vec<f32> = ROWS.iter().map(|row| row[c]).collect();
        assert_eq!(
            file.column_f32(t, c as u64).unwrap(),
            column,
            "{name} column {c}"
        );
    }
    assert!(matches!(
        file.row_f32(t, 2),
        Err(Error::IndexOutOfRange {
            index: 2,
            len: 2,
            ..
        })
    ));
    assert!(matches!(
        file.column_f32(t, 3),
        Err(Error::IndexOutOfRange {
            index: 3,
            len: 3,
            ..
        })
    ));
}

#[test]
fn gguf_shape_a_b_is_b_rows_of_a_contiguous_elements() {
    // GGUF lists ne[0] first: shape [3, 2] is 2 rows of 3.
    let built = Gguf::new(3)
        .tensor("f32", &[3, 2], GGML_F32, f32_bytes(&VALUES))
        .tensor("f16", &[3, 2], GGML_F16, f16_bytes(&VALUES))
        .tensor("bf16", &[3, 2], GGML_BF16, bf16_bytes(&VALUES))
        .build();
    let file = open(&built.bytes);
    for name in ["f32", "f16", "bf16"] {
        let t = file.tensor(name).unwrap();
        assert_eq!(t.dim_order, DimOrder::InnermostFirst);
        assert_eq!(t.shape, [3, 2]);
        check_two_by_three(&file, name);
    }
}

#[test]
fn safetensors_shape_a_b_is_a_rows_of_b_contiguous_elements() {
    // Safetensors is row-major: shape [2, 3] is 2 rows of 3.
    let bytes = safetensors_file(
        &[
            ("f32", St::F32, vec![2, 3], f32_bytes(&VALUES)),
            ("f16", St::F16, vec![2, 3], f16_bytes(&VALUES)),
            ("bf16", St::BF16, vec![2, 3], bf16_bytes(&VALUES)),
        ],
        &[],
    );
    let file = open(&bytes);
    for name in ["f32", "f16", "bf16"] {
        let t = file.tensor(name).unwrap();
        assert_eq!(t.dim_order, DimOrder::OutermostFirst);
        assert_eq!(t.shape, [2, 3]);
        check_two_by_three(&file, name);
    }
}

/// Scale of block `b` of row `r` in the Q8_0 fixture (exact in f16).
fn q8_scale(r: usize, b: usize) -> f32 {
    [0.5, 1.0, 2.0, 0.25, 4.0, 1.5][r * 2 + b]
}

/// Quant `i` of block `b` of row `r`.
fn q8_quant(r: usize, b: usize, i: usize) -> i8 {
    (i as i8) - 16 + (r as i8) * 3 - (b as i8) * 5
}

#[test]
fn q8_0_rows_and_columns_in_a_three_by_sixty_four_tensor() {
    // GGUF shape [64, 3]: 3 rows of 64 elements, two 34-byte blocks a row.
    let mut data = Vec::new();
    for r in 0..3 {
        for b in 0..2 {
            data.extend_from_slice(&half::f16::from_f32(q8_scale(r, b)).to_le_bytes());
            data.extend((0..32).map(|i| q8_quant(r, b, i) as u8));
        }
    }
    let built = Gguf::new(3).tensor("q", &[64, 3], GGML_Q8_0, data).build();
    let file = open(&built.bytes);
    let t = file.tensor("q").unwrap();
    assert_eq!((t.rows(), t.cols()), (Some(3), Some(64)));
    let value = |r: usize, c: usize| q8_scale(r, c / 32) * f32::from(q8_quant(r, c / 32, c % 32));
    let all = file.to_f32(t).unwrap();
    for r in 0..3 {
        let row: Vec<f32> = (0..64).map(|c| value(r, c)).collect();
        assert_eq!(file.row_f32(t, r as u64).unwrap(), row, "row {r}");
        assert_eq!(&all[r * 64..(r + 1) * 64], row.as_slice(), "storage order");
        assert_eq!(file.row_bytes(t, r as u64).unwrap().len(), 68);
    }
    for c in [0usize, 5, 31, 32, 40, 63] {
        let column: Vec<f32> = (0..3).map(|r| value(r, c)).collect();
        assert_eq!(file.column_f32(t, c as u64).unwrap(), column, "column {c}");
    }
}

#[test]
fn decode_f32_into_takes_any_whole_block_slice() {
    let mut out = vec![99.0];
    Dtype::F16
        .decode_f32_into(&f16_bytes(&[1.0, -2.0]), &mut out)
        .unwrap();
    assert_eq!(out, [99.0, 1.0, -2.0], "appends");
    assert!(matches!(
        Dtype::F16.decode_f32_into(&[0, 0, 0], &mut out),
        Err(Error::PartialBlock { len: 3, .. })
    ));
    assert_eq!(out.len(), 3, "unchanged on error");
    assert!(matches!(
        Dtype::Q4K.decode_f32_into(&[0; 144], &mut out),
        Err(Error::Unsupported(Dtype::Q4K))
    ));
    let mut block = vec![0x00, 0x40]; // d = 2.0
    block.extend((0..32).map(|i: i8| i.to_le_bytes()[0]));
    let mut values = Vec::new();
    Dtype::Q8_0.decode_f32_into(&block, &mut values).unwrap();
    assert_eq!(values[31], 62.0);
    assert!(Dtype::Q8_0
        .decode_f32_into(&block[..33], &mut values)
        .is_err());
}

#[test]
fn rows_and_columns_refuse_what_they_cannot_read() {
    let built = Gguf::new(3)
        .tensor("v", &[4], GGML_F32, f32_bytes(&[1.0; 4]))
        .tensor("k", &[256, 2], GGML_Q4_K, vec![0; 288])
        .tensor("cube", &[2, 2, 2], GGML_F32, f32_bytes(&[0.0; 8]))
        .build();
    let file = open(&built.bytes);
    let v = file.tensor("v").unwrap();
    assert_eq!((v.rows(), v.cols()), (None, None));
    assert!(matches!(
        file.row_f32(v, 0),
        Err(Error::NotMatrix { dims: 1, .. })
    ));
    let cube = file.tensor("cube").unwrap();
    assert!(matches!(
        file.column_f32(cube, 0),
        Err(Error::NotMatrix { dims: 3, .. })
    ));
    let k = file.tensor("k").unwrap();
    assert_eq!(
        file.row_bytes(k, 1).unwrap().len(),
        144,
        "raw rows of any known type"
    );
    assert!(matches!(
        file.row_f32(k, 0),
        Err(Error::Unsupported(Dtype::Q4K))
    ));
    assert!(matches!(
        file.column_f32(k, 0),
        Err(Error::Unsupported(Dtype::Q4K))
    ));
    let other = open(&sample(3).build().bytes);
    assert!(matches!(other.row_f32(v, 0), Err(Error::Foreign(_))));
}
