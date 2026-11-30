//! The value encoders: round trips through the decoders, pinned bytes, and
//! the Q8_0 reference quantiser.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

use selvedge_tensor::{Dtype, Error, NonFinite};

fn encode32(dtype: Dtype, values: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    dtype
        .encode_f32_into(values, NonFinite::Reject, &mut out)
        .unwrap_or_else(|e| panic!("{dtype} {values:?}: {e}"));
    out
}

fn encode64(dtype: Dtype, values: &[f64], policy: NonFinite) -> selvedge_tensor::Result<Vec<u8>> {
    let mut out = Vec::new();
    dtype.encode_f64_into(values, policy, &mut out)?;
    Ok(out)
}

fn decode(dtype: Dtype, bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    dtype.decode_f32_into(bytes, &mut out).unwrap();
    out
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn every_finite_f16_and_bf16_bit_pattern_round_trips_bitwise() {
    for dtype in [Dtype::F16, Dtype::Bf16] {
        for bits in 0..=u16::MAX {
            let stored = bits.to_le_bytes();
            let value = decode(dtype, &stored)[0];
            if value.is_nan() {
                continue;
            }
            let mut out = Vec::new();
            dtype
                .encode_f32_into(&[value], NonFinite::Allow, &mut out)
                .unwrap();
            assert_eq!(out, stored, "{dtype} bits {bits:#06x}");
        }
    }
}

#[test]
fn f32_and_f64_round_trip_bitwise() {
    let samples = [
        0.0f32,
        -0.0,
        1.0,
        -2.5,
        0.1,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
        f32::MIN,
        1e-30,
    ];
    for v in samples {
        let bytes = encode32(Dtype::F32, &[v]);
        assert_eq!(bytes, v.to_le_bytes());
        assert_eq!(decode(Dtype::F32, &bytes)[0].to_bits(), v.to_bits());
        let wide = encode32(Dtype::F64, &[v]);
        assert_eq!(wide, f64::from(v).to_le_bytes(), "widening is exact");
    }
    for v in [0.1f64, -1e300, f64::MIN_POSITIVE, 5e-324, -0.0] {
        let bytes = encode64(Dtype::F64, &[v], NonFinite::Reject).unwrap();
        assert_eq!(bytes, v.to_le_bytes());
    }
}

#[test]
fn rounding_is_to_nearest_ties_to_even_and_pinned() {
    // 1 + 2^-11 lies halfway between 1 and 1 + 2^-10: ties to the even 1.0.
    // 1 + 3 * 2^-11 lies halfway between 1 + 2^-10 and 1 + 2^-9: up to even.
    let tie_down = 1.0 + 2f32.powi(-11);
    let tie_up = 1.0 + 3.0 * 2f32.powi(-11);
    assert_eq!(hex(&encode32(Dtype::F16, &[tie_down, tie_up])), "003c023c");
    assert_eq!(hex(&encode32(Dtype::F16, &[0.1])), "662e");
    assert_eq!(hex(&encode32(Dtype::Bf16, &[0.1])), "cd3d");
    // bf16 ties: 1 + 2^-8 is halfway between 1 and 1 + 2^-7.
    assert_eq!(hex(&encode32(Dtype::Bf16, &[1.0 + 2f32.powi(-8)])), "803f");
    assert_eq!(hex(&encode32(Dtype::F16, &[65519.0])), "ff7b");
    // Through binary32: 0.1 in binary64 rounds to the binary32 0.1 first.
    let via64 = encode64(Dtype::F16, &[0.1], NonFinite::Reject).unwrap();
    assert_eq!(hex(&via64), "662e");
    let f32_bits = encode64(Dtype::F32, &[0.1], NonFinite::Reject).unwrap();
    assert_eq!(f32_bits, 0.1f32.to_le_bytes());
}

#[test]
fn non_finite_values_follow_the_policy() {
    let refuse = |dtype: Dtype, v: f32| {
        let mut out = vec![9];
        let mut values = vec![1.0, v];
        if dtype == Dtype::Q8_0 {
            values.resize(32, 0.0);
        }
        let err = dtype
            .encode_f32_into(&values, NonFinite::Reject, &mut out)
            .unwrap_err();
        assert!(
            matches!(err, Error::Unencodable { index: 1, .. }),
            "{dtype} {v}: {err}"
        );
        assert_eq!(out, [9], "output untouched on error");
    };
    for dtype in [Dtype::F32, Dtype::F16, Dtype::Bf16, Dtype::F64, Dtype::Q8_0] {
        refuse(dtype, f32::NAN);
        refuse(dtype, f32::INFINITY);
        refuse(dtype, f32::NEG_INFINITY);
    }
    // Finite but too large: 65520 rounds to infinity in f16.
    refuse(Dtype::F16, 65520.0);
    refuse(Dtype::Bf16, f32::MAX);
    assert!(encode64(Dtype::F32, &[1e39], NonFinite::Reject).is_err());

    let allow = |dtype: Dtype, values: &[f32]| {
        let mut out = Vec::new();
        dtype
            .encode_f32_into(values, NonFinite::Allow, &mut out)
            .unwrap();
        hex(&out)
    };
    let nan = f32::from_bits(0xffc0_1234); // negative, with a payload
    assert_eq!(
        allow(Dtype::F16, &[65520.0, -f32::INFINITY, nan]),
        "007c00fc007e"
    );
    assert_eq!(allow(Dtype::Bf16, &[nan]), "c07f");
    assert_eq!(allow(Dtype::F32, &[nan]), "0000c07f");
    assert_eq!(allow(Dtype::F64, &[nan]), "000000000000f87f");
    assert_eq!(
        hex(&encode64(Dtype::F32, &[-1e39], NonFinite::Allow).unwrap()),
        "000080ff"
    );
    // Q8_0 refuses non-finite values whatever the policy.
    let mut block = [0.0f32; 32];
    block[3] = f32::NAN;
    let mut out = Vec::new();
    assert!(Dtype::Q8_0
        .encode_f32_into(&block, NonFinite::Allow, &mut out)
        .is_err());
    assert!(encode64(Dtype::Q8_0, &[1e39; 32], NonFinite::Allow).is_err());
}

// Expected bytes below come from an independent numpy mirror of gguf-py's
// `Q8_0.quantize_blocks`, which gguf-py states is bit-exact with
// `quantize_row_q8_0_ref` in llama.cpp's ggml-quants.c.

#[test]
fn q8_0_matches_the_reference_quantiser() {
    let ramp: Vec<f32> = (0..32).map(|i| i as f32 * 0.37 - 5.0).collect();
    assert_eq!(
        hex(&encode32(Dtype::Q8_0, &ramp)),
        "852a9ea5acb4bbc2c9d1d8dfe6eef5fc040b121921282f363e454c535b626970787f"
    );
    // amax 127 gives d = 1: halves round away from zero (2.5 -> 3, -0.5 -> -1).
    let mut ties = [0.0f32; 32];
    ties[..7].copy_from_slice(&[127.0, 2.5, -2.5, 0.5, -0.5, 1.49, -126.5]);
    assert_eq!(
        hex(&encode32(Dtype::Q8_0, &ties)),
        "003c7f03fd01ff018100000000000000000000000000000000000000000000000000"
    );
    // d == 0: the scale and every quant are zero.
    assert_eq!(encode32(Dtype::Q8_0, &[0.0; 32]), [0u8; 34]);
    assert_eq!(encode32(Dtype::Q8_0, &[-0.0; 32]), [0u8; 34]);
    // Two blocks are encoded independently.
    let mut two = ties.to_vec();
    two.extend_from_slice(&[0.0; 32]);
    let bytes = encode32(Dtype::Q8_0, &two);
    assert_eq!(bytes.len(), 68);
    assert_eq!(bytes[34..], [0u8; 34]);
}

#[test]
fn q8_0_decodes_within_half_a_step_and_refuses_unrepresentable_scales() {
    let values: Vec<f32> = (0..64)
        .map(|i| ((i * 37 % 64) as f32 - 31.0) * 0.123)
        .collect();
    let bytes = encode32(Dtype::Q8_0, &values);
    let back = decode(Dtype::Q8_0, &bytes);
    for (block, chunk) in values.chunks(32).enumerate() {
        let amax = chunk.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let step = amax / 127.0;
        for (j, v) in chunk.iter().enumerate() {
            let got = back[block * 32 + j];
            assert!((got - v).abs() <= step * 0.51, "{v} decoded as {got}");
        }
    }
    let mut out = Vec::new();
    let partial = Dtype::Q8_0.encode_f32_into(&[0.0; 31], NonFinite::Reject, &mut out);
    assert!(matches!(
        partial,
        Err(Error::PartialBlockValues { count: 31, .. })
    ));
    // A scale above the binary16 range.
    let mut big = [0.0f32; 32];
    big[0] = 9e6;
    let err = Dtype::Q8_0
        .encode_f32_into(&big, NonFinite::Reject, &mut out)
        .unwrap_err();
    assert!(matches!(err, Error::Unencodable { index: 0, .. }), "{err}");
    // A d so small that 1 / d overflows binary32.
    let mut tiny = [0.0f32; 64];
    tiny[40] = 1e-38;
    let err = Dtype::Q8_0
        .encode_f32_into(&tiny, NonFinite::Reject, &mut out)
        .unwrap_err();
    assert!(matches!(err, Error::Unencodable { index: 32, .. }), "{err}");
    assert!(out.is_empty());
}

#[test]
fn other_dtypes_are_refused_by_name() {
    for dtype in [Dtype::Q4K, Dtype::I32, Dtype::U8, Dtype::Unknown(200)] {
        assert!(!dtype.can_encode());
        let mut out = Vec::new();
        let err = dtype
            .encode_f32_into(&[0.0], NonFinite::Reject, &mut out)
            .unwrap_err();
        assert!(matches!(err, Error::CannotEncode(d) if d == dtype));
        assert!(encode64(dtype, &[0.0], NonFinite::Reject).is_err());
    }
}
