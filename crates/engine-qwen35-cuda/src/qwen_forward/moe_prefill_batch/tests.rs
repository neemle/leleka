//! Pins the prefill MoE contract: a route row needs distinct in-range ids and finite, ordered unit weights, the
//! shared formats are the six native kinds, device byte counts follow the prompt-path buffer set, and f32 staging is
//! little-endian.

use super::{
    EXPERTS, Error, FF, GdnNativeFormat, MIXED, MoeBf16Profile, MoeWeightDescriptor, SELECTED, device_bytes,
    down_format, f32_bytes, gate_up_format, validate_route_row,
};

fn descending() -> ([i32; SELECTED], [f32; SELECTED]) {
    (std::array::from_fn(|i| (i * 7) as i32), std::array::from_fn(|i| 0.2 - i as f32 * 0.01))
}

#[test]
fn a_route_row_needs_distinct_in_range_ids_and_finite_ordered_unit_weights() {
    let (ids, weights) = descending();
    assert!(validate_route_row(&ids, &weights).is_ok());
    // Equal weights are valid (distinct probabilities may round together).
    assert!(validate_route_row(&ids, &[0.1; SELECTED]).is_ok());
    let mut duplicate = ids;
    duplicate[3] = duplicate[1];
    assert_eq!(validate_route_row(&duplicate, &weights), Err(Error::InvalidExpert));
    let mut high = ids;
    high[0] = EXPERTS as i32;
    assert_eq!(validate_route_row(&high, &weights), Err(Error::InvalidExpert));
    let mut negative = ids;
    negative[0] = -1;
    assert_eq!(validate_route_row(&negative, &weights), Err(Error::InvalidExpert));
    let mut nan = weights;
    nan[2] = f32::NAN;
    assert_eq!(validate_route_row(&ids, &nan), Err(Error::NonFinite));
    let mut over = weights;
    over[0] = 1.5;
    assert_eq!(validate_route_row(&ids, &over), Err(Error::InvalidDimension));
    let mut rising = weights;
    rising.swap(0, 9);
    assert_eq!(validate_route_row(&ids, &rising), Err(Error::InvalidDimension));
}

#[test]
fn shared_formats_are_the_six_real_native_kinds() {
    let key = |raw_kind| MoeWeightDescriptor {
        layer: 0,
        expert: None,
        role: 0,
        raw_kind,
        columns: MIXED,
        rows: FF,
        bytes: 0,
    };
    for (raw, format) in [
        (12, GdnNativeFormat::Q4K),
        (13, GdnNativeFormat::Q5K),
        (14, GdnNativeFormat::Q6K),
        (23, GdnNativeFormat::Iq4Xs),
    ] {
        assert_eq!(gate_up_format(key(raw)).unwrap(), format);
    }
    for (raw, format) in [(8, GdnNativeFormat::Q8_0), (20, GdnNativeFormat::Iq4Nl)] {
        assert_eq!(down_format(key(raw)).unwrap(), format);
    }
    assert!(gate_up_format(key(8)).is_err());
    assert!(down_format(key(12)).is_err());
}

#[test]
fn device_bytes_follow_the_prompt_path_buffer_set() {
    let high = device_bytes(64, MoeBf16Profile::HighOnly, false).unwrap();
    let low = device_bytes(64, MoeBf16Profile::HighPlusLow, false).unwrap();
    assert_eq!(low - high, 64 * MIXED * 2);
    let combined = device_bytes(64, MoeBf16Profile::HighOnly, true).unwrap();
    assert_eq!(combined - high, 64 * MIXED * 4);
    // 64 rows: mixed 655,360 + images 2 x 327,680 + logits 131,072 + ids/weights 2 x 2,560
    // + sgate/sup 2 x 163,840 + H 81,920 + shared 655,360 + sg 256.
    assert_eq!(high, 655_360 + 2 * 327_680 + 131_072 + 2 * 2_560 + 2 * 163_840 + 81_920 + 655_360 + 256);
}

#[test]
fn f32_staging_is_little_endian() {
    assert_eq!(f32_bytes(&[1.0, -2.0]).unwrap(), [0, 0, 128, 63, 0, 0, 0, 192]);
}
