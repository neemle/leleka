//! Pins the draft attention shape rules: the causal geometry and its budget boundaries, and the window shape, half
//! domains and preservation of caller buffers.

use super::{Error, geometry, validate_window};
#[test]
fn mtp_attention_new_causal_geometry_and_budget_boundaries() {
    for (position, width, half_bytes, scratch) in [
        (0, 1, 1024, 25024),
        (62, 63, 64512, 25024),
        (63, 64, 65536, 25024),
        (64, 65, 66560, 49792),
        (32766, 32767, 33553408, 12681472),
        (32767, 32768, 33554432, 12681472),
        (32768, 32768, 33554432, 12681472),
        (262143, 32768, 33554432, 12681472),
    ] {
        let g = geometry(position).unwrap();
        assert_eq!((g.width, g.half_bytes, g.scratch), (width, half_bytes, scratch));
        assert_eq!(g.device_bytes, 2 * half_bytes + scratch + 49152 + 2097152);
    }
    for position in [crate::qwen_forward::contract::serving_cells(), u32::MAX as u64, u64::MAX] {
        assert!(matches!(geometry(position), Err(Error::InvalidPosition)));
    }
}
#[test]
fn mtp_attention_new_window_shape_halfdomains_and_caller_preservation() {
    let g = geometry(0).unwrap();
    let mut keys = vec![0u8; 1024];
    let mut values = vec![0u8; 1024];
    for (i, word) in [0x0001u16, 0x8000, 0x0400, 0x7bff].into_iter().enumerate() {
        keys[2 * i..2 * i + 2].copy_from_slice(&word.to_le_bytes());
        values[1022 - 2 * i..1024 - 2 * i].copy_from_slice(&word.to_le_bytes());
    }
    assert!(validate_window(&keys, &values, &g).is_ok());
    assert_eq!(validate_window(&keys[..1023], &values, &g), Err(Error::InvalidDimension));
    for word in [0x7c00u16, 0xfc00, 0x7e00] {
        let mut bad = values.clone();
        bad[1022..].copy_from_slice(&word.to_le_bytes());
        let before = bad.clone();
        assert_eq!(validate_window(&keys, &bad, &g), Err(Error::NonFinite));
        assert_eq!(bad, before);
    }
}
