//! Hostile counts and lengths, duplicates, bad shapes and tensors out of range.

#[allow(unused_imports)]
use super::*;

fn assert_huge_tensor_count_is_limited() {
    // 2^40 tensors
    let mut bytes = Builder::new().build();
    bytes[8..16].copy_from_slice(&(1u64 << 40).to_le_bytes());
    assert_eq!(read(&bytes).unwrap_err(), GgufError::LimitExceeded("tensor count"));
    // a string claiming 2^50 bytes
    let mut b = Builder::new();
    b.kvs.extend((1u64 << 50).to_le_bytes());
    b.kv_count = 1;
    assert!(matches!(read(&b.build()).unwrap_err(), GgufError::LimitExceeded(_)));
}

fn assert_array_longer_than_the_file_is_truncated() {
    // an array claiming more elements than the file has bytes
    let mut b = Builder::new();
    put_str(&mut b.kvs, "k");
    b.kvs.extend(9u32.to_le_bytes());
    b.kvs.extend(0u32.to_le_bytes());
    b.kvs.extend((1_000_000u64).to_le_bytes());
    b.kv_count = 1;
    assert_eq!(read(&b.build()).unwrap_err(), GgufError::Truncated("array"));
}

#[test]
fn hostile_counts_and_lengths_are_bounded_before_allocation() {
    assert_huge_tensor_count_is_limited();
    assert_array_longer_than_the_file_is_truncated();
    // nesting beyond the limit
    let mut b = Builder::new();
    put_str(&mut b.kvs, "k");
    for _ in 0..6 {
        b.kvs.extend(9u32.to_le_bytes());
        b.kvs.extend(9u32.to_le_bytes());
        b.kvs.extend(1u64.to_le_bytes());
    }
    b.kv_count = 1;
    let mut bytes = b.build();
    // fix up: the first value type is the outer array's own type code (9) written above
    bytes.extend(std::iter::repeat_n(0u8, 64));
    assert!(read(&bytes).is_err());
}

#[test]
fn rejects_duplicate_names_and_keys() {
    let bytes = Builder::new().kv_u32("a", 1).kv_u32("a", 2).build();
    assert_eq!(read(&bytes).unwrap_err(), GgufError::DuplicateKey("a".into()));
    let bytes = Builder::new()
        .tensor("t", &[32], 8, 0)
        .tensor("t", &[32], 8, 64)
        .data(256)
        .build();
    assert_eq!(read(&bytes).unwrap_err(), GgufError::DuplicateTensor("t".into()));
}

#[test]
fn rejects_bad_shapes_unknown_types_and_bad_alignment() {
    let bytes = Builder::new().tensor("t", &[33], 8, 0).data(256).build();
    assert_eq!(read(&bytes).unwrap_err(), GgufError::BadShape("t".into()));
    let bytes = Builder::new().tensor("t", &[0], 0, 0).data(256).build();
    assert_eq!(read(&bytes).unwrap_err(), GgufError::BadShape("t".into()));
    let bytes = Builder::new().tensor("t", &[u64::MAX, 2], 0, 0).data(256).build();
    assert_eq!(read(&bytes).unwrap_err(), GgufError::BadShape("t".into()));
    let bytes = Builder::new().tensor("t", &[32], 4242, 0).data(256).build();
    assert_eq!(
        read(&bytes).unwrap_err(),
        GgufError::UnknownTensorType {
            tensor: "t".into(),
            code: 4242
        }
    );
    let bytes = Builder::new().kv_u32("general.alignment", 24).build();
    assert_eq!(read(&bytes).unwrap_err(), GgufError::BadAlignment(24));
}

#[test]
fn rejects_out_of_range_misaligned_and_overlapping_tensors() {
    // 32 Q8_0 elements = 34 bytes, but only 16 bytes of data follow
    let bytes = Builder::new().tensor("t", &[32], 8, 0).data(16).build();
    assert_eq!(read(&bytes).unwrap_err(), GgufError::OffsetOutOfRange("t".into()));
    let bytes = Builder::new().tensor("t", &[32], 8, 5).data(256).build();
    assert_eq!(read(&bytes).unwrap_err(), GgufError::MisalignedOffset("t".into()));
    let bytes = Builder::new()
        .tensor("a", &[64], 8, 0)
        .tensor("b", &[32], 8, 32)
        .data(256)
        .build();
    assert!(matches!(read(&bytes).unwrap_err(), GgufError::Overlap(_, _)));
    // adjacent but not overlapping is fine (34 bytes padded to 64 by alignment)
    let bytes = Builder::new()
        .tensor("a", &[32], 8, 0)
        .tensor("b", &[32], 8, 64)
        .data(128)
        .build();
    assert!(read(&bytes).is_ok());
}
