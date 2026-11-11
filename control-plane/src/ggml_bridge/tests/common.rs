//! Helpers shared by the bit-parity tests of every quant family.

/// Calls `check` with a source of `len` bytes that is 16-byte aligned, or sits exactly one byte past an alignment.
pub(super) fn with_source(len: usize, unaligned: bool, check: impl FnOnce(&mut [u8])) {
    let mut storage = vec![0u8; len + 16];
    let start = storage.as_ptr().align_offset(16) + usize::from(unaligned);
    let source = &mut storage[start..start + len];
    assert_eq!(
        source.as_ptr().align_offset(16),
        if unaligned { 15 } else { 0 }
    );
    check(source);
}

/// Wrong input or output lengths are refused by the Rust decoder and by the C bridge, and leave the output untouched.
pub(super) fn assert_shape_refusals(
    kind: u32,
    source: &[u8],
    cases: &[(usize, usize)],
    rust: impl Fn(&[u8], &mut [f32]) -> Result<(), String>,
) {
    for &(input_len, output_len) in cases {
        let mut output = vec![123.0; output_len];
        assert!(rust(&source[..input_len], &mut output).is_err());
        assert!(output.iter().all(|value| *value == 123.0));
        assert!(super::super::decode_into(kind, &source[..input_len], &mut output).is_err());
        assert!(output.iter().all(|value| *value == 123.0));
    }
}
