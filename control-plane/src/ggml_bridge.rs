//! Pinned ggml CPU dequantization for offline model preparation. The C source
//! is built into this binary; production serving still uses the native engine.

use std::ffi::c_int;

use crate::gguf;

unsafe extern "C" {
    fn strata_ggml_block_bytes(kind: u32) -> u32;
    fn strata_ggml_dequantize(
        kind: u32,
        source: *const u8,
        destination: *mut f32,
        elements: i64,
    ) -> c_int;
}

pub fn decode_into(kind: u32, source: &[u8], destination: &mut [f32]) -> Result<(), String> {
    let (block_elements, block_bytes) =
        gguf::block_geometry(kind).ok_or_else(|| format!("unsupported GGUF source kind {kind}"))?;
    // The GGUF reader and the pinned C decoder must agree before the C code
    // can read blocks. A mismatch could otherwise read past the source slice.
    if u64::from(unsafe { strata_ggml_block_bytes(kind) }) != block_bytes {
        return Err(format!("ggml block geometry differs for GGUF kind {kind}"));
    }
    if source.is_empty()
        || !(source.len() as u64).is_multiple_of(block_bytes)
        || source.len() as u64 / block_bytes * block_elements != destination.len() as u64
    {
        return Err("GGUF dequantization block shape mismatch".into());
    }
    let elements = i64::try_from(destination.len()).map_err(|_| "GGUF chunk is too large")?;
    // ggml block structs include f16 words; guarantee their pointer alignment
    // even when a caller supplies an arbitrary byte slice.
    let mut aligned = Vec::<u128>::new();
    let pointer = if source.as_ptr().align_offset(16) == 0 {
        source.as_ptr()
    } else {
        aligned.resize(source.len().div_ceil(16), 0);
        // SAFETY: `aligned` has at least `source.len()` initialized bytes and
        // the allocations do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                source.as_ptr(),
                aligned.as_mut_ptr().cast::<u8>(),
                source.len(),
            );
        }
        aligned.as_ptr().cast::<u8>()
    };
    // SAFETY: all lengths and alignment are checked above; the C switch calls
    // only the pinned ggml function for this kind and fills `destination`.
    let status =
        unsafe { strata_ggml_dequantize(kind, pointer, destination.as_mut_ptr(), elements) };
    if status != 0 {
        return Err(format!(
            "ggml dequantization does not support GGUF kind {kind}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iq3_s;

    #[test]
    fn pinned_ggml_block_sizes_match_gguf_geometry() {
        for kind in [
            2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 29, 42,
        ] {
            assert_eq!(
                u64::from(unsafe { strata_ggml_block_bytes(kind) }),
                gguf::block_geometry(kind).unwrap().1,
                "kind {kind}"
            );
        }
    }

    #[test]
    fn pinned_ggml_iq3_matches_independent_rust_decoder() {
        let mut block = [0u8; iq3_s::BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for (index, byte) in block[2..66].iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(3);
        }
        block[74] = 0x55;
        let mut decoded = [0.0f32; 256];
        decode_into(21, &block, &mut decoded).unwrap();
        assert_eq!(decoded, iq3_s::decode_block(&block).unwrap());
    }

    #[test]
    fn q8_0_and_q2_0_match_known_block_values() {
        let mut q8 = [0u8; 34];
        q8[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for (index, byte) in q8[2..].iter_mut().enumerate() {
            *byte = (index as i8 - 16) as u8;
        }
        let mut values = [0.0f32; 32];
        decode_into(8, &q8, &mut values).unwrap();
        assert_eq!(values[0], -16.0);
        assert_eq!(values[31], 15.0);

        let mut q2 = [0u8; 18];
        q2[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let mut values = [0.0f32; 64];
        decode_into(42, &q2, &mut values).unwrap();
        assert!(values.iter().all(|value| *value == -1.0));
    }
}
