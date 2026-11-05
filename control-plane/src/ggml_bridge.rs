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
mod tests;
