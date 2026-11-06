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

/// Checks the GGUF reader and the pinned C decoder agree on the kind and that `source` and `destination` are whole,
/// matching block runs; returns the element count for the C call.
fn checked_elements(kind: u32, source: &[u8], destination_len: usize) -> Result<i64, String> {
    let (block_elements, block_bytes) =
        gguf::block_geometry(kind).ok_or_else(|| format!("unsupported GGUF source kind {kind}"))?;
    // The GGUF reader and the pinned C decoder must agree before the C code
    // can read blocks. A mismatch could otherwise read past the source slice.
    if u64::from(unsafe { strata_ggml_block_bytes(kind) }) != block_bytes {
        return Err(format!("ggml block geometry differs for GGUF kind {kind}"));
    }
    if source.is_empty()
        || !(source.len() as u64).is_multiple_of(block_bytes)
        || source.len() as u64 / block_bytes * block_elements != destination_len as u64
    {
        return Err("GGUF dequantization block shape mismatch".into());
    }
    i64::try_from(destination_len).map_err(|_| "GGUF chunk is too large".to_string())
}

/// Calls `call` with a 16-byte aligned pointer to the bytes of `source`, copying them when `source` is not aligned.
fn with_aligned_source<T>(source: &[u8], call: impl FnOnce(*const u8) -> T) -> T {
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
    call(pointer)
}

pub fn decode_into(kind: u32, source: &[u8], destination: &mut [f32]) -> Result<(), String> {
    let elements = checked_elements(kind, source, destination.len())?;
    let destination = destination.as_mut_ptr();
    // SAFETY: all lengths and alignment are checked above; the C switch calls
    // only the pinned ggml function for this kind and fills `destination`.
    let status = with_aligned_source(source, |pointer| unsafe {
        strata_ggml_dequantize(kind, pointer, destination, elements)
    });
    if status != 0 {
        return Err(format!(
            "ggml dequantization does not support GGUF kind {kind}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
