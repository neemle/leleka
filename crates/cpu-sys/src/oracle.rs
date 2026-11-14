//! Safe wrappers over the pinned ggml MXFP4 and Q8_0 quantize/dequantize routines (compiled C), used as the oracle
//! that the Rust kernels are compared against; copies buffers to 8-byte aligned storage for ggml structs.

use super::{BLOCK_ELEMS, MXFP4_BLOCK_BYTES, Q8_0_BLOCK_BYTES};

mod ffi {
    unsafe extern "C" {
        pub fn leleka_oracle_mxfp4_block_bytes() -> u32;
        pub fn leleka_oracle_q8_0_block_bytes() -> u32;
        pub fn leleka_oracle_dequantize_mxfp4(blocks: *const u8, out: *mut f32, k: i64);
        pub fn leleka_oracle_quantize_mxfp4(x: *const f32, blocks: *mut u8, k: i64);
        pub fn leleka_oracle_dequantize_q8_0(blocks: *const u8, out: *mut f32, k: i64);
        pub fn leleka_oracle_quantize_q8_0(x: *const f32, blocks: *mut u8, k: i64);
    }
}

/// Block geometry as the pinned ggml compiled it: `(mxfp4_bytes, q8_0_bytes)`.
pub fn block_bytes() -> (usize, usize) {
    // SAFETY: take no arguments and read nothing.
    unsafe {
        (
            ffi::leleka_oracle_mxfp4_block_bytes() as usize,
            ffi::leleka_oracle_q8_0_block_bytes() as usize,
        )
    }
}

/// Copy to storage aligned for ggml's structs (they hold half words).
fn aligned(bytes: &[u8]) -> Vec<u64> {
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    for (i, chunk) in bytes.chunks(8).enumerate() {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        words[i] = u64::from_le_bytes(word);
    }
    words
}

fn unaligned(words: &[u64], len: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.truncate(len);
    bytes
}

/// ggml's `dequantize_row_mxfp4` over whole blocks.
pub fn dequantize_mxfp4(blocks: &[u8]) -> Vec<f32> {
    assert_eq!(blocks.len() % MXFP4_BLOCK_BYTES, 0);
    let n = blocks.len() / MXFP4_BLOCK_BYTES * BLOCK_ELEMS;
    let words = aligned(blocks);
    let mut out = vec![0f32; n];
    // SAFETY: `words` holds all source bytes with 8-byte alignment; `out` has `n` elements.
    unsafe { ffi::leleka_oracle_dequantize_mxfp4(words.as_ptr().cast(), out.as_mut_ptr(), n as i64) };
    out
}

/// ggml's `quantize_row_mxfp4_ref` of `x.len()` floats (a multiple of 32).
pub fn quantize_mxfp4(x: &[f32]) -> Vec<u8> {
    assert_eq!(x.len() % BLOCK_ELEMS, 0);
    let len = x.len() / BLOCK_ELEMS * MXFP4_BLOCK_BYTES;
    let mut words = vec![0u64; len.div_ceil(8)];
    // SAFETY: `words` has at least `len` writable bytes; `x` has `x.len()` floats.
    unsafe { ffi::leleka_oracle_quantize_mxfp4(x.as_ptr(), words.as_mut_ptr().cast(), x.len() as i64) };
    unaligned(&words, len)
}

/// ggml's `dequantize_row_q8_0` over whole blocks.
pub fn dequantize_q8_0(blocks: &[u8]) -> Vec<f32> {
    assert_eq!(blocks.len() % Q8_0_BLOCK_BYTES, 0);
    let n = blocks.len() / Q8_0_BLOCK_BYTES * BLOCK_ELEMS;
    let words = aligned(blocks);
    let mut out = vec![0f32; n];
    // SAFETY: `words` holds all source bytes with 8-byte alignment; `out` has `n` elements.
    unsafe { ffi::leleka_oracle_dequantize_q8_0(words.as_ptr().cast(), out.as_mut_ptr(), n as i64) };
    out
}

/// ggml's `quantize_row_q8_0_ref` of `x.len()` floats (a multiple of 32).
pub fn quantize_q8_0(x: &[f32]) -> Vec<u8> {
    assert_eq!(x.len() % BLOCK_ELEMS, 0);
    let len = x.len() / BLOCK_ELEMS * Q8_0_BLOCK_BYTES;
    let mut words = vec![0u64; len.div_ceil(8)];
    // SAFETY: `words` has at least `len` writable bytes; `x` has `x.len()` floats.
    unsafe { ffi::leleka_oracle_quantize_q8_0(x.as_ptr(), words.as_mut_ptr().cast(), x.len() as i64) };
    unaligned(&words, len)
}
