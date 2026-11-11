//! Pure functions that repack GGML blocks into the layouts the shaders read.

#[allow(unused_imports)]
use super::*;

// ---- repacking (pure functions, tested without a GPU) ----

pub(super) fn le_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks(4)
        .map(|c| {
            let mut w = [0u8; 4];
            w[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(w)
        })
        .collect()
}

/// Blocks per thread's share of a repack, a multiple of 4 so that packed scale words never straddle two
/// shares; 0 means "do it on this thread" (small inputs).
pub(super) fn repack_share(blocks: usize) -> usize {
    const SERIAL_BELOW: usize = 1 << 14;
    if blocks < SERIAL_BELOW {
        return 0;
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    blocks.div_ceil(threads).next_multiple_of(4)
}

pub(super) fn q8_0_share(blocks: &[u8], quants: &mut [u32], scales: &mut [u32]) {
    let n = blocks.len() / Q8_0_BYTES;
    for (i, block) in blocks.as_chunks::<Q8_0_BYTES>().0.iter().enumerate() {
        let half = u32::from(u16::from_le_bytes([block[0], block[1]]));
        scales[i / 2] |= half << (16 * (i % 2));
        for (j, word) in block[2..].as_chunks::<4>().0.iter().enumerate() {
            quants[i * 8 + j] = u32::from_le_bytes(*word);
        }
    }
    debug_assert!(n.div_ceil(2) <= scales.len());
}

/// ggml Q8_0 blocks (half scale, 32 int8) to int8 words (8 per block) and half scales packed two per word.
pub fn repack_q8_0(blocks: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let n = blocks.len() / Q8_0_BYTES;
    let blocks = &blocks[..n * Q8_0_BYTES];
    let mut quants = vec![0u32; n * 8];
    let mut scales = vec![0u32; n.div_ceil(2)];
    let share = repack_share(n);
    if share == 0 {
        q8_0_share(blocks, &mut quants, &mut scales);
    } else {
        std::thread::scope(|scope| {
            for ((b, q), s) in blocks
                .chunks(share * Q8_0_BYTES)
                .zip(quants.chunks_mut(share * 8))
                .zip(scales.chunks_mut(share / 2))
            {
                scope.spawn(move || q8_0_share(b, q, s));
            }
        });
    }
    (quants, scales)
}

pub(super) fn mxfp4_share(blocks: &[u8], nibbles: &mut [u32], exponents: &mut [u32]) {
    for (i, block) in blocks.as_chunks::<MXFP4_BYTES>().0.iter().enumerate() {
        exponents[i / 4] |= u32::from(block[0]) << (8 * (i % 4));
        for (j, word) in block[1..].as_chunks::<4>().0.iter().enumerate() {
            nibbles[i * 4 + j] = u32::from_le_bytes(*word);
        }
    }
}

/// ggml MXFP4 blocks (E8M0 scale byte, 16 nibble bytes) to nibble words (4 per block) and E8M0 bytes packed
/// four per word.
pub fn repack_mxfp4(blocks: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let n = blocks.len() / MXFP4_BYTES;
    let blocks = &blocks[..n * MXFP4_BYTES];
    let mut nibbles = vec![0u32; n * 4];
    let mut exponents = vec![0u32; n.div_ceil(4)];
    let share = repack_share(n);
    if share == 0 {
        mxfp4_share(blocks, &mut nibbles, &mut exponents);
    } else {
        std::thread::scope(|scope| {
            for ((b, nb), ex) in blocks
                .chunks(share * MXFP4_BYTES)
                .zip(nibbles.chunks_mut(share * 4))
                .zip(exponents.chunks_mut(share / 4))
            {
                scope.spawn(move || mxfp4_share(b, nb, ex));
            }
        });
    }
    (nibbles, exponents)
}

/// ggml Q8_0 activation blocks to int8 words and f32 scales.
pub fn repack_activations(blocks: &[u8]) -> (Vec<u32>, Vec<f32>) {
    let mut quants = Vec::with_capacity(blocks.len() / Q8_0_BYTES * 8);
    let mut scales = Vec::with_capacity(blocks.len() / Q8_0_BYTES);
    for block in blocks.as_chunks::<Q8_0_BYTES>().0 {
        scales.push(half_to_f32(u16::from_le_bytes([block[0], block[1]])));
        quants.extend(le_words(&block[2..]));
    }
    (quants, scales)
}

pub(super) fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1F);
    let man = f32::from(bits & 0x3FF);
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => {
            if man == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}
