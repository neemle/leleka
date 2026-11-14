//! Fake quantization and KAR round-trip probes applied to weights while loading.

use super::{BLOCK, MXFP4_BYTES, ModelError, Q8_0_BYTES, f32_to_half_bits, half_to_f32};

/// EXPERIMENTAL, quality probe only: `LELEKA_EXPERIMENTAL_FAKE_BITS=N` re-rounds the attention and output Q8_0
/// weights to an N-bit symmetric grid per block of 32 (absmax scale in half precision) while keeping them in Q8_0
/// storage, to measure how much quality an N-bit (plus 0.5 bit of scale) format would cost. Gives no speed-up.
pub(super) fn fake_bits_for(name: &str) -> Option<u32> {
    if !(name.contains("attn_") || name == "output.weight") {
        return None;
    }
    crate::settings::var("LELEKA_EXPERIMENTAL_FAKE_BITS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|b| (2..8).contains(b))
}

pub(super) fn fake_quantize_q8_0(bytes: &[u8], bits: u32) -> Vec<u8> {
    // two bits give the levels -1, 0, 1; three bits give -3..3, and so on
    let levels = ((1u32 << (bits - 1)) - 1) as f32;
    let mut out = Vec::with_capacity(bytes.len());
    for block in bytes.as_chunks::<Q8_0_BYTES>().0 {
        let d = half_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let values: Vec<f32> = block[2..].iter().map(|&q| d * f32::from(q as i8)).collect();
        let max = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let new_d_bits = f32_to_half_bits(max / levels);
        let new_d = half_to_f32(new_d_bits);
        out.extend_from_slice(&new_d_bits.to_le_bytes());
        for v in values {
            let q = if new_d > 0.0 {
                (v / new_d).round().clamp(-levels, levels)
            } else {
                0.0
            };
            out.push(q as i8 as u8);
        }
    }
    out
}
/// EXPERIMENTAL, quality probe only: `LELEKA_EXPERIMENTAL_KAR_LEVELS=N` (1..=8) passes the attention and output Q8_0
/// weights through the real KAR codec (`leleka-kar-codec`: f16 absmax scale per group of 32, then an N-level nested
/// codebook fitted to each tensor) and stores the reconstruction in Q8_0, to measure what an N + 0.5 bits per weight
/// KAR format would cost in quality. Storing in Q8_0 adds at most half an 8-bit step per block. Gives no speed-up.
pub(super) fn kar_levels_for(name: &str) -> Option<u8> {
    // `LELEKA_EXPERIMENTAL_KAR_TENSORS=a,b`: only the tensors whose name contains one of these (default: all of them)
    let selected = crate::settings::var("LELEKA_EXPERIMENTAL_KAR_TENSORS").map_or(true, |list| {
        list.split(',').any(|part| !part.is_empty() && name.contains(part))
    });
    if !(name.contains("attn_") || name == "output.weight") || !selected {
        return None;
    }
    crate::settings::var("LELEKA_EXPERIMENTAL_KAR_LEVELS")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
        .filter(|l| (1..=8).contains(l))
}

/// Groups of 32 sampled evenly across a tensor to fit its codebook (65,536 values, as the KAR preparer uses).
pub(super) const KAR_SAMPLE_GROUPS: usize = 2048;

pub(super) fn kar_roundtrip_q8_0(bytes: &[u8], levels: u8, name: &str) -> Result<Vec<u8>, ModelError> {
    kar_roundtrip(bytes.as_chunks::<Q8_0_BYTES>().0, levels, name, |block| {
        let d = half_to_f32(u16::from_le_bytes([block[0], block[1]]));
        std::array::from_fn(|i| d * f32::from(block[2 + i] as i8))
    })
}

/// EXPERIMENTAL, quality probe only: `LELEKA_EXPERIMENTAL_KAR_EXPERT_LEVELS=N` passes the MXFP4 expert weights of
/// the layers in `LELEKA_EXPERIMENTAL_KAR_EXPERT_LAYERS=a-b` (inclusive; default all, which needs about 21 GB) through
/// the KAR codec as above and stores them in Q8_0 (twice the bytes of MXFP4; the products then take the Q8_0 path).
/// `N = 0` is the control: the same Q8_0 storage without KAR.
pub(super) fn kar_expert_levels_for(name: &str) -> Option<u8> {
    let layer: usize = name.strip_prefix("blk.")?.split('.').next()?.parse().ok()?;
    if !name.contains("_exps.weight") {
        return None;
    }
    let (first, last) = crate::settings::var("LELEKA_EXPERIMENTAL_KAR_EXPERT_LAYERS")
        .ok()
        .and_then(|r| {
            let (a, b) = r.split_once('-')?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        })
        .unwrap_or((0, usize::MAX));
    if !(first..=last).contains(&layer) {
        return None;
    }
    crate::settings::var("LELEKA_EXPERIMENTAL_KAR_EXPERT_LEVELS")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
        .filter(|l| (0..=8).contains(l))
}

pub(super) fn kar_roundtrip_mxfp4(bytes: &[u8], levels: u8, name: &str) -> Result<Vec<u8>, ModelError> {
    use leleka_cpu_sys::simd::{KVALUES_MXFP4, e8m0_half};
    kar_roundtrip(bytes.as_chunks::<MXFP4_BYTES>().0, levels, name, |block| {
        let d = e8m0_half(block[0]);
        std::array::from_fn(|i| {
            // ggml order: low nibbles are elements 0..16, high nibbles 16..32
            let byte = block[1 + i % 16];
            let nibble = if i < 16 { byte & 0xF } else { byte >> 4 };
            d * f32::from(KVALUES_MXFP4[usize::from(nibble)])
        })
    })
}

/// Encode and decode `blocks` (32 values each, from `dequantize`) with a `levels`-level KAR codebook fitted to an
/// even sample of them, and store the reconstruction as Q8_0 blocks.
pub(super) fn kar_roundtrip<const N: usize>(
    blocks: &[[u8; N]],
    levels: u8,
    name: &str,
    dequantize: impl Fn(&[u8; N]) -> [f32; BLOCK],
) -> Result<Vec<u8>, ModelError> {
    use leleka_kar_codec as kar;
    let invalid = |e: String| ModelError::Invalid(format!("{name}: KAR probe: {e}"));
    let mut out = Vec::with_capacity(blocks.len() * Q8_0_BYTES);
    if levels == 0 {
        // control: the same Q8_0 storage without KAR
        for block in blocks {
            push_q8_0(&dequantize(block), &mut out);
        }
        return Ok(out);
    }
    let sample = normalized_sample(blocks, &dequantize, invalid)?;
    let calibration = kar::fit_topdown(&sample, levels).map_err(invalid)?;
    let book = &calibration.books[usize::from(levels) - 1];
    // encode and decode in bounded chunks: groups are independent
    for chunk in blocks.chunks(1 << 15) {
        let values: Vec<f32> = chunk.iter().flat_map(&dequantize).collect();
        let decoded = kar_reconstruct(&values, &calibration.boundaries, book, levels, invalid)?;
        for group in decoded.as_chunks::<BLOCK>().0 {
            push_q8_0(group, &mut out);
        }
    }
    Ok(out)
}

/// The normalised groups of an even sample of `blocks` (at most about `KAR_SAMPLE_GROUPS` of them), the input of the
/// codebook fit.
fn normalized_sample<const N: usize>(
    blocks: &[[u8; N]],
    dequantize: &impl Fn(&[u8; N]) -> [f32; BLOCK],
    invalid: impl Fn(String) -> ModelError,
) -> Result<Vec<f32>, ModelError> {
    let step = (blocks.len() / KAR_SAMPLE_GROUPS).max(1);
    let mut sample = Vec::with_capacity(KAR_SAMPLE_GROUPS * BLOCK);
    let mut normalized = [0.0f32; BLOCK];
    for block in blocks.iter().step_by(step) {
        leleka_kar_codec::normalize_group_into(&dequantize(block), &mut normalized).map_err(&invalid)?;
        sample.extend_from_slice(&normalized);
    }
    Ok(sample)
}

/// Encode `values` (whole groups) with the fitted boundaries and decode them with `book`.
fn kar_reconstruct(
    values: &[f32],
    boundaries: &[f32],
    book: &[u16],
    levels: u8,
    invalid: impl Fn(String) -> ModelError,
) -> Result<Vec<f32>, ModelError> {
    use leleka_kar_codec as kar;
    let encoded = kar::encode_with_boundaries(values, BLOCK as u16, boundaries, levels).map_err(&invalid)?;
    let planes: Vec<&[u32]> = encoded.planes.iter().map(Vec::as_slice).collect();
    let mut decoded = vec![0.0f32; values.len()];
    let prefix = kar::KarPrefix { scales: &encoded.scales, book, planes: &planes, group: BLOCK as u16 };
    kar::decode_range(&prefix, 0, &mut decoded).map_err(&invalid)?;
    Ok(decoded)
}

pub(super) fn push_q8_0(group: &[f32; BLOCK], out: &mut Vec<u8>) {
    let max = group.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d_bits = f32_to_half_bits(max / 127.0);
    let d = half_to_f32(d_bits);
    out.extend_from_slice(&d_bits.to_le_bytes());
    out.extend(group.iter().map(|v| {
        if d > 0.0 {
            (v / d).round().clamp(-127.0, 127.0) as i8 as u8
        } else {
            0
        }
    }));
}
