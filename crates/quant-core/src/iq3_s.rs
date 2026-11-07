//! Bounded CPU decoder for ggml IQ3_S source blocks (256 values / 110 bytes).
//! Layout and grid are pinned to Strata upstream d9ab8435. This is preparation
//! code, not a serving kernel; numerical parity with a real model is pending.

use crate::{f16_bits_to_f32, iq3s_grid::IQ3S_GRID};

pub const BLOCK_BYTES: usize = 110;
pub const BLOCK_ELEMENTS: usize = 256;

pub fn decode_block(block: &[u8; BLOCK_BYTES]) -> Result<[f32; BLOCK_ELEMENTS], String> {
    let base = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    if !base.is_finite() {
        return Err("IQ3_S block has a non-finite scale".into());
    }
    let mut output = [0.0f32; BLOCK_ELEMENTS];
    for subblock in 0..8 {
        let scale = subblock_scale(block, subblock, base);
        for quartet_pair in 0..4 {
            decode_quartet_pair(block, subblock, quartet_pair, scale, &mut output);
        }
    }
    Ok(output)
}

/// The scale of one 32-value subblock: the 4-bit group scale (two per byte) as an odd multiple of the block scale.
#[inline(always)]
fn subblock_scale(block: &[u8; BLOCK_BYTES], subblock: usize, base: f32) -> f32 {
    let packed_scale = block[106 + subblock / 2];
    let nibble = (packed_scale >> (4 * (subblock % 2))) & 0x0f;
    base * f32::from(1 + 2 * nibble)
}

/// Eight values of a subblock: two grid entries (9-bit index: low byte plus one high bit) sharing one sign byte.
#[inline(always)]
fn decode_quartet_pair(
    block: &[u8; BLOCK_BYTES],
    subblock: usize,
    quartet_pair: usize,
    scale: f32,
    output: &mut [f32; BLOCK_ELEMENTS],
) {
    let high = block[66 + subblock];
    let signs = block[74 + 4 * subblock + quartet_pair];
    for half in 0..2 {
        let part = 2 * quartet_pair + half;
        let low = usize::from(block[2 + 8 * subblock + part]);
        let high_bit = usize::from((high >> part) & 1) << 8;
        let grid = IQ3S_GRID[low | high_bit].to_le_bytes();
        let first = 32 * subblock + 8 * quartet_pair;
        let entry = SignedGrid {
            grid,
            signs,
            scale,
        };
        store_signed_grid(output, first, 4 * half, entry);
    }
}

/// One grid entry's four magnitudes with the sign bits and the scale they are stored under.
#[derive(Clone, Copy)]
struct SignedGrid {
    grid: [u8; 4],
    signs: u8,
    scale: f32,
}

/// Four magnitudes of one grid entry, scaled and signed by bits `first_local..` of `signs`, stored at `first + local`.
#[inline(always)]
fn store_signed_grid(
    output: &mut [f32; BLOCK_ELEMENTS],
    first: usize,
    first_local: usize,
    entry: SignedGrid,
) {
    let SignedGrid {
        grid,
        signs,
        scale,
    } = entry;
    for (within, magnitude) in grid.iter().enumerate() {
        let local = first_local + within;
        let value = scale * f32::from(*magnitude);
        output[first + local] = if signs & (1 << local) != 0 {
            -value
        } else {
            value
        };
    }
}

pub fn decode_into(blocks: &[u8], output: &mut [f32]) -> Result<(), String> {
    if !blocks.len().is_multiple_of(BLOCK_BYTES)
        || (blocks.len() / BLOCK_BYTES)
            .checked_mul(BLOCK_ELEMENTS)
            .is_none_or(|expected| expected != output.len())
    {
        return Err("IQ3_S block and output lengths do not match".into());
    }
    for (block, values) in blocks
        .as_chunks::<BLOCK_BYTES>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<BLOCK_ELEMENTS>().0.iter_mut())
    {
        values.copy_from_slice(&decode_block(block)?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn assert_grid_digest() {
        let mut table_bytes = Vec::with_capacity(512 * 4);
        for value in IQ3S_GRID {
            table_bytes.extend_from_slice(&value.to_le_bytes());
        }
        assert_eq!(
            hex::encode(Sha256::digest(table_bytes)),
            "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f"
        );
    }

    fn assert_constant_and_bulk_blocks() {
        let mut block = [0u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        assert_eq!(decode_block(&block).unwrap(), [1.0; BLOCK_ELEMENTS]);
        block[74] = 1;
        let values = decode_block(&block).unwrap();
        assert_eq!(values[0], -1.0);
        assert_eq!(values[1], 1.0);
        let mut blocks = [0u8; BLOCK_BYTES * 2];
        blocks[..BLOCK_BYTES].copy_from_slice(&block);
        blocks[BLOCK_BYTES..BLOCK_BYTES + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let mut decoded = [0.0f32; BLOCK_ELEMENTS * 2];
        decode_into(&blocks, &mut decoded).unwrap();
        assert_eq!(decoded[0], -1.0);
        assert_eq!(decoded[BLOCK_ELEMENTS], 1.0);
    }

    fn assert_mixed_block() {
        let mut mixed = [0u8; BLOCK_BYTES];
        for (index, byte) in mixed.iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(73).wrapping_add(19);
        }
        mixed[..2].copy_from_slice(&0x3800u16.to_le_bytes());
        let values = decode_block(&mixed).unwrap();
        assert_eq!(&values[..4], &[-94.5, 67.5, -67.5, -148.5]);
        let mut bytes = Vec::with_capacity(BLOCK_ELEMENTS * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        assert_eq!(
            hex::encode(Sha256::digest(bytes)),
            "cfee2753d1b389fe4ee30994ff3387d4400745b8432aeb32cb4d7fced39949ec"
        );
        mixed[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(decode_block(&mixed).is_err());
        assert!(decode_into(&mixed[..109], &mut [0.0; BLOCK_ELEMENTS]).is_err());
    }

    #[test]
    fn decodes_constant_and_pinned_mixed_block() {
        assert_grid_digest();
        assert_constant_and_bulk_blocks();
        assert_mixed_block();
    }
}
