//! CPU reference of the conversion: the served Q8_0 bytes against the weights of the stage planes.

use super::q8_expert::{self, BLOCK_WEIGHTS, Q8_BYTES, Residual};
use super::{ExpertStageCodec, trellis_block, trellis_rows};
use leleka_quant_core::f16_bits_to_f32;

const BLOCKS: usize = 6;

fn noise(seed: u64, length: usize) -> Vec<u8> {
    let mut state = seed | 1;
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        })
        .collect()
}

fn stage(codec: ExpertStageCodec, seed: u64, exponent: u16) -> (ExpertStageCodec, Vec<u8>) {
    let mut bytes = noise(seed, codec.expert_bytes(BLOCKS));
    let scales = bytes.len() - BLOCKS * 2;
    for (block, scale) in bytes[scales..].as_chunks_mut::<2>().0.iter_mut().enumerate() {
        scale.copy_from_slice(&(exponent | (block as u16 * 37)).to_le_bytes());
    }
    (codec, bytes)
}

/// The weights one stage stands for, straight from its planes.
fn reference(codec: ExpertStageCodec, expert: &[u8]) -> Vec<f32> {
    let width = codec.expert_bytes(1) - 2;
    let levels = trellis_block::gaussian_levels();
    (0..BLOCKS)
        .flat_map(|block| {
            let code = &expert[block * width..][..width];
            let at = BLOCKS * width + block * 2;
            let scale = f16_bits_to_f32(u16::from_le_bytes([expert[at], expert[at + 1]]));
            let values: Vec<i8> = match codec {
                ExpertStageCodec::Int8 => code.iter().map(|&b| b as i8).collect(),
                ExpertStageCodec::Trellis => {
                    let mut out = [0i8; BLOCK_WEIGHTS];
                    trellis_block::decode(code, &levels, &mut out);
                    out.to_vec()
                }
            };
            values.into_iter().map(move |v| f32::from(v) * scale)
        })
        .collect()
}

fn served(stages: &[(ExpertStageCodec, Vec<u8>)]) -> (Vec<f32>, Residual) {
    let mut out = vec![0u8; q8_expert::served_bytes(BLOCKS)];
    let mut residual = Residual::default();
    q8_expert::convert(stages, BLOCKS, &trellis_block::gaussian_levels(), &mut out, &mut residual);
    let weights = out
        .as_chunks::<Q8_BYTES>()
        .0
        .iter()
        .flat_map(|q8| {
            let scale = f16_bits_to_f32(u16::from_le_bytes([q8[0], q8[1]]));
            q8[2..].iter().map(move |&b| f32::from(b as i8) * scale)
        })
        .collect();
    (weights, residual)
}

#[test]
fn one_stage_is_served_without_loss() {
    for codec in [ExpertStageCodec::Int8, ExpertStageCodec::Trellis] {
        let stage = stage(codec, 7, 0x3400);
        let (weights, residual) = served(std::slice::from_ref(&stage));
        let wanted = reference(codec, &stage.1);
        assert_eq!(weights.len(), BLOCKS * BLOCK_WEIGHTS);
        assert!(weights.iter().zip(&wanted).all(|(a, b)| a.to_bits() == b.to_bits()), "{codec:?}");
        assert_eq!(residual.error, 0.0);
    }
}

#[test]
fn two_stages_are_summed_within_the_q8_step() {
    let base = stage(ExpertStageCodec::Trellis, 11, 0x3400);
    let correction = stage(ExpertStageCodec::Trellis, 13, 0x2c00);
    let wanted: Vec<f32> =
        reference(base.0, &base.1).iter().zip(reference(correction.0, &correction.1)).map(|(a, b)| a + b).collect();
    let (weights, residual) = served(&[base, correction]);
    for (block, (got, want)) in weights.as_chunks::<32>().0.iter().zip(wanted.as_chunks::<32>().0).enumerate() {
        let step = want.iter().fold(0.0f32, |m, w| m.max(w.abs())) / 127.0;
        assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= step * 0.51), "block of 32 number {block}");
    }
    let error = (residual.error / residual.norm).sqrt();
    assert!(error > 0.0 && error < 0.01, "{error}");
}

#[test]
fn a_trellis_value_depends_on_twelve_bits_and_wraps() {
    let levels = trellis_block::gaussian_levels();
    assert_eq!((levels[0], levels[255]), (-127, 127));
    let mut code = [0u8; trellis_block::CODE_BYTES];
    code[0] = 0xff;
    let mut out = [0i8; BLOCK_WEIGHTS];
    trellis_block::decode(&code, &levels, &mut out);
    let value = |state: u32| levels[(state.wrapping_mul(0x9e37_79b1) >> 24) as usize];
    assert_eq!(out[0], value(0xff));
    // weight 255 starts three bits before the end and reads the first byte again
    assert_eq!(out[255], value((0xff << 3) & 0xfff));
}

#[test]
fn trellis_rows_hold_the_codes_and_scales_of_each_row_unchanged() {
    const PER_ROW: usize = 2;
    let (_, bytes) = stage(ExpertStageCodec::Trellis, 17, 0x3400);
    let mut rows = vec![0u8; BLOCKS * trellis_rows::TRELLIS_BLOCK_BYTES];
    trellis_rows::trellis_rows(&bytes, PER_ROW, &mut rows);
    let width = trellis_block::CODE_BYTES;
    for (row, served) in rows.chunks_exact(PER_ROW * trellis_rows::TRELLIS_BLOCK_BYTES).enumerate() {
        assert_eq!(&served[..PER_ROW * width], &bytes[row * PER_ROW * width..][..PER_ROW * width], "codes {row}");
        let scales = BLOCKS * width + row * PER_ROW * 2;
        assert_eq!(&served[PER_ROW * width..], &bytes[scales..scales + PER_ROW * 2], "scales {row}");
    }
}
