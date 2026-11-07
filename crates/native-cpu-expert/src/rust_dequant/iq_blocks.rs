//! Block dequantizers of the IQ formats (grid-lookup 2/3/1-bit and the 4-bit non-linear ones).

use super::*;

/// Eight values of a sign-modulated 2-bit grid word: `db * grid byte`, negated for set sign bits.
fn put_signed_grid(y: &mut [f32], at: usize, db: f32, (grid, sign): (u64, u8)) {
    let grid = grid.to_le_bytes();
    for j in 0..8 {
        y[at + j] = db * grid[j] as f32 * if sign & (1 << j) != 0 { -1.0 } else { 1.0 };
    }
}
fn dequant_iq2_xxs(x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    for group in 0..8 {
        let packed = u32at(x, 2 + group * 8 + 4);
        for l in 0..4 {
            let db = d * (0.5 + (packed >> 28) as f32) * 0.25;
            let grid = IQ2XXS_GRID[x[2 + group * 8 + l] as usize];
            let sign = KSIGNS_IQ2XS[((packed >> (7 * l)) & 127) as usize];
            put_signed_grid(y, group * 32 + l * 8, db, (grid, sign));
        }
    }
}
fn dequant_iq2_xs(x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    for group in 0..8 {
        for l in 0..4 {
            let q = u16at(x, 2 + (group * 4 + l) * 2);
            let db = d * (0.5 + ((x[66 + group] >> (4 * (l / 2))) & 15) as f32) * 0.25;
            let grid = IQ2XS_GRID[(q & 511) as usize];
            let sign = KSIGNS_IQ2XS[(q >> 9) as usize];
            put_signed_grid(y, group * 32 + l * 8, db, (grid, sign));
        }
    }
}
fn dequant_iq2_s(x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    for group in 0..8 {
        for l in 0..4 {
            let index = x[2 + group * 4 + l] as usize | (((x[66 + group] as usize) << (8 - 2 * l)) & 0x300);
            let db = d * (0.5 + ((x[74 + group] >> (4 * (l / 2))) & 15) as f32) * 0.25;
            put_signed_grid(y, group * 32 + l * 8, db, (IQ2S_GRID[index], x[34 + group * 4 + l]));
        }
    }
}
pub(super) fn dequant_iq2(kind: Kind, x: &[u8], y: &mut [f32]) {
    match kind {
        Kind::Iq2Xxs => dequant_iq2_xxs(x, y),
        Kind::Iq2Xs => dequant_iq2_xs(x, y),
        _ => dequant_iq2_s(x, y),
    }
}
/// Eight values of two sign-modulated 3-bit grid words (four bytes each).
fn put_signed_halves(y: &mut [f32], at: usize, db: f32, (g0, g1): (u32, u32), sign: u8) {
    for (half, grid) in [g0, g1].into_iter().enumerate() {
        let grid = grid.to_le_bytes();
        for (j, &byte) in grid.iter().enumerate() {
            let bit = half * 4 + j;
            y[at + bit] = db * byte as f32 * if sign & (1 << bit) != 0 { -1.0 } else { 1.0 };
        }
    }
}
fn dequant_iq3_xxs(x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    for group in 0..8 {
        let packed = u32at(x, 66 + group * 4);
        let db = d * (0.5 + (packed >> 28) as f32) * 0.5;
        for l in 0..4 {
            let sign = KSIGNS_IQ2XS[((packed >> (7 * l)) & 127) as usize];
            let g0 = IQ3XXS_GRID[x[2 + group * 8 + l * 2] as usize];
            let g1 = IQ3XXS_GRID[x[3 + group * 8 + l * 2] as usize];
            put_signed_halves(y, group * 32 + l * 8, db, (g0, g1), sign);
        }
    }
}
fn dequant_iq3_s(x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    for group in 0..8 {
        let db = d * (1 + 2 * ((x[106 + group / 2] >> (4 * (group % 2))) & 15)) as f32;
        for l in 0..4 {
            let sign = x[74 + group * 4 + l];
            let high = x[66 + group] as usize;
            let g0 = IQ3S_GRID[x[2 + group * 8 + l * 2] as usize | ((high << (8 - 2 * l)) & 256)];
            let g1 = IQ3S_GRID[x[3 + group * 8 + l * 2] as usize | ((high << (7 - 2 * l)) & 256)];
            put_signed_halves(y, group * 32 + l * 8, db, (g0, g1), sign);
        }
    }
}
pub(super) fn dequant_iq3(kind: Kind, x: &[u8], y: &mut [f32]) {
    match kind {
        Kind::Iq3Xxs => dequant_iq3_xxs(x, y),
        _ => dequant_iq3_s(x, y),
    }
}
/// Eight values of an IQ1 grid word: `scale * d * (grid byte + delta)`.
fn put_iq1_group(y: &mut [f32], at: usize, dl: f32, (index, delta): (usize, f32)) {
    let grid = super::super::rust_iq1_grid::GRID[index].to_le_bytes();
    for j in 0..8 {
        y[at + j] = dl * (grid[j] as i8 as f32 + delta);
    }
}
fn dequant_iq1_s(x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    for group in 0..8 {
        for l in 0..4 {
            let hi = u16at(x, 34 + group * 2);
            let index = x[2 + group * 4 + l] as usize | ((((hi >> (3 * l)) & 7) as usize) << 8);
            let delta = if hi & 0x8000 != 0 { -0.125 } else { 0.125 };
            let scale = 2 * ((hi >> 12) & 7) + 1;
            put_iq1_group(y, group * 32 + l * 8, d * scale as f32, (index, delta));
        }
    }
}
fn dequant_iq1_m(x: &[u8], y: &mut [f32]) {
    let sc: [u16; 4] = std::array::from_fn(|j| u16at(x, 48 + j * 2));
    let d = half((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    for group in 0..8 {
        for l in 0..4 {
            let hi = x[32 + group * 2 + l / 2];
            let index = x[group * 4 + l] as usize | (((hi as usize) << (if l % 2 == 0 { 8 } else { 4 })) & 0x700);
            let delta = if hi & (if l % 2 == 0 { 8 } else { 128 }) != 0 { -0.125 } else { 0.125 };
            let scale = 2 * ((sc[group / 2] >> (6 * (group % 2) + 3 * (l / 2))) & 7) + 1;
            put_iq1_group(y, group * 32 + l * 8, d * scale as f32, (index, delta));
        }
    }
}
pub(super) fn dequant_iq1(kind: Kind, x: &[u8], y: &mut [f32]) {
    match kind {
        Kind::Iq1S => dequant_iq1_s(x, y),
        _ => dequant_iq1_m(x, y),
    }
}
fn dequant_iq4_nl(x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    for j in 0..16 {
        y[j] = d * KVALUES_IQ4NL[(x[2 + j] & 15) as usize] as f32;
        y[j + 16] = d * KVALUES_IQ4NL[(x[2 + j] >> 4) as usize] as f32;
    }
}
fn dequant_iq4_xs(x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    let hi = u16at(x, 2);
    for k in 0..8 {
        let s = (((x[4 + k / 2] >> (4 * (k % 2))) & 15) as i32) | ((((hi >> (2 * k)) & 3) as i32) << 4);
        let dl = d * (s - 32) as f32;
        for j in 0..16 {
            y[k * 32 + j] = dl * KVALUES_IQ4NL[(x[8 + k * 16 + j] & 15) as usize] as f32;
            y[k * 32 + j + 16] = dl * KVALUES_IQ4NL[(x[8 + k * 16 + j] >> 4) as usize] as f32;
        }
    }
}
pub(super) fn dequant_iq4(kind: Kind, x: &[u8], y: &mut [f32]) {
    match kind {
        Kind::Iq4Nl => dequant_iq4_nl(x, y),
        _ => dequant_iq4_xs(x, y),
    }
}
