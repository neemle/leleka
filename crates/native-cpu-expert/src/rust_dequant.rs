//! Pinned GGML scalar to_float traits, for the Original CPU/FP32 bench oracle.
//! They are deliberately separate from quantized vec_dot accumulation.
use super::rust_codebooks::*;
use super::rust_ggml::Kind;
use super::{Error, Result};
fn u16at(x: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([x[i], x[i + 1]])
}
fn u32at(x: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(x[i..i + 4].try_into().unwrap())
}
pub(super) fn half(h: u16) -> f32 {
    let w = (h as u32) << 16;
    let sign = w & 0x80000000;
    let twice = w.wrapping_add(w);
    let normal = f32::from_bits((twice >> 4).wrapping_add(0xe0 << 23)) * f32::from_bits(0x07800000);
    let sub = f32::from_bits((twice >> 17) | (126 << 23)) - 0.5;
    f32::from_bits(sign | if twice < 1 << 27 { sub.to_bits() } else { normal.to_bits() })
}
pub(super) fn half_rn(f: f32) -> u16 {
    let mut base = (f.abs() * f32::from_bits(0x77800000)) * f32::from_bits(0x08800000);
    let w = f.to_bits();
    let twice = w.wrapping_add(w);
    let bias = (twice & 0xff000000).max(0x71000000);
    base = f32::from_bits((bias >> 1) + 0x07800000) + base;
    let bits = base.to_bits();
    ((w & 0x80000000) >> 16) as u16
        | if twice > 0xff000000 { 0x7e00 } else { (((bits >> 13) & 0x7c00) + (bits & 0xfff)) as u16 }
}
fn h(x: &[u8], i: usize) -> f32 {
    half(u16at(x, i))
}
const FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
fn e8_half(e: u8) -> f32 {
    f32::from_bits(if e < 2 { 0x00200000u32 << e } else { ((e as u32) - 1) << 23 })
}
fn ue4(e: u8) -> f32 {
    if e == 0 || e == 127 {
        return 0.0;
    }
    let exp = (e >> 3) & 15;
    let m = e & 7;
    let raw = if exp == 0 {
        m as f32 * f32::from_bits(118 << 23)
    } else {
        (1.0 + m as f32 / 8.0) * f32::from_bits(((exp as i32 - 7 + 127) as u32) << 23)
    };
    raw * 0.5
}
fn six(x: &[u8]) -> [i32; 16] {
    let a = u32at(x, 0);
    let b = u32at(x, 4);
    let c = u32at(x, 8);
    let u = [
        (a & 0x0f0f0f0f) | ((c & 0x03030303) << 4),
        (b & 0x0f0f0f0f) | (((c >> 2) & 0x03030303) << 4),
        ((a >> 4) & 0x0f0f0f0f) | (((c >> 4) & 0x03030303) << 4),
        ((b >> 4) & 0x0f0f0f0f) | (((c >> 6) & 0x03030303) << 4),
    ];
    std::array::from_fn(|j| ((u[j / 4] >> (8 * (j % 4))) as u8 as i32) - 32)
}
fn k4(x: &[u8], j: usize) -> (i32, i32) {
    if j < 4 {
        ((x[j] & 63) as i32, (x[j + 4] & 63) as i32)
    } else {
        (((x[j + 4] & 15) | ((x[j - 4] >> 6) << 4)) as i32, ((x[j + 4] >> 4) | ((x[j] >> 6) << 4)) as i32)
    }
}
pub fn dequantize(kind: Kind, raw: &[u8], output: &mut [f32]) -> Result<()> {
    if kind.row_bytes(output.len())? != raw.len() {
        return Err(Error::Shape);
    }
    let (q, b) = kind.block();
    for (x, y) in raw.chunks_exact(b).zip(output.chunks_exact_mut(q)) {
        match kind {
            Kind::F32 => y[0] = f32::from_le_bytes(x.try_into().unwrap()),
            Kind::F16 => y[0] = h(x, 0),
            Kind::Bf16 => y[0] = f32::from_bits((u16at(x, 0) as u32) << 16),
            Kind::Q1Zero => {
                let d = h(x, 0);
                let negative = -d;
                for j in 0..128 {
                    y[j] = if x[2 + j / 8] & (1 << (j % 8)) != 0 { d } else { negative };
                }
            }
            Kind::Q2Zero => {
                let d = h(x, 0);
                for j in 0..64 {
                    y[j] = (((x[2 + j / 4] >> (2 * (j % 4))) & 3) as i32 - 1) as f32 * d;
                }
            }
            Kind::Q4Zero | Kind::Q4One | Kind::Q5Zero | Kind::Q5One | Kind::Q8Zero => {
                let d = h(x, 0);
                if kind == Kind::Q8Zero {
                    for j in 0..32 {
                        y[j] = x[j + 2] as i8 as f32 * d;
                    }
                } else {
                    let min = if matches!(kind, Kind::Q4One | Kind::Q5One) { h(x, 2) } else { 0.0 };
                    let head = match kind {
                        Kind::Q4Zero => 2,
                        Kind::Q4One => 4,
                        Kind::Q5Zero => 6,
                        _ => 8,
                    };
                    let high = if matches!(kind, Kind::Q5Zero | Kind::Q5One) { u32at(x, head - 4) } else { 0 };
                    for j in 0..16 {
                        let low = x[head + j];
                        let a = (low & 15) as i32 | ((((high >> j) & 1) as i32) << 4);
                        let c = (low >> 4) as i32 | ((((high >> (j + 16)) & 1) as i32) << 4);
                        if matches!(kind, Kind::Q4One | Kind::Q5One) {
                            y[j] = a as f32 * d + min;
                            y[j + 16] = c as f32 * d + min;
                        } else {
                            let center = if kind == Kind::Q4Zero { 8 } else { 16 };
                            y[j] = (a - center) as f32 * d;
                            y[j + 16] = (c - center) as f32 * d;
                        }
                    }
                }
            }
            Kind::MxFp4 => {
                let d = e8_half(x[0]);
                for j in 0..16 {
                    y[j] = FP4[(x[1 + j] & 15) as usize] as f32 * d;
                    y[j + 16] = FP4[(x[1 + j] >> 4) as usize] as f32 * d;
                }
            }
            Kind::NvFp4 => {
                for k in 0..4 {
                    let d = ue4(x[k]);
                    for j in 0..8 {
                        let v = x[4 + k / 2 * 16 + j + k % 2 * 8];
                        y[k * 16 + j] = FP4[(v & 15) as usize] as f32 * d;
                        y[k * 16 + j + 8] = FP4[(v >> 4) as usize] as f32 * d;
                    }
                }
            }
            Kind::Q2K => {
                let d = h(x, 80);
                let m = h(x, 82);
                for j in 0..256 {
                    let sc = x[j / 16];
                    let q = (x[16 + j / 128 * 32 + j % 32] >> (2 * (j % 128 / 32))) & 3;
                    y[j] = (d * (sc & 15) as f32) * q as f32 - m * (sc >> 4) as f32;
                }
            }
            Kind::Q3K => {
                let d = h(x, 108);
                let sc = six(&x[96..108]);
                for j in 0..256 {
                    let q = ((x[32 + j / 128 * 32 + j % 32] >> (2 * (j % 128 / 32))) & 3) as i32
                        - if x[j % 32] & (1 << (j / 32)) != 0 { 0 } else { 4 };
                    y[j] = (d * sc[j / 16] as f32) * q as f32;
                }
            }
            Kind::Q4K | Kind::Q5K => {
                let d = h(x, 0);
                let m = h(x, 2);
                let qstart = if kind == Kind::Q4K { 16 } else { 48 };
                for j in 0..256 {
                    let k = j / 32;
                    let (s, min) = k4(&x[4..16], k);
                    let mut v = ((x[qstart + k / 2 * 32 + j % 32] >> (4 * (k % 2))) & 15) as i32;
                    if kind == Kind::Q5K {
                        v += (((x[16 + j % 32] >> k) & 1) as i32) << 4;
                    }
                    y[j] = (d * s as f32) * v as f32 - m * min as f32;
                }
            }
            Kind::Q6K => {
                let d = h(x, 208);
                for j in 0..256 {
                    let k = j % 128 / 32;
                    let v = ((x[j / 128 * 64 + if k % 2 == 1 { 32 } else { 0 } + j % 32]
                        >> (if k >= 2 { 4 } else { 0 }))
                        & 15)
                        | (((x[128 + j / 128 * 32 + j % 32] >> (k * 2)) & 3) << 4);
                    y[j] = d * x[192 + j / 16] as i8 as f32 * (v as i32 - 32) as f32;
                }
            }
            Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq2S => {
                let d = h(x, 0);
                for group in 0..8 {
                    let packed = if kind == Kind::Iq2Xxs { u32at(x, 2 + group * 8 + 4) } else { 0 };
                    for l in 0..4 {
                        let (db, grid, sign) = match kind {
                            Kind::Iq2Xxs => (
                                d * (0.5 + (packed >> 28) as f32) * 0.25,
                                IQ2XXS_GRID[x[2 + group * 8 + l] as usize],
                                KSIGNS_IQ2XS[((packed >> (7 * l)) & 127) as usize],
                            ),
                            Kind::Iq2Xs => {
                                let q = u16at(x, 2 + (group * 4 + l) * 2);
                                (
                                    d * (0.5 + ((x[66 + group] >> (4 * (l / 2))) & 15) as f32) * 0.25,
                                    IQ2XS_GRID[(q & 511) as usize],
                                    KSIGNS_IQ2XS[(q >> 9) as usize],
                                )
                            }
                            _ => {
                                let index =
                                    x[2 + group * 4 + l] as usize | (((x[66 + group] as usize) << (8 - 2 * l)) & 0x300);
                                (
                                    d * (0.5 + ((x[74 + group] >> (4 * (l / 2))) & 15) as f32) * 0.25,
                                    IQ2S_GRID[index],
                                    x[34 + group * 4 + l],
                                )
                            }
                        };
                        let grid = grid.to_le_bytes();
                        for j in 0..8 {
                            y[group * 32 + l * 8 + j] =
                                db * grid[j] as f32 * if sign & (1 << j) != 0 { -1.0 } else { 1.0 };
                        }
                    }
                }
            }
            Kind::Iq3Xxs | Kind::Iq3S => {
                let d = h(x, 0);
                for group in 0..8 {
                    let packed = if kind == Kind::Iq3Xxs { u32at(x, 66 + group * 4) } else { 0 };
                    let db = if kind == Kind::Iq3Xxs {
                        d * (0.5 + (packed >> 28) as f32) * 0.5
                    } else {
                        d * (1 + 2 * ((x[106 + group / 2] >> (4 * (group % 2))) & 15)) as f32
                    };
                    for l in 0..4 {
                        let sign = if kind == Kind::Iq3Xxs {
                            KSIGNS_IQ2XS[((packed >> (7 * l)) & 127) as usize]
                        } else {
                            x[74 + group * 4 + l]
                        };
                        let g0 = if kind == Kind::Iq3Xxs {
                            IQ3XXS_GRID[x[2 + group * 8 + l * 2] as usize]
                        } else {
                            IQ3S_GRID
                                [x[2 + group * 8 + l * 2] as usize | (((x[66 + group] as usize) << (8 - 2 * l)) & 256)]
                        };
                        let g1 = if kind == Kind::Iq3Xxs {
                            IQ3XXS_GRID[x[3 + group * 8 + l * 2] as usize]
                        } else {
                            IQ3S_GRID
                                [x[3 + group * 8 + l * 2] as usize | (((x[66 + group] as usize) << (7 - 2 * l)) & 256)]
                        };
                        for (half, grid) in [g0, g1].into_iter().enumerate() {
                            let grid = grid.to_le_bytes();
                            for j in 0..4 {
                                let at = half * 4 + j;
                                y[group * 32 + l * 8 + at] =
                                    db * grid[j] as f32 * if sign & (1 << at) != 0 { -1.0 } else { 1.0 };
                            }
                        }
                    }
                }
            }
            Kind::Iq1S | Kind::Iq1M => {
                let sc: [u16; 4] =
                    if kind == Kind::Iq1M { std::array::from_fn(|j| u16at(x, 48 + j * 2)) } else { [0; 4] };
                let d = if kind == Kind::Iq1S {
                    h(x, 0)
                } else {
                    half((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000))
                };
                for group in 0..8 {
                    for l in 0..4 {
                        let (index, delta, scale) = if kind == Kind::Iq1S {
                            let hi = u16at(x, 34 + group * 2);
                            (
                                x[2 + group * 4 + l] as usize | ((((hi >> (3 * l)) & 7) as usize) << 8),
                                if hi & 0x8000 != 0 { -0.125 } else { 0.125 },
                                2 * ((hi >> 12) & 7) + 1,
                            )
                        } else {
                            let hi = x[32 + group * 2 + l / 2];
                            (
                                x[group * 4 + l] as usize
                                    | (((hi as usize) << (if l % 2 == 0 { 8 } else { 4 })) & 0x700),
                                if hi & (if l % 2 == 0 { 8 } else { 128 }) != 0 { -0.125 } else { 0.125 },
                                2 * ((sc[group / 2] >> (6 * (group % 2) + 3 * (l / 2))) & 7) + 1,
                            )
                        };
                        let grid = super::rust_iq1_grid::GRID[index].to_le_bytes();
                        let dl = d * scale as f32;
                        for j in 0..8 {
                            y[group * 32 + l * 8 + j] = dl * (grid[j] as i8 as f32 + delta);
                        }
                    }
                }
            }
            Kind::Iq4Nl => {
                let d = h(x, 0);
                for j in 0..16 {
                    y[j] = d * KVALUES_IQ4NL[(x[2 + j] & 15) as usize] as f32;
                    y[j + 16] = d * KVALUES_IQ4NL[(x[2 + j] >> 4) as usize] as f32;
                }
            }
            Kind::Iq4Xs => {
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
            Kind::Tq1 => {
                let d = h(x, 52);
                let powers = [1u8, 3, 9, 27, 81];
                for k in 0..5 {
                    for j in 0..32 {
                        y[k * 32 + j] = (((x[j].wrapping_mul(powers[k]) as u16 * 3) >> 8) as i16 - 1) as f32 * d;
                    }
                    for j in 0..16 {
                        y[160 + k * 16 + j] =
                            (((x[32 + j].wrapping_mul(powers[k]) as u16 * 3) >> 8) as i16 - 1) as f32 * d;
                    }
                }
                for k in 0..4 {
                    for j in 0..4 {
                        y[240 + k * 4 + j] =
                            (((x[48 + j].wrapping_mul(powers[k]) as u16 * 3) >> 8) as i16 - 1) as f32 * d;
                    }
                }
            }
            Kind::Tq2 => {
                let d = h(x, 64);
                for j in 0..256 {
                    let q = ((x[j / 128 * 32 + j % 32] >> (2 * (j % 128 / 32))) & 3) as i8;
                    y[j] = (q - 1) as f32 * d;
                }
            }
        }
    }
    Ok(())
}
