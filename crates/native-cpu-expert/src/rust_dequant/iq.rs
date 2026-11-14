//! Scalar block dequantizers of the IQ family (IQ1, IQ2, IQ3, IQ4_NL, IQ4_XS), used as the exact float oracle
//! of the benchmark; each follows the pinned GGML to_float code, separate from the quantized dot accumulation.
use super::{h, u16at, u32at};
use crate::rust_codebooks::*;
use crate::rust_ggml::Kind;
pub(super) fn block(kind: Kind, x: &[u8], y: &mut [f32]) {
    match kind {
        Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq2S => iq2(kind, x, y),
        Kind::Iq3Xxs | Kind::Iq3S => iq3(kind, x, y),
        Kind::Iq1S | Kind::Iq1M => iq1(kind, x, y),
        Kind::Iq4Nl => iq4nl(x, y),
        Kind::Iq4Xs => iq4xs(x, y),
        _ => unreachable!(),
    }
}
struct Iq2Group<'a> {
    kind: Kind,
    x: &'a [u8],
    d: f32,
    group: usize,
    packed: u32,
}
impl Iq2Group<'_> {
    fn lane(&self, l: usize) -> (f32, u64, u8) {
        let (x, d, group, packed) = (self.x, self.d, self.group, self.packed);
        match self.kind {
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
                let index = x[2 + group * 4 + l] as usize | (((x[66 + group] as usize) << (8 - 2 * l)) & 0x300);
                (
                    d * (0.5 + ((x[74 + group] >> (4 * (l / 2))) & 15) as f32) * 0.25,
                    IQ2S_GRID[index],
                    x[34 + group * 4 + l],
                )
            }
        }
    }
}
fn iq2_group(g: &Iq2Group, y: &mut [f32]) {
    for l in 0..4 {
        let (db, grid, sign) = g.lane(l);
        let grid = grid.to_le_bytes();
        for j in 0..8 {
            y[g.group * 32 + l * 8 + j] = db * grid[j] as f32 * if sign & (1 << j) != 0 { -1.0 } else { 1.0 };
        }
    }
}
fn iq2(kind: Kind, x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    for group in 0..8 {
        let packed = if kind == Kind::Iq2Xxs { u32at(x, 2 + group * 8 + 4) } else { 0 };
        iq2_group(&Iq2Group { kind, x, d, group, packed }, y);
    }
}
struct Iq3Group<'a> {
    kind: Kind,
    x: &'a [u8],
    group: usize,
    packed: u32,
}
impl Iq3Group<'_> {
    fn sign(&self, l: usize) -> u8 {
        if self.kind == Kind::Iq3Xxs {
            KSIGNS_IQ2XS[((self.packed >> (7 * l)) & 127) as usize]
        } else {
            self.x[74 + self.group * 4 + l]
        }
    }
    fn grid(&self, l: usize, which: usize) -> u32 {
        let (x, group) = (self.x, self.group);
        if self.kind == Kind::Iq3Xxs {
            IQ3XXS_GRID[x[2 + which + group * 8 + l * 2] as usize]
        } else {
            IQ3S_GRID
                [x[2 + which + group * 8 + l * 2] as usize | (((x[66 + group] as usize) << (8 - which - 2 * l)) & 256)]
        }
    }
}
fn iq3_group(g: &Iq3Group, db: f32, y: &mut [f32]) {
    for l in 0..4 {
        let sign = g.sign(l);
        let (g0, g1) = (g.grid(l, 0), g.grid(l, 1));
        for (half, grid) in [g0, g1].into_iter().enumerate() {
            let grid = grid.to_le_bytes();
            for j in 0..4 {
                let at = half * 4 + j;
                y[g.group * 32 + l * 8 + at] = db * grid[j] as f32 * if sign & (1 << at) != 0 { -1.0 } else { 1.0 };
            }
        }
    }
}
fn iq3(kind: Kind, x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    for group in 0..8 {
        let packed = if kind == Kind::Iq3Xxs { u32at(x, 66 + group * 4) } else { 0 };
        let db = if kind == Kind::Iq3Xxs {
            d * (0.5 + (packed >> 28) as f32) * 0.5
        } else {
            d * (1 + 2 * ((x[106 + group / 2] >> (4 * (group % 2))) & 15)) as f32
        };
        iq3_group(&Iq3Group { kind, x, group, packed }, db, y);
    }
}
fn iq1_scale_d(kind: Kind, x: &[u8], sc: &[u16; 4]) -> f32 {
    if kind == Kind::Iq1S {
        h(x, 0)
    } else {
        super::half((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000))
    }
}
fn iq1_lane(kind: Kind, x: &[u8], sc: &[u16; 4], group: usize, l: usize) -> (usize, f32, u16) {
    if kind == Kind::Iq1S {
        let hi = u16at(x, 34 + group * 2);
        (
            x[2 + group * 4 + l] as usize | ((((hi >> (3 * l)) & 7) as usize) << 8),
            if hi & 0x8000 != 0 { -0.125 } else { 0.125 },
            2 * ((hi >> 12) & 7) + 1,
        )
    } else {
        let hi = x[32 + group * 2 + l / 2];
        (
            x[group * 4 + l] as usize | (((hi as usize) << (if l % 2 == 0 { 8 } else { 4 })) & 0x700),
            if hi & (if l % 2 == 0 { 8 } else { 128 }) != 0 { -0.125 } else { 0.125 },
            2 * ((sc[group / 2] >> (6 * (group % 2) + 3 * (l / 2))) & 7) + 1,
        )
    }
}
fn iq1(kind: Kind, x: &[u8], y: &mut [f32]) {
    let sc: [u16; 4] = if kind == Kind::Iq1M { std::array::from_fn(|j| u16at(x, 48 + j * 2)) } else { [0; 4] };
    let d = iq1_scale_d(kind, x, &sc);
    for group in 0..8 {
        for l in 0..4 {
            let (index, delta, scale) = iq1_lane(kind, x, &sc, group, l);
            let grid = crate::rust_iq1_grid::GRID[index].to_le_bytes();
            let dl = d * scale as f32;
            for j in 0..8 {
                y[group * 32 + l * 8 + j] = dl * (grid[j] as i8 as f32 + delta);
            }
        }
    }
}
fn iq4nl(x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    for j in 0..16 {
        y[j] = d * KVALUES_IQ4NL[(x[2 + j] & 15) as usize] as f32;
        y[j + 16] = d * KVALUES_IQ4NL[(x[2 + j] >> 4) as usize] as f32;
    }
}
fn iq4xs(x: &[u8], y: &mut [f32]) {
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
