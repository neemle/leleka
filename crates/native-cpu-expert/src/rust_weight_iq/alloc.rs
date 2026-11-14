//! Codebook Grid of the IQ quantizers: builds each grid's point table and nearest-neighbour lists for off-grid codes,
//! caches one Grid per quant kind (init/free), and holds the sign-split and candidate-resolve helpers they share.

use super::{
    Arc, CACHE, Error, Grid, KGRID_1BIT_2048, KGRID_2BIT_256, KGRID_2BIT_512, KGRID_2BIT_1024, KGRID_256, KGRID_512,
    Kind, Result, half_rn, nearest,
};

mod scale_search;
pub(super) use scale_search::{Block, Trial, fix_groups, flip, search_scale, sum_sq, vmax, weights};

pub(super) fn alloc<T: Default>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    v.resize_with(n, T::default);
    Ok(v)
}
impl Grid {
    pub(super) fn new(codes: &[u16], dim: usize, bits: usize, want: usize) -> Result<Self> {
        let size = if dim == 8 { 43692 } else { 4096 };
        let (points, mut map) = Self::index_points(codes, dim, bits, size)?;
        let mut dist = alloc::<(i32, u16)>(codes.len())?;
        let (counts, total) = Self::neighbor_counts(&points, &map, (dim, bits, want), &mut dist)?;
        let mut neighbors = alloc::<u16>(total)?;
        let mut at = 0;
        for i in 0..size {
            if map[i] >= 0 {
                continue;
            }
            Self::distances(i, dim, bits, &points, &mut dist);
            dist.sort_unstable();
            let n = counts[i];
            map[i] = -((at + 1) as i32);
            neighbors[at] = n as u16;
            for j in 0..n {
                neighbors[at + 1 + j] = dist[j].1;
            }
            at += n + 1;
        }
        Ok(Self { points, map, neighbors, dim, bits })
    }
    /// The grid points of the codes, and the map from code to point index (-1 for codes that are not on the grid).
    fn index_points(codes: &[u16], dim: usize, bits: usize, size: usize) -> Result<(Vec<[i8; 8]>, Vec<i32>)> {
        let mut points = alloc::<[i8; 8]>(codes.len())?;
        let mut map = alloc::<i32>(size)?;
        map.fill(-1);
        for (i, &code) in codes.iter().enumerate() {
            for j in 0..dim {
                points[i][j] = (2 * ((code as usize >> (bits * j)) & ((1 << bits) - 1)) + 1) as i8;
            }
            map[code as usize] = i as i32;
        }
        Ok((points, map))
    }
    /// How many nearest points each off-grid code keeps, and the length of the neighbor table;
    /// `shape` is (dim, bits, want).
    fn neighbor_counts(
        points: &[[i8; 8]],
        map: &[i32],
        shape: (usize, usize, usize),
        dist: &mut [(i32, u16)],
    ) -> Result<(Vec<usize>, usize)> {
        let (dim, bits, want) = shape;
        let mut counts = alloc::<usize>(map.len())?;
        let mut total = 0usize;
        for i in 0..map.len() {
            if map[i] >= 0 {
                continue;
            }
            Self::distances(i, dim, bits, points, dist);
            dist.sort_unstable();
            let n = Self::count(dist, want);
            counts[i] = n;
            total = total.checked_add(n + 1).ok_or(Error::Allocation)?;
        }
        Ok((counts, total))
    }
    pub(super) fn distances(i: usize, dim: usize, bits: usize, p: &[[i8; 8]], dist: &mut [(i32, u16)]) {
        for (j, pg) in p.iter().enumerate() {
            let mut d = 0;
            for k in 0..dim {
                let pos = (2 * ((i >> (bits * k)) & ((1 << bits) - 1)) + 1) as i32;
                let dx = pg[k] as i32 - pos;
                d += dx * dx;
            }
            dist[j] = (d, j as u16);
        }
    }
    pub(super) fn count(d: &[(i32, u16)], want: usize) -> usize {
        let (mut n, mut distance, mut have) = (0, d[0].0, 1);
        for &(x, _) in d {
            if x > distance {
                if have == want {
                    break;
                }
                distance = x;
                have += 1;
            }
            n += 1;
        }
        n
    }
    pub(super) fn key(&self, l: &[i8]) -> usize {
        let mut u = 0;
        for i in 0..self.dim {
            u |= (l[i] as usize) << (self.bits * i);
        }
        u
    }
    pub(super) fn index(&self, l: &[i8]) -> Result<usize> {
        let i = self.map[self.key(l)];
        if i < 0 { Err(Error::NativeFailure) } else { Ok(i as usize) }
    }
    pub(super) fn resolve(&self, l: &mut [i8], x: &[f32], w: &[f32], scale: f32) -> bool {
        let mapped = self.map[self.key(l)];
        let index = if mapped >= 0 {
            mapped as usize
        } else {
            let at = (-mapped - 1) as usize;
            let mut best = f32::MAX;
            let mut index = usize::MAX;
            for &g in &self.neighbors[at + 1..at + 1 + self.neighbors[at] as usize] {
                let p = &self.points[g as usize];
                let mut err = 0.0;
                for i in 0..self.dim {
                    let d = scale * p[i] as f32 - x[i];
                    err += w[i] * d * d;
                }
                if err < best {
                    best = err;
                    index = g as usize;
                }
            }
            assert_ne!(index, usize::MAX);
            index
        };
        for i in 0..self.dim {
            l[i] = (self.points[index][i] - 1) / 2;
        }
        mapped >= 0
    }
}
pub(super) fn grid_kind(k: Kind) -> Option<usize> {
    match k {
        Kind::Iq2Xxs => Some(0),
        Kind::Iq2Xs => Some(1),
        Kind::Iq1S | Kind::Iq1M => Some(2),
        Kind::Iq2S => Some(3),
        Kind::Iq3Xxs => Some(4),
        Kind::Iq3S => Some(5),
        _ => None,
    }
}
pub(super) fn grid(k: Kind) -> Result<Arc<Grid>> {
    let i = grid_kind(k).ok_or(Error::Unsupported)?;
    let mut cache = CACHE.lock().map_err(|_| Error::NativeFailure)?;
    if let Some(g) = &cache[i] {
        return Ok(Arc::clone(g));
    }
    let (codes, dim, bits, want): (&[u16], usize, usize, usize) = match i {
        0 => (&KGRID_2BIT_256, 8, 2, 2),
        1 => (&KGRID_2BIT_512, 8, 2, 2),
        2 => (&KGRID_1BIT_2048, 8, 2, 3),
        3 => (&KGRID_2BIT_1024, 8, 2, 1),
        4 => (&KGRID_256, 4, 3, 2),
        _ => (&KGRID_512, 4, 3, 3),
    };
    let g = Arc::new(Grid::new(codes, dim, bits, want)?);
    cache[i] = Some(Arc::clone(&g));
    Ok(g)
}
pub(in super::super) fn init(k: Kind) -> Result<()> {
    if grid_kind(k).is_some() {
        grid(k)?;
    }
    Ok(())
}
pub(in super::super) fn free(k: Kind) -> Result<()> {
    if let Some(i) = grid_kind(k) {
        CACHE.lock().map_err(|_| Error::NativeFailure)?[i] = None;
    }
    Ok(())
}
pub(super) fn put_h(y: &mut [u8], d: f32) {
    y[..2].copy_from_slice(&half_rn(d).to_le_bytes());
}
pub(super) fn signs<const N: usize>(xb: &[f32], w: &[f32], parity: bool) -> ([f32; N], [u8; 4]) {
    let mut xv = [0.0; N];
    let mut signs = [0u8; 4];
    for k in 0..N / 8 {
        let mut flips = 0;
        let mut s = 0;
        for j in 0..8 {
            let at = k * 8 + j;
            if xb[at] >= 0.0 {
                xv[at] = xb[at];
            } else {
                xv[at] = -xb[at];
                flips += 1;
                s |= 1 << j;
            }
        }
        if parity && flips % 2 == 1 {
            let least = least_error(xb, w, k * 8);
            xv[k * 8 + least] = -xv[k * 8 + least];
            s ^= 1 << least;
        }
        signs[k] = if parity { s & 127 } else { s };
    }
    (xv, signs)
}
/// The position (0..8) in the group at `first` with the smallest weighted square, first one winning ties.
fn least_error(xb: &[f32], w: &[f32], first: usize) -> usize {
    let mut least = 0;
    let mut error = w[first] * xb[first] * xb[first];
    for j in 1..8 {
        let at = first + j;
        let e = w[at] * xb[at] * xb[at];
        if e < error {
            least = j;
            error = e;
        }
    }
    least
}
pub(super) fn totals(x: &[f32], w: &[f32], l: &[i8]) -> (f32, f32) {
    let (mut sx, mut s2) = (0.0, 0.0);
    for i in 0..x.len() {
        let q = (2 * l[i] + 1) as f32;
        sx += w[i] * x[i] * q;
        s2 += w[i] * q * q;
    }
    (sx, s2)
}
/// The values to quantize and their weights.
#[derive(Clone, Copy)]
pub(super) struct QuantTarget<'a> {
    pub(super) x: &'a [f32],
    pub(super) w: &'a [f32],
}
/// One trial of `quant_candidates`: the inverse step, the scale the groups are resolved at and the level count.
#[derive(Clone, Copy)]
pub(super) struct CandidateStep {
    pub(super) inv: f32,
    pub(super) scale: f32,
    pub(super) max: i32,
}
pub(super) fn quant_candidates(g: &Grid, target: QuantTarget, step: CandidateStep, l: &mut [i8], on: &mut [bool]) {
    let QuantTarget { x, w } = target;
    let CandidateStep { inv, scale, max } = step;
    for k in 0..x.len() / g.dim {
        let at = k * g.dim;
        for j in 0..g.dim {
            l[at + j] = nearest(0.5 * (inv * x[at + j] - 1.0)).clamp(0, max - 1) as i8;
        }
        on[k] = g.resolve(&mut l[at..at + g.dim], &x[at..at + g.dim], &w[at..at + g.dim], scale);
    }
}
