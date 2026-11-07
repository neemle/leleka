//! Moved out of the parent module by STRA-338: fn alloc, impl Grid, fn grid_kind, fn grid, fn init, fn free ....

#[allow(unused_imports)]
use super::*;

pub(super) fn alloc<T: Default>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    v.resize_with(n, T::default);
    Ok(v)
}
impl Grid {
    pub(super) fn new(codes: &[u16], dim: usize, bits: usize, want: usize) -> Result<Self> {
        let size = if dim == 8 { 43692 } else { 4096 };
        let (points, mut map) = Self::index_codes(codes, dim, bits, size)?;
        let mut dist = alloc::<(i32, u16)>(codes.len())?;
        let (counts, total) = Self::count_neighbors(&map, &points, (dim, bits, want), &mut dist)?;
        let neighbors = Self::index_neighbors(&mut map, &points, (dim, bits), (&counts, total), &mut dist)?;
        Ok(Self { points, map, neighbors, dim, bits })
    }
    /// The lattice points of the codes, and the table from a code to its point (or -1 when off the grid).
    fn index_codes(codes: &[u16], dim: usize, bits: usize, size: usize) -> Result<(Vec<[i8; 8]>, Vec<i32>)> {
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
    /// Fills `dist` with the grid points ordered by distance from lattice position `i`.
    fn sort_by_distance(i: usize, dim: usize, bits: usize, points: &[[i8; 8]], dist: &mut [(i32, u16)]) {
        Self::distances(i, dim, bits, points, dist);
        dist.sort_unstable();
    }
    /// The neighbour count of every off-grid position, and the length of the neighbour table.
    fn count_neighbors(
        map: &[i32],
        points: &[[i8; 8]],
        (dim, bits, want): (usize, usize, usize),
        dist: &mut [(i32, u16)],
    ) -> Result<(Vec<usize>, usize)> {
        let mut counts = alloc::<usize>(map.len())?;
        let mut total = 0usize;
        for i in 0..map.len() {
            if map[i] >= 0 {
                continue;
            }
            Self::sort_by_distance(i, dim, bits, points, dist);
            let n = Self::count(dist, want);
            counts[i] = n;
            total = total.checked_add(n + 1).ok_or(Error::Allocation)?;
        }
        Ok((counts, total))
    }
    /// Builds the neighbour table and points every off-grid map entry at its slot as `-(slot + 1)`.
    fn index_neighbors(
        map: &mut [i32],
        points: &[[i8; 8]],
        (dim, bits): (usize, usize),
        (counts, total): (&[usize], usize),
        dist: &mut [(i32, u16)],
    ) -> Result<Vec<u16>> {
        let mut neighbors = alloc::<u16>(total)?;
        let mut at = 0;
        for i in 0..map.len() {
            if map[i] >= 0 {
                continue;
            }
            Self::sort_by_distance(i, dim, bits, points, dist);
            let n = counts[i];
            map[i] = -((at + 1) as i32);
            neighbors[at] = n as u16;
            for j in 0..n {
                neighbors[at + 1 + j] = dist[j].1;
            }
            at += n + 1;
        }
        Ok(neighbors)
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
    /// The neighbour of the off-grid slot `at` with the smallest weighted error for `scale`.
    fn best_neighbor(&self, at: usize, scale: f32, x: &[f32], w: &[f32]) -> usize {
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
        index
    }
    pub(super) fn resolve(&self, l: &mut [i8], x: &[f32], w: &[f32], scale: f32) -> bool {
        let mapped = self.map[self.key(l)];
        let index = if mapped >= 0 {
            mapped as usize
        } else {
            let index = self.best_neighbor((-mapped - 1) as usize, scale, x, w);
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
/// The sign mask of the 8-element group starting at `base` (bit `j` set for a negative value), with the flip count;
/// `xv` receives the magnitudes.
fn fold_group<const N: usize>(xb: &[f32], xv: &mut [f32; N], base: usize) -> (u8, usize) {
    let mut flips = 0;
    let mut s = 0u8;
    for j in 0..8 {
        let at = base + j;
        if xb[at] >= 0.0 {
            xv[at] = xb[at];
        } else {
            xv[at] = -xb[at];
            flips += 1;
            s |= 1 << j;
        }
    }
    (s, flips)
}
/// The position in the group at `base` whose weighted energy is smallest (the first on ties).
fn least_energy_index(xb: &[f32], w: &[f32], base: usize) -> usize {
    let mut least = 0;
    let mut error = w[base] * xb[base] * xb[base];
    for j in 1..8 {
        let at = base + j;
        let e = w[at] * xb[at] * xb[at];
        if e < error {
            least = j;
            error = e;
        }
    }
    least
}
pub(super) fn signs<const N: usize>(xb: &[f32], w: &[f32], parity: bool) -> ([f32; N], [u8; 4]) {
    let mut xv = [0.0; N];
    let mut signs = [0u8; 4];
    for k in 0..N / 8 {
        let (mut s, flips) = fold_group(xb, &mut xv, k * 8);
        if parity && flips % 2 == 1 {
            let least = least_energy_index(xb, w, k * 8);
            xv[k * 8 + least] = -xv[k * 8 + least];
            s ^= 1 << least;
        }
        signs[k] = if parity { s & 127 } else { s };
    }
    (xv, signs)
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
pub(super) fn quant_candidates(
    g: &Grid,
    inv: f32,
    x: &[f32],
    w: &[f32],
    scale: f32,
    l: &mut [i8],
    max: i32,
    on: &mut [bool],
) {
    for k in 0..x.len() / g.dim {
        let at = k * g.dim;
        for j in 0..g.dim {
            l[at + j] = nearest(0.5 * (inv * x[at + j] - 1.0)).clamp(0, max - 1) as i8;
        }
        on[k] = g.resolve(&mut l[at..at + g.dim], &x[at..at + g.dim], &w[at..at + g.dim], scale);
    }
}
