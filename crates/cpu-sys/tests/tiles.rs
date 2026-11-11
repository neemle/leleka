//! The register-tiled kernels: every tile shape gives, for each (row, activation) pair, exactly the value
//! of the 1x1 tile at the same level, and all of them stay
//! within the float summation tolerance of the portable reference. (AVX2 and AVX-VNNI differ from each\n//! other only
//! in float rounding: they group the integer products into lanes differently.)

use leleka_cpu_sys as sys;
use leleka_cpu_sys::simd;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

struct Data {
    mx_rows: Vec<Vec<u8>>,
    q8_rows: Vec<Vec<u8>>,
    acts: Vec<sys::PreparedAct>,
    blocks: usize,
}

fn mx_row_set(rng: &mut Rng, blocks: usize) -> Vec<Vec<u8>> {
    (0..4)
        .map(|_| {
            let mut v = Vec::new();
            for _ in 0..blocks {
                v.push(110 + (rng.next() % 30) as u8);
                v.extend((0..16).map(|_| rng.next() as u8));
            }
            v
        })
        .collect()
}

fn q8_row_set(rng: &mut Rng, blocks: usize) -> Vec<Vec<u8>> {
    (0..4)
        .map(|_| {
            let mut v = Vec::new();
            for _ in 0..blocks {
                let scale = 0.001 + (rng.next() % 1000) as f32 * 1e-5;
                v.extend_from_slice(&simd::f32_to_f16(scale).to_le_bytes());
                v.extend((0..32).map(|_| rng.next() as u8)); // any int8 weight is allowed
            }
            v
        })
        .collect()
}

fn act_set(rng: &mut Rng, blocks: usize) -> Vec<sys::PreparedAct> {
    (0..4)
        .map(|_| {
            let scales = (0..blocks)
                .map(|_| 0.0005 + (rng.next() % 1000) as f32 * 1e-5)
                .collect();
            let quants = (0..blocks * 32)
                .map(|_| ((rng.next() % 255) as i64 - 127) as i8)
                .collect();
            sys::PreparedAct::new(scales, quants).unwrap()
        })
        .collect()
}

fn make(rng: &mut Rng, blocks: usize) -> Data {
    let mx_rows = mx_row_set(rng, blocks);
    let q8_rows = q8_row_set(rng, blocks);
    let acts = act_set(rng, blocks);
    Data {
        mx_rows,
        q8_rows,
        acts,
        blocks,
    }
}

/// MXFP4 row with every value made non-negative (clear the sign bit of each nibble).
fn abs_mx(row: &[u8]) -> Vec<u8> {
    row.as_chunks::<17>()
        .0
        .iter()
        .flat_map(|b| std::iter::once(b[0]).chain(b[1..].iter().map(|v| v & 0x77)))
        .collect()
}

/// Q8_0 row with every quant made non-negative (saturating, so -128 becomes 127: still an upper bound
/// up to one unit, which the tolerance absorbs).
fn abs_q8(row: &[u8]) -> Vec<u8> {
    row.as_chunks::<34>()
        .0
        .iter()
        .flat_map(|b| {
            b[..2]
                .iter()
                .copied()
                .chain(b[2..].iter().map(|v| (*v as i8).saturating_abs() as u8))
        })
        .collect()
}
type TileFn = fn(&[&[u8]], &[sys::ActRef], &mut [f32]) -> Result<(), sys::KernelError>;

fn abs_prepared_acts(acts: &[sys::PreparedAct]) -> Vec<sys::PreparedAct> {
    acts.iter()
        .map(|a| {
            let q = a.quants.iter().map(|v| v.saturating_abs()).collect();
            sys::PreparedAct::new(a.scales.clone(), q).unwrap()
        })
        .collect()
}

/// The level under test, the portable reference it is compared with, and the name used in failure messages.
struct TileKernels<'a> {
    kernel: TileFn,
    reference: TileFn,
    label: &'a str,
}

/// What `check_level` compares for every tile shape.
struct Level<'a> {
    blocks: usize,
    rows: &'a [Vec<u8>],
    abs_rows: Vec<Vec<u8>>,
    acts: &'a [sys::PreparedAct],
    abs_acts: Vec<sys::ActRef<'a>>,
    kernel: TileFn,
    reference: TileFn,
    label: &'a str,
}

/// Run `kernel` for every shape and compare with the 1x1 tile and the portable reference.
fn check_level(d: &Data, rows: &[Vec<u8>], abs_row: fn(&[u8]) -> Vec<u8>, kernels: TileKernels) {
    let TileKernels {
        kernel,
        reference,
        label,
    } = kernels;
    let abs_rows: Vec<Vec<u8>> = rows.iter().map(|r| abs_row(r)).collect();
    let abs_prepared = abs_prepared_acts(&d.acts);
    let abs_acts: Vec<sys::ActRef> = abs_prepared.iter().map(|a| a.view()).collect();
    let level = Level {
        blocks: d.blocks,
        rows,
        abs_rows,
        acts: &d.acts,
        abs_acts,
        kernel,
        reference,
        label,
    };
    for nr in 1..=sys::TILE_MAX {
        for na in 1..=sys::TILE_MAX {
            level.check_shape(nr, na);
        }
    }
}

impl Level<'_> {
    /// One tile shape: every pair equals the 1x1 tile and stays near the portable reference.
    fn check_shape(&self, nr: usize, na: usize) {
        let abs_x: Vec<&[u8]> = self.abs_rows[..nr].iter().map(Vec::as_slice).collect();
        let x: Vec<&[u8]> = self.rows[..nr].iter().map(Vec::as_slice).collect();
        let acts: Vec<sys::ActRef> = self.acts[..na].iter().map(|a| a.view()).collect();
        let mut tile = vec![0f32; nr * na];
        (self.kernel)(&x, &acts, &mut tile).unwrap();
        let mut portable = vec![0f32; nr * na];
        (self.reference)(&x, &acts, &mut portable).unwrap();
        for r in 0..nr {
            for a in 0..na {
                let mut one = [0f32; 1];
                (self.kernel)(&x[r..=r], &acts[a..=a], &mut one).unwrap();
                let mut abs_dot = [0f32; 1];
                (self.reference)(&abs_x[r..=r], &self.abs_acts[a..=a], &mut abs_dot).unwrap();
                let pair = Pair {
                    shape: (nr, na),
                    at: (r, a),
                    tile: tile[r * na + a],
                    one: one[0],
                    portable: portable[r * na + a],
                    abs_dot: abs_dot[0],
                };
                self.check_pair(&pair);
            }
        }
    }

    fn check_pair(&self, p: &Pair) {
        let ((nr, na), (r, a)) = (p.shape, p.at);
        assert_eq!(
            p.tile.to_bits(),
            p.one.to_bits(),
            "{}: {nr}x{na} tile, pair ({r},{a}), {} blocks",
            self.label,
            self.blocks
        );
        let (got, want) = (p.tile, p.portable);
        // float summation order: (blocks + 16) * 2^-23 * sum of |terms|, with the sum of
        // |terms| bounded by the same dot over absolute weights and activations
        let bound = (self.blocks as f32 + 16.0) * 2f32.powi(-23) * p.abs_dot;
        assert!(
            (got - want).abs() <= bound,
            "{}: {nr}x{na}, ({r},{a}): {got} vs portable {want} (bound {bound})",
            self.label
        );
    }
}

/// The values compared for one (row, activation) pair of a tile.
struct Pair {
    shape: (usize, usize),
    at: (usize, usize),
    tile: f32,
    one: f32,
    portable: f32,
    abs_dot: f32,
}

#[test]
fn bad_shapes_and_lengths_are_refused() {
    let mut rng = Rng(5);
    let d = make(&mut rng, 3);
    refuse_bad_shapes(&d);
    refuse_bad_lengths(&d);
}

fn refuse_bad_shapes(d: &Data) {
    let one: Vec<&[u8]> = vec![&d.mx_rows[0]];
    let acts = vec![d.acts[0].view()];
    let mut out = [0f32; 1];
    assert_eq!(
        sys::mxfp4_q8r_tile_scalar(&[], &acts, &mut out),
        Err(sys::KernelError::TileShape)
    );
    assert_eq!(
        sys::mxfp4_q8r_tile_scalar(&one, &[], &mut out),
        Err(sys::KernelError::TileShape)
    );
    let five: Vec<&[u8]> = (0..5).map(|_| d.mx_rows[0].as_slice()).collect();
    assert_eq!(
        sys::mxfp4_q8r_tile_scalar(&five, &acts, &mut [0.0; 5]),
        Err(sys::KernelError::TileShape)
    );
}

fn refuse_bad_lengths(d: &Data) {
    let one: Vec<&[u8]> = vec![&d.mx_rows[0]];
    let acts = vec![d.acts[0].view()];
    let mut out = [0f32; 1];
    assert_eq!(
        sys::mxfp4_q8r_tile_scalar(&one, &acts, &mut [0.0; 2]),
        Err(sys::KernelError::LengthMismatch)
    );
    let mut short = d.acts[0].view();
    short.quants = &short.quants[..64];
    assert_eq!(
        sys::mxfp4_q8r_tile_scalar(&one, &[short], &mut out),
        Err(sys::KernelError::LengthMismatch)
    );
    let mut no_corr = d.acts[0].view();
    no_corr.corr = &no_corr.corr[..8];
    assert_eq!(
        sys::mxfp4_q8r_tile_scalar(&one, &[no_corr], &mut out),
        Err(sys::KernelError::LengthMismatch)
    );
    assert!(sys::PreparedAct::new(vec![1.0], vec![0; 31]).is_err());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn tiles_match_the_one_by_one_tile_and_the_portable_reference() {
    if !sys::avx2_available() {
        eprintln!("skipped: no AVX2");
        return;
    }
    let mut rng = Rng(77);
    for blocks in [1usize, 2, 3, 5, 8, 90] {
        let d = make(&mut rng, blocks);
        check_avx2_levels(&d);
        if sys::avxvnni_available() {
            check_avxvnni_levels(&d);
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn check_avx2_levels(d: &Data) {
    check_level(
        d,
        &d.mx_rows,
        abs_mx,
        TileKernels {
            kernel: sys::mxfp4_q8r_tile_avx2,
            reference: sys::mxfp4_q8r_tile_scalar,
            label: "mxfp4 avx2",
        },
    );
    check_level(
        d,
        &d.q8_rows,
        abs_q8,
        TileKernels {
            kernel: sys::q8_q8r_tile_avx2,
            reference: sys::q8_q8r_tile_scalar,
            label: "q8 avx2",
        },
    );
}

#[cfg(target_arch = "x86_64")]
fn check_avxvnni_levels(d: &Data) {
    check_level(
        d,
        &d.mx_rows,
        abs_mx,
        TileKernels {
            kernel: sys::mxfp4_q8r_tile_avxvnni,
            reference: sys::mxfp4_q8r_tile_scalar,
            label: "mxfp4 vnni",
        },
    );
    check_level(
        d,
        &d.q8_rows,
        abs_q8,
        TileKernels {
            kernel: sys::q8_q8r_tile_avxvnni,
            reference: sys::q8_q8r_tile_scalar,
            label: "q8 vnni",
        },
    );
}
