//! The register-tiled kernels: every tile shape gives, for each (row, activation) pair, exactly the value
//! of the 1x1 tile at the same level, the AVX2 and AVX-VNNI levels agree bit for bit, and all of them stay
//! within the float summation tolerance of the portable reference.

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
    ys: Vec<Vec<f32>>,
    yq: Vec<Vec<i8>>,
    blocks: usize,
}

fn make(rng: &mut Rng, blocks: usize) -> Data {
    let mx_rows = (0..4)
        .map(|_| {
            let mut v = Vec::new();
            for _ in 0..blocks {
                v.push(110 + (rng.next() % 30) as u8);
                v.extend((0..16).map(|_| rng.next() as u8));
            }
            v
        })
        .collect();
    let q8_rows = (0..4)
        .map(|_| {
            let mut v = Vec::new();
            for _ in 0..blocks {
                let scale = 0.001 + (rng.next() % 1000) as f32 * 1e-5;
                v.extend_from_slice(&simd::f32_to_f16(scale).to_le_bytes());
                v.extend((0..32).map(|_| rng.next() as u8)); // any int8 weight is allowed
            }
            v
        })
        .collect();
    let ys = (0..4)
        .map(|_| {
            (0..blocks)
                .map(|_| 0.0005 + (rng.next() % 1000) as f32 * 1e-5)
                .collect()
        })
        .collect();
    let yq = (0..4)
        .map(|_| {
            (0..blocks * 32)
                .map(|_| ((rng.next() % 255) as i64 - 127) as i8)
                .collect()
        })
        .collect();
    Data {
        mx_rows,
        q8_rows,
        ys,
        yq,
        blocks,
    }
}

type TileFn = fn(&[&[u8]], &[&[f32]], &[&[i8]], &mut [f32]) -> Result<(), sys::KernelError>;

/// Run `kernel` for every shape and compare with the 1x1 tile and the portable reference.
fn check_level(d: &Data, rows: &[Vec<u8>], kernel: TileFn, reference: TileFn, label: &str) {
    for nr in 1..=sys::TILE_MAX {
        for na in 1..=sys::TILE_MAX {
            let x: Vec<&[u8]> = rows[..nr].iter().map(Vec::as_slice).collect();
            let ys: Vec<&[f32]> = d.ys[..na].iter().map(Vec::as_slice).collect();
            let yq: Vec<&[i8]> = d.yq[..na].iter().map(Vec::as_slice).collect();
            let mut tile = vec![0f32; nr * na];
            kernel(&x, &ys, &yq, &mut tile).unwrap();
            let mut portable = vec![0f32; nr * na];
            reference(&x, &ys, &yq, &mut portable).unwrap();
            for r in 0..nr {
                for a in 0..na {
                    let mut one = [0f32; 1];
                    kernel(&x[r..=r], &ys[a..=a], &yq[a..=a], &mut one).unwrap();
                    assert_eq!(
                        tile[r * na + a].to_bits(),
                        one[0].to_bits(),
                        "{label}: {nr}x{na} tile, pair ({r},{a}), {} blocks",
                        d.blocks
                    );
                    let (got, want) = (tile[r * na + a], portable[r * na + a]);
                    // each block term is below 2^-3 * 127 * 127 * 32 * the scale product; use the
                    // portable value's own magnitude plus a generous bound on the largest term
                    let bound = (d.blocks as f32 + 16.0) * 2f32.powi(-23) * 4000.0;
                    assert!(
                        (got - want).abs() <= bound.max(want.abs() * 1e-5),
                        "{label}: {nr}x{na}, ({r},{a}): {got} vs portable {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn bad_shapes_and_lengths_are_refused() {
    let mut rng = Rng(5);
    let d = make(&mut rng, 3);
    let one: Vec<&[u8]> = vec![&d.mx_rows[0]];
    let ys: Vec<&[f32]> = vec![&d.ys[0]];
    let yq: Vec<&[i8]> = vec![&d.yq[0]];
    let mut out = [0f32; 1];
    assert_eq!(
        sys::mxfp4_q8r_tile_scalar(&[], &ys, &yq, &mut out),
        Err(sys::KernelError::TileShape)
    );
    assert_eq!(
        sys::mxfp4_q8r_tile_scalar(&one, &[], &[], &mut out),
        Err(sys::KernelError::TileShape)
    );
    let five: Vec<&[u8]> = (0..5).map(|_| d.mx_rows[0].as_slice()).collect();
    assert_eq!(
        sys::mxfp4_q8r_tile_scalar(&five, &ys, &yq, &mut [0.0; 5]),
        Err(sys::KernelError::TileShape)
    );
    assert_eq!(
        sys::mxfp4_q8r_tile_scalar(&one, &ys, &yq, &mut [0.0; 2]),
        Err(sys::KernelError::LengthMismatch)
    );
    let short: Vec<&[i8]> = vec![&d.yq[0][..64]];
    assert_eq!(
        sys::mxfp4_q8r_tile_scalar(&one, &ys, &short, &mut out),
        Err(sys::KernelError::LengthMismatch)
    );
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
        check_level(
            &d,
            &d.mx_rows,
            sys::mxfp4_q8r_tile_avx2,
            sys::mxfp4_q8r_tile_scalar,
            "mxfp4 avx2",
        );
        check_level(
            &d,
            &d.q8_rows,
            sys::q8_q8r_tile_avx2,
            sys::q8_q8r_tile_scalar,
            "q8 avx2",
        );
        if sys::avxvnni_available() {
            check_level(
                &d,
                &d.mx_rows,
                sys::mxfp4_q8r_tile_avxvnni,
                sys::mxfp4_q8r_tile_scalar,
                "mxfp4 vnni",
            );
            check_level(
                &d,
                &d.q8_rows,
                sys::q8_q8r_tile_avxvnni,
                sys::q8_q8r_tile_scalar,
                "q8 vnni",
            );
            // the two levels agree bit for bit
            let x: Vec<&[u8]> = d.mx_rows.iter().map(Vec::as_slice).collect();
            let ys: Vec<&[f32]> = d.ys.iter().map(Vec::as_slice).collect();
            let yq: Vec<&[i8]> = d.yq.iter().map(Vec::as_slice).collect();
            let (mut a, mut b) = (vec![0f32; 16], vec![0f32; 16]);
            sys::mxfp4_q8r_tile_avx2(&x, &ys, &yq, &mut a).unwrap();
            sys::mxfp4_q8r_tile_avxvnni(&x, &ys, &yq, &mut b).unwrap();
            assert_eq!(
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }
}
