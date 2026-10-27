// Independent GGUF Q6_K packed layout and hand cases. No product/PTX imports.
// Native CUDA ordering is checked separately, not replaced by scalar F32 sums.
#![allow(dead_code)]
pub fn half(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let e = (bits >> 10) & 31;
    let f = bits & 1023;
    if e == 0 {
        let v = f32::from(f) / 16_777_216.;
        if sign == 0 { v } else { -v }
    } else {
        f32::from_bits(
            sign | if e == 31 {
                0x7f800000 | (u32::from(f) << 13)
            } else {
                ((u32::from(e) + 112) << 23) | (u32::from(f) << 13)
            },
        )
    }
}
pub fn code(block: &[u8], i: usize) -> i8 {
    assert!(block.len() == 210 && i < 256);
    let half = i / 128;
    let quarter = i % 128 / 32;
    let lane = i % 32;
    let low =
        (block[half * 64 + (quarter % 2) * 32 + lane] >> (if quarter < 2 { 0 } else { 4 })) & 15;
    let high = (block[128 + half * 32 + lane] >> (quarter * 2)) & 3;
    ((low | (high << 4)) as i16 - 32) as i8
}
pub fn pack_code(block: &mut [u8], i: usize, value: i8) {
    assert!((-32..=31).contains(&value));
    let q = (i16::from(value) + 32) as u8;
    let half = i / 128;
    let quarter = i % 128 / 32;
    let lane = i % 32;
    let shift = if quarter < 2 { 0 } else { 4 };
    let at = half * 64 + (quarter % 2) * 32 + lane;
    block[at] = (block[at] & !(15 << shift)) | ((q & 15) << shift);
    let shift = quarter * 2;
    let at = 128 + half * 32 + lane;
    block[at] = (block[at] & !(3 << shift)) | ((q >> 4) << shift);
}
pub fn scalar(block: &[u8], i: usize) -> f32 {
    let d = half(u16::from_le_bytes(block[208..210].try_into().unwrap()));
    d * f32::from(block[192 + i / 16] as i8) * f32::from(code(block, i))
}
pub fn weights(rows: usize, columns: usize, pattern: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for row in 0..rows {
        for k in 0..columns / 256 {
            let mut b = [0; 210];
            b[208..210].copy_from_slice(&0x3000u16.to_le_bytes());
            let scales = [-128i8, -127, -64, -1, 0, 1, 64, 127];
            for g in 0..16 {
                b[192 + g] = scales[(g + row + k) % 8] as u8;
            }
            for i in 0..256 {
                pack_code(
                    &mut b,
                    i,
                    ((i * 7 + row * 11 + k * 17 + pattern * 5) % 64) as i8 - 32,
                );
            }
            match pattern {
                7 | 8 => {
                    b.fill(0);
                    b[208..210].copy_from_slice(
                        &(if pattern == 8 {
                            if row.is_multiple_of(2) {
                                0x7c00u16
                            } else {
                                0xfc00u16
                            }
                        } else {
                            0x3c00u16
                        })
                        .to_le_bytes(),
                    );
                    b[192..208].fill(2);
                    for i in 0..256 {
                        pack_code(&mut b, i, 1);
                    }
                }
                9 => b[208..210].copy_from_slice(&0x7e00u16.to_le_bytes()),
                10 => b[208..210].copy_from_slice(&1u16.to_le_bytes()),
                12 => b[208..210].copy_from_slice(&0x8000u16.to_le_bytes()),
                _ => {}
            }
            out.extend_from_slice(&b);
        }
    }
    out
}
pub fn activation(n: usize, pattern: usize) -> Vec<f32> {
    (0..n)
        .map(|i| match pattern {
            0 | 9 | 10 | 12 => ((i * 37 % 251) as i32 - 125) as f32 * 0.03125,
            1 => match i % 32 {
                0 => 127.,
                1 => -127.,
                2 => 0.5,
                3 => -0.5,
                _ => 0.,
            },
            2 => 0.,
            3 => -0.,
            4 => {
                if i.is_multiple_of(2) {
                    1000.
                } else {
                    -1000.
                }
            }
            5 => {
                if i.is_multiple_of(2) {
                    1. / 1_048_576.
                } else {
                    -1. / 1_048_576.
                }
            }
            6 => match i % 32 {
                0 => 65504.,
                1 => -65504.,
                _ => 0.,
            },
            7 | 8 => 127.,
            11 => f32::from_bits(1),
            _ => unreachable!(),
        })
        .collect()
}
pub fn f32bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn independent_q6_layout_covers_every_code_scale_position_and_align2_block() {
    assert_eq!(half(0x3c00), 1.);
    assert_eq!(half(0x8000).to_bits(), 0x80000000);
    assert_eq!(half(1).to_bits(), 0x33800000);
    let w = weights(2, 512, 0);
    assert_eq!(w.len(), 840);
    for (number, b) in w.as_chunks::<210>().0.iter().enumerate() {
        let row = number / 2;
        let k = number % 2;
        for i in 0..256 {
            let expected = ((i * 7 + row * 11 + k * 17) % 64) as i8 - 32;
            assert_eq!(code(b, i), expected);
            let scale = [-128i8, -127, -64, -1, 0, 1, 64, 127][(i / 16 + row + k) % 8];
            assert_eq!(scalar(b, i), 0.125 * f32::from(scale) * f32::from(expected));
        }
    }
    // Literal lane0 packed bytes: codes -32,-1,0,31 in four quarters.
    let mut b = [0; 210];
    for (i, q) in [(0, -32), (32, -1), (64, 0), (96, 31)] {
        pack_code(&mut b, i, q);
    }
    assert_eq!([b[0], b[32], b[128]], [0x00, 0xff, 0xe4]);
    for (i, q) in [(0, -32), (32, -1), (64, 0), (96, 31)] {
        assert_eq!(code(&b, i), q);
    }
    // Native-exact hand case:256 weights2, activation127, Q8 scale1/codes127.
    let b = weights(1, 256, 7);
    assert!((0..256).all(|i| scalar(&b, i) == 2.));
    assert_eq!((0..256).map(|i| scalar(&b, i) * 127.).sum::<f32>(), 65024.);
}
