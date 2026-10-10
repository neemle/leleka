// Independent GGUF Q5_K layout/hand oracle. No production decoder/PTX imports.
// General native fast-math numerical parity is measured on the GPU separately.
#![allow(dead_code)]
pub fn half(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let e = (bits >> 10) & 31;
    let f = bits & 1023;
    if e == 0 {
        let x = f as f32 * (1.0 / 16_777_216.0);
        if sign == 0 { x } else { -x }
    } else {
        f32::from_bits(
            sign | if e == 31 {
                0x7f800000 | ((f as u32) << 13)
            } else {
                ((e as u32 + 112) << 23) | ((f as u32) << 13)
            },
        )
    }
}
pub fn scale_min(scales: &[u8], group: usize) -> (u8, u8) {
    assert!(scales.len() == 12 && group < 8);
    if group < 4 {
        (scales[group] & 63, scales[group + 4] & 63)
    } else {
        (
            (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
            (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
        )
    }
}
pub fn pack_scale_min(scales: &mut [u8], group: usize, scale: u8, min: u8) {
    assert!(scale < 64 && min < 64 && group < 8);
    if group < 4 {
        scales[group] |= scale;
        scales[group + 4] |= min;
    } else {
        scales[group + 4] |= (scale & 15) | ((min & 15) << 4);
        scales[group - 4] |= (scale >> 4) << 6;
        scales[group] |= (min >> 4) << 6;
    }
}
pub fn code(block: &[u8], i: usize) -> u8 {
    assert!(block.len() == 176 && i < 256);
    let group = i / 32;
    let lane = i % 32;
    let low = (block[48 + (group / 2) * 32 + lane] >> (4 * (group % 2))) & 15;
    low | (((block[16 + lane] >> group) & 1) << 4)
}
pub fn scalar(block: &[u8], i: usize) -> f32 {
    let (s, m) = scale_min(&block[4..16], i / 32);
    half(u16::from_le_bytes(block[0..2].try_into().unwrap())) * s as f32 * code(block, i) as f32
        - half(u16::from_le_bytes(block[2..4].try_into().unwrap())) * m as f32
}
pub fn weights(rows: usize, columns: usize, pattern: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for row in 0..rows {
        for k in 0..columns / 256 {
            let mut b = [0u8; 176];
            // Exactly representable halves; row/block vary independently.
            b[0..2].copy_from_slice(&0x3000u16.to_le_bytes()); // 1/8
            b[2..4].copy_from_slice(&0x2800u16.to_le_bytes()); // 1/32
            for g in 0..8 {
                pack_scale_min(
                    &mut b[4..16],
                    g,
                    ((g * 9 + row * 7 + k * 3 + 1) % 64) as u8,
                    ((g * 13 + row * 3 + k * 5) % 64) as u8,
                );
            }
            for i in 0..256 {
                let g = i / 32;
                let lane = i % 32;
                let q = ((i * 7 + row * 11 + k * 17 + pattern * 5) % 32) as u8;
                b[48 + (g / 2) * 32 + lane] |= (q & 15) << (4 * (g % 2));
                b[16 + lane] |= (q >> 4) << g;
            }
            if pattern == 7 {
                b.fill(0);
                b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                b[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
                for g in 0..8 {
                    pack_scale_min(&mut b[4..16], g, 2, 3);
                    for lane in 0..32 {
                        let q = (g * 4 + lane % 4) as u8;
                        b[48 + (g / 2) * 32 + lane] |= (q & 15) << (4 * (g % 2));
                        b[16 + lane] |= (q >> 4) << g;
                    }
                }
            } else if pattern == 8 {
                b[0..2].copy_from_slice(&0x7c00u16.to_le_bytes());
            } else if pattern == 9 {
                b[0..2].copy_from_slice(&0x7e00u16.to_le_bytes());
            }
            out.extend_from_slice(&b);
        }
    }
    out
}
pub fn activation(n: usize, pattern: usize) -> Vec<f32> {
    (0..n)
        .map(|i| match pattern {
            0 => ((i * 37 % 251) as i32 - 125) as f32 * 0.03125,
            1 => match i % 32 {
                0 => 127.0,
                1 => -127.0,
                2 => 0.5,
                3 => -0.5,
                _ => 0.0,
            },
            2 => 0.0,
            3 => -0.0,
            4 => {
                if i.is_multiple_of(2) {
                    1000.0
                } else {
                    -1000.0
                }
            }
            5 => {
                if i.is_multiple_of(2) {
                    1.0 / 1_048_576.0
                } else {
                    -1.0 / 1_048_576.0
                }
            }
            6 => match i % 32 {
                0 => 65504.0,
                1 => -65504.0,
                _ => 0.0,
            },
            7 => 127.0,
            8 | 9 => ((i * 37 % 251) as i32 - 125) as f32 * 0.03125,
            _ => unreachable!(),
        })
        .collect()
}
pub fn f32bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}
#[test]
fn packed_layout_independent_hand_oracle() {
    assert_eq!(half(0x3c00), 1.0);
    assert_eq!(half(0x3000), 0.125);
    assert_eq!(half(0x0001).to_bits(), 0x33800000);
    assert_eq!(half(0x8000).to_bits(), 0x80000000);
    let mut scales = [0u8; 12];
    let pairs = [
        (0, 63),
        (1, 32),
        (15, 16),
        (16, 15),
        (31, 1),
        (32, 0),
        (48, 48),
        (63, 63),
    ];
    for (g, (s, m)) in pairs.into_iter().enumerate() {
        pack_scale_min(&mut scales, g, s, m);
    }
    // Recorded packed words derived from the GGUF six-bit layout, not decoder output.
    assert_eq!(scales, [64, 129, 207, 208, 63, 32, 208, 207, 31, 0, 0, 255]);
    for (g, pair) in pairs.into_iter().enumerate() {
        assert_eq!(scale_min(&scales, g), pair);
    }
    let mut b = [0u8; 176];
    b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    b[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
    for g in 0..8 {
        pack_scale_min(&mut b[4..16], g, 2, 3);
        for lane in 0..32 {
            let q = (g * 4 + lane % 4) as u8;
            b[48 + (g / 2) * 32 + lane] |= (q & 15) << (4 * (g % 2));
            b[16 + lane] |= (q >> 4) << g;
        }
    }
    for i in 0..256 {
        let expected = (i / 32 * 4 + i % 4) as u8;
        assert_eq!(code(&b, i), expected);
        assert_eq!(scalar(&b, i), 2.0 * expected as f32 - 1.5);
    }
    // A constant d=1, scale=2, min=3, dmin=.5 block dot ones is exactly 7552.
    let hand: f32 = (0..256).map(|i| scalar(&b, i)).sum();
    assert_eq!(hand, 7552.0);
}
