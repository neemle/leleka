//! IQ2_S and IQ3_XXS tables and bit parity with the pinned C reference.

use super::super::*;
use super::common::{assert_shape_refusals, with_source};

fn pinned_c_table_bytes(name: &str, count: usize, width: usize) -> Vec<u8> {
    let source = include_str!("../../../third_party/ggml/ggml-common.h");
    let marker = format!(", {name}, {count})");
    let body = source
        .split_once(&marker)
        .unwrap()
        .1
        .split_once("GGML_TABLE_END()")
        .unwrap()
        .0;
    let values: Vec<u64> = body
        .split(',')
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| {
            if let Some(hex) = v.strip_prefix("0x") {
                u64::from_str_radix(hex, 16).unwrap()
            } else {
                v.parse().unwrap()
            }
        })
        .collect();
    assert_eq!(values.len(), count);
    values
        .iter()
        .flat_map(|value| value.to_le_bytes()[..width].to_vec())
        .collect()
}

/// (table name, entries, bytes per entry, SHA-256 of the little-endian table bytes) recorded with the port.
const PINNED_TABLES: [(&str, usize, usize, &str); 4] = [
    (
        "iq2s_grid",
        1024,
        8,
        "e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88",
    ),
    (
        "iq3xxs_grid",
        256,
        4,
        "46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d",
    ),
    (
        "ksigns_iq2xs",
        128,
        1,
        "a76742a603f8beca5212ecce0f1f02f11a4887fd2f7c8b15aca0ea3eb3380c31",
    ),
    (
        "kmask_iq2xs",
        8,
        1,
        "5ac9831b2e30eb285ef34f8501620f878432d5c04331ad1ae47f977a83ba41a5",
    ),
];

#[test]
fn pinned_c_iq2s_iq3xxs_complete_grid_sign_and_mask_bytes_match_port_provenance() {
    use sha2::{Digest, Sha256};
    for (name, count, width, digest) in PINNED_TABLES {
        let bytes = pinned_c_table_bytes(name, count, width);
        assert_eq!(hex::encode(Sha256::digest(&bytes)), digest);
        if name.ends_with("_grid") {
            assert!(bytes.iter().all(|value| *value != 0));
        }
    }
}

// Independently pack wire fields; neither decoder nor its tables/helpers generate inputs.
fn synthetic_iq2s_iq3xxs_block(kind: u32, bits: u16, pattern: usize) -> Vec<u8> {
    let mut block = vec![0u8; if kind == 22 { 82 } else { 98 }];
    block[..2].copy_from_slice(&bits.to_le_bytes());
    if kind == 22 {
        for group in 0..32 {
            let grid = (pattern + group * 17) & 1023;
            block[2 + group] = grid as u8;
            block[66 + group / 4] |= ((grid >> 8) as u8) << ((group % 4) * 2);
            block[34 + group] = (pattern + group * 29) as u8;
        }
        for subblock in 0..8 {
            block[74 + subblock] =
                (((pattern + subblock) & 15) | ((((pattern >> 4) + subblock) & 15) << 4)) as u8;
        }
    } else {
        assert_eq!(kind, 18);
        for field in 0..64 {
            block[2 + field] = (pattern + field * 17) as u8;
        }
        for subblock in 0..8 {
            let mut word = ((((pattern >> 7) + subblock) & 15) as u32) << 28;
            for group in 0..4 {
                word |= (((pattern + group * 17 + subblock * 29) & 127) as u32) << (group * 7);
            }
            block[66 + subblock * 4..70 + subblock * 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    block
}

fn rust_iq2s_iq3xxs_into(kind: u32, source: &[u8], output: &mut [f32]) -> Result<(), String> {
    if kind == 22 {
        leleka_quant_core::iq2_s::decode_into(source, output)
    } else {
        assert_eq!(kind, 18);
        leleka_quant_core::iq3_xxs::decode_into(source, output)
    }
}

fn assert_iq2s_iq3xxs_c_bits(kind: u32, source: &[u8], finite: bool) {
    let bytes = if kind == 22 { 82 } else { 98 };
    let mut expected = vec![0.0; source.len() / bytes * 256];
    let mut actual = vec![0.0; expected.len()];
    decode_into(kind, source, &mut expected).unwrap();
    rust_iq2s_iq3xxs_into(kind, source, &mut actual).unwrap();
    for (position, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        if finite {
            assert!(actual.is_finite() && expected.is_finite());
        }
        if expected.is_nan() {
            assert!(actual.is_nan(), "kind {kind} position {position}");
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "kind {kind} position {position}"
            );
        }
    }
}

#[test]
fn pinned_ggml_iq2s_iq3xxs_every_finite_fp16_matches_c_bits() {
    let mut headers = 0;
    for bits in 0..=u16::MAX {
        if bits & 0x7c00 == 0x7c00 {
            continue;
        }
        for kind in [22, 18] {
            assert_iq2s_iq3xxs_c_bits(
                kind,
                &synthetic_iq2s_iq3xxs_block(kind, bits, usize::from(bits)),
                true,
            );
        }
        headers += 1;
    }
    assert_eq!(headers, 63_488);
}

/// Which grid, sign, subscale and output-sign values each position has produced over the sweep.
struct GridCoverage {
    grids: Vec<Vec<bool>>,
    signs: Vec<Vec<bool>>,
    scale: Vec<[bool; 16]>,
    output_signs: Vec<[bool; 2]>,
}

impl GridCoverage {
    fn new(kind: u32) -> Self {
        let grid_count = if kind == 22 { 1024 } else { 256 };
        let group_count = if kind == 22 { 32 } else { 64 };
        let sign_count = if kind == 22 { 256 } else { 128 };
        Self {
            grids: vec![vec![false; grid_count]; group_count],
            signs: vec![vec![false; sign_count]; 32],
            scale: vec![[false; 16]; if kind == 22 { 16 } else { 8 }],
            output_signs: vec![[false; 2]; 256],
        }
    }

    /// Records the grid and sign of one IQ2_S group and returns the sign byte.
    fn record_iq2s_group(&mut self, block: &[u8], group: usize) -> u8 {
        let grid = usize::from(block[2 + group])
            | (usize::from((block[66 + group / 4] >> ((group % 4) * 2)) & 3) << 8);
        self.grids[group][grid] = true;
        let sign = usize::from(block[34 + group]);
        self.signs[group][sign] = true;
        sign as u8
    }

    /// Records the two grids and the sign code of one IQ3_XXS group and returns the sign byte.
    fn record_iq3xxs_group(&mut self, block: &[u8], group: usize, c_signs: &[u8]) -> u8 {
        let subblock = group / 4;
        let word = u32::from_le_bytes(
            block[66 + subblock * 4..70 + subblock * 4]
                .try_into()
                .unwrap(),
        );
        let code = ((word >> ((group % 4) * 7)) & 127) as usize;
        self.signs[group][code] = true;
        self.grids[group * 2][usize::from(block[2 + group * 2])] = true;
        self.grids[group * 2 + 1][usize::from(block[3 + group * 2])] = true;
        c_signs[code]
    }

    fn record_scale(&mut self, kind: u32, block: &[u8], position: usize) {
        let code = if kind == 22 {
            (block[74 + position / 2] >> ((position % 2) * 4)) & 15
        } else {
            let word = u32::from_le_bytes(
                block[66 + position * 4..70 + position * 4]
                    .try_into()
                    .unwrap(),
            );
            (word >> 28) as u8
        };
        self.scale[position][usize::from(code)] = true;
    }

    fn record(&mut self, kind: u32, block: &[u8], c_signs: &[u8]) {
        for group in 0..32 {
            let sign = if kind == 22 {
                self.record_iq2s_group(block, group)
            } else {
                self.record_iq3xxs_group(block, group, c_signs)
            };
            for lane in 0..8 {
                self.output_signs[group * 8 + lane][usize::from((sign >> lane) & 1)] = true;
            }
        }
        for position in 0..self.scale.len() {
            self.record_scale(kind, block, position);
        }
    }

    fn assert_complete(&self) {
        assert!(self.grids.iter().all(|seen| seen.iter().all(|v| *v)));
        assert!(self.signs.iter().all(|seen| seen.iter().all(|v| *v)));
        assert!(self.scale.iter().all(|seen| seen.iter().all(|v| *v)));
        assert!(self.output_signs.iter().all(|seen| seen.iter().all(|v| *v)));
    }
}

#[test]
fn pinned_ggml_iq2s_iq3xxs_all_grid_sign_subscale_positions_match_c_bits() {
    let c_signs = pinned_c_table_bytes("ksigns_iq2xs", 128, 1);
    for kind in [22, 18] {
        let mut coverage = GridCoverage::new(kind);
        for pattern in 0..if kind == 22 { 1024 } else { 2048 } {
            let block = synthetic_iq2s_iq3xxs_block(kind, 0xb555, pattern);
            assert_iq2s_iq3xxs_c_bits(kind, &block, true);
            coverage.record(kind, &block, &c_signs);
        }
        coverage.assert_complete();
    }
}

#[test]
fn pinned_ggml_iq2s_iq3xxs_every_raw_field_byte_matches_c_bits() {
    for kind in [22, 18] {
        let bytes = if kind == 22 { 82 } else { 98 };
        let mut seen = vec![[false; 256]; bytes - 2];
        for pattern in 0..=u8::MAX {
            let mut block = vec![0; bytes];
            block[..2].copy_from_slice(&0x3555u16.to_le_bytes());
            for (field, flags) in seen.iter_mut().enumerate() {
                let value = pattern
                    .wrapping_mul((field * 2 + 1) as u8)
                    .rotate_left((field % 8) as u32)
                    .wrapping_add((field * 19) as u8);
                block[2 + field] = value;
                flags[usize::from(value)] = true;
            }
            assert_iq2s_iq3xxs_c_bits(kind, &block, true);
        }
        assert!(seen.iter().all(|seen| seen.iter().all(|v| *v)));
    }
}

#[test]
fn pinned_ggml_iq2s_iq3xxs_all_nonfinite_headers_and_zero_fields_preserve_c_values() {
    let mut headers = 0;
    for bits in 0..=u16::MAX {
        if bits & 0x7c00 != 0x7c00 {
            continue;
        }
        for kind in [22, 18] {
            let mut block = synthetic_iq2s_iq3xxs_block(kind, bits, usize::from(bits));
            assert_iq2s_iq3xxs_c_bits(kind, &block, false);
            block[2..].fill(0);
            assert_iq2s_iq3xxs_c_bits(kind, &block, false);
        }
        headers += 1;
    }
    assert_eq!(headers, 2048);
}

/// Decodes `edges.len()` blocks of edge headers in `source` and checks the shape refusals.
fn check_iq2s_iq3xxs_bulk(kind: u32, edges: &[u16], source: &mut [u8]) {
    let bytes = source.len() / edges.len();
    for (number, bits) in edges.iter().enumerate() {
        let block = synthetic_iq2s_iq3xxs_block(kind, *bits, number * 257);
        source[number * bytes..(number + 1) * bytes].copy_from_slice(&block);
    }
    assert_iq2s_iq3xxs_c_bits(kind, source, true);
    let outputs = edges.len() * 256;
    let cases = [
        (0, outputs),
        (source.len() - 1, outputs),
        (source.len(), outputs - 1),
        (source.len(), outputs + 1),
    ];
    assert_shape_refusals(kind, source, &cases, |input, output| {
        rust_iq2s_iq3xxs_into(kind, input, output)
    });
}

#[test]
fn pinned_ggml_iq2s_iq3xxs_aligned_unaligned_bulk_and_shape_sentinels_match() {
    let edges = [
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3555, 0xb555, 0x3800,
        0xb800, 0x3c00, 0xbc00, 0x7bff, 0xfbff,
    ];
    for kind in [22, 18] {
        let bytes = if kind == 22 { 82 } else { 98 };
        for unaligned in [false, true] {
            with_source(edges.len() * bytes, unaligned, |source| {
                check_iq2s_iq3xxs_bulk(kind, &edges, source)
            });
        }
    }
}
