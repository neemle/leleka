//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

#[test]
fn hand_computed_window_layout() {
    // Level 3, group 64, elements 37..338: words 1..11 (10), groups 0..6 (6).
    let g = DecodeGeometry::for_window(3, 64, 37, 301).unwrap();
    assert_eq!(
        g,
        DecodeGeometry {
            level: 3,
            group: 64,
            count: 301,
            head32: 5,
            head_group: 37,
            scales_offset: 64,
            planes_offset: 80,      // round_up(64 + 6*2, 16)
            plane_stride_words: 12, // round_up(10, 4)
            window_words: 10,
            window_groups: 6,
            packet_bytes: 80 + 3 * 12 * 4,
        }
    );
    g.validate().unwrap();
    assert_eq!(g.grid(), 2);
    assert_eq!((g.packet_len(), g.output_len()), (224, 1204));
    assert_eq!(g.scalars(), [3, 3, 301, 5, 37, 64, 64, 80, 12, 10, 6, 224]);
}

#[test]
fn level_group_and_count_bounds() {
    for level in [0, 1, 6, 8, u32::MAX] {
        assert!(DecodeGeometry::for_window(level, 32, 0, 1).is_err());
    }
    for level in 2..=5 {
        assert!(DecodeGeometry::for_window(level, 32, 0, 1).is_ok());
    }
    for group in [0, 1, 16, 31, 33, 48, 1056, u32::MAX] {
        assert!(
            DecodeGeometry::for_window(2, group, 0, 1).is_err(),
            "{group}"
        );
    }
    for group in [32, 64, 96, 128, 1024] {
        assert!(DecodeGeometry::for_window(2, group, 0, 1).is_ok());
    }
    assert!(DecodeGeometry::for_window(2, 32, 0, 0).is_err());
    assert!(DecodeGeometry::for_window(2, 32, 0, MAX_RANGE_ELEMENTS).is_ok());
    assert!(DecodeGeometry::for_window(2, 32, 0, MAX_RANGE_ELEMENTS + 1).is_err());
    assert!(DecodeGeometry::for_window(2, 32, u64::MAX, 1).is_err());
    assert!(DecodeGeometry::for_window(2, 32, u64::MAX - 5, 10).is_err());
}

#[test]
fn every_layout_from_for_window_validates_and_fits_u32() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    for _ in 0..2000 {
        let level = 2 + (next() % 4) as u32;
        let group = 32 * (1 + (next() % 32) as u32);
        let start = next() % (1 << 40);
        let count = 1 + next() % 100_000;
        let g = DecodeGeometry::for_window(level, group, start, count).unwrap();
        g.validate().unwrap();
        assert_eq!(g.head32 as u64, start % 32);
        assert_eq!(g.head_group as u64, start % u64::from(group));
        assert!(g.packet_bytes as u64 >= BOOK_REGION_BYTES);
        assert_eq!(g.planes_offset % 16, 0);
    }
    // Largest packet: level 5, full range, worst-case unaligned start.
    let g = DecodeGeometry::for_window(5, 32, 31, MAX_RANGE_ELEMENTS).unwrap();
    g.validate().unwrap();
    assert!(g.packet_bytes < 1 << 31);
}

#[test]
fn validate_rejects_each_corruption() {
    let good = DecodeGeometry::for_window(4, 96, 100, 700).unwrap();
    good.validate().unwrap();
    let cases: [(&str, DecodeGeometry); 14] = [
        ("level 1", DecodeGeometry { level: 1, ..good }),
        ("level 6", DecodeGeometry { level: 6, ..good }),
        ("count 0", DecodeGeometry { count: 0, ..good }),
        (
            "count max+1",
            DecodeGeometry {
                count: MAX_RANGE_ELEMENTS as u32 + 1,
                ..good
            },
        ),
        ("group 0", DecodeGeometry { group: 0, ..good }),
        ("group 33", DecodeGeometry { group: 33, ..good }),
        ("head32", DecodeGeometry { head32: 32, ..good }),
        (
            "head_group",
            DecodeGeometry {
                head_group: good.group,
                ..good
            },
        ),
        (
            "words short",
            DecodeGeometry {
                window_words: good.window_words - 1,
                ..good
            },
        ),
        (
            "groups short",
            DecodeGeometry {
                window_groups: good.window_groups - 1,
                ..good
            },
        ),
        (
            "stride",
            DecodeGeometry {
                plane_stride_words: good.plane_stride_words - 1,
                ..good
            },
        ),
        (
            "planes misaligned",
            DecodeGeometry {
                planes_offset: good.planes_offset + 2,
                ..good
            },
        ),
        (
            "packet short",
            DecodeGeometry {
                packet_bytes: good.packet_bytes - 4,
                ..good
            },
        ),
        (
            "scales odd",
            DecodeGeometry {
                scales_offset: 65,
                ..good
            },
        ),
    ];
    for (name, bad) in cases {
        assert!(bad.validate().is_err(), "{name}");
    }
}

#[test]
fn multiply_geometry_bounds() {
    let ok = MultiplyGeometry {
        columns: 2048,
        rows: 512,
        tokens: 8,
    };
    ok.validate().unwrap();
    assert_eq!(ok.weights_len(), 2048 * 512 * 4);
    assert_eq!(ok.input_len(), 2048 * 8 * 4);
    assert_eq!(ok.output_len(), 512 * 8 * 4);
    for bad in [
        MultiplyGeometry { columns: 0, ..ok },
        MultiplyGeometry { rows: 0, ..ok },
        MultiplyGeometry { tokens: 0, ..ok },
        MultiplyGeometry { tokens: 9, ..ok },
        MultiplyGeometry {
            columns: (MAX_COLUMNS + 1) as u32,
            rows: 1,
            tokens: 1,
        },
        MultiplyGeometry {
            columns: 4096,
            rows: 4097,
            tokens: 1,
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
}

#[test]
fn expert_shape_requires_consistent_single_token_matrices() {
    let m = |columns, rows| MultiplyGeometry {
        columns,
        rows,
        tokens: 1,
    };
    let shape =
        ExpertShape::from_matrices(&m(2560, 640), &m(2560, 640), &m(640, 2560)).unwrap();
    assert_eq!(
        shape,
        ExpertShape {
            hidden: 2560,
            ff: 640
        }
    );
    let bad: [(MultiplyGeometry, MultiplyGeometry, MultiplyGeometry); 5] = [
        (m(2560, 640), m(2560, 641), m(640, 2560)),
        (m(2560, 640), m(2560, 640), m(641, 2560)),
        (m(2560, 640), m(2560, 640), m(640, 2561)),
        (
            m(2560, 640),
            m(2560, 640),
            MultiplyGeometry {
                tokens: 2,
                ..m(640, 2560)
            },
        ),
        (m(0, 640), m(0, 640), m(640, 0)),
    ];
    for (g, u, d) in bad {
        assert!(ExpertShape::from_matrices(&g, &u, &d).is_err());
    }
}

#[test]
fn status_word_is_fail_closed() {
    assert!(check_status(0).is_ok());
    for bits in [1, 2, 4, 3, 7] {
        assert_eq!(check_status(bits), Err(KarDecodeError::DeviceStatus(bits)));
    }
}

#[test]
fn sealed_ptx_matches_its_pin_and_every_admission_deviation_fails() {
    use crate::sealed_ptx::test_support::{
        assert_nvcc_13_2_86, assert_real_sm120_ptx, one_byte_corrupted, one_byte_longer, one_byte_shorter, with_embedded_nul,
        without_terminator,
    };
    let ptx = KAR_DECODE_LEVELS_PTX;
    // Sealed with nvcc 13.2.86 on 2026-10-15; structure and pin only (no numerical claim, GPU load is
    // verified separately by the host smokes).
    assert_real_sm120_ptx(
        "kar_decode_levels",
        ptx,
        [ENTRY_DECODE, ENTRY_MULTIPLY, ENTRY_SWIGLU].map(|e| e.to_str().unwrap()),
    );
    assert_nvcc_13_2_86("kar_decode_levels", ptx);
    assert_ne!(KAR_DECODE_LEVELS_PIN.source_sha256, [0; 32]);
    assert_ne!(KAR_DECODE_LEVELS_PIN.ptx_sha256, [0; 32]);
    assert_eq!(
        KAR_DECODE_LEVELS_PIN.ptx_sha256,
        qwen_ffi::sha256(&ptx[..ptx.len() - 1])
    );
    assert_eq!(
        KAR_DECODE_LEVELS_PIN.source_sha256,
        qwen_ffi::sha256(include_str!("../kar_decode_levels.cu").as_bytes())
    );
    assert_eq!(admit_ptx(ptx, &KAR_DECODE_LEVELS_PIN), Ok(()));
    // The guard still refuses every deviation, on synthetic copies of the real PTX.
    let pin = &KAR_DECODE_LEVELS_PIN;
    for copy in [
        one_byte_corrupted(ptx),
        one_byte_shorter(ptx),
        one_byte_longer(ptx),
        with_embedded_nul(ptx),
        without_terminator(ptx),
    ] {
        assert_eq!(admit_ptx(copy, pin), Err(KarDecodeError::Unpinned));
    }
    let mut wrong_digest = *pin;
    wrong_digest.ptx_sha256[0] ^= 1;
    assert_eq!(admit_ptx(ptx, &wrong_digest), Err(KarDecodeError::Unpinned));
    // A computed digest alone is not qualification: a zero source pin or a
    // zero PTX pin still refuses, and a wrong digest refuses.
    let digest = qwen_ffi::sha256(&ptx[..ptx.len() - 1]);
    for pin in [
        PtxPin {
            source_sha256: [0; 32],
            ptx_sha256: digest,
        },
        PtxPin {
            source_sha256: [1; 32],
            ptx_sha256: [0; 32],
        },
        PtxPin {
            source_sha256: [1; 32],
            ptx_sha256: [2; 32],
        },
    ] {
        assert_eq!(admit_ptx(ptx, &pin), Err(KarDecodeError::Unpinned));
    }
    // Only a complete matching pin (a test-local one) admits these bytes.
    let matching = PtxPin {
        source_sha256: [1; 32],
        ptx_sha256: digest,
    };
    assert_eq!(admit_ptx(ptx, &matching), Ok(()));
    // Malformed bytes (embedded NUL, no terminator, non-ASCII) never admit.
    static EMBEDDED_NUL: [u8; 4] = [b'a', 0, b'b', 0];
    static NO_TERMINATOR: [u8; 3] = *b"abc";
    static NON_ASCII: [u8; 3] = [b'a', 0xc3, 0];
    for bytes in [&EMBEDDED_NUL[..], &NO_TERMINATOR[..], &NON_ASCII[..]] {
        let pin = PtxPin {
            source_sha256: [1; 32],
            ptx_sha256: qwen_ffi::sha256(&bytes[..bytes.len() - 1]),
        };
        assert!(admit_ptx(bytes, &pin).is_err());
    }
}

#[test]
fn rust_constants_match_the_cuda_source() {
    let source = include_str!("../kar_decode_levels.cu");
    for (name, value) in [
        ("kMinLevel", MIN_LEVEL.to_string()),
        ("kMaxLevel", MAX_LEVEL.to_string()),
        ("kBlockThreads", BLOCK_THREADS.to_string()),
        ("kMaxCount", format!("{}u", MAX_RANGE_ELEMENTS)),
        ("kMaxTokens", MAX_TOKENS.to_string()),
        ("kMaxColumns", format!("{}u", MAX_COLUMNS)),
        ("kMaxSwiglu", format!("{}u", MAX_SWIGLU_VALUES)),
        ("kBookRegionBytes", BOOK_REGION_BYTES.to_string()),
        ("kStatusBadArgument", STATUS_BAD_ARGUMENT.to_string()),
        ("kStatusNonfiniteInput", STATUS_NONFINITE_INPUT.to_string()),
        (
            "kStatusNonfiniteOutput",
            STATUS_NONFINITE_OUTPUT.to_string(),
        ),
    ] {
        let needle = format!("{name} = {value};");
        assert!(source.contains(&needle), "missing `{needle}`");
    }
    for entry in [ENTRY_DECODE, ENTRY_MULTIPLY, ENTRY_SWIGLU] {
        let needle = format!("__launch_bounds__(256) void {}(", entry.to_str().unwrap());
        assert!(source.contains(&needle), "missing entry {needle}");
    }
    // Scalar-argument arity of the decode kernel: 3 pointers + 12 scalars.
    let at = source.find("void leleka_kar_decode_levels_f32(").unwrap();
    let signature = &source[at..at + source[at..].find(") {").unwrap()];
    assert_eq!(signature.matches("uint32_t ").count(), 12);
    assert_eq!(signature.matches("__restrict__").count(), 3);
}
