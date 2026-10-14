//! Root-only GPU smoke for the KAR level-decode program. Compiled only on
//! Linux x86_64 with `cuda-driver`; ignored by default because it needs the
//! compiled PTX, a frozen pin and an RTX-class device. It compares device
//! output with a CPU decode of the same synthetic window for levels 2..=5,
//! including unaligned starts, partial last groups and the multiply kernel.
//!
//! Run (after TODO-ROOT: build PTX + freeze KAR_DECODE_LEVELS_PIN):
//!   cargo test -p leleka-cuda-driver --features cuda-driver -- --ignored kar_levels
use super::Driver;
use super::kar_decode_levels::*;
use super::kar_decode_levels_gpu::KarDecodeLevels;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn finite_f16(&mut self) -> u16 {
        loop {
            let bits = (self.next() >> 20) as u16;
            if bits & 0x7c00 != 0x7c00 {
                return bits;
            }
        }
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    f32::from_bits(match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            let shift = mantissa.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | (((mantissa << shift) & 0x3ff) << 13)
        }
        31 => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 112) << 23) | (mantissa << 13),
    })
}

/// Absolute per-element ground truth: a code in `0..2^level` for every element
/// of a virtual tensor, per-group scales, and the level book.
struct Truth {
    codes: Vec<u32>,
    scales: Vec<u16>,
    book: Vec<u16>,
    group: u32,
}
fn truth(rng: &mut Rng, level: u32, group: u32, elements: usize) -> Truth {
    let groups = elements.div_ceil(group as usize);
    Truth {
        codes: (0..elements)
            .map(|_| (rng.next() % (1 << level)) as u32)
            .collect(),
        scales: (0..groups).map(|_| rng.finite_f16()).collect(),
        book: (0..1 << level).map(|_| rng.finite_f16()).collect(),
        group,
    }
}
impl Truth {
    fn expected(&self, start: usize, count: usize) -> Vec<f32> {
        (start..start + count)
            .map(|p| {
                f16_to_f32(self.book[self.codes[p] as usize])
                    * f16_to_f32(self.scales[p / self.group as usize])
            })
            .collect()
    }
    /// Pack exactly the window the geometry describes, MSB plane first.
    fn packet(&self, level: u32, g: &DecodeGeometry, start: usize) -> Vec<u8> {
        let mut packet = vec![0xA5u8; g.packet_len()]; // garbage in every gap
        for (i, bits) in self.book.iter().enumerate() {
            packet[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
        }
        let first_group = start / self.group as usize;
        for group in 0..g.window_groups as usize {
            let at = g.scales_offset as usize + 2 * group;
            packet[at..at + 2].copy_from_slice(&self.scales[first_group + group].to_le_bytes());
        }
        let first_word = start / 32;
        for plane in 0..level {
            for word in 0..g.window_words as usize {
                let mut value = 0u32;
                for bit in 0..32 {
                    let p = (first_word + word) * 32 + bit;
                    // Elements outside the tensor stay zero bits.
                    let code = self.codes.get(p).copied().unwrap_or(0);
                    value |= ((code >> (level - 1 - plane)) & 1) << bit;
                }
                let at = g.planes_offset as usize
                    + (plane as usize * g.plane_stride_words as usize + word) * 4;
                packet[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        packet
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "Root schedules the first KAR level-decode GPU gate after nvcc build and pin freeze"]
fn kar_levels_device_decode_matches_cpu_for_levels_2_to_5() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(256 * 1024 * 1024).unwrap();
    let program = KarDecodeLevels::open(&ctx).unwrap_or_else(|error| {
        panic!("KarDecodeLevels::open failed ({error}); TODO-ROOT: build PTX and freeze the pin")
    });
    let mut rng = Rng(0x6a70_5eed_0001);
    let mut windows = 0usize;
    for level in MIN_LEVEL..=MAX_LEVEL {
        for (group, elements, start, count) in [
            (32u32, 1000usize, 0usize, 1000usize),
            (32, 1000, 37, 301),
            (96, 777, 95, 600),   // crosses scale groups, last group partial
            (64, 5000, 31, 4969), // multi-block, unaligned start
            (256, 513, 512, 1),   // single trailing element
            (1024, 3000, 1000, 2000),
        ] {
            let t = truth(&mut rng, level, group, elements);
            let g = DecodeGeometry::for_window(level, group, start as u64, count as u64).unwrap();
            let packet = t.packet(level, &g, start);
            let got = program.decode_to_host(&g, &packet).unwrap();
            assert_eq!(
                bits(&got),
                bits(&t.expected(start, count)),
                "L{level} g{group} {start}+{count}"
            );
            windows += 1;
        }
    }
    println!("KAR_LEVELS decode windows={windows} levels=2..=5 exact_bits=true");

    // Multiply: decode + F32 row reduction, one drain, compared with the
    // literal CPU reduction order (lane stride 256, then 128..1 tree).
    let (columns, rows, tokens) = (300u32, 6u32, 2u32);
    let level = 3;
    let t = truth(&mut rng, level, 32, (columns * rows) as usize);
    let g = DecodeGeometry::for_window(level, 32, 0, u64::from(columns * rows)).unwrap();
    let packet = t.packet(level, &g, 0);
    let m = MultiplyGeometry {
        columns,
        rows,
        tokens,
    };
    let input: Vec<f32> = (0..columns * tokens)
        .map(|i| ((i % 23) as f32 - 11.0) / 8.0)
        .collect();
    let got = program
        .decode_multiply_to_host(&g, &m, &packet, &input)
        .unwrap();
    let weights = t.expected(0, (columns * rows) as usize);
    let mut want = vec![0f32; (rows * tokens) as usize];
    for token in 0..tokens as usize {
        for row in 0..rows as usize {
            let mut partial = [0f32; 256];
            for (lane, slot) in partial.iter_mut().enumerate() {
                let mut sum = 0f32;
                let mut c = lane;
                while c < columns as usize {
                    sum +=
                        weights[row * columns as usize + c] * input[token * columns as usize + c];
                    c += 256;
                }
                *slot = sum;
            }
            let mut stride = 128;
            while stride > 0 {
                for lane in 0..stride {
                    partial[lane] += partial[lane + stride];
                }
                stride >>= 1;
            }
            want[token * rows as usize + row] = partial[0];
        }
    }
    assert_eq!(bits(&got), bits(&want));
    println!("KAR_LEVELS multiply exact_bits=true");

    // Poisoned inputs fail closed with the matching device status, no values.
    let level = 2;
    let mut t = truth(&mut rng, level, 32, 64);
    t.scales[1] = 0x7c00; // Inf scale used by elements 32..64
    let g = DecodeGeometry::for_window(level, 32, 0, 64).unwrap();
    let packet = t.packet(level, &g, 0);
    assert_eq!(
        program.decode_to_host(&g, &packet),
        Err(KarDecodeError::DeviceStatus(STATUS_NONFINITE_INPUT))
    );
    // A corrupt window (words too few) is refused on the host before launch.
    let mut bad = g;
    bad.window_words -= 1;
    assert!(matches!(
        program.decode_to_host(&bad, &packet),
        Err(KarDecodeError::Invalid(_))
    ));
    // The context is still healthy after the fail-closed paths.
    let ok = truth(&mut rng, level, 32, 64);
    let packet = ok.packet(level, &g, 0);
    assert_eq!(
        bits(&program.decode_to_host(&g, &packet).unwrap()),
        bits(&ok.expected(0, 64))
    );
    assert_eq!(ctx.allocated_bytes(), 0, "scratch is released");
    program.close().unwrap();
    ctx.close().unwrap();
    println!("KAR_LEVELS fail_closed_paths=3 cleanup=0");
}
