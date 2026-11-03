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

#[test]
#[ignore = "Root schedules the first KAR level-decode GPU gate after nvcc build and pin freeze"]
fn kar_levels_expert_mlp_matches_cpu_within_tolerance() {
    use super::kar_decode_levels_gpu::KarMatrix;
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(256 * 1024 * 1024).unwrap();
    let program = KarDecodeLevels::open(&ctx).unwrap_or_else(|error| {
        panic!("KarDecodeLevels::open failed ({error}); TODO-ROOT: build PTX and freeze the pin")
    });
    let mut rng = Rng(0x6a70_e49e_0002);
    let (hidden, ff) = (256u32, 96u32);
    // Mixed levels per matrix, as a class policy may choose.
    let (l_gate, l_up, l_down) = (3u32, 4u32, 2u32);
    let mut cpu_weights = Vec::new();
    let mut packets = Vec::new();
    let mut geometries = Vec::new();
    for (level, count) in [
        (l_gate, hidden * ff),
        (l_up, hidden * ff),
        (l_down, hidden * ff),
    ] {
        let t = truth(&mut rng, level, 32, count as usize);
        let g = DecodeGeometry::for_window(level, 32, 0, u64::from(count)).unwrap();
        packets.push(t.packet(level, &g, 0));
        cpu_weights.push(t.expected(0, count as usize));
        geometries.push(g);
    }
    let input: Vec<f32> = (0..hidden)
        .map(|i| ((i % 13) as f32 - 6.0) / 16.0)
        .collect();
    let shapes = [
        MultiplyGeometry {
            columns: hidden,
            rows: ff,
            tokens: 1,
        },
        MultiplyGeometry {
            columns: hidden,
            rows: ff,
            tokens: 1,
        },
        MultiplyGeometry {
            columns: ff,
            rows: hidden,
            tokens: 1,
        },
    ];
    let matrix = |i: usize| KarMatrix {
        geometry: geometries[i],
        shape: shapes[i],
        packet: &packets[i],
    };
    let got = program
        .expert_mlp_to_host(&matrix(0), &matrix(1), &matrix(2), &input)
        .unwrap();
    // f64 reference of silu(gate x) * (up x), then down; tolerance is relative
    // to the L1 mass of each output (binary32 sums plus device expf), a sanity
    // bound and not a bit claim.
    let matvec = |w: &[f32], x: &[f64], cols: usize| -> Vec<f64> {
        w.chunks(cols)
            .map(|row| row.iter().zip(x).map(|(a, b)| f64::from(*a) * b).sum())
            .collect()
    };
    let x: Vec<f64> = input.iter().map(|v| f64::from(*v)).collect();
    let g = matvec(&cpu_weights[0], &x, hidden as usize);
    let u = matvec(&cpu_weights[1], &x, hidden as usize);
    let act: Vec<f64> = g
        .iter()
        .zip(&u)
        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    let want = matvec(&cpu_weights[2], &act, ff as usize);
    for (row, (a, b)) in got.iter().zip(&want).enumerate() {
        let mass: f64 = cpu_weights[2][row * ff as usize..(row + 1) * ff as usize]
            .iter()
            .zip(&act)
            .map(|(w, v)| (f64::from(*w) * v).abs())
            .sum();
        assert!(
            (f64::from(*a) - b).abs() <= mass * 1e-4 + 1e-6,
            "row {row}: {a} vs {b}"
        );
    }
    assert_eq!(ctx.allocated_bytes(), 0, "scratch is released");
    println!("KAR_LEVELS expert_mlp rows={hidden} ff={ff} levels=3/4/2 tolerance=1e-4_L1");
    program.close().unwrap();
    ctx.close().unwrap();
}

/// Cost probe (docs/design/memory-single-copy-and-elastic-state.md, candidate B): the time of one routed-expert MLP of the real
/// shape (hidden 2560, ff 640, three matrices of 1,638,400 elements) through the existing KAR level-decode program: decode to F32
/// scratch, multiply, SwiGLU, down, copy the result to the host. It includes the host-to-device copy of the packets of each call
/// and one synchronisation, so it is an upper bound of the on-device cost and a lower bound of what the Original serve path
/// would need (no 1 token window of the verify batch, no expert cache). Synthetic bit patterns: decode cost does not depend on
/// the values. Prints one line per level: `KAR_PROBE level=L us_per_expert=.. packet_bytes=.. f32_scratch_bytes=..`.
#[test]
#[ignore = "GPU timing probe, run by hand on the 5090 under the GPU lock"]
fn kar_levels_expert_cost_probe() {
    use super::kar_decode_levels_gpu::KarMatrix;
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(512 * 1024 * 1024).unwrap();
    let program = KarDecodeLevels::open(&ctx).unwrap();
    let mut rng = Rng(0x6a70_c057_0003);
    let (hidden, ff) = (2560u32, 640u32);
    let input: Vec<f32> = (0..hidden).map(|i| ((i % 13) as f32 - 6.0) / 16.0).collect();
    for level in [2u32, 3] {
        let count = hidden * ff;
        let mut packets = Vec::new();
        let mut geometries = Vec::new();
        for _ in 0..3 {
            let t = truth(&mut rng, level, 32, count as usize);
            let g = DecodeGeometry::for_window(level, 32, 0, u64::from(count)).unwrap();
            packets.push(t.packet(level, &g, 0));
            geometries.push(g);
        }
        let shapes = [
            MultiplyGeometry { columns: hidden, rows: ff, tokens: 1 },
            MultiplyGeometry { columns: hidden, rows: ff, tokens: 1 },
            MultiplyGeometry { columns: ff, rows: hidden, tokens: 1 },
        ];
        let matrix = |i: usize| KarMatrix { geometry: geometries[i], shape: shapes[i], packet: &packets[i] };
        for _ in 0..10 {
            program.expert_mlp_to_host(&matrix(0), &matrix(1), &matrix(2), &input).unwrap();
        }
        let n = 300u32;
        let began = std::time::Instant::now();
        for _ in 0..n {
            program.expert_mlp_to_host(&matrix(0), &matrix(1), &matrix(2), &input).unwrap();
        }
        let us = began.elapsed().as_secs_f64() * 1e6 / f64::from(n);
        let packet_bytes: usize = packets.iter().map(Vec::len).sum();
        println!(
            "KAR_PROBE level={level} us_per_expert={us:.1} packet_bytes={packet_bytes} f32_scratch_bytes={}",
            3 * 4 * u64::from(count)
        );
    }
    program.close().unwrap();
    ctx.close().unwrap();
}
