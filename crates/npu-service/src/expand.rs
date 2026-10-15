//! Expanding ggml weight blocks into the layout of the NPU graph: int8 values `[rows][groups][32]` and one
//! half-precision scale per group of 32, `[rows][groups]`, both written as raw bytes (the scale little-endian).
//!
//! Q8_0 blocks already are that (a half scale and 32 int8), so they are copied. MXFP4 blocks hold 32 four-bit
//! E2M1 codes and an E8M0 exponent; the doubled value table (0, 1, 2, 3, 4, 6, 8, 12 and their negatives, all
//! integers) times `2^(e - 128)` is exact in int8 and half precision for every exponent that matters.

pub const GROUP: usize = 32;
pub const Q8_0_BYTES: usize = 34;
pub const MXFP4_BYTES: usize = 17;

/// Doubled E2M1 magnitudes by 3-bit code.
const MAGNITUDE: [i8; 8] = [0, 1, 2, 3, 4, 6, 8, 12];

/// Half-precision bits of `2^(e - 128)` (the MXFP4 scale times one half, matching the doubled table).
pub fn mxfp4_scale_bits(e: u8) -> u16 {
    let power = i32::from(e) - 128;
    match power {
        ..=-25 => 0,
        -24..=-15 => 1u16 << (power + 24), // subnormal: 2^power = 2^-24 * 2^(power + 24)
        -14..=15 => ((power + 15) as u16) << 10,
        _ => 0x7BFF, // beyond the half range; MXFP4 weights never get here
    }
}

fn expand_q8_0_block(block: &[u8; Q8_0_BYTES], q: &mut [u8], s: &mut [u8]) {
    s.copy_from_slice(&block[..2]);
    q.copy_from_slice(&block[2..]);
}

fn expand_mxfp4_block(block: &[u8; MXFP4_BYTES], q: &mut [u8], s: &mut [u8]) {
    s.copy_from_slice(&mxfp4_scale_bits(block[0]).to_le_bytes());
    for (j, byte) in block[1..].iter().enumerate() {
        for (position, code) in [(j, byte & 15), (j + 16, byte >> 4)] {
            let magnitude = MAGNITUDE[usize::from(code & 7)];
            q[position] = (if code & 8 != 0 { -magnitude } else { magnitude }) as u8;
        }
    }
}

/// Which block format the bytes are in.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Format {
    Q8_0,
    Mxfp4,
}

impl Format {
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => Q8_0_BYTES,
            Self::Mxfp4 => MXFP4_BYTES,
        }
    }
}

/// Expand `blocks` (a whole number of blocks) into `q` (32 bytes per block) and `s` (2 bytes per block).
pub fn expand(format: Format, blocks: &[u8], q: &mut [u8], s: &mut [u8]) {
    let n = blocks.len() / format.block_bytes();
    assert!(
        q.len() >= n * GROUP && s.len() >= n * 2,
        "output too small for {n} blocks"
    );
    let outputs = q
        .as_chunks_mut::<GROUP>()
        .0
        .iter_mut()
        .zip(s.as_chunks_mut::<2>().0.iter_mut());
    match format {
        Format::Q8_0 => {
            for (block, (q, s)) in blocks.as_chunks::<Q8_0_BYTES>().0.iter().zip(outputs) {
                expand_q8_0_block(block, q, s);
            }
        }
        Format::Mxfp4 => {
            for (block, (q, s)) in blocks.as_chunks::<MXFP4_BYTES>().0.iter().zip(outputs) {
                expand_mxfp4_block(block, q, s);
            }
        }
    }
}

/// As [`expand`], splitting the blocks over threads once there are enough of them.
pub fn expand_parallel(format: Format, blocks: &[u8], q: &mut [u8], s: &mut [u8]) {
    let n = blocks.len() / format.block_bytes();
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    if n < 1 << 14 || threads == 1 {
        return expand(format, blocks, q, s);
    }
    let share = n.div_ceil(threads);
    std::thread::scope(|scope| {
        for ((b, q), s) in blocks
            .chunks(share * format.block_bytes())
            .zip(q.chunks_mut(share * GROUP))
            .zip(s.chunks_mut(share * 2))
        {
            scope.spawn(move || expand(format, b, q, s));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn half_to_f64(bits: u16) -> f64 {
        let exp = i32::from((bits >> 10) & 31);
        let man = f64::from(bits & 1023);
        if exp == 0 {
            man * 2f64.powi(-24)
        } else {
            (1.0 + man / 1024.0) * 2f64.powi(exp - 15)
        }
    }

    #[test]
    fn scale_bits_are_exact_powers_of_two_across_the_half_range() {
        for e in 104u8..=143 {
            let want = 2f64.powi(i32::from(e) - 128);
            assert_eq!(half_to_f64(mxfp4_scale_bits(e)), want, "e = {e}");
        }
        assert_eq!(mxfp4_scale_bits(0), 0);
        assert_eq!(mxfp4_scale_bits(103), 0);
        assert_eq!(mxfp4_scale_bits(255), 0x7BFF);
    }

    #[test]
    fn mxfp4_blocks_expand_with_low_nibbles_first_and_signs() {
        let mut block = [0u8; MXFP4_BYTES];
        block[0] = 127; // 2^-1
        for (j, b) in block[1..].iter_mut().enumerate() {
            // element j: code j; element j + 16: code 15 - j
            *b = (j as u8 & 15) | ((15 - j as u8) << 4);
        }
        let (mut q, mut s) = ([0u8; GROUP], [0u8; 2]);
        expand(Format::Mxfp4, &block, &mut q, &mut s);
        assert_eq!(half_to_f64(u16::from_le_bytes(s)), 0.5);
        let value = |code: u8| {
            let m = MAGNITUDE[usize::from(code & 7)];
            if code & 8 != 0 { -m } else { m }
        };
        for j in 0..16 {
            assert_eq!(q[j] as i8, value(j as u8), "low {j}");
            assert_eq!(q[j + 16] as i8, value(15 - j as u8), "high {j}");
        }
        assert_eq!(q[7] as i8, 12);
        assert_eq!(q[15] as i8, -12, "code 15 is -(code 7)");
    }

    #[test]
    fn q8_0_blocks_are_copied() {
        let mut block = [0u8; Q8_0_BYTES];
        block[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        for (i, b) in block[2..].iter_mut().enumerate() {
            *b = (i as i8 - 16) as u8;
        }
        let (mut q, mut s) = ([0u8; GROUP], [0u8; 2]);
        expand(Format::Q8_0, &block, &mut q, &mut s);
        assert_eq!(u16::from_le_bytes(s), 0x3C00);
        assert_eq!(q[0] as i8, -16);
        assert_eq!(q[31] as i8, 15);
    }

    #[test]
    fn the_parallel_expansion_equals_the_serial_one() {
        let mut seed = 99u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8
        };
        for (format, n) in [(Format::Mxfp4, 40_001usize), (Format::Q8_0, 20_000)] {
            let bytes: Vec<u8> = (0..n * format.block_bytes()).map(|_| next()).collect();
            let (mut q1, mut s1) = (vec![0u8; n * GROUP], vec![0u8; n * 2]);
            let (mut q2, mut s2) = (vec![0u8; n * GROUP], vec![0u8; n * 2]);
            expand(format, &bytes, &mut q1, &mut s1);
            expand_parallel(format, &bytes, &mut q2, &mut s2);
            assert!(q1 == q2 && s1 == s2, "{format:?}");
        }
    }
}
