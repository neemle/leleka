//! Lossless coding of a byte stream: a static order-0 range asymmetric numeral system with four interleaved states.
//!
//! Layout: u32 length, 256 u16 frequencies (they sum to `TOTAL`), four u32 final states, then the renormalization
//! bytes in the order the decoder reads them. All little-endian.

const PRECISION: u32 = 12;
const TOTAL: u32 = 1 << PRECISION;
/// A state stays in `LOWER .. LOWER << 8`.
const LOWER: u32 = 1 << 23;
const WAYS: usize = 4;
const TABLE_BYTES: usize = 512;
const HEADER_BYTES: usize = 4 + TABLE_BYTES + 4 * WAYS;

/// The frequency of every byte and the sum of the frequencies before it.
struct Table {
    frequency: [u32; 256],
    start: [u32; 256],
}

impl Table {
    fn new(frequency: [u32; 256]) -> Self {
        let mut start = [0u32; 256];
        for i in 1..256 {
            start[i] = start[i - 1] + frequency[i - 1];
        }
        Self { frequency, start }
    }
}

/// Frequencies proportional to the counts, at least 1 for a byte that occurs, summing to `TOTAL`.
fn frequencies(data: &[u8]) -> [u32; 256] {
    let mut counts = [0u64; 256];
    data.iter().for_each(|&byte| counts[usize::from(byte)] += 1);
    let length = data.len().max(1) as u64;
    let mut out: [u32; 256] = std::array::from_fn(|i| {
        if counts[i] == 0 { 0 } else { (counts[i] * u64::from(TOTAL) / length).max(1) as u32 }
    });
    if data.is_empty() {
        out[0] = TOTAL;
    }
    balance(&mut out);
    out
}

/// Moves the rounding remainder onto the largest frequencies, where it costs least.
fn balance(frequency: &mut [u32; 256]) {
    loop {
        let sum: u32 = frequency.iter().sum();
        let largest = (0..256).max_by_key(|&i| frequency[i]).unwrap_or(0);
        if sum <= TOTAL {
            frequency[largest] += TOTAL - sum;
            return;
        }
        frequency[largest] -= (sum - TOTAL).min(frequency[largest] - 1);
    }
}

pub fn compress(data: &[u8]) -> Vec<u8> {
    let table = Table::new(frequencies(data));
    let mut states = [LOWER; WAYS];
    let mut reversed = Vec::with_capacity(data.len());
    for (i, &byte) in data.iter().enumerate().rev() {
        states[i % WAYS] = put(&table, states[i % WAYS], byte, &mut reversed);
    }
    let mut out = Vec::with_capacity(HEADER_BYTES + reversed.len());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    table.frequency.iter().for_each(|&f| out.extend_from_slice(&(f as u16).to_le_bytes()));
    states.iter().for_each(|state| out.extend_from_slice(&state.to_le_bytes()));
    out.extend(reversed.iter().rev());
    out
}

fn put(table: &Table, mut state: u32, byte: u8, out: &mut Vec<u8>) -> u32 {
    let (frequency, start) = (table.frequency[usize::from(byte)], table.start[usize::from(byte)]);
    let limit = ((LOWER >> PRECISION) << 8) * frequency;
    while state >= limit {
        out.push(state as u8);
        state >>= 8;
    }
    ((state / frequency) << PRECISION) + state % frequency + start
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn read_table(packed: &[u8]) -> Result<Table, String> {
    let frequency: [u32; 256] =
        std::array::from_fn(|i| u32::from(u16::from_le_bytes([packed[4 + 2 * i], packed[5 + 2 * i]])));
    if frequency.iter().sum::<u32>() != TOTAL {
        return Err("rANS: the frequencies do not sum to the precision".into());
    }
    Ok(Table::new(frequency))
}

/// The byte that owns every slot of the table.
fn owners(table: &Table) -> Vec<u8> {
    (0..=255u8).flat_map(|b| std::iter::repeat_n(b, table.frequency[usize::from(b)] as usize)).collect()
}

pub fn decompress(packed: &[u8]) -> Result<Vec<u8>, String> {
    if packed.len() < HEADER_BYTES {
        return Err("rANS: shorter than its header".into());
    }
    let table = read_table(packed)?;
    let owner = owners(&table);
    let mut states: [u32; WAYS] = std::array::from_fn(|i| word(packed, 4 + TABLE_BYTES + 4 * i));
    let mut input = packed[HEADER_BYTES..].iter();
    let mut out = vec![0u8; word(packed, 0) as usize];
    for (i, byte) in out.iter_mut().enumerate() {
        let state = states[i % WAYS];
        let slot = state % TOTAL;
        *byte = owner[slot as usize];
        let symbol = usize::from(*byte);
        let mut next = table.frequency[symbol] * (state >> PRECISION) + slot - table.start[symbol];
        while next < LOWER {
            next = (next << 8) | u32::from(*input.next().ok_or("rANS: the stream ends early")?);
        }
        states[i % WAYS] = next;
    }
    if states != [LOWER; WAYS] || input.next().is_some() {
        return Err("rANS: the stream does not end where the coder began".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{compress, decompress};

    fn round_trip(data: &[u8]) -> usize {
        let packed = compress(data);
        assert_eq!(decompress(&packed).unwrap(), data);
        packed.len()
    }

    #[test]
    fn streams_come_back_byte_for_byte_and_skewed_ones_shrink() {
        round_trip(&[]);
        round_trip(&[5]);
        round_trip(&(0..=255).collect::<Vec<u8>>());
        let skewed: Vec<u8> = (0..100_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 30) as u8).collect();
        assert!(round_trip(&skewed) < skewed.len() / 3);
        let rare: Vec<u8> = (0..70_000u32).map(|i| if i % 300 == 0 { (i / 300) as u8 } else { 7 }).collect();
        round_trip(&rare);
    }

    #[test]
    fn a_truncated_stream_is_an_error() {
        let packed = compress(&[1, 2, 3, 4, 5, 6, 7, 8, 9].repeat(100));
        assert!(decompress(&packed[..packed.len() - 1]).is_err());
    }
}
