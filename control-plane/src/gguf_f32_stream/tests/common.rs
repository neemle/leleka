//! Builders and assertions shared by the stream tests of every quant family.

use super::super::*;
use std::io::Cursor;

/// Half-precision bit patterns that exercise subnormals, signs and the largest finite value.
pub(super) const EDGE_HALVES: [u16; 8] = [
    0x0000, 0x8000, 0x0001, 0x83ff, 0x0400, 0x3555, 0xbc00, 0x7bff,
];

/// Bytes in front of the tensor in the test file.
pub(super) const PREFIX: usize = 11;

/// A file of `per_chunk + 17` blocks of one kind, behind a prefix and in front of a tail.
pub(super) struct Stream {
    pub kind: u32,
    pub elements: u64,
    pub bytes: usize,
    pub per_chunk: usize,
    pub blocks: usize,
    pub source: Vec<u8>,
}

impl Stream {
    /// `fill(kind, block number, block bytes)` builds one block.
    pub fn new(kind: u32, fill: &impl Fn(u32, usize, usize) -> Vec<u8>) -> Self {
        let (elements, bytes) = gguf::block_geometry(kind).unwrap();
        let bytes = bytes as usize;
        let per_chunk = SOURCE_CHUNK_BYTES / bytes;
        let blocks = per_chunk + 17;
        let mut source = vec![0xa5; PREFIX];
        for number in 0..blocks {
            source.extend_from_slice(&fill(kind, number, bytes));
        }
        source.extend_from_slice(&[0x5a; 19]);
        Self {
            kind,
            elements,
            bytes,
            per_chunk,
            blocks,
            source,
        }
    }

    pub fn requested(&self) -> usize {
        self.blocks * self.bytes
    }

    fn derived_bytes(&self, blocks: usize) -> usize {
        blocks * self.elements as usize * 4
    }
}

/// The reference decoder's little-endian F32 bytes of `raw`.
fn oracle_bytes(kind: u32, raw: &[u8], elements: usize) -> Vec<u8> {
    let oracle = oracle_floats(kind, raw, elements);
    oracle
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// What the full-stream callback has seen so far: the bytes consumed and the size of each chunk.
#[derive(Default)]
struct Seen {
    consumed: usize,
    chunks: Vec<(usize, usize)>,
}

impl Seen {
    /// One chunk is bounded, equals the file bytes at its offset and decodes like the C oracle.
    fn check_chunk(&mut self, stream: &Stream, raw: &[u8], derived: &[u8]) {
        let Stream {
            kind,
            elements,
            bytes,
            per_chunk,
            source,
            ..
        } = stream;
        assert!(raw.len() <= SOURCE_CHUNK_BYTES);
        assert_eq!(
            raw,
            &source[PREFIX + self.consumed..PREFIX + self.consumed + raw.len()]
        );
        let expected = oracle_bytes(*kind, raw, raw.len() / bytes * *elements as usize);
        assert_eq!(derived, expected, "kind {kind}");
        assert!(derived.len() <= stream.derived_bytes(*per_chunk));
        self.chunks.push((raw.len(), derived.len()));
        self.consumed += raw.len();
    }

    /// The two chunks have the expected sizes and together cover the requested bytes.
    fn check_totals(&self, stream: &Stream) {
        let full = (
            stream.per_chunk * stream.bytes,
            stream.derived_bytes(stream.per_chunk),
        );
        let tail = (17 * stream.bytes, stream.derived_bytes(17));
        assert_eq!(self.chunks, [full, tail]);
        assert_eq!(self.consumed, stream.requested());
    }
}

/// Every chunk is bounded, equals the file bytes at its offset and decodes like the C oracle; the receipt and the
/// reader position are exact.
pub(super) fn check_full_stream(stream: &Stream) {
    let mut cursor = Cursor::new(&stream.source);
    let mut seen = Seen::default();
    let requested = stream.requested() as u64;
    let kind = stream.kind;
    let receipt = visit(
        &mut cursor,
        PREFIX as u64,
        kind,
        requested,
        |raw, derived| {
            seen.check_chunk(stream, raw, derived);
            Ok(())
        },
    )
    .unwrap();
    seen.check_totals(stream);
    assert_eq!(receipt, stream.blocks as u64 * stream.elements * 4);
    assert_eq!(cursor.position(), (PREFIX + stream.requested()) as u64);
}

/// Sizes that are empty or not block-aligned are refused before the reader moves or the callback runs.
fn check_malformed_lengths(stream: &Stream) {
    for malformed in [0, 1, stream.bytes - 1, stream.bytes + 1] {
        let mut cursor = Cursor::new(&stream.source);
        cursor.set_position(7);
        let mut calls = 0;
        let result = visit(
            &mut cursor,
            PREFIX as u64,
            stream.kind,
            malformed as u64,
            |_, _| {
                calls += 1;
                Ok(())
            },
        );
        assert!(result.is_err());
        assert_eq!(calls, 0);
        assert_eq!(cursor.position(), 7);
    }
}

/// A source one byte short of the next block is refused; a chunk is delivered only when it was complete.
fn check_truncated_sources(stream: &Stream) {
    let Stream {
        bytes, per_chunk, ..
    } = *stream;
    for delivered in [0, 1] {
        let available = delivered * per_chunk * bytes + bytes - 1;
        let required = delivered * per_chunk * bytes + bytes;
        let mut calls = 0;
        let result = visit(
            &mut Cursor::new(&stream.source[..PREFIX + available]),
            PREFIX as u64,
            stream.kind,
            required as u64,
            |raw, derived| {
                calls += 1;
                assert_eq!(raw.len(), per_chunk * bytes);
                assert_eq!(derived.len(), stream.derived_bytes(per_chunk));
                Ok(())
            },
        );
        assert!(result.is_err());
        assert_eq!(calls, delivered);
    }
}

/// A callback error stops the stream at once with its own text and without reading further chunks.
fn check_callback_aborts(stream: &Stream) {
    for fail_on in [1, 2] {
        let mut cursor = Cursor::new(&stream.source);
        let mut calls = 0;
        let error = visit(
            &mut cursor,
            PREFIX as u64,
            stream.kind,
            stream.requested() as u64,
            |_, _| {
                calls += 1;
                if calls == fail_on {
                    Err("owned callback abort".into())
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err();
        assert_eq!(error, "owned callback abort");
        assert_eq!(calls, fail_on);
        let read = if fail_on == 1 {
            stream.per_chunk * stream.bytes
        } else {
            stream.requested()
        };
        assert_eq!(cursor.position(), (PREFIX + read) as u64);
    }
}

/// The bounded-chunk contract of the C-parity streams: chunks, offsets, receipts and the failure semantics.
pub(super) fn check_bounded_c_stream_contract(
    kinds: [u32; 2],
    fill: impl Fn(u32, usize, usize) -> Vec<u8>,
) {
    for kind in kinds {
        let stream = Stream::new(kind, &fill);
        check_full_stream(&stream);
        check_malformed_lengths(&stream);
        check_truncated_sources(&stream);
        check_callback_aborts(&stream);
    }
}

/// One block streamed on its own decodes bit for bit like the C oracle (NaNs only need to stay NaN).
pub(super) fn check_block_matches_oracle(kind: u32, block: &[u8]) {
    let (elements, bytes) = gguf::block_geometry(kind).unwrap();
    let oracle = oracle_floats(kind, block, elements as usize);
    let mut calls = 0;
    let receipt = visit(&mut Cursor::new(block), 0, kind, bytes, |raw, derived| {
        assert_eq!(raw, block);
        assert_eq!(derived.len(), elements as usize * 4);
        for (actual, reference) in derived.as_chunks::<4>().0.iter().zip(&oracle) {
            let actual = f32::from_le_bytes(*actual);
            if reference.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), reference.to_bits());
            }
        }
        calls += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(receipt, elements * 4);
}

fn oracle_floats(kind: u32, block: &[u8], elements: usize) -> Vec<f32> {
    let mut oracle = vec![0.0; elements];
    ggml_bridge::decode_into(kind, block, &mut oracle).unwrap();
    oracle
}
