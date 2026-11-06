//! Tests of tests by topic (moved out of the test file by STRA-338): buffered_cursor_preserves_offsets_parsing_and_refusals_with_bounded_reads.

#[allow(unused_imports)]
use super::*;


#[test]
fn buffered_cursor_preserves_offsets_parsing_and_refusals_with_bounded_reads() {
    struct Counted {
        bytes: std::io::Cursor<Vec<u8>>,
        reads: usize,
        seeks: usize,
        requests: Vec<usize>,
    }
    impl Read for Counted {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            self.reads += 1;
            self.requests.push(out.len());
            self.bytes.read(out)
        }
    }
    impl Seek for Counted {
        fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
            self.seeks += 1;
            self.bytes.seek(from)
        }
    }
    let mut bytes = Vec::new();
    for _ in 0..512 {
        bytes.extend(0x10203040u32.to_le_bytes());
    }
    const SMALL_CAPACITY: usize = 64 * 1024;
    bytes.resize(SMALL_CAPACITY - 4, 0);
    string(&mut bytes, "edge-é"); // Eight-byte length crosses the buffer edge.
    bytes.extend(0xa1b2c3d4u32.to_le_bytes());
    let skipped = SMALL_CAPACITY * 2 + 17;
    bytes.resize(bytes.len() + skipped, 0);
    bytes.extend(0x5678u16.to_le_bytes());
    let length = bytes.len() as u64;
    let counted = Counted {
        bytes: std::io::Cursor::new(bytes),
        reads: 0,
        seeks: 0,
        requests: Vec::new(),
    };
    let mut cursor = Cursor::with_test_capacity(counted, length, SMALL_CAPACITY);
    for _ in 0..512 {
        assert_eq!(cursor.u32().unwrap(), 0x10203040);
    }
    assert_eq!(cursor.position().unwrap(), 2048);
    assert_eq!(cursor.file.get_ref().reads, 1);
    assert_eq!(cursor.file.get_ref().seeks, 0);
    assert_eq!(cursor.file.get_ref().bytes.position(), 65536);
    cursor.skip(7).unwrap(); // Consume already read bytes, without a seek.
    cursor.skip((65532 - 2055) as u64).unwrap();
    assert_eq!(cursor.file.get_ref().seeks, 0);
    assert_eq!(cursor.string().unwrap(), "edge-é");
    assert_eq!(cursor.u32().unwrap(), 0xa1b2c3d4);
    assert_eq!(cursor.position().unwrap(), 65551);
    assert_eq!(cursor.file.get_ref().reads, 2);
    cursor.skip(skipped as u64).unwrap(); // One absolute seek outside cache.
    assert_eq!(cursor.file.get_ref().seeks, 1);
    assert_eq!(cursor.u16().unwrap(), 0x5678);
    assert_eq!(cursor.position().unwrap(), length);
    assert_eq!(cursor.file.get_ref().reads, 3);
    assert!(cursor.file.get_ref().requests.iter().all(|n| *n == 65536));
    assert_eq!(
        cursor.skip(1).unwrap_err().to_string(),
        "truncated GGUF header"
    );
    assert_eq!(
        cursor.u8().unwrap_err().to_string(),
        "truncated GGUF header"
    );
    assert_eq!(
        cursor.skip(u64::MAX).unwrap_err().to_string(),
        "GGUF offset overflow"
    );

    let mut production = Cursor::new(
        Counted {
            bytes: std::io::Cursor::new(vec![0x78, 0x56, 0x34, 0x12]),
            reads: 0,
            seeks: 0,
            requests: Vec::new(),
        },
        4,
    );
    assert_eq!(production.file.capacity(), 16 * 1024 * 1024);
    assert_eq!(production.u32().unwrap(), 0x12345678);
    assert_eq!(production.position().unwrap(), 4);
    assert_eq!(production.file.get_ref().requests, [16 * 1024 * 1024]);
    assert_eq!(production.file.get_ref().seeks, 0);

    let mut short = Cursor::new(std::io::Cursor::new(vec![0u8; 3]), 4);
    assert_eq!(
        short
            .u32()
            .unwrap_err()
            .downcast_ref::<std::io::Error>()
            .unwrap()
            .kind(),
        std::io::ErrorKind::UnexpectedEof
    );
    let mut oversized = Cursor::new(std::io::Cursor::new(1_048_577u64.to_le_bytes()), 8);
    assert_eq!(
        oversized.string().unwrap_err().to_string(),
        "GGUF header string is too large"
    );
    let mut bad = Cursor::new(std::io::Cursor::new(9u32.to_le_bytes()), 4);
    assert_eq!(
        bad.skip_value(9).unwrap_err().to_string(),
        "truncated GGUF header"
    );
    let mut bad = Cursor::new(std::io::Cursor::new(Vec::new()), 0);
    assert_eq!(
        bad.skip_value(99).unwrap_err().to_string(),
        "unknown GGUF metadata type 99"
    );

    // Actual parser entrypoints: literal metadata, a skipped long string,
    // logical header alignment, and a subsequent read of the original FD.
    let mut fixture = OwnedFixture::new();
    let mut data = b"GGUF".to_vec();
    data.extend(3u32.to_le_bytes());
    data.extend(1u64.to_le_bytes());
    data.extend(3u64.to_le_bytes());
    string(&mut data, "general.architecture");
    data.extend(8u32.to_le_bytes());
    string(&mut data, "qwen4exp");
    string(&mut data, "ignored");
    data.extend(8u32.to_le_bytes());
    string(&mut data, &"z".repeat(SMALL_CAPACITY + 11));
    string(&mut data, "qwen4exp.block_count");
    data.extend(4u32.to_le_bytes());
    data.extend(48u32.to_le_bytes());
    string(&mut data, "weight");
    data.extend(1u32.to_le_bytes());
    data.extend(4u64.to_le_bytes());
    data.extend(0u32.to_le_bytes());
    data.extend(0u64.to_le_bytes());
    let header_end = data.len();
    let data_start = header_end.div_ceil(32) * 32;
    data.resize(data_start, 0);
    data.extend([0x11u8, 0x22, 0x33, 0x44].repeat(4));
    fixture.bytes = data;
    std::fs::write(&fixture.path, &fixture.bytes).unwrap();
    let mut verified = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
    assert_eq!(verified.index().summary.data_start, data_start as u64);
    assert_eq!(
        verified.index().summary.architecture.as_deref(),
        Some("qwen4exp")
    );
    assert_eq!(verified.index().tensors[0].name, "weight");
    assert_eq!(verified.index().tensors[0].bytes, 16);
    let snapshot = verified.profile_snapshot().unwrap();
    assert_eq!(snapshot.architecture.as_deref(), Some("qwen4exp"));
    assert!(matches!(
        snapshot.values.get("qwen4exp.block_count"),
        Some(MetadataValue::Unsigned(48))
    ));
    let mut payload = Vec::new();
    verified
        .stream_tensor(0, 0, 16, |chunk| {
            payload.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    assert_eq!(payload, [0x11u8, 0x22, 0x33, 0x44].repeat(4));
    assert_eq!(
        verified.artifact_sha256(),
        <[u8; 32]>::from(Sha256::digest(&fixture.bytes))
    );

    let mut duplicate = b"GGUF".to_vec();
    duplicate.extend(3u32.to_le_bytes());
    duplicate.extend(0u64.to_le_bytes());
    duplicate.extend(2u64.to_le_bytes());
    for _ in 0..2 {
        string(&mut duplicate, "general.architecture");
        duplicate.extend(8u32.to_le_bytes());
        string(&mut duplicate, "qwen4exp");
    }
    std::fs::write(&fixture.path, &duplicate).unwrap();
    let mut file = File::open(&fixture.path).unwrap();
    for result in [
        read_index_file(&mut file, duplicate.len() as u64, false).map(|_| ()),
        read_metadata_snapshot(&mut file, duplicate.len() as u64, None, false).map(|_| ()),
    ] {
        assert_eq!(
            result.unwrap_err().to_string(),
            "duplicate GGUF metadata key: general.architecture"
        );
    }

    // The production span bound is exercised independently of header strings
    // (whose existing one-MiB limit remains intact).
    let span = (0..STREAM_BUFFER_BYTES + 19)
        .map(|at| (at % 251) as u8)
        .collect::<Vec<_>>();
    std::fs::write(&fixture.path, &span).unwrap();
    let mut file = File::open(&fixture.path).unwrap();
    let mut seen = 0;
    let mut chunks = Vec::new();
    stream_file_span(&mut file, 7, (span.len() - 7) as u64, |chunk| {
        assert_eq!(chunk, &span[7 + seen..7 + seen + chunk.len()]);
        seen += chunk.len();
        chunks.push(chunk.len());
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, span.len() - 7);
    assert_eq!(chunks, [16 * 1024 * 1024, 12]);
    let mut small = Vec::new();
    stream_file_span(&mut file, 13, 17, |chunk| {
        assert_eq!(chunk.len(), 17); // Small spans do not allocate/read 16MiB.
        small.extend_from_slice(chunk);
        Ok(())
    })
    .unwrap();
    assert_eq!(small, (13u8..30).collect::<Vec<_>>());
    stream_file_span(&mut file, 0, 0, |_| panic!("empty span callback")).unwrap();
    assert_eq!(
        stream_file_span(&mut file, 0, span.len() as u64 + 1, |_| Ok(()))
            .unwrap_err()
            .downcast_ref::<std::io::Error>()
            .unwrap()
            .kind(),
        std::io::ErrorKind::UnexpectedEof
    );
    assert_eq!(
        stream_file_span(&mut file, 0, 17, |_| {
            Err(std::io::Error::other("consumer sentinel"))
        })
        .unwrap_err()
        .to_string(),
        "consumer sentinel"
    );
}
