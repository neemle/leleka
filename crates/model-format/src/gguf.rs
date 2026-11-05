//! Bounded GGUF v3 header inspection; tensor payloads are never loaded into memory.

use std::{
    collections::{BTreeMap, HashSet},
    error::Error,
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::Path,
};

use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Debug)]
pub struct Summary {
    pub tensors: u64,
    pub metadata: u64,
    pub architecture: Option<String>,
    pub split_no: Option<u64>,
    pub split_count: Option<u64>,
    pub split_tensors_count: Option<u64>,
    pub data_start: u64,
    pub file_size: u64,
    pub types: BTreeMap<u32, u64>,
}

#[derive(Debug)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: dimension zero varies fastest.
    pub dimensions: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug)]
pub struct TensorIndex {
    pub summary: Summary,
    pub tensors: Vec<TensorInfo>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TokenizerMetadata {
    pub model: String,
    pub pre: String,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
    pub token_types: Option<Vec<u32>>,
    pub special_ids: BTreeMap<String, u32>,
    pub chat_template: String,
}

/// Bounded, owned values for the model metadata keys consumed by model-format
/// admission. Unknown keys continue to be skipped by the GGUF reader.
#[derive(Clone, Debug, PartialEq)]
pub enum MetadataValue {
    Unsigned(u64),
    Signed(i64),
    Boolean(bool),
    Float(f64),
    Text(String),
    BooleanArray(Vec<bool>),
    UnsignedArray(Vec<u64>),
    SignedArray(Vec<i64>),
    FloatArray(Vec<f64>),
    TextArray(Vec<String>),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MetadataSnapshot {
    pub architecture: Option<String>,
    pub split_no: Option<u64>,
    pub split_count: Option<u64>,
    pub split_tensors_count: Option<u64>,
    pub values: BTreeMap<String, MetadataValue>,
    pub tokenizer: Option<TokenizerMetadata>,
}

/// An owned GGUF file whose complete bytes matched the declared digest at open.
///
/// The private file and index stay paired across pathname replacements. This is
/// not an immutable snapshot: callers must prevent in-place writes for the whole
/// verification, indexing and reading lifetime. Size checks cannot prove that.
#[derive(Debug)]
pub struct VerifiedGgufFile {
    file: File,
    index: TensorIndex,
    artifact_sha256: [u8; 32],
    resident_source_id: Option<u64>,
}

const STREAM_BUFFER_BYTES: usize = 16 * 1024 * 1024;

#[cfg(test)]
thread_local! {
    static STREAM_BUFFER_TEST_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}
const FLASH_NEXT_PROFILE_KEYS: &[&str] = &[
    "qwen4exp.block_count",
    "qwen4exp.embedding_length",
    "qwen4exp.attention.head_count",
    "qwen4exp.attention.head_count_kv",
    "qwen4exp.expert_count",
    "qwen4exp.expert_used_count",
];
const QWEN4EXP_BINDING_KEYS: &[&str] = &[
    "qwen4exp.context_length",
    "qwen4exp.block_count",
    "qwen4exp.embedding_length",
    "qwen4exp.embedding_length_per_layer_input",
    "qwen4exp.attention.compress_ratios",
    "qwen4exp.full_attention_interval",
    "qwen4exp.expert_count",
    "qwen4exp.expert_used_count",
    "qwen4exp.expert_feed_forward_length",
    "qwen4exp.expert_shared_feed_forward_length",
    "qwen4exp.attention.head_count",
    "qwen4exp.attention.head_count_kv",
    "qwen4exp.attention.key_length",
    "qwen4exp.attention.value_length",
    "qwen4exp.attention.layer_norm_rms_epsilon",
    "qwen4exp.hyper_connection.count",
    "qwen4exp.hyper_connection.low_rank",
    "qwen4exp.rope.dimension_count",
    "qwen4exp.rope.dimension_sections",
    "qwen4exp.rope.freq_base",
    "qwen4exp.attention.indexer.head_count",
    "qwen4exp.attention.indexer.key_length",
    "qwen4exp.attention.indexer.top_k",
    "qwen4exp.ssm.conv_kernel",
    "qwen4exp.ssm.state_size",
    "qwen4exp.ssm.group_count",
    "qwen4exp.ssm.time_step_rank",
    "qwen4exp.ssm.inner_size",
    "qwen4exp.ple.layers",
    "qwen4exp.ple.ngram_size",
    "qwen4exp.ple.heads_per_ngram",
    "qwen4exp.ple.conv_kernel",
    "qwen4exp.ple.eos_token_id",
    "qwen4exp.ple.image_token_id",
    "qwen4exp.ple.head_offsets",
    "qwen4exp.ple.head_vocab_sizes",
    "qwen4exp.ple.layer_multipliers",
];

struct Cursor<R> {
    file: BufReader<R>,
    size: u64,
    position: u64,
}

#[cfg(test)]
mod tests {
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

    fn string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }

    #[test]
    fn admits_flash_metadata_and_rejects_incompatible_profiles() {
        let path = std::env::temp_dir().join(format!("strata-gguf-profile-{}", std::process::id()));
        let fields = [
            ("qwen4exp.block_count", 48u32),
            ("qwen4exp.embedding_length", 2560),
            ("qwen4exp.attention.head_count", 24),
            ("qwen4exp.attention.head_count_kv", 2),
            ("qwen4exp.expert_count", 512),
            ("qwen4exp.expert_used_count", 10),
        ];
        let write = |entries: Vec<(&str, u32, Vec<u8>)>| {
            let mut data = b"GGUF".to_vec();
            data.extend(3u32.to_le_bytes());
            data.extend(0u64.to_le_bytes());
            data.extend((entries.len() as u64 + 1).to_le_bytes());
            string(&mut data, "general.architecture");
            data.extend(8u32.to_le_bytes());
            string(&mut data, "qwen4exp");
            for (key, kind, bytes) in entries {
                string(&mut data, key);
                data.extend(kind.to_le_bytes());
                data.extend(bytes);
            }
            data.resize(data.len().div_ceil(32) * 32, 0);
            std::fs::write(&path, data).unwrap();
        };
        let good = || {
            fields
                .iter()
                .map(|(k, v)| (*k, 4, v.to_le_bytes().to_vec()))
                .collect::<Vec<_>>()
        };
        write(good());
        check_flash_next_profile(&path).unwrap();
        for index in 0..fields.len() {
            let mut entries = good();
            entries.remove(index);
            write(entries);
            assert!(
                check_flash_next_profile(&path)
                    .unwrap_err()
                    .to_string()
                    .contains(fields[index].0)
            );
            let mut entries = good();
            entries[index].2 = 0u32.to_le_bytes().to_vec();
            write(entries);
            assert!(check_flash_next_profile(&path).is_err());
        }
        for index in 0..4 {
            let mut entries = good();
            entries[index].2 = (fields[index].1 + 1).to_le_bytes().to_vec();
            write(entries);
            assert!(
                check_flash_next_profile(&path)
                    .unwrap_err()
                    .to_string()
                    .contains("expected")
            );
        }
        for (kind, bytes) in [
            (7, vec![1]),
            (6, 48f32.to_le_bytes().to_vec()),
            (5, (-1i32).to_le_bytes().to_vec()),
            (10, (1u64 << 32).to_le_bytes().to_vec()),
        ] {
            let mut entries = good();
            entries[0] = (fields[0].0, kind, bytes);
            write(entries);
            assert!(
                check_flash_next_profile(&path)
                    .unwrap_err()
                    .to_string()
                    .contains(fields[0].0)
            );
        }
        let mut entries = good();
        entries[4].2 = 256u32.to_le_bytes().to_vec();
        write(entries);
        check_flash_next_profile(&path).unwrap();
        let mut entries = good();
        entries[5].2 = 513u32.to_le_bytes().to_vec();
        write(entries);
        assert!(
            check_flash_next_profile(&path)
                .unwrap_err()
                .to_string()
                .contains("exceeds")
        );
        for kind in [0, 1, 2, 3, 4, 5, 10, 11] {
            let mut entries = good();
            let bytes = 48u64.to_le_bytes();
            let n = match kind {
                0 | 1 => 1,
                2 | 3 => 2,
                4 | 5 => 4,
                _ => 8,
            };
            entries[0] = (fields[0].0, kind, bytes[..n].to_vec());
            write(entries);
            check_flash_next_profile(&path).unwrap();
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn inspects_header_and_rejects_truncated_payload() {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        string(&mut gguf, "general.architecture");
        gguf.extend_from_slice(&8u32.to_le_bytes());
        string(&mut gguf, "qwen4exp");
        string(&mut gguf, "test.weight");
        gguf.extend_from_slice(&1u32.to_le_bytes());
        gguf.extend_from_slice(&4u64.to_le_bytes());
        gguf.extend_from_slice(&0u32.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        gguf.resize(128, 0);
        gguf.extend_from_slice(&[0; 16]);
        let path = std::env::temp_dir().join(format!("strata-gguf-test-{}", std::process::id()));
        std::fs::write(&path, &gguf).unwrap();
        let summary = inspect(&path).unwrap();
        assert_eq!(summary.tensors, 1);
        assert_eq!(summary.architecture.as_deref(), Some("qwen4exp"));
        assert_eq!(summary.types.get(&0), Some(&1));
        std::fs::write(&path, &gguf[..80]).unwrap();
        assert!(inspect(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn indexes_exact_mixed_tensor_spans_and_rejects_bad_layouts() {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&2u64.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        string(&mut gguf, "norm");
        gguf.extend_from_slice(&1u32.to_le_bytes());
        gguf.extend_from_slice(&4u64.to_le_bytes());
        gguf.extend_from_slice(&0u32.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        string(&mut gguf, "expert");
        gguf.extend_from_slice(&1u32.to_le_bytes());
        let shape_at = gguf.len();
        gguf.extend_from_slice(&256u64.to_le_bytes());
        let kind_at = gguf.len();
        gguf.extend_from_slice(&21u32.to_le_bytes());
        let offset_at = gguf.len();
        gguf.extend_from_slice(&32u64.to_le_bytes());
        let data_start = gguf.len().div_ceil(32) * 32;
        gguf.resize(data_start, 0);
        gguf.extend_from_slice(&[0u8; 16]);
        gguf.extend_from_slice(&[0u8; 16]);
        gguf.extend_from_slice(&[0u8; 110]);
        let path = std::env::temp_dir().join(format!("strata-gguf-index-{}", std::process::id()));
        std::fs::write(&path, &gguf).unwrap();
        let index = tensor_index(&path).unwrap();
        assert_eq!(index.summary.data_start, data_start as u64);
        assert_eq!(index.tensors[0].bytes, 16);
        assert_eq!(index.tensors[1].offset, 32);
        assert_eq!(index.tensors[1].bytes, 110);
        let expected: [u8; 32] = Sha256::digest([0u8; 110]).into();
        assert_eq!(tensor_sha256(&path, &index, 1).unwrap(), expected);

        gguf[offset_at..offset_at + 8].copy_from_slice(&0u64.to_le_bytes());
        std::fs::write(&path, &gguf).unwrap();
        assert!(tensor_index(&path).is_err());
        gguf[offset_at..offset_at + 8].copy_from_slice(&32u64.to_le_bytes());
        gguf[shape_at..shape_at + 8].copy_from_slice(&255u64.to_le_bytes());
        std::fs::write(&path, &gguf).unwrap();
        assert!(tensor_index(&path).is_err());
        gguf[shape_at..shape_at + 8].copy_from_slice(&256u64.to_le_bytes());
        gguf[kind_at..kind_at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&path, &gguf).unwrap();
        assert!(tensor_index(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }

    struct OwnedFixture {
        directory: std::path::PathBuf,
        path: std::path::PathBuf,
        bytes: Vec<u8>,
        small: Vec<u8>,
        large: Vec<u8>,
        kind_at: usize,
        offset_at: usize,
    }

    impl OwnedFixture {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let directory = std::env::temp_dir().join(format!(
                "leleka-owned-gguf-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&directory).unwrap();
            let path = directory.join("fixture.gguf");
            let small = (0..16).collect::<Vec<u8>>();
            let large = (0..STREAM_BUFFER_BYTES * 3 + 11)
                .map(|at| (at % 251) as u8)
                .collect::<Vec<_>>();
            let mut bytes = b"GGUF".to_vec();
            bytes.extend(3u32.to_le_bytes());
            bytes.extend(2u64.to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
            string(&mut bytes, "fixture.small");
            bytes.extend(1u32.to_le_bytes());
            bytes.extend(4u64.to_le_bytes());
            bytes.extend(0u32.to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
            string(&mut bytes, "fixture.large");
            bytes.extend(1u32.to_le_bytes());
            bytes.extend((large.len() as u64).to_le_bytes());
            let kind_at = bytes.len();
            bytes.extend(24u32.to_le_bytes());
            let offset_at = bytes.len();
            bytes.extend(32u64.to_le_bytes());
            bytes.resize(bytes.len().div_ceil(32) * 32, 0);
            bytes.extend(&small);
            bytes.extend([0u8; 16]);
            bytes.extend(&large);
            std::fs::write(&path, &bytes).unwrap();
            Self {
                directory,
                path,
                bytes,
                small,
                large,
                kind_at,
                offset_at,
            }
        }

        fn digest(&self) -> String {
            let hex = Sha256::digest(&self.bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            format!("sha256:{hex}")
        }
    }

    impl Drop for OwnedFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.directory);
        }
    }

    #[test]
    fn owned_handle_verifies_artifact_and_streams_exact_tensor_bytes_with_bounded_chunks() {
        let fixture = OwnedFixture::new();
        let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
        assert_eq!(
            source.artifact_sha256(),
            <[u8; 32]>::from(Sha256::digest(&fixture.bytes))
        );
        assert_eq!(source.index().tensors.len(), 2);
        assert_eq!(source.index().tensors[1].bytes, fixture.large.len() as u64);
        for (number, expected) in [(0, &fixture.small), (1, &fixture.large)] {
            assert_eq!(
                source.tensor_sha256(number).unwrap(),
                <[u8; 32]>::from(Sha256::digest(expected))
            );
        }
        let mut seen = 0;
        let mut callbacks = 0;
        source
            .stream_tensor(1, 0, fixture.large.len() as u64, |chunk| {
                assert!(!chunk.is_empty() && chunk.len() <= STREAM_BUFFER_BYTES);
                assert_eq!(chunk, &fixture.large[seen..seen + chunk.len()]);
                seen += chunk.len();
                callbacks += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, fixture.large.len());
        assert_eq!(callbacks, 4);
        let mut partial = Vec::new();
        source
            .stream_tensor(1, 7, 13, |chunk| {
                partial.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(partial, fixture.large[7..20]);
    }

    #[test]
    fn owned_handle_rejects_bad_digest_nonregular_sources_and_tampering() {
        let fixture = OwnedFixture::new();
        for digest in [
            "",
            "abc",
            "sha256:abc",
            &format!("sha256:{}", "g".repeat(64)),
            &format!("SHA256:{}", "a".repeat(64)),
        ] {
            assert!(
                VerifiedGgufFile::open(&fixture.path, digest)
                    .unwrap_err()
                    .to_string()
                    .contains("invalid GGUF artifact digest")
            );
        }
        assert!(
            VerifiedGgufFile::open(&fixture.directory, &fixture.digest())
                .unwrap_err()
                .to_string()
                .contains("regular file")
        );
        let mut tampered = fixture.bytes.clone();
        *tampered.last_mut().unwrap() ^= 1;
        std::fs::write(&fixture.path, tampered).unwrap();
        assert!(
            VerifiedGgufFile::open(&fixture.path, &fixture.digest())
                .unwrap_err()
                .to_string()
                .contains("SHA256 mismatch")
        );
    }

    #[test]
    fn owned_handle_rejects_truncated_unsupported_and_bad_geometry_even_with_matching_digest() {
        let mut fixture = OwnedFixture::new();
        let original = fixture.bytes.clone();
        for fault in 0..4 {
            fixture.bytes = original.clone();
            match fault {
                0 => {
                    fixture.bytes.pop();
                }
                1 => fixture.bytes[fixture.kind_at..fixture.kind_at + 4]
                    .copy_from_slice(&u32::MAX.to_le_bytes()),
                2 => fixture.bytes[fixture.offset_at..fixture.offset_at + 8]
                    .copy_from_slice(&0u64.to_le_bytes()),
                3 => fixture.bytes[4..8].copy_from_slice(&2u32.to_le_bytes()),
                _ => unreachable!(),
            }
            std::fs::write(&fixture.path, &fixture.bytes).unwrap();
            assert!(
                VerifiedGgufFile::open(&fixture.path, &fixture.digest()).is_err(),
                "fault {fault}"
            );
        }
    }

    #[test]
    fn empty_owned_tensor_validation_preserves_cursor_bounds_and_size_checks() {
        let fixture = OwnedFixture::new();
        let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
        source.file.seek(SeekFrom::Start(3)).unwrap();
        source
            .stream_tensor(0, 16, 0, |_| panic!("empty span invoked consumer"))
            .unwrap();
        assert_eq!(source.file.stream_position().unwrap(), 3);
        for (number, offset) in [(2, 0), (0, 17), (0, u64::MAX)] {
            assert!(
                source
                    .stream_tensor(number, offset, 0, |_| {
                        panic!("invalid empty span invoked consumer")
                    })
                    .is_err()
            );
            assert_eq!(source.file.stream_position().unwrap(), 3);
        }
        std::fs::OpenOptions::new()
            .write(true)
            .open(&fixture.path)
            .unwrap()
            .set_len(fixture.bytes.len() as u64 - 1)
            .unwrap();
        assert!(
            source
                .stream_tensor(0, 16, 0, |_| {
                    panic!("changed-size empty span invoked consumer")
                })
                .unwrap_err()
                .to_string()
                .contains("size changed")
        );
        assert_eq!(source.file.stream_position().unwrap(), 3);
    }

    #[test]
    fn owned_tensor_bounds_are_checked_before_any_callback_and_stream_can_recover() {
        let fixture = OwnedFixture::new();
        let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
        for (number, offset, bytes) in [
            (2, 0, 1),
            (0, 0, 17),
            (0, 17, 0),
            (0, u64::MAX, 1),
            (0, 1, u64::MAX),
        ] {
            let mut called = false;
            assert!(
                source
                    .stream_tensor(number, offset, bytes, |_| {
                        called = true;
                        Ok(())
                    })
                    .is_err()
            );
            assert!(!called);
        }
        source
            .stream_tensor(0, 16, 0, |_| panic!("empty range invoked consumer"))
            .unwrap();
        assert!(
            source
                .stream_tensor(1, 0, 10, |_| Err(std::io::Error::other(
                    "synthetic consumer failure"
                )))
                .unwrap_err()
                .to_string()
                .contains("synthetic consumer failure")
        );
        assert_eq!(
            source.tensor_sha256(0).unwrap(),
            <[u8; 32]>::from(Sha256::digest(&fixture.small))
        );
    }

    #[cfg(unix)]
    #[test]
    fn pathname_replacement_keeps_original_verified_file_and_index() {
        let fixture = OwnedFixture::new();
        let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
        std::fs::rename(&fixture.path, fixture.directory.join("original.gguf")).unwrap();
        std::fs::write(&fixture.path, b"replacement is not a GGUF file").unwrap();
        assert!(tensor_index(&fixture.path).is_err());
        assert_eq!(
            source.tensor_sha256(1).unwrap(),
            <[u8; 32]>::from(Sha256::digest(&fixture.large))
        );
        let mut small = Vec::new();
        source
            .stream_tensor(0, 0, 16, |chunk| {
                small.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(small, fixture.small);
        assert_eq!(
            source.artifact_sha256(),
            <[u8; 32]>::from(Sha256::digest(&fixture.bytes))
        );
    }

    #[test]
    fn opened_file_size_changes_are_refused_and_same_size_mutation_is_not_immutability() {
        let fixture = OwnedFixture::new();
        let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
        let mut mutated = fixture.bytes.clone();
        *mutated.last_mut().unwrap() ^= 1;
        std::fs::write(&fixture.path, &mutated).unwrap();
        // Explicit counterexample: retaining the descriptor does not freeze bytes.
        assert_ne!(
            source.tensor_sha256(1).unwrap(),
            <[u8; 32]>::from(Sha256::digest(&fixture.large))
        );
        assert_eq!(
            source.artifact_sha256(),
            <[u8; 32]>::from(Sha256::digest(&fixture.bytes))
        );
        std::fs::OpenOptions::new()
            .write(true)
            .open(&fixture.path)
            .unwrap()
            .set_len(0)
            .unwrap();
        let mut called = false;
        assert!(
            source
                .stream_tensor(0, 0, 16, |_| {
                    called = true;
                    Ok(())
                })
                .is_err()
        );
        assert!(!called);
    }
    #[test]
    fn original_first_source_fence_retains_opened_fd_cursor_and_refuses_length_changes() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_FENCE: AtomicU64 = AtomicU64::new(0);
        let directory = std::env::temp_dir().join(format!(
            "leleka-source-fence-{}-{}",
            std::process::id(),
            NEXT_FENCE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&directory).unwrap();
        struct Remove(std::path::PathBuf);
        impl Drop for Remove {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Remove(directory.clone());
        let path = directory.join("source.gguf");
        // Real bounded verified source, not a synthetic model/Binding/row.
        let expected: Vec<u8> = [0x80000000u32, 0, 0x3f800000, 0xbf800000]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        string(&mut bytes, "public.source");
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(4u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        bytes.extend(&expected);
        assert!(bytes.len() <= 128);
        std::fs::write(&path, &bytes).unwrap();
        let digest = format!(
            "sha256:{}",
            Sha256::digest(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
        // ORIGINAL empty descriptor + actual stream FIRST, before new scope.
        source
            .stream_tensor(0, 0, 0, |_| panic!("emptyspan callback"))
            .unwrap();
        let mut original = Vec::new();
        source
            .stream_tensor(0, 0, 16, |chunk| {
                original.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(original, expected);
        let cursor = source.file.stream_position().unwrap();
        {
            let mut fence = source.begin_source_fence(0).unwrap();
            fence.validate_tensor(0).unwrap();
            assert!(fence.validate_tensor(usize::MAX).is_err());
            let mut called = false;
            assert!(
                fence
                    .stream_tensor(0, 16, 1, |_| {
                        called = true;
                        Ok(())
                    })
                    .is_err()
            );
            assert!(!called);
            fence.finish().unwrap();
        }
        assert_eq!(source.file.stream_position().unwrap(), cursor);
        let mut actual = Vec::new();
        {
            let mut fence = source.begin_source_fence(0).unwrap();
            fence
                .stream_tensor(0, 0, 16, |chunk| {
                    actual.extend_from_slice(chunk);
                    Ok(())
                })
                .unwrap();
            fence.finish().unwrap();
        }
        assert_eq!(actual, original);
        let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        writer.set_len(bytes.len() as u64 - 1).unwrap();
        // Original first refusal, then initial scoped refusal, same opened FD.
        assert!(source.stream_tensor(0, 0, 0, |_| Ok(())).is_err());
        assert!(source.begin_source_fence(0).is_err());
        drop(writer);
        drop(source);
        std::fs::write(&path, &bytes).unwrap();
        let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
        let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        let mut pending = Vec::new();
        let mut fence = source.begin_source_fence(0).unwrap();
        fence
            .stream_tensor(0, 0, 16, |chunk| {
                pending.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        writer.set_len(bytes.len() as u64 - 1).unwrap();
        let accepted = fence.finish().map(|()| pending);
        assert!(accepted.is_err()); // no successful return of pending payload
        drop(writer);
        drop(source);
        std::fs::write(&path, &bytes).unwrap();
        let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
        let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        let mut fence = source.begin_source_fence(0).unwrap();
        let read = fence.stream_tensor(0, 0, 16, |_| {
            writer.set_len(bytes.len() as u64 - 1)?;
            Ok(())
        });
        assert!(read.is_err()); // unchanged cold stream AFTER-read check
        assert!(fence.finish().is_err());
        drop(writer);
        drop(source);
        std::fs::write(&path, &bytes).unwrap();
        let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
        let mut fence = source.begin_source_fence(0).unwrap();
        let error = fence
            .stream_tensor(0, 0, 16, |_| {
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "public source consumer refusal",
                ))
            })
            .unwrap_err();
        assert!(error.to_string().contains("public source consumer refusal"));
        fence.finish().unwrap();
        drop(source);
        let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
        std::fs::rename(&path, directory.join("retained.gguf")).unwrap();
        std::fs::write(&path, b"different path occupant").unwrap();
        // Path replacement is not an in-place change to our opened source.
        let mut original = Vec::new();
        source
            .stream_tensor(0, 0, 16, |chunk| {
                original.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        let mut actual = Vec::new();
        let mut fence = source.begin_source_fence(0).unwrap();
        fence
            .stream_tensor(0, 0, 16, |chunk| {
                actual.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        fence.finish().unwrap();
        assert_eq!(actual, original);
        assert_eq!(actual, expected);
        assert_eq!(
            source.artifact_sha256(),
            <[u8; 32]>::from(Sha256::digest(&bytes))
        );
        drop(source);
    }
}

/// Same opened source, scoped observation of its indexed length. This private
/// loan is not an immutable-file certificate; the original stable-content
/// lifetime contract still applies. Only the closed MoE adapter constructs it.
pub(crate) struct GgufSourceFence<'source> {
    source: &'source mut VerifiedGgufFile,
}

#[cfg(test)]
#[path = "gguf_owned_read_test.rs"]
mod owned_read_test;

#[path = "gguf_resident.rs"]
mod resident;
pub(crate) use resident::{ResidentLoadError, ResidentTensor};

#[path = "gguf_digest_capture.rs"]
mod digest_capture;
pub(crate) use digest_capture::open_expert_capture;

pub(crate) use digest_capture::open_incremental_expert_capture;

#[path = "gguf_expert_file_source.rs"]
mod expert_file_source;
pub use expert_file_source::ExpertFileOwner;

#[path = "gguf_native_head.rs"]
mod native_head_model;
pub use native_head_model::{NativeHeadGgufModel, NativeHeadTensor};

mod stream_buffer_bytes;
#[allow(unused_imports)]
pub use stream_buffer_bytes::*;
mod impl_verifiedgguffile;
#[allow(unused_imports)]
pub use impl_verifiedgguffile::*;
mod parse_artifact_digest;
#[allow(unused_imports)]
pub use parse_artifact_digest::*;
mod read_metadata_snapshot_with_architecture;
#[allow(unused_imports)]
pub use read_metadata_snapshot_with_architecture::*;
mod read_index_file;
#[allow(unused_imports)]
pub use read_index_file::*;
mod impl_cursor;
#[allow(unused_imports)]
pub use impl_cursor::*;
mod value_width;
#[allow(unused_imports)]
pub use value_width::*;
