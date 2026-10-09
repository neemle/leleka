//! Independently constructed synthetic data from Speck143 v3, not product output.
use crate::gguf::{Summary, TensorIndex, TensorInfo, VerifiedGgufFile};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::OpenOptions,
    io::{Seek, SeekFrom, Write},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

pub const FORMATS: [(u32, u64, u64); 13] = [
    (0, 1, 4),
    (1, 1, 2),
    (8, 32, 34),
    (12, 256, 144),
    (13, 256, 176),
    (14, 256, 210),
    (18, 256, 98),
    (20, 32, 18),
    (21, 256, 110),
    (22, 256, 82),
    (23, 256, 136),
    (30, 1, 2),
    (42, 64, 18),
];

pub fn geometry(kind: u32) -> (u64, u64) {
    let &(_, elements, bytes) = FORMATS.iter().find(|x| x.0 == kind).unwrap();
    (elements, bytes)
}

pub fn byte_len(kind: u32, dims: &[u64]) -> u64 {
    let (elements, bytes) = geometry(kind);
    assert_eq!(dims[0] % elements, 0);
    (dims[0] / elements) * bytes * dims[1..].iter().product::<u64>()
}

/// Actual dimensions, synthetic packed kinds/ranges. No private inventory payload.
pub fn logical_indexes() -> [TensorIndex; 2] {
    let mut tensors = Vec::new();
    let mut next_kind = [8, 12, 13, 14, 18, 21, 23, 42].into_iter();
    let mut add = |name: String, dims: &[u64], required: Option<u32>| {
        let kind = required.unwrap_or_else(|| {
            if dims[0].is_multiple_of(256) {
                next_kind.next().unwrap_or(22)
            } else if dims[0].is_multiple_of(32) {
                20
            } else {
                1
            }
        });
        tensors.push(TensorInfo {
            name,
            dimensions: dims.to_vec(),
            kind,
            offset: 0,
            bytes: byte_len(kind, dims),
        });
    };
    for (name, dims) in [
        ("token_embd.weight", vec![2560, 248320]),
        ("output.weight", vec![2560, 248320]),
        ("output_hc_down.weight", vec![10240, 320]),
        ("output_hc_norm.weight", vec![10240]),
        ("output_hc_up.weight", vec![320, 10240]),
    ] {
        add(
            name.to_owned(),
            &dims,
            if dims.len() == 1 { Some(0) } else { None },
        );
    }
    for layer in 0..48 {
        for (name, dims, required) in [
            ("hc_attn_down.weight", vec![10240, 320], None),
            ("hc_ffn_down.weight", vec![10240, 320], None),
            ("hc_attn_up.weight", vec![320, 10240], None),
            ("hc_ffn_up.weight", vec![320, 10240], None),
            ("hc_attn_inject.weight", vec![10240, 4], None),
            ("hc_ffn_inject.weight", vec![10240, 4], None),
            ("hc_attn_norm.weight", vec![10240], Some(0)),
            ("hc_ffn_norm.weight", vec![10240], Some(0)),
            ("ffn_gate_inp.weight", vec![2560, 512], Some(30)),
            ("ffn_gate_inp_shexp.weight", vec![2560], Some(30)),
            ("ffn_gate_shexp.weight", vec![2560, 640], None),
            ("ffn_up_shexp.weight", vec![2560, 640], None),
            ("ffn_down_shexp.weight", vec![640, 2560], None),
            ("ffn_gate_exps.weight", vec![2560, 640, 512], None),
            ("ffn_up_exps.weight", vec![2560, 640, 512], None),
            ("ffn_down_exps.weight", vec![640, 2560, 512], None),
        ] {
            add(format!("blk.{layer}.{name}"), &dims, required);
        }
        if layer % 4 == 3 {
            for (name, dims, required) in [
                ("attn_q.weight", vec![2560, 12288], None),
                ("attn_k.weight", vec![2560, 512], None),
                ("attn_v.weight", vec![2560, 512], None),
                ("attn_output.weight", vec![6144, 2560], None),
                ("attn_q_norm.weight", vec![256], Some(0)),
                ("attn_k_norm.weight", vec![256], Some(0)),
                ("indexer.q_proj.weight", vec![2560, 512], None),
                ("indexer.k_proj.weight", vec![2560, 128], None),
                ("indexer.q_norm.weight", vec![128], Some(0)),
                ("indexer.k_norm.weight", vec![128], Some(0)),
            ] {
                add(format!("blk.{layer}.{name}"), &dims, required);
            }
        } else {
            for (name, dims, required) in [
                ("attn_qkv.weight", vec![2560, 10240], None),
                ("attn_gate.weight", vec![2560, 6144], None),
                ("ssm_out.weight", vec![6144, 2560], None),
                ("ssm_conv1d.weight", vec![4, 10240], Some(1)),
                ("ssm_alpha.weight", vec![2560, 48], None),
                ("ssm_beta.weight", vec![2560, 48], None),
                ("ssm_a", vec![48], Some(0)),
                ("ssm_dt.bias", vec![48], Some(0)),
                ("ssm_norm.weight", vec![128], Some(0)),
            ] {
                add(format!("blk.{layer}.{name}"), &dims, required);
            }
        }
        if layer == 1 {
            for (name, dims, kind) in [
                ("ple_conv1d.weight", vec![4, 10240], 1),
                ("ple_key.weight", vec![2560, 10240], 30),
                ("ple_norm_conv.weight", vec![10240], 0),
                ("ple_norm_key.weight", vec![10240], 0),
                ("ple_norm_query.weight", vec![10240], 0),
                ("ple_value.weight", vec![2560, 2560], 30),
            ] {
                add(format!("blk.{layer}.{name}"), &dims, Some(kind));
            }
        }
    }
    assert_eq!(tensors.len(), 1223);
    let mut offset = 0u64;
    for tensor in &mut tensors {
        offset = offset.div_ceil(32) * 32;
        tensor.offset = offset;
        offset += tensor.bytes;
    }
    assert!(offset + 4096 < 54_817_524_224);
    let table = TensorInfo {
        name: "per_layer_token_embd.weight".to_owned(),
        dimensions: vec![160, 320001536],
        kind: 20,
        offset: 0,
        bytes: 28_800_138_240,
    };
    [
        index(0, tensors, 4096, 54_817_524_224),
        index(1, vec![table], 192, 28_800_138_432),
    ]
}

pub fn index(shard: u64, tensors: Vec<TensorInfo>, data_start: u64, file_size: u64) -> TensorIndex {
    let mut types = BTreeMap::new();
    for tensor in &tensors {
        *types.entry(tensor.kind).or_insert(0) += 1;
    }
    TensorIndex {
        summary: Summary {
            tensors: tensors.len() as u64,
            metadata: 0,
            architecture: if shard == 0 {
                Some("qwen4exp".to_owned())
            } else {
                None
            },
            split_no: Some(shard),
            split_count: Some(2),
            split_tensors_count: Some(1224),
            data_start,
            file_size,
            types,
        },
        tensors,
    }
}

#[derive(Clone)]
pub enum Meta {
    U16(u16),
    I32(i32),
    U64(u64),
    F32(f32),
    Text(String),
    U64s(Vec<u64>),
    Texts(Vec<String>),
}

pub fn metadata() -> BTreeMap<String, Meta> {
    let mut map = BTreeMap::new();
    for (key, value) in [
        ("block_count", 48),
        ("context_length", 262144),
        ("embedding_length", 2560),
        ("embedding_length_per_layer_input", 160),
        ("full_attention_interval", 4),
        ("expert_count", 512),
        ("expert_used_count", 10),
        ("expert_feed_forward_length", 640),
        ("expert_shared_feed_forward_length", 640),
        ("attention.head_count", 24),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", 320),
        ("rope.dimension_count", 64),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2048),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 16),
        ("ssm.time_step_rank", 48),
        ("ssm.inner_size", 6144),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 8),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", 248044),
        ("ple.image_token_id", 248056),
    ] {
        map.insert(format!("qwen4exp.{key}"), Meta::U64(value));
    }
    map.insert(
        "general.architecture".to_owned(),
        Meta::Text("qwen4exp".to_owned()),
    );
    map.insert(
        "qwen4exp.attention.layer_norm_rms_epsilon".to_owned(),
        Meta::F32(0.000001),
    );
    map.insert("qwen4exp.rope.freq_base".to_owned(), Meta::F32(10_000_000.));
    for (key, values) in [
        ("attention.compress_ratios", [0, 0, 0, 4].repeat(12)),
        ("rope.dimension_sections", vec![11, 11, 10, 0]),
        ("ple.layers", vec![1]),
        (
            "ple.head_offsets",
            vec![
                0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114,
                300001275,
            ],
        ),
        (
            "ple.head_vocab_sizes",
            vec![
                20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
            ],
        ),
        (
            "ple.layer_multipliers",
            vec![23703573157769, 20109073645365, 8052911324071],
        ),
    ] {
        map.insert(format!("qwen4exp.{key}"), Meta::U64s(values));
    }
    map.insert(
        "tokenizer.ggml.model".to_owned(),
        Meta::Text("gpt2".to_owned()),
    );
    map.insert(
        "tokenizer.ggml.pre".to_owned(),
        Meta::Text("qwen35".to_owned()),
    );
    map.insert(
        "tokenizer.ggml.tokens".to_owned(),
        Meta::Texts((0..248320).map(|i| format!("synthetic_{i}")).collect()),
    );
    map.insert("tokenizer.ggml.merges".to_owned(), Meta::Texts(vec![]));
    map.insert(
        "tokenizer.chat_template".to_owned(),
        Meta::Text("synthetic template".to_owned()),
    );
    for (key, id) in [("bos", 248044), ("padding", 248044), ("eos", 248046)] {
        map.insert(format!("tokenizer.ggml.{key}_token_id"), Meta::U64(id));
    }
    map
}

pub struct TinyOwner {
    pub directory: PathBuf,
    pub path: PathBuf,
    pub tensors: Vec<TensorInfo>,
    pub payloads: Vec<Vec<u8>>,
    pub bytes: Vec<u8>,
    metadata_locations: BTreeMap<String, MetadataLocation>,
}
#[derive(Clone, Copy)]
struct MetadataLocation {
    key: usize,
    value: usize,
    kind: u32,
}
fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend((value.len() as u64).to_le_bytes());
    bytes.extend(value.as_bytes());
}
impl TinyOwner {
    pub fn new(
        shard: u64,
        rows: &[(String, u32, Vec<u64>)],
        mut metadata: BTreeMap<String, Meta>,
    ) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let fixture_root =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/stra157-sdet/fixtures");
        std::fs::create_dir_all(&fixture_root).unwrap();
        let directory = fixture_root.join(format!(
            "leleka-sdet143-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("synthetic.gguf");
        metadata.insert("split.no".to_owned(), Meta::U16(shard as u16));
        metadata.insert("split.count".to_owned(), Meta::U16(2));
        metadata.insert("split.tensors.count".to_owned(), Meta::I32(1224));
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend((rows.len() as u64).to_le_bytes());
        bytes.extend((metadata.len() as u64).to_le_bytes());
        let mut metadata_locations = BTreeMap::new();
        for (key, value) in metadata {
            let key_offset = bytes.len() + 8;
            string(&mut bytes, &key);
            let kind_offset = bytes.len();
            match value {
                Meta::U16(v) => {
                    bytes.extend(2u32.to_le_bytes());
                    bytes.extend(v.to_le_bytes());
                }
                Meta::I32(v) => {
                    bytes.extend(5u32.to_le_bytes());
                    bytes.extend(v.to_le_bytes());
                }
                Meta::U64(v) => {
                    bytes.extend(10u32.to_le_bytes());
                    bytes.extend(v.to_le_bytes());
                }
                Meta::F32(v) => {
                    bytes.extend(6u32.to_le_bytes());
                    bytes.extend(v.to_le_bytes());
                }
                Meta::Text(v) => {
                    bytes.extend(8u32.to_le_bytes());
                    string(&mut bytes, &v);
                }
                Meta::U64s(v) => {
                    bytes.extend(9u32.to_le_bytes());
                    bytes.extend(10u32.to_le_bytes());
                    bytes.extend((v.len() as u64).to_le_bytes());
                    for x in v {
                        bytes.extend(x.to_le_bytes());
                    }
                }
                Meta::Texts(v) => {
                    bytes.extend(9u32.to_le_bytes());
                    bytes.extend(8u32.to_le_bytes());
                    bytes.extend((v.len() as u64).to_le_bytes());
                    for x in v {
                        string(&mut bytes, &x);
                    }
                }
            }
            let kind = u32::from_le_bytes(bytes[kind_offset..kind_offset + 4].try_into().unwrap());
            metadata_locations.insert(
                key,
                MetadataLocation {
                    key: key_offset,
                    value: kind_offset + 4,
                    kind,
                },
            );
        }
        let mut tensors = Vec::new();
        let mut payloads = Vec::new();
        let mut offset = 0u64;
        for (number, (name, kind, dims)) in rows.iter().enumerate() {
            offset = offset.div_ceil(32) * 32;
            let size = byte_len(*kind, dims);
            string(&mut bytes, name);
            bytes.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                bytes.extend(d.to_le_bytes());
            }
            bytes.extend(kind.to_le_bytes());
            bytes.extend(offset.to_le_bytes());
            tensors.push(TensorInfo {
                name: name.clone(),
                dimensions: dims.clone(),
                kind: *kind,
                offset,
                bytes: size,
            });
            payloads.push(
                (0..size)
                    .map(|i| ((i * 17 + number as u64 * 43 + shard * 97) % 251) as u8)
                    .collect::<Vec<_>>(),
            );
            offset += size;
        }
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        let data_start = bytes.len();
        for (tensor, payload) in tensors.iter().zip(&payloads) {
            bytes.resize(data_start + tensor.offset as usize, 0);
            bytes.extend(payload);
        }
        std::fs::write(&path, &bytes).unwrap();
        Self {
            directory,
            path,
            tensors,
            payloads,
            bytes,
            metadata_locations,
        }
    }

    /// Mutate only a metadata key's bytes after VerifiedGgufFile::open.
    /// This is deliberate same-size test fault injection, not an immutability
    /// guarantee for production files.
    pub fn replace_metadata_key_after_open(&self, key: &str, replacement: &str) {
        assert_eq!(key.len(), replacement.len());
        let location = self.metadata_locations.get(key).unwrap();
        self.write_same_size(location.key, replacement.as_bytes());
    }

    pub fn set_metadata_u16_after_open(&self, key: &str, value: u16) {
        let location = self.metadata_locations.get(key).unwrap();
        assert_eq!(location.kind, 2);
        self.write_same_size(location.value, &value.to_le_bytes());
    }

    pub fn set_metadata_i32_after_open(&self, key: &str, value: i32) {
        let location = self.metadata_locations.get(key).unwrap();
        assert_eq!(location.kind, 5);
        self.write_same_size(location.value, &value.to_le_bytes());
    }

    fn write_same_size(&self, offset: usize, bytes: &[u8]) {
        let before = std::fs::metadata(&self.path).unwrap().len();
        let mut file = OpenOptions::new().write(true).open(&self.path).unwrap();
        file.seek(SeekFrom::Start(offset as u64)).unwrap();
        file.write_all(bytes).unwrap();
        file.flush().unwrap();
        drop(file);
        assert_eq!(std::fs::metadata(&self.path).unwrap().len(), before);
    }

    pub fn open(&self) -> VerifiedGgufFile {
        let digest = Sha256::digest(&self.bytes);
        let hex = digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        VerifiedGgufFile::open(&self.path, &format!("sha256:{hex}")).unwrap()
    }
    pub fn replace_path(&self) {
        std::fs::rename(&self.path, self.directory.join("original-owned.gguf")).unwrap();
        std::fs::write(&self.path, b"PATH REPLACEMENT MUST NOT BE READ").unwrap();
    }
}
impl Drop for TinyOwner {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}
