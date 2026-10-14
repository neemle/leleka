//! Tests on synthetic GGUF files built in memory. No model weights are involved.

use leleka_gguf::inventory::{Group, Inventory, classify};
use leleka_gguf::{Gguf, GgufError, Limits, TensorType, Value};

#[derive(Default)]
struct Builder {
    version: u32,
    kvs: Vec<u8>,
    kv_count: u64,
    tensors: Vec<u8>,
    tensor_count: u64,
    alignment: u64,
    data_len: usize,
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

impl Builder {
    fn new() -> Self {
        Self {
            version: 3,
            alignment: 32,
            ..Default::default()
        }
    }
    fn kv_u32(mut self, key: &str, v: u32) -> Self {
        put_str(&mut self.kvs, key);
        self.kvs.extend(4u32.to_le_bytes());
        self.kvs.extend(v.to_le_bytes());
        self.kv_count += 1;
        self
    }
    fn kv_str(mut self, key: &str, v: &str) -> Self {
        put_str(&mut self.kvs, key);
        self.kvs.extend(8u32.to_le_bytes());
        put_str(&mut self.kvs, v);
        self.kv_count += 1;
        self
    }
    fn kv_str_array(mut self, key: &str, items: &[&str]) -> Self {
        put_str(&mut self.kvs, key);
        self.kvs.extend(9u32.to_le_bytes());
        self.kvs.extend(8u32.to_le_bytes());
        self.kvs.extend((items.len() as u64).to_le_bytes());
        for i in items {
            put_str(&mut self.kvs, i);
        }
        self.kv_count += 1;
        self
    }
    fn tensor(mut self, name: &str, dims: &[u64], code: u32, offset: u64) -> Self {
        put_str(&mut self.tensors, name);
        self.tensors.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            self.tensors.extend(d.to_le_bytes());
        }
        self.tensors.extend(code.to_le_bytes());
        self.tensors.extend(offset.to_le_bytes());
        self.tensor_count += 1;
        self
    }
    fn data(mut self, len: usize) -> Self {
        self.data_len = len;
        self
    }
    fn build(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(b"GGUF");
        out.extend(self.version.to_le_bytes());
        out.extend(self.tensor_count.to_le_bytes());
        out.extend(self.kv_count.to_le_bytes());
        out.extend(&self.kvs);
        out.extend(&self.tensors);
        let align = if self.alignment == 0 {
            32
        } else {
            self.alignment
        } as usize;
        while out.len() % align != 0 {
            out.push(0);
        }
        out.extend(std::iter::repeat_n(0u8, self.data_len));
        out
    }
}

fn read(bytes: &[u8]) -> Result<Gguf, GgufError> {
    Gguf::read(bytes, bytes.len() as u64)
}

#[test]
fn reads_metadata_tensors_and_geometry() {
    let bytes = Builder::new()
        .kv_str("general.architecture", "demo")
        .kv_u32("demo.block_count", 2)
        .kv_str_array("tokenizer.ggml.tokens", &["a", "bb", "ccc"])
        // Q8_0: 64 elements = 2 blocks of 34 bytes; F32: 8 elements = 32 bytes at offset 128
        .tensor("w.q8", &[64], 8, 0)
        .tensor("w.f32", &[4, 2], 0, 128)
        .data(160)
        .build();
    let g = read(&bytes).unwrap();
    assert_eq!(g.version, 3);
    assert_eq!(g.get_str("general.architecture"), Some("demo"));
    assert_eq!(g.get_u64("demo.block_count"), Some(2));
    assert_eq!(
        g.get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .map(|a| a.len()),
        Some(3)
    );
    assert_eq!(g.alignment, 32);
    assert_eq!(g.data_offset % 32, 0);
    let q8 = g.tensor("w.q8").unwrap();
    assert_eq!(
        (q8.tensor_type, q8.elements, q8.bytes),
        (TensorType::Q8_0, 64, 68)
    );
    let f32t = g.tensor("w.f32").unwrap();
    assert_eq!((f32t.elements, f32t.bytes), (8, 32));
    assert_eq!(g.absolute_offset(f32t), g.data_offset + 128);
    assert_eq!(bytes.len() as u64, g.file_size);
}

#[test]
fn mxfp4_geometry_is_17_bytes_per_32_elements() {
    let bytes = Builder::new()
        .tensor("e", &[64, 4], 39, 0)
        .data(512)
        .build();
    let g = read(&bytes).unwrap();
    let t = g.tensor("e").unwrap();
    assert_eq!(
        (t.tensor_type, t.elements, t.bytes),
        (TensorType::Mxfp4, 256, 8 * 17)
    );
}

#[test]
fn every_prefix_of_a_valid_header_is_rejected_without_panic() {
    let bytes = Builder::new()
        .kv_str("general.architecture", "demo")
        .kv_str_array("t", &["x", "yy"])
        .tensor("a", &[32], 8, 0)
        .data(64)
        .build();
    let full = read(&bytes).unwrap();
    let data_offset = full.data_offset as usize;
    // The reader needs the header content but not its alignment padding, so the first prefix that
    // parses may be shorter than the data offset. Every shorter prefix must fail cleanly, and every
    // longer one must give exactly the full result.
    let mut first_ok = None;
    for cut in 0..=data_offset {
        match Gguf::read(&bytes[..cut], bytes.len() as u64) {
            Ok(g) => {
                first_ok.get_or_insert(cut);
                assert_eq!(g.tensors, full.tensors);
                assert_eq!(g.metadata, full.metadata);
                assert_eq!(g.data_offset, full.data_offset);
            }
            Err(e) => {
                assert!(
                    first_ok.is_none(),
                    "prefix {cut} failed after a shorter one parsed: {e}"
                );
                assert!(matches!(e, GgufError::Truncated(_)), "prefix {cut}: {e}");
            }
        }
    }
    let first_ok = first_ok.expect("the full header must parse");
    assert!(
        first_ok > 100 && first_ok <= data_offset,
        "header content ends at {first_ok}"
    );
}

#[test]
fn rejects_bad_magic_and_versions() {
    let mut bytes = Builder::new().build();
    bytes[0] = b'X';
    assert_eq!(read(&bytes).unwrap_err(), GgufError::BadMagic);
    let mut b = Builder::new();
    b.version = 1;
    assert_eq!(
        read(&b.build()).unwrap_err(),
        GgufError::UnsupportedVersion(1)
    );
    let mut b = Builder::new();
    b.version = 4;
    assert_eq!(
        read(&b.build()).unwrap_err(),
        GgufError::UnsupportedVersion(4)
    );
}

#[test]
fn hostile_counts_and_lengths_are_bounded_before_allocation() {
    // 2^40 tensors
    let mut bytes = Builder::new().build();
    bytes[8..16].copy_from_slice(&(1u64 << 40).to_le_bytes());
    assert_eq!(
        read(&bytes).unwrap_err(),
        GgufError::LimitExceeded("tensor count")
    );
    // a string claiming 2^50 bytes
    let mut b = Builder::new();
    b.kvs.extend((1u64 << 50).to_le_bytes());
    b.kv_count = 1;
    assert!(matches!(
        read(&b.build()).unwrap_err(),
        GgufError::LimitExceeded(_)
    ));
    // an array claiming more elements than the file has bytes
    let mut b = Builder::new();
    put_str(&mut b.kvs, "k");
    b.kvs.extend(9u32.to_le_bytes());
    b.kvs.extend(0u32.to_le_bytes());
    b.kvs.extend((1_000_000u64).to_le_bytes());
    b.kv_count = 1;
    assert_eq!(read(&b.build()).unwrap_err(), GgufError::Truncated("array"));
    // nesting beyond the limit
    let mut b = Builder::new();
    put_str(&mut b.kvs, "k");
    for _ in 0..6 {
        b.kvs.extend(9u32.to_le_bytes());
        b.kvs.extend(9u32.to_le_bytes());
        b.kvs.extend(1u64.to_le_bytes());
    }
    b.kv_count = 1;
    let mut bytes = b.build();
    // fix up: the first value type is the outer array's own type code (9) written above
    bytes.extend(std::iter::repeat_n(0u8, 64));
    assert!(read(&bytes).is_err());
}

#[test]
fn rejects_duplicate_names_and_keys() {
    let bytes = Builder::new().kv_u32("a", 1).kv_u32("a", 2).build();
    assert_eq!(
        read(&bytes).unwrap_err(),
        GgufError::DuplicateKey("a".into())
    );
    let bytes = Builder::new()
        .tensor("t", &[32], 8, 0)
        .tensor("t", &[32], 8, 64)
        .data(256)
        .build();
    assert_eq!(
        read(&bytes).unwrap_err(),
        GgufError::DuplicateTensor("t".into())
    );
}

#[test]
fn rejects_bad_shapes_unknown_types_and_bad_alignment() {
    let bytes = Builder::new().tensor("t", &[33], 8, 0).data(256).build();
    assert_eq!(read(&bytes).unwrap_err(), GgufError::BadShape("t".into()));
    let bytes = Builder::new().tensor("t", &[0], 0, 0).data(256).build();
    assert_eq!(read(&bytes).unwrap_err(), GgufError::BadShape("t".into()));
    let bytes = Builder::new()
        .tensor("t", &[u64::MAX, 2], 0, 0)
        .data(256)
        .build();
    assert_eq!(read(&bytes).unwrap_err(), GgufError::BadShape("t".into()));
    let bytes = Builder::new().tensor("t", &[32], 4242, 0).data(256).build();
    assert_eq!(
        read(&bytes).unwrap_err(),
        GgufError::UnknownTensorType {
            tensor: "t".into(),
            code: 4242
        }
    );
    let bytes = Builder::new().kv_u32("general.alignment", 24).build();
    assert_eq!(read(&bytes).unwrap_err(), GgufError::BadAlignment(24));
}

#[test]
fn rejects_out_of_range_misaligned_and_overlapping_tensors() {
    // 32 Q8_0 elements = 34 bytes, but only 16 bytes of data follow
    let bytes = Builder::new().tensor("t", &[32], 8, 0).data(16).build();
    assert_eq!(
        read(&bytes).unwrap_err(),
        GgufError::OffsetOutOfRange("t".into())
    );
    let bytes = Builder::new().tensor("t", &[32], 8, 5).data(256).build();
    assert_eq!(
        read(&bytes).unwrap_err(),
        GgufError::MisalignedOffset("t".into())
    );
    let bytes = Builder::new()
        .tensor("a", &[64], 8, 0)
        .tensor("b", &[32], 8, 32)
        .data(256)
        .build();
    assert!(matches!(
        read(&bytes).unwrap_err(),
        GgufError::Overlap(_, _)
    ));
    // adjacent but not overlapping is fine (34 bytes padded to 64 by alignment)
    let bytes = Builder::new()
        .tensor("a", &[32], 8, 0)
        .tensor("b", &[32], 8, 64)
        .data(128)
        .build();
    assert!(read(&bytes).is_ok());
}

#[test]
fn custom_alignment_is_honoured() {
    let bytes = Builder::new()
        .kv_u32("general.alignment", 64)
        .tensor("t", &[32], 8, 64)
        .data(256);
    let mut b = bytes;
    b.alignment = 64;
    let g = read(&b.build()).unwrap();
    assert_eq!(g.alignment, 64);
    assert_eq!(g.data_offset % 64, 0);
}

#[test]
fn small_limits_are_enforced() {
    let bytes = Builder::new().kv_u32("a", 1).kv_u32("b", 2).build();
    let limits = Limits {
        max_metadata: 1,
        ..Limits::default()
    };
    assert_eq!(
        Gguf::read_with_limits(&bytes[..], bytes.len() as u64, limits).unwrap_err(),
        GgufError::LimitExceeded("metadata count")
    );
}

fn moe_model() -> Vec<u8> {
    // 2 layers, 4 experts, 2 used per token. Dimensions: n_embd 64, ff 32, vocab 128.
    let mut b = Builder::new()
        .kv_str("general.architecture", "moe")
        .kv_u32("moe.block_count", 2)
        .kv_u32("moe.expert_count", 4)
        .kv_u32("moe.expert_used_count", 2);
    let mut offset = 0u64;
    let mut add = |b: Builder, name: &str, dims: &[u64], code: u32, bytes: u64| {
        let b = b.tensor(name, dims, code, offset);
        offset += bytes.div_ceil(32) * 32;
        b
    };
    b = add(b, "token_embd.weight", &[64, 128], 8, 64 * 128 / 32 * 34);
    b = add(b, "output.weight", &[64, 128], 8, 64 * 128 / 32 * 34);
    b = add(b, "output_norm.weight", &[64], 0, 256);
    for l in 0..2 {
        b = add(
            b,
            &format!("blk.{l}.attn_q.weight"),
            &[64, 64],
            8,
            64 * 64 / 32 * 34,
        );
        b = add(b, &format!("blk.{l}.attn_sinks.weight"), &[8], 0, 32);
        b = add(b, &format!("blk.{l}.attn_norm.weight"), &[64], 0, 256);
        b = add(
            b,
            &format!("blk.{l}.ffn_gate_inp.weight"),
            &[64, 4],
            0,
            64 * 4 * 4,
        );
        // experts MXFP4: 64 x 32 x 4 = 8192 elements -> 256 blocks of 17 bytes
        b = add(
            b,
            &format!("blk.{l}.ffn_up_exps.weight"),
            &[64, 32, 4],
            39,
            256 * 17,
        );
    }
    b.data(offset as usize).build()
}

#[test]
fn classification_by_name() {
    for (name, group) in [
        ("blk.3.ffn_up_exps.weight", Group::Experts),
        ("blk.3.ffn_down_exps.bias", Group::Experts),
        ("blk.3.ffn_gate_inp.weight", Group::Router),
        ("blk.3.attn_q.weight", Group::Attention),
        ("blk.3.attn_sinks.weight", Group::Attention),
        ("blk.3.attn_norm.weight", Group::Norm),
        ("blk.3.post_attention_norm.weight", Group::Norm),
        ("output_norm.weight", Group::Norm),
        ("output.weight", Group::Output),
        ("token_embd.weight", Group::Embedding),
        ("rope_freqs.weight", Group::Other),
    ] {
        assert_eq!(classify(name), group, "{name}");
    }
}

#[test]
fn inventory_counts_only_the_experts_a_token_uses() {
    let bytes = moe_model();
    let g = read(&bytes).unwrap();
    let inv = Inventory::build(&g).unwrap();
    assert_eq!(inv.expert_count, Some(4));
    assert_eq!(inv.expert_used_count, Some(2));
    let experts = &inv.groups[&Group::Experts];
    assert_eq!(experts.resident_bytes, 2 * 256 * 17);
    assert_eq!(experts.per_token_bytes, (2 * 256 * 17) as f64 / 2.0);
    // the embedding is read one row per token; the output head in full
    let emb = &inv.groups[&Group::Embedding];
    assert_eq!(emb.per_token_bytes, (64 * 128 / 32 * 34) as f64 / 128.0);
    assert_eq!(
        inv.groups[&Group::Output].per_token_bytes,
        (64 * 128 / 32 * 34) as f64
    );
    assert_eq!(
        inv.groups[&Group::Attention].per_token_bytes,
        (2 * (64 * 64 / 32 * 34) + 2 * 32) as f64
    );
    let sum: f64 = inv.groups.values().map(|g| g.per_token_bytes).sum();
    assert!((inv.per_token_bytes - sum).abs() < 1e-6);
    assert!(inv.notes.is_empty(), "{:?}", inv.notes);
    assert!(inv.ceiling_tokens_per_second(36.0) > 0.0);
    let json = inv.to_json();
    assert!(json.starts_with("{\"architecture\":\"moe\""));
    assert!(json.contains("\"MXFP4\":"));
}

#[test]
fn inventory_flags_what_it_cannot_verify() {
    // No expert count in metadata and no output.weight (tied embeddings).
    let bytes = Builder::new()
        .kv_str("general.architecture", "moe")
        .tensor("token_embd.weight", &[64, 128], 8, 0)
        .tensor("blk.0.ffn_up_exps.weight", &[64, 32, 4], 39, 9216)
        .data(9216 + 4352)
        .build();
    let inv = Inventory::build(&read(&bytes).unwrap()).unwrap();
    assert!(
        inv.notes
            .iter()
            .any(|n| n.contains("expert_count is missing"))
    );
    assert!(inv.notes.iter().any(|n| n.contains("no output.weight")));
    // Conservative: the expert tensor and the whole embedding (as the output head) count in full.
    assert_eq!(inv.groups[&Group::Experts].per_token_bytes, 4352.0);
    let total_embedding = (64 * 128 / 32 * 34) as f64;
    assert_eq!(
        inv.groups[&Group::Embedding].per_token_bytes + inv.groups[&Group::Output].per_token_bytes,
        total_embedding
    );
    let bytes = Builder::new().build();
    assert_eq!(
        Inventory::build(&read(&bytes).unwrap()).unwrap_err(),
        leleka_gguf::inventory::InventoryError::MissingArchitecture
    );
}
