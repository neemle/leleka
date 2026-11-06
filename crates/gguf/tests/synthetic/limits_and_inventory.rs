//! Custom alignment, enforced limits and the tensor inventory.

#[allow(unused_imports)]
use super::*;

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
    assert_eq!(inv.groups[&Group::Output].per_token_bytes, (64 * 128 / 32 * 34) as f64);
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
    assert!(inv.notes.iter().any(|n| n.contains("expert_count is missing")));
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
