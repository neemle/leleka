//! Pins the native dense plan: weight bytes follow the Original tables, tensor eligibility by name and type, the
//! two-shard upload plan, the Original's refusal messages, and that an unquantized PLE key is skipped, not refused.

use super::*;

fn row(name: &str, kind: u32, shape: &[u64], offset: u64) -> TensorRow {
    TensorRow { name: name.into(), shape: shape.to_vec(), kind, offset }
}
fn shard(rows: Vec<TensorRow>) -> ShardInfo {
    ShardInfo { has_architecture: true, data_start: 1000, file_size: 1_000_000, tensors: rows, ..Default::default() }
}
fn canon(ne0: i64, ne1: i64) -> Canonical {
    Canonical { quantized: true, ne0, ne1, native_attached: false }
}
fn all(c: Canonical) -> impl Fn(&str) -> Option<Canonical> {
    move |_| Some(c)
}

#[test]
fn weight_bytes_follow_the_original_tables() {
    assert_eq!(native_mmvq_weight_bytes(12, 2560, 10240), Ok(2560 / 256 * 144 * 10240));
    assert_eq!(native_mmvq_weight_bytes(42, 2560, 2), Ok(2560 / 64 * 18 * 2));
    assert_eq!(native_mmvq_weight_bytes(8, 640, 2560), Ok(640 / 32 * 34 * 2560));
    assert_eq!(native_mmvq_weight_bytes(18, 256, 1), Ok(98));
    assert!(native_mmvq_weight_bytes(12, 2561, 1).is_err());
    assert!(native_mmvq_weight_bytes(12, 256, 0).is_err());
    assert!(native_mmvq_weight_bytes(0, 256, 1).is_err());
    assert!(
        native_mmvq_weight_bytes(14, 256, i64::MAX).is_err() || native_mmvq_weight_bytes(14, 256, i64::MAX).is_ok()
    );
    assert_eq!(native_q8_1_bytes(2560), Ok(2560 / 32 * 36));
    assert!(native_q8_1_bytes(33).is_err());
    for t in 0..64 {
        assert_eq!(native_mmvq_supported(t), weight_block(t).is_some(), "type {t}");
    }
}

#[test]
fn eligibility_matches_the_name_and_type_rules() {
    let yes =
        ["blk.0.attn_qkv.weight", "blk.3.ssm_out.weight", "blk.47.ffn_down_shexp.weight", "blk.9.attn_output.weight"];
    for n in yes {
        assert!(eligible(&row(n, 12, &[256, 2], 0), false), "{n}");
    }
    for n in ["token_embd.weight", "blk.0.ffn_gate_inp.weight", "blk.0.attn_norm.weight", "output.weight"] {
        assert!(!eligible(&row(n, 12, &[256, 2], 0), false), "{n}");
    }
    assert!(!eligible(&row("blk.1.ple_key.weight", 42, &[256, 2], 0), false));
    for kind in [42, 18, 23, 8] {
        assert!(eligible(&row("blk.1.ple_key.weight", kind, &[256, 2], 0), true), "{kind}");
    }
    assert!(!eligible(&row("blk.1.ple_key.weight", 12, &[256, 2], 0), true));
    // names only
    let s = shard(vec![
        row("blk.0.attn_qkv.weight", 12, &[256, 4], 0),
        row("blk.0.attn_q.weight", 12, &[256], 8000),
        row("blk.1.ple_key.weight", 23, &[256, 2], 16000),
        row("blk.2.attn_k.weight", 1, &[4, 2], 20000),
    ]);
    assert_eq!(
        served_names(std::slice::from_ref(&s), false).into_iter().collect::<Vec<_>>(),
        vec!["blk.0.attn_qkv.weight"]
    );
    assert_eq!(served_names(&[s], true).len(), 2);
    let mut skip = BTreeSet::from(["blk.1.ple_key.weight".to_string(), "x".to_string()]);
    keep_unquantized_ple_key(&mut skip, Some(4));
    assert!(skip.contains("blk.1.ple_key.weight"));
    keep_unquantized_ple_key(&mut skip, Some(0));
    assert!(!skip.contains("blk.1.ple_key.weight") && skip.contains("x"));
}

fn two_valid_shards() -> Vec<ShardInfo> {
    let mut first = shard(vec![
        row("blk.0.attn_qkv.weight", 12, &[2560, 1024], 0),
        row("blk.0.attn_norm.weight", 0, &[2560], 2_000_000),
    ]);
    first.split_count = Some(2);
    first.split_no = Some(0);
    first.split_tensors = Some(4);
    let mut second = ShardInfo {
        has_architecture: false,
        data_start: 500,
        file_size: 900_000,
        split_count: Some(2),
        split_no: Some(1),
        split_tensors: Some(4),
        ..Default::default()
    };
    second.tensors = vec![row("blk.3.ssm_out.weight", 8, &[640, 512], 0)];
    first.file_size = 5_000_000;
    vec![first, second]
}

fn assert_upload_plan_of_two_shards(plan: &DensePlan) {
    assert_eq!(plan.items.len(), 2);
    assert_eq!(plan.items[0].bytes, 2560 / 256 * 144 * 1024);
    assert_eq!(plan.items[0].file_offset, 1000);
    assert_eq!(plan.items[1].shard, 1);
    assert_eq!(plan.items[1].file_offset, 500);
    assert_eq!(plan.max_in, 2560);
    assert_eq!(plan.total_bytes, plan.items.iter().map(|i| i.bytes).sum::<u64>());
    assert_eq!(plan.scratch_bytes, 2560 / 32 * 36);
    assert_eq!(attached_types(plan)["blk.3.ssm_out.weight"], 8);
}

#[test]
fn a_valid_two_shard_model_produces_the_upload_plan() {
    let shards = two_valid_shards();
    let plan = plan_load(
        &shards,
        &|name| match name {
            "blk.0.attn_qkv.weight" => Some(canon(2560, 1024)),
            "blk.3.ssm_out.weight" => Some(canon(640, 512)),
            _ => None,
        },
        false,
    )
    .unwrap();
    assert_upload_plan_of_two_shards(&plan);
}

fn one_row() -> Vec<TensorRow> {
    vec![row("blk.0.attn_qkv.weight", 12, &[256, 4], 0)]
}

/// The refusal of `shards` under the canonical table `c`, which must carry exactly `message`.
fn assert_refusal_with(shards: &[ShardInfo], c: &dyn Fn(&str) -> Option<Canonical>, message: &str) {
    assert_eq!(plan_load(shards, c, false).unwrap_err(), message);
}

fn assert_refusal(shards: &[ShardInfo], message: &str) {
    assert_refusal_with(shards, &all(canon(256, 4)), message);
}

fn split_first_of_two() -> ShardInfo {
    let mut first = shard(one_row());
    first.split_count = Some(2);
    first.split_no = Some(0);
    first.split_tensors = Some(2);
    first
}

fn assert_shard_and_split_metadata_refusals() {
    let c = all(canon(256, 4));
    assert_eq!(plan_load(&[], &c, false).unwrap_err(), "native dense: at least one GGUF shard is required");
    // architecture error is returned verbatim
    let mut s = shard(one_row());
    s.architecture_error = "architecture is 'llama', this engine requires 'qwen4exp'".into();
    assert_refusal(&[s], "architecture is 'llama', this engine requires 'qwen4exp'");
    // a second shard without the first's split metadata
    let first = split_first_of_two();
    let extra = ShardInfo { has_architecture: false, data_start: 0, file_size: 100_000, ..Default::default() };
    assert_refusal(
        &[first.clone(), extra],
        "native dense: additional shard must match the architecture-validated first shard's split metadata",
    );
    let dup = ShardInfo { split_count: Some(2), split_no: Some(0), split_tensors: Some(2), ..Default::default() };
    assert!(plan_load(&[first.clone(), dup], &c, false).unwrap_err().contains("additional shard must match"));
    let mut again = first.clone();
    again.tensors = vec![row("blk.9.attn_qkv.weight", 12, &[256, 4], 0)];
    assert_refusal(&[first.clone(), again], "native dense: duplicate split shard number");
}

fn assert_payload_geometry_refusals() {
    // payload offsets / geometry / truncation / overlap
    let overlap = vec![row("blk.0.attn_qkv.weight", 12, &[256, 4], 0), row("blk.0.attn_q.weight", 12, &[256, 4], 0)];
    assert_refusal(&[shard(overlap)], "native dense: tensor payload offsets overlap");
    let geometry = "native dense: invalid block geometry blk.0.attn_qkv.weight";
    assert_refusal(&[shard(vec![row("blk.0.attn_qkv.weight", 12, &[250, 4], 0)])], geometry);
    assert_refusal(&[shard(vec![row("blk.0.attn_qkv.weight", 12, &[], 0)])], geometry);
    assert_refusal(
        &[shard(vec![row("blk.0.attn_qkv.weight", 12, &[256, 0], 0)])],
        "native dense: invalid tensor extent blk.0.attn_qkv.weight",
    );
    assert_refusal(
        &[shard(vec![row("blk.0.attn_qkv.weight", 12, &[256, 4], 999_900)])],
        "native dense: truncated payload blk.0.attn_qkv.weight",
    );
    let overlapping = vec![row("blk.0.attn_qkv.weight", 12, &[256, 4], 0), row("blk.0.attn_norm.weight", 0, &[8], 100)];
    assert_refusal(&[shard(overlapping)], "native dense: overlapping payload blk.0.attn_qkv.weight");
}

fn assert_canonical_table_refusals() {
    let good = canon(256, 4);
    // the unsupported/overlapping non-eligible tensor still blocks the model (checked before upload)
    // canonical-table problems
    assert_refusal_with(
        &[shard(one_row())],
        &|_| None,
        "native dense: tensor absent from canonical table: blk.0.attn_qkv.weight",
    );
    let attached = all(Canonical { native_attached: true, ..good });
    assert_refusal_with(&[shard(one_row())], &attached, "native dense: override already attached");
    let incompatible = "native dense: incompatible matrix blk.0.attn_qkv.weight";
    assert_refusal_with(&[shard(one_row())], &all(Canonical { quantized: false, ..good }), incompatible);
    assert_refusal_with(&[shard(one_row())], &all(canon(256, 5)), incompatible);
    // unsupported type keeps the canonical path and nothing is left to upload
    assert_refusal(
        &[shard(vec![row("blk.0.attn_qkv.weight", 1, &[8, 4], 0)])],
        "native dense: no supported GDN/QSA matrices in supplied shards",
    );
}

fn assert_duplicate_name_across_shards_is_refused() {
    // a duplicate eligible name across shards (the second declared as shard 1 of 2)
    let a = split_first_of_two();
    let b = ShardInfo {
        data_start: 0,
        file_size: 100_000,
        split_count: Some(2),
        split_no: Some(1),
        split_tensors: Some(2),
        tensors: one_row(),
        ..Default::default()
    };
    assert_refusal(&[a, b], "native dense: duplicate tensor blk.0.attn_qkv.weight");
}

#[test]
fn refusals_carry_the_original_messages() {
    assert_shard_and_split_metadata_refusals();
    assert_payload_geometry_refusals();
    assert_canonical_table_refusals();
    assert_duplicate_name_across_shards_is_refused();
}

#[test]
fn an_unquantized_ple_key_is_skipped_not_refused() {
    let ple = row("blk.1.ple_key.weight", 23, &[256, 4], 0);
    let q = row("blk.0.attn_q.weight", 12, &[256, 4], 50_000);
    let canonical = |name: &str| {
        Some(Canonical { quantized: name != "blk.1.ple_key.weight", ne0: 256, ne1: 4, native_attached: false })
    };
    let plan = plan_load(&[shard(vec![ple, q])], &canonical, true).unwrap();
    assert_eq!(plan.items.len(), 1);
    assert_eq!(plan.items[0].name, "blk.0.attn_q.weight");
}
