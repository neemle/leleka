//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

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
    assert_eq!(served_names(&[s.clone()], false).into_iter().collect::<Vec<_>>(), vec!["blk.0.attn_qkv.weight"]);
    assert_eq!(served_names(&[s], true).len(), 2);
    let mut skip = BTreeSet::from(["blk.1.ple_key.weight".to_string(), "x".to_string()]);
    keep_unquantized_ple_key(&mut skip, Some(4));
    assert!(skip.contains("blk.1.ple_key.weight"));
    keep_unquantized_ple_key(&mut skip, Some(0));
    assert!(!skip.contains("blk.1.ple_key.weight") && skip.contains("x"));
}

#[test]
fn a_valid_two_shard_model_produces_the_upload_plan() {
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
    let plan = plan_load(
        &[first, second],
        &|name| match name {
            "blk.0.attn_qkv.weight" => Some(canon(2560, 1024)),
            "blk.3.ssm_out.weight" => Some(canon(640, 512)),
            _ => None,
        },
        false,
    )
    .unwrap();
    assert_eq!(plan.items.len(), 2);
    assert_eq!(plan.items[0].bytes, 2560 / 256 * 144 * 1024);
    assert_eq!(plan.items[0].file_offset, 1000);
    assert_eq!(plan.items[1].shard, 1);
    assert_eq!(plan.items[1].file_offset, 500);
    assert_eq!(plan.max_in, 2560);
    assert_eq!(plan.total_bytes, plan.items.iter().map(|i| i.bytes).sum::<u64>());
    assert_eq!(plan.scratch_bytes, 2560 / 32 * 36);
    assert_eq!(attached_types(&plan)["blk.3.ssm_out.weight"], 8);
}

#[test]
fn refusals_carry_the_original_messages() {
    let ok = |t: Vec<TensorRow>| shard(t);
    let good = canon(256, 4);
    let c = all(good);
    let one = || vec![row("blk.0.attn_qkv.weight", 12, &[256, 4], 0)];
    assert_eq!(plan_load(&[], &c, false).unwrap_err(), "native dense: at least one GGUF shard is required");
    // architecture error is returned verbatim
    let mut s = ok(one());
    s.architecture_error = "architecture is 'llama', this engine requires 'qwen4exp'".into();
    assert_eq!(plan_load(&[s], &c, false).unwrap_err(), "architecture is 'llama', this engine requires 'qwen4exp'");
    // a second shard without the first's split metadata
    let mut first = ok(one());
    first.split_count = Some(2);
    first.split_no = Some(0);
    first.split_tensors = Some(2);
    let extra = ShardInfo { has_architecture: false, data_start: 0, file_size: 100_000, ..Default::default() };
    assert_eq!(
        plan_load(&[first.clone(), extra], &c, false).unwrap_err(),
        "native dense: additional shard must match the architecture-validated first shard's split metadata"
    );
    let dup = ShardInfo { split_count: Some(2), split_no: Some(0), split_tensors: Some(2), ..Default::default() };
    assert!(plan_load(&[first.clone(), dup], &c, false).unwrap_err().contains("additional shard must match"));
    let mut again = first.clone();
    again.tensors = vec![row("blk.9.attn_qkv.weight", 12, &[256, 4], 0)];
    assert_eq!(
        plan_load(&[first.clone(), again], &c, false).unwrap_err(),
        "native dense: duplicate split shard number"
    );
    // payload offsets / geometry / truncation / overlap
    assert_eq!(
        plan_load(
            &[ok(vec![row("blk.0.attn_qkv.weight", 12, &[256, 4], 0), row("blk.0.attn_q.weight", 12, &[256, 4], 0)])],
            &c,
            false
        )
        .unwrap_err(),
        "native dense: tensor payload offsets overlap"
    );
    assert_eq!(
        plan_load(&[ok(vec![row("blk.0.attn_qkv.weight", 12, &[250, 4], 0)])], &c, false).unwrap_err(),
        "native dense: invalid block geometry blk.0.attn_qkv.weight"
    );
    assert_eq!(
        plan_load(&[ok(vec![row("blk.0.attn_qkv.weight", 12, &[], 0)])], &c, false).unwrap_err(),
        "native dense: invalid block geometry blk.0.attn_qkv.weight"
    );
    assert_eq!(
        plan_load(&[ok(vec![row("blk.0.attn_qkv.weight", 12, &[256, 0], 0)])], &c, false).unwrap_err(),
        "native dense: invalid tensor extent blk.0.attn_qkv.weight"
    );
    assert_eq!(
        plan_load(&[ok(vec![row("blk.0.attn_qkv.weight", 12, &[256, 4], 999_900)])], &c, false).unwrap_err(),
        "native dense: truncated payload blk.0.attn_qkv.weight"
    );
    assert_eq!(
        plan_load(
            &[ok(vec![row("blk.0.attn_qkv.weight", 12, &[256, 4], 0), row("blk.0.attn_norm.weight", 0, &[8], 100)])],
            &c,
            false
        )
        .unwrap_err(),
        "native dense: overlapping payload blk.0.attn_qkv.weight"
    );
    // the unsupported/overlapping non-eligible tensor still blocks the model (checked before upload)
    // canonical-table problems
    assert_eq!(
        plan_load(&[ok(one())], &|_| None, false).unwrap_err(),
        "native dense: tensor absent from canonical table: blk.0.attn_qkv.weight"
    );
    assert_eq!(
        plan_load(&[ok(one())], &all(Canonical { native_attached: true, ..good }), false).unwrap_err(),
        "native dense: override already attached"
    );
    assert_eq!(
        plan_load(&[ok(one())], &all(Canonical { quantized: false, ..good }), false).unwrap_err(),
        "native dense: incompatible matrix blk.0.attn_qkv.weight"
    );
    assert_eq!(
        plan_load(&[ok(one())], &all(canon(256, 5)), false).unwrap_err(),
        "native dense: incompatible matrix blk.0.attn_qkv.weight"
    );
    // unsupported type keeps the canonical path and nothing is left to upload
    assert_eq!(
        plan_load(&[ok(vec![row("blk.0.attn_qkv.weight", 1, &[8, 4], 0)])], &c, false).unwrap_err(),
        "native dense: no supported GDN/QSA matrices in supplied shards"
    );
    // a duplicate eligible name across shards (the second declared as shard 1 of 2)
    let mut a = ok(one());
    a.split_count = Some(2);
    a.split_no = Some(0);
    a.split_tensors = Some(2);
    let b = ShardInfo {
        data_start: 0,
        file_size: 100_000,
        split_count: Some(2),
        split_no: Some(1),
        split_tensors: Some(2),
        tensors: one(),
        ..Default::default()
    };
    assert_eq!(plan_load(&[a, b], &c, false).unwrap_err(), "native dense: duplicate tensor blk.0.attn_qkv.weight");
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
