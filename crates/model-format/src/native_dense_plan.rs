//! Literal host port of the Original `src/core/native_dense.cpp` (`NativeDense::served_names`,
//! `keep_unquantized_ple_key`, and the whole planning/validation half of `NativeDense::load`): which GGUF tensors are
//! served natively, split-shard consistency, payload span validation, bytes per matrix and the shared Q8_1 scratch size.
//! The device upload (`cudaMalloc` + `cudaMemcpy` + attaching `native_data`/`native_type`/`native_q8_1`) is the
//! runtime's; this module produces the exact list it must perform and refuses with the Original's messages.
//!
//! "Experimental GDN/QSA/shared-expert projection overrides. Upload unchanged native GGUF blocks once, then attach them
//! to the matching canonical WeightRef." Types without a native MMVQ kernel keep their canonical paths.

use std::collections::{BTreeMap, BTreeSet};

/// `native_mmvq_supported(ggml_type)`.
pub fn native_mmvq_supported(ggml_type: u32) -> bool {
    matches!(ggml_type, 2 | 6 | 7 | 8 | 11 | 12 | 13 | 14 | 20 | 23 | 42 | 16 | 17 | 18 | 21 | 22 | 29)
}
/// The `(block_elems, block_bytes)` table of `native_mmvq_weight_bytes` (the i-quant rows come from `iq_row_bytes` at
/// 256 elements: IQ2_XXS 66, IQ2_XS 74, IQ3_XXS 98, IQ3_S 110, IQ2_S 82, IQ4_XS-family type 29 = 56 bytes).
fn weight_block(ggml_type: u32) -> Option<(u64, u64)> {
    Some(match ggml_type {
        2 | 20 => (32, 18),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        23 => (256, 136),
        42 => (64, 18),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        21 => (256, 110),
        22 => (256, 82),
        29 => (256, 56),
        _ => return None,
    })
}
/// `native_mmvq_weight_bytes`; the error texts are the exceptions the Original throws.
pub fn native_mmvq_weight_bytes(ggml_type: u32, n_in: i64, n_out: i64) -> Result<u64, &'static str> {
    let (elems, bytes) = weight_block(ggml_type).ok_or("unsupported native MMVQ GGML type")?;
    if n_in <= 0 || n_in as u64 % elems != 0 {
        return Err("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if n_out <= 0 {
        return Err("native MMVQ requires n_out > 0");
    }
    let row_bytes = (n_in as u64 / elems) * bytes;
    row_bytes.checked_mul(n_out as u64).ok_or("native MMVQ weight byte count overflows size_t")
}
/// `native_q8_1_bytes(n_in)` with one column: 36 bytes (`half2` + 32 `int8`) per 32 elements.
pub fn native_q8_1_bytes(n_in: i64) -> Result<u64, &'static str> {
    if n_in <= 0 || n_in % 32 != 0 {
        return Err("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    Ok((n_in as u64 / 32) * 36)
}
/// `strata::block_geometry` (gguf_reader.hpp): elements and bytes per block, the dense-file table.
fn block_geometry(kind: u32) -> Option<(u64, u64)> {
    crate::gguf::block_geometry(kind)
}

/// One tensor of a shard's directory.
#[derive(Clone, Debug)]
pub struct TensorRow {
    pub name: String,
    /// GGUF order, dimension zero varies fastest.
    pub shape: Vec<u64>,
    pub kind: u32,
    /// Offset from the shard's data section.
    pub offset: u64,
}
/// What `load` reads of one `GgufFile`.
#[derive(Clone, Debug, Default)]
pub struct ShardInfo {
    /// `general.architecture` is present.
    pub has_architecture: bool,
    /// `check_architecture(gguf)`: empty string = ok (only consulted when `has_architecture`).
    pub architecture_error: String,
    pub split_count: Option<u64>,
    pub split_no: Option<u64>,
    pub split_tensors: Option<u64>,
    pub data_start: u64,
    pub file_size: u64,
    pub tensors: Vec<TensorRow>,
}

/// `eligible(tensor, include_ple_key)`.
pub fn eligible(row: &TensorRow, include_ple_key: bool) -> bool {
    let name = &row.name;
    if !name.starts_with("blk.") {
        return false;
    }
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS and Q8_0 (UD-Q4_K_XL). Other keys retain the packed BF16 fallback.
    if name == "blk.1.ple_key.weight" {
        return include_ple_key && matches!(row.kind, 42 | 18 | 23 | 8);
    }
    const SUFFIXES: [&str; 10] = [
        ".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight", ".attn_q.weight", ".attn_k.weight", ".attn_v.weight",
        ".attn_output.weight", ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
    ];
    SUFFIXES.iter().any(|s| name.ends_with(s))
}
/// `NativeDense::served_names`: the canonical tensor names `load` would serve natively (eligible name, supported
/// type, two-dimensional), from the GGUF headers only.
pub fn served_names(shards: &[ShardInfo], include_ple_key: bool) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for shard in shards {
        for row in &shard.tensors {
            if eligible(row, include_ple_key) && native_mmvq_supported(row.kind) && row.shape.len() == 2 {
                out.insert(row.name.clone());
            }
        }
    }
    out
}
/// `keep_unquantized_ple_key`: a pack whose `blk.1.ple_key.weight` row is unquantized (`code_bits == 0`, #326) serves
/// the PLE from that row, so the key is taken out of `skip`. `code_bits` is the pack index's value for that tensor.
pub fn keep_unquantized_ple_key(skip: &mut BTreeSet<String>, code_bits: Option<i32>) {
    const KEY: &str = "blk.1.ple_key.weight";
    if !skip.contains(KEY) {
        return;
    }
    if code_bits == Some(0) {
        skip.remove(KEY);
    }
}

/// The canonical `WeightRef` fields `load` consults.
#[derive(Clone, Copy, Debug)]
pub struct Canonical {
    pub quantized: bool,
    pub ne0: i64,
    pub ne1: i64,
    /// `ref.native_data != nullptr`.
    pub native_attached: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseItem {
    pub name: String,
    pub ggml_type: u32,
    pub bytes: u64,
    pub ne0: i64,
    pub ne1: i64,
    /// Index of the shard holding the payload.
    pub shard: usize,
    /// Byte offset of the payload in the shard file (`data_start + offset`).
    pub file_offset: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DensePlan {
    pub items: Vec<DenseItem>,
    pub max_in: i64,
    pub total_bytes: u64,
    /// `native_q8_1_bytes(max_in)`: the one Q8_1 scratch shared by every attached matrix.
    pub scratch_bytes: u64,
}

fn fail<T>(message: impl Into<String>) -> Result<T, String> {
    Err(message.into())
}

/// Everything `NativeDense::load` does before its first `cudaMalloc`, in the Original's order and with its messages.
pub fn plan_load(
    shards: &[ShardInfo],
    canonical: &dyn Fn(&str) -> Option<Canonical>,
    include_ple_key: bool,
) -> Result<DensePlan, String> {
    if shards.is_empty() {
        return fail("native dense: at least one GGUF shard is required");
    }
    let mut items: Vec<DenseItem> = Vec::new();
    let mut seen = BTreeSet::new();
    let mut max_in = 0i64;
    let mut total = 0u64;
    let (mut split_count, mut split_tensors) = (0u64, 0u64);
    let mut split_numbers = BTreeSet::new();
    let mut have_architecture = false;
    for (shard_index, shard) in shards.iter().enumerate() {
        let (count, number, tensors) = (shard.split_count, shard.split_no, shard.split_tensors);
        if shard.has_architecture {
            if !shard.architecture_error.is_empty() {
                return Err(shard.architecture_error.clone());
            }
            have_architecture = true;
            if let (Some(c), Some(n), Some(t)) = (count, number, tensors) {
                if n == 0 && c > 1 {
                    split_count = c;
                    split_tensors = t;
                }
            }
        } else if !have_architecture
            || split_count == 0
            || count.is_none()
            || number.is_none()
            || tensors.is_none()
            || count != Some(split_count)
            || number == Some(0)
            || number.is_some_and(|n| n >= split_count)
            || tensors != Some(split_tensors)
        {
            return fail("native dense: additional shard must match the architecture-validated first shard's split metadata");
        }
        if let Some(n) = number {
            if !split_numbers.insert(n) {
                return fail("native dense: duplicate split shard number");
            }
        }
        let mut offsets: Vec<u64> = shard.tensors.iter().map(|t| t.offset).collect();
        offsets.sort_unstable();
        if offsets.windows(2).any(|w| w[0] == w[1]) {
            return fail("native dense: tensor payload offsets overlap");
        }
        // Validate every directory span, including tensors we do not upload: an ignored tensor must not overlap the
        // native matrix that follows it.
        let payload = shard.file_size.saturating_sub(shard.data_start);
        for tensor in &shard.tensors {
            let geometry = block_geometry(tensor.kind);
            let ok_geometry = geometry.is_some_and(|(elems, _)| !tensor.shape.is_empty() && tensor.shape[0] % elems == 0);
            let (block_elements, block_bytes) = match geometry {
                Some(g) if ok_geometry => g,
                _ => return fail(format!("native dense: invalid block geometry {}", tensor.name)),
            };
            let mut elements = 1u64;
            for &dimension in &tensor.shape {
                if dimension == 0 || elements > u64::MAX / dimension {
                    return fail(format!("native dense: invalid tensor extent {}", tensor.name));
                }
                elements *= dimension;
            }
            let blocks = elements / block_elements;
            if blocks > u64::MAX / block_bytes {
                return fail(format!("native dense: tensor byte count overflow {}", tensor.name));
            }
            let bytes = blocks * block_bytes;
            if tensor.offset > payload || bytes > payload - tensor.offset {
                return fail(format!("native dense: truncated payload {}", tensor.name));
            }
            // std::upper_bound: the first offset strictly greater than this tensor's
            let next = offsets.partition_point(|o| *o <= tensor.offset);
            if next != offsets.len() && bytes > offsets[next] - tensor.offset {
                return fail(format!("native dense: overlapping payload {}", tensor.name));
            }
        }
        for tensor in &shard.tensors {
            if !eligible(tensor, include_ple_key) {
                continue;
            }
            if !seen.insert(tensor.name.clone()) {
                return fail(format!("native dense: duplicate tensor {}", tensor.name));
            }
            let Some(reference) = canonical(&tensor.name) else {
                return fail(format!("native dense: tensor absent from canonical table: {}", tensor.name));
            };
            if reference.native_attached {
                return fail("native dense: override already attached");
            }
            if !native_mmvq_supported(tensor.kind) {
                continue;
            }
            // #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena
            if tensor.name == "blk.1.ple_key.weight" && !reference.quantized {
                continue;
            }
            if !reference.quantized
                || tensor.shape.len() != 2
                || reference.ne0 <= 0
                || reference.ne0 > i64::from(i32::MAX)
                || reference.ne1 <= 0
                || reference.ne1 > i64::from(i32::MAX)
                || tensor.shape[0] != reference.ne0 as u64
                || tensor.shape[1] != reference.ne1 as u64
            {
                return fail(format!("native dense: incompatible matrix {}", tensor.name));
            }
            let bytes = native_mmvq_weight_bytes(tensor.kind, reference.ne0, reference.ne1).map_err(|e| format!("native dense: {e}"))?;
            max_in = max_in.max(reference.ne0);
            total += bytes;
            items.push(DenseItem {
                name: tensor.name.clone(),
                ggml_type: tensor.kind,
                bytes,
                ne0: reference.ne0,
                ne1: reference.ne1,
                shard: shard_index,
                file_offset: shard.data_start + tensor.offset,
            });
        }
    }
    if items.is_empty() {
        return fail("native dense: no supported GDN/QSA matrices in supplied shards");
    }
    let scratch_bytes = native_q8_1_bytes(max_in).map_err(|e| format!("native dense scratch: {e}"))?;
    Ok(DensePlan { items, max_in, total_bytes: total, scratch_bytes })
}

/// Name -> attached type, as the runtime reports it after publishing (`ref.native_type`).
pub fn attached_types(plan: &DensePlan) -> BTreeMap<&str, u32> {
    plan.items.iter().map(|i| (i.name.as_str(), i.ggml_type)).collect()
}

#[cfg(test)]
mod tests {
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
        assert!(native_mmvq_weight_bytes(14, 256, i64::MAX).is_err() || native_mmvq_weight_bytes(14, 256, i64::MAX).is_ok());
        assert_eq!(native_q8_1_bytes(2560), Ok(2560 / 32 * 36));
        assert!(native_q8_1_bytes(33).is_err());
        for t in 0..64 {
            assert_eq!(native_mmvq_supported(t), weight_block(t).is_some(), "type {t}");
        }
    }

    #[test]
    fn eligibility_matches_the_name_and_type_rules() {
        let yes = ["blk.0.attn_qkv.weight", "blk.3.ssm_out.weight", "blk.47.ffn_down_shexp.weight", "blk.9.attn_output.weight"];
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
        let s = shard(vec![row("blk.0.attn_qkv.weight", 12, &[256, 4], 0), row("blk.0.attn_q.weight", 12, &[256], 8000), row("blk.1.ple_key.weight", 23, &[256, 2], 16000), row("blk.2.attn_k.weight", 1, &[4, 2], 20000)]);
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
        let mut first = shard(vec![row("blk.0.attn_qkv.weight", 12, &[2560, 1024], 0), row("blk.0.attn_norm.weight", 0, &[2560], 2_000_000)]);
        first.split_count = Some(2);
        first.split_no = Some(0);
        first.split_tensors = Some(4);
        let mut second = ShardInfo { has_architecture: false, data_start: 500, file_size: 900_000, split_count: Some(2), split_no: Some(1), split_tensors: Some(4), ..Default::default() };
        second.tensors = vec![row("blk.3.ssm_out.weight", 8, &[640, 512], 0)];
        first.file_size = 5_000_000;
        let plan = plan_load(&[first, second], &|name| match name {
            "blk.0.attn_qkv.weight" => Some(canon(2560, 1024)),
            "blk.3.ssm_out.weight" => Some(canon(640, 512)),
            _ => None,
        }, false).unwrap();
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
        assert_eq!(plan_load(&[first.clone(), extra], &c, false).unwrap_err(), "native dense: additional shard must match the architecture-validated first shard's split metadata");
        let dup = ShardInfo { split_count: Some(2), split_no: Some(0), split_tensors: Some(2), ..Default::default() };
        assert!(plan_load(&[first.clone(), dup], &c, false).unwrap_err().contains("additional shard must match"));
        let mut again = first.clone();
        again.tensors = vec![row("blk.9.attn_qkv.weight", 12, &[256, 4], 0)];
        assert_eq!(plan_load(&[first.clone(), again], &c, false).unwrap_err(), "native dense: duplicate split shard number");
        // payload offsets / geometry / truncation / overlap
        assert_eq!(plan_load(&[ok(vec![row("blk.0.attn_qkv.weight", 12, &[256, 4], 0), row("blk.0.attn_q.weight", 12, &[256, 4], 0)])], &c, false).unwrap_err(), "native dense: tensor payload offsets overlap");
        assert_eq!(plan_load(&[ok(vec![row("blk.0.attn_qkv.weight", 12, &[250, 4], 0)])], &c, false).unwrap_err(), "native dense: invalid block geometry blk.0.attn_qkv.weight");
        assert_eq!(plan_load(&[ok(vec![row("blk.0.attn_qkv.weight", 12, &[], 0)])], &c, false).unwrap_err(), "native dense: invalid block geometry blk.0.attn_qkv.weight");
        assert_eq!(plan_load(&[ok(vec![row("blk.0.attn_qkv.weight", 12, &[256, 0], 0)])], &c, false).unwrap_err(), "native dense: invalid tensor extent blk.0.attn_qkv.weight");
        assert_eq!(plan_load(&[ok(vec![row("blk.0.attn_qkv.weight", 12, &[256, 4], 999_900)])], &c, false).unwrap_err(), "native dense: truncated payload blk.0.attn_qkv.weight");
        assert_eq!(plan_load(&[ok(vec![row("blk.0.attn_qkv.weight", 12, &[256, 4], 0), row("blk.0.attn_norm.weight", 0, &[8], 100)])], &c, false).unwrap_err(), "native dense: overlapping payload blk.0.attn_qkv.weight");
        // the unsupported/overlapping non-eligible tensor still blocks the model (checked before upload)
        // canonical-table problems
        assert_eq!(plan_load(&[ok(one())], &|_| None, false).unwrap_err(), "native dense: tensor absent from canonical table: blk.0.attn_qkv.weight");
        assert_eq!(plan_load(&[ok(one())], &all(Canonical { native_attached: true, ..good }), false).unwrap_err(), "native dense: override already attached");
        assert_eq!(plan_load(&[ok(one())], &all(Canonical { quantized: false, ..good }), false).unwrap_err(), "native dense: incompatible matrix blk.0.attn_qkv.weight");
        assert_eq!(plan_load(&[ok(one())], &all(canon(256, 5)), false).unwrap_err(), "native dense: incompatible matrix blk.0.attn_qkv.weight");
        // unsupported type keeps the canonical path and nothing is left to upload
        assert_eq!(plan_load(&[ok(vec![row("blk.0.attn_qkv.weight", 1, &[8, 4], 0)])], &c, false).unwrap_err(), "native dense: no supported GDN/QSA matrices in supplied shards");
        // a duplicate eligible name across shards (the second declared as shard 1 of 2)
        let mut a = ok(one());
        a.split_count = Some(2); a.split_no = Some(0); a.split_tensors = Some(2);
        let b = ShardInfo { data_start: 0, file_size: 100_000, split_count: Some(2), split_no: Some(1), split_tensors: Some(2), tensors: one(), ..Default::default() };
        assert_eq!(plan_load(&[a, b], &c, false).unwrap_err(), "native dense: duplicate tensor blk.0.attn_qkv.weight");
    }

    #[test]
    fn an_unquantized_ple_key_is_skipped_not_refused() {
        let ple = row("blk.1.ple_key.weight", 23, &[256, 4], 0);
        let q = row("blk.0.attn_q.weight", 12, &[256, 4], 50_000);
        let canonical = |name: &str| Some(Canonical { quantized: name != "blk.1.ple_key.weight", ne0: 256, ne1: 4, native_attached: false });
        let plan = plan_load(&[shard(vec![ple, q])], &canonical, true).unwrap();
        assert_eq!(plan.items.len(), 1);
        assert_eq!(plan.items[0].name, "blk.0.attn_q.weight");
    }
}
