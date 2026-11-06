//! Moved out of the parent module by STRA-338: fn geometry, fn byte_len, fn logical_indexes, fn index.

#[allow(unused_imports)]
use super::*;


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
