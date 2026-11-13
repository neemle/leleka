//! Methods of `TensorTable`: `add`, `add_rows`, `add_layer`, `assign_offsets`.
//! Functions: `geometry`, `byte_len`, `logical_indexes`, `index`. Defines `Row`, `TensorTable`.

use super::{BTreeMap, FORMATS, Summary, TensorIndex, TensorInfo};

pub fn geometry(kind: u32) -> (u64, u64) {
    let &(_, elements, bytes) = FORMATS.iter().find(|x| x.0 == kind).unwrap();
    (elements, bytes)
}

pub fn byte_len(kind: u32, dims: &[u64]) -> u64 {
    let (elements, bytes) = geometry(kind);
    assert_eq!(dims[0] % elements, 0);
    (dims[0] / elements) * bytes * dims[1..].iter().product::<u64>()
}

/// (name, dimensions, required kind) of one tensor; no required kind picks a packed kind from the shape.
type Row = (&'static str, &'static [u64], Option<u32>);

const GLOBAL_ROWS: [Row; 5] = [
    ("token_embd.weight", &[2560, 248320], None),
    ("output.weight", &[2560, 248320], None),
    ("output_hc_down.weight", &[10240, 320], None),
    ("output_hc_norm.weight", &[10240], Some(0)),
    ("output_hc_up.weight", &[320, 10240], None),
];

const COMMON_LAYER_ROWS: [Row; 16] = [
    ("hc_attn_down.weight", &[10240, 320], None),
    ("hc_ffn_down.weight", &[10240, 320], None),
    ("hc_attn_up.weight", &[320, 10240], None),
    ("hc_ffn_up.weight", &[320, 10240], None),
    ("hc_attn_inject.weight", &[10240, 4], None),
    ("hc_ffn_inject.weight", &[10240, 4], None),
    ("hc_attn_norm.weight", &[10240], Some(0)),
    ("hc_ffn_norm.weight", &[10240], Some(0)),
    ("ffn_gate_inp.weight", &[2560, 512], Some(30)),
    ("ffn_gate_inp_shexp.weight", &[2560], Some(30)),
    ("ffn_gate_shexp.weight", &[2560, 640], None),
    ("ffn_up_shexp.weight", &[2560, 640], None),
    ("ffn_down_shexp.weight", &[640, 2560], None),
    ("ffn_gate_exps.weight", &[2560, 640, 512], None),
    ("ffn_up_exps.weight", &[2560, 640, 512], None),
    ("ffn_down_exps.weight", &[640, 2560, 512], None),
];

const ATTENTION_LAYER_ROWS: [Row; 10] = [
    ("attn_q.weight", &[2560, 12288], None),
    ("attn_k.weight", &[2560, 512], None),
    ("attn_v.weight", &[2560, 512], None),
    ("attn_output.weight", &[6144, 2560], None),
    ("attn_q_norm.weight", &[256], Some(0)),
    ("attn_k_norm.weight", &[256], Some(0)),
    ("indexer.q_proj.weight", &[2560, 512], None),
    ("indexer.k_proj.weight", &[2560, 128], None),
    ("indexer.q_norm.weight", &[128], Some(0)),
    ("indexer.k_norm.weight", &[128], Some(0)),
];

const LINEAR_LAYER_ROWS: [Row; 9] = [
    ("attn_qkv.weight", &[2560, 10240], None),
    ("attn_gate.weight", &[2560, 6144], None),
    ("ssm_out.weight", &[6144, 2560], None),
    ("ssm_conv1d.weight", &[4, 10240], Some(1)),
    ("ssm_alpha.weight", &[2560, 48], None),
    ("ssm_beta.weight", &[2560, 48], None),
    ("ssm_a", &[48], Some(0)),
    ("ssm_dt.bias", &[48], Some(0)),
    ("ssm_norm.weight", &[128], Some(0)),
];

const PLE_LAYER_ROWS: [Row; 6] = [
    ("ple_conv1d.weight", &[4, 10240], Some(1)),
    ("ple_key.weight", &[2560, 10240], Some(30)),
    ("ple_norm_conv.weight", &[10240], Some(0)),
    ("ple_norm_key.weight", &[10240], Some(0)),
    ("ple_norm_query.weight", &[10240], Some(0)),
    ("ple_value.weight", &[2560, 2560], Some(30)),
];

/// The tensors of shard 0 in table order; a kind that is not required cycles through the packed kinds.
struct TensorTable {
    tensors: Vec<TensorInfo>,
    next_kind: std::array::IntoIter<u32, 8>,
}

impl TensorTable {
    fn add(&mut self, name: String, dims: &[u64], required: Option<u32>) {
        let kind = required.unwrap_or_else(|| {
            if dims[0].is_multiple_of(256) {
                self.next_kind.next().unwrap_or(22)
            } else if dims[0].is_multiple_of(32) {
                20
            } else {
                1
            }
        });
        self.tensors.push(TensorInfo { name, dimensions: dims.to_vec(), kind, offset: 0, bytes: byte_len(kind, dims) });
    }

    /// Adds `rows`, named `blk.<layer>.<name>` when a layer is given.
    fn add_rows(&mut self, layer: Option<usize>, rows: &[Row]) {
        for &(name, dims, required) in rows {
            let name = layer.map_or_else(|| name.to_owned(), |layer| format!("blk.{layer}.{name}"));
            self.add(name, dims, required);
        }
    }

    fn add_layer(&mut self, layer: usize) {
        self.add_rows(Some(layer), &COMMON_LAYER_ROWS);
        let rows: &[Row] = if layer % 4 == 3 { &ATTENTION_LAYER_ROWS } else { &LINEAR_LAYER_ROWS };
        self.add_rows(Some(layer), rows);
        if layer == 1 {
            self.add_rows(Some(layer), &PLE_LAYER_ROWS);
        }
    }

    /// Payload offsets: 32-byte aligned, contiguous after the previous tensor.
    fn assign_offsets(&mut self) {
        let mut offset = 0u64;
        for tensor in &mut self.tensors {
            offset = offset.div_ceil(32) * 32;
            tensor.offset = offset;
            offset += tensor.bytes;
        }
        assert!(offset + 4096 < 54_817_524_224);
    }
}

/// Actual dimensions, synthetic packed kinds/ranges. No private inventory payload.
pub fn logical_indexes() -> [TensorIndex; 2] {
    let mut table = TensorTable { tensors: Vec::new(), next_kind: [8, 12, 13, 14, 18, 21, 23, 42].into_iter() };
    table.add_rows(None, &GLOBAL_ROWS);
    for layer in 0..48 {
        table.add_layer(layer);
    }
    assert_eq!(table.tensors.len(), 1223);
    table.assign_offsets();
    let per_layer = TensorInfo {
        name: "per_layer_token_embd.weight".to_owned(),
        dimensions: vec![160, 320001536],
        kind: 20,
        offset: 0,
        bytes: 28_800_138_240,
    };
    [index(0, table.tensors, 4096, 54_817_524_224), index(1, vec![per_layer], 192, 28_800_138_432)]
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
            architecture: if shard == 0 { Some("qwen4exp".to_owned()) } else { None },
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
