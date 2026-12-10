//! The speculative draft layer of a model: its widths, and the layout of the runtime pack the draft kernels read
//! (`dense.txt`, `dense.bin`, `experts.bin`), both derived from the model shape.

use crate::{geometry::Geometry, kernel_set};

/// Values of one Q2_0 block, and the bytes of its code and scale planes.
const Q2_VALUES: usize = 64;
const Q2_CODE_BYTES: usize = 16;
const Q2_SCALE_BYTES: usize = 2;
/// Every dense tensor of the pack starts on this boundary.
pub const DRAFT_DENSE_ALIGNMENT: usize = 256;
/// Dense tensors of a pack without the three indexer tensors, which the draft never reads.
pub const DRAFT_DENSE_TENSORS: usize = 26;

/// The widths of the draft layer, in the host's index type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftShape {
    /// Hidden width.
    pub n: usize,
    /// Hyper-connection streams per layer, and the low rank of their read.
    pub hc: usize,
    pub hc_lr: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub experts: usize,
    pub experts_used: usize,
    /// Feed-forward width of a routed expert and of the shared expert.
    pub ff: usize,
    pub shared_ff: usize,
    pub index_heads: usize,
    pub index_dim: usize,
}

impl DraftShape {
    pub const FLASH_NEXT: Self = Self::of(&kernel_set::FLASH_NEXT.geometry);
    pub const QWEN4_35B: Self = Self::of(&kernel_set::QWEN4_35B.geometry);

    pub const fn of(geometry: &Geometry) -> Self {
        Self {
            n: geometry.embedding_length as usize,
            hc: geometry.hc_count as usize,
            hc_lr: geometry.hc_low_rank as usize,
            heads: geometry.attention_heads as usize,
            kv_heads: geometry.attention_kv_heads as usize,
            head_dim: geometry.attention_head_dim as usize,
            experts: geometry.expert_count as usize,
            experts_used: geometry.experts_used as usize,
            ff: geometry.expert_feed_forward as usize,
            shared_ff: geometry.shared_feed_forward as usize,
            index_heads: geometry.indexer_heads as usize,
            index_dim: geometry.indexer_key_length as usize,
        }
    }
    /// Width of one layer's hyper-connection residual.
    pub const fn hc_width(&self) -> usize {
        self.hc * self.n
    }
    /// Width of the attention output of all heads.
    pub const fn attention_width(&self) -> usize {
        self.heads * self.head_dim
    }
    /// Rows of the query projection: the queries and the gate of every head.
    pub const fn query_rows(&self) -> usize {
        2 * self.attention_width()
    }
    /// Width of the keys (and of the values) of one cell.
    pub const fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// Query heads that share one key/value head.
    pub const fn heads_per_kv(&self) -> usize {
        self.heads / self.kv_heads
    }

    /// Code bytes of the interleaved gate/up rows: where the down codes of an expert blob start.
    pub const fn expert_down_codes_at(&self) -> usize {
        2 * self.ff * (self.n / Q2_VALUES) * Q2_CODE_BYTES
    }
    /// Where the scale plane of an expert blob starts (the gate/up scales).
    pub const fn expert_scales_at(&self) -> usize {
        self.expert_down_codes_at() + self.n * (self.ff / Q2_VALUES) * Q2_CODE_BYTES
    }
    /// Where the down scales of an expert blob start.
    pub const fn expert_down_scales_at(&self) -> usize {
        self.expert_scales_at() + 2 * self.ff * (self.n / Q2_VALUES) * Q2_SCALE_BYTES
    }
    /// Bytes of one routed expert in `experts.bin`.
    pub const fn expert_blob_bytes(&self) -> usize {
        self.expert_down_scales_at() + self.n * (self.ff / Q2_VALUES) * Q2_SCALE_BYTES
    }
    /// Bytes of `experts.bin`.
    pub const fn expert_bank_bytes(&self) -> usize {
        self.experts * self.expert_blob_bytes()
    }
}

/// How the values of one dense tensor of the pack are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftKind {
    Q8_0,
    Bf16,
    F32,
}

impl DraftKind {
    /// The kind column of `dense.txt`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }
    pub const fn row_bytes(self, columns: usize) -> usize {
        match self {
            Self::Q8_0 => columns / 32 * 34,
            Self::Bf16 => columns * 2,
            Self::F32 => columns * 4,
        }
    }
}

/// One dense tensor of the pack and its place in `dense.bin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftTensor {
    pub name: &'static str,
    pub kind: DraftKind,
    pub rows: usize,
    pub columns: usize,
    pub offset: usize,
}

impl DraftTensor {
    pub const fn bytes(&self) -> usize {
        self.rows * self.kind.row_bytes(self.columns)
    }
}

type Entry = (&'static str, DraftKind, usize, usize);

impl DraftShape {
    /// The dense tensors in the order the pack stores them; `indexer` adds the three tensors the draft never reads.
    pub fn dense_tensors(&self, indexer: bool) -> Vec<DraftTensor> {
        let mut entries = self.mixer_entries().to_vec();
        entries.extend(self.attention_hc_entries());
        entries.extend(self.shared_entries());
        entries.extend(self.ffn_hc_entries());
        if indexer {
            entries.extend(self.indexer_entries());
        }
        entries.extend(self.attention_entries());
        place(&entries)
    }
    /// Bytes of `dense.bin`: the end of its last tensor.
    pub fn dense_bytes(&self, indexer: bool) -> usize {
        self.dense_tensors(indexer).last().map_or(0, |last| last.offset + last.bytes())
    }
    fn mixer_entries(&self) -> [Entry; 5] {
        use DraftKind::{Bf16, F32, Q8_0};
        let (n, wide, lr) = (self.n, self.hc_width(), self.hc_lr);
        [
            ("fc_embedding.weight", Q8_0, n, n),
            ("fc_hidden.weight", Q8_0, n, n),
            ("hyper_connection_mixer.hc_norm.weight", F32, 1, wide),
            ("hyper_connection_mixer.input_mix_weight_down.weight", Bf16, lr, wide),
            ("hyper_connection_mixer.input_mix_weight_up.weight", Bf16, wide, lr),
        ]
    }
    fn attention_hc_entries(&self) -> [Entry; 4] {
        use DraftKind::{Bf16, F32};
        let (wide, lr) = (self.hc_width(), self.hc_lr);
        [
            ("attn_hyper_connection.block_inject_weight.weight", Bf16, self.hc, wide),
            ("attn_hyper_connection.hc_norm.weight", F32, 1, wide),
            ("attn_hyper_connection.input_mix_weight_down.weight", Bf16, lr, wide),
            ("attn_hyper_connection.input_mix_weight_up.weight", Bf16, wide, lr),
        ]
    }
    fn shared_entries(&self) -> [Entry; 5] {
        use DraftKind::{Bf16, Q8_0};
        let (n, shared) = (self.n, self.shared_ff);
        [
            ("mlp.gate.weight", Bf16, self.experts, n),
            ("mlp.shared_expert.down_proj.weight", Q8_0, n, shared),
            ("mlp.shared_expert.gate_proj.weight", Q8_0, shared, n),
            ("mlp.shared_expert.up_proj.weight", Q8_0, shared, n),
            ("mlp.shared_expert_gate.weight", Bf16, 1, n),
        ]
    }
    fn ffn_hc_entries(&self) -> [Entry; 4] {
        use DraftKind::{Bf16, F32};
        let (wide, lr) = (self.hc_width(), self.hc_lr);
        [
            ("mlp_hyper_connection.block_inject_weight.weight", Bf16, self.hc, wide),
            ("mlp_hyper_connection.hc_norm.weight", F32, 1, wide),
            ("mlp_hyper_connection.input_mix_weight_down.weight", Bf16, lr, wide),
            ("mlp_hyper_connection.input_mix_weight_up.weight", Bf16, wide, lr),
        ]
    }
    fn indexer_entries(&self) -> [Entry; 3] {
        use DraftKind::{F32, Q8_0};
        let rows = (self.index_heads + 1) * self.index_dim;
        [
            ("self_attn.indexer.index_qk_proj.weight", Q8_0, rows, self.n),
            ("self_attn.indexer.k_layernorm.weight", F32, 1, self.index_dim),
            ("self_attn.indexer.q_layernorm.weight", F32, 1, self.index_dim),
        ]
    }
    fn attention_entries(&self) -> [Entry; 8] {
        use DraftKind::{F32, Q8_0};
        let (n, kv, head) = (self.n, self.kv_width(), self.head_dim);
        [
            ("self_attn.k_norm.weight", F32, 1, head),
            ("self_attn.k_proj.weight", Q8_0, kv, n),
            ("self_attn.o_proj.weight", Q8_0, n, self.attention_width()),
            ("self_attn.q_norm.weight", F32, 1, head),
            ("self_attn.q_proj.weight", Q8_0, self.query_rows(), n),
            ("self_attn.v_proj.weight", Q8_0, kv, n),
            ("pre_fc_norm_embedding.weight", F32, 1, n),
            ("pre_fc_norm_hidden.weight", F32, 1, self.hc_width()),
        ]
    }
}

/// Gives every entry its aligned place, one after the other.
fn place(entries: &[Entry]) -> Vec<DraftTensor> {
    let mut end = 0usize;
    entries
        .iter()
        .map(|&(name, kind, rows, columns)| {
            let tensor = DraftTensor { name, kind, rows, columns, offset: end.next_multiple_of(DRAFT_DENSE_ALIGNMENT) };
            end = tensor.offset + tensor.bytes();
            tensor
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel_set::{FLASH_NEXT, QWEN4_35B};

    #[test]
    fn flash_next_has_the_sizes_of_its_shipped_pack() {
        let shape = DraftShape::of(&FLASH_NEXT.geometry);
        assert_eq!((shape.n, shape.hc_width(), shape.query_rows(), shape.kv_width()), (2560, 10_240, 12_288, 512));
        assert_eq!((shape.expert_down_codes_at(), shape.expert_scales_at()), (819_200, 1_228_800));
        assert_eq!((shape.expert_down_scales_at(), shape.expert_blob_bytes()), (1_331_200, 1_382_400));
        assert_eq!((shape.expert_bank_bytes(), shape.dense_bytes(true)), (707_788_800, 116_099_072));
        assert_eq!((shape.dense_tensors(true).len(), shape.dense_tensors(false).len()), (29, DRAFT_DENSE_TENSORS));
    }

    #[test]
    fn qwen4_35b_sizes_follow_its_shape() {
        let shape = DraftShape::of(&QWEN4_35B.geometry);
        assert_eq!((shape.n, shape.hc_width(), shape.query_rows(), shape.heads_per_kv()), (2048, 8192, 8192, 8));
        assert_eq!((shape.expert_blob_bytes(), shape.expert_bank_bytes()), (884_736, 226_492_416));
        let tensors = shape.dense_tensors(false);
        assert_eq!(tensors.len(), DRAFT_DENSE_TENSORS);
        assert!(tensors.iter().all(|t| t.offset % DRAFT_DENSE_ALIGNMENT == 0 && t.bytes() > 0));
    }
}
