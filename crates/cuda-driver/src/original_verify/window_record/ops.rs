use crate::Result;

/// Rows `[begin, end)` of one split-window group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub begin: usize,
    pub end: usize,
    pub group: usize,
}
impl Rows {
    pub fn len(&self) -> usize {
        self.end - self.begin
    }
    pub fn is_empty(&self) -> bool {
        self.end == self.begin
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HcHalf {
    /// `hc_attn_*`: reads the residual before the mixer.
    Attention,
    /// `hc_ffn_*`: reads after the mixer's write was folded in.
    Ffn,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantSource {
    /// `mixed_` (the hc read output).
    Mixed,
    /// GDN `y_` (the gated delta-net output norm).
    GdnY,
    /// QSA gated attention `attn32_`.
    Attention,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    GdnQkv,
    GdnGate,
    GdnOut,
    QsaK,
    QsaV,
    QsaQ,
    QsaOut,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertTier {
    /// Experts resident in the VRAM tier (`p_ptr`, `p_start`, `p_counts`).
    Vram,
    /// The PCIe share, staged by DMA, a copy kernel or read mapped (`p_ptr2`...).
    Pcie,
}

/// One producer per Strata call of `record_window`. Implementations enqueue onto the actual capture stream of the
/// T-window graph; they may refuse (fail closed) but must never substitute different arithmetic.
pub trait WindowOps {
    /// Embedding gather of the staged tokens broadcast to the hc streams.
    fn embed(&mut self) -> Result<()>;
    /// `gpu_stamp` (STRATA_VERIFY_PROFILE); the recorder calls it for group 0 only.
    fn stamp(&mut self, layer: usize, stage: usize) -> Result<()>;
    /// Layer 1 PLE block per token: pending write, `ple_block`, history advance, snapshot.
    fn ple_layer1(&mut self, rows: Rows) -> Result<()>;
    /// Fused hyper-connection read. `apply` folds the previous layer's pending write.
    fn hc_read(&mut self, layer: usize, half: HcHalf, apply: bool, rows: Rows) -> Result<()>;
    fn quantize_q8_1(&mut self, layer: usize, source: QuantSource, rows: Rows) -> Result<()>;
    fn mmvq(&mut self, layer: usize, projection: Projection, rows: Rows) -> Result<()>;
    // ---- GDN (journal-owned conv / alpha-beta / recurrence)
    fn gdn_conv(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn gdn_alpha_beta(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn gdn_recurrence(&mut self, layer: usize, rows: Rows) -> Result<()>;
    // ---- QSA (`batched` = STRATA_DEC_BATCH && n > 1 && native QSA/RoPE && !kv_q4)
    fn qsa_index_k(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    fn qsa_k_norm_rope(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    fn qsa_tail_snapshot(&mut self, layer: usize) -> Result<()>;
    fn qsa_kv_append(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn qsa_indexer_append(&mut self, layer: usize, rows: Rows) -> Result<()>;
    /// q/gate split + q norm + RoPE.
    fn qsa_q_path(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    /// indexer query projection + norm + RoPE.
    fn qsa_index_q_path(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    fn qsa_block_scores_topk(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn qsa_kv_resolve(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn qsa_decode_attention(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn qsa_gate(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    // ---- FFN
    /// Router logits + top-10 (multi-row only when `batched`).
    fn router(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    /// Group doorbell: publishes the layer's mixed/ids/weights to the mapped rows.
    fn doorbell(&mut self, rows: Rows) -> Result<()>;
    fn shared_expert(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    /// Activation quantization consumed by the routed experts (nat q8_1 / S2 q8_0 scaled).
    fn quantize_expert_input(&mut self, layer: usize, rows: Rows) -> Result<()>;
    // ---- post
    /// `wait_flag_ge(flag A, ring)` then the mapped plan block copy.
    fn wait_plan(&mut self, ring: u32, rows: Rows) -> Result<()>;
    fn expert_groups(&mut self, layer: usize, rows: Rows, tier: ExpertTier) -> Result<()>;
    fn wait_copies(&mut self, ring: u32) -> Result<()>;
    /// `pcie_mode == 2`: stage the PCIe blobs with a copy kernel and rebase pointers.
    fn pcie_stage(&mut self, layer: usize, rows: Rows) -> Result<()>;
    fn wait_cpu(&mut self, ring: u32) -> Result<()>;
    /// Only the CPU rows cross PCIe when `dec_batch`.
    fn copy_cpu_rows(&mut self, rows: Rows, only_cpu_hits: bool) -> Result<()>;
    fn hit_add(&mut self, rows: Rows) -> Result<()>;
    fn combine(&mut self, layer: usize, rows: Rows, batched: bool) -> Result<()>;
    fn layers(&self) -> usize; // trunk layers of the model
    /// The final layer's residual write per token (no control vector).
    fn final_write(&mut self, rows: Rows) -> Result<()>;
    /// `output_hc_*` mixing per token, then quantize ALL T, MMVQ ALL T, greedy argmax.
    fn head(&mut self, rows: usize) -> Result<()>;
}
