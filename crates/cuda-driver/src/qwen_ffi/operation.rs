//! Per-operation data of the Qwen kernels: the entry point name and the launch Layout of each Operation.
//! Layout selection delegates to the MTP, dense, KAR, QSA, MoE, PLE, GDN, router and elementwise families.

use super::{
    CStr, H, HC, Layout, N, Operation, QSA_OPERATIONS, bf16_layout, gdn_layout, kar_ple_layout, moe_layout,
    mtp_dense_layout, mtp_extended_layout, mtp_input_layout, mtp_s2_full_layout, ple_layout, qsa_layout,
};

impl Operation {
    /// The kernel entry point of an operation, found in the group that holds it.
    pub(in super::super) fn entry(self) -> &'static CStr {
        const GROUPS: [fn(Operation) -> Option<&'static CStr>; 7] = [
            Operation::entry_group_0,
            Operation::entry_group_1,
            Operation::entry_group_2,
            Operation::entry_group_3,
            Operation::entry_group_4,
            Operation::entry_group_5,
            Operation::entry_group_6,
        ];
        GROUPS.iter().find_map(|group| group(self)).expect("every operation has an entry point")
    }
    fn entry_group_0(self) -> Option<&'static CStr> {
        match self {
            Self::Down | Self::Up | Self::InjectProjection | Self::Bf16 => Some(c"leleka_bf16_f32_mmvf"),
            Self::Norm => Some(c"leleka_gr_norm_f32"),
            Self::DownSilu => Some(c"leleka_gr_down_silu_hc_f32"),
            Self::LayerGate => Some(c"leleka_gr_gate_mean_layer_fused_f32"),
            Self::FinalGate => Some(c"leleka_gr_gate_mean_final_unfused_f32"),
            Self::InjectResidual => Some(c"leleka_gr_inject_residual_f32"),
            Self::RouteTop10 => Some(c"leleka_moe_route_top10"),
            Self::GdnConv => Some(c"leleka_gdn_conv_silu_f32"),
            Self::GdnQk => Some(c"leleka_gdn_qk_l2_f32"),
            _ => None,
        }
    }
    fn entry_group_1(self) -> Option<&'static CStr> {
        match self {
            Self::GdnBeta => Some(c"leleka_gdn_beta_sigmoid_f32"),
            Self::GdnGate => Some(c"leleka_gdn_gate_softplus_f32"),
            Self::GdnStep => Some(c"leleka_gdn_step_f32"),
            Self::GdnOutNorm => Some(c"leleka_gdn_out_norm_f32"),
            Self::PleValue => Some(c"leleka_ple_value_bf16_f32"),
            Self::PleValueFull => Some(c"leleka_ple_value_full_bf16_f32"),
            Self::PleNorm => Some(c"leleka_ple_grouped_norm_f32"),
            Self::PleGate => Some(c"leleka_ple_signed_gate_f32"),
            Self::PleBroadcast => Some(c"leleka_ple_broadcast_f32"),
            _ => None,
        }
    }
    fn entry_group_2(self) -> Option<&'static CStr> {
        match self {
            Self::PleConv => Some(c"leleka_ple_conv_history_f32"),
            Self::PleResidual => Some(c"leleka_ple_residual_f32"),
            Self::MoeSwiglu => Some(c"leleka_moe_swiglu_f32"),
            Self::MoeSharedScalar => Some(c"leleka_moe_shared_gate_f32_bf16"),
            Self::MoeSharedScale => Some(c"leleka_moe_scale_shared_f32"),
            Self::MoeCombine => Some(c"leleka_moe_combine_f32"),
            Self::QsaSplit => Some(c"leleka_qsa_split_q_gate"),
            Self::QsaNormQ => Some(c"leleka_qsa_norm_q"),
            Self::QsaNormK => Some(c"leleka_qsa_norm_k"),
            _ => None,
        }
    }
    fn entry_group_3(self) -> Option<&'static CStr> {
        match self {
            Self::QsaNormIndexQ => Some(c"leleka_qsa_norm_index_q"),
            Self::QsaRopeQ => Some(c"leleka_qsa_rope_q"),
            Self::QsaRopeK => Some(c"leleka_qsa_rope_k"),
            Self::QsaRopeIndexQ => Some(c"leleka_qsa_rope_index_q"),
            Self::QsaIndexAppend => Some(c"leleka_qsa_index_append"),
            Self::QsaPackKv => Some(c"leleka_qsa_pack_kv"),
            Self::QsaBlockScores => Some(c"leleka_qsa_block_scores"),
            Self::QsaBlockTopk => Some(c"leleka_qsa_block_topk"),
            Self::QsaAttend => Some(c"leleka_qsa_attend"),
            _ => None,
        }
    }
    fn entry_group_4(self) -> Option<&'static CStr> {
        match self {
            Self::QsaGate => Some(c"leleka_qsa_gate_f32"),
            Self::KarPleScatter => Some(c"leleka_kar_ple_scatter"),
            Self::KarPleDecode => Some(c"leleka_kar_ple_decode"),
            Self::MtpEmbeddingNorm => Some(c"leleka_mtp_embedding_norm_f32"),
            Self::MtpHiddenNorm => Some(c"leleka_mtp_hidden_norm_f32"),
            Self::MtpBroadcast => Some(c"leleka_mtp_broadcast_f32"),
            Self::MtpDenseChunk => Some(c"leleka_mtp_attn_chunk_f16"),
            Self::MtpDenseMerge => Some(c"leleka_mtp_attn_merge_f32"),
            Self::MtpGrAttentionDown => Some(c"leleka_mtp_gr_attention_down_f32_bf16"),
            _ => None,
        }
    }
    fn entry_group_5(self) -> Option<&'static CStr> {
        match self {
            Self::MtpGrAttentionUp => Some(c"leleka_mtp_gr_attention_up_f32_bf16"),
            Self::MtpGrMlpDown => Some(c"leleka_mtp_gr_mlp_down_f32_bf16"),
            Self::MtpGrMlpUp => Some(c"leleka_mtp_gr_mlp_up_f32_bf16"),
            Self::MtpQuant2560 => Some(c"leleka_mtp_quantize_scaled_2560"),
            Self::MtpQuant640 => Some(c"leleka_mtp_quantize_scaled_640"),
            Self::MtpS2GateUp => Some(c"leleka_mtp_s2_gate_up_tile"),
            Self::MtpS2Down => Some(c"leleka_mtp_s2_down_tile"),
            Self::MtpS2Swiglu => Some(c"leleka_mtp_swiglu_640"),
            Self::MtpS2GateUpFull => Some(c"leleka_mtp_s2_gate_up_full"),
            _ => None,
        }
    }
    fn entry_group_6(self) -> Option<&'static CStr> {
        match self {
            Self::MtpS2DownFull => Some(c"leleka_mtp_s2_down_full"),
            _ => None,
        }
    }
    pub(in super::super) fn layout(self) -> Layout {
        match self.mtp_family_layout().or_else(|| self.other_family_layout()) {
            Some(layout) => layout,
            None => self.elementwise_layout(),
        }
    }
    /// The MTP, dense-attention and KAR PLE operations have fixed geometries of their own.
    fn mtp_family_layout(self) -> Option<Layout> {
        if matches!(self, Self::MtpS2GateUpFull | Self::MtpS2DownFull) {
            return Some(mtp_s2_full_layout(self, 0).expect("fixed first expert geometry"));
        }
        mtp_extended_layout(self).or_else(|| mtp_input_layout(self)).or_else(|| self.dense_kar_layout())
    }
    fn dense_kar_layout(self) -> Option<Layout> {
        if matches!(self, Self::MtpDenseChunk | Self::MtpDenseMerge) {
            return Some(mtp_dense_layout(self, 0).expect("fixed minimum MTP dense geometry"));
        }
        if matches!(self, Self::KarPleScatter | Self::KarPleDecode) {
            return Some(kar_ple_layout(self, 1).expect("fixed minimum KAR PLE geometry"));
        }
        None
    }
    /// The QSA, MoE, PLE, GDN, router and BF16 projection operations.
    fn other_family_layout(self) -> Option<Layout> {
        if QSA_OPERATIONS.contains(&self) {
            return Some(qsa_layout(self, u32::from(self == Self::QsaAttend)).expect("fixed minimum QSA geometry"));
        }
        moe_layout(self)
            .or_else(|| ple_layout(self))
            .or_else(|| gdn_layout(self))
            .or_else(|| self.router_projection_layout())
    }
    fn router_projection_layout(self) -> Option<Layout> {
        Some(match self {
            Self::RouteTop10 => router_layout(),
            Self::Down => bf16_layout(H, HC * N).expect("fixed down geometry"),
            Self::Up => bf16_layout(HC * N, H).expect("fixed up geometry"),
            Self::InjectProjection => bf16_layout(HC, HC * N).expect("fixed inject geometry"),
            // Only a private CPU fixture uses this minimal layout. Public
            // BF16 calls always supply the fully checked actual dimensions.
            Self::Bf16 => bf16_layout(1, 2).expect("fixed minimal BF16 geometry"),
            _ => return None,
        })
    }
    /// Native indices and geometry are bounded constants, never supplied by
    /// a caller. Each projection uses W:u64,X:u64,Y:u64,M:u32,N:u32.
    /// Other entries use their ordered buffer pointers, then epsilon only
    /// for Norm; fixed N/HC/H live in the qualified executable contract.
    fn elementwise_layout(self) -> Layout {
        let (bytes, align, count, outputs, rows, columns, block) = match self {
            Self::Norm => ([4 * HC * N, 4 * HC * N, 4 * HC * N, 0], [4; 4], 3, 4, HC, N, 1024),
            Self::DownSilu => ([4 * H, 4 * H, 0, 0], [4; 4], 2, 2, H, 1, 256),
            Self::LayerGate | Self::FinalGate => {
                ([4 * HC * N, 4 * HC * N, 4 * HC * N, 4 * N], [4; 4], 4, 12, N, HC, 256)
            }
            Self::InjectResidual => ([4 * HC * N, 4 * N, 4 * HC, 4 * HC * N], [4; 4], 4, 8, HC * N, 1, 256),
            _ => unreachable!("every other operation has a fixed geometry above"),
        };
        let grid = if self == Self::Norm { rows } else { rows.div_ceil(block) };
        let mut full_bytes = [0; 9];
        full_bytes[..4].copy_from_slice(&bytes);
        let mut full_align = [1; 9];
        full_align[..4].copy_from_slice(&align);
        Layout::flat(
            full_bytes,
            full_align,
            (count, outputs),
            (rows as u32, columns as u32),
            (grid as u32, block as u32),
        )
    }
}
/// The fixed router: logits, ids and weights.
fn router_layout() -> Layout {
    let flat = Layout::flat([2048, 40, 40, 0, 0, 0, 0, 0, 0], [4; 9], (3, 6), (512, 1), (1, 32));
    Layout { block_y: 8, ..flat }
}
