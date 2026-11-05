//! Moved out of the parent module by STRA-338: impl Operation.

#[allow(unused_imports)]
use super::*;


impl Operation {
    pub(in super::super) fn entry(self) -> &'static CStr {
        match self {
            Self::Down | Self::Up | Self::InjectProjection | Self::Bf16 => c"leleka_bf16_f32_mmvf",
            Self::Norm => c"leleka_gr_norm_f32",
            Self::DownSilu => c"leleka_gr_down_silu_hc_f32",
            Self::LayerGate => c"leleka_gr_gate_mean_layer_fused_f32",
            Self::FinalGate => c"leleka_gr_gate_mean_final_unfused_f32",
            Self::InjectResidual => c"leleka_gr_inject_residual_f32",
            Self::RouteTop10 => c"leleka_moe_route_top10",
            Self::GdnConv => c"leleka_gdn_conv_silu_f32",
            Self::GdnQk => c"leleka_gdn_qk_l2_f32",
            Self::GdnBeta => c"leleka_gdn_beta_sigmoid_f32",
            Self::GdnGate => c"leleka_gdn_gate_softplus_f32",
            Self::GdnStep => c"leleka_gdn_step_f32",
            Self::GdnOutNorm => c"leleka_gdn_out_norm_f32",
            Self::PleValue => c"leleka_ple_value_bf16_f32",
            Self::PleValueFull => c"leleka_ple_value_full_bf16_f32",
            Self::PleNorm => c"leleka_ple_grouped_norm_f32",
            Self::PleGate => c"leleka_ple_signed_gate_f32",
            Self::PleBroadcast => c"leleka_ple_broadcast_f32",
            Self::PleConv => c"leleka_ple_conv_history_f32",
            Self::PleResidual => c"leleka_ple_residual_f32",
            Self::MoeSwiglu => c"leleka_moe_swiglu_f32",
            Self::MoeSharedScalar => c"leleka_moe_shared_gate_f32_bf16",
            Self::MoeSharedScale => c"leleka_moe_scale_shared_f32",
            Self::MoeCombine => c"leleka_moe_combine_f32",
            Self::QsaSplit => c"leleka_qsa_split_q_gate",
            Self::QsaNormQ => c"leleka_qsa_norm_q",
            Self::QsaNormK => c"leleka_qsa_norm_k",
            Self::QsaNormIndexQ => c"leleka_qsa_norm_index_q",
            Self::QsaRopeQ => c"leleka_qsa_rope_q",
            Self::QsaRopeK => c"leleka_qsa_rope_k",
            Self::QsaRopeIndexQ => c"leleka_qsa_rope_index_q",
            Self::QsaIndexAppend => c"leleka_qsa_index_append",
            Self::QsaPackKv => c"leleka_qsa_pack_kv",
            Self::QsaBlockScores => c"leleka_qsa_block_scores",
            Self::QsaBlockTopk => c"leleka_qsa_block_topk",
            Self::QsaAttend => c"leleka_qsa_attend",
            Self::QsaGate => c"leleka_qsa_gate_f32",
            Self::KarPleScatter => c"leleka_kar_ple_scatter",
            Self::KarPleDecode => c"leleka_kar_ple_decode",
            Self::MtpEmbeddingNorm => c"leleka_mtp_embedding_norm_f32",
            Self::MtpHiddenNorm => c"leleka_mtp_hidden_norm_f32",
            Self::MtpBroadcast => c"leleka_mtp_broadcast_f32",
            Self::MtpDenseChunk => c"leleka_mtp_attn_chunk_f16",
            Self::MtpDenseMerge => c"leleka_mtp_attn_merge_f32",
            Self::MtpGrAttentionDown => c"leleka_mtp_gr_attention_down_f32_bf16",
            Self::MtpGrAttentionUp => c"leleka_mtp_gr_attention_up_f32_bf16",
            Self::MtpGrMlpDown => c"leleka_mtp_gr_mlp_down_f32_bf16",
            Self::MtpGrMlpUp => c"leleka_mtp_gr_mlp_up_f32_bf16",
            Self::MtpQuant2560 => c"leleka_mtp_quantize_scaled_2560",
            Self::MtpQuant640 => c"leleka_mtp_quantize_scaled_640",
            Self::MtpS2GateUp => c"leleka_mtp_s2_gate_up_tile",
            Self::MtpS2Down => c"leleka_mtp_s2_down_tile",
            Self::MtpS2Swiglu => c"leleka_mtp_swiglu_640",
            Self::MtpS2GateUpFull => c"leleka_mtp_s2_gate_up_full",
            Self::MtpS2DownFull => c"leleka_mtp_s2_down_full",
        }
    }
    pub(in super::super) fn layout(self) -> Layout {
        if matches!(self, Self::MtpS2GateUpFull | Self::MtpS2DownFull) {
            return mtp_s2_full_layout(self, 0).expect("fixed first expert geometry");
        }
        if let Some(layout) = mtp_extended_layout(self) {
            return layout;
        }
        if let Some(layout) = mtp_input_layout(self) {
            return layout;
        }
        if matches!(self, Self::MtpDenseChunk | Self::MtpDenseMerge) {
            return mtp_dense_layout(self, 0).expect("fixed minimum MTP dense geometry");
        }
        if matches!(self, Self::KarPleScatter | Self::KarPleDecode) {
            return kar_ple_layout(self, 1).expect("fixed minimum KAR PLE geometry");
        }
        if QSA_OPERATIONS.contains(&self) {
            return qsa_layout(self, u32::from(self == Self::QsaAttend))
                .expect("fixed minimum QSA geometry");
        }
        if let Some(layout) = moe_layout(self) {
            return layout;
        }
        if let Some(layout) = ple_layout(self) {
            return layout;
        }
        if let Some(layout) = gdn_layout(self) {
            return layout;
        }
        if self == Self::RouteTop10 {
            return Layout {
                bytes: [2048, 40, 40, 0, 0, 0, 0, 0, 0],
                align: [4; 9],
                count: 3,
                outputs: 6,
                rows: 512,
                columns: 1,
                grid: 1,
                grid_y: 1,
                shared_bytes: 0,
                integer: None,
                grid_z: 1,
                block: 32,
                block_y: 8,
                projection: false,
            };
        }
        match self {
            Self::Down => return bf16_layout(H, HC * N).expect("fixed down geometry"),
            Self::Up => return bf16_layout(HC * N, H).expect("fixed up geometry"),
            Self::InjectProjection => {
                return bf16_layout(HC, HC * N).expect("fixed inject geometry");
            }
            _ => (),
        }
        if self == Self::Bf16 {
            // Only a private CPU fixture uses this minimal layout. Public
            // BF16 calls always supply the fully checked actual dimensions.
            return bf16_layout(1, 2).expect("fixed minimal BF16 geometry");
        }
        // Native indices and geometry are bounded constants, never supplied by
        // a caller. Each projection uses W:u64,X:u64,Y:u64,M:u32,N:u32.
        // Other entries use their ordered buffer pointers, then epsilon only
        // for Norm; fixed N/HC/H live in the qualified executable contract.
        let (bytes, align, count, outputs, rows, columns, block) = match self {
            Self::MtpEmbeddingNorm
            | Self::MtpGrAttentionDown
            | Self::MtpGrAttentionUp
            | Self::MtpGrMlpDown
            | Self::MtpGrMlpUp
            | Self::MtpQuant2560
            | Self::MtpQuant640
            | Self::MtpS2GateUp
            | Self::MtpS2Down
            | Self::MtpS2Swiglu
            | Self::MtpS2GateUpFull
            | Self::MtpS2DownFull
            | Self::MtpHiddenNorm
            | Self::MtpBroadcast
            | Self::MtpDenseChunk
            | Self::MtpDenseMerge => unreachable!("fixed MTP geometry above"),
            Self::KarPleScatter | Self::KarPleDecode => unreachable!("KAR PLE geometry above"),
            Self::QsaSplit
            | Self::QsaNormQ
            | Self::QsaNormK
            | Self::QsaNormIndexQ
            | Self::QsaRopeQ
            | Self::QsaRopeK
            | Self::QsaRopeIndexQ
            | Self::QsaIndexAppend
            | Self::QsaPackKv
            | Self::QsaBlockScores
            | Self::QsaBlockTopk
            | Self::QsaAttend
            | Self::QsaGate => unreachable!("fixed QSA geometry above"),
            Self::Down | Self::Up | Self::InjectProjection => {
                unreachable!("checked fixed MMVF geometry above")
            }
            Self::Norm => (
                [4 * HC * N, 4 * HC * N, 4 * HC * N, 0],
                [4; 4],
                3,
                4,
                HC,
                N,
                1024,
            ),
            Self::DownSilu => ([4 * H, 4 * H, 0, 0], [4; 4], 2, 2, H, 1, 256),
            Self::LayerGate | Self::FinalGate => (
                [4 * HC * N, 4 * HC * N, 4 * HC * N, 4 * N],
                [4; 4],
                4,
                12,
                N,
                HC,
                256,
            ),
            Self::InjectResidual => (
                [4 * HC * N, 4 * N, 4 * HC, 4 * HC * N],
                [4; 4],
                4,
                8,
                HC * N,
                1,
                256,
            ),
            Self::Bf16 => unreachable!("minimal checked geometry above"),
            Self::RouteTop10 => unreachable!("fixed router geometry above"),
            Self::GdnConv
            | Self::GdnQk
            | Self::GdnBeta
            | Self::GdnGate
            | Self::GdnStep
            | Self::GdnOutNorm => unreachable!("fixed GDN geometry above"),
            Self::PleValue
            | Self::PleValueFull
            | Self::PleNorm
            | Self::PleGate
            | Self::PleBroadcast
            | Self::PleConv
            | Self::PleResidual => unreachable!("fixed PLE geometry above"),
            Self::MoeSwiglu | Self::MoeSharedScalar | Self::MoeSharedScale | Self::MoeCombine => {
                unreachable!("fixed MoE geometry above")
            }
        };
        let projection = matches!(self, Self::Down | Self::Up | Self::InjectProjection);
        let grid = if projection || self == Self::Norm {
            rows
        } else {
            rows.div_ceil(block)
        };
        let mut full_bytes = [0; 9];
        full_bytes[..4].copy_from_slice(&bytes);
        let mut full_align = [1; 9];
        full_align[..4].copy_from_slice(&align);
        Layout {
            bytes: full_bytes,
            align: full_align,
            count,
            outputs,
            rows: rows as u32,
            columns: columns as u32,
            grid: grid as u32,
            grid_y: 1,
            shared_bytes: 0,
            integer: None,
            grid_z: 1,
            block: block as u32,
            block_y: 1,
            projection,
        }
    }
}
