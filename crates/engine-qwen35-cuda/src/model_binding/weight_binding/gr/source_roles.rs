//! The layer tensors whose shards a load checks, for a file that keeps its matrices apart and for one that fuses hc
//! down with inject, GDN qkv with the gate and beta with alpha.

use super::super::{BoundLayerKind, LayerRole};

/// The roles every layer has regardless of its kind.
const SHARED: [LayerRole; 9] = [
    LayerRole::FfnGateInp,
    LayerRole::HcAttnNorm,
    LayerRole::HcAttnDown,
    LayerRole::HcAttnUp,
    LayerRole::HcAttnInject,
    LayerRole::HcFfnNorm,
    LayerRole::HcFfnDown,
    LayerRole::HcFfnUp,
    LayerRole::HcFfnInject,
];
const SHARED_FUSED: [LayerRole; 7] = [
    LayerRole::FfnGateInp,
    LayerRole::HcAttnNorm,
    LayerRole::HcAttnDownInject,
    LayerRole::HcAttnUp,
    LayerRole::HcFfnNorm,
    LayerRole::HcFfnDownInject,
    LayerRole::HcFfnUp,
];
const GDN: [LayerRole; 9] = [
    LayerRole::AttnQkv,
    LayerRole::AttnGate,
    LayerRole::SsmAlpha,
    LayerRole::SsmBeta,
    LayerRole::SsmOut,
    LayerRole::SsmConv1d,
    LayerRole::SsmA,
    LayerRole::SsmDtBias,
    LayerRole::SsmNorm,
];
const GDN_FUSED: [LayerRole; 7] = [
    LayerRole::AttnQkvGate,
    LayerRole::SsmBetaAlpha,
    LayerRole::SsmOut,
    LayerRole::SsmConv1d,
    LayerRole::SsmA,
    LayerRole::SsmDtBias,
    LayerRole::SsmNorm,
];
const QSA: [LayerRole; 10] = [
    LayerRole::AttnQ,
    LayerRole::AttnK,
    LayerRole::AttnV,
    LayerRole::AttnOutput,
    LayerRole::IndexerQProj,
    LayerRole::IndexerKProj,
    LayerRole::AttnQNorm,
    LayerRole::AttnKNorm,
    LayerRole::IndexerQNorm,
    LayerRole::IndexerKNorm,
];

pub(super) fn shared_layer_roles(fused: bool) -> &'static [LayerRole] {
    if fused { &SHARED_FUSED } else { &SHARED }
}

/// The roles specific to the layer kind. The files that fuse hc down and inject also fuse the GDN pairs.
pub(super) fn layer_source_roles(kind: BoundLayerKind, fused: bool) -> &'static [LayerRole] {
    match kind {
        BoundLayerKind::Gdn if fused => &GDN_FUSED,
        BoundLayerKind::Gdn => &GDN,
        BoundLayerKind::Qsa => &QSA,
    }
}
