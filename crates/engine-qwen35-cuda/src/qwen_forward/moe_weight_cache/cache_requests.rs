//! The request objects the encoded-weight cache serves: which MTP step, which shared tail, which source matrix.
use crate::model_binding::weight_binding::{ModelBinding, MoeExpertWeights, MoeWeightDescriptor};
use crate::qwen_forward::contract::TokenLayer;
use crate::qwen_forward::mtp::{DenseKv, MtpFrame};
use crate::qwen_forward::session::QwenSession;
use leleka_cuda_driver::{Context, DeviceBuffer};

/// Where and under which draft frame one fixed MTP step runs: the model binding, the device context, the session
/// and the frame, all of which the cache admits together before it touches a weight.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct MtpStepSite<'a, 'c, 's> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) context: &'a Context<'c>,
    pub(in crate::qwen_forward) session: &'a QwenSession<'s>,
    pub(in crate::qwen_forward) frame: &'a MtpFrame,
}

/// The cache-owned expert bank and the four dense shared-expert matrices a fixed MTP step is checked against.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct FixedMtpWeights<'a, 'k> {
    pub(in crate::qwen_forward) bank: &'a DeviceBuffer<'k>,
    pub(in crate::qwen_forward) shared: [&'a DeviceBuffer<'k>; 4],
}

/// The mixed hidden row of an MTP step and the ten routed expert ids and router weights it was routed to.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct MtpExpertPicks<'a> {
    pub(in crate::qwen_forward) mixed: &'a [f32],
    pub(in crate::qwen_forward) ids: [u32; 10],
    pub(in crate::qwen_forward) weights: [f32; 10],
}

/// The draft KV step waiting to be prepared and attended: its dense KV, frame, binding and device context.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct PendingMtpKv<'a, 'c> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) context: &'a Context<'c>,
    pub(in crate::qwen_forward) next: &'a DenseKv,
    pub(in crate::qwen_forward) frame: &'a MtpFrame,
}

/// The row whose target shared-expert tail is composed: its expert weights and its token/layer identity.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct SharedTailRow<'a> {
    pub(in crate::qwen_forward) weights: &'a MoeExpertWeights,
    pub(in crate::qwen_forward) identity: TokenLayer,
}

/// What one MMQ chunk is admitted for: its row count, the Gate/Up/Down descriptors of each row and whether it is
/// the original prompt operator.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct MmqChunkRequest<'a> {
    pub(in crate::qwen_forward) row_count: usize,
    pub(in crate::qwen_forward) triplets: &'a [[MoeWeightDescriptor; 3]],
    pub(in crate::qwen_forward) original_prompt: bool,
}

/// Which matrix of the routed source scope is read: the group member and the matrix role.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct SourceMatrix {
    pub(in crate::qwen_forward) member: usize,
    pub(in crate::qwen_forward) role: crate::model_binding::weight_binding::MoeMatrixRole,
}

/// Which layer's shared weights are lent and how many transient bytes must still fit while they are lent.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct SharedWeightsRequest {
    pub(in crate::qwen_forward) layer: crate::qwen_forward::contract::LayerId,
    pub(in crate::qwen_forward) transient_bytes: usize,
}
