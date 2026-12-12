//! Model-lifetime immutable MTP allocations. Cached CUDA graphs own real Rc
//! allocations, so a per-call matrix borrow can never outlive its weight bank.
use super::super::output_native::OriginalMtpNativeHead;
use super::{
    BindingIdentity, Cell, Context, Dense, DeviceBuffer, Error, ModelBinding, MoeWeightCache, MtpKind, MtpRole, Rc,
    Result, binding_error, driver_error,
};
use crate::model_binding::weight_binding::{rt_dense_name, rt_dense_roles, rt_dense_shape};
#[cfg(test)]
use leleka_cuda_driver::DraftShape;
#[derive(Clone)]
struct RetainedDense<'ctx> {
    role: MtpRole,
    kind: MtpKind,
    rows: usize,
    columns: usize,
    buffer: Rc<DeviceBuffer<'ctx>>,
}
/// Where the immutable roles came from. `Pinned` is the digest-frozen pack
/// owned by the binding; `RtDirectory` is the Original-literal `--mtp DIR`
/// load (`Context::original_mtp_rt_bank`), whose bytes are already resident and
/// whose kinds/shapes were matched to the role contract at construction.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WeightSource {
    Pinned,
    RtDirectory,
}
/// The native MTP head and the optional gathered draft-vocabulary head that the full forward chooses between.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct MtpHeadSources<'a, 'ctx> {
    pub(in crate::qwen_forward) native: &'a OriginalMtpNativeHead<'ctx>,
    pub(in crate::qwen_forward) draft: Option<&'a leleka_cuda_driver::OriginalMtpDraftHead<'ctx>>,
}

/// Clones share the same device allocations (`Rc`); no buffer is duplicated.
#[derive(Clone)]
pub(in crate::qwen_forward) struct RetainedOriginalMtpWeights<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    dense: Vec<RetainedDense<'ctx>>,
    experts: Rc<DeviceBuffer<'ctx>>,
    source: WeightSource,
    /// `dense.bin` length and the device bytes this owner's load itself placed
    /// (0 for the pinned pack, whose bytes the MoE cache already charged).
    dense_file_bytes: u64,
    loaded_bytes: u64,
    /// Indexed RT tensors no role consumes (the optional indexer tensors, or
    /// extras). Original keeps the whole `dense.bin` resident, so they stay
    /// owned here for the life of the bank rather than being released early.
    extras: Vec<Rc<DeviceBuffer<'ctx>>>,
}
/// What `MoeWeightCache::share_rt_mtp_dense` did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(in crate::qwen_forward) struct MtpDenseShare {
    /// Roles whose pinned-pack copy was proven byte-equal to the RT bank's and replaced by it.
    pub(in crate::qwen_forward) shared: usize,
    /// Roles left as they were (not in the RT bank, or a different shape or different bytes).
    pub(in crate::qwen_forward) kept: usize,
    /// Roles found different from the RT bank's copy although the shape matches (a subset of `kept`; 0 expected).
    pub(in crate::qwen_forward) differing: usize,
    /// Device bytes the replaced buffers gave back.
    pub(in crate::qwen_forward) released_bytes: usize,
}

/// Role order of `OriginalMtpRetainedFullWeights::retain` (driver `FULL_EXTENTS`;
/// consumed by `plan`/`mlp_gr`/`final_gr`), i.e. mtp.cpp `record_forward(full)`:
/// 0 q_proj, 1 q_norm, 2 o_proj, 3..6 the MLP hyper-connection (hc_norm, down,
/// up, block_inject), 7 router, 8 shared gate, 9 shared up, 10 shared down,
/// 11 shared-expert gate scalar, 12..14 the final mixer (hc_norm, down, up).
/// The attention hyper-connection is the prefix's. Several of these have equal
/// byte extents (gate/up/down, the two hyper-connections), so the driver's
/// extent and alias checks cannot catch a permutation: the order is pinned here.
const FULL_FORWARD_ROLES: [MtpRole; 15] = [
    MtpRole::QueryProjection,
    MtpRole::QueryNorm,
    MtpRole::AttentionOutput,
    MtpRole::FfnNorm,
    MtpRole::FfnDown,
    MtpRole::FfnUp,
    MtpRole::FfnInject,
    MtpRole::Router,
    MtpRole::SharedGate,
    MtpRole::SharedUp,
    MtpRole::SharedDown,
    MtpRole::SharedScalar,
    MtpRole::FinalNorm,
    MtpRole::FinalDown,
    MtpRole::FinalUp,
];

#[cfg(test)]
mod rt_contract_tests {
    use super::*;
    use leleka_cuda_driver::OriginalMtpTensorKind as K;

    #[test]
    fn bank_kinds_map_one_to_one_and_q2_is_never_a_dense_kind() {
        assert!(matches!(rt_kind(MtpKind::Q8_0), Ok(K::Q8_0)));
        assert!(matches!(rt_kind(MtpKind::Bf16), Ok(K::Bf16)));
        assert!(matches!(rt_kind(MtpKind::F32), Ok(K::F32)));
        assert_eq!(rt_kind(MtpKind::Q2_0).err(), Some(Error::InvalidDimension));
    }

    /// mtp.cpp record_forward(full) tensor names, in the driver's role order.
    #[test]
    fn full_forward_role_order_matches_mtp_cpp_tensor_names() {
        let names: Vec<&str> = FULL_FORWARD_ROLES.iter().map(|role| rt_dense_name(*role).unwrap()).collect();
        assert_eq!(
            names,
            [
                "self_attn.q_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.o_proj.weight",
                "mlp_hyper_connection.hc_norm.weight",
                "mlp_hyper_connection.input_mix_weight_down.weight",
                "mlp_hyper_connection.input_mix_weight_up.weight",
                "mlp_hyper_connection.block_inject_weight.weight",
                "mlp.gate.weight",
                "mlp.shared_expert.gate_proj.weight",
                "mlp.shared_expert.up_proj.weight",
                "mlp.shared_expert.down_proj.weight",
                "mlp.shared_expert_gate.weight",
                "hyper_connection_mixer.hc_norm.weight",
                "hyper_connection_mixer.input_mix_weight_down.weight",
                "hyper_connection_mixer.input_mix_weight_up.weight",
            ]
        );
    }

    /// The driver sizes its full-forward retention from the same shape; these are the Flash-Next extents it had before.
    #[test]
    fn flash_next_full_forward_shapes_are_the_pinned_extents() {
        let shapes = FULL_FORWARD_ROLES.map(|role| rt_dense_shape(DraftShape::FLASH_NEXT, role).unwrap());
        let (q8, f32, bf16) = (MtpKind::Q8_0, MtpKind::F32, MtpKind::Bf16);
        let attention = [(q8, 12288, 2560), (f32, 1, 256), (q8, 2560, 6144)];
        let hyper = [(f32, 1, 10240), (bf16, 320, 10240), (bf16, 10240, 320)];
        let experts = [(bf16, 512, 2560), (q8, 640, 2560), (q8, 640, 2560), (q8, 2560, 640), (bf16, 1, 2560)];
        assert_eq!(shapes[..3], attention);
        assert_eq!(shapes[3..6], hyper);
        assert_eq!(shapes[6], (bf16, 4, 10240));
        assert_eq!(shapes[7..12], experts);
        assert_eq!(shapes[12..], hyper);
    }

    #[test]
    fn every_contract_role_has_a_unique_rt_name_kind_and_shape() {
        let roles = rt_dense_roles();
        assert_eq!(roles.len(), 26);
        let mut names = Vec::new();
        for role in roles {
            let name = rt_dense_name(role).unwrap();
            for shape in [DraftShape::FLASH_NEXT, DraftShape::QWEN4_35B] {
                let (kind, rows, columns) = rt_dense_shape(shape, role).unwrap();
                assert!(rt_kind(kind).is_ok() && rows > 0 && columns > 0, "{name}");
            }
            names.push(name);
        }
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 26);
    }
}

#[cfg(test)]
mod share_tests {
    use super::*;
    #[test]
    fn dense_copies_merge_only_when_kind_shape_and_every_byte_agree() {
        let a = [1u8, 2, 3, 4];
        assert!(dense_copies_equal((MtpKind::Q8_0, 2, 2, &a), (MtpKind::Q8_0, 2, 2, &[1, 2, 3, 4])));
        assert!(!dense_copies_equal((MtpKind::Q8_0, 2, 2, &a), (MtpKind::Q8_0, 2, 2, &[1, 2, 3, 5])), "one byte");
        assert!(!dense_copies_equal((MtpKind::Q8_0, 2, 2, &a), (MtpKind::Bf16, 2, 2, &a)), "kind");
        assert!(!dense_copies_equal((MtpKind::Q8_0, 2, 2, &a), (MtpKind::Q8_0, 1, 4, &a)), "shape");
        assert!(!dense_copies_equal((MtpKind::Q8_0, 2, 2, &a), (MtpKind::Q8_0, 2, 2, &a[..3])), "length");
    }
}

mod dense_copies_equal;
#[cfg(test)]
use dense_copies_equal::dense_copies_equal;
mod retained_original_mtp_weights;
#[cfg(test)]
use retained_original_mtp_weights::rt_kind;
