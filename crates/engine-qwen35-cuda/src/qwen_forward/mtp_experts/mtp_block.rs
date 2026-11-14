//! Entry of the draft MoE block: `MtpExpertStage::run` routes the mixed row and composes the routed and shared
//! experts into a pending `MtpBlock`. All fixed dense roles are admitted before the first model row or CUDA call. The
//! composed device products live only in the current frame-bound invocation, so none escapes to a later draft
//! position or rollback epoch.

use super::mtp_expert_transport::SelectedRoute;
use super::{
    Bound, Cell, Context, DEVICE_PEAK, DeviceBuffer, Error, ExpertWeights, FF, K, ModelBinding, MoeWeightCache,
    MtpBlock, MtpExpertStage, MtpFrame, MtpKind, MtpMlpReady, MtpRole, N, QwenSession, Rc, Result, Stage,
    binding_error, driver_error, mtp_expert_transport, preflight, project, route, validate_values,
};

impl MtpBlock {
    pub(in super::super) fn frame(&self) -> &MtpFrame {
        &self.frame
    }
    pub(in super::super) fn output(&self) -> &[f32] {
        &self.output
    }
}
impl MtpExpertStage {
    pub(in super::super) fn run(
        binding: &ModelBinding,
        input: &MtpMlpReady,
        session: &QwenSession<'_>,
        cache: &MoeWeightCache<'_>,
        failed: Rc<Cell<bool>>,
    ) -> Result<MtpBlock> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Moe);
        let result = Self::run_checked(binding, input, session, cache, &failed);
        if matches!(result, Err(Error::CudaExecution)) {
            failed.set(true);
        }
        if failed.get() {
            cache.note_transport_failure();
        }
        result
    }
    pub(super) fn run_checked(
        binding: &ModelBinding,
        input: &MtpMlpReady,
        session: &QwenSession<'_>,
        cache: &MoeWeightCache<'_>,
        failed: &Rc<Cell<bool>>,
    ) -> Result<MtpBlock> {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        admit_input(binding, input, session)?;
        let context = session.mtp_context()?;
        preflight(context, DEVICE_PEAK)?;
        let (ids, weights) = route_mixed(context, binding, input, cache)?;
        let call = Bound { context, binding, session, cache };
        let output = compose_bound(call, input, ids, weights, Rc::clone(failed))?;
        validate_values(&output, N)?;
        input.frame().validate(binding, session)?;
        Ok(MtpBlock { frame: input.frame().clone(), output })
    }
}
pub(super) fn admit_input(binding: &ModelBinding, input: &MtpMlpReady, session: &QwenSession<'_>) -> Result<()> {
    input.frame().validate(binding, session)?;
    validate_values(input.mixed(), N)?;
    validate_values(input.streams(), 4 * N)?;
    validate_values(input.inject(), 4)?;
    let pack = binding.mtp_weights().map_err(binding_error)?;
    // Admit all fixed dense roles before the first model row or CUDA call.
    for (role, expected) in [
        (MtpRole::Router, (MtpKind::Bf16, 512, N)),
        (MtpRole::SharedGate, (MtpKind::Q8_0, FF, N)),
        (MtpRole::SharedUp, (MtpKind::Q8_0, FF, N)),
        (MtpRole::SharedDown, (MtpKind::Q8_0, N, FF)),
        (MtpRole::SharedScalar, (MtpKind::Bf16, 1, N)),
    ] {
        if pack.dense_shape(binding, role).map_err(binding_error)? != expected {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(())
}
pub(super) fn route_mixed(
    context: &Context<'_>,
    binding: &ModelBinding,
    input: &MtpMlpReady,
    cache: &MoeWeightCache<'_>,
) -> Result<([u32; K], [f32; K])> {
    let logits = project(context, binding, MtpRole::Router, input.mixed(), cache)?;
    validate_values(&logits, 512)?;
    route(context, &logits)
}
impl<'a, 'k> Bound<'a, '_, '_, 'k> {
    pub(super) fn admit(&self, frame: &MtpFrame) -> Result<()> {
        frame.validate(self.binding, self.session)?;
        if !std::ptr::eq(self.context, self.session.mtp_context()?) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn matrix(&self, role: MtpRole, expected: (MtpKind, usize, usize)) -> Result<&'a DeviceBuffer<'k>> {
        let (kind, rows, columns, weights) = self.cache.mtp_matrix(self.binding, self.context, role)?;
        if (kind, rows, columns) != expected {
            return Err(Error::InvalidDimension);
        }
        Ok(weights)
    }
    pub(super) fn weights(&self) -> Result<ExpertWeights<'a, 'k>> {
        self.cache.validate(self.binding, self.context)?;
        let bank = self.cache.mtp_bank(self.binding, self.context)?;
        let shared = [
            self.matrix(MtpRole::SharedGate, (MtpKind::Q8_0, FF, N))?,
            self.matrix(MtpRole::SharedUp, (MtpKind::Q8_0, FF, N))?,
            self.matrix(MtpRole::SharedDown, (MtpKind::Q8_0, N, FF))?,
            self.matrix(MtpRole::SharedScalar, (MtpKind::Bf16, 1, N))?,
        ];
        Ok(ExpertWeights { bank, shared })
    }
    pub(super) fn compose(
        &self,
        input: &MtpMlpReady,
        weights: ExpertWeights<'_, '_>,
        picks: ([u32; K], [f32; K]),
        failed: Rc<Cell<bool>>,
    ) -> Result<Box<[f32]>> {
        let frame = input.frame();
        let (ids, route_weights) = picks;
        let ExpertWeights { bank, shared } = weights;
        if self.cache.requires_iq3_mmq_admission() {
            let (binding, context, session) = (self.binding, self.context, self.session);
            let cache = self.cache;
            let site = crate::qwen_forward::moe_weight_cache::MtpStepSite { binding, context, session, frame };
            let weights = crate::qwen_forward::moe_weight_cache::FixedMtpWeights { bank, shared };
            let picks = crate::qwen_forward::moe_weight_cache::MtpExpertPicks {
                mixed: input.mixed(),
                ids,
                weights: route_weights,
            };
            cache.compose_fixed_mtp_experts(site, weights, picks, failed)
        } else {
            let route = SelectedRoute { ids, weights: route_weights };
            mtp_expert_transport::compose(self.context, ExpertWeights { bank, shared }, input.mixed(), route, failed)
        }
    }
}
pub(super) fn compose_bound(
    call: Bound<'_, '_, '_, '_>,
    input: &MtpMlpReady,
    ids: [u32; K],
    weights: [f32; K],
    failed: Rc<Cell<bool>>,
) -> Result<Box<[f32]>> {
    // Only this current frame-bound invocation can supply the numeric helper.
    // No device product escapes to a later draft position or rollback epoch.
    let (binding, session) = (call.binding, call.session);
    let frame = input.frame().clone();
    call.admit(&frame)?;
    let values = call.compose(input, call.weights()?, (ids, weights), failed)?;
    frame.validate(binding, session)?;
    if !frame.same(input.frame()) {
        return Err(Error::IdentityMismatch);
    }
    Ok(values)
}
pub(super) fn moe_driver_error(error: leleka_cuda_driver::Error) -> Error {
    match driver_error(error) {
        Error::Unsupported(_) => Error::Unsupported(Stage::MoeExpert),
        other => other,
    }
}
pub(super) fn validate_route(ids: [i32; K], weights: &[f32]) -> Result<[u32; K]> {
    validate_values(weights, K)?;
    let mut result = [0u32; K];
    for (slot, id) in ids.into_iter().enumerate() {
        let id = u32::try_from(id).map_err(|_| Error::InvalidExpert)?;
        if id >= 512 || result[..slot].contains(&id) {
            return Err(Error::InvalidExpert);
        }
        if !(0.0..=1.0).contains(&weights[slot]) {
            return Err(Error::NonFinite);
        }
        result[slot] = id;
    }
    Ok(result)
}
