//! Methods of `Shared`: `step`, `window`. Methods of `Flow`: `open`. Functions: `position_at`, `admit_binding`.
//! Split out of `check_loaded` to keep its files under the line limit.

use super::{
    Dimension, Flow, ModelBinding, MoeWeightCache, MtpDecoder, MtpVerifiedWindow, MtpWindowError, MtpWindowSpec,
    Position, QwenForward, QwenSession, ROW_CAP, Rc, Report, Result, SNAPSHOT_CAP, Shared, TRANSACTION_CAP,
    TargetStepProduct, TokenId, VOCAB,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    AssertUnwindSafe, DenseWeightCache, DraftHeadOwners, Driver, Error, InheritedKarArchive, KarPleCache, KnownNext,
    MtpInput, MtpSession, OutputStage, PathBuf, PrefillStepProduct, Qwen4ExpArtifact, ReadyMtpChunk, RefCell,
    ResetReplaySnapshot, Stage, StepSessions, VerificationChunk, VerificationSource, VerifiedGgufFile, WindowCaches,
    flow,
};
use crate::qwen_forward::executor::{StepCaches, StepRequest};
use crate::qwen_forward::mtp_decode::{MtpWindowRequest, WindowOwners};

pub(super) fn position_at(position: u64) -> Position {
    Position::new(position, crate::qwen_forward::contract::position_dimension()).unwrap()
}
/// Ten complete snapshots + transaction peak and draft copies stay below
/// this explicit host cap; production transaction remains exactly512MiB.
pub(super) fn admit_binding(binding: &ModelBinding) {
    assert!(ROW_CAP.checked_mul(10).unwrap() + TRANSACTION_CAP + 4 * 1024 * 1024 <= SNAPSHOT_CAP);
    assert_eq!(binding.layer_count(), 48);
    let disposition = binding.ordered_layers().iter().fold((0, 0), |(g, q), d| match d.kind() {
        crate::model_binding::qwen4exp_input::BoundLayerKind::Gdn => (g + 1, q),
        crate::model_binding::qwen4exp_input::BoundLayerKind::Qsa => (g, q + 1),
    });
    assert_eq!(disposition, (36, 12));
}

impl Shared<'_, '_, '_, '_, '_> {
    pub(super) fn step<'ctx>(
        &mut self,
        target: &mut QwenSession<'ctx>,
        native: &mut MoeWeightCache<'ctx>,
        (token, position): (TokenId, u64),
    ) -> Result<TargetStepProduct> {
        let request = StepRequest { binding: self.binding, token, position: position_at(position) };
        let caches = StepCaches { kar: Some(&mut *self.kar), moe: Some(native), dense: Some(self.dense) };
        QwenForward::step_for_mtp_cached(request, target, self.output, caches)
    }
    pub(super) fn window<'ctx>(
        &mut self,
        decoder: &mut MtpDecoder,
        (target, cache): (&mut QwenSession<'ctx>, &mut MoeWeightCache<'ctx>),
        (source, spec): (TargetStepProduct, MtpWindowSpec),
        cancelled: impl FnMut() -> bool,
    ) -> std::result::Result<MtpVerifiedWindow, MtpWindowError> {
        let request = MtpWindowRequest { binding: self.binding, source, spec };
        let (output, dense_cache) = (self.output, self.dense);
        let owners = WindowOwners { target, output, kar_cache: Some(&mut *self.kar), cache, dense_cache };
        decoder.window(request, owners, cancelled)
    }
}

impl<'a, 'ctx, 'o, 'p, 'k, 'd> Flow<'a, 'ctx, 'o, 'p, 'k, 'd> {
    pub(super) fn open(
        shared: Shared<'a, 'o, 'p, 'k, 'd>,
        context: &'ctx Rc<leleka_cuda_driver::Context<'ctx>>,
        cache_slot: &'a mut Option<MoeWeightCache<'ctx>>,
    ) -> Self {
        let binding = shared.binding;
        let zero = TokenId::new(0, Dimension::new(VOCAB as u64).unwrap()).unwrap();
        let target = QwenSession::for_binding_on_shared_device(binding, Rc::clone(context));
        let fresh = target.test_reset_replay_snapshot(binding).unwrap();
        let mut report = Report::default();
        report.predicates.try_reserve_exact(40).unwrap();
        shared.output.test_reset_replay_record(true).unwrap();
        Self { shared, context, cache_slot, target, report, fresh, zero }
    }
}
