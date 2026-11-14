//! Closed target verification prerequisite. This is not a serving selector.
//! The caller must rewind speculative draft work and genuinely warm the
//! current committed source before staging this window. No future origin.
use super::{
    ChunkMoePolicy, DenseWeightCache, Error, KarPleCache, ModelBinding, MoeWeightCache, OutputStage,
    PrefillChunkInputs, PrefillChunkPlan, QwenChunkTxn, QwenForward, QwenSession, Result, Stage, TargetStepProduct,
    TokenId,
};
use crate::qwen_forward::{
    mtp::{self, MtpChunkStage, MtpSession},
    session::chunk::{ChunkRowResidual, VerifiedDraftPublication, VerifiedTargetPrefix},
};

pub(in crate::qwen_forward) struct PreparedMtpTargetWindow<'session, 'driver> {
    txn: QwenChunkTxn<'session, 'driver>,
    prefix: VerifiedTargetPrefix,
}
struct ReadyVerifiedDraft<'draft, 'binding> {
    stage: MtpChunkStage<'draft>,
    binding: &'binding ModelBinding,
    start: u64,
    count: usize,
    warmed: usize,
}
/// The weight caches a joint publication warms the draft against: the MoE cache always, the dense cache
/// only when the target window leased a device GDN state that must be sealed.
pub(in crate::qwen_forward) struct WindowCaches<'a, 'moe, 'dense> {
    pub(in crate::qwen_forward) moe: &'a MoeWeightCache<'moe>,
    pub(in crate::qwen_forward) dense: Option<&'a DenseWeightCache<'dense>>,
}
/// The draft chunk stage being warmed together with the MoE cache its rows run against.
struct DraftWarmup<'a, 'stage, 'cache> {
    stage: &'a mut MtpChunkStage<'stage>,
    cache: &'a MoeWeightCache<'cache>,
}
impl VerifiedDraftPublication for ReadyVerifiedDraft<'_, '_> {
    fn validate(&self, txn: &QwenChunkTxn<'_, '_>, prefix: &VerifiedTargetPrefix) -> Result<()> {
        txn.validate_verified_prefix(prefix)?;
        if self.start != txn.start_position()
            || self.count != prefix.count()
            || self.warmed.checked_add(1) != Some(self.count)
        {
            return Err(Error::IdentityMismatch);
        }
        let end = self.start.checked_add(self.warmed as u64).ok_or(Error::Overflow)?;
        self.stage.validate_completed(self.binding, txn.original_session()?, end)
    }
    fn publish(self) {
        self.stage.publish();
    }
}
impl<'session, 'driver> PreparedMtpTargetWindow<'session, 'driver> {
    pub(in crate::qwen_forward) fn accepted_rows(&self) -> usize {
        self.prefix.count()
    }

    /// Real causal catchup for only the accepted rows. The last accepted
    /// residual is returned as the next current source; its draft warm belongs
    /// to the following window. Tail draft states are never computed/published.
    pub(in crate::qwen_forward) fn publish_joint(
        self,
        binding: &ModelBinding,
        draft: &mut MtpSession,
        cache: &MoeWeightCache<'_>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<TargetStepProduct> {
        self.publish_joint_with_gdn_replay(binding, draft, WindowCaches { moe: cache, dense: None }, cancelled)
    }
    pub(in crate::qwen_forward) fn publish_joint_with_gdn_replay(
        mut self,
        binding: &ModelBinding,
        draft: &mut MtpSession,
        caches: WindowCaches<'_, '_, '_>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<TargetStepProduct> {
        self.txn.validate_verified_prefix(&self.prefix)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        self.seal_leased_gdn(binding, caches.dense, &mut cancelled)?;
        let start = self.txn.start_position();
        let count = self.prefix.count();
        let rows = self.copy_accepted_rows(count)?;
        // The existing stage validates actual draft KV/window/epoch/owner and
        // requires genuine draft.next_position == actual target chunk start.
        let mut stage = draft.stage_chunk(binding, &self.txn)?;
        let warmup = DraftWarmup { stage: &mut stage, cache: caches.moe };
        self.warm_accepted_rows(binding, warmup, &rows, &mut cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let ready = ReadyVerifiedDraft { stage, binding, start, count, warmed: rows.len() };
        self.txn.publish_verified_joint(self.prefix, ready)?.into_target_product().ok_or(Error::IdentityMismatch)
    }
    fn seal_leased_gdn(
        &mut self,
        binding: &ModelBinding,
        dense: Option<&DenseWeightCache<'_>>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        if self.txn.device_gdn_lease()?.is_some() {
            let dense = dense.ok_or(Error::IdentityMismatch)?;
            self.txn.seal_device_gdn_prefix(binding, dense, &self.prefix, cancelled)?;
        }
        Ok(())
    }
    fn copy_accepted_rows(&self, count: usize) -> Result<Vec<ChunkRowResidual>> {
        let mut rows = Vec::new();
        rows.try_reserve_exact(count - 1).map_err(|_| Error::InputAllocation)?;
        rows.extend(self.txn.rows().iter().take(count - 1).cloned());
        if rows.len().checked_add(1) != Some(count) {
            return Err(Error::IdentityMismatch);
        }
        Ok(rows)
    }
    fn warm_accepted_rows(
        &mut self,
        binding: &ModelBinding,
        warmup: DraftWarmup<'_, '_, '_>,
        rows: &[ChunkRowResidual],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let start = self.txn.start_position();
        for (index, row) in rows.iter().enumerate() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let (_, position, next, _) = self.txn.validate_row(row)?;
            if position.get() != start.checked_add(index as u64).ok_or(Error::Overflow)? || next.is_none() {
                return Err(Error::IdentityMismatch);
            }
            mtp::warm_chunk_row(binding, &mut self.txn, row, warmup.stage, warmup.cache)?;
        }
        Ok(())
    }
}
/// The target step a verification window continues from, and the end-of-sequence token that closes it.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct VerificationSource<'a> {
    pub(in crate::qwen_forward) product: &'a TargetStepProduct,
    pub(in crate::qwen_forward) eos: Option<TokenId>,
}
/// The borrowed inputs of the verification chunk that the session, caches and cancel hook do not carry.
pub(in crate::qwen_forward) struct VerificationChunk<'a, 'o, 'p, 'd> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) source: VerificationSource<'a>,
    pub(in crate::qwen_forward) proposals: &'a [TokenId],
    pub(in crate::qwen_forward) output: &'a OutputStage<'o, 'p>,
    pub(in crate::qwen_forward) dense_cache: &'a DenseWeightCache<'d>,
    pub(in crate::qwen_forward) host_remaining: usize,
}
// Descending bounded admission, never a numeric/identity/poison retry.
fn legal_target_rows(limit: usize, mut preflight: impl FnMut(usize) -> Result<()>) -> Result<usize> {
    if !(1..=4).contains(&limit) {
        return Err(Error::InvalidDimension);
    }
    let mut refusal = Error::InputAllocation;
    for count in (1..=limit.min(3)).rev() {
        match preflight(count) {
            Ok(()) => return Ok(count),
            Err(error @ (Error::InputAllocation | Error::InvalidPosition)) => refusal = error,
            Err(error) => return Err(error),
        }
    }
    Err(refusal)
}

impl QwenForward {
    pub(in crate::qwen_forward) fn mtp_target_window_capacity(
        binding: &ModelBinding,
        source: VerificationSource<'_>,
        target: &QwenSession<'_>,
        limit: usize,
        host_remaining: usize,
    ) -> Result<usize> {
        QwenChunkTxn::validate_verification_source(binding, source.product, source.eos, target)?;
        legal_target_rows(limit, |rows| QwenChunkTxn::preflight_mtp_verification(target, binding, rows, host_remaining))
    }

    fn admit_mtp_window(
        seed: TokenId,
        proposals: &[TokenId],
        moe_cache: &MoeWeightCache<'_>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        if !(1..=4).contains(&proposals.len())
            || proposals.first().copied() != Some(seed)
            || !moe_cache.requires_iq3_mmq_admission()
        {
            return Err(Error::IdentityMismatch);
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        Ok(())
    }
    fn prepare_verification_chunk<'session, 'driver>(
        inputs: VerificationChunk<'_, '_, '_, '_>,
        session: &'session mut QwenSession<'driver>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<QwenChunkTxn<'session, 'driver>> {
        let chunk_inputs = PrefillChunkInputs {
            binding: inputs.binding,
            tokens: inputs.proposals,
            known_next: None,
            output: inputs.output,
            kar_cache,
            dense_cache: inputs.dense_cache,
            host_remaining: inputs.host_remaining,
        };
        let plan = PrefillChunkPlan::new(ChunkMoePolicy::ExperimentalMtpVerification, true);
        Self::prefill_chunk_planned(chunk_inputs, session, moe_cache, cancelled, plan)
    }
    /// Explicit source-only candidate. Preserves Native/scalar MTP/defaults.
    /// Existing Q6/MoE/GR batching survives; GDN uses unchanged scalar pending
    /// producers here so every possible accepted prefix has actual state.
    pub(in crate::qwen_forward) fn prepare_mtp_target_window<'session, 'driver>(
        inputs: VerificationChunk<'_, '_, '_, '_>,
        session: &'session mut QwenSession<'driver>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<PreparedMtpTargetWindow<'session, 'driver>> {
        let (binding, source, proposals) = (inputs.binding, inputs.source, inputs.proposals);
        let seed = QwenChunkTxn::validate_verification_source(binding, source.product, source.eos, session)?;
        Self::admit_mtp_window(seed, proposals, moe_cache, &mut cancelled)?;
        // Refuse the complete journal charge before cache/provider growth.
        QwenChunkTxn::preflight_mtp_verification(session, binding, proposals.len(), inputs.host_remaining)?;
        let txn = Self::prepare_verification_chunk(inputs, session, kar_cache, moe_cache, &mut cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let prefix = txn.select_verified_prefix(binding, source.product, source.eos)?;
        Ok(PreparedMtpTargetWindow { txn, prefix })
    }
}

#[cfg(test)]
mod caller_admission_tests {
    use super::*;
    #[test]
    fn legal_capacity_drops_only_bounded_allocation_or_position_refusal() {
        let mut attempts = Vec::new();
        assert_eq!(
            legal_target_rows(4, |rows| {
                attempts.push(rows);
                if rows == 3 { Err(Error::InputAllocation) } else { Ok(()) }
            }),
            Ok(2)
        );
        assert_eq!(attempts, [3, 2]);
        assert_eq!(legal_target_rows(3, |rows| { if rows > 1 { Err(Error::InvalidPosition) } else { Ok(()) } }), Ok(1));
        assert_eq!(legal_target_rows(0, |_| panic!("invalid limit must not preflight")), Err(Error::InvalidDimension));
        for error in [Error::CudaExecution, Error::IdentityMismatch, Error::NonFinite, Error::Overflow] {
            let mut calls = 0;
            assert_eq!(
                legal_target_rows(4, |_| {
                    calls += 1;
                    Err(error)
                }),
                Err(error)
            );
            assert_eq!(calls, 1);
        }
        assert_eq!(legal_target_rows(3, |_| Err(Error::InputAllocation)), Err(Error::InputAllocation));
    }
}
