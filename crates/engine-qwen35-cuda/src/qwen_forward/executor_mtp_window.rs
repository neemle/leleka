//! Closed target verification prerequisite. This is not a serving selector.
//! The caller must rewind speculative draft work and genuinely warm the
//! current committed source before staging this window. No future origin.
use super::*;
use crate::qwen_forward::{
    mtp::{self, MtpChunkStage, MtpSession},
    session::chunk::{VerifiedDraftPublication, VerifiedTargetPrefix},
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
impl VerifiedDraftPublication for ReadyVerifiedDraft<'_, '_> {
    fn validate(&self, txn: &QwenChunkTxn<'_, '_>, prefix: &VerifiedTargetPrefix) -> Result<()> {
        txn.validate_verified_prefix(prefix)?;
        if self.start != txn.start_position()
            || self.count != prefix.count()
            || self.warmed.checked_add(1) != Some(self.count)
        {
            return Err(Error::IdentityMismatch);
        }
        let end = self
            .start
            .checked_add(self.warmed as u64)
            .ok_or(Error::Overflow)?;
        self.stage
            .validate_completed(self.binding, txn.original_session()?, end)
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
        self, binding:&ModelBinding, draft:&mut MtpSession, cache:&MoeWeightCache<'_>, cancelled:impl FnMut()->bool,
    )->Result<TargetStepProduct>{
        self.publish_joint_with_gdn_replay(binding,draft,cache,None,cancelled)
    }
    pub(in crate::qwen_forward) fn publish_joint_with_gdn_replay(
        mut self,
        binding: &ModelBinding,
        draft: &mut MtpSession,
        cache: &MoeWeightCache<'_>,
        dense: Option<&DenseWeightCache<'_>>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<TargetStepProduct> {
        self.txn.validate_verified_prefix(&self.prefix)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        if self.txn.device_gdn_lease()?.is_some() {
            let dense=dense.ok_or(Error::IdentityMismatch)?;
            self.txn.seal_device_gdn_prefix(binding,dense,&self.prefix,&mut cancelled)?;
        }
        let start = self.txn.start_position();
        let count = self.prefix.count();
        let mut rows = Vec::new();
        rows.try_reserve_exact(count - 1)
            .map_err(|_| Error::InputAllocation)?;
        rows.extend(self.txn.rows().iter().take(count - 1).cloned());
        if rows.len().checked_add(1) != Some(count) {
            return Err(Error::IdentityMismatch);
        }
        // The existing stage validates actual draft KV/window/epoch/owner and
        // requires genuine draft.next_position == actual target chunk start.
        let mut stage = draft.stage_chunk(binding, &self.txn)?;
        for (index, row) in rows.iter().enumerate() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let (_, position, next, _) = self.txn.validate_row(row)?;
            if position.get() != start.checked_add(index as u64).ok_or(Error::Overflow)?
                || next.is_none()
            {
                return Err(Error::IdentityMismatch);
            }
            mtp::warm_chunk_row(binding, &mut self.txn, row, &mut stage, cache)?;
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let ready = ReadyVerifiedDraft {
            stage,
            binding,
            start,
            count,
            warmed: rows.len(),
        };
        self.txn
            .publish_verified_joint(self.prefix, ready)?
            .into_target_product()
            .ok_or(Error::IdentityMismatch)
    }
}
// Descending bounded admission, never a numeric/identity/poison retry.
fn legal_target_rows(
    limit: usize,
    mut preflight: impl FnMut(usize) -> Result<()>,
) -> Result<usize> {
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
        source: &TargetStepProduct,
        eos: Option<TokenId>,
        target: &QwenSession<'_>,
        limit: usize,
        host_remaining: usize,
    ) -> Result<usize> {
        QwenChunkTxn::validate_verification_source(binding, source, eos, target)?;
        legal_target_rows(limit, |rows| {
            QwenChunkTxn::preflight_mtp_verification(target, binding, rows, host_remaining)
        })
    }

    /// Explicit source-only candidate. Preserves Native/scalar MTP/defaults.
    /// Existing Q6/MoE/GR batching survives; GDN uses unchanged scalar pending
    /// producers here so every possible accepted prefix has actual state.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn prepare_mtp_target_window<'session, 'driver>(
        binding: &ModelBinding,
        source: &TargetStepProduct,
        proposals: &[TokenId],
        eos: Option<TokenId>,
        session: &'session mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        host_remaining: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<PreparedMtpTargetWindow<'session, 'driver>> {
        let seed = QwenChunkTxn::validate_verification_source(binding, source, eos, session)?;
        if !(1..=4).contains(&proposals.len())
            || proposals.first().copied() != Some(seed)
            || !moe_cache.requires_iq3_mmq_admission()
        {
            return Err(Error::IdentityMismatch);
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        // Refuse the complete journal charge before cache/provider growth.
        QwenChunkTxn::preflight_mtp_verification(
            session,
            binding,
            proposals.len(),
            host_remaining,
        )?;
        let txn = Self::prepare_prefill_chunk_with_policy_windowed(
            binding,
            proposals,
            None,
            session,
            output,
            kar_cache,
            moe_cache,
            dense_cache,
            host_remaining,
            &mut cancelled,
            ChunkMoePolicy::ExperimentalMtpVerification,
            true,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            None,
        )?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let prefix = txn.select_verified_prefix(binding, source, eos)?;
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
                if rows == 3 {
                    Err(Error::InputAllocation)
                } else {
                    Ok(())
                }
            }),
            Ok(2)
        );
        assert_eq!(attempts, [3, 2]);
        assert_eq!(
            legal_target_rows(3, |rows| {
                if rows > 1 {
                    Err(Error::InvalidPosition)
                } else {
                    Ok(())
                }
            }),
            Ok(1)
        );
        assert_eq!(
            legal_target_rows(0, |_| panic!("invalid limit must not preflight")),
            Err(Error::InvalidDimension)
        );
        for error in [
            Error::CudaExecution,
            Error::IdentityMismatch,
            Error::NonFinite,
            Error::Overflow,
        ] {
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
        assert_eq!(
            legal_target_rows(3, |_| Err(Error::InputAllocation)),
            Err(Error::InputAllocation)
        );
    }
}
