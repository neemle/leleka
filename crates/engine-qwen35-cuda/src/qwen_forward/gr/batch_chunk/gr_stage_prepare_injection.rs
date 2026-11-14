//! Batch injection of GR: prepare the FFN-side detached reads of a chunk and inject each block output back into its
//! residual streams. Every read is checked against the transaction (binding, origin, position, finite witnesses).

use super::batch_inject::{device_inject, gather_batch};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::batch_inject::{finish_queued, queued_inject};
use super::{
    Context, DenseWeightCache, DetachedGrRead, Error, GrBatchRow, GrBatchScope, GrRead, GrRole, GrStage,
    InjectedResidual, ModelBinding, QwenStepTxn, ResidualReady, Result, TokenLayer, validate_streams, validate_values,
};

impl GrStage {
    pub(in crate::qwen_forward) fn prepare_detached_batch_injection(
        binding: &ModelBinding,
        owner: DetachedGrRead,
        block: &[f32],
        identity: TokenLayer,
        txn: &mut QwenStepTxn,
    ) -> Result<GrBatchRow> {
        let ready = owner.into_ffn_ready(binding, txn)?;
        if ready.identity != identity {
            return Err(Error::IdentityMismatch);
        }
        validate_values(block, 2560)?;
        let mut saved = Vec::new();
        saved.try_reserve_exact(2560).map_err(|_| Error::InputAllocation)?;
        saved.extend_from_slice(block);
        Ok(GrBatchRow { ready, block: saved.into_boxed_slice() })
    }
    pub(in crate::qwen_forward) fn prepare_batch_injection(
        binding: &ModelBinding,
        owner: GrRead<'_, '_>,
        block: &[f32],
        block_identity: TokenLayer,
        txn: &mut QwenStepTxn,
    ) -> Result<GrBatchRow> {
        if owner.injected {
            return Err(Error::IdentityMismatch);
        }
        check_batch_read(binding, &owner.ready, block, block_identity, txn)?;
        let context = txn.cuda_context()?;
        if let Some(scratch) = owner.scratch.as_ref() {
            if !scratch.binding.matches(&owner.ready.binding) {
                return Err(Error::IdentityMismatch);
            }
            scratch.buffer(context)?;
        }
        let mut saved = Vec::new();
        saved.try_reserve_exact(2560).map_err(|_| Error::InputAllocation)?;
        saved.extend_from_slice(block);
        // End the exclusive residual scratch lease. The immutable host ready
        // producer retains the exact original bytes for the batch injection.
        Ok(GrBatchRow { ready: owner.ready, block: saved.into_boxed_slice() })
    }
    pub(in crate::qwen_forward) fn inject_batch(
        binding: &ModelBinding,
        context: &Context<'_>,
        rows: Vec<GrBatchRow>,
        cache: &DenseWeightCache<'_>,
    ) -> Result<Vec<InjectedResidual>> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gr);
        let context = cache.retained_context(binding, context)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        if !(1..=64).contains(&rows.len()) {
            return Err(Error::InvalidDimension);
        }
        let operands = gather_batch(binding, &rows)?;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(values) = queued_inject(binding, context, cache, &failed, &operands)? {
            return finish_queued(binding, context, cache, rows, values);
        }
        device_inject(GrBatchScope { binding, cache, context }, &failed, rows, &operands)
    }
}

/// The genuine FFN read this transaction owns: binding, origin, position, matching block identity and finite values.
fn check_batch_read(
    binding: &ModelBinding,
    read: &ResidualReady,
    block: &[f32],
    block_identity: TokenLayer,
    txn: &QwenStepTxn,
) -> Result<()> {
    txn.validate_binding(&binding.identity())?;
    read.validate_origin(&binding.identity(), GrRole::Ffn(read.identity.layer().get()))?;
    read.identity.validate(txn.token(), txn.position(), read.identity.layer())?;
    if read.identity != block_identity {
        return Err(Error::IdentityMismatch);
    }
    validate_streams(&read.streams)?;
    validate_values(&read.inject, 4)?;
    validate_values(block, 2560)
}
