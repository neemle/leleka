//! Admission checks and the scratch lease of the retained attention -> FFN handoff (moved out of the parent file by
//! STRA-338).

use super::{
    Cell, Context, DenseWeightCache, DetachedGrRead, Error, GrPhase, GrRole, GrScratch, InjectedResidual, ModelBinding,
    QwenStepTxn, READ_DEVICE_BYTES, Rc, ReadCandidate, RefMut, ResidualReady, Result, TokenLayer, admit_budget,
    diagnose, read_cached_cuda, validate_layer, validate_streams, validate_values,
};

pub(super) fn check_retained_origin(
    binding: &ModelBinding,
    ready: &ResidualReady,
    (block, block_identity): (&[f32], TokenLayer),
    txn: &QwenStepTxn,
) -> Result<()> {
    txn.validate_binding(&binding.identity())?;
    ready.validate_origin(&binding.identity(), GrRole::Attention(ready.identity.layer().get()))?;
    ready.identity.validate(txn.token(), txn.position(), ready.identity.layer())?;
    if ready.identity != block_identity {
        return Err(Error::IdentityMismatch);
    }
    validate_streams(&ready.streams)?;
    validate_values(block, 2560)?;
    validate_values(&ready.inject, 4)
}

// The retained context, its transport flag and the exclusive actor scratch, claimed for this one handoff.
pub(super) fn lease_retained_scratch<'cache, 'ctx>(
    binding: &ModelBinding,
    read: &DetachedGrRead,
    txn: &QwenStepTxn,
    cache: &'cache DenseWeightCache<'ctx>,
) -> Result<(&'ctx Context<'ctx>, RefMut<'cache, GrScratch<'ctx>>)> {
    let ready = read.ready();
    let context = cache.retained_context(binding, txn.cuda_context()?)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    read.validate_retained_transport(&failed)?;
    let scratch = cache.gr_scratch(binding, context)?;
    check_scratch_owner(&scratch, context, (ready, &failed))?;
    // Preserve admission reserve; all eleven actor buffers are eager.
    admit_budget(context, 40960 + 10240 + 16)?;
    read.claim_retained_handoff(&failed)?;
    Ok((context, scratch))
}

// The scratch is eager on this context and belongs to the handoff's binding and transport flag.
fn check_scratch_owner(
    scratch: &GrScratch<'_>,
    context: &Context<'_>,
    (ready, failed): (&ResidualReady, &Rc<Cell<bool>>),
) -> Result<()> {
    scratch.buffer(context)?;
    if !scratch.binding.matches(&ready.binding) || !Rc::ptr_eq(&scratch.failed, failed) {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}

pub(super) fn check_retained_actual(
    binding: &ModelBinding,
    actual: &InjectedResidual,
    transaction: &Rc<()>,
    txn: &mut QwenStepTxn,
) -> Result<()> {
    if !Rc::ptr_eq(transaction, &txn.residual_handoff_owner()?) {
        return Err(Error::IdentityMismatch);
    }
    let identity = actual.identity;
    let layer = identity.layer();
    actual.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
    identity.validate(txn.token(), txn.position(), layer)?;
    txn.validate_binding(&binding.identity())?;
    validate_layer(layer, binding.layer_count())?;
    diagnose(GrPhase::Inputs, validate_streams(actual.streams()))
}

pub(super) fn admit_retained_read<'ctx>(
    binding: &ModelBinding,
    scratch: &GrScratch<'ctx>,
    txn: &QwenStepTxn,
    cache: &DenseWeightCache<'ctx>,
) -> Result<&'ctx Context<'ctx>> {
    let context = cache.retained_context(binding, txn.cuda_context()?)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    if !scratch.binding.matches(&binding.identity()) || !Rc::ptr_eq(&scratch.failed, &failed) {
        return Err(Error::IdentityMismatch);
    }
    scratch.buffer(context)?;
    admit_budget(context, READ_DEVICE_BYTES)?;
    Ok(context)
}

pub(super) fn read_retained_candidate(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'_>,
    context: &Context<'_>,
    role: GrRole,
    scratch: &GrScratch<'_>,
) -> Result<ReadCandidate> {
    let resident = cache.gr(binding, role)?;
    let weights = &resident.weights;
    if !weights.matches(&binding.identity(), role) {
        return Err(Error::IdentityMismatch);
    }
    let gpu = cache.gr_buffers(resident)?;
    // EXACT qualified norm/projection/Silu/gate/mix/finite-mask math. The
    // scratch already contains this producer: intentionally no write/H2D.
    read_cached_cuda(context, weights.epsilon(), weights.inject().is_some(), scratch, gpu)
}
