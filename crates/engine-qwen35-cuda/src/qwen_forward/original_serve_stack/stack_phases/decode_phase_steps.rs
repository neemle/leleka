//! The steps of `OriginalServeStack::decode_phase`: owner hand-over, PCIe mode, tier resources and refill queueing.
//! Each takes only the stack fields it touches, so the destructured borrows of `decode_phase` stay as they were.

use super::{
    AssembleFailure, AssembleInputs, CpuExpertPool, DecodeResources, DenseWeightCache, Error, ExpertBlobSizes,
    ExpertTierConfig, GpuExpertPool, ModelBinding, MoeWeightCache, OriginalExpertCache, OriginalPromptExecutor,
    OriginalServeSettings, OriginalSpecController, QwenSession, ResidencyState, Result, ServeFailure, SpecError,
    StackConfig, assemble_with_window_fallback, disassemble, failure, operator_line, operator_text,
    original_serve_residency, profile,
};
use leleka_cuda_driver::{OriginalQsaMappedJournal, OriginalQsaResidentIndex};

pub(super) type QsaOwners<'ctx> = [Option<(OriginalQsaResidentIndex<'ctx>, OriginalQsaMappedJournal<'ctx>)>; 48];

/// The executor, binding, dense cache and session the physical QSA owners go back to when a decode phase ends.
pub(super) struct QsaOwnerHome<'a, 'ctx> {
    pub(super) executor: &'a mut OriginalPromptExecutor<'ctx>,
    pub(super) binding: &'a ModelBinding,
    pub(super) dense: &'a DenseWeightCache<'ctx>,
    pub(super) session: &'a mut QwenSession<'ctx>,
}
impl<'ctx> QsaOwnerHome<'_, 'ctx> {
    /// Hands the owners back to the executor at the session's lineage.
    pub(super) fn adopt(&mut self, owners: QsaOwners<'ctx>) -> Result<()> {
        self.executor.adopt_qsa_owners(self.binding, self.dense, self.session, owners)
    }
}

/// The weight cache, VRAM expert cache, CPU pool and residency state the window's expert tier is built over.
pub(super) struct TierResources<'p, 'a, 'ctx> {
    pub(super) moe: &'p MoeWeightCache<'ctx>,
    pub(super) cache: &'p mut OriginalExpertCache<'ctx>,
    pub(super) cpu: &'p mut CpuExpertPool<'a>,
    pub(super) state: &'p mut ResidencyState,
}

/// generate.cpp `ver.set_pcie_mode`: only a window that can stage anything over PCIe records the copy kernel.
pub(super) fn decode_pcie_mode(
    config: &StackConfig,
    expert_cache: &Option<OriginalExpertCache<'_>>,
    moe: &MoeWeightCache<'_>,
    blobs: &ExpertBlobSizes,
) -> Result<u8> {
    Ok(match (expert_cache.as_ref(), moe.original_expert_bank()) {
        (Some(_), Some(bank)) if config.expert_tier.pcie_num_for(bank.pageable()) > 0 => config
            .expert_tier
            .pcie_mode
            .graph_mode(bank.pageable(), blobs.spans_tile_blobs())
            .ok_or(Error::Unsupported(super::super::super::contract::Stage::Session))?,
        _ => 0,
    })
}

/// The placement put every routed expert of every layer in the VRAM cache (Qwen4 on the 5090): the window graphs are
/// recorded without the PCIe and CPU legs. A subset placement (Flash-Next) keeps them.
pub(super) fn decode_resident_only(expert_cache: &Option<OriginalExpertCache<'_>>) -> bool {
    expert_cache.as_ref().is_some_and(OriginalExpertCache::admits_every_expert)
}

/// The owners the refill hook (queued after assembly's own uploads) works on.
pub(super) struct RefillOwners<'r, 'ctx> {
    pub(super) due: &'r mut bool,
    pub(super) cache: &'r mut Option<OriginalExpertCache<'ctx>>,
    pub(super) residency: &'r mut ResidencyState,
    pub(super) pending: &'r mut bool,
}

impl<'ctx> RefillOwners<'_, 'ctx> {
    /// Queued after assembly's own uploads (canonical GDN image), before the graph capture.
    pub(super) fn queue(&mut self, binding: &ModelBinding, moe: &MoeWeightCache<'ctx>) -> Result<()> {
        if !std::mem::take(&mut *self.due) {
            return Ok(());
        }
        if let Some(cache) = self.cache.as_mut() {
            let _p = profile::span("prefill.refill");
            original_serve_residency::refill_lent(binding, moe, cache, &mut self.residency.spans, true)?;
            *self.pending = true;
        }
        Ok(())
    }
}

fn note_window_retry(failed: usize, next: usize) {
    operator_text(&format!(
        "decode window graphs: out of device memory recording windows up to T={failed}; \
         retrying with windows up to T={next}"
    ))
}

/// Assemble the verifier over the QSA owners, repeating with the windows that fit when a graph runs out of device
/// memory.
pub(super) fn assemble_decode<'a, 'ctx>(
    inputs: &AssembleInputs<'_, 'a, 'ctx>,
    owners: QsaOwners<'ctx>,
    verifier_max_t: usize,
    moe: &MoeWeightCache<'ctx>,
    refill: RefillOwners<'_, 'ctx>,
) -> std::result::Result<(usize, std::result::Result<DecodeResources<'ctx>, AssembleFailure<'ctx>>), SpecError> {
    let p = profile::span("decode.assemble");
    let mut refill = refill;
    let mut queue_refill = || refill.queue(inputs.binding, moe);
    // A window or commit graph that does not fit in device memory costs the widest windows, not the request or the
    // engine
    // (upstream a8c1d4b7): the assembly is repeated with the windows that fit. The owners come back from each failure.
    let mut owners_slot = Some(owners);
    let assembled = assemble_with_window_fallback(
        verifier_max_t,
        |max_t| assemble_attempt(inputs, &mut owners_slot, max_t, &mut queue_refill),
        note_window_retry,
    );
    drop(p);
    Ok(assembled)
}

/// One assembly attempt at `max_t`; the owners come back from a failure into `owners_slot` when a narrower window may
/// fit.
fn assemble_attempt<'a, 'ctx>(
    inputs: &AssembleInputs<'_, 'a, 'ctx>,
    owners_slot: &mut Option<QsaOwners<'ctx>>,
    max_t: usize,
    queue_refill: &mut impl FnMut() -> Result<()>,
) -> std::result::Result<DecodeResources<'ctx>, (AssembleFailure<'ctx>, Option<usize>)> {
    let Some(owners) = owners_slot.take() else {
        return Err((
            AssembleFailure { failure: Error::IdentityMismatch.into(), owners: None, window_cap: None },
            None,
        ));
    };
    inputs.assemble(owners, max_t, queue_refill).map_err(|mut lost| {
        let cap = lost.window_cap.filter(|&cap| cap < max_t);
        if cap.is_some() {
            *owners_slot = lost.owners.take().map(|owners| *owners);
        }
        (lost, cap)
    })
}

/// The lent slots' refill copies (queued at the end of the prompt phase) have run behind the assembly: wait for them
/// before a window or the tier's own bookkeeping touches the cache. `Some(error)`: the wait failed.
pub(super) fn settle_deferred_refill(
    refill_pending: &mut bool,
    expert_cache: &mut Option<OriginalExpertCache<'_>>,
) -> Option<Error> {
    if !std::mem::take(refill_pending) {
        return None;
    }
    let cache = expert_cache.as_mut()?;
    original_serve_residency::settle_refill(cache).err()
}

/// Close the verifier and hand the physical QSA owners back to the executor at the session's lineage.
pub(super) fn return_owners<'ctx>(
    resources: DecodeResources<'ctx>,
    executor: &mut OriginalPromptExecutor<'ctx>,
    binding: &ModelBinding,
    dense: &DenseWeightCache<'ctx>,
    session: &mut QwenSession<'ctx>,
) {
    let _ = disassemble(resources).map(|owners| executor.adopt_qsa_owners(binding, dense, session, owners));
}

/// The assembly's outcome: the resources, or the failure with the owners given back (or the stack marked broken).
pub(super) fn resolve_assembled<'ctx>(
    assembled: std::result::Result<DecodeResources<'ctx>, AssembleFailure<'ctx>>,
    mut home: QsaOwnerHome<'_, 'ctx>,
    broken: &mut Option<Error>,
) -> std::result::Result<DecodeResources<'ctx>, SpecError> {
    let lost = match assembled {
        Ok(resources) => return Ok(resources),
        Err(lost) => lost,
    };
    operator_line("assemble", &lost.failure);
    if let Some(owners) = lost.owners {
        if let Err(error) = home.adopt(*owners) {
            broken.get_or_insert(error);
        }
    } else {
        broken.get_or_insert(Error::IdentityMismatch);
    }
    Err(SpecError::Forward(lost.failure.error))
}

/// The card holds windows only up to `used_max_t`: every policy of the stack follows, for this and the later requests
/// (the
/// controllers restart; what they learned about the wider windows no longer applies).
pub(super) fn narrow_window_policy(
    stack: (&mut OriginalServeSettings, &mut OriginalSpecController, &mut usize),
    parked: &mut [(String, OriginalServeSettings, OriginalSpecController)],
    executor: &mut OriginalPromptExecutor<'_>,
    binding: &ModelBinding,
    used_max_t: usize,
) -> Result<()> {
    let (settings, controller, verifier_max_t) = stack;
    operator_text(&format!(
        "decode window graphs: windows limited to T<={used_max_t} (were T<={}): the policy, its arms and the \
         MTP draft cap follow",
        *verifier_max_t
    ));
    *verifier_max_t = used_max_t;
    *settings = settings.with_window_cap(used_max_t);
    *controller = settings.controller()?;
    for (_, arm, arm_controller) in parked.iter_mut() {
        *arm = arm.with_window_cap(used_max_t);
        *arm_controller = arm.controller()?;
    }
    executor.set_mtp_max_drafts(binding, i32::try_from(settings.max_drafts()).map_err(|_| Error::Overflow)?)
}

/// The window's expert tier over the VRAM cache: the GPU share first, the CPU pool on the rest.
pub(super) fn gpu_expert_pool<'p, 'a, 'ctx>(
    binding: &'a ModelBinding,
    resources: TierResources<'p, 'a, 'ctx>,
    tier: &ExpertTierConfig,
) -> Result<GpuExpertPool<'p, 'a, 'ctx>> {
    let TierResources { moe, cache, cpu, state } = resources;
    let bank = moe.original_expert_bank().ok_or(Error::IdentityMismatch)?;
    let pcie_num = tier.pcie_num_for(bank.pageable());
    let tail_rank =
        original_serve_residency::effective_tail_rank(&*cache, &binding.settings().memory, binding.routed_shape());
    let pcie_locked =
        if pcie_num > 0 && binding.settings().memory.pcie_locked_only { bank.locked_experts() } else { Vec::new() };
    Ok(GpuExpertPool {
        binding,
        moe,
        cache,
        bank,
        cpu,
        state,
        pcie_num,
        adapt_every: tier.adapt_every,
        adapt_swaps: tier.adapt_swaps as usize,
        adapt_tuning: tier.adapt_tuning,
        tail_rank,
        pcie_locked,
    })
}

/// The MTP drafter's cached round programs and staged window are bound to THIS verifier's bank: release them before the
/// bank closes (it is shared while they live) and so the next request captures against its own bank.
pub(super) fn release_mtp(
    executor: &mut OriginalPromptExecutor<'_>,
    binding: &ModelBinding,
    broken: &mut Option<Error>,
) {
    let p = profile::span("decode.release_mtp");
    let released = executor.mtp_release_verifier(binding);
    drop(p);
    if let Err(error) = released {
        operator_line("release MTP verifier bindings", &failure(error));
        broken.get_or_insert(error);
    }
}

/// The owners the disassembly gave back return to the executor; a lost one marks the stack broken.
pub(super) fn adopt_disassembled<'ctx>(
    disassembled: std::result::Result<QsaOwners<'ctx>, ServeFailure>,
    mut home: QsaOwnerHome<'_, 'ctx>,
    broken: &mut Option<Error>,
) {
    match disassembled {
        Ok(owners) => {
            let _p = profile::span("decode.adopt");
            if let Err(error) = home.adopt(owners) {
                broken.get_or_insert(error);
            }
        }
        Err(lost) => {
            let lost = lost.in_phase("decode.disassemble");
            operator_line("disassemble", &lost);
            broken.get_or_insert(lost.error);
        }
    }
}
