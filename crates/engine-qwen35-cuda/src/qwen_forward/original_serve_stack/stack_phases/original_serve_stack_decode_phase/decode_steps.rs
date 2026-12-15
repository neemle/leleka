//! The phases of `OriginalServeStack::decode_phase`: the request's start, the assembly of the verifier window, the
//! settlement of its outcome and the serve step. Operation order, error paths and log lines are the decode's own.

use super::decode_view::{DecodeView, Refill, Tier};
use super::serve_over_pool::{ServeJob, ServeParts};
use super::{
    AssembleFailure, AssembleInputs, Began, DecodeGraphKey, DecodeResources, Error, ModelBinding, OriginalServeStack,
    QsaOwnerHome, QsaOwners, RearmSeed, RefillOwners, RequestSampling, Result, ServeOutcome, ServeRequest, SpecError,
    TierResources, VerifyWeights, Why, assemble_decode, cluster_topk_requested, dbg_el, decode_pcie_mode,
    decode_resident_only, gpu_expert_pool, narrow_window_policy, operator_text, profile, resolve_assembled,
    retire_kept, return_owners, seed_ple_history, settle_deferred_refill, vram_note,
};
use crate::qwen_forward::moe_weight_cache::SharedKeys;
use crate::qwen_forward::session::original_verified::OriginalVerifiedBase;

/// What the request's start settles before the window is assembled.
pub(super) struct Staged<'ctx> {
    pub(super) shared: SharedKeys,
    pub(super) base: OriginalVerifiedBase<'ctx>,
    pub(super) pcie_mode: u8,
    /// `decode_resident_only`: the window graphs leave out the PCIe and CPU legs.
    pub(super) resident_only: bool,
}

/// The assembly's outcome: the window width it settled on and the resources or the failure.
pub(super) type Assembled<'ctx> = (usize, std::result::Result<DecodeResources<'ctx>, AssembleFailure<'ctx>>);

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// The request's start: a poisoned controller is renewed, the base position is checked, the PLE history is seeded
    /// and the shared experts of all layers are loaded for the window.
    pub(super) fn decode_stage(
        &mut self,
        request: &ServeRequest,
    ) -> std::result::Result<(RequestSampling, Staged<'ctx>), SpecError> {
        let Self { binding, config, policy, ple_history, expert_cache, moe, session, .. } = self;
        let (settings, blobs, controller) = (&policy.settings, &policy.blobs, &mut policy.controller);
        let binding: &ModelBinding = binding;
        if controller.is_failed() {
            // a failed restore/finish poisoned the controller; its adaptive cadence is the only thing lost
            *controller = settings.controller()?;
        }
        crate::bringup_trace!("DBG[{:.0}s] decode_phase start", dbg_el());
        let sampling = RequestSampling::new(request.params, request.path)?;
        let base = session.original_verified_base()?;
        check_base_position(&base, request.prompt.len())?;
        let pcie_mode = decode_pcie_mode(config, expert_cache, moe, blobs)?;
        let resident_only = decode_resident_only(expert_cache);
        let p = profile::span("decode.seed_ple");
        seed_ple_history(&base, ple_history).map_err(|f| SpecError::Forward(f.error))?;
        drop(p);
        // the window reads the shared experts of all 48 layers in place: load/refresh them together first
        let p = profile::span("decode.shared");
        let shared = moe.ensure_original_verify_shared(binding)?;
        drop(p);
        crate::bringup_trace!("DBG[{:.0}s] decode: shared experts loaded", dbg_el());
        Ok((sampling, Staged { shared, base, pcie_mode, resident_only }))
    }
}

/// The session stands on the last token of the prompt of `prompt_len` tokens: the request continues what it cached.
fn check_base_position(base: &OriginalVerifiedBase<'_>, prompt_len: usize) -> std::result::Result<(), SpecError> {
    let last = prompt_len as u64 - 1;
    crate::bringup_trace!("DBG[{:.0}s] decode: base position {} (n-1 = {})", dbg_el(), base.position, last);
    if base.position != last {
        return Err(Error::IdentityMismatch.into());
    }
    Ok(())
}

/// The owners the refill hook works on, from the view's groups.
fn refill_owners<'r, 'ctx>(refill: &'r mut Refill<'_>, tier: &'r mut Tier<'_, '_, 'ctx>) -> RefillOwners<'r, 'ctx> {
    RefillOwners {
        due: &mut *refill.due,
        cache: &mut *tier.expert_cache,
        residency: &mut *tier.residency,
        pending: &mut *refill.pending,
    }
}

/// How a request starts its decode: with the kept assembly (or the failure of re-arming it), or with the QSA owners to
/// assemble a new one over.
pub(super) enum Start<'ctx> {
    Assembled(Box<std::result::Result<DecodeResources<'ctx>, AssembleFailure<'ctx>>>),
    Record(Box<QsaOwners<'ctx>>),
}

impl<'s, 'a, 'ctx> DecodeView<'s, 'a, 'ctx> {
    /// The inputs a recorded decode graph set is specific to, as they stand now (`LELEKA_DECODE_GRAPH_REUSE`).
    pub(super) fn graph_key(&self) -> std::result::Result<DecodeGraphKey, SpecError> {
        let (cache, moe) = (&*self.tier.expert_cache, self.reads.moe);
        Ok(DecodeGraphKey {
            max_t: *self.arms.verifier_max_t,
            max_cells: self.ids.max_cells,
            pcie_mode: decode_pcie_mode(self.policy.config, cache, moe, self.consts.blobs)?,
            resident_only: decode_resident_only(cache),
            tier: cache.is_some(),
            cluster_topk: cluster_topk_requested(),
            weights_epoch: moe.weights_epoch(),
            // the journal compares the addresses of the owners that come back (`take_back`)
            owners_epoch: 0,
        })
    }

    /// The kept assembly for this request when there is one and it re-arms (the owners go back into its journal),
    /// otherwise the owners to record a new one over. With the switch off: the owners, untouched.
    fn begin_kept(
        &mut self,
        staged: &Staged<'ctx>,
        owners: QsaOwners<'ctx>,
    ) -> std::result::Result<Start<'ctx>, SpecError> {
        if !self.held.enabled() {
            return Ok(Start::Record(Box::new(owners)));
        }
        let p = profile::span("decode.reuse");
        let key = self.graph_key()?;
        let seed = RearmSeed { binding: self.ids.binding, base: &staged.base };
        let (binding, moe) = (self.ids.binding, self.reads.moe);
        let (executor, broken) = (&mut *self.owners.executor, &mut *self.book.broken);
        let began = self.held.begin((&key, &seed), owners, || retire_kept(executor, binding, moe, broken));
        drop(p);
        match began {
            Began::Reused(resources) => Ok(self.start_reused(resources)),
            Began::Record { owners, why } => {
                if !matches!(why, Why::NothingHeld) {
                    operator_text(&format!("decode graphs recorded again: {why:?}"));
                }
                Ok(Start::Record(Box::new(owners)))
            }
            Began::Lost => {
                self.book.broken.get_or_insert(Error::IdentityMismatch);
                Err(SpecError::Forward(Error::IdentityMismatch))
            }
        }
    }

    /// A kept assembly is re-armed: queue the refill of the lent slots that assembly's own prepare step would have
    /// queued. A refill that cannot be queued gives the owners back with the failure and retires the assembly.
    fn start_reused(&mut self, mut resources: DecodeResources<'ctx>) -> Start<'ctx> {
        crate::bringup_trace!("DBG[{:.0}s] decode: graphs reused", dbg_el());
        let mut refill = refill_owners(&mut self.refill, &mut self.tier);
        let Err(error) = refill.queue(self.ids.binding, self.reads.moe) else {
            return Start::Assembled(Box::new(Ok(resources)));
        };
        let owners = resources.lend_owners();
        retire_kept(&mut *self.owners.executor, self.ids.binding, self.reads.moe, &mut *self.book.broken);
        drop(resources);
        let failure = AssembleFailure { failure: error.into(), owners: owners.map(Box::new), window_cap: None };
        Start::Assembled(Box::new(Err(failure)))
    }

    /// Hand the twelve QSA owners to a fresh verifier (windows repeated narrower when a graph does not fit), or take
    /// the kept one (`LELEKA_DECODE_GRAPH_REUSE`).
    pub(super) fn assemble(&mut self, staged: &Staged<'ctx>) -> std::result::Result<Assembled<'ctx>, SpecError> {
        let owners = self.owners.executor.take_qsa_owners()?;
        let owners = match self.begin_kept(staged, owners)? {
            Start::Assembled(assembled) => return Ok((*self.arms.verifier_max_t, *assembled)),
            Start::Record(owners) => *owners,
        };
        self.assemble_over(staged, owners)
    }

    /// Assemble a new verifier over the QSA owners.
    fn assemble_over(
        &mut self,
        staged: &Staged<'ctx>,
        owners: QsaOwners<'ctx>,
    ) -> std::result::Result<Assembled<'ctx>, SpecError> {
        let (ids, reads, consts) = (&self.ids, &self.reads, &self.consts);
        let weights = VerifyWeights {
            dense: reads.dense,
            moe: reads.moe,
            shared: ids.shared,
            formats: reads.formats,
            ple_scratch: reads.ple_scratch,
        };
        let inputs = AssembleInputs {
            binding: ids.binding,
            context: ids.context,
            weights: &weights,
            output: consts.output,
            base: &staged.base,
            ple_history: self.ple_history,
            rope: consts.rope,
            blobs: consts.blobs,
            max_cells: ids.max_cells,
            pcie_mode: staged.pcie_mode,
            resident_only: staged.resident_only,
        };
        let refill = refill_owners(&mut self.refill, &mut self.tier);
        assemble_decode(&inputs, owners, *self.arms.verifier_max_t, reads.moe, refill)
    }

    /// Settle the deferred refill and the assembly's outcome, then narrow the window policy when the windows that fit
    /// are fewer than asked for.
    pub(super) fn resolve(
        &mut self,
        assembled: Assembled<'ctx>,
    ) -> std::result::Result<DecodeResources<'ctx>, SpecError> {
        let (used_max_t, assembled) = assembled;
        self.book.marks.assembled = self.book.marks.since(&self.policy.config.clock);
        if let Some(error) = settle_deferred_refill(&mut *self.refill.pending, &mut *self.tier.expert_cache) {
            return Err(self.abandon(assembled, error));
        }
        vram_note(self.ids.context, "decode after assemble");
        crate::bringup_trace!(
            "DBG[{:.0}s] decode: assemble -> {}",
            dbg_el(),
            if assembled.is_ok() { "ok" } else { "ERR" }
        );
        let home = QsaOwnerHome {
            executor: &mut *self.owners.executor,
            binding: self.ids.binding,
            dense: self.reads.dense,
            session: &mut *self.owners.session,
        };
        let resources = resolve_assembled(assembled, home, &mut *self.book.broken)?;
        self.narrow(resources, used_max_t)
    }

    /// The deferred refill failed: the stack is broken; the owners of an assembled verifier go back.
    fn abandon(
        &mut self,
        assembled: std::result::Result<DecodeResources<'ctx>, AssembleFailure<'ctx>>,
        error: Error,
    ) -> SpecError {
        self.book.broken.get_or_insert(error);
        if let Ok(resources) = assembled {
            let (executor, session) = (&mut *self.owners.executor, &mut *self.owners.session);
            return_owners(resources, executor, self.ids.binding, self.reads.dense, session);
        }
        SpecError::Forward(error)
    }

    /// The windows that fit are fewer than the verifier was built for: the policy and its arms follow.
    fn narrow(
        &mut self,
        resources: DecodeResources<'ctx>,
        used_max_t: usize,
    ) -> std::result::Result<DecodeResources<'ctx>, SpecError> {
        if used_max_t < *self.arms.verifier_max_t {
            let stack = (&mut *self.policy.settings, &mut *self.policy.controller, &mut *self.arms.verifier_max_t);
            let executor = &mut *self.owners.executor;
            if let Err(error) = narrow_window_policy(stack, self.arms.parked, executor, self.ids.binding, used_max_t) {
                let (executor, session) = (&mut *self.owners.executor, &mut *self.owners.session);
                return_owners(resources, executor, self.ids.binding, self.reads.dense, session);
                self.book.broken.get_or_insert(error);
                return Err(SpecError::Forward(error));
            }
        }
        Ok(resources)
    }

    /// Run the request over the assembled verifier and take the owners back. The expert pool is chosen here, once per
    /// request: the GPU share over the CPU pool, or the CPU pool alone. The rest of the serve is generic over it.
    pub(super) fn serve(
        self,
        request: &ServeRequest,
        sampling: RequestSampling,
        resources: DecodeResources<'ctx>,
        (mut emit, mut cancel): (impl FnMut(&[i32]) -> Result<()>, impl FnMut() -> bool),
    ) -> std::result::Result<ServeOutcome, SpecError> {
        let key = self.held.enabled().then(|| self.graph_key()).and_then(std::result::Result::ok);
        // the NaN guard's retry takes a refused window back from these (OriginalVerifier::discard_window)
        resources.qsa.set_window_snapshots(self.policy.settings.nan_guard.retries > 0);
        let committed = request.prompt[..request.prompt.len() - 1].to_vec();
        let job = ServeJob { request, sampling, key, committed, resources };
        let channels = (&mut emit, &mut cancel);
        let DecodeView { ids, reads, owners, extra, tier, policy, book, ple_history, held, .. } = self;
        let parts = ServeParts { ids, reads, owners, extra, policy, book, ple_history, held };
        match tier.expert_cache.as_mut() {
            Some(cache) => {
                let (cpu, state) = (&mut *tier.pool, &mut *tier.residency);
                let tier_resources = TierResources { moe: parts.reads.moe, cache, cpu, state };
                let tier_config = &parts.policy.config.expert_tier;
                let mut pool =
                    gpu_expert_pool(parts.ids.binding, tier_resources, tier_config).map_err(SpecError::Forward)?;
                parts.serve_over(&mut pool, job, channels)
            }
            None => parts.serve_over(&mut *tier.pool, job, channels),
        }
    }
}
