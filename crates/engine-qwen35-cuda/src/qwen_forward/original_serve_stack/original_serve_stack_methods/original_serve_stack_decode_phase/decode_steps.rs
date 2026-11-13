//! The phases of `OriginalServeStack::decode_phase` (STRA-338 size4): the request's start, the assembly of the verifier
//! window, the settlement of its outcome and the serve step. The order of the operations, the error paths and the
//! log lines are those of the single function they were taken from.

#[allow(unused_imports)]
use super::decode_view::{Book, DecodeView, Extra, Ids, Owners, Policy, Reads, Refill, Tier};
use super::{
    AssembleFailure, AssembleInputs, Began, DecodeGraphKey, DecodeResources, DeviceBuffer, Ending, Error,
    GpuExpertPool, HostOwners, ModelBinding, OriginalServeHost, OriginalServePool, OriginalServeStack, QsaOwnerHome,
    QsaOwners, Rc, RearmSeed, RefillOwners, RequestSampling, Result, ServeEnv, ServeOutcome, ServeRequest, SpecError,
    TailMode, TierResources, VerifyWeights, Why, assemble_decode, cluster_topk_requested, dbg_el, decode_pcie_mode,
    gpu_expert_pool, narrow_window_policy, operator_text, profile, resolve_assembled, retire_kept, return_owners,
    seed_ple_history, serve_over_host, settle_deferred_refill, teardown_decode, vram_note,
};
use crate::qwen_forward::moe_weight_cache::SharedKeys;
use crate::qwen_forward::session::original_verified::OriginalVerifiedBase;
use leleka_cuda_driver::OriginalVerifyQsaJournal;

/// What the request's start settles before the window is assembled.
pub(super) struct Staged<'ctx> {
    pub(super) shared: SharedKeys,
    pub(super) base: OriginalVerifiedBase<'ctx>,
    pub(super) pcie_mode: u8,
}

/// The assembly's outcome: the window width it settled on and the resources or the failure.
pub(super) type Assembled<'ctx> = (usize, std::result::Result<DecodeResources<'ctx>, AssembleFailure<'ctx>>);

/// The expert pool a request runs over: the GPU share over the CPU pool, or the CPU pool alone (decided at run time).
type PoolRef<'q, 'ctx> = &'q mut dyn OriginalServePool<'ctx>;

/// The pool, the QSA journal with its layer slots, and the PLE history image a host is built over.
type HostTail<'h, 'ctx> = (PoolRef<'h, 'ctx>, Rc<OriginalVerifyQsaJournal<'ctx>>, [usize; 12], &'h DeviceBuffer<'ctx>);

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// The request's start: a poisoned controller is renewed, the base position is checked, the PLE history is seeded
    /// and the shared experts of all layers are loaded for the window.
    pub(super) fn decode_stage(
        &mut self,
        request: &ServeRequest,
    ) -> std::result::Result<(RequestSampling, Staged<'ctx>), SpecError> {
        let Self { binding, config, policy, ple_history, expert_cache, moe, session, .. } = self;
        let (settings, blobs, controller) = (&policy.settings, &policy.blobs, &mut policy.controller);
        let binding: &ModelBinding = *binding;
        if controller.is_failed() {
            // a failed restore/finish poisoned the controller; its adaptive cadence is the only thing lost
            *controller = settings.controller()?;
        }
        crate::bringup_trace!("DBG[{:.0}s] decode_phase start", dbg_el());
        let sampling = RequestSampling::new(request.params, request.path)?;
        let n = request.prompt.len();
        let base = session.original_verified_base()?;
        crate::bringup_trace!("DBG[{:.0}s] decode: base position {} (n-1 = {})", dbg_el(), base.position, n as u64 - 1);
        if base.position != (n as u64 - 1) {
            return Err(Error::IdentityMismatch.into());
        }
        let pcie_mode = decode_pcie_mode(config, expert_cache, moe, blobs)?;
        let p = profile::span("decode.seed_ple");
        seed_ple_history(&base, ple_history).map_err(|f| SpecError::Forward(f.error))?;
        drop(p);
        // the window reads the shared experts of all 48 layers in place: load/refresh them together first
        let p = profile::span("decode.shared");
        let shared = moe.ensure_original_verify_shared(binding)?;
        drop(p);
        crate::bringup_trace!("DBG[{:.0}s] decode: shared experts loaded", dbg_el());
        Ok((sampling, Staged { shared, base, pcie_mode }))
    }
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
    Assembled(std::result::Result<DecodeResources<'ctx>, AssembleFailure<'ctx>>),
    Record(QsaOwners<'ctx>),
}

impl<'s, 'a, 'ctx> DecodeView<'s, 'a, 'ctx> {
    /// The inputs a recorded decode graph set is specific to, as they stand now (`LELEKA_DECODE_GRAPH_REUSE`).
    pub(super) fn graph_key(&self) -> std::result::Result<DecodeGraphKey, SpecError> {
        let (cache, moe) = (&*self.tier.expert_cache, self.reads.moe);
        Ok(DecodeGraphKey {
            max_t: *self.arms.verifier_max_t,
            max_cells: self.ids.max_cells,
            pcie_mode: decode_pcie_mode(self.policy.config, cache, moe, self.consts.blobs)?,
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
            return Ok(Start::Record(owners));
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
                Ok(Start::Record(owners))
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
            return Start::Assembled(Ok(resources));
        };
        let owners = resources.lend_owners();
        retire_kept(&mut *self.owners.executor, self.ids.binding, self.reads.moe, &mut *self.book.broken);
        drop(resources);
        Start::Assembled(Err(AssembleFailure { failure: error.into(), owners, window_cap: None }))
    }

    /// Hand the twelve QSA owners to a fresh verifier (windows repeated narrower when a graph does not fit), or take
    /// the kept one (`LELEKA_DECODE_GRAPH_REUSE`).
    pub(super) fn assemble(&mut self, staged: &Staged<'ctx>) -> std::result::Result<Assembled<'ctx>, SpecError> {
        let owners = self.owners.executor.take_qsa_owners()?;
        let owners = match self.begin_kept(staged, owners)? {
            Start::Assembled(assembled) => return Ok((*self.arms.verifier_max_t, assembled)),
            Start::Record(owners) => owners,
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

    /// Run the request over the assembled verifier and take the owners back.
    pub(super) fn serve(
        mut self,
        request: &ServeRequest,
        sampling: RequestSampling,
        resources: DecodeResources<'ctx>,
        (mut emit, mut cancel): (impl FnMut(&[i32]) -> Result<()>, impl FnMut() -> bool),
    ) -> std::result::Result<ServeOutcome, SpecError> {
        let key = self.held.enabled().then(|| self.graph_key()).and_then(std::result::Result::ok);
        let DecodeResources { verifier, qsa, slots } = resources;
        // the NaN guard's retry takes a refused window back from these (OriginalVerifier::discard_window)
        qsa.set_window_snapshots(self.policy.settings.nan_guard.retries > 0);
        let committed = request.prompt[..request.prompt.len() - 1].to_vec();
        let mut gpu_pool = None;
        let groups = (&self.ids, &self.reads, &mut self.tier, &self.policy);
        let pool = expert_pool(groups, &mut gpu_pool)?;
        let want_tail = begin_tail(&mut self.policy, &mut self.book);
        let tail = (pool, Rc::clone(&qsa), slots, &**self.ple_history);
        let owners = host_owners((&self.ids, &self.reads, &mut self.owners, &mut self.extra), tail);
        let host = OriginalServeHost::new(owners, committed, self.policy.config.max_context as u64, sampling);
        let env = serve_env(&mut self.policy, &mut self.book, want_tail);
        let channels = (&mut emit, &mut cancel);
        let (served, verifier, outcome) = serve_over_host(verifier, host, request, channels, env)?;
        let resources = DecodeResources { verifier, qsa, slots };
        let (executor, session) = (&mut *self.owners.executor, &mut *self.owners.session);
        let home = QsaOwnerHome { executor, binding: self.ids.binding, dense: self.reads.dense, session };
        let tail = (self.reads.moe, self.ids.shared);
        let ending = Ending::of(outcome, (key, served.is_ok()), &mut *self.held, tail);
        teardown_decode(resources, ending, home, self.ids.context, &mut *self.book.broken);
        served
    }
}

/// Whether the request ends on a reply checkpoint; the controller drafts past the last round for it, and the settled
/// tail of the previous request is forgotten.
fn begin_tail(policy: &mut Policy<'_>, book: &mut Book<'_, '_>) -> bool {
    let want_tail = policy.config.prefix.as_ref().is_some_and(|p| p.tail == TailMode::Reply) && book.prefix_live;
    policy.controller.set_final_draft(want_tail);
    *book.tail_consumed = None;
    want_tail
}

/// The window's expert pool: the GPU share first and the CPU pool on the rest, or the CPU pool alone.
fn expert_pool<'q, 'p: 'q, 'a, 'ctx>(
    groups: (&Ids<'_, 'a, 'ctx>, &Reads<'p, 'ctx>, &'p mut Tier<'_, 'a, 'ctx>, &Policy<'_>),
    slot: &'q mut Option<GpuExpertPool<'p, 'a, 'ctx>>,
) -> std::result::Result<PoolRef<'q, 'ctx>, SpecError> {
    let (ids, reads, tier, policy) = groups;
    match tier.expert_cache.as_mut() {
        Some(cache) => {
            let tier_config = &policy.config.expert_tier;
            let (cpu, state) = (&mut *tier.pool, &mut *tier.residency);
            let pool = gpu_expert_pool(ids.binding, TierResources { moe: reads.moe, cache, cpu, state }, tier_config);
            Ok(slot.insert(pool.map_err(SpecError::Forward)?))
        }
        None => Ok(&mut *tier.pool),
    }
}

/// The owners of a host from the view's groups, over the pool, journal and PLE history of `tail`.
fn host_owners<'h, 'ctx>(
    groups: (&'h Ids<'_, '_, 'ctx>, &'h Reads<'_, 'ctx>, &'h mut Owners<'_, 'ctx>, &'h mut Extra<'_, 'ctx>),
    tail: HostTail<'h, 'ctx>,
) -> HostOwners<'h, 'ctx> {
    let (ids, reads, owners, extra) = groups;
    let (pool, qsa, slots, ple_history) = tail;
    HostOwners {
        binding: ids.binding,
        dense: reads.dense,
        context: ids.context,
        session: &mut *owners.session,
        draft: &mut *owners.draft,
        executor: &mut *owners.executor,
        kar: extra.kar.as_deref_mut(),
        history: &mut *extra.history,
        pool,
        qsa,
        slots,
        ple_history,
        policy: extra.policy,
    }
}

/// The borrowed state the serve step reads and writes besides the verifier and the host.
fn serve_env<'r, 'ctx>(
    policy: &'r mut Policy<'_>,
    book: &'r mut Book<'_, 'ctx>,
    want_tail: bool,
) -> ServeEnv<'r, 'ctx> {
    ServeEnv {
        config: policy.config,
        settings: &*policy.settings,
        controller: &mut *policy.controller,
        marks: &mut *book.marks,
        arm_label: book.arm_label,
        conversation: &mut *book.conversation,
        prefix_live: book.prefix_live,
        tail_consumed: &mut *book.tail_consumed,
        broken: &mut *book.broken,
        want_tail,
    }
}
