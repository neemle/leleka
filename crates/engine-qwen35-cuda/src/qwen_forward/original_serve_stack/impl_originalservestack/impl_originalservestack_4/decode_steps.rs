//! The phases of `OriginalServeStack::decode_phase` (STRA-338 size4): the request's start, the assembly of the verifier
//! window, the settlement of its outcome and the serve step. The order of the operations, the error paths and the
//! log lines are those of the single function they were taken from.

#[allow(unused_imports)]
use super::decode_view::{Book, DecodeView, Extra, Ids, Owners, Policy, Reads, Tier};
#[allow(unused_imports)]
use super::*;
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
pub(super) type Assembled<'s, 'ctx> = (usize, std::result::Result<DecodeResources<'s, 'ctx>, AssembleFailure<'ctx>>);

/// The expert pool a request runs over: the GPU share over the CPU pool, or the CPU pool alone (decided at run time).
type PoolRef<'q, 'ctx> = &'q mut dyn OriginalServePool<'ctx>;

/// The pool, the QSA journal with its layer slots, and the PLE history image a host is built over.
type HostTail<'h, 'ctx> =
    (PoolRef<'h, 'ctx>, Rc<OriginalVerifyQsaJournal<'h, 'ctx>>, [usize; 12], &'h DeviceBuffer<'ctx>);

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

impl<'s, 'a, 'ctx> DecodeView<'s, 'a, 'ctx> {
    /// Hand the twelve QSA owners to a fresh verifier (windows repeated narrower when a graph does not fit).
    pub(super) fn assemble(&mut self, staged: &Staged<'ctx>) -> std::result::Result<Assembled<'s, 'ctx>, SpecError> {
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
        let refill = RefillOwners {
            due: &mut *self.refill.due,
            cache: &mut *self.tier.expert_cache,
            residency: &mut *self.tier.residency,
            pending: &mut *self.refill.pending,
        };
        assemble_decode(&inputs, &mut *self.owners.executor, *self.arms.verifier_max_t, reads.moe, refill)
    }

    /// Settle the deferred refill and the assembly's outcome, then narrow the window policy when the windows that fit
    /// are fewer than asked for.
    pub(super) fn resolve(
        &mut self,
        assembled: Assembled<'s, 'ctx>,
    ) -> std::result::Result<DecodeResources<'s, 'ctx>, SpecError> {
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
        assembled: std::result::Result<DecodeResources<'s, 'ctx>, AssembleFailure<'ctx>>,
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
        resources: DecodeResources<'s, 'ctx>,
        used_max_t: usize,
    ) -> std::result::Result<DecodeResources<'s, 'ctx>, SpecError> {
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
        resources: DecodeResources<'s, 'ctx>,
        (mut emit, mut cancel): (impl FnMut(&[i32]) -> Result<()>, impl FnMut() -> bool),
    ) -> std::result::Result<ServeOutcome, SpecError> {
        let DecodeResources { verifier, qsa, slots } = resources;
        // the NaN guard's retry takes a refused window back from these (OriginalVerifier::discard_window)
        qsa.set_window_snapshots(self.policy.settings.nan_guard.retries > 0);
        let committed = request.prompt[..request.prompt.len() - 1].to_vec();
        let mut gpu_pool = None;
        let groups = (&self.ids, &self.reads, &mut self.tier, &self.policy);
        let pool = expert_pool(groups, &mut gpu_pool)?;
        let want_tail = begin_tail(&mut self.policy, &mut self.book);
        let tail = (pool, Rc::clone(&qsa), slots, self.ple_history);
        let owners = host_owners((&self.ids, &self.reads, &mut self.owners, &mut self.extra), tail);
        let host = OriginalServeHost::new(owners, committed, self.policy.config.max_context as u64, sampling);
        let env = serve_env(&mut self.policy, &mut self.book, want_tail);
        let channels = (&mut emit, &mut cancel);
        let (served, verifier, outcome) = serve_over_host(verifier, host, request, channels, env)?;
        let resources = DecodeResources { verifier, qsa, slots };
        let home = QsaOwnerHome {
            executor: &mut *self.owners.executor,
            binding: self.ids.binding,
            dense: self.reads.dense,
            session: &mut *self.owners.session,
        };
        teardown_decode(resources, outcome, home, self.ids.context, &mut *self.book.broken);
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
