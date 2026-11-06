//! Moved out of the parent module by STRA-338: impl OriginalServeStack (4).

#[allow(unused_imports)]
use super::*;

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// Hand the twelve QSA owners to a fresh verifier and run the request's decode phase over it.
    pub(in super::super) fn decode_phase(
        &mut self,
        request: &ServeRequest,
        mut emit: &mut dyn FnMut(&[i32]) -> Result<()>,
        mut cancel: &mut dyn FnMut() -> bool,
    ) -> std::result::Result<ServeOutcome, SpecError> {
        let Self {
            binding,
            context,
            config,
            settings,
            max_cells,
            rope,
            blobs,
            formats,
            full_policy,
            controller,
            parked,
            arm_label,
            verifier_max_t,
            history,
            ple_history,
            ple_scratch,
            executor,
            draft,
            session,
            pool,
            kar,
            moe,
            dense,
            output,
            broken,
            conversation,
            expert_cache,
            residency,
            refill_pending,
            refill_due,
            marks,
            prefix,
            tail_consumed,
            ..
        } = self;
        let binding: &ModelBinding = *binding;
        let context: &'ctx Context<'ctx> = *context;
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
        let ple_history: &DeviceBuffer<'ctx> = &*ple_history;
        let weights = VerifyWeights {
            dense: &*dense,
            moe: &*moe,
            shared: &shared,
            formats: &*formats,
            ple_scratch: &*ple_scratch,
        };
        let inputs = AssembleInputs {
            binding,
            context,
            weights: &weights,
            output: &*output,
            base: &base,
            ple_history,
            rope,
            blobs,
            max_cells: *max_cells,
            pcie_mode,
        };
        let refill = RefillOwners { due: refill_due, cache: expert_cache, residency, pending: refill_pending };
        let (used_max_t, assembled) = assemble_decode(&inputs, executor, *verifier_max_t, &*moe, refill)?;
        marks.assembled = marks.since(&config.clock);
        if let Some(error) = settle_deferred_refill(refill_pending, expert_cache) {
            broken.get_or_insert(error);
            if let Ok(resources) = assembled {
                return_owners(resources, executor, binding, &*dense, session);
            }
            return Err(SpecError::Forward(error));
        }
        vram_note(context, "decode after assemble");
        crate::bringup_trace!(
            "DBG[{:.0}s] decode: assemble -> {}",
            dbg_el(),
            if assembled.is_ok() { "ok" } else { "ERR" }
        );
        let resources = resolve_assembled(assembled, executor, binding, &*dense, session, broken)?;
        if used_max_t < *verifier_max_t {
            let stack = (&mut *settings, &mut *controller, &mut *verifier_max_t);
            if let Err(error) = narrow_window_policy(stack, parked, executor, binding, used_max_t) {
                return_owners(resources, executor, binding, &*dense, session);
                broken.get_or_insert(error);
                return Err(SpecError::Forward(error));
            }
        }
        let DecodeResources { verifier, qsa, slots } = resources;
        // the NaN guard's retry takes a refused window back from these (OriginalVerifier::discard_window)
        qsa.set_window_snapshots(settings.nan_guard.retries > 0);
        let committed = request.prompt[..n - 1].to_vec();
        // The window's expert tier: the GPU share first and the CPU pool on the rest, or the CPU pool alone.
        let mut gpu_pool;
        let pool: &mut dyn OriginalServePool<'ctx> = match expert_cache.as_mut() {
            Some(cache) => {
                let tier = &config.expert_tier;
                gpu_pool = gpu_expert_pool(binding, &*moe, cache, pool, residency, tier).map_err(SpecError::Forward)?;
                &mut gpu_pool
            }
            None => &mut *pool,
        };
        let owners = HostOwners {
            binding,
            dense: &*dense,
            context,
            session: &mut *session,
            draft: &mut *draft,
            executor: &mut *executor,
            kar: kar.as_mut(),
            history: &mut *history,
            pool,
            qsa: Rc::clone(&qsa),
            slots,
            ple_history,
            policy: &*full_policy,
        };
        let want_tail = config.prefix.as_ref().is_some_and(|p| p.tail == TailMode::Reply) && prefix.is_some();
        controller.set_final_draft(want_tail);
        *tail_consumed = None;
        let host = OriginalServeHost::new(owners, committed, config.max_context as u64, sampling);
        let env = ServeEnv {
            config,
            settings,
            controller,
            marks,
            arm_label,
            conversation,
            prefix_live: prefix.is_some(),
            tail_consumed,
            broken,
            want_tail,
        };
        let (served, verifier, outcome) = serve_over_host(verifier, host, request, (&mut emit, &mut cancel), env)?;
        let resources = DecodeResources { verifier, qsa, slots };
        teardown_decode(resources, outcome, executor, binding, context, &*dense, session, broken);
        served
    }
}
