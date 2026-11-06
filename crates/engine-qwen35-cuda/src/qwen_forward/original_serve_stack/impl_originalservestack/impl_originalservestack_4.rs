//! Moved out of the parent module by STRA-338: impl OriginalServeStack (4).

#[allow(unused_imports)]
use super::*;

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// Hand the twelve QSA owners to a fresh verifier and run the request's decode phase over it.
    pub(in super::super) fn decode_phase(
        &mut self,
        request: &ServeRequest,
        emit: &mut dyn FnMut(&[i32]) -> Result<()>,
        cancel: &mut dyn FnMut() -> bool,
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
        // generate.cpp `ver.set_pcie_mode`: only a window that can stage anything over PCIe records the copy kernel.
        let pcie_mode = match (expert_cache.as_ref(), moe.original_expert_bank()) {
            (Some(_), Some(bank)) if config.expert_tier.pcie_num_for(bank.pageable()) > 0 => config
                .expert_tier
                .pcie_mode
                .graph_mode(bank.pageable(), blobs.spans_tile_blobs())
                .ok_or(Error::Unsupported(super::super::super::contract::Stage::Session))?,
            _ => 0,
        };
        let p = profile::span("decode.seed_ple");
        seed_ple_history(&base, ple_history).map_err(|f| SpecError::Forward(f.error))?;
        drop(p);
        // the window reads the shared experts of all 48 layers in place: load/refresh them together first
        let p = profile::span("decode.shared");
        let shared = moe.ensure_original_verify_shared(binding)?;
        drop(p);
        crate::bringup_trace!("DBG[{:.0}s] decode: shared experts loaded", dbg_el());
        let owners = executor.take_qsa_owners()?;
        let ple_history: &DeviceBuffer<'ctx> = &*ple_history;
        let weights = VerifyWeights {
            dense: &*dense,
            moe: &*moe,
            shared: &shared,
            formats: &*formats,
            ple_scratch: &*ple_scratch,
        };
        let p = profile::span("decode.assemble");
        // queued after assembly's own uploads (canonical GDN image), before the graph capture
        let mut queue_refill = || -> Result<()> {
            if !std::mem::take(&mut *refill_due) {
                return Ok(());
            }
            if let Some(cache) = expert_cache.as_mut() {
                let _p = profile::span("prefill.refill");
                original_serve_residency::refill_lent(binding, &*moe, cache, &mut residency.spans, true)?;
                *refill_pending = true;
            }
            Ok(())
        };
        // A window or commit graph that does not fit in device memory costs the widest windows, not the request or the engine
        // (upstream a8c1d4b7): the assembly is repeated with the windows that fit. The owners come back from each failure.
        let mut owners_slot = Some(owners);
        let (used_max_t, assembled) = assemble_with_window_fallback(
            *verifier_max_t,
            |max_t| {
                let Some(owners) = owners_slot.take() else {
                    return Err((
                        AssembleFailure { failure: Error::IdentityMismatch.into(), owners: None, window_cap: None },
                        None,
                    ));
                };
                assemble(
                    binding,
                    &weights,
                    context,
                    &*output,
                    &base,
                    owners,
                    ple_history,
                    rope,
                    blobs,
                    max_t,
                    *max_cells,
                    pcie_mode,
                    &mut queue_refill,
                )
                .map_err(|mut lost| {
                    let cap = lost.window_cap.filter(|&cap| cap < max_t);
                    if cap.is_some() {
                        owners_slot = lost.owners.take();
                    }
                    (lost, cap)
                })
            },
            |failed, next| {
                operator_text(&format!(
                    "decode window graphs: out of device memory recording windows up to T={failed}; retrying with windows up to T={next}"
                ))
            },
        );
        drop(p);
        marks.assembled = marks.since(&config.clock);
        // the lent slots' refill copies (queued at the end of the prompt phase) have run behind the assembly: wait for them
        // before a window or the tier's own bookkeeping touches the cache
        if std::mem::take(refill_pending) {
            if let Some(cache) = expert_cache.as_mut() {
                if let Err(error) = original_serve_residency::settle_refill(cache) {
                    broken.get_or_insert(error);
                    if let Ok(resources) = assembled {
                        let _ = disassemble(resources)
                            .map(|owners| executor.adopt_qsa_owners(binding, &*dense, &mut *session, owners));
                    }
                    return Err(SpecError::Forward(error));
                }
            }
        }
        vram_note(context, "decode after assemble");
        crate::bringup_trace!(
            "DBG[{:.0}s] decode: assemble -> {}",
            dbg_el(),
            if assembled.is_ok() { "ok" } else { "ERR" }
        );
        let resources = match assembled {
            Ok(resources) => resources,
            Err(lost) => {
                operator_line("assemble", &lost.failure);
                if let Some(owners) = lost.owners {
                    if let Err(error) = executor.adopt_qsa_owners(binding, &*dense, &mut *session, owners) {
                        broken.get_or_insert(error);
                    }
                } else {
                    broken.get_or_insert(Error::IdentityMismatch);
                }
                return Err(SpecError::Forward(lost.failure.error));
            }
        };
        if used_max_t < *verifier_max_t {
            // The card holds windows only up to `used_max_t`: every policy of the stack follows, for this and the later requests (the
            // controllers restart; what they learned about the wider windows no longer applies).
            operator_text(&format!(
                "decode window graphs: windows limited to T<={used_max_t} (were T<={}): the policy, its arms and the MTP draft cap follow",
                *verifier_max_t
            ));
            *verifier_max_t = used_max_t;
            let narrowed = (|| -> Result<()> {
                *settings = settings.with_window_cap(used_max_t);
                *controller = settings.controller()?;
                for (_, arm, arm_controller) in parked.iter_mut() {
                    *arm = arm.with_window_cap(used_max_t);
                    *arm_controller = arm.controller()?;
                }
                executor.set_mtp_max_drafts(binding, i32::try_from(settings.max_drafts()).map_err(|_| Error::Overflow)?)
            })();
            if let Err(error) = narrowed {
                let _ = disassemble(resources)
                    .map(|owners| executor.adopt_qsa_owners(binding, &*dense, &mut *session, owners));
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
        let pool: &mut dyn OriginalServePool<'ctx> = match (expert_cache.as_mut(), moe.original_expert_bank()) {
            (Some(cache), Some(bank)) => {
                let pcie_num = config.expert_tier.pcie_num_for(bank.pageable());
                let tail_rank = original_serve_residency::effective_tail_rank(&*cache);
                let pcie_locked = if pcie_num > 0 && original_serve_residency::pcie_locked_only() {
                    bank.locked_experts()
                } else {
                    Vec::new()
                };
                gpu_pool = GpuExpertPool {
                    binding,
                    moe: &*moe,
                    cache,
                    bank,
                    cpu: &mut *pool,
                    state: &mut *residency,
                    pcie_num,
                    adapt_every: config.expert_tier.adapt_every,
                    adapt_swaps: config.expert_tier.adapt_swaps as usize,
                    tail_rank,
                    pcie_locked,
                };
                &mut gpu_pool
            }
            (Some(_), None) => return Err(SpecError::Forward(Error::IdentityMismatch)),
            (None, _) => &mut *pool,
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
        let (served, verifier, outcome) = match host {
            Err(error) => (Err(SpecError::Forward(error)), verifier, None),
            Ok(host) => {
                let port = super::super::super::original_serve_engine::TracePort(NativeServePort::new(verifier, host));
                let engine = OriginalServeEngine::new(port, VOCABULARY, settings.max_t, settings.max_drafts());
                match engine {
                    Err(error) => {
                        // `new` consumed the port on failure; the verifier is gone with it. Treated as lost below.
                        let _ = error;
                        broken.get_or_insert(Error::IdentityMismatch);
                        return Err(SpecError::Forward(Error::IdentityMismatch));
                    }
                    Ok(mut engine) => {
                        crate::bringup_trace!("DBG[{:.0}s] decode: engine ready, serving", dbg_el());
                        let started = config.clock.now();
                        let serve_span = profile::span("decode.serve");
                        let result = engine.set_min_p(request.spec_min_p).map_err(SpecError::Forward).and_then(|()| {
                            serve_request(
                                controller,
                                &mut engine,
                                &request.prompt,
                                request.max_new,
                                request.spec_min_p,
                                &request.eos,
                                |tokens| {
                                    if marks.first_round.is_nan() {
                                        marks.first_round = marks.since(&config.clock);
                                    }
                                    emit(tokens)
                                },
                                &mut *cancel,
                                || config.clock.since(started).as_secs_f64() * 1e3,
                            )
                        });
                        drop(serve_span);
                        {
                            // the controller's round counters belong to this request in every window policy
                            let stats = controller.take_stats();
                            if super::super::super::original_spec_controller::stats_enabled() {
                                eprintln!("DBG spec-stats arm={} {}", arm_label, stats.line());
                            }
                        }
                        if let Err(e) = &result {
                            crate::bringup_trace!("DBG[{:.0}s] serve_request err {e:?}", dbg_el());
                        }
                        let (mut verifier, mut host) = engine.into_port().0.into_parts();
                        // STRATA_VERIFY_PROFILE=1: the GPU stage times of the request's windows (empty otherwise)
                        let gpu_profile = verifier.profile_report();
                        if !gpu_profile.is_empty() {
                            eprintln!("DBG verify-profile:{gpu_profile}");
                        }
                        // conversation cache: the session can be continued as is only when the draft ring
                        // stands at its position (then its recurrent state is settled to match)
                        let live = conversation.is_some()
                            && matches!(result, Ok(_) | Err(SpecError::Cancelled))
                            && host.draft_in_step();
                        // prefix cache, TailMode::Reply: the session settled and the ring in step (the final window was drafted)
                        let tail = want_tail && result.is_ok() && prefix.is_some() && host.draft_in_step();
                        if want_tail && result.is_ok() && !tail {
                            operator_text(
                                "prefix tail: the draft ring is not at the session's position; no checkpoint at the end of this decode",
                            );
                        }
                        if (result.is_ok() && config.settle_state) || live || tail {
                            match host.settle_state(&mut verifier) {
                                Ok(()) if live => {
                                    if let Some(conversation) = conversation.as_mut() {
                                        conversation.note_live(host.committed().to_vec());
                                    }
                                }
                                Ok(()) if tail => *tail_consumed = Some(host.committed().to_vec()),
                                Ok(()) => {}
                                Err(error) => {
                                    broken.get_or_insert(error);
                                }
                            }
                        }
                        let outcome = host.finish();
                        (result, verifier, Some(outcome))
                    }
                }
            }
        };
        // The MTP drafter's cached round programs and staged window are bound to THIS verifier's bank: release them before the
        // bank closes (it is shared while they live) and so the next request captures against its own bank.
        let p = profile::span("decode.release_mtp");
        let released = executor.mtp_release_verifier(binding);
        drop(p);
        if let Err(error) = released {
            operator_line("release MTP verifier bindings", &failure(error));
            broken.get_or_insert(error);
        }
        // Close the verifier (drains both streams, drops the graphs) and take the physical owners back at
        // the session's lineage; an abandoned window is rolled back there.
        // the card at the end of the decode phase, graph pools and all windows captured: the real low-water mark of a request
        vram_note(context, "decode end before disassemble");
        let p = profile::span("decode.disassemble");
        let disassembled = disassemble(DecodeResources { verifier, qsa, slots });
        drop(p);
        match disassembled {
            Ok(owners) => {
                let _p = profile::span("decode.adopt");
                if let Err(error) = executor.adopt_qsa_owners(binding, &*dense, &mut *session, owners) {
                    broken.get_or_insert(error);
                }
            }
            Err(lost) => {
                operator_line("disassemble", &lost);
                broken.get_or_insert(lost.error);
            }
        }
        if outcome.is_some_and(|o| o.failed) {
            broken.get_or_insert(Error::IdentityMismatch);
        }
        served
    }
}
