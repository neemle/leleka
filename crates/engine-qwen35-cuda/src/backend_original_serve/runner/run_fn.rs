//! Moved out of the parent module by STRA-338: fn run.

#[allow(unused_imports)]
use super::*;

/// Open the stack, answer the load, then serve commands until unload/shutdown. Returns the unload reply
/// target, as `serve_load` does after its loop.
pub(in super::super::super) fn run(args: Run<'_, '_>) -> Result<(), BackendError> {
    let Run {
        context_tokens,
        rx,
        shared,
        binding,
        context,
        tokenizer,
        eos,
        loaded,
        reply,
        options,
        model_files,
        clock,
        gpu_ordinal,
    } = args;
    // the settings can change at run time (`Command::Reconfigure`): this thread owns the current copy
    let mut options = options.clone();
    let mut context_tokens = context_tokens;
    options.validate()?;
    let config = stack_config(&options, context_tokens)?;
    let mut workers = config.cpu_workers;
    // STRA-325: build id, recorded model digest and effective tuning, once, before the stack opens (operator log only; reads nothing the stack uses)
    crate::serve_meta::emit(&crate::serve_meta::startup_lines(
        &crate::serve_meta::BuildInfo::current(),
        &crate::serve_meta::ProfileInfo::from_settings(crate::settings::process()),
        &crate::serve_meta::ModelInfo::recorded(&loaded.descriptor.artifact_digest, &model_files),
        &meta_facts(&config, &options, context_tokens),
    ));
    let stack =
        OriginalServeStack::open(&binding, context.as_ref(), Rc::clone(&context), config).map_err(|failure| {
            use std::io::Write;
            let _ = writeln!(std::io::stderr().lock(), "leleka-serve open: {}", failure.describe());
            load_failure(LoadPhase::OriginalStack, open_error(&failure))
        })?;
    crate::serve_meta::emit(&[crate::serve_meta::cache_line(&match stack.prefix_summary(0) {
        Some(summary) => crate::serve_meta::CacheFacts {
            prefix_on: true,
            prefix_entries: summary.nodes,
            prefix_blocks: summary.blocks,
            prefix_used_bytes: summary.used_bytes,
            prefix_budget_bytes: summary.budget_bytes,
        },
        None => crate::serve_meta::CacheFacts {
            prefix_on: false,
            prefix_entries: 0,
            prefix_blocks: 0,
            prefix_used_bytes: 0,
            prefix_budget_bytes: 0,
        },
    })]);
    publish_prefix_summary(&stack, shared);
    crate::load_clock::lap("serve_stack_open_total");
    // The first release (right after the expert bank was copied) cannot see what the stack open reads next: the dense tensors of shard 0 and the
    // MTP pack go through the page cache (4-5 GiB measured at idle on the 5090), and the resident copies are in the engine's own memory. Give
    // those pages back too, so that no model byte is held twice (clean pages only, POSIX_FADV_DONTNEED, never drop_caches; best effort).
    #[cfg(target_os = "linux")]
    if options.expert_source == crate::backend::ExpertSource::Resident {
        let mut files: Vec<PathBuf> = model_files.clone();
        if let Some(dir) = options.mtp_rt_directory.as_ref() {
            files.extend(["experts.bin", "dense.bin"].map(|name| dir.join(name)));
        }
        let paths: Vec<&std::path::Path> = files.iter().map(PathBuf::as_path).collect();
        crate::memory_governor::drop_file_cache(&paths);
    }
    leleka_memory::telemetry::set_settings(crate::serve_tuning::describe(&options, context_tokens, workers, None));
    // operator telemetry: GPU/RAM/CPU once a second, throughput and cache hits recorded per request
    leleka_memory::telemetry::set_context_max(u64::from(context_tokens));
    let _telemetry = leleka_memory::telemetry::start(gpu_probe(gpu_ordinal), Duration::from_secs(1));
    let mut stack = Some(stack);
    if shared.shutdown.load(Ordering::Acquire) {
        if let Some(stack) = stack.take() {
            let _ = stack.close();
        }
        return Err(load_failure(LoadPhase::Cancellation, unavailable("native load cancelled")));
    }
    shared.ready.store(true, Ordering::Release);
    crate::load_clock::lap("ready_published");
    if reply.send(Ok(loaded.clone())).is_err() {
        shared.ready.store(false, Ordering::Release);
        if let Some(stack) = stack.take() {
            let _ = stack.close();
        }
        drop(stack);
        let _ = Rc::try_unwrap(context).map(|c| c.close());
        return Ok(());
    }
    let mut unload_reply = None;
    let mut sweep = IdleSweep::new(Duration::from_secs(15), &clock);
    while !shared.shutdown.load(Ordering::Acquire) {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // sessions idle past the retention time give their host memory back
                if sweep.due(&clock)
                    && let Some(owner) = stack.as_mut()
                {
                    let expired = owner.prefix_expire_idle();
                    if expired > 0 {
                        use std::io::Write;
                        let _ = writeln!(
                            std::io::stderr().lock(),
                            "leleka-serve prefix retention: expired {expired} idle checkpoint(s); {}",
                            owner.prefix_metrics().unwrap_or_default()
                        );
                        publish_prefix_summary(owner, shared);
                    }
                }
                continue;
            }
            Err(_) => break,
            Ok(Command::Load(_, _, reply)) => {
                let _ = reply.send(Err(exhausted("unload the existing model before another load")));
            }
            Ok(Command::Reconfigure(text, reply)) => {
                let outcome = (|| -> Result<String, BackendError> {
                    let tuning =
                        crate::serve_tuning::Tuning::parse(&text).map_err(super::super::super::invalid_dynamic)?;
                    let mut next_options = options.clone();
                    let mut next_context = context_tokens;
                    let changed = tuning
                        .apply(&mut next_options, &mut next_context)
                        .map_err(super::super::super::invalid_dynamic)?;
                    if changed.is_empty() || stack.is_none() {
                        return Ok(crate::serve_tuning::describe(&options, context_tokens, workers, None).to_string());
                    }
                    use std::io::Write;
                    // The old stack is closed before the new one opens, so the new one's pinned host memory (K/V, rings, pools) must fit in
                    // what is free now. Refuse up front on a starved host instead of leaving the engine without a stack (live native run 2026-10-25).
                    if let Some(governor) = leleka_memory::Governor::global() {
                        let need = governor.policy().soft_floor.saturating_add(RECONFIGURE_HEADROOM_BYTES);
                        if let Some(available) =
                            governor.probe().effective_available().filter(|available| *available < need)
                        {
                            return Err(BackendError {
                                code: ErrorCode::ResourceExhausted,
                                message: format!(
                                    "reconfigure refused: only {} MiB of host memory are available and reopening the serve stack needs {} MiB (the soft floor plus {} MiB); free memory first or restart with `leleka up`; nothing was changed",
                                    available >> 20,
                                    need >> 20,
                                    RECONFIGURE_HEADROOM_BYTES >> 20
                                ),
                                retryable: false,
                            });
                        }
                    }
                    let _ = writeln!(
                        std::io::stderr().lock(),
                        "leleka-serve reconfigure: {changed:?}; reopening the serve stack"
                    );
                    let started = clock.now();
                    shared.ready.store(false, Ordering::Release);
                    if let Some(old) = stack.take() {
                        if old.close().is_err() {
                            shared.shutdown.store(true, Ordering::Release);
                            return Err(unavailable("Original serve stack cleanup failed during reconfigure"));
                        }
                    }
                    let open = |options: &OriginalServeOptions,
                                tokens: u32|
                     -> Result<(OriginalServeStack<'_, '_>, i32), BackendError> {
                        let config = stack_config(options, tokens)?;
                        let workers = config.cpu_workers;
                        let opened = OriginalServeStack::open(&binding, context.as_ref(), Rc::clone(&context), config)
                            .map_err(|failure| open_error(&failure))?;
                        Ok((opened, workers))
                    };
                    match open(&next_options, next_context) {
                        Ok((opened, w)) => {
                            publish_prefix_summary(&opened, shared);
                            stack = Some(opened);
                            options = next_options;
                            context_tokens = next_context;
                            workers = w;
                        }
                        Err(failure) => {
                            let _ = writeln!(
                                std::io::stderr().lock(),
                                "leleka-serve reconfigure failed: {}; reopening with the previous settings",
                                failure.message
                            );
                            match open(&options, context_tokens) {
                                Ok((again, w)) => {
                                    publish_prefix_summary(&again, shared);
                                    stack = Some(again);
                                    workers = w;
                                    shared.ready.store(true, Ordering::Release);
                                }
                                Err(_) => {
                                    shared.shutdown.store(true, Ordering::Release);
                                    // No stack is left and none can be built here: end the process a moment after the reply goes out so that the
                                    // supervisor starts a fresh engine instead of keeping a half-dead one.
                                    let _ = writeln!(
                                        std::io::stderr().lock(),
                                        "leleka-serve: reconfigure and rollback both failed; exiting so that the supervisor restarts the engine"
                                    );
                                    thread::spawn(|| {
                                        thread::sleep(Duration::from_secs(2));
                                        std::process::exit(70);
                                    });
                                    return Err(unavailable(
                                        "reconfigure failed and the previous settings could not be restored",
                                    ));
                                }
                            }
                            return Err(BackendError {
                                code: ErrorCode::InvalidRequest,
                                message: format!(
                                    "reconfigure refused: {}; the previous settings are back",
                                    failure.message
                                ),
                                retryable: false,
                            });
                        }
                    }
                    shared.ready.store(true, Ordering::Release);
                    leleka_memory::telemetry::set_context_max(u64::from(context_tokens));
                    let effective = crate::serve_tuning::describe(&options, context_tokens, workers, None);
                    leleka_memory::telemetry::set_settings(effective.clone());
                    let _ = writeln!(
                        std::io::stderr().lock(),
                        "leleka-serve reconfigure done in {:.1} s",
                        clock.since(started).as_secs_f64()
                    );
                    Ok(effective.to_string())
                })();
                let _ = reply.send(outcome);
            }
            Ok(Command::Unload(candidate, reply)) => {
                if candidate != loaded {
                    let _ = reply.send(Err(invalid("unknown loaded model handle")));
                } else {
                    unload_reply = Some(reply);
                    break;
                }
            }
            Ok(Command::Generate(candidate, request, cancel, reply)) => {
                let _guard = ActiveGuard(shared);
                if candidate != loaded {
                    let _ = reply.send(Err(invalid("unknown loaded model handle")));
                    continue;
                }
                if !shared.ready.load(Ordering::Acquire) {
                    let _ = reply.send(Err(unavailable("native model is not ready")));
                    continue;
                }
                let prompt = match prepare_prompt(&tokenizer, &request, context_tokens) {
                    Ok(prompt) => prompt,
                    Err(error) => {
                        let _ = reply.send(Err(error));
                        continue;
                    }
                };
                if !context_fits(prompt.len(), request.max_output_tokens as usize, context_tokens) {
                    let _ = reply.send(Err(exhausted("prompt and output exceed configured context")));
                    continue;
                }
                // memory admission: refuse before the first byte of work when the host is under pressure (the front end
                // answers 503 `memory_pressure` with Retry-After; the text is the contract: `<code>: retry_after=<s>: <why>`)
                if let Some(governor) = leleka_memory::Governor::global() {
                    let shape = leleka_memory::RequestShape {
                        prompt_tokens: prompt.len() as u64,
                        max_new_tokens: u64::from(request.max_output_tokens),
                        max_context: u64::from(context_tokens),
                    };
                    if let leleka_memory::Admission::Refuse(refusal) = governor.admit(&shape) {
                        let _ = reply.send(Err(BackendError {
                            code: ErrorCode::ResourceExhausted,
                            message: format!(
                                "{}: retry_after={}: {}",
                                refusal.code, refusal.retry_after_secs, refusal.message
                            ),
                            retryable: refusal.status == 503,
                        }));
                        continue;
                    }
                }
                let (sink, stream) =
                    GenerationSink::bounded_channel(QUEUE).map_err(|_| unavailable("generation queue unavailable"))?;
                if reply.send(Ok(stream)).is_err() {
                    continue;
                }
                let Some(owner) = stack.as_mut() else {
                    let _ = emit_terminal(
                        &sink,
                        GenerationTerminal::Failed {
                            code: ErrorCode::BackendUnavailable,
                            message: "Original serve stack is not available".into(),
                            retryable: false,
                        },
                        &clock,
                    );
                    continue;
                };
                let result = generate(
                    owner,
                    &tokenizer,
                    &sink,
                    &cancel,
                    shared,
                    eos,
                    &prompt,
                    &request,
                    options.spec_min_p,
                    &clock,
                );
                let terminal = match result {
                    Ok((reason, usage)) => GenerationTerminal::Completed { reason, usage },
                    Err(GenerationFailure::Cancelled) => GenerationTerminal::Cancelled,
                    Err(GenerationFailure::Backend(error)) => {
                        GenerationTerminal::Failed { code: error.code, message: error.message, retryable: false }
                    }
                };
                let _ = emit_terminal(&sink, terminal, &clock);
                publish_prefix_summary(owner, shared);
                if let Some(lost) = owner.health() {
                    // a lost physical owner cannot be repaired in place: stop serving, keep the process
                    // alive for an orderly unload
                    use std::io::Write;
                    let _ = writeln!(std::io::stderr().lock(), "leleka-serve stack health: class={lost:?}");
                    shared.ready.store(false, Ordering::Release);
                }
            }
        }
    }
    shared.ready.store(false, Ordering::Release);
    let stack_closed = match stack.take() {
        Some(stack) => stack.close().map_err(|_| unavailable("Original serve stack cleanup failed")),
        None => Ok(()),
    };
    // the stack's borrow of the context ends with it
    drop(stack);
    let closed = Rc::try_unwrap(context)
        .map_err(|_| unavailable("native context still borrowed"))?
        .close()
        .map_err(|_| unavailable("native context cleanup failed"));
    let closed = closed.and(stack_closed);
    if closed.is_err() {
        shared.shutdown.store(true, Ordering::Release);
    }
    if let Some(reply) = unload_reply {
        let _ = reply.send(closed);
    }
    Ok(())
}
