//! The owner-side Load: bind the sources, open CUDA, build the caches, then serve generations until Unload.
use super::*;

pub(super) fn serve_load(
    config: &NativeBackendConfig,
    rx: &Receiver<Command>,
    shared: &Shared,
    model: ModelDescriptor,
    requested: RuntimeConfig,
    reply: &Reply<LoadedModel>,
    identity_and_observer: (
        u64,
        u64,
        Option<&EvaluationObserver>,
        EvaluationExecution,
        Option<&OptimizedBackendConfig>,
        Option<&original_serve::OriginalServeOptions>,
    ),
) -> Result<(), BackendError> {
    let (instance, serial, observer, execution, optimized, original) = identity_and_observer;
    let identity = (instance, serial);
    crate::load_clock::begin();
    validate_load(&model, &requested).map_err(|e| load_failure(LoadPhase::Config, e))?;
    // Only the single-token step consults the KAR expert source. The MTP flow
    // prefills prompt tiles and verifies draft windows through chunked/grouped
    // MoE paths that read the GGUF experts, so combining them would build the
    // KV cache from one expert set and decode from another. Refuse, not mix.
    if config.kar_expert_source.is_some()
        && matches!(
            requested.inference_mode,
            InferenceMode::ExperimentalMtp { .. }
        )
    {
        return Err(load_failure(
            LoadPhase::Selection,
            unsupported("KAR expert source does not support the MTP flow"),
        ));
    }
    // Experimental modes: validate the combination with the Original's selection rules and refuse cheaply,
    // before any model byte is read, while nothing in the forward pass consumes them.
    let experimental_plan = experimental_modes::plan(&config.experimental)
        .and_then(|plan| experimental_modes::ensure_consumed(&plan).map(|()| plan))
        .map_err(|e| load_failure(LoadPhase::Config, experimental_error(e)))?;
    // EXPERIMENTAL (LELEKA_ORIGINAL_SERVE_GGUF_PLE=1, profile rtx5090-32g-gguf-ple): the native-PLE MTP load is a valid Original-serve load, only with no KAR source configured
    let gguf_ple_load = matches!(&requested.inference_mode,
            InferenceMode::ExperimentalMtp { profile_id } if profile_id == NATIVE_MTP_PROFILE)
        && std::env::var("LELEKA_ORIGINAL_SERVE_GGUF_PLE").is_ok_and(|v| v == "1")
        && config.kar_ple_source.is_none()
        && config.kar_ple_inherited.is_none();
    if original.is_some()
        && (observer.is_some()
            || optimized.is_some()
            || config.kar_expert_source.is_some()
            || experimental_plan.is_some()
            || !(gguf_ple_load
                || matches!(&requested.inference_mode,
                    InferenceMode::ExperimentalMtp { profile_id } if profile_id == KAR_MTP_PROFILE)))
    {
        // booleans only (no model or request data): which of the gate's conditions refused the load
        {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "leleka-load detail: observer={} optimized={} kar_expert={} experimental={} gguf_env={} kar_source={} mode={}",
                observer.is_some(),
                optimized.is_some(),
                config.kar_expert_source.is_some(),
                experimental_plan.is_some(),
                std::env::var("LELEKA_ORIGINAL_SERVE_GGUF_PLE").is_ok_and(|v| v == "1"),
                config.kar_ple_source.is_some() || config.kar_ple_inherited.is_some(),
                match &requested.inference_mode {
                    InferenceMode::ExperimentalMtp { profile_id } => profile_id.as_str(),
                    _ => "other",
                }
            );
        }
        return Err(load_failure(
            LoadPhase::Selection,
            invalid(
                "Original serve requires explicit KAR PLE MTP Load without observer, optimized owners, a KAR expert source or an experimental mode",
            ),
        ));
    }
    if matches!(
        execution,
        EvaluationExecution::ExperimentalResidentMmq
            | EvaluationExecution::ExperimentalNativeResidentMmq
            | EvaluationExecution::ExperimentalNativeIntegerIq3Mmq
    ) && (!matches!(&requested.inference_mode,
            InferenceMode::ExperimentalMtp { profile_id } if profile_id == KAR_MTP_PROFILE)
        || observer.is_none())
    {
        return Err(load_failure(
            LoadPhase::Selection,
            invalid("resident MMQ evaluation requires explicit KAR PLE MTP Load"),
        ));
    }
    if execution == EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr
        && !gguf_ple_load
        && !matches!(&requested.inference_mode,
            InferenceMode::ExperimentalMtp { profile_id } if profile_id == KAR_MTP_PROFILE)
    {
        return Err(load_failure(
            LoadPhase::Selection,
            invalid("IQ3 windowed256 retained GR experiment requires explicit KAR PLE MTP Load"),
        ));
    }
    if execution == EvaluationExecution::ExperimentalWindowed256RetainedGr
        && (!matches!(&requested.inference_mode,
            InferenceMode::ExperimentalMtp { profile_id } if profile_id == KAR_MTP_PROFILE)
            || observer.is_none())
    {
        return Err(load_failure(
            LoadPhase::Selection,
            invalid("windowed256 retained GR evaluation requires explicit KAR PLE MTP Load"),
        ));
    }
    validate_kar_selection(
        &requested,
        config.kar_ple_source.is_some() || config.kar_ple_inherited.is_some(),
    )
    .map_err(|e| load_failure(LoadPhase::Selection, e))?;
    validate_mtp_selection(&requested, config.mtp_source.is_some())
        .map_err(|e| load_failure(LoadPhase::Selection, e))?;
    if requested
        .gpu_memory_limit_bytes
        .is_some_and(|limit| limit < config.gpu_budget_bytes)
    {
        return Err(load_failure(
            LoadPhase::Config,
            exhausted("requested memory ceiling is below native owner budget"),
        ));
    }
    // The memory budget, before a single model byte is read: refuse with numbers when the fixed footprint does not fit,
    // otherwise size the caches from what is left and keep the sealed KAR memfd resident (`docs/memory-safety.md`).
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    ))]
    let memory_governor = match original {
        Some(options) => {
            let g = crate::memory_governor::startup(&crate::memory_governor::StartArgs {
                kv_resident: options
                    .kv_resident
                    .unwrap_or(leleka_cuda_driver::KV_RESIDENT_DEFAULT_CELLS),
                gpu_budget_bytes: config.gpu_budget_bytes,
                kar_file_backed: config
                    .kar_ple_inherited
                    .as_ref()
                    .map(InheritedKarArchive::file_backed),
                kar_sparse_bytes: config
                    .kar_ple_inherited
                    .as_ref()
                    .and_then(InheritedKarArchive::sparse_extents)
                    .map(|spans| leleka_memory::lock::spans_bytes(&spans)),
                expert_source_mapped: options.expert_source == original_serve::ExpertSource::Mapped,
                prefix: options.prefix_cache.as_ref().map(|p| p.budget_bytes),
                prompt_cache: options.prompt_cache,
            })
            .map_err(|e| load_failure(LoadPhase::Config, e))?;
            if let Some(archive) = config.kar_ple_inherited.as_ref() {
                crate::memory_governor::guard_archive(g, archive)
                    .map_err(|e| load_failure(LoadPhase::Config, e))?;
            }
            Some(g)
        }
        None => None,
    };
    let streamed_spill = optimized.is_some_and(|options| {
        matches!(
            options.policy,
            OptimizedOwnerPolicy::StreamedSpill
                | OptimizedOwnerPolicy::RetainedScratch
                | OptimizedOwnerPolicy::ResidentOwners
                | OptimizedOwnerPolicy::AdaptiveSlots
        )
    });
    let retained_scratch = optimized.is_some_and(|options| {
        matches!(
            options.policy,
            OptimizedOwnerPolicy::RetainedScratch
                | OptimizedOwnerPolicy::ResidentOwners
                | OptimizedOwnerPolicy::AdaptiveSlots
        )
    });
    let adaptive_slots =
        optimized.is_some_and(|options| options.policy == OptimizedOwnerPolicy::AdaptiveSlots);
    let resident_owners = optimized.is_some_and(|options| {
        matches!(
            options.policy,
            OptimizedOwnerPolicy::ResidentOwners | OptimizedOwnerPolicy::AdaptiveSlots
        )
    });
    // The Original path (no capture variants) verifies shard 0, shard 1 and the inherited archive at once;
    // the capture variants of the optimized modes read shard 0 incrementally and keep the sequential order.
    let parallel_sources = !resident_owners && !streamed_spill;
    let archive_wanted = matches!(&requested.inference_mode, InferenceMode::ExperimentalMtp { profile_id } if profile_id == KAR_MTP_PROFILE);
    let mut prefetched = if parallel_sources {
        Some(verify_sources_parallel(config, archive_wanted))
    } else {
        None
    };
    let (shard0, expert_capture) = (if let Some(sources) = prefetched.as_mut() {
        std::mem::replace(&mut sources.shard0, Err(String::new()))
            .map(|shard| (shard, None))
            .map_err(|_| ())
    } else if resident_owners {
        Qwen4ExpArtifact::open_shard0_with_expert_capture_incremental(
            &config.shard0,
            SHARD0,
            config
                .kar_ple_inherited
                .as_ref()
                .map(InheritedKarArchive::expert_capture_observation),
        )
        .map(|(shard, capture)| (shard, Some(capture)))
        .map_err(|_| ())
    } else if streamed_spill {
        // Borrow metadata only from the operator's actual owned sealed archive.
        // Capture's provisional errors remain deferred to the old bank boundary;
        // original whole SHA/index failure order still determines model validity.
        Qwen4ExpArtifact::open_shard0_with_expert_capture(
            &config.shard0,
            SHARD0,
            config
                .kar_ple_inherited
                .as_ref()
                .map(InheritedKarArchive::expert_capture_observation),
        )
        .map(|(shard, capture)| (shard, Some(capture)))
        .map_err(|_| ())
    } else {
        VerifiedGgufFile::open(&config.shard0, SHARD0)
            .map(|shard| (shard, None))
            .map_err(|_| ())
    })
    .map_err(|_| {
        load_failure(
            LoadPhase::Shard0,
            invalid("pinned shard 0 verification failed"),
        )
    })?;
    crate::load_clock::lap("shard0_result");
    let shard1 = (if let Some(sources) = prefetched.as_mut() {
        std::mem::replace(&mut sources.shard1, Err(String::new())).map_err(|_| ())
    } else {
        VerifiedGgufFile::open(&config.shard1, SHARD1).map_err(|_| ())
    })
    .map_err(|_| {
        load_failure(
            LoadPhase::Shard1,
            invalid("pinned shard 1 verification failed"),
        )
    })?;
    crate::load_clock::lap("shard1_result");
    let mut prefetched_kar = prefetched.and_then(|sources| sources.kar);
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1)
        .map_err(|_| load_failure(LoadPhase::Artifact, invalid("pinned model binding failed")))?;
    let metadata = artifact.tokenizer();
    let tokenizer = Tokenizer::from_vocabulary(
        &metadata.model,
        &metadata.pre,
        metadata.tokens.clone(),
        metadata.merges.clone(),
        metadata.token_types.clone(),
    )
    .map_err(|_| {
        load_failure(
            LoadPhase::Tokenizer,
            invalid("verified tokenizer construction failed"),
        )
    })?;
    let eos = *metadata
        .special_ids
        .get("tokenizer.ggml.eos_token_id")
        .ok_or_else(|| load_failure(LoadPhase::Eos, invalid("verified EOS is absent")))?;
    crate::load_clock::lap("artifact_bind_and_tokenizer");
    // The Original-literal MTP drafter bank (mapped host image, page table, ring) is frozen at the trained
    // 262144-cell geometry (`MTP_ORIGINAL_MAX_CELLS`); it is refused, not resized, past it.
    if matches!(
        requested.inference_mode,
        InferenceMode::ExperimentalMtp { .. }
    ) && u64::from(config.context_tokens) > leleka_context::rope_scaling::TRAINED_CONTEXT
    {
        return Err(load_failure(
            LoadPhase::EffectiveMode,
            unsupported("the MTP drafter bank is frozen at the trained context"),
        ));
    }
    let mut binding = match &requested.inference_mode {
        InferenceMode::Native => ModelBinding::from_artifact(artifact),
        InferenceMode::ExperimentalKarPle { .. } => {
            if let Some(source) = config.kar_ple_inherited.as_ref() {
                ModelBinding::from_artifact_with_inherited_kar_ple(artifact, source)
            } else {
                let (source, staging) = config
                    .kar_ple_source
                    .as_ref()
                    .ok_or_else(|| unsupported("KAR PLE operator source is absent"))?;
                ModelBinding::from_artifact_with_pinned_kar_ple(artifact, source, staging)
            }
        }
        InferenceMode::ExperimentalMtp { profile_id } => {
            let (source, staging) = config
                .mtp_source
                .as_ref()
                .ok_or_else(|| unsupported("MTP operator source is absent"))?;
            if profile_id == KAR_MTP_PROFILE {
                if let Some(kar) = config.kar_ple_inherited.as_ref() {
                    match prefetched_kar.take() {
                        Some(verified) => verified.and_then(|verified| {
                            ModelBinding::from_artifact_with_verified_kar_mtp(
                                artifact, verified, source, staging,
                            )
                        }),
                        None => ModelBinding::from_artifact_with_inherited_kar_mtp(
                            artifact, kar, source, staging,
                        ),
                    }
                } else {
                    let (kar, kar_staging) = config
                        .kar_ple_source
                        .as_ref()
                        .ok_or_else(|| unsupported("KAR PLE operator source is absent"))?;
                    ModelBinding::from_artifact_with_pinned_kar_mtp(
                        artifact,
                        kar,
                        kar_staging,
                        source,
                        staging,
                    )
                }
            } else {
                ModelBinding::from_artifact_with_pinned_mtp(artifact, source, staging)
            }
        }
        _ => return Err(unsupported("experimental mode is not supported")),
    }
    .map_err(selected_binding_failure)?;
    crate::load_clock::lap("binding_kar_and_mtp_total");
    // Routed experts from a pinned KAR archive: verified whole (SHA-256 and
    // every payload CRC), mapped completely, and bound before publication.
    if let Some(kar_config) = config.kar_expert_source.as_ref() {
        if optimized.is_some() {
            return Err(load_failure(
                LoadPhase::Selection,
                invalid("KAR expert source is exclusive with the optimized owners"),
            ));
        }
        let source = KarExpertSource::open(kar_config).map_err(|error| {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "leleka-load phase={:?} class={error:?}",
                LoadPhase::SelectedBinding
            );
            invalid("KAR expert source admission failed")
        })?;
        binding = binding
            .with_kar_expert_source(source)
            .map_err(selected_binding_failure)?;
    }
    let (effective_mode, mode_identity_digest) =
        selected_bound_mode(&binding, &requested.inference_mode)
            .map_err(|e| load_failure(LoadPhase::EffectiveMode, e))?;
    let mode_identity_digest =
        if execution == EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr {
            execution_mode_digest(&mode_identity_digest)
        } else {
            mode_identity_digest
        };
    // The KAR expert identity changes model outputs, so it changes the mode.
    let mode_identity_digest = match binding.kar_expert_source() {
        Some(source) => kar_expert_mode_digest(&mode_identity_digest, source.identity_digest()),
        None => mode_identity_digest,
    };
    // An experimental mode changes model outputs, so it changes the mode (all-off leaves the digest alone).
    let mode_identity_digest =
        experimental_modes::mode_digest(&mode_identity_digest, &config.experimental);
    let mode_identity_digest = if original.is_some() {
        original_serve_execution_digest(&mode_identity_digest)
    } else {
        mode_identity_digest
    };
    if shared.shutdown.load(Ordering::Acquire) {
        return Err(load_failure(
            LoadPhase::Cancellation,
            unavailable("native load cancelled"),
        ));
    }
    // Only a bounded, pinned metadata file is read here. Complete source SHA
    // admission precedes Driver/Context allocation and cannot change on RPCs.
    let ranked_profile = optimized
        .and_then(|options| options.ranked_profile.as_ref())
        .map(read_ranked_expert_profile)
        .transpose()
        .map_err(|e| load_failure(LoadPhase::Selection, e))?;
    let queued_owners =
        optimized.is_some_and(|options| options.policy != OptimizedOwnerPolicy::Original);
    let mode_identity_digest = if let Some(options) = optimized {
        if queued_owners {
            let source = options.ranked_profile.as_ref().ok_or_else(|| {
                load_failure(
                    LoadPhase::Selection,
                    invalid("queued owners require ranked profile"),
                )
            })?;
            if adaptive_slots {
                adaptive_slots_execution_digest(&mode_identity_digest, &source.sha256)
            } else if resident_owners {
                resident_owners_execution_digest(&mode_identity_digest, &source.sha256)
            } else if retained_scratch {
                retained_scratch_execution_digest(&mode_identity_digest, &source.sha256)
            } else if streamed_spill {
                streamed_spill_execution_digest(&mode_identity_digest, &source.sha256)
            } else {
                queued_owners_execution_digest(&mode_identity_digest, &source.sha256)
            }
        } else {
            optimized_execution_digest(
                &mode_identity_digest,
                options
                    .ranked_profile
                    .as_ref()
                    .map(|source| source.sha256.as_str()),
            )
        }
    } else {
        mode_identity_digest
    };
    // Only this fresh unpublished selected binding can gain the raw RAM bank.
    // Complete GGUF/KAR/MTP admission already finished; no sessions or Ready exist.
    // The Original serve stack reads the same bank (CPU window tier, prompt arena); without it the stack's
    // arena fails with InputRead at Load. The operator picks the RAM copy (server) or the mappings (laptop).
    if optimized.is_some() || original.is_some() {
        let bank_stage =
            crate::memory_governor::begin("expert bank (resident copy or mappings)", None);
        (if streamed_spill {
            binding.adopt_resident_expert_capture(expert_capture.ok_or_else(|| {
                load_failure(
                    LoadPhase::SelectedBinding,
                    invalid("streamed expert capture absent"),
                )
            })?)
        } else if original
            .is_some_and(|options| options.expert_source == original_serve::ExpertSource::Mapped)
        {
            binding.load_mapped_expert_source()
        } else {
            binding.load_resident_expert_source()
        })
        .map_err(|error| {
            load_failure(
                LoadPhase::SelectedBinding,
                match error {
                    InputBindingError::Allocation => exhausted("resident expert RAM unavailable"),
                    InputBindingError::Read => unavailable("resident expert source read failed"),
                    _ => invalid("resident expert source admission failed"),
                },
            )
        })?;
        crate::memory_governor::end(bank_stage, None);
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if original
            .is_some_and(|options| options.expert_source == original_serve::ExpertSource::Resident)
        {
            crate::memory_governor::drop_file_cache(&[
                config.shard0.as_path(),
                config.shard1.as_path(),
            ]);
        }
        crate::load_clock::lap("expert_bank_admission");
        // LELEKA_HUGEPAGES (opt-in): coverage of the bank copies and a collapse of the ranges that fell back, now that the
        // shard page cache is gone and before the banks are page-locked.
        if let Some(report) = leleka_model_format::huge_pages::settle() {
            eprintln!("{report}");
            crate::load_clock::lap("expert_bank_huge_pages");
        }
        if shared.shutdown.load(Ordering::Acquire) {
            return Err(load_failure(
                LoadPhase::Cancellation,
                unavailable("native load cancelled"),
            ));
        }
    }
    let driver = Driver::load()
        .map_err(|_| load_failure(LoadPhase::Driver, unavailable("CUDA driver unavailable")))?;
    GPU_ORDINAL.store(config.gpu_device_ordinal, Ordering::Relaxed);
    let device = driver
        .device(config.gpu_device_ordinal as i32)
        .map_err(|_| load_failure(LoadPhase::Device, unavailable("CUDA device unavailable")))?;
    let context = Rc::new(
        device
            .create_context(config.gpu_budget_bytes as usize)
            .map_err(|_| {
                load_failure(
                    LoadPhase::Context,
                    exhausted("native CUDA context unavailable"),
                )
            })?,
    );
    crate::load_clock::lap("cuda_driver_and_context");
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    ))]
    if let Some(g) = memory_governor {
        crate::memory_governor::check_vram(g, context.as_ref(), config.gpu_budget_bytes)
            .map_err(|e| load_failure(LoadPhase::Context, e))?;
    }
    if binding.kar_expert_source().is_some() {
        // Fail at Load, not at the first token, if the KAR level-decode PTX is
        // unpinned or does not load on this device.
        probe_kar_level_decode(context.as_ref())
            .map_err(|e| load_failure(LoadPhase::Context, e))?;
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    ))]
    if let Some(options) = original {
        let loaded = LoadedModel {
            handle: format!(
                "native-{}-{}-{}",
                std::process::id(),
                identity.0,
                identity.1
            ),
            descriptor: model,
            load_config_version: LOAD_CONFIG_VERSION,
            effective_mode,
            mode_identity_digest,
        };
        loaded
            .validate_for_load(&loaded.descriptor, &requested)
            .map_err(|_| {
                load_failure(
                    LoadPhase::Identity,
                    unavailable("native load identity failed"),
                )
            })?;
        return original_serve::run(original_serve::Run {
            context_tokens: config.context_tokens,
            rx,
            shared,
            binding,
            context,
            tokenizer,
            eos,
            loaded,
            reply,
            options,
            model_files: vec![config.shard0.clone(), config.shard1.clone()],
        });
    }
    #[cfg(not(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    )))]
    if original.is_some() {
        return Err(load_failure(
            LoadPhase::Selection,
            unsupported("Original serve CUDA owners require Linux x86_64"),
        ));
    }
    if let Some(plan) = experimental_plan.as_ref() {
        // Fail at Load, not at the first token, if an experimental PTX is unpinned or does not load.
        probe_experimental(context.as_ref(), &config.experimental, plan)
            .map_err(|e| load_failure(LoadPhase::Context, e))?;
    }
    let output = if queued_owners {
        #[cfg(all(
            any(target_os = "linux", target_os = "windows"),
            target_arch = "x86_64"
        ))]
        {
            OutputStage::load_compact(&binding, context.as_ref())
        }
        #[cfg(not(all(
            any(target_os = "linux", target_os = "windows"),
            target_arch = "x86_64"
        )))]
        {
            return Err(unsupported("queued CUDA owners require Linux x86_64"));
        }
    } else {
        OutputStage::load(&binding, context.as_ref())
    }
    .map_err(|e| {
        load_forward_failure(
            LoadPhase::OutputHead,
            e,
            exhausted("native output head initialization failed"),
        )
    })?;
    let mut kar_cache = binding
        .kar_ple_binding()
        .map(|provider| KarPleCache::new(context.as_ref(), provider))
        .transpose()
        .map_err(|e| {
            load_forward_failure(
                LoadPhase::KarCache,
                e,
                exhausted("KAR PLE cache initialization failed"),
            )
        })?;
    // Immutable weights borrow this actor's stable external Context. MTP pack
    // and fixed dense stages are charged before the lazy MoE LRU can grow.
    // The ranked cache may preload only after every dense/router eager charge.
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    ))]
    let mut optimized_dense = if optimized.is_some() {
        Some(
            (if resident_owners {
                DenseWeightCache::new_qsa_selected_router_gr_batch_qk_attention_mtp_journal(
                    &binding,
                    context.as_ref(),
                )
            } else if retained_scratch {
                DenseWeightCache::new_qsa_selected_router_gr_batch_qk_attention(
                    &binding,
                    context.as_ref(),
                )
            } else if queued_owners {
                DenseWeightCache::new_qsa_selected_router_gr_batch(&binding, context.as_ref())
            } else {
                DenseWeightCache::new_qsa_selected_router(&binding, context.as_ref())
            })
            .map_err(|e| {
                load_forward_failure(
                    LoadPhase::DenseWeightCache,
                    e,
                    exhausted("optimized dense initialization failed"),
                )
            })?,
        )
    } else {
        None
    };
    #[cfg(not(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    )))]
    let mut optimized_dense: Option<DenseWeightCache<'_>> = None;
    let moe_result = if optimized.is_some() {
        #[cfg(all(
            any(target_os = "linux", target_os = "windows"),
            target_arch = "x86_64"
        ))]
        {
            match ranked_profile.as_deref() {
                Some(bytes) if adaptive_slots => {
                    MoeWeightCache::new_native_strata_adaptive_shared_permanent_mapped(&binding, context.as_ref(), bytes)
                        .and_then(|cache| {
                            match cache.strata_adaptive_witness(&binding) {
                                Ok(w) if w.initial_slots > 0 && w.resident_slots == w.initial_slots
                                    && w.pending_swaps == 0 && w.verified_windows == 0
                                    && w.routed_occurrences == 0 && w.resident_occurrences == 0 && w.cpu_occurrences == 0
                                    && w.completed_swaps == 0 && w.completed_swap_upload_bytes == 0
                                    && w.preload_upload_bytes == w.raw_slot_bytes as u64 => Ok(cache),
                                Ok(_) => { let _ = cache.close(); Err(crate::qwen_forward::contract::Error::IdentityMismatch) },
                                Err(primary) => { let _ = cache.close(); Err(primary) }
                            }
                        })
                }
                Some(bytes) if resident_owners => {
                    MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor_shared_permanent_learned_main_lru(
                        &binding, context.as_ref(), bytes,
                    ).and_then(|cache| {
                        match cache.learned_main_witness(&binding) {
                            Ok(w) => {
                                let check = (|| {
                                    let s = cache.shared_permanent_witness()?;
                                    if w.shared_matrices != 192 || s.descriptors != w.shared_matrices
                                        || s.bytes != w.shared_bytes || w.routed_matrices == 0
                                        || w.routed_bytes.checked_add(w.shared_bytes) != Some(w.main_bytes)
                                        || w.main_bytes > (24usize << 30) || w.metadata_bytes > (16usize << 20)
                                        || w.routed_matrices.checked_add(w.shared_matrices).is_none_or(|n| n > w.main_slot_limit)
                                        || w.historical_prefix == 0 || w.historical_routed_preload_bytes != w.routed_bytes
                                        || w.age < u64::try_from(w.routed_matrices + w.shared_matrices).map_err(|_| crate::qwen_forward::contract::Error::Overflow)?
                                        || s.roles != s.preload_roles
                                        || s.request_roles != [Default::default(); 7] || !s.successful_bytes_reconcile {
                                        return Err(crate::qwen_forward::contract::Error::IdentityMismatch);
                                    }
                                    let totals = s.roles.iter().try_fold([0u64; 5], |mut totals, c| {
                                        for (i, value) in [c.hits, c.fills, c.source_read_bytes, c.upload_bytes, c.eviction_bytes].into_iter().enumerate() {
                                            totals[i] = totals[i].checked_add(value).ok_or(crate::qwen_forward::contract::Error::Overflow)?;
                                        }
                                        Ok::<_, crate::qwen_forward::contract::Error>(totals)
                                    })?;
                                    if totals[0] != s.inclusive_hits || totals[1] != s.inclusive_misses
                                        || totals[2] != s.inclusive_source_read_bytes
                                        || totals[3] != s.inclusive_upload_bytes
                                        || totals[4] != s.inclusive_eviction_bytes {
                                        return Err(crate::qwen_forward::contract::Error::IdentityMismatch);
                                    }
                                    Ok(())
                                })();
                                match check { Ok(()) => Ok(cache), Err(primary) => { let _ = cache.close(); Err(primary) } }
                            },
                            Err(primary) => { let _ = cache.close(); Err(primary) }
                        }
                    })
                }
                Some(bytes) if streamed_spill => {
                    MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor(
                        &binding, context.as_ref(), bytes,
                    )
                }
                Some(bytes) if queued_owners => {
                    MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input(
                        &binding,
                        context.as_ref(),
                        bytes,
                    )
                }
                Some(bytes) => {
                    MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile(
                        &binding,
                        context.as_ref(),
                        bytes,
                    )
                }
                None => MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_lru(
                    &binding,
                    context.as_ref(),
                ),
            }
        }
        #[cfg(not(all(
            any(target_os = "linux", target_os = "windows"),
            target_arch = "x86_64"
        )))]
        {
            let _ = &ranked_profile;
            return Err(unsupported(
                "optimized CUDA execution requires Linux x86_64",
            ));
        }
    } else {
        match execution {
            EvaluationExecution::Native
            | EvaluationExecution::ExperimentalWindowed256RetainedGr => {
                MoeWeightCache::new(&binding, context.as_ref())
            }
            EvaluationExecution::ExperimentalResidentMmq => {
                MoeWeightCache::new_mmq(&binding, context.as_ref())
            }
            EvaluationExecution::ExperimentalNativeResidentMmq => {
                MoeWeightCache::new_native_mmq(&binding, context.as_ref())
            }
            EvaluationExecution::ExperimentalNativeIntegerIq3Mmq => {
                MoeWeightCache::new_native_integer_iq3_mmq(&binding, context.as_ref())
            }
            EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr => {
                MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv(
                    &binding,
                    context.as_ref(),
                )
            }
        }
    };
    let mut moe_cache = moe_result.map_err(|e| {
        if let Some(dense) = optimized_dense.take() {
            let _ = dense.close();
        }
        load_forward_failure(
            LoadPhase::MoeWeightCache,
            e,
            exhausted("MoE/MTP weight cache initialization failed"),
        )
    })?;
    // This fixed resident MTP charge never participates in the main LRU.
    // Fixed MTP and ranked main-cache preload are reported separately.
    let initial_cache_upload_bytes = moe_cache.counters().upload_bytes;
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    ))]
    let profile_preload_bytes = moe_cache.profile_preload_upload_bytes();
    #[cfg(not(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    )))]
    let profile_preload_bytes = 0;
    let mtp_resident_bytes = initial_cache_upload_bytes
        .checked_sub(profile_preload_bytes)
        .ok_or_else(|| {
            load_failure(
                LoadPhase::MoeWeightCache,
                invalid("cache preload accounting mismatch"),
            )
        })?;
    let dense_cache = if let Some(dense) = optimized_dense.take() {
        dense
    } else {
        DenseWeightCache::new(&binding, context.as_ref()).map_err(|e| {
            load_forward_failure(
                LoadPhase::DenseWeightCache,
                e,
                exhausted("dense weight cache initialization failed"),
            )
        })?
    };
    // The optional staging owner is empty after take; end its Context borrow.
    drop(optimized_dense);
    // Exercise only structural session initialization; no synthetic inference
    // or repeated model/GPU qualification is performed during load.
    let initial_session = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
    drop(initial_session);
    let loaded = LoadedModel {
        handle: format!(
            "native-{}-{}-{}",
            std::process::id(),
            identity.0,
            identity.1
        ),
        descriptor: model,
        load_config_version: LOAD_CONFIG_VERSION,
        effective_mode,
        mode_identity_digest,
    };
    loaded
        .validate_for_load(&loaded.descriptor, &requested)
        .map_err(|_| {
            load_failure(
                LoadPhase::Identity,
                unavailable("native load identity failed"),
            )
        })?;
    if shared.shutdown.load(Ordering::Acquire) {
        return Err(load_failure(
            LoadPhase::Cancellation,
            unavailable("native load cancelled"),
        ));
    }
    shared.ready.store(true, Ordering::Release);
    if reply.send(Ok(loaded.clone())).is_err() {
        shared.ready.store(false, Ordering::Release);
        return Ok(());
    }
    let mut unload_reply = None;
    // One live continuation, plus (operator opt-in) parked conversations with
    // the Original's best-prefix / slot / byte-budget policy. Disabled (the
    // default) this is exactly the former single resident prefix.
    let mut conversations = ResidentConversations::<PrefixSession<'_>>::new(
        ResidentPolicy::from_environment().unwrap_or_else(|reason| {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "leleka-conversation configuration-rejected reason={reason}; parking disabled"
            );
            ResidentPolicy::disabled()
        }),
    );
    while !shared.shutdown.load(Ordering::Acquire) {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(_) => break,
            Ok(Command::Load(_, _, reply)) => {
                conversations.clear();
                let _ = reply.send(Err(exhausted(
                    "unload the existing model before another load",
                )));
            }
            Ok(Command::Reconfigure(_, reply)) => {
                let _ = reply.send(Err(unsupported(
                    "this backend cannot be reconfigured at run time",
                )));
            }
            Ok(Command::Unload(candidate, reply)) => {
                conversations.clear();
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
                    conversations.clear();
                    let _ = reply.send(Err(invalid("unknown loaded model handle")));
                    continue;
                }
                if !shared.ready.load(Ordering::Acquire) {
                    conversations.clear();
                    let _ = reply.send(Err(unavailable("native model is not ready")));
                    continue;
                }
                let prompt = match prepare_prompt(&tokenizer, &request, config.context_tokens) {
                    Ok(prompt) => prompt,
                    Err(error) => {
                        conversations.clear();
                        let _ = reply.send(Err(error));
                        continue;
                    }
                };
                let (sink, stream) = GenerationSink::bounded_channel(QUEUE)
                    .map_err(|_| unavailable("generation queue unavailable"))?;
                if reply.send(Ok(stream)).is_err() {
                    conversations.clear();
                    continue;
                }
                // Take before attempting any work: no failed/cancelled request
                // may leave the entry it consumed behind. A candidate must be
                // for this handle, a strict token-prefix of the prompt, and
                // still validate against the device; a live session that is
                // not the one continuing is parked (when enabled), not lost.
                let old = conversations
                    .take_for(&prompt, |entry| {
                        if entry.loaded != loaded
                            || !append_compatible(&entry.continuation.tokens, &prompt)
                        {
                            return false;
                        }
                        match entry.continuation.decoder.validate_resume(
                            &binding,
                            &entry.session,
                            &entry.continuation.product,
                            &entry.continuation.tokens,
                        ) {
                            Ok(()) => true,
                            Err(crate::qwen_forward::contract::Error::CudaExecution) => {
                                // Dropping a poisoned session cannot mint a fresh
                                // healthy session on the same actor/context.
                                shared.ready.store(false, Ordering::Release);
                                false
                            }
                            Err(_) => false,
                        }
                    })
                    .map(|resumed| resumed.session);
                let (mut session, resume) = match old {
                    Some(entry) => (entry.session, Some(entry.continuation)),
                    None => (
                        QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context)),
                        None,
                    ),
                };
                let mut pending_prefix = None;
                let before_moe = moe_cache.counters();
                let before_dense = dense_cache.counters();
                let measured = observer.map(|_| {
                    std::cell::RefCell::new(measurement::Recorder::new(
                        &prompt,
                        request.max_output_tokens,
                    ))
                });
                let run = Generation {
                    measurement: measured.as_ref(),
                    execution,
                    binding: &binding,
                    output: &output,
                    kar_cache: kar_cache.as_mut(),
                    moe_cache: &mut moe_cache,
                    dense_cache: &dense_cache,
                    session: &mut session,
                    tokenizer: &tokenizer,
                    sink: &sink,
                    cancel: &cancel,
                    shared,
                    context_tokens: config.context_tokens,
                    eos,
                    mtp: matches!(loaded.effective_mode, InferenceMode::ExperimentalMtp { .. }),
                };
                let sampler = request_sampler(&request, clock_seed());
                let result = if !shared.ready.load(Ordering::Acquire) {
                    Err(GenerationFailure::Backend(unavailable(
                        "resident prefix unavailable",
                    )))
                } else if matches!(sampler, Err(_) | Ok(Some(_))) && run.mtp {
                    // Sampled drafting/verification (coupled draft sampling) is not wired.
                    Err(GenerationFailure::Backend(unsupported(
                        "sampling is unavailable with MTP",
                    )))
                } else if run.mtp {
                    generate_mtp_resume(
                        run,
                        &prompt,
                        request.max_output_tokens,
                        resume,
                        &mut pending_prefix,
                    )
                } else {
                    match sampler {
                        Ok(None) => generate(run, &prompt, request.max_output_tokens),
                        Ok(Some(params)) => {
                            match crate::qwen_forward::step_sampler::StepSampler::new(
                                params, &prompt,
                            )
                            .and_then(|plan| output.arm_sampler(plan))
                            {
                                Ok(()) => {
                                    let result = generate(run, &prompt, request.max_output_tokens);
                                    output.disarm_sampler();
                                    result
                                }
                                Err(_) => Err(GenerationFailure::Backend(unavailable(
                                    "sampling setup failed",
                                ))),
                            }
                        }
                        Err(_) => Err(GenerationFailure::Backend(invalid(
                            "unsupported generation request",
                        ))),
                    }
                };
                {
                    use std::io::Write;
                    let after_moe = moe_cache.counters();
                    let after_dense = dense_cache.counters();
                    let outcome = match &result {
                        Ok(_) => "completed",
                        Err(GenerationFailure::Cancelled) => "cancelled",
                        Err(GenerationFailure::Backend(_)) => "failed",
                    };
                    // Resident main bytes are successful uploads less successful
                    // LRU frees; eager MTP/dense weights are never eviction victims.
                    let main_resident = after_moe
                        .upload_bytes
                        .saturating_sub(mtp_resident_bytes)
                        .saturating_sub(after_moe.eviction_bytes);
                    let _ = writeln!(
                        std::io::stderr().lock(),
                        "leleka-weight-cache phase=generation outcome={outcome} hits={} misses={} source_bytes={} upload_bytes={} eviction_bytes={} dense_hits={} dense_source_bytes={} dense_upload_bytes={} resident_main_bytes={} resident_dense_bytes={} resident_mtp_bytes={} context_allocated_bytes={}",
                        after_moe.hits.saturating_sub(before_moe.hits),
                        after_moe.misses.saturating_sub(before_moe.misses),
                        after_moe.read_bytes.saturating_sub(before_moe.read_bytes),
                        after_moe
                            .upload_bytes
                            .saturating_sub(before_moe.upload_bytes),
                        after_moe
                            .eviction_bytes
                            .saturating_sub(before_moe.eviction_bytes),
                        after_dense.hits.saturating_sub(before_dense.hits),
                        after_dense
                            .read_bytes
                            .saturating_sub(before_dense.read_bytes),
                        after_dense
                            .upload_bytes
                            .saturating_sub(before_dense.upload_bytes),
                        main_resident,
                        after_dense.upload_bytes,
                        mtp_resident_bytes,
                        context.allocated_bytes()
                    );
                }
                // Length truncation is not admitted as a reusable public result.
                let completed = matches!(&result, Ok((FinishReason::Stop, _)));
                let measured_usage = match &result {
                    Ok((_, usage)) => Some((
                        usage.input_tokens,
                        usage.output_tokens,
                        usage.reused_input_tokens,
                    )),
                    Err(_) => None,
                };
                let measured_completed = result.is_ok();
                let measured_stopped = completed;
                let terminal = match result {
                    Ok((reason, usage)) => GenerationTerminal::Completed { reason, usage },
                    Err(GenerationFailure::Cancelled) => GenerationTerminal::Cancelled,
                    Err(GenerationFailure::Backend(error)) => GenerationTerminal::Failed {
                        code: error.code,
                        message: error.message,
                        retryable: false,
                    },
                };
                // Terminal publication is bounded too; after transport loss,
                // closing without a terminal is reported as MissingTerminal.
                let terminal_published = emit_terminal(&sink, terminal).is_ok();
                let pending_prefix = terminal_admit(
                    pending_prefix,
                    completed,
                    terminal_published,
                    cancel.load(Ordering::Acquire),
                    shared.shutdown.load(Ordering::Acquire),
                    sink.is_closed(),
                    shared.ready.load(Ordering::Acquire),
                );
                if let (Some(observer), Some(measured)) = (observer, measured) {
                    let snapshot = |m: crate::qwen_forward::moe_weight_cache::WeightCacheCounters, d: crate::qwen_forward::dense_weight_cache::DenseCacheCounters| CacheCounts {
                        expert_hits:m.hits, expert_misses:m.misses, expert_source_bytes:m.read_bytes, expert_upload_bytes:m.upload_bytes, expert_eviction_bytes:m.eviction_bytes,
                        dense_hits:d.hits,dense_source_bytes:d.read_bytes,dense_upload_bytes:d.upload_bytes,
                    };
                    let record = measured.into_inner().finish(
                        snapshot(before_moe, before_dense),
                        snapshot(moe_cache.counters(), dense_cache.counters()),
                        measured_completed,
                        measured_stopped,
                        terminal_published,
                        measured_usage,
                    );
                    if !measurement::notify(observer, record) {
                        use std::io::Write;
                        // Fixed delivery status only; no request, IDs, paths or data.
                        let _ = writeln!(
                            std::io::stderr().lock(),
                            "leleka-evaluation observation-delivery=failed"
                        );
                    }
                }
                if let Some(continuation) = pending_prefix {
                    let committed = continuation.tokens.clone();
                    conversations.publish(
                        &committed,
                        PrefixSession {
                            loaded: loaded.clone(),
                            session,
                            continuation,
                        },
                    );
                }
                {
                    use std::io::Write;
                    for event in conversations.take_events() {
                        let _ = writeln!(std::io::stderr().lock(), "leleka-{event}");
                    }
                }
            }
        }
    }
    shared.ready.store(false, Ordering::Release);
    conversations.clear();
    drop(conversations);
    {
        use std::io::Write;
        let moe = moe_cache.counters();
        let dense = dense_cache.counters();
        let _ = writeln!(
            std::io::stderr().lock(),
            "leleka-weight-cache hits={} misses={} read_bytes={} upload_bytes={} eviction_bytes={} dense_hits={} dense_matrices={} dense_read_bytes={} dense_upload_bytes={}",
            moe.hits,
            moe.misses,
            moe.read_bytes,
            moe.upload_bytes,
            moe.eviction_bytes,
            dense.hits,
            dense.matrices,
            dense.read_bytes,
            dense.upload_bytes
        );
    }
    let moe_closed = moe_cache.close();
    let dense_closed = dense_cache.close();
    drop(kar_cache);
    drop(output);
    let closed = Rc::try_unwrap(context)
        .map_err(|_| unavailable("native context still borrowed"))?
        .close()
        .map_err(|_| unavailable("native context cleanup failed"));
    let closed = closed.and_then(|()| {
        if moe_closed.is_err() || dense_closed.is_err() {
            Err(unavailable("weight cache cleanup failed"))
        } else {
            Ok(())
        }
    });
    if closed.is_err() {
        shared.shutdown.store(true, Ordering::Release);
    }
    if let Some(reply) = unload_reply {
        let _ = reply.send(closed);
    }
    Ok(())
}
