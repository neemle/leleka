//! Moved out of the parent module by STRA-338: fn synthetic_verifier.

#[allow(unused_imports)]
use super::*;

/// One synthetic verifier assembly: the window graphs T=1..=max_t and the commit graph are RECORDED
/// (`OriginalVerifier::record_all`) over uninitialised correctly sized weights of the given ggml kinds. This is
/// `original_serve_verifier::assemble` without the model: every sealed window module is loaded and every launch is
/// admitted (entry names, grids, shared sizes) exactly as in the serve path. Nothing is replayed.
#[allow(clippy::too_many_arguments)]
pub(super) fn synthetic_verifier<'ctx>(
    context: &'ctx Context<'ctx>,
    proj: &[u32],
    shared: &[u32],
    fmt: (u32, u32),
    max_t: usize,
    cells: usize,
    vocab: usize,
    head_kind: u32,
    embed_kind: u32,
) {
    use std::rc::Rc;
    let formats = need!("OriginalVerifyExpertFormats::new", OriginalVerifyExpertFormats::new([fmt; 48], 2560, 640));
    let blob = need!("formats.blob_bytes(0)", formats.blob_bytes(0));
    eprintln!("PREFLIGHT expert fmt gate/up={} down={} blob_bytes={blob}", fmt.0, fmt.1);
    let g = geometry(max_t, cells, blob);
    let layout = need!("OriginalVerifyExpertLayout::new", OriginalVerifyExpertLayout::new([blob; 48], blob));

    let size = |k: u32, n_in: usize, n_out: usize| native_head_row_bytes(k, n_in).map(|r| r * n_out);

    // ---- head rows and embedding rows
    let head_bytes = need!("head bytes", size(head_kind, 2560, vocab));
    let head = need!(
        "original_native_head",
        context.original_native_head(head_kind, 2560, vocab, &vec![0u8; head_bytes], NativeHeadDispatch::default())
    );
    let embed_bytes = need!("embed bytes", size(embed_kind, 2560, vocab));
    let embed =
        need!("original_native_embed", context.original_native_embed(embed_kind, 2560, vocab, &vec![0u8; embed_bytes]));

    // ---- the MTP drafter over the same head allocation (the serve stack lends `OriginalNativeOutput::mtp_head`)
    let mut mtp = if std::env::var("PROBE_DRAFT").map_or(true, |v| v != "0") {
        let head_weights = need!("head.retain_weights", head.retain_weights());
        synthetic_mtp(
            context,
            Some(head_weights),
            head_kind,
            vocab,
            env_usize("PROBE_MTP_MAX_T", 6),
            env_usize("PROBE_CAPACITY", 1024),
            false,
        )
    } else {
        None
    };

    // ---- weights (shared across layers where the binding allows it)
    macro_rules! buf {
        ($name:expr, $bytes:expr) => {
            need!($name, context.allocate($bytes))
        };
    }
    let mats: Vec<(usize, usize)> =
        vec![(2560, 10240), (2560, 6144), (6144, 2560), (2560, 512), (2560, 512), (2560, 12288), (6144, 2560)];
    let mut proj_bufs = Vec::new();
    for (i, (&(n_in, n_out), &k)) in mats.iter().zip(proj).enumerate() {
        let bytes = need!("projection bytes", size(k, n_in, n_out));
        proj_bufs.push(buf!(format!("alloc projection[{i}] kind {k} ({} MiB)", bytes >> 20), bytes));
    }
    let gdn_proj = || {
        (0..36)
            .map(|_| OriginalVerifyGdnProjections {
                qkv: OriginalVerifyNativeMatrix { kind: proj[0], buffer: &proj_bufs[0] },
                gate: OriginalVerifyNativeMatrix { kind: proj[1], buffer: &proj_bufs[1] },
                out: OriginalVerifyNativeMatrix { kind: proj[2], buffer: &proj_bufs[2] },
            })
            .collect::<Vec<_>>()
    };
    let qsa_proj = || {
        (0..12)
            .map(|_| OriginalVerifyQsaProjections {
                k: OriginalVerifyNativeMatrix { kind: proj[3], buffer: &proj_bufs[3] },
                v: OriginalVerifyNativeMatrix { kind: proj[4], buffer: &proj_bufs[4] },
                q: OriginalVerifyNativeMatrix { kind: proj[5], buffer: &proj_bufs[5] },
                out: OriginalVerifyNativeMatrix { kind: proj[6], buffer: &proj_bufs[6] },
            })
            .collect::<Vec<_>>()
    };
    // hyper-connection weights
    let hc_norm = buf!("alloc hc_norm", 10240 * 4);
    let hc_down = buf!("alloc hc_down", 320 * 10240 * 2);
    let hc_up = buf!("alloc hc_up", 10240 * 320 * 2);
    let hc_inject = buf!("alloc hc_inject", 4 * 10240 * 2);
    let half = || HcHalfBuffers { norm: &hc_norm, down: &hc_down, up: &hc_up, inject: &hc_inject };
    let ple_key = buf!("alloc ple_key", 10240 * 2560 * 2);
    let ple_value = buf!("alloc ple_value", 2560 * 2560 * 2);
    let ple_norm_key = buf!("alloc ple_norm_key", 10240 * 4);
    let ple_norm_query = buf!("alloc ple_norm_query", 10240 * 4);
    let ple_norm_conv = buf!("alloc ple_norm_conv", 10240 * 4);
    let ple_conv1d = buf!("alloc ple_conv1d", 4 * 10240 * 2);
    let ple_scratch = buf!("alloc ple_scratch", PLE_SCRATCH_BYTES);
    let ple_history = buf!("alloc ple_history", 9 * 10240 * 4);
    // QSA norms and indexer projections: pairwise disjoint per layer
    let mut qsa_bufs = Vec::new();
    for layer in 0..12 {
        let mut five = Vec::new();
        for bytes in [256 * 4, 256 * 4, 128 * 4, 128 * 2560 * 2, 4 * 128 * 2560 * 2] {
            five.push(buf!(format!("alloc qsa[{layer}] {bytes}"), bytes));
        }
        qsa_bufs.push(five);
    }
    let mut gamma_bufs = Vec::new();
    for i in 0..12 {
        gamma_bufs.push(buf!(format!("alloc gamma[{i}]"), 512));
    }
    // MoE: router, shared experts
    let router = buf!("alloc router", 512 * 2560 * 2);
    let gate_inp = buf!("alloc gate_inp_shexp", 2560 * 2);
    let sh_gate = buf!("alloc shared gate", need!("shared gate bytes", size(shared[0], 2560, 640)));
    let sh_up = buf!("alloc shared up", need!("shared up bytes", size(shared[1], 2560, 640)));
    let sh_down = buf!("alloc shared down", need!("shared down bytes", size(shared[2], 640, 2560)));
    // GDN non-matrix weights
    let conv = buf!("alloc gdn conv", 10240 * 4 * 4);
    let alpha = buf!("alloc gdn alpha", 48 * 2560 * 2);
    let beta = buf!("alloc gdn beta", 48 * 2560 * 2);
    let dt = buf!("alloc gdn dt", 48 * 4);
    let a = buf!("alloc gdn a", 48 * 4);
    let norm = buf!("alloc gdn norm", 128 * 4);
    eprintln!("PREFLIGHT synthetic verifier weights allocated={}MiB", context.allocated_bytes() >> 20);

    // The stack assembles a NEW verifier per request (bank, graphs, QSA journal) over the same MTP drafter; run PROBE_REQUESTS of them.
    let requests = env_usize("PROBE_REQUESTS", 6);
    let mut reset_snapshot = None;
    for request in 0..requests {
        eprintln!("PREFLIGHT ---- request {request}");
        if request > 0 {
            // the stack resets the draft ring to the empty prompt between requests
            if let Some((ring, _)) = mtp.as_mut() {
                let mut ws = need!("native_batch_workspace (ring reset)", context.native_batch_workspace());
                let empty = need!("ring.empty_snapshot (reset)", ring.empty_snapshot());
                let _ = step!("ring.restore(empty)", ring.restore(&mut ws, &empty));
                reset_snapshot = Some(empty);
            }
        }
        // ---- QSA owners, canonical GDN, verifier
        let mut indices = Vec::new();
        let mut mapped = Vec::new();
        let mut batch_ws = need!("native_batch_workspace", context.native_batch_workspace());
        for _ in 0..12 {
            indices.push(need!("original_qsa_resident_index", context.original_qsa_resident_index()));
            let mut journal = need!(
                "qsa_prompt_kv.into_original_mapped_journal",
                context.qsa_prompt_kv().and_then(|k| k.into_original_mapped_journal())
            );
            // the prompt path initialises the streamed-KV resolver lazily (append_resident_arena); a prompt of ONE token
            // never runs it, so the serve assembly calls `ensure_resolver` (epoch-preserving) before the capture.
            if std::env::var_os("PROBE_SKIP_RESOLVER_RESET").is_none() {
                let _ = need!("mapped_journal.ensure_resolver(workspace)", journal.ensure_resolver(&mut batch_ws));
            }
            mapped.push(journal);
        }
        let indices: [_; 12] = indices.try_into().ok().expect("12");
        let mapped: [_; 12] = mapped.try_into().ok().expect("12");
        let rope = OriginalVerifyRope {
            theta_scale: 1e7f32.powf(-2.0 / 64.0),
            freq_scale: 1.0,
            corr_low: 0.0,
            corr_high: 0.0,
            ext_factor: 0.0,
            magnitude: 1.0,
            positions: None,
            angles: None,
        };
        let gamma: [&DeviceBuffer<'ctx>; 12] = std::array::from_fn(|i| &gamma_bufs[i]);
        let qsa_journal = need!(
            "OriginalVerifyQsaJournal::new",
            OriginalVerifyQsaJournal::new(context, indices, mapped, gamma, rope)
        );
        let states = vec![0.0f32; 128 * 48 * 128];
        let histories = vec![0.0f32; 10240 * 3];
        let mut canonical = need!(
            "original_verify_canonical_gdn",
            context.original_verify_canonical_gdn(
                std::array::from_fn(|_| states.as_slice()),
                std::array::from_fn(|_| histories.as_slice())
            )
        );
        let before_verifier = context.allocated_bytes();
        let mut verifier = need!(
            "OriginalVerifier::new",
            OriginalVerifier::<OriginalVerifyWindowResources<'_, 'ctx>>::new(context, g)
        );
        eprintln!(
            "PREFLIGHT verifier bank device={}MiB mapped_host={}MiB (context allocated {}MiB -> {}MiB)",
            context.allocated_bytes().saturating_sub(before_verifier) >> 20,
            verifier.bank().map(|b| b.mapped_bytes()).unwrap_or(0) >> 20,
            before_verifier >> 20,
            context.allocated_bytes() >> 20
        );

        // ---- one aggregate per window width plus the commit graph
        let mut windows = Vec::new();
        for t in 1..=max_t + 1 {
            let window_t = if t <= max_t { t } else { max_t };
            let gdn_weights: [OriginalVerifyGdnWeights<'_, 'ctx>; 36] = std::array::from_fn(|_| {
                OriginalVerifyGdnWeights { conv: &conv, alpha: &alpha, beta: &beta, dt: &dt, a: &a, norm: &norm }
            });
            let bank = need!("verifier.bank()", verifier.bank());
            let journal = need!(
                format!("gdn_journal(t={window_t})"),
                bank.gdn_journal(&mut canonical, gdn_weights, Some(&ple_history))
            );
            let head_rows = need!(format!("head.rows({window_t})"), head.rows(window_t));
            let resources = need!(
                format!("OriginalVerifyResources::new(t={window_t})"),
                OriginalVerifyResources::new(context, journal, Rc::clone(&qsa_journal), head_rows)
            );
            let embed_rows = need!(format!("embed.rows({window_t})"), embed.rows(window_t));
            let w = need!(
                format!("OriginalVerifyWindowResources::new(t={window_t})"),
                OriginalVerifyWindowResources::new(context, resources, embed_rows, layout.clone(), window_t)
            );
            let w = need!(
                "with_projections",
                OriginalVerifyProjBinding::new(context, &g, gdn_proj(), qsa_proj()).and_then(|p| w.with_projections(p))
            );
            let layers: Vec<_> = (0..48).map(|_| HcLayerBuffers { attention: half(), ffn: half() }).collect();
            let output = HcOutputBuffers { norm: &hc_norm, down: &hc_down, up: &hc_up };
            let ple = PleBuffers {
                key: PleKeyBuffer::Bf16(&ple_key),
                value: &ple_value,
                norm_key: &ple_norm_key,
                norm_query: &ple_norm_query,
                norm_conv: &ple_norm_conv,
                conv1d: &ple_conv1d,
                scratch: &ple_scratch,
                history: &ple_history,
            };
            let w = need!(
                "with_gr",
                OriginalVerifyGrBinding::new(context, layers, output, Some(ple)).and_then(|b| w.with_gr(b))
            );
            let qsa_layers: [OriginalVerifyQsaLayerWeights<'_, 'ctx>; 12] =
                std::array::from_fn(|i| OriginalVerifyQsaLayerWeights {
                    attn_q_norm: &qsa_bufs[i][0],
                    attn_k_norm: &qsa_bufs[i][1],
                    index_q_norm: &qsa_bufs[i][2],
                    index_k_proj: &qsa_bufs[i][3],
                    index_q_proj: &qsa_bufs[i][4],
                });
            let w =
                need!("with_qsa", OriginalVerifyQsaBinding::new(context, g, qsa_layers).and_then(|b| w.with_qsa(b)));
            let moe_layers: Vec<_> = (0..48)
                .map(|_| OriginalVerifyMoeLayerWeights {
                    router: &router,
                    gate_inp_shexp: &gate_inp,
                    gate_shexp: &sh_gate,
                    gate_shexp_type: shared[0],
                    up_shexp: &sh_up,
                    up_shexp_type: shared[1],
                    down_shexp: &sh_down,
                    down_shexp_type: shared[2],
                })
                .collect();
            let w = need!(
                "with_moe",
                OriginalVerifyMoeBinding::new(context, &g, moe_layers, formats.clone()).and_then(|b| w.with_moe(b))
            );
            windows.push(Some(w));
        }
        let commit = windows.pop().flatten().expect("commit aggregate");
        let started = std::time::Instant::now();
        let recorded = verifier.record_all(
            OriginalVerifyWindowPolicy::mode17(),
            |t| windows.get_mut(t - 1).and_then(Option::take).ok_or(Error::InvalidQwenShape),
            commit,
        );
        eprintln!("PREFLIGHT after record_all: context allocated {}MiB", context.allocated_bytes() >> 20);
        let recorded_ok = recorded.is_ok();
        let _ = step!(format!("record_all (T=1..{max_t} + commit) in {:?}", started.elapsed()), recorded);
        drop(windows);
        let mut last_checkpoint = None;
        let mut last_prefix = None;
        if recorded_ok && std::env::var("PROBE_REPLAY").map_or(true, |v| v != "0") {
            // Replay the recorded graphs over zero weights: the host plays the all-CPU expert pool (zeros) and the
            // empty GPU plan. This runs every captured kernel with its real launch parameters (shared-memory
            // attributes, grids, the doorbell/ring spin kernels). A stuck window ends after the 20 s doorbell timeout.
            let mut position = 0usize;
            let mut publish_ws = need!("native_batch_workspace (publish)", context.native_batch_workspace());
            // the penalty-history stage of the stack: 8 rows x 4096 ids, -1 where unavailable
            let mut history = need!("alloc penalty history", context.allocate(4096 * 8 * 4));
            let _ = step!("penalty history init", history.copy_from(&vec![0xffu8; 4096 * 8 * 4]));
            // windows: greedy t=1,2,max_t, then SAMPLED (penalties, every sampler path) t=3
            // Round shape of the serve loop: a T=1 window + draft, then a full T=max_t window that accepts `a+1` rows (a cycles
            // through PROBE_ACCEPTED_ROWS per request) + draft with the ring still anchored at the previous speculative snapshot.
            let rows_list = env_list("PROBE_ACCEPTED_ROWS", "0,1,2,3,4,5");
            let a = rows_list[request % rows_list.len().max(1)] as usize % max_t;
            // (window rows, sampler, rows kept by the commit, draft after the commit)
            let plan: Vec<(usize, Option<SamplerPath>, usize, bool)> = vec![
                (1, None, 1, true),
                (max_t, None, a + 1, true),
                (2, None, 2, false),
                (3, Some(SamplerPath::Split), 3, false),
                (2, Some(SamplerPath::OneBlock), 2, false),
                (2, Some(SamplerPath::Old), 2, false),
            ];
            let mut ring_prior: Option<MtpInt8Snapshot> = None;
            for (t, sampled, keep, draft_after) in plan {
                let tokens: Vec<i32> = (0..t).map(|i| 100 + i as i32).collect();
                let ple = vec![0.0f32; t * 2560];
                let mut params = SamplerParams::default();
                params.greedy = sampled.is_none();
                params.temperature = if sampled.is_some() { 0.7 } else { 0.0 };
                params.seed = 1;
                if sampled.is_some() {
                    params.top_k = 20;
                    params.top_p = 0.95;
                    params.min_keep = 1;
                    params.penalty_last_n = 64;
                    params.penalty_repeat = 1.1;
                }
                let sampling = NativeHeadSampling {
                    position: position as u64,
                    params,
                    history: sampled.map(|_| &history),
                    history_len: if sampled.is_some() { 64 } else { 0 },
                    path: sampled.unwrap_or(SamplerPath::Split),
                    enabled: sampled.is_some(),
                };
                let started = std::time::Instant::now();
                let mut groups_seen = 0usize;
                let result = verifier.run(&tokens, position, Some(&ple), sampling, |_rows, sink, _copy| {
                    groups_seen += 1;
                    sink.with_output(|out| {
                        out.fill(0.0);
                        Ok(())
                    })
                });
                let mut selection = None;
                let mut completed = None;
                match step!(
                    format!(
                        "verifier.run(t={t}, position={position}, sampler={sampled:?}) in {:?}, {groups_seen} pool groups",
                        started.elapsed()
                    ),
                    result
                ) {
                    Some(window) => {
                        eprintln!("PREFLIGHT window t={t} sampled ids {:?}", window.selection.ids());
                        completed = step!("verifier.completed_window", verifier.completed_window());
                        selection = Some(window.selection);
                    }
                    None => break,
                }
                // alternate the synchronous and the asynchronous (event) commit; the next run / read joins the event
                let async_commit = t == 2;
                if step!(
                    format!("verifier.commit(keep={keep}, async={async_commit})"),
                    verifier.commit(keep, async_commit)
                )
                .is_none()
                {
                    break;
                }
                // the reads `OriginalServeHost::publish_committed` / `settle_state` make after a commit
                let _ = step!("verifier.accepted_tokens", verifier.accepted_tokens().map(|a| a.len()));
                last_checkpoint = step!(
                    "with_committed_qsa(0).checkpoint",
                    verifier.with_committed_qsa(0, |index| index.checkpoint(&mut publish_ws))
                );
                last_prefix = step!("qsa_journal.committed_mapped_prefix(0)", qsa_journal.committed_mapped_prefix(0));
                let _ = step!(
                    "with_committed_gdn(0)",
                    verifier.with_committed_gdn(0, |values, history| Ok((values.len(), history.len())))
                );
                if draft_after {
                    if let (Some((ring, actor)), Some(selection), Some(done)) =
                        (mtp.as_mut(), selection.take(), completed.take())
                    {
                        // `OriginalServeHost::draft_committed`: the MTP drafter over the completed window (first call records its graphs)
                        actor.set_prompt_len(1);
                        actor.set_max_drafts(3);
                        let policy = OriginalMtpFullPolicy {
                            native_router: true,
                            legacy_router_mode: 0,
                            native_shared_scalar: true,
                            native_combine: true,
                            old_grouped_s2: false,
                            native_final_gr: true,
                            fp32_final_gr: false,
                            gr: OriginalMtpGrVariant::Plain,
                            kv: DraftKvPolicy::original_int8(1e7f32.powf(-2.0 / 64.0)),
                            coupled_j: None,
                        };
                        // the draft session restores a stored checkpoint and uses that very snapshot as `prior`
                        let prior = match (ring_prior.take(), reset_snapshot.take()) {
                            (Some(speculative), _) => Some(speculative),
                            (None, Some(restored)) => Some(restored),
                            (None, None) => step!("ring.empty_snapshot", ring.empty_snapshot()),
                        };
                        if let Some(prior) = prior {
                            let started = std::time::Instant::now();
                            eprintln!(
                                "PREFLIGHT draft: window t={t} position={position} accepted_row={} ring_prior_end={}",
                                keep - 1,
                                prior.next_position()
                            );
                            let drafted =
                                actor.draft_from_verifier(ring, &prior, done, selection, keep - 1, 0.0, &policy);
                            if let Some(d) = step!(
                                format!("actor.draft_from_verifier(t={t}, a={}) in {:?}", keep - 1, started.elapsed()),
                                drafted
                            ) {
                                eprintln!(
                                    "PREFLIGHT   drafted ids {:?}, ring snapshot end {}",
                                    d.ids(),
                                    d.final_snapshot().next_position()
                                );
                                ring_prior = Some(d.final_snapshot().clone());
                            }
                            let _ = step!("actor.idle", actor.idle());
                        }
                    }
                }
                position += keep;
            }
        }
        // `disassemble`: closing the verifier must succeed after a request that drafted, or the stack is marked broken
        if std::env::var_os("PROBE_NO_RELEASE").is_none() {
            if let Some((_, actor)) = mtp.as_mut() {
                let _ = step!(
                    format!("actor.release_verifier_bindings (request {request})"),
                    actor.release_verifier_bindings()
                );
            }
        }
        let _ = step!(format!("verifier.close (request {request})"), verifier.close());
        // `recover` + `adopt_qsa_owners`: the journal gives the twelve owners back and each is rolled back to the session's witness
        if let Some((mut indices, mut mapped)) = step!(
            format!("OriginalVerifyQsaJournal::into_owners (request {request})"),
            OriginalVerifyQsaJournal::into_owners(qsa_journal)
        ) {
            if let (Some(cp), Some(prefix)) = (last_checkpoint.take(), last_prefix.take()) {
                let mut ws = need!("native_batch_workspace (adopt)", context.native_batch_workspace());
                let _ = step!("owner index.restore(checkpoint)", indices[0].restore(&mut ws, &cp));
                let _ = step!("owner kv.rollback(prefix)", mapped[0].rollback(&mut ws, &prefix));
            }
            drop((indices, mapped));
        }
    }
    if let Some((ring, actor)) = mtp {
        let _ = step!("mtp actor.close", actor.close());
        let _ = step!("mtp ring.close", ring.close());
    }
}
