//! The steps of `OriginalServeStack::open`: check the model shape, resolve the policies, load the weights (KAR,
//! embedding), in the order `open` runs them. Each step keeps its stage marks, notes and error context.

use super::{
    Context, DenseWeightCache, DraftAttachmentTables, DraftAttachmentTarget, Error, ExecutorOpening, ExecutorSizing,
    ExecutorTarget, KarPleCache, ModelBinding, MoeWeightCache, NativeHeadDispatch, OriginalMtpFullOwner,
    OriginalNativeOutput, OriginalPromptEmbedding, OriginalPromptExecutor, OriginalServeSettings,
    OriginalSpecController, PrefillLayoutOptions, PromptWeights, QwenSession, Rc, RtMtpLoad, ServeFailure, StackConfig,
    VOCABULARY, at, dbg_el, failure, operator_note, vram_note,
};
use crate::qwen_forward::session::original_prompt::draft::OriginalDraftSession;

/// The window policies of the environment: the live one, the parked arms and the widest window any of them needs.
pub(super) struct Policies {
    pub(super) settings: OriginalServeSettings,
    pub(super) arm_label: String,
    pub(super) arm_order: Vec<String>,
    pub(super) parked: Vec<(String, OriginalServeSettings, OriginalSpecController)>,
    pub(super) verifier_max_t: usize,
    pub(super) controller: OriginalSpecController,
}

/// The weights the stack owns besides the session: native head, embedding table, KAR PLE cache, dense weights, MoE
/// arena.
pub(super) struct Weights<'ctx> {
    pub(super) output: OriginalNativeOutput<'ctx>,
    pub(super) embedding: OriginalPromptEmbedding<'ctx>,
    pub(super) kar: Option<KarPleCache<'ctx>>,
    pub(super) dense: DenseWeightCache<'ctx>,
    pub(super) moe: MoeWeightCache<'ctx>,
}

/// The refusals that precede any allocation: the config, the context's KV window, the context identity, the model
/// shape.
pub(super) fn check_open<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
    shared: &Rc<Context<'ctx>>,
    config: &StackConfig,
) -> std::result::Result<(), ServeFailure> {
    crate::bringup_trace!("DBG[{:.0}s] OriginalServeStack::open begin", dbg_el());
    config.validate(binding.serving().geometry).map_err(at("config.validate"))?;
    // generate.cpp: qsa_set_kv_resident before any QSA state exists (every streamed owner sizes from it)
    context.configure_kv_resident(config.kv_resident).map_err(|_| ServeFailure {
        error: Error::InvalidDimension,
        detail: Some(format!(
            "--kv-resident {}: the context already serves another resident KV window",
            config.kv_resident
        )),
    })?;
    if let Some(footprint) = config.kv_footprint(binding.serving().geometry, binding.dims().qsa_layers()) {
        operator_note(&footprint.to_string());
    }
    // the model was bound and the context was created for the same serving context
    if !std::ptr::eq(context, &**shared) || binding.serving() != context.serving() {
        return Err(failure(Error::IdentityMismatch));
    }
    check_model_shape(binding)
}

/// The Original serve stack serves a model whose layers are those of its kernel set, with its MTP weights only.
fn check_model_shape(binding: &ModelBinding) -> std::result::Result<(), ServeFailure> {
    if binding.layer_count() as usize != binding.dims().layers {
        return Err(ServeFailure {
            error: Error::IdentityMismatch,
            detail: Some("the bound layers are not those of the kernel set".to_owned()),
        });
    }
    if !binding.has_mtp() {
        return Err(ServeFailure {
            error: Error::Unsupported(super::super::super::contract::Stage::Session),
            detail: Some(
                "the binding carries no MTP pack: the Original serve loop drafts with the MTP layer".to_owned(),
            ),
        });
    }
    Ok(())
}

/// The window policies the environment names: the first arm is live, the rest are parked with their controllers.
pub(super) fn serve_policies(
    config: &StackConfig,
    binding: &ModelBinding,
) -> std::result::Result<Policies, ServeFailure> {
    let (serving_cells, settings) = (binding.input_constants().bound_cells(), binding.settings());
    let env = settings.env();
    let context = crate::qwen_forward::original_spec_controller::SpecContext::new(config.max_context, serving_cells);
    let mut settings = OriginalServeSettings::from_environment(context, VOCABULARY, config.coupled, env);
    let mut arm_label = String::from("env");
    let arm_order: Vec<String> = OriginalServeSettings::arms_from_environment(context, VOCABULARY, config.coupled, env)
        .into_iter()
        .map(|(l, _)| l)
        .collect();
    let mut parked = Vec::new();
    let arms = OriginalServeSettings::arms_from_environment(context, VOCABULARY, config.coupled, env);
    let verifier_max_t = arms.iter().map(|(_, s)| s.max_t).chain([settings.max_t]).max().unwrap_or(settings.max_t);
    if let Some(((label, first), rest)) = arms.split_first() {
        settings = *first;
        arm_label = label.clone();
        for (label, s) in rest {
            parked.push((label.clone(), *s, s.controller().map_err(at("settings.controller"))?));
        }
    }
    let controller = settings.controller().map_err(at("settings.controller"))?;
    let policies = Policies { settings, arm_label, arm_order, parked, verifier_max_t, controller };
    check_draft_chains(binding, &policies)?;
    Ok(policies)
}

/// A window policy whose MTP chain is zero drafts nothing: the controller skips the draft stage, every window is the
/// committed token alone (no lookup rows when the suffix floor is zero too). It is the baseline that keeps the draft
/// layer out of a run of the new model, so only the Qwen4-35B kernel set serves it.
fn check_draft_chains(binding: &ModelBinding, policies: &Policies) -> std::result::Result<(), ServeFailure> {
    let drafts_nothing = |s: &OriginalServeSettings| s.max_drafts() == 0;
    let any = drafts_nothing(&policies.settings) || policies.parked.iter().any(|(_, s, _)| drafts_nothing(s));
    if any && binding.serving().kernel_set.id != leleka_cuda_driver::QWEN4_35B.id {
        return Err(ServeFailure {
            error: Error::InvalidDimension,
            detail: Some("a window policy without MTP drafts is served for the Qwen4-35B kernel set only".to_owned()),
        });
    }
    Ok(())
}

/// The native head + embedding come first: with LELEKA_PROMPT_EMBED_ALIAS=1 the prompt path's token table aliases the
/// mapped host copy
/// of the native embedding instead of a second copy in VRAM (the two are the same GGUF tensor).
pub(super) fn load_weights<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
    config: &StackConfig,
    layout: PrefillLayoutOptions,
) -> std::result::Result<Weights<'ctx>, ServeFailure> {
    vram_note(context, "open begin");
    let output = staged!(
        &config.memory,
        "native head + embedding",
        context,
        OriginalNativeOutput::load(binding, context, NativeHeadDispatch::default(), true)
            .map_err(at("OriginalNativeOutput::load"))?
    );
    let embedding = staged!(&config.memory, "embedding table", context, load_embedding(binding, context, &output)?);
    let kar = staged!(&config.memory, "KAR PLE cache", context, load_kar(binding, context)?);
    let dense = staged!(
        &config.memory,
        "dense weights",
        context,
        DenseWeightCache::new_original_prompt_capacity(binding, context, config.capacity)
            .map_err(at("DenseWeightCache::new_original_prompt_capacity"))?
    );
    let moe = load_moe(binding, context, config, layout)?;
    vram_note(context, "after embedding, output, kar, dense, moe arena");
    Ok(Weights { output, embedding, kar, dense, moe })
}

fn load_kar<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
) -> std::result::Result<Option<KarPleCache<'ctx>>, ServeFailure> {
    Ok(match binding.kar_ple_binding() {
        Some(provider) => Some(KarPleCache::new(context, provider).map_err(at("KarPleCache::new"))?),
        None => None,
    })
}

fn load_embedding<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
    output: &OriginalNativeOutput<'ctx>,
) -> std::result::Result<OriginalPromptEmbedding<'ctx>, ServeFailure> {
    Ok(if OriginalPromptEmbedding::alias_enabled(binding.settings()) {
        OriginalPromptEmbedding::alias_native(
            binding,
            context,
            output.embedding(binding).map_err(at("OriginalNativeOutput::embedding"))?,
        )
        .map_err(at("OriginalPromptEmbedding::alias_native"))?
    } else {
        OriginalPromptEmbedding::load(binding, context).map_err(at("OriginalPromptEmbedding::load"))?
    })
}

fn load_moe<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Context<'ctx>,
    config: &StackConfig,
    layout: PrefillLayoutOptions,
) -> std::result::Result<MoeWeightCache<'ctx>, ServeFailure> {
    let pack_experts = super::super::super::original_serve_config::mtp_pack_experts_needed(
        config.rt_directory.is_some(),
        binding.settings(),
    );
    let moe = staged!(
        &config.memory,
        "MoE arena cache",
        context,
        MoeWeightCache::new_original_prompt_arena(binding, context, layout, pack_experts)
            .map_err(at("MoeWeightCache::new_original_prompt_arena"))?
    );
    if !pack_experts {
        operator_note(
            "footprint: the pinned MTP pack's expert bank (675 MiB) is not uploaded: the draft layer is loaded from \
             the RT directory and never reads it (LELEKA_FOOTPRINT_LEGACY=1 keeps it)",
        );
    }
    Ok(moe)
}

/// The prompt executor with its MTP drafter: from the RT directory, or the full MTP owner over the pinned pack.
pub(super) fn open_executor<'a, 'ctx>(
    binding: &'a ModelBinding,
    context: &'ctx Context<'ctx>,
    opening: &ExecutorOpening<'_>,
    weights: &Weights<'ctx>,
    session: &mut QwenSession<'ctx>,
) -> std::result::Result<(OriginalPromptExecutor<'ctx>, OriginalDraftSession<'ctx>), ServeFailure> {
    let Weights { output, embedding, dense, .. } = weights;
    let (config, request) = (opening.config, &opening.request);
    Ok(match &config.rt_directory {
        Some(directory) => {
            let target = ExecutorTarget { weights: PromptWeights::new(binding, dense), session, context };
            let load = RtMtpLoad { request, directory };
            OriginalPromptExecutor::select_rt_mtp(
                target,
                DraftAttachmentTables { embedding, output },
                load,
                config.capacity,
                true,
            )
            .map_err(|e| ServeFailure { error: e.error, detail: e.message })?
        }
        None => open_full_mtp_executor(binding, context, session, weights, opening)?,
    })
}

/// The executor over the pinned pack's cache with the full MTP owner installed.
fn open_full_mtp_executor<'a, 'ctx>(
    binding: &'a ModelBinding,
    context: &'ctx Context<'ctx>,
    session: &mut QwenSession<'ctx>,
    weights: &Weights<'ctx>,
    opening: &ExecutorOpening<'_>,
) -> std::result::Result<(OriginalPromptExecutor<'ctx>, OriginalDraftSession<'ctx>), ServeFailure> {
    let Weights { output, embedding, dense, moe, .. } = weights;
    let (capacity, verifier_max_t, request) = (opening.config.capacity, opening.verifier_max_t, &opening.request);
    let target = ExecutorTarget { weights: PromptWeights::new(binding, dense), session: &mut *session, context };
    let sizing = ExecutorSizing { capacity, max_t: verifier_max_t, fused: true };
    let mut executor =
        OriginalPromptExecutor::new(target, moe, embedding, sizing).map_err(at("OriginalPromptExecutor::new"))?;
    let draft_target = DraftAttachmentTarget { binding, session: &*session, context };
    let assembly =
        OriginalMtpFullOwner::assemble(draft_target, moe, DraftAttachmentTables { embedding, output }, request)
            .map_err(|e| ServeFailure { error: e.error, detail: e.message })?;
    let draft = executor.install_full_mtp(binding, session, assembly).map_err(at("install_full_mtp"))?;
    Ok((executor, draft))
}

/// RT-directory draft: the MTP dense roles sit twice in VRAM (this cache's pinned-pack upload and the RT bank's);
/// merge them when proven byte-equal
pub(super) fn share_rt_dense_roles<'ctx>(
    config: &StackConfig,
    executor: &OriginalPromptExecutor<'ctx>,
    moe: &mut MoeWeightCache<'ctx>,
    settings: &crate::settings::Settings,
) -> std::result::Result<(), ServeFailure> {
    if config.rt_directory.is_some() && !super::super::super::original_serve_config::legacy_footprint(settings) {
        if let Some(retained) = executor.retained_mtp_weights() {
            let share = moe.share_rt_mtp_dense(retained).map_err(at("share_rt_mtp_dense"))?;
            operator_note(&format!(
                "footprint: MTP dense roles shared with the RT bank (byte-equal): {} shared, {} kept ({} differing), \
                 {:.1} MiB released",
                share.shared,
                share.kept,
                share.differing,
                share.released_bytes as f64 / f64::from(1u32 << 20)
            ));
        }
    }
    Ok(())
}
