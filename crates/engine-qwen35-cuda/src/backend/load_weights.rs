//! The weight caches a native Load builds on the CUDA context: output head, KAR PLE cache, dense and MoE weights.
use super::*;
use leleka_cuda_driver::Context;

type ForwardResult<T> = Result<T, crate::qwen_forward::contract::Error>;

/// The caches of one loaded model. Fields are in the order they are dropped: dense, MoE, KAR PLE, output head.
pub(super) struct Weights<'c, 'd> {
    pub(super) dense_cache: DenseWeightCache<'c>,
    pub(super) moe_cache: MoeWeightCache<'c>,
    pub(super) kar_cache: Option<KarPleCache<'c>>,
    pub(super) output: OutputStage<'c, 'd>,
    /// Fixed resident MTP bytes: never part of the main LRU; the fixed MTP charge and the ranked main-cache
    /// preload are reported separately.
    pub(super) mtp_resident_bytes: u64,
}

// Immutable weights borrow this actor's stable external Context. MTP pack
// and fixed dense stages are charged before the lazy MoE LRU can grow.
// The ranked cache may preload only after every dense/router eager charge.
pub(super) fn load_weights<'c, 'd>(
    env: &LoadEnv<'_>,
    binding: &ModelBinding,
    context: &'c Context<'d>,
    flags: PolicyFlags,
    ranked_profile: Option<&[u8]>,
) -> Result<Weights<'c, 'd>, BackendError> {
    let output = load_output(binding, context, flags.queued_owners)?;
    let kar_cache = load_kar_cache(binding, context)?;
    let mut optimized_dense = load_optimized_dense(env, binding, context, flags)?;
    let moe_cache = load_moe(
        env,
        binding,
        context,
        flags,
        ranked_profile,
        &mut optimized_dense,
    )?;
    let mtp_resident_bytes = mtp_resident_bytes(&moe_cache)?;
    let dense_cache = staged_or_plain_dense(binding, context, &mut optimized_dense)?;
    // The optional staging owner is empty after take; end its Context borrow.
    drop(optimized_dense);
    Ok(Weights {
        dense_cache,
        moe_cache,
        kar_cache,
        output,
        mtp_resident_bytes,
    })
}

fn load_output<'c, 'd>(
    binding: &ModelBinding,
    context: &'c Context<'d>,
    queued_owners: bool,
) -> Result<OutputStage<'c, 'd>, BackendError> {
    let stage = if queued_owners {
        load_compact_output(binding, context)?
    } else {
        OutputStage::load(binding, context)
    };
    stage.map_err(|e| {
        load_forward_failure(
            LoadPhase::OutputHead,
            e,
            exhausted("native output head initialization failed"),
        )
    })
}

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
fn load_compact_output<'c, 'd>(
    binding: &ModelBinding,
    context: &'c Context<'d>,
) -> Result<ForwardResult<OutputStage<'c, 'd>>, BackendError> {
    Ok(OutputStage::load_compact(binding, context))
}
#[cfg(not(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
)))]
fn load_compact_output<'c, 'd>(
    _: &ModelBinding,
    _: &'c Context<'d>,
) -> Result<ForwardResult<OutputStage<'c, 'd>>, BackendError> {
    Err(unsupported("queued CUDA owners require Linux x86_64"))
}

fn load_kar_cache<'c>(
    binding: &ModelBinding,
    context: &'c Context<'_>,
) -> Result<Option<KarPleCache<'c>>, BackendError> {
    binding
        .kar_ple_binding()
        .map(|provider| KarPleCache::new(context, provider))
        .transpose()
        .map_err(|e| {
            load_forward_failure(
                LoadPhase::KarCache,
                e,
                exhausted("KAR PLE cache initialization failed"),
            )
        })
}

fn staged_or_plain_dense<'c>(
    binding: &ModelBinding,
    context: &'c Context<'_>,
    staged: &mut Option<DenseWeightCache<'c>>,
) -> Result<DenseWeightCache<'c>, BackendError> {
    match staged.take() {
        Some(dense) => Ok(dense),
        None => load_plain_dense(binding, context),
    }
}

fn load_plain_dense<'c>(
    binding: &ModelBinding,
    context: &'c Context<'_>,
) -> Result<DenseWeightCache<'c>, BackendError> {
    DenseWeightCache::new(binding, context).map_err(|e| {
        load_forward_failure(
            LoadPhase::DenseWeightCache,
            e,
            exhausted("dense weight cache initialization failed"),
        )
    })
}

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
fn load_optimized_dense<'c>(
    env: &LoadEnv<'_>,
    binding: &ModelBinding,
    context: &'c Context<'_>,
    flags: PolicyFlags,
) -> Result<Option<DenseWeightCache<'c>>, BackendError> {
    if env.optimized.is_none() {
        return Ok(None);
    }
    let built = if flags.resident_owners {
        DenseWeightCache::new_qsa_selected_router_gr_batch_qk_attention_mtp_journal(
            binding, context,
        )
    } else if flags.retained_scratch {
        DenseWeightCache::new_qsa_selected_router_gr_batch_qk_attention(binding, context)
    } else if flags.queued_owners {
        DenseWeightCache::new_qsa_selected_router_gr_batch(binding, context)
    } else {
        DenseWeightCache::new_qsa_selected_router(binding, context)
    };
    built.map(Some).map_err(|e| {
        load_forward_failure(
            LoadPhase::DenseWeightCache,
            e,
            exhausted("optimized dense initialization failed"),
        )
    })
}
#[cfg(not(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
)))]
fn load_optimized_dense<'c>(
    _: &LoadEnv<'_>,
    _: &ModelBinding,
    _: &'c Context<'_>,
    _: PolicyFlags,
) -> Result<Option<DenseWeightCache<'c>>, BackendError> {
    Ok(None)
}

/// Resident MTP bytes: the upload of the cache build minus the ranked-profile preload.
fn mtp_resident_bytes(moe_cache: &MoeWeightCache<'_>) -> Result<u64, BackendError> {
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
    initial_cache_upload_bytes
        .checked_sub(profile_preload_bytes)
        .ok_or_else(|| {
            load_failure(
                LoadPhase::MoeWeightCache,
                invalid("cache preload accounting mismatch"),
            )
        })
}
