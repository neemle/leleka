//! The KV session is placed first: every page of the launch context stays on the card when the whole session fits next
//! to what the model cannot stage, before any routed expert takes VRAM. Otherwise the streamed window (the operator's
//! `--kv-resident` cells per layer on the card, the whole context in the pinned host image) stays as it was.
//!
//! The decision is the pure `leleka_model_profile::KvWindowInputs::whole_kv_fits`; this module measures its inputs.

use super::{
    Context, Error, ExpertTierConfig, ModelBinding, Result, driver_error, full_residency, original_cache_startup,
};
use leleka_context::geometry::{KV_CELL_BYTES, KvStreamFootprint, MAX_CELLS};
use leleka_cuda_driver::{
    Catalog, ExpertResidency, KV_RESIDENT_DEFAULT_CELLS, KvSpec, KvWindowInputs, ORIGINAL_VERIFY_MAX_PCIE_FETCHES,
};

const MIB: u64 = 1 << 20;

/// The resident KV cells per layer to open the stack with: `0` (every page of the context on the card) when the
/// profile computes the placement, the operator kept the default window and the whole session fits; else `requested`.
pub(in crate::qwen_forward) fn resident_cells(
    binding: &ModelBinding,
    context: &Context<'_>,
    tier: &ExpertTierConfig,
    requested: usize,
) -> Result<usize> {
    if requested != KV_RESIDENT_DEFAULT_CELLS || !tier.enabled() {
        return Ok(requested);
    }
    // a stack reopened on the same context keeps the window the context's KV was opened with
    if let Some(configured) = context.configured_kv_resident() {
        return Ok(configured);
    }
    let placement = full_residency::profile_placement(binding, context, tier)?;
    if tier.residency_override.unwrap_or(placement.expert_residency) == ExpertResidency::Subset {
        return Ok(requested);
    }
    let inputs = measure(binding, context, tier, u64::from(placement.safety_margin_mib))?;
    if whole_kv_on_the_card(binding, &inputs, requested)? {
        return Ok(0);
    }
    Ok(requested)
}

/// Notes the KV placement and answers whether the whole session stays on the card. When it does not, the context must
/// still fit in the streamed window of `requested` cells per layer: otherwise it is refused here, before the KV session
/// takes any memory.
fn whole_kv_on_the_card(binding: &ModelBinding, inputs: &KvWindowInputs, requested: usize) -> Result<bool> {
    let whole = inputs.whole_kv_fits();
    full_residency::note(&format!(
        "kv placement: whole session {} MiB for {} tokens, the weights that cannot be staged and the working reserve \
         {} MiB, free {} MiB; {}",
        inputs.whole_kv_bytes.div_ceil(MIB),
        binding.serving().geometry.cells(),
        inputs.mandatory_bytes().div_ceil(MIB),
        inputs.free_bytes / MIB,
        if whole { "every page on the card" } else { "the streamed window and the pinned host image" }
    ));
    if whole {
        return Ok(true);
    }
    let window = window_kv_spec(binding, requested)?;
    if let Err(refusal) = inputs.check_context(&window, binding.serving().geometry.cells() as u64) {
        full_residency::note(&format!("expert placement refused: {refusal}"));
        return Err(Error::InputAllocation);
    }
    Ok(false)
}

/// The streamed KV of `resident_cells` per layer over the serving geometry, per token of the context.
fn window_kv_spec(binding: &ModelBinding, resident_cells: usize) -> Result<KvSpec> {
    let (serving, layers) = (binding.serving().geometry, binding.dims().qsa_layers());
    let footprint = serving.kv_stream_footprint(resident_cells, layers).map_err(|_| Error::InvalidDimension)?;
    Ok(kv_spec(&footprint, layers as u64))
}

/// What the KV session of `footprint` costs per token of the context: the staging pool holds a cell and a page-table
/// entry per token; every layer's page table one byte per token, and with the whole context on the card
/// (`resident_cells` 0) every layer's cell and its 5 bytes of resolver state too. The rest is fixed.
pub(in crate::qwen_forward) fn kv_spec(footprint: &KvStreamFootprint, layers: u64) -> KvSpec {
    let (cells, cell) = (footprint.cells as u64, KV_CELL_BYTES as u64);
    let placed = (footprint.vram_bytes + footprint.stage_bytes) as u64;
    let per_layer = if footprint.resident_cells == 0 { cell + 1 + 5 } else { 1 };
    let per_token = cell + 1 + per_layer * layers;
    KvSpec {
        vram_fixed_bytes: placed.saturating_sub(per_token * cells),
        vram_bytes_per_token: per_token,
        host_bytes_per_token: cell * layers,
        max_tokens: MAX_CELLS as u64,
    }
}

fn measure(
    binding: &ModelBinding,
    context: &Context<'_>,
    tier: &ExpertTierConfig,
    margin_mib: u64,
) -> Result<KvWindowInputs> {
    let serving = binding.serving();
    let footprint =
        serving.geometry.kv_stream_footprint(0, binding.dims().qsa_layers()).map_err(|_| Error::InvalidDimension)?;
    let geometry = original_cache_startup::Geometry::from_binding(binding)?;
    let free = original_cache_startup::usable_room(
        context.memory_info().map_err(|e| driver_error(&e))?.0,
        context.budget_bytes(),
        context.allocated_bytes(),
    );
    let reserves = (tier.reserve_mib + tier.decode_reserve_mib) as u64 + margin_mib;
    Ok(KvWindowInputs {
        free_bytes: free as u64,
        whole_kv_bytes: (footprint.vram_bytes + footprint.stage_bytes) as u64,
        model_bytes: trunk_shard_bytes(serving.kernel_set.id),
        routed_bytes: geometry.experts_bytes()? as u64,
        working_bytes: (ORIGINAL_VERIFY_MAX_PCIE_FETCHES * geometry.max_blob) as u64 + reserves * MIB,
    })
}

/// The bytes of the shard that holds the routed experts and the card's weights (the first shard of the shipped
/// profile of the kernel set; the others hold the host-side tables).
fn trunk_shard_bytes(kernel_set: &str) -> u64 {
    let catalog = Catalog::shipped();
    let profile = catalog.profiles().iter().find(|profile| profile.kernel_set == kernel_set);
    let model = profile.and_then(|profile| profile.model.clone());
    model.and_then(|files| files.shards.first().map(|shard| shard.bytes)).unwrap_or(u64::MAX)
}
