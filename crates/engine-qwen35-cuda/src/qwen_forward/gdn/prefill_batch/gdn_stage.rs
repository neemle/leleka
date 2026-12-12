//! Entry point `GdnStage::step_chunk_batch`: the batched Strata-prefill GDN step over one causal micro-window.
//! Rows and cursor come only from the validated micro; every row edge is minted after the whole batch drained finite.
use crate::qwen_forward::gdn::GdnShape;

use super::step_batch::{
    check_gdn_window, gather_gdn_rows, gdn_operands, latch_cuda_failure, prepare_or_refuse, run_gdn_program,
    settle_gdn, window_bytes,
};
use super::{ChunkReady, GdnBatchResources, GdnChunkDevice, GdnChunkMicro, GdnGemm, GdnStage, PromptLayer, Result};

impl GdnStage {
    /// The batched Strata-prefill GDN step over one genuine current causal
    /// micro-window (`prepare_attention_micro_gdn`'s `execute` callback). Rows,
    /// residual-ready inputs and the cursor come only from `micro`, which is
    /// validated against this chunk device; `prompt.current` is the actual device
    /// context the callback lends; `gemm` is the exclusively loaned shared
    /// workspace adapter, retained through the final drain of this call.
    /// Returns one `ChunkReady` per row, in order, each carrying its host copy
    /// of the Out projection and its genuine journal edge. All edges are minted
    /// only after the whole batch drained finite and the chunk device adopted
    /// the final state.
    pub(in crate::qwen_forward) fn step_chunk_batch<'ctx, G: GdnGemm>(
        prompt: PromptLayer<'_, '_, 'ctx>,
        micro: &GdnChunkMicro,
        owner: &mut GdnChunkDevice<'ctx>,
        resources: &mut GdnBatchResources<'ctx>,
        gemm: &G,
    ) -> Result<Vec<ChunkReady>> {
        let PromptLayer { binding, layer, cache, current } = prompt;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gdn);
        let tokens = micro.len();
        check_gdn_window(binding, layer, tokens, resources.capacity, owner)?;
        let (host, identities) = gather_gdn_rows(micro, layer, GdnShape::of(binding.dims()))?;
        let context = cache.retained_context(binding, current)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        let operands = gdn_operands(cache, cache.gdn(binding, layer.get())?, GdnShape::of(binding.dims()))?;
        prepare_or_refuse(resources, context, tokens, &failed, owner)?;
        let bytes = window_bytes(binding, micro, owner, &host)?;
        let operation = run_gdn_program(resources, gemm, tokens, &operands, &bytes);
        latch_cuda_failure(&operation, &failed);
        settle_gdn(operation, owner, micro, binding, identities)
    }
}
