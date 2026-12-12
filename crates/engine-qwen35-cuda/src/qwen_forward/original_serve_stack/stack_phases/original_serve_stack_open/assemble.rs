//! The two ends of `OriginalServeStack::open`: the config-derived values computed before any allocation and the
//! final assembly of the stack from the opened parts.

use super::open_phases::{Buffers, Core, TierParts};
use super::{
    Context, Error, ExpertBlobSizes, GraphReuse, ModelBinding, OriginalServeStack, OriginalVerifyExpertFormats,
    Policies, PrefillLayoutOptions, RopeConstants, ServeFailure, StackConfig, at, expert_formats, failure,
    mtp_full_policy, mtp_scalar_policy, prefill_layout_options, serve_policies,
};
use crate::qwen_forward::original_serve_stack::stack_groups::{RequestState, ServePolicy, TierState};

/// What `open` derives from the binding and the config before it allocates anything.
pub(super) struct Prepared {
    pub(super) max_cells: usize,
    pub(super) policies: Policies,
    pub(super) rope: RopeConstants,
    pub(super) blobs: ExpertBlobSizes,
    pub(super) formats: OriginalVerifyExpertFormats,
    pub(super) layout: PrefillLayoutOptions,
}

/// Every part `open` assembled, to move into the stack.
pub(super) struct Assembly<'a, 'ctx> {
    pub(super) binding: &'a ModelBinding,
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) config: StackConfig,
    pub(super) prepared: Prepared,
    pub(super) core: Core<'ctx>,
    pub(super) buffers: Buffers<'a, 'ctx>,
    pub(super) tier: TierParts<'ctx>,
}

/// The cell count, the window policies, the RoPE constants, the expert blob sizes and formats and the prefill layout,
/// in the order `open` computed them.
pub(super) fn prepare(binding: &ModelBinding, config: &StackConfig) -> std::result::Result<Prepared, ServeFailure> {
    let max_cells = usize::try_from(binding.input_constants().bound_cells()).map_err(|_| failure(Error::Overflow))?;
    let policies = serve_policies(config, binding)?;
    let rope = RopeConstants::from_serving_context(binding.serving());
    let blobs = ExpertBlobSizes::from_binding(binding).map_err(at("ExpertBlobSizes::from_binding"))?;
    let formats = expert_formats(binding).map_err(at("expert_formats"))?;
    let layout = prefill_layout_options(config.capacity, max_cells, &blobs);
    Ok(Prepared { max_cells, policies, rope, blobs, formats, layout })
}

/// `LELEKA_DECODE_GRAPH_REUSE` when set; unset, the decode graphs are kept across requests when the expert cache holds
/// every routed expert (Qwen4 on the 5090), and recorded per request otherwise (a subset placement: Flash-Next).
fn keeps_decode_graphs(binding: &ModelBinding, cache: &Option<leleka_cuda_driver::OriginalExpertCache<'_>>) -> bool {
    let complete = || cache.as_ref().is_some_and(leleka_cuda_driver::OriginalExpertCache::admits_every_expert);
    binding.settings().serve.decode_graph_reuse.unwrap_or_else(complete)
}

/// The policy group of the stack: the MTP policies are derived from the RoPE constants before they move in.
fn serve_policy(prepared: Prepared, serve: &crate::settings::ServeSettings) -> ServePolicy {
    let Prepared { max_cells, policies, rope, blobs, formats, .. } = prepared;
    ServePolicy {
        settings: policies.settings,
        max_cells,
        full_policy: mtp_full_policy(&rope, serve),
        scalar_policy: mtp_scalar_policy(&rope),
        rope,
        blobs,
        formats,
        controller: policies.controller,
        parked: policies.parked,
        arm_label: policies.arm_label,
        arm_order: policies.arm_order,
        verifier_max_t: policies.verifier_max_t,
    }
}

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// Moves the opened parts into the stack: nothing is computed here but the two MTP policies.
    pub(super) fn assemble(parts: Assembly<'a, 'ctx>) -> Self {
        let Assembly { binding, context, config, prepared, core, buffers, tier } = parts;
        Self {
            binding,
            context,
            config,
            tier: TierState::new(prepared.layout, tier.loan, tier.loan_tiers, tier.residency, tier.initial_owners),
            policy: serve_policy(prepared, &binding.settings().serve),
            empty_session: buffers.empty_session,
            empty_draft: buffers.empty_draft,
            conversation: tier.conversation,
            prefix: tier.prefix,
            state: RequestState::default(),
            held: GraphReuse::new(keeps_decode_graphs(binding, &tier.expert_cache)),
            history: buffers.history,
            ple_history: buffers.ple_history,
            ple_scratch: buffers.ple_scratch,
            arena: buffers.arena,
            expert_cache: tier.expert_cache,
            executor: core.executor,
            draft: core.draft,
            session: core.session,
            pool: buffers.pool,
            kar: core.kar,
            moe: core.moe,
            dense: core.dense,
            output: core.output,
            embedding: core.embedding,
        }
    }
}
