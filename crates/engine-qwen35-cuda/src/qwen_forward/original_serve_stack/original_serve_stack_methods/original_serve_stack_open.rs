//! Moved out of the parent module by STRA-338: impl OriginalServeStack.

#[allow(unused_imports)]
use super::*;

#[path = "original_serve_stack_open/open_phases.rs"]
mod open_phases;
use open_phases::{OpenCtx, load_buffers, load_core, open_tier};
mod assemble;
use assemble::{Assembly, prepare};

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// `generate.cpp` startup over the binding: embedding table, native head + embedding, dense weights at
    /// the prompt capacity, the MoE arena cache, the target session, the prompt executor with the MTP
    /// drafter, the prefill arena, and the per-request stages. `shared` is the session's reference to the
    /// very context `context` borrows.
    pub(crate) fn open(
        binding: &'a ModelBinding,
        context: &'ctx Context<'ctx>,
        shared: Rc<Context<'ctx>>,
        config: StackConfig,
    ) -> std::result::Result<Self, ServeFailure> {
        check_open(binding, context, &shared, &config)?;
        let prepared = prepare(binding, &config)?;
        let ctx = OpenCtx { binding, context, config: &config, layout: prepared.layout };
        let verifier = (prepared.policies.verifier_max_t, prepared.policies.settings.coupled);
        let mut core = load_core(&ctx, shared, verifier)?;
        let mut buffers = load_buffers(&ctx, &mut core)?;
        let tier = open_tier(&ctx, &core.moe, &mut buffers.arena)?;
        let this = Self::assemble(Assembly { binding, context, config, prepared, core, buffers, tier });
        this.register_memory_classes();
        crate::memory_governor::post_open();
        log_open_inventory();
        if let Some(line) = decode_graph_reuse::refusal_line(crate::settings::process().serve.decode_graph_reuse) {
            operator_text(line);
        }
        Ok(this)
    }
}
