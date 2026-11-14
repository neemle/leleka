//! Entry points of the batched prefill MoE stage over one micro-window: the router and shared expert, and the later
//! separate combine. The combine consumes only the products' own device outputs, so it re-routes nothing and
//! recomputes no shared expert; it is single-use per window and fenced against the actual chunk rows and binding.

use super::{
    Buffers, CombineInput, CombineOperands, CombineWindow, Error, GdnGemm, MIXED, MicroInputs, MoeBf16Profile,
    MoeMicroProducts, MoePrefillStage, PrefillLoans, Result, WindowOperands, WindowReads, admit, assemble_products,
    check_combine_window, combine_on_device, device_bytes, driver_error, f32_bytes, route_on_device, validate_micro,
};

impl MoePrefillStage {
    /// Exact per-window device owners; the genuine caller preflights cache
    /// headroom before acquiring immutable shared weights.
    pub(in crate::qwen_forward) fn transient_bytes(tokens: usize, profile: MoeBf16Profile) -> Result<usize> {
        if !(1..=64).contains(&tokens) {
            return Err(Error::InvalidDimension);
        }
        device_bytes(tokens, profile, false)
    }
    /// The batched Strata-prefill router + shared expert over `window.reads`, the genuine FFN reads of the
    /// consecutive rows of one window of `window.layer`. `loans.current` is the actual device context the window's
    /// callback lends, `operands.router` the exact BF16 `[512][2560]` router matrix of the layer,
    /// `operands.weights` the layer's shared-expert owners, `loans.gemm` the exclusively loaned shared workspace
    /// adapter (retained through the final drain of this call). With `operands.combine`, the Original
    /// `moe_combine` runs too and its output is part of the products.
    pub(in crate::qwen_forward) fn route_shared_micro<'ctx, G: GdnGemm>(
        window: WindowReads<'_>,
        operands: WindowOperands<'_, 'ctx>,
        loans: PrefillLoans<'_, 'ctx, G>,
    ) -> Result<MoeMicroProducts<'ctx>> {
        let WindowReads { binding, layer, reads } = window;
        let PrefillLoans { current, resources, gemm } = loans;
        resources.validate_context(current)?;
        let plan = validate_micro(binding, layer, reads, operands)?;
        let profile = resources.profile;
        admit(current, device_bytes(plan.tokens, profile, plan.with_combine)?)?;
        let mixed_bytes = f32_bytes(&plan.host)?;
        let buffers = Buffers::new(current, plan.tokens, profile, plan.with_combine)?;
        let WindowOperands { router, weights, combine } = operands;
        let inputs = MicroInputs { router, weights, combine, formats: plan.formats, tokens: plan.tokens };
        let (buffers, route) = route_on_device(buffers, resources, gemm, &inputs, &mixed_bytes)?;
        assemble_products(binding, layer, buffers, &route, plan)
    }

    /// The separate Original `moe_combine` of a window whose `route_shared_micro` ran with `combine = None`. Runs
    /// after the caller's actual routed down projections exist as ONE exact `[10 * T][2560]` f32 buffer
    /// (`combine.dm`, row `t * 10 + k` = route slot `k` of window row `t`; `combine.slot` the HOST permutation of
    /// `0..10 * T`, the identity for that layout). It consumes only the products' own genuine device outputs (the
    /// scanned route weights, `shared`, `sg`): no re-route, no shared recompute, no host-supplied operand. The window
    /// is first fenced against `expected` (the actual chunk rows' identities, in order) and `binding`/`layer`; the
    /// whole `bo` output is scanned (which also covers every `dm` element) and is stored in `products` only after a
    /// clean complete drain. Single-use: a window whose `route_shared_micro` ran the combine, or that already
    /// combined, is refused.
    pub(in crate::qwen_forward) fn combine_micro<'ctx, G: GdnGemm>(
        window: CombineWindow<'_>,
        products: &mut MoeMicroProducts<'ctx>,
        combine: CombineInput<'_, 'ctx>,
        loans: PrefillLoans<'_, 'ctx, G>,
    ) -> Result<()> {
        let CombineWindow { binding, layer, expected } = window;
        let PrefillLoans { current, resources, gemm } = loans;
        resources.validate_context(current)?;
        let tokens = check_combine_window(binding, layer, expected, products, &combine)?;
        let bytes = tokens * MIXED * 4;
        admit(current, bytes)?;
        let bo = current.allocate(bytes).map_err(driver_error)?;
        let operands = CombineOperands { combine: &combine, bo: &bo };
        let operation = combine_on_device(resources, products, tokens, gemm, operands);
        if let Err(primary) = operation {
            let _ = bo.release();
            return Err(primary);
        }
        products.bo = Some(bo);
        Ok(())
    }
}
