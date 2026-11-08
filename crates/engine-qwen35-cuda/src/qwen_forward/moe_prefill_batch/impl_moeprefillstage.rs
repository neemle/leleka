//! Moved out of the parent module by STRA-338: impl MoePrefillStage.

#[allow(unused_imports)]
use super::*;

impl MoePrefillStage {
    /// Exact per-window device owners; the genuine caller preflights cache
    /// headroom before acquiring immutable shared weights.
    pub(in crate::qwen_forward) fn transient_bytes(tokens: usize, profile: MoeBf16Profile) -> Result<usize> {
        if !(1..=64).contains(&tokens) {
            return Err(Error::InvalidDimension);
        }
        device_bytes(tokens, profile, false)
    }
    /// The batched Strata-prefill router + shared expert over `reads`, the genuine FFN reads of the consecutive
    /// rows of one window of `layer`. `current` is the actual device context the window's callback lends,
    /// `router` the exact BF16 `[512][2560]` router matrix of the layer, `weights` the layer's shared-expert
    /// owners, `gemm` the exclusively loaned shared workspace adapter (retained through the final drain of this
    /// call). With `combine`, the Original `moe_combine` runs too and its output is part of the products.
    #[allow(clippy::too_many_arguments)] // Genuine reads, context, weights and loans.
    pub(in crate::qwen_forward) fn route_shared_micro<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        reads: &[&ResidualReady],
        current: &'ctx Context<'ctx>,
        router: &DeviceBuffer<'_>,
        weights: SharedWeights<'_, 'ctx>,
        combine: Option<CombineInput<'_, 'ctx>>,
        resources: &mut MoePrefillResources<'ctx>,
        gemm: GemmRef<'_>,
    ) -> Result<MoeMicroProducts<'ctx>> {
        resources.validate_context(current)?;
        let operands = WindowOperands { router, weights: &weights, combine: combine.as_ref() };
        let plan = validate_micro(binding, layer, reads, operands)?;
        let profile = resources.profile;
        admit(current, device_bytes(plan.tokens, profile, plan.with_combine)?)?;
        let mixed_bytes = f32_bytes(&plan.host)?;
        let buffers = Buffers::new(current, plan.tokens, profile, plan.with_combine)?;
        let inputs = MicroInputs {
            router,
            weights: &weights,
            combine: combine.as_ref(),
            formats: plan.formats,
            tokens: plan.tokens,
        };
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
    pub(in crate::qwen_forward) fn combine_micro<'ctx>(
        window: CombineWindow<'_>,
        products: &mut MoeMicroProducts<'ctx>,
        combine: CombineInput<'_, 'ctx>,
        loans: PrefillLoans<'_, 'ctx>,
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
