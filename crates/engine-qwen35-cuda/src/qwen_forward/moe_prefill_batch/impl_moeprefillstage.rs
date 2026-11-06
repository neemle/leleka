//! Moved out of the parent module by STRA-338: impl MoePrefillStage.

#[allow(unused_imports)]
use super::*;


impl MoePrefillStage {
    /// Exact per-window device owners; the genuine caller preflights cache
    /// headroom before acquiring immutable shared weights.
    pub(in crate::qwen_forward) fn transient_bytes(
        tokens: usize,
        profile: MoeBf16Profile,
    ) -> Result<usize> {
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
        gemm: &dyn GdnGemm,
    ) -> Result<MoeMicroProducts<'ctx>> {
        resources.validate_context(current)?;
        let tokens = reads.len();
        if tokens == 0 || tokens > MOE_BATCH_MAX_TOKENS {
            return Err(Error::IdentityMismatch);
        }
        let expected = LayerId::new(
            u64::from(layer.get()),
            Dimension::new(u64::from(binding.layer_count()))?,
        )?;
        if expected != layer {
            return Err(Error::IdentityMismatch);
        }
        if binding.expert_count() != EXPERTS as u32
            || binding.expert_used_count() != SELECTED as u32
        {
            return Err(Error::InvalidDimension);
        }
        // The layer's router weights must be this binding's own (as in `route_from_ffn`).
        let route_weights = binding
            .moe_route_weights(layer.get())
            .map_err(|_| Error::IdentityMismatch)?;
        if !route_weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        // Genuine reads only: origin, layer, and strictly consecutive positions.
        let mut host = Vec::new();
        host.try_reserve_exact(tokens * MIXED)
            .map_err(|_| Error::InputAllocation)?;
        let mut identities: Vec<TokenLayer> = Vec::new();
        identities
            .try_reserve_exact(tokens)
            .map_err(|_| Error::InputAllocation)?;
        for read in reads {
            read.validate_origin(&binding.identity(), GrRole::Ffn(layer.get()))?;
            let identity = read.identity();
            if identity.layer() != layer {
                return Err(Error::IdentityMismatch);
            }
            if let Some(previous) = identities.last().copied()
                && previous.position().get().checked_add(1) != Some(identity.position().get())
            {
                return Err(Error::IdentityMismatch);
            }
            let values = read.mixed();
            if values.len() != MIXED {
                return Err(Error::InvalidDimension);
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(Error::NonFinite);
            }
            host.extend_from_slice(values);
            identities.push(identity);
        }
        // The shared expert's real descriptors, sizes and formats.
        validate_descriptors(weights.keys)?;
        // `validate_descriptors` makes all four keys agree; they must also be THIS layer's, before any CUDA write.
        if weights.keys.iter().any(|key| key.layer != layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        for (buffer, key) in weights.buffers.iter().zip(weights.keys) {
            if buffer.len() != key.bytes {
                return Err(Error::IdentityMismatch);
            }
        }
        let gate_format = gate_up_format(weights.keys[0])?;
        let up_format = gate_up_format(weights.keys[1])?;
        let down = down_format(weights.keys[2])?;
        if router.len() != EXPERTS * MIXED * 2 {
            return Err(Error::InvalidDimension);
        }
        let profile = resources.profile;
        let with_combine = combine.is_some();
        if let Some(input) = &combine
            && (input.slot.len() != tokens * SELECTED
                || input.dm.len() != tokens * SELECTED * MIXED * 4)
        {
            return Err(Error::InvalidDimension);
        }
        admit(current, device_bytes(tokens, profile, with_combine)?)?;
        let mixed_bytes = f32_bytes(&host)?;
        let mut buffers = Buffers::new(current, tokens, profile, with_combine)?;

        let operation = (|| -> Result<MoeRouteBatch> {
            buffers
                .mixed
                .copy_from(&mixed_bytes)
                .map_err(driver_error)?;
            let MoePrefillResources { batch, scratch, .. } = &mut *resources;
            let batch = batch.as_mut().ok_or(Error::IdentityMismatch)?;
            let scratch = scratch.as_ref().ok_or(Error::IdentityMismatch)?;
            let mut prefix = batch.begin(tokens, gemm).map_err(driver_error)?;
            let program = (|| -> std::result::Result<(), leleka_cuda_driver::Error> {
                prefix.pack_mixed(
                    &buffers.mixed,
                    &buffers.mixed_h,
                    &buffers.mixed_bf,
                    buffers.mixed_bf_lo.as_ref(),
                )?;
                prefix.route(router, &buffers.logits, &buffers.ids, &buffers.weights)?;
                prefix.shared_gate(gate_format, weights.buffers[0], scratch, &buffers.sgate)?;
                prefix.shared_up(up_format, weights.buffers[1], scratch, &buffers.sup)?;
                prefix.swiglu(&buffers.sh_h)?;
                prefix.shared_down(down, weights.buffers[2], scratch, &buffers.shared)?;
                prefix.shared_scalar(weights.buffers[3], &buffers.sg)?;
                if let (Some(input), Some(bo)) = (&combine, buffers.bo.as_ref()) {
                    prefix.combine(input.dm, input.slot, bo)?;
                }
                Ok(())
            })();
            // `finish` drains what was admitted and itself returns the latched admission error only when the
            // drain showed no numerical refusal, so an earlier non-finite stage outranks a later admission error.
            let _ = program;
            let completion = prefix.finish().map_err(driver_error)?;
            completion.into_route().map_err(|_| Error::NonFinite)
        })();
        let route = match operation {
            Ok(route) => route,
            Err(primary) => {
                let _ = buffers.release();
                return Err(primary);
            }
        };
        let mut rows = Vec::new();
        rows.try_reserve_exact(tokens)
            .map_err(|_| Error::InputAllocation)?;
        let assembled = (|| -> Result<()> {
            if route.ids.len() != tokens * SELECTED || route.weights.len() != tokens * SELECTED {
                return Err(Error::InvalidDimension);
            }
            for (index, identity) in identities.into_iter().enumerate() {
                let ids: [i32; SELECTED] = std::array::from_fn(|k| route.ids[index * SELECTED + k]);
                let row_weights: [f32; SELECTED] =
                    std::array::from_fn(|k| route.weights[index * SELECTED + k]);
                validate_route_row(&ids, &row_weights)?;
                rows.push(RouteRow {
                    binding: binding.identity(),
                    origin: GrRole::Ffn(layer.get()),
                    identity,
                    ids,
                    weights: row_weights,
                    _sealed: (),
                });
            }
            Ok(())
        })();
        if let Err(primary) = assembled {
            let _ = buffers.release();
            return Err(primary);
        }
        let ((shared, sg, bo, route_weights), internal) = buffers.into_outputs(!with_combine);
        let products = MoeMicroProducts {
            rows,
            shared: Some(shared),
            sg: Some(sg),
            bo,
            route_weights,
        };
        if let Err(error) = internal {
            drop(products);
            return Err(error);
        }
        Ok(products)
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
    #[allow(clippy::too_many_arguments)] // Genuine window, identities, context, loans.
    pub(in crate::qwen_forward) fn combine_micro<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        expected: &[TokenLayer],
        current: &'ctx Context<'ctx>,
        products: &mut MoeMicroProducts<'ctx>,
        combine: CombineInput<'_, 'ctx>,
        resources: &mut MoePrefillResources<'ctx>,
        gemm: &dyn GdnGemm,
    ) -> Result<()> {
        resources.validate_context(current)?;
        let tokens = expected.len();
        if tokens == 0 || tokens > MOE_BATCH_MAX_TOKENS {
            return Err(Error::IdentityMismatch);
        }
        let checked = LayerId::new(
            u64::from(layer.get()),
            Dimension::new(u64::from(binding.layer_count()))?,
        )?;
        if checked != layer {
            return Err(Error::IdentityMismatch);
        }
        if binding.expert_count() != EXPERTS as u32
            || binding.expert_used_count() != SELECTED as u32
        {
            return Err(Error::InvalidDimension);
        }
        // The window's own origin: actual binding, FFN role of this layer, exactly the caller's rows.
        products.validate_window(&binding.identity(), layer, expected)?;
        if products.bo.is_some() || products.route_weights.is_none() {
            return Err(Error::IdentityMismatch);
        }
        if combine.slot.len() != tokens * SELECTED
            || combine.dm.len() != tokens * SELECTED * MIXED * 4
        {
            return Err(Error::InvalidDimension);
        }
        let bytes = tokens * MIXED * 4;
        admit(current, bytes)?;
        let bo = current.allocate(bytes).map_err(driver_error)?;
        let operation = (|| -> Result<()> {
            let batch = resources.batch.as_mut().ok_or(Error::IdentityMismatch)?;
            let route_weights = products
                .route_weights
                .as_ref()
                .ok_or(Error::IdentityMismatch)?;
            let shared = products.shared.as_ref().ok_or(Error::IdentityMismatch)?;
            let sg = products.sg.as_ref().ok_or(Error::IdentityMismatch)?;
            let mut prefix = batch.begin_combine(tokens, gemm).map_err(driver_error)?;
            // As in `route_shared_micro`: `finish` alone decides, so an admission error here is reported only when
            // the drain showed no numerical refusal.
            let _ = prefix.combine_from(route_weights, shared, sg, combine.dm, combine.slot, &bo);
            let completion = prefix.finish().map_err(driver_error)?;
            if completion.numerical_refusal().is_some() {
                return Err(Error::NonFinite);
            }
            Ok(())
        })();
        if let Err(primary) = operation {
            let _ = bo.release();
            return Err(primary);
        }
        products.bo = Some(bo);
        Ok(())
    }
}
