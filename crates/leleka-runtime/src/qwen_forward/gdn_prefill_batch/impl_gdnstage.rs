//! Moved out of the parent module by STRA-338: impl GdnStage.

#[allow(unused_imports)]
use super::*;


impl GdnStage {
    /// The batched Strata-prefill GDN step over one genuine current causal
    /// micro-window (`prepare_attention_micro_gdn`'s `execute` callback). Rows,
    /// residual-ready inputs and the cursor come only from `micro`, which is
    /// validated against this chunk device; `current` is the actual device
    /// context the callback lends; `gemm` is the exclusively loaned shared
    /// workspace adapter, retained through the final drain of this call.
    /// Returns one `ChunkReady` per row, in order, each carrying its host copy
    /// of the Out projection and its genuine journal edge. All edges are minted
    /// only after the whole batch drained finite and the chunk device adopted
    /// the final state.
    #[allow(clippy::too_many_arguments)] // Genuine micro, context, caches and loans.
    pub(in crate::qwen_forward) fn step_chunk_batch<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        micro: &GdnChunkMicro,
        current: &Context<'_>,
        cache: &DenseWeightCache<'ctx>,
        owner: &mut GdnChunkDevice<'ctx>,
        resources: &mut GdnBatchResources<'ctx>,
        gemm: &dyn GdnGemm,
    ) -> Result<Vec<ChunkReady>> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Gdn,
        );
        let tokens = micro.len();
        if tokens == 0 || tokens > resources.capacity || owner.is_verification() {
            return Err(Error::IdentityMismatch);
        }
        let expected = LayerId::new(
            u64::from(layer.get()),
            Dimension::new(u64::from(binding.layer_count()))?,
        )?;
        if expected != layer {
            return Err(Error::IdentityMismatch);
        }
        let descriptor = binding
            .ordered_layers()
            .get(layer.get() as usize)
            .ok_or(Error::InvalidLayer)?;
        if descriptor.index() != layer.get() || descriptor.kind() != BoundLayerKind::Gdn {
            return Err(Error::InvalidLayer);
        }
        let mut host = Vec::new();
        host.try_reserve_exact(tokens * MIXED)
            .map_err(|_| Error::InputAllocation)?;
        let mut identities = Vec::new();
        identities
            .try_reserve_exact(tokens)
            .map_err(|_| Error::InputAllocation)?;
        for local in 0..tokens {
            let row = micro.row(local)?;
            let input = micro.input(local)?;
            if row.identity().layer() != layer || row.identity() != input.identity() {
                return Err(Error::IdentityMismatch);
            }
            validate_values(input.mixed(), MIXED)?;
            host.extend_from_slice(input.mixed());
            identities.push(input.identity());
        }
        let context = cache.retained_context(binding, current)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        let resident = cache.gdn(binding, layer.get())?;
        let weights = resident.weights.clone();
        if weights.epsilon().to_bits() != GDN_BATCH_EPSILON.to_bits() {
            // The original prompt path normalizes with its own constant.
            return Err(Error::Unsupported(Stage::Gdn));
        }
        let aux = cache.gdn_aux(resident)?;
        let (qkv_w, qkv_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Qkv)?;
        let (z_w, z_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Z)?;
        let (out_w, out_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Out)?;
        let (alpha_w, alpha_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Alpha)?;
        let (beta_w, beta_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Beta)?;
        if alpha_kind != GdnMatrixKind::Bf16 || beta_kind != GdnMatrixKind::Bf16 {
            return Err(Error::Unsupported(Stage::Gdn));
        }
        let formats = [
            native_format(qkv_kind)?,
            native_format(z_kind)?,
            native_format(out_kind)?,
        ];
        for (role, columns, rows_) in [
            (GdnMatrixRole::Qkv, MIXED, CHANNELS),
            (GdnMatrixRole::Z, MIXED, VALUES),
            (GdnMatrixRole::Out, VALUES, MIXED),
            (GdnMatrixRole::Alpha, MIXED, VALUE_HEADS),
            (GdnMatrixRole::Beta, MIXED, VALUE_HEADS),
        ] {
            if weights.shape(role) != (columns, rows_) {
                return Err(Error::InvalidDimension);
            }
        }
        if let Err(primary) = resources.prepare_buffers(context, tokens) {
            if primary == Error::CudaExecution { failed.set(true); }
            owner.refuse(primary);
            return Err(primary);
        }
        let (state, next_state) = owner.micro_operands(micro, &binding.identity())?;
        let history_bytes = f32_bytes(owner.history()?)?;
        let mixed_bytes = f32_bytes(&host)?;
        let operation = (|| -> Result<(Box<[f32]>, Box<[f32]>)> {
            let GdnBatchResources { batch, scratch, buffers, .. } = &mut *resources;
            let buffers = buffers.as_mut().ok_or(Error::IdentityMismatch)?;
            buffers
                .mixed
                .copy_from(&mixed_bytes)
                .map_err(driver_error)?;
            buffers
                .history
                .copy_from(&history_bytes)
                .map_err(driver_error)?;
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
                prefix.project_qkv(formats[0], qkv_w, scratch, &buffers.qkv)?;
                prefix.project_z(formats[1], z_w, scratch, &buffers.z)?;
                prefix.project_alpha_beta(alpha_w, beta_w, &buffers.ab)?;
                prefix.gates(aux[1], aux[2], &buffers.gate, &buffers.beta)?;
                prefix.conv(&buffers.history, aux[0], &buffers.next_history, &buffers.h)?;
                prefix.l2()?;
                prefix.recurrence(state, next_state, &buffers.y)?;
                prefix.out_norm(aux[3], &buffers.y16)?;
                prefix.project_out(formats[2], out_w, scratch, &buffers.bo)?;
                Ok(())
            })();
            // `finish` always drains what was admitted so that an earlier
            // numerical refusal outranks a later admission error.
            // `finish` drains what was admitted and itself returns the latched
            // admission error only when the drain showed no numerical refusal,
            // so an earlier non-finite stage outranks a later admission error.
            let _ = program;
            let completion = prefix.finish().map_err(driver_error)?;
            let next_history = completion
                .into_next_history()
                .map_err(|_| Error::NonFinite)?;
            let output = download(&buffers.bo, tokens * MIXED)?;
            Ok((next_history, output))
        })();
        if matches!(operation, Err(Error::CudaExecution)) {
            failed.set(true);
        }
        // Clean completion leaves this exact-T bank reusable by the next
        // layer/micro. On uncertainty it stays owned until poisoned-context
        // cleanup; nothing is freed or reissued ahead of the driver's drain.
        let (history, output) = match operation {
            Ok(values) => values,
            Err(primary) => {
                owner.refuse(primary);
                return Err(primary);
            }
        };
        let edges = owner.finish_micro(micro, &binding.identity(), history)?;
        let mut ready = Vec::new();
        ready
            .try_reserve_exact(tokens)
            .map_err(|_| Error::InputAllocation)?;
        for ((edge, identity), row_output) in edges
            .into_iter()
            .zip(identities)
            .zip(output.chunks_exact(MIXED))
        {
            let mut values = Vec::new();
            values
                .try_reserve_exact(MIXED)
                .map_err(|_| Error::InputAllocation)?;
            values.extend_from_slice(row_output);
            ready.push(ChunkReady::from_batch(
                identity,
                binding.identity(),
                values.into_boxed_slice(),
                edge,
            ));
        }
        Ok(ready)
    }
}
