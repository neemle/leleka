//! Genuine prompt chunk end-state over the affine physical GR read. No host
//! ResidualReady or ChunkReady array is invented from completed device bytes.
use super::super::session::chunk::GdnChunkRow;
use super::chunk_device::{ChunkEdge, GdnChunkDevice};
use super::*;
use leleka_cuda_driver::{
    GDN_BATCH_EPSILON, GdnNativeFormat, NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead,
    OriginalGdnPromptDevice, OriginalGdnPromptWeights,
};
fn device_error(e: DriverError) -> Error {
    match e {
        DriverError::NonFiniteMmqOutput(_) => Error::NonFinite,
        other => driver_error(other),
    }
}
fn format(kind: GdnMatrixKind) -> Result<GdnNativeFormat> {
    Ok(match kind {
        GdnMatrixKind::Q8_0 => GdnNativeFormat::Q8_0,
        GdnMatrixKind::Q4K => GdnNativeFormat::Q4K,
        GdnMatrixKind::Q5K => GdnNativeFormat::Q5K,
        GdnMatrixKind::Q6K => GdnNativeFormat::Q6K,
        GdnMatrixKind::Iq4Nl => GdnNativeFormat::Iq4Nl,
        GdnMatrixKind::Iq4Xs => GdnNativeFormat::Iq4Xs,
        GdnMatrixKind::Bf16 => return Err(Error::Unsupported(Stage::Gdn)),
    })
}
impl GdnStage {
    /// Root first authenticates every actual PromptDeviceRead transaction/role
    /// and current chronological chunk phase. The genuine chunk rows below
    /// remain bound to the untouched chunk start and current owner cursor.
    /// Returned edges carry only true completed end-state causality, not
    /// fabricated intermediate recurrent state or host readout arrays.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn produce_prompt_device<'arena, 'loan, 'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        cache: &DenseWeightCache<'ctx>,
        current: &Context<'_>,
        owner: &mut GdnChunkDevice<'ctx>,
        rows: Vec<GdnChunkRow>,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        producer: &mut OriginalGdnPromptDevice<'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<(OriginalDeviceBlock<'arena, 'loan, 'ctx>, Vec<ChunkEdge>)> {
        let context = cache.retained_context(binding, current)?;
        cache.validate(binding)?;
        if owner.is_verification() || rows.is_empty() || rows.len() != read.rows() || !read.context_matches(context) {
            return Err(Error::IdentityMismatch);
        }
        let expected = LayerId::new(u64::from(layer.get()), Dimension::new(u64::from(binding.layer_count()))?)?;
        if layer != expected
            || binding
                .ordered_layers()
                .get(layer.get() as usize)
                .is_none_or(|d| d.index() != layer.get() || d.kind() != BoundLayerKind::Gdn)
        {
            return Err(Error::InvalidLayer);
        }
        for row in &rows {
            if row.identity().layer() != layer {
                return Err(Error::IdentityMismatch);
            }
        }
        let failed = cache.transport_failure_flag(binding, context)?;
        let resident = cache.gdn(binding, layer.get())?;
        let weights = &resident.weights;
        if weights.epsilon().to_bits() != GDN_BATCH_EPSILON.to_bits() {
            return Err(Error::Unsupported(Stage::Gdn));
        }
        for (role, n, k) in [
            (GdnMatrixRole::Qkv, 10240, 2560),
            (GdnMatrixRole::Z, 6144, 2560),
            (GdnMatrixRole::Out, 2560, 6144),
            (GdnMatrixRole::Alpha, 48, 2560),
            (GdnMatrixRole::Beta, 48, 2560),
        ] {
            if weights.shape(role) != (k, n) {
                return Err(Error::InvalidDimension);
            }
        }
        let (qkv, qkind) = cache.gdn_matrix(resident, GdnMatrixRole::Qkv)?;
        let (z, zkind) = cache.gdn_matrix(resident, GdnMatrixRole::Z)?;
        let (out, okind) = cache.gdn_matrix(resident, GdnMatrixRole::Out)?;
        let (alpha, ak) = cache.gdn_matrix(resident, GdnMatrixRole::Alpha)?;
        let (beta, bk) = cache.gdn_matrix(resident, GdnMatrixRole::Beta)?;
        if ak != GdnMatrixKind::Bf16 || bk != GdnMatrixKind::Bf16 {
            return Err(Error::Unsupported(Stage::Gdn));
        }
        let aux = cache.gdn_aux(resident)?;
        let (state, next) = owner.batch_operands(&rows)?;
        let operation = producer
            .produce(
                read,
                workspace,
                OriginalGdnPromptWeights {
                    matrices: [qkv, z, out, alpha, beta],
                    formats: [format(qkind)?, format(zkind)?, format(okind)?],
                    aux,
                },
                state,
                next,
                owner.history()?,
            )
            .map_err(device_error);
        if producer.is_failed() {
            failed.set(true)
        }
        let (block, history) = match operation {
            Ok(r) => r,
            Err(e) => {
                owner.refuse(e);
                return Err(e);
            }
        };
        // No cursor/state/capability publication until complete source/cache
        // health revalidation. Root still closes its real source fence and
        // current chunk/cancel proof before consuming these private products.
        if let Err(e) = cache.validate(binding) {
            owner.refuse(e);
            return Err(e);
        }
        cache.retained_context(binding, current)?;
        let edges = owner.finish_batch(rows, history)?;
        Ok((block, edges))
    }
}
