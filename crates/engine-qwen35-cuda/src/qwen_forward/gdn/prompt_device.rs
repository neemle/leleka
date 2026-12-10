//! Genuine prompt chunk end-state over the affine physical GR read. No host
//! ResidualReady or ChunkReady array is invented from completed device bytes.
use super::super::dense_weight_cache::GdnResident;
use super::super::session::chunk::GdnChunkRow;
use super::chunk_device::{ChunkEdge, GdnChunkDevice};
use super::{
    BoundLayerKind, Context, DenseWeightCache, DeviceBuffer, Dimension, DriverError, Error, GdnMatrixKind,
    GdnMatrixRole, GdnStage, GdnWeights, LayerId, ModelBinding, Result, Stage, driver_error,
};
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
/// The GDN layer a prompt block is produced for: the model binding, the retained dense cache and the device context
/// lent for this call.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct PromptLayer<'a, 'current, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) layer: LayerId,
    pub(in crate::qwen_forward) cache: &'a DenseWeightCache<'ctx>,
    pub(in crate::qwen_forward) current: &'a Context<'current>,
}
/// The chunk rows of a prompt block together with the device GR read their inputs come from.
pub(in crate::qwen_forward) struct PromptSource<'arena, 'loan, 'ctx> {
    pub(in crate::qwen_forward) rows: Vec<GdnChunkRow>,
    pub(in crate::qwen_forward) read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
}
/// The closed prompt producer with the batch workspace it runs in.
pub(in crate::qwen_forward) struct PromptProgram<'a, 'ctx> {
    pub(in crate::qwen_forward) producer: &'a mut OriginalGdnPromptDevice<'ctx>,
    pub(in crate::qwen_forward) workspace: &'a mut NativeBatchWorkspace<'ctx>,
}
impl GdnStage {
    /// Root first authenticates every actual PromptDeviceRead transaction/role
    /// and current chronological chunk phase. The genuine chunk rows below
    /// remain bound to the untouched chunk start and current owner cursor.
    /// Returned edges carry only true completed end-state causality, not
    /// fabricated intermediate recurrent state or host readout arrays.
    pub(in crate::qwen_forward) fn produce_prompt_device<'arena, 'loan, 'ctx>(
        prompt: PromptLayer<'_, '_, 'ctx>,
        owner: &mut GdnChunkDevice<'ctx>,
        source: PromptSource<'arena, 'loan, 'ctx>,
        program: PromptProgram<'_, 'ctx>,
    ) -> Result<(OriginalDeviceBlock<'arena, 'loan, 'ctx>, Vec<ChunkEdge>)> {
        let PromptLayer { binding, layer, cache, current } = prompt;
        let PromptSource { rows, read } = source;
        let PromptProgram { producer, workspace } = program;
        let context = Self::admit_prompt(prompt, owner, (&rows, &read))?;
        let failed = cache.transport_failure_flag(binding, context)?;
        let resident = cache.gdn(binding, layer.get())?;
        check_prompt_weights(binding, &resident.weights)?;
        let matrices = prompt_matrices(cache, resident)?;
        let inputs = prompt_inputs(owner, &rows, &matrices)?;
        let operation = run_prompt_producer(producer, read, workspace, inputs, &failed);
        let (block, history) = match operation {
            Ok(r) => r,
            Err(e) => {
                owner.refuse(e);
                return Err(e);
            }
        };
        let edges = Self::finish_prompt(binding, cache, current, owner, (rows, history))?;
        Ok((block, edges))
    }
    fn admit_prompt<'arena, 'loan, 'ctx>(
        prompt: PromptLayer<'_, '_, 'ctx>,
        owner: &GdnChunkDevice<'ctx>,
        (rows, read): (&[GdnChunkRow], &OriginalDeviceGrRead<'arena, 'loan, 'ctx>),
    ) -> Result<&'ctx Context<'ctx>> {
        let PromptLayer { binding, layer, cache, current } = prompt;
        let context = cache.retained_context(binding, current)?;
        cache.validate(binding)?;
        if owner.is_verification() || rows.is_empty() || rows.len() != read.rows() || !read.context_matches(context) {
            return Err(Error::IdentityMismatch);
        }
        check_prompt_layer(binding, layer, rows)?;
        Ok(context)
    }
    // No cursor/state/capability publication until complete source/cache
    // health revalidation. Root still closes its real source fence and
    // current chunk/cancel proof before consuming these private products.
    fn finish_prompt<'ctx>(
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        current: &Context<'_>,
        owner: &mut GdnChunkDevice<'ctx>,
        (rows, history): (Vec<GdnChunkRow>, Box<[f32]>),
    ) -> Result<Vec<ChunkEdge>> {
        if let Err(e) = cache.validate(binding) {
            owner.refuse(e);
            return Err(e);
        }
        cache.retained_context(binding, current)?;
        owner.finish_batch(rows, history)
    }
}
fn check_prompt_layer(binding: &ModelBinding, layer: LayerId, rows: &[GdnChunkRow]) -> Result<()> {
    let expected = LayerId::new(u64::from(layer.get()), Dimension::new(u64::from(binding.layer_count()))?)?;
    if layer != expected
        || binding
            .ordered_layers()
            .get(layer.get() as usize)
            .is_none_or(|d| d.index() != layer.get() || d.kind() != BoundLayerKind::Gdn)
    {
        return Err(Error::InvalidLayer);
    }
    for row in rows {
        if row.identity().layer() != layer {
            return Err(Error::IdentityMismatch);
        }
    }
    Ok(())
}
fn check_prompt_weights(binding: &ModelBinding, weights: &GdnWeights) -> Result<()> {
    if weights.epsilon().to_bits() != GDN_BATCH_EPSILON.to_bits() {
        return Err(Error::Unsupported(Stage::Gdn));
    }
    let dims = binding.dims();
    let (width, values) = (dims.n, dims.value_width());
    for (role, n, k) in [
        (GdnMatrixRole::Qkv, dims.conv_channels(), width),
        (GdnMatrixRole::Z, values, width),
        (GdnMatrixRole::Out, width, values),
        (GdnMatrixRole::Alpha, dims.value_heads, width),
        (GdnMatrixRole::Beta, dims.value_heads, width),
    ] {
        if weights.shape(role) != (k, n) {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(())
}
// The resident matrices in the order the prompt program takes them, with the stored kind of the three quantized ones.
struct PromptMatrices<'c, 'ctx> {
    matrices: [&'c DeviceBuffer<'ctx>; 5],
    kinds: [GdnMatrixKind; 3],
    aux: [&'c DeviceBuffer<'ctx>; 4],
}
fn prompt_matrices<'c, 'ctx>(
    cache: &'c DenseWeightCache<'ctx>,
    resident: &GdnResident,
) -> Result<PromptMatrices<'c, 'ctx>> {
    let (qkv, qkind) = cache.gdn_matrix(resident, GdnMatrixRole::Qkv)?;
    let (z, zkind) = cache.gdn_matrix(resident, GdnMatrixRole::Z)?;
    let (out, okind) = cache.gdn_matrix(resident, GdnMatrixRole::Out)?;
    let (alpha, ak) = cache.gdn_matrix(resident, GdnMatrixRole::Alpha)?;
    let (beta, bk) = cache.gdn_matrix(resident, GdnMatrixRole::Beta)?;
    if ak != GdnMatrixKind::Bf16 || bk != GdnMatrixKind::Bf16 {
        return Err(Error::Unsupported(Stage::Gdn));
    }
    let aux = cache.gdn_aux(resident)?;
    Ok(PromptMatrices { matrices: [qkv, z, out, alpha, beta], kinds: [qkind, zkind, okind], aux })
}
fn run_prompt_producer<'arena, 'loan, 'ctx>(
    producer: &mut OriginalGdnPromptDevice<'ctx>,
    read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    workspace: &mut NativeBatchWorkspace<'ctx>,
    (state, next, weights, history): PromptInputs<'_, 'ctx>,
    failed: &std::cell::Cell<bool>,
) -> Result<(OriginalDeviceBlock<'arena, 'loan, 'ctx>, Box<[f32]>)> {
    let prior = leleka_cuda_driver::OriginalGdnPromptState { state, next_state: next, history };
    let operation = producer.produce(read, workspace, weights, prior).map_err(device_error);
    if producer.is_failed() {
        failed.set(true)
    }
    operation
}
type PromptInputs<'o, 'ctx> =
    (&'o DeviceBuffer<'ctx>, &'o DeviceBuffer<'ctx>, OriginalGdnPromptWeights<'o, 'ctx>, &'o [f32]);
// The owner's state operands, then the weight formats, then the prior history: the original argument order.
fn prompt_inputs<'o, 'ctx>(
    owner: &'o GdnChunkDevice<'ctx>,
    rows: &[GdnChunkRow],
    ops: &PromptMatrices<'o, 'ctx>,
) -> Result<PromptInputs<'o, 'ctx>> {
    let (state, next) = owner.batch_operands(rows)?;
    let weights = OriginalGdnPromptWeights {
        matrices: ops.matrices,
        formats: [format(ops.kinds[0])?, format(ops.kinds[1])?, format(ops.kinds[2])?],
        aux: ops.aux,
    };
    Ok((state, next, weights, owner.history()?))
}
