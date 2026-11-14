//! STRA-338 size: the row-by-row attention blocks of a micro window (device GDN owner or host stages).

use super::{
    BoundLayerKind, ChunkAttentionRow, DetachedGrRead, Error, ForwardPhase, GdnChunkDevice, GdnStage,
    GrMicroAttentionBank, GrMicroAttentionBlock, GrStage, MicroBlockRequest, MicroEnv, MicroRows, MicroSources,
    Position, PreparedLayerRow, ProjectionRow, QwenChunkTxn, QwenForward, QwenStepTxn, Result, Stage, TokenId,
    diagnose,
};
use crate::qwen_forward::gdn::chunk_device::ChunkEdge;
use crate::qwen_forward::gdn::{DeviceChunkRow, GdnLayerInput};
use crate::qwen_forward::session::chunk::GdnChunkRow;

/// One attention block per row, each through the device GDN owner when the layer has one.
pub(super) fn plain_row_blocks<'source, 'ctx>(
    env: MicroEnv<'_, 'ctx>,
    chunk: &mut QwenChunkTxn<'_, '_>,
    (attention, projected): MicroSources<'source, '_, 'ctx>,
    (bank, mut device_gdn): (&GrMicroAttentionBank<'ctx>, Option<&mut GdnChunkDevice<'ctx>>),
    (cancelled, micro): (&mut impl FnMut() -> bool, &mut MicroRows),
) -> Result<()> {
    for (local, source) in attention.iter().enumerate() {
        let index = chunk.micro_row_index(local)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let ids = chunk.row_ids(index)?;
        let device = device_gdn.as_deref_mut();
        micro.push(plain_row(env, chunk, ((index, local), ids), (source, &mut projected[local]), (bank, device))?);
    }
    Ok(())
}

/// The attention block and layer-row proof of one row.
fn plain_row<'ctx>(
    env: MicroEnv<'_, 'ctx>,
    chunk: &mut QwenChunkTxn<'_, '_>,
    ((index, local), ids): ((usize, usize), (TokenId, Position)),
    (source, projection): (&ChunkAttentionRow, &mut Vec<ProjectionRow<'_, 'ctx>>),
    (bank, device): (&GrMicroAttentionBank<'ctx>, Option<&mut GdnChunkDevice<'ctx>>),
) -> Result<(GrMicroAttentionBlock, PreparedLayerRow)> {
    if let Some(owner) = device {
        if env.kind != BoundLayerKind::Gdn {
            return Err(Error::IdentityMismatch);
        }
        chunk.prepare_attention_device_gdn(index, env.layer, source, |txn, read, row| {
            device_gdn_block(env, bank, (local, ids), (txn, read), (row, owner, projection.first_mut()))
        })
    } else {
        chunk.prepare_attention_layer_batch(index, env.layer, source, |txn, read| {
            host_block(env, bank, (local, ids), (txn, read), projection)
        })
    }
}

/// The GDN step on the device owner of the row, then its attention block.
fn device_gdn_block<'ctx>(
    env: MicroEnv<'_, 'ctx>,
    bank: &GrMicroAttentionBank<'ctx>,
    (local, (token, position)): (usize, (TokenId, Position)),
    (txn, read): (&mut QwenStepTxn<'_, '_>, &DetachedGrRead),
    (row, owner, projection): (GdnChunkRow, &mut GdnChunkDevice<'ctx>, Option<&mut ProjectionRow<'_, 'ctx>>),
) -> Result<(GrMicroAttentionBlock, ChunkEdge)> {
    let (binding, layer) = (env.binding, env.layer);
    let layer_input = GdnLayerInput { binding, layer, input: read.ready() };
    let step = GdnStage::step_chunk_selected(layer_input, DeviceChunkRow { owner, row }, txn, env.cache, projection);
    let result = diagnose(ForwardPhase::Gdn, layer.get(), position, step)?;
    result.validate_origin(&binding.identity())?;
    result.identity().validate(token, position, layer)?;
    let (output, identity) = (result.output(), result.identity());
    let request = MicroBlockRequest { index: local, read, block: output, identity };
    let block = GrStage::prepare_micro_attention_block(binding, bank, request, txn)?;
    Ok((block, result.into_edge()))
}

/// The host GDN or QSA stages of the row, then its attention block.
fn host_block<'ctx>(
    env: MicroEnv<'_, 'ctx>,
    bank: &GrMicroAttentionBank<'ctx>,
    (local, ids): (usize, (TokenId, Position)),
    (txn, read): (&mut QwenStepTxn<'_, '_>, &DetachedGrRead),
    projection: &mut Vec<ProjectionRow<'_, 'ctx>>,
) -> Result<GrMicroAttentionBlock> {
    let (binding, layer, cache) = (env.binding, env.layer, env.cache);
    match env.kind {
        BoundLayerKind::Gdn => {
            let result =
                QwenForward::gdn_host_attention((binding, cache), layer, ids, (txn, read), projection.first_mut())?;
            let request = MicroBlockRequest { index: local, read, block: result.output(), identity: result.identity() };
            GrStage::prepare_micro_attention_block(binding, bank, request, txn)
        }
        BoundLayerKind::Qsa => {
            let result = QwenForward::qsa_host_attention((binding, cache), layer, ids, (txn, read), projection)?;
            let request = MicroBlockRequest { index: local, read, block: result.output(), identity: result.identity() };
            GrStage::prepare_micro_attention_block(binding, bank, request, txn)
        }
    }
}
