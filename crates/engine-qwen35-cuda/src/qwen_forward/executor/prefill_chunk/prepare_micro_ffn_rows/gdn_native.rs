//! STRA-338 size: the native prompt GDN attention blocks of a micro window.

use super::{
    ChunkAttentionRow, Context, DetachedGrRead, Error, GdnChunkDevice, GdnStage, GrMicroAttentionBank,
    GrMicroAttentionBlock, GrStage, MicroBlockRequest, MicroEnv, MicroRows, QwenChunkTxn, QwenStepTxn, Result, Stage,
};
use crate::qwen_forward::gdn::PromptLayer;
use crate::qwen_forward::gdn::chunk_device::ChunkEdge;
use crate::qwen_forward::gdn::chunk_producer::ChunkReady;
use crate::qwen_forward::session::chunk::GdnChunkMicro;

/// Completes the whole GDN window on the device owner, then produces one attention block per row.
pub(super) fn gdn_native_blocks<'ctx>(
    env: MicroEnv<'_, 'ctx>,
    chunk: &mut QwenChunkTxn<'_, '_>,
    attention: &[ChunkAttentionRow],
    (bank, device_gdn): (&GrMicroAttentionBank<'ctx>, Option<&mut GdnChunkDevice<'ctx>>),
    (cancelled, micro): (&mut impl FnMut() -> bool, &mut MicroRows),
) -> Result<()> {
    let owner = device_gdn.ok_or(Error::IdentityMismatch)?;
    if cancelled() {
        return Err(Error::Unsupported(Stage::Executor));
    }
    let completed = chunk.prepare_attention_micro_gdn(
        env.layer,
        attention,
        |window, current| gdn_window_step(env, (window, current), owner),
        |local, txn, read, result| {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            gdn_micro_block(env, bank, (local, txn, read), result)
        },
    )?;
    for row in completed {
        micro.push(row);
    }
    Ok(())
}

/// The batched GDN step of the window rows.
fn gdn_window_step<'ctx>(
    env: MicroEnv<'_, 'ctx>,
    (window, current): (&GdnChunkMicro, &Context<'_>),
    owner: &mut GdnChunkDevice<'ctx>,
) -> Result<Vec<ChunkReady>> {
    let (binding, cache) = (env.binding, env.cache);
    let mut resources = cache.gdn_batch_resources(binding, current)?.ok_or(Error::IdentityMismatch)?;
    let mut workspace = cache.native_batch_workspace(binding, current)?.ok_or(Error::IdentityMismatch)?;
    let gemm = workspace.gdn_gemm().map_err(crate::qwen_forward::gdn::driver_error)?;
    // Keep both real owners and the exclusive shared stream loan
    // alive until the whole producer's complete finite drain.
    let prompt = PromptLayer { binding, layer: env.layer, cache, current };
    GdnStage::step_chunk_batch(prompt, window, owner, &mut resources, &gemm)
}

/// The attention block of one row of the completed GDN window, with the row's chunk edge.
fn gdn_micro_block(
    env: MicroEnv<'_, '_>,
    bank: &GrMicroAttentionBank<'_>,
    (local, txn, read): (usize, &mut QwenStepTxn<'_, '_>, &DetachedGrRead),
    result: ChunkReady,
) -> Result<(GrMicroAttentionBlock, ChunkEdge)> {
    result.validate_origin(&env.binding.identity())?;
    result.identity().validate(txn.token(), txn.position(), env.layer)?;
    let (output, identity) = (result.output(), result.identity());
    let request = MicroBlockRequest { index: local, read, block: output, identity };
    let block = GrStage::prepare_micro_attention_block(env.binding, bank, request, txn)?;
    Ok((block, result.into_edge()))
}
