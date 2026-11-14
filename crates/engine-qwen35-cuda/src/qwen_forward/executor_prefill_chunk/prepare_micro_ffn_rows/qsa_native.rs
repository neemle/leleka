//! STRA-338 size: the native prompt QSA attention blocks of a micro window.

use super::{
    ChunkAttentionRow, Context, Error, GrMicroAttentionBank, GrStage, MicroBlockRequest, MicroEnv, MicroRows,
    PreparedLayerRow, QwenChunkTxn, Result, Stage,
};
use crate::qwen_forward::gr::ResidualReady;
use crate::qwen_forward::prompt_device_rows::PromptWeights;
use crate::qwen_forward::qsa_attention::QsaReady;
use crate::qwen_forward::qsa_attention::{
    NativeAttended, NativePromptAttentionBatch, NativePromptAttentionBatch as Batch, PromptDevices,
};
use crate::qwen_forward::qsa_native_resources::NativeQsaResources;
use crate::qwen_forward::qsa_prefill_batch::{AttendedRows, NativeProjectionRow, NativeQsaDevices};
use crate::qwen_forward::qsa_prompt_index::{self, LayerResidual, PromptChunkOwners, PromptIndexDevices};
use leleka_cuda_driver::{QsaPromptAttention, QsaPromptIndexWorkspace, QsaPromptKv, QsaPromptStage};

/// The index workspace, stage, attention and KV owners of the native QSA prompt.
type QsaOwners<'lease, 'own, 'ctx> = (
    &'lease mut Option<QsaPromptIndexWorkspace<'ctx>>,
    &'own mut Option<QsaPromptStage<'ctx>>,
    &'own mut Option<QsaPromptAttention<'ctx>>,
    &'own mut QsaPromptKv<'ctx>,
);

/// Projects, indexes and attends the whole window natively, then produces one attention block per row.
pub(super) fn qsa_native_blocks<'source, 'ctx>(
    env: MicroEnv<'_, 'ctx>,
    chunk: &mut QwenChunkTxn<'_, '_>,
    attention: &'source [ChunkAttentionRow],
    bank: &GrMicroAttentionBank<'ctx>,
    (cancelled, micro): (&mut impl FnMut() -> bool, &mut MicroRows),
) -> Result<()> {
    let inputs = attention.iter().map(|row| row.ready()).collect::<Vec<_>>();
    let current = env.cache.retained_context(env.binding, chunk.context()?)?;
    let native = qsa_native_project(env, chunk, current, &inputs)?;
    let attended = qsa_native_attend(env, chunk, current, native, (attention, &mut *cancelled, &mut micro.proofs))?;
    if cancelled() {
        return Err(Error::Unsupported(Stage::Executor));
    }
    let output = qsa_native_project_out(env, chunk, current, (&attended, &micro.proofs))?;
    if output.len() != attention.len() {
        return Err(Error::IdentityMismatch);
    }
    qsa_native_output_blocks(env, chunk, bank, (attention, output, &attended), (cancelled, micro))
}

fn qsa_native_project<'source, 'ctx>(
    env: MicroEnv<'_, 'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    current: &'ctx Context<'ctx>,
    inputs: &[&'source ResidualReady],
) -> Result<Vec<NativeProjectionRow<'source, 'ctx>>> {
    let (binding, cache) = (env.binding, env.cache);
    let mut owner = cache.qsa_native_workspace(binding, current)?.ok_or(Error::IdentityMismatch)?;
    let mut workspace = cache.native_batch_workspace(binding, current)?.ok_or(Error::IdentityMismatch)?;
    let devices = NativeQsaDevices { owner: &mut owner, workspace: &mut workspace };
    crate::qwen_forward::qsa_prefill_batch::project(
        PromptWeights::new(binding, cache),
        chunk,
        env.layer,
        inputs,
        devices,
    )
}

/// Indexes and attends the projected rows, then publishes every row's attended values into the transaction.
fn qsa_native_attend<'source, 'ctx>(
    env: MicroEnv<'_, 'ctx>,
    chunk: &mut QwenChunkTxn<'_, '_>,
    current: &'ctx Context<'ctx>,
    mut native: Vec<NativeProjectionRow<'source, 'ctx>>,
    (attention, cancelled, proofs): (&[ChunkAttentionRow], &mut impl FnMut() -> bool, &mut Vec<PreparedLayerRow>),
) -> Result<Vec<NativeAttended<'source, 'ctx>>> {
    let mut attended = Vec::new();
    attended.try_reserve_exact(attention.len()).map_err(|_| Error::InputAllocation)?;
    let mut resources = env.cache.native_qsa(env.binding, current)?;
    let slot = NativeQsaResources::layer_slot(env.layer.get())?;
    let NativeQsaResources { index, stage, attention: prompt_attention, kv, .. } = &mut *resources;
    let kv = kv.get_mut(slot).ok_or(Error::IdentityMismatch)?;
    let completed = qsa_native_complete(env, chunk, current, &mut native, (index, stage, prompt_attention, &mut *kv))?;
    let causal = qsa_native_publish(env, chunk, (attention, &completed, kv), cancelled, (&mut attended, proofs));
    let cleanup = completed.close();
    causal?;
    cleanup?;
    Ok(attended)
}

/// The native prompt index of the rows, then the whole-window attention over the KV of the layer.
fn qsa_native_complete<'source, 'lease, 'own, 'ctx>(
    env: MicroEnv<'_, 'ctx>,
    chunk: &mut QwenChunkTxn<'_, '_>,
    current: &'ctx Context<'ctx>,
    native: &mut [NativeProjectionRow<'source, 'ctx>],
    (index, stage, prompt_attention, kv): QsaOwners<'lease, 'own, 'ctx>,
) -> Result<NativePromptAttentionBatch<'source, 'lease, 'ctx>> {
    let (binding, cache, layer) = (env.binding, env.cache, env.layer);
    let prior = chunk.prompt_native_qsa_prior(layer, kv)?;
    let mut workspace = cache.native_batch_workspace(binding, current)?.ok_or(Error::IdentityMismatch)?;
    let owner = index.as_mut().ok_or(Error::IdentityMismatch)?;
    let owners = PromptChunkOwners { binding, cache, chunk };
    let index_devices = PromptIndexDevices { owner, workspace: &mut workspace };
    let index = qsa_prompt_index::prepare(owners, layer, &prior, native, index_devices)?;
    let stage = stage.as_mut().ok_or(Error::IdentityMismatch)?;
    let attention = prompt_attention.as_mut().ok_or(Error::IdentityMismatch)?;
    let devices = PromptDevices { kv, stage, attention, workspace: &mut workspace };
    let completed = Batch::complete(owners, layer, index, &prior, devices)?;
    drop(workspace);
    Ok(completed)
}

/// Publishes the attended values of every row into its step transaction, in window order.
fn qsa_native_publish<'source, 'ctx>(
    env: MicroEnv<'_, 'ctx>,
    chunk: &mut QwenChunkTxn<'_, '_>,
    (attention, completed, kv): (
        &[ChunkAttentionRow],
        &NativePromptAttentionBatch<'source, '_, 'ctx>,
        &QsaPromptKv<'ctx>,
    ),
    cancelled: &mut impl FnMut() -> bool,
    (attended, proofs): (&mut Vec<NativeAttended<'source, 'ctx>>, &mut Vec<PreparedLayerRow>),
) -> Result<()> {
    for (local, source) in attention.iter().enumerate() {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let index = chunk.micro_row_index(local)?;
        let (row, proof) = chunk.prepare_attention_layer_batch(index, env.layer, source, |txn, read| {
            let row = LayerResidual { layer: env.layer, input: read.ready() };
            completed.publish_row(PromptWeights::new(env.binding, env.cache), txn, row, kv)
        })?;
        attended.push(row);
        proofs.push(proof);
    }
    Ok(())
}

fn qsa_native_project_out<'ctx>(
    env: MicroEnv<'_, 'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    current: &'ctx Context<'ctx>,
    (attended, proofs): (&[NativeAttended<'_, 'ctx>], &[PreparedLayerRow]),
) -> Result<Vec<QsaReady>> {
    let (binding, cache) = (env.binding, env.cache);
    let mut owner = cache.qsa_native_workspace(binding, current)?.ok_or(Error::IdentityMismatch)?;
    let mut workspace = cache.native_batch_workspace(binding, current)?.ok_or(Error::IdentityMismatch)?;
    let layer = env.layer;
    let devices = NativeQsaDevices { owner: &mut owner, workspace: &mut workspace };
    let rows = AttendedRows { rows: attended, proofs };
    crate::qwen_forward::qsa_prefill_batch::project_out(PromptWeights::new(binding, cache), chunk, layer, rows, devices)
}

/// One attention block per row from the projected-out QSA results.
fn qsa_native_output_blocks<'ctx>(
    env: MicroEnv<'_, 'ctx>,
    chunk: &mut QwenChunkTxn<'_, '_>,
    bank: &GrMicroAttentionBank<'ctx>,
    (attention, output, attended): (&[ChunkAttentionRow], Vec<QsaReady>, &[NativeAttended<'_, 'ctx>]),
    (cancelled, micro): (&mut impl FnMut() -> bool, &mut MicroRows),
) -> Result<()> {
    for (local, (result, source)) in output.into_iter().zip(attention).enumerate() {
        let block = chunk.prepare_attention_output_after_causal(&micro.proofs[local], source, |txn, read| {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            attended[local].validate_for_txn(env.binding, txn, env.layer)?;
            result.validate_origin(&env.binding.identity(), env.layer)?;
            result.identity().validate(txn.token(), txn.position(), env.layer)?;
            let (output, identity) = (result.output(), result.identity());
            let request = MicroBlockRequest { index: local, read, block: output, identity };
            GrStage::prepare_micro_attention_block(env.binding, bank, request, txn)
        })?;
        micro.blocks.push(block);
    }
    Ok(())
}
