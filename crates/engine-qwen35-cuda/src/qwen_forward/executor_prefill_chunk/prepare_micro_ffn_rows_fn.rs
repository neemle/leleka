//! Moved out of the parent module by STRA-338: fn prepare_micro_ffn_rows.

#[allow(unused_imports)]
use super::*;


/// Causal attention advances once in the real chunk journal. Its completed
/// blocks are coupled to the retained GR bank, which then performs one whole
/// FFN read before actual per-row routing. No detached row is reconstructed.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_micro_ffn_rows<'source, 'ctx, 'driver>(
    binding: &ModelBinding,
    layer: LayerId,
    kind: BoundLayerKind,
    chunk: &mut QwenChunkTxn<'_, 'driver>,
    attention: &'source [super::super::super::session::chunk::ChunkAttentionRow],
    projected: &mut [Vec<super::super::super::q6_attention_columns::ProjectionRow<'source, 'ctx>>],
    bank: super::super::super::gr::GrMicroAttentionBank<'ctx>,
    mut device_gdn: Option<&mut super::super::super::gdn::chunk_device::GdnChunkDevice<'ctx>>,
    cache: &DenseWeightCache<'ctx>,
    moe_cache: &mut MoeWeightCache<'driver>,
    native_prompt: bool,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(
    Vec<super::super::super::session::chunk::ChunkFfnRow>,
    Option<super::super::super::moe_prefill_batch::MoeMicroProducts<'driver>>,
)> {
    let count = chunk.micro_len()?;
    if attention.len() != count || projected.len() != count || !(1..=64).contains(&count) {
        return Err(Error::IdentityMismatch);
    }
    let mut blocks = Vec::new();
    let mut proofs = Vec::new();
    blocks
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    proofs
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    if native_prompt && kind == BoundLayerKind::Gdn {
        let owner = device_gdn.as_deref_mut().ok_or(Error::IdentityMismatch)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let completed = chunk.prepare_attention_micro_gdn(
            layer,
            attention,
            |micro, current| {
                let mut resources = cache
                    .gdn_batch_resources(binding, current)?
                    .ok_or(Error::IdentityMismatch)?;
                let mut workspace = cache
                    .native_batch_workspace(binding, current)?
                    .ok_or(Error::IdentityMismatch)?;
                let gemm = workspace
                    .gdn_gemm()
                    .map_err(super::super::super::gdn::driver_error)?;
                // Keep both real owners and the exclusive shared stream loan
                // alive until the whole producer's complete finite drain.
                GdnStage::step_chunk_batch(
                    binding,
                    layer,
                    micro,
                    current,
                    cache,
                    owner,
                    &mut resources,
                    &gemm,
                )
            },
            |local, txn, read, result| {
                if cancelled() {
                    return Err(Error::Unsupported(Stage::Executor));
                }
                result.validate_origin(&binding.identity())?;
                result
                    .identity()
                    .validate(txn.token(), txn.position(), layer)?;
                let block = GrStage::prepare_micro_attention_block(
                    binding,
                    &bank,
                    local,
                    read,
                    result.output(),
                    result.identity(),
                    txn,
                )?;
                Ok((block, result.into_edge()))
            },
        )?;
        for (block, proof) in completed {
            blocks.push(block);
            proofs.push(proof);
        }
    } else if native_prompt && kind == BoundLayerKind::Qsa {
        if device_gdn.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let inputs = attention.iter().map(|row| row.ready()).collect::<Vec<_>>();
        let current = cache.retained_context(binding, chunk.context()?)?;
        let mut native = {
            let mut owner = cache
                .qsa_native_workspace(binding, current)?
                .ok_or(Error::IdentityMismatch)?;
            let mut workspace = cache
                .native_batch_workspace(binding, current)?
                .ok_or(Error::IdentityMismatch)?;
            super::super::super::qsa_prefill_batch::project(
                binding,
                cache,
                chunk,
                layer,
                &inputs,
                &mut owner,
                &mut workspace,
            )?
        };
        let mut attended = Vec::new();
        attended
            .try_reserve_exact(count)
            .map_err(|_| Error::InputAllocation)?;
        {
            let mut resources = cache.native_qsa(binding, current)?;
            let slot =
                super::super::super::qsa_native_resources::NativeQsaResources::layer_slot(layer.get())?;
            let super::super::super::qsa_native_resources::NativeQsaResources {
                index,
                stage,
                attention: prompt_attention,
                kv,
                ..
            } = &mut *resources;
            let kv = kv.get_mut(slot).ok_or(Error::IdentityMismatch)?;
            let prior = chunk.prompt_native_qsa_prior(layer, kv)?;
            let mut workspace = cache
                .native_batch_workspace(binding, current)?
                .ok_or(Error::IdentityMismatch)?;
            let index = super::super::super::qsa_prompt_index::prepare(
                binding,
                cache,
                chunk,
                layer,
                &prior,
                &mut native,
                index.as_mut().ok_or(Error::IdentityMismatch)?,
                &mut workspace,
            )?;
            let completed = super::super::super::qsa_attention::NativePromptAttentionBatch::complete(
                binding,
                cache,
                chunk,
                layer,
                index,
                &prior,
                kv,
                stage.as_mut().ok_or(Error::IdentityMismatch)?,
                prompt_attention.as_mut().ok_or(Error::IdentityMismatch)?,
                &mut workspace,
            )?;
            drop(workspace);
            let causal = (|| -> Result<()> {
                for (local, source) in attention.iter().enumerate() {
                    if cancelled() {
                        return Err(Error::Unsupported(Stage::Executor));
                    }
                    let index = chunk.micro_row_index(local)?;
                    let (row, proof) = chunk.prepare_attention_layer_batch(
                        index,
                        layer,
                        source,
                        |txn, read| {
                            completed.publish_row(binding, cache, txn, layer, read.ready(), kv)
                        },
                    )?;
                    attended.push(row);
                    proofs.push(proof);
                }
                Ok(())
            })();
            let cleanup = completed.close();
            causal?;
            cleanup?;
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let output = {
            let mut owner = cache
                .qsa_native_workspace(binding, current)?
                .ok_or(Error::IdentityMismatch)?;
            let mut workspace = cache
                .native_batch_workspace(binding, current)?
                .ok_or(Error::IdentityMismatch)?;
            super::super::super::qsa_prefill_batch::project_out(
                binding,
                cache,
                chunk,
                layer,
                &attended,
                &proofs,
                &mut owner,
                &mut workspace,
            )?
        };
        if output.len() != count {
            return Err(Error::IdentityMismatch);
        }
        for (local, (result, source)) in output.into_iter().zip(attention).enumerate() {
            blocks.push(chunk.prepare_attention_output_after_causal(
                &proofs[local],
                source,
                |txn, read| {
                    if cancelled() {
                        return Err(Error::Unsupported(Stage::Executor));
                    }
                    attended[local].validate_for_txn(binding, txn, layer)?;
                    result.validate_origin(&binding.identity(), layer)?;
                    result
                        .identity()
                        .validate(txn.token(), txn.position(), layer)?;
                    GrStage::prepare_micro_attention_block(
                        binding,
                        &bank,
                        local,
                        read,
                        result.output(),
                        result.identity(),
                        txn,
                    )
                },
            )?);
        }
    } else {
        for (local, source) in attention.iter().enumerate() {
            let index = chunk.micro_row_index(local)?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let (token, position) = chunk.row_ids(index)?;
            let completed = if let Some(owner) = device_gdn.as_deref_mut() {
                if kind != BoundLayerKind::Gdn {
                    return Err(Error::IdentityMismatch);
                }
                chunk.prepare_attention_device_gdn(index, layer, source, |txn, read, row| {
                    let result = diagnose(
                        ForwardPhase::Gdn,
                        layer.get(),
                        position,
                        GdnStage::step_chunk_selected(
                            binding,
                            layer,
                            read.ready(),
                            txn,
                            cache,
                            owner,
                            row,
                            projected[local].first_mut(),
                        ),
                    )?;
                    result.validate_origin(&binding.identity())?;
                    result.identity().validate(token, position, layer)?;
                    let block = GrStage::prepare_micro_attention_block(
                        binding,
                        &bank,
                        local,
                        read,
                        result.output(),
                        result.identity(),
                        txn,
                    )?;
                    Ok((block, result.into_edge()))
                })
            } else {
                chunk.prepare_attention_layer_batch(index, layer, source, |txn, read| match kind {
                    BoundLayerKind::Gdn => {
                        let prior = txn.gdn_prior(layer)?;
                        let mut result = diagnose(
                            ForwardPhase::Gdn,
                            layer.get(),
                            position,
                            if let Some(projection) = projected[local].first_mut() {
                                GdnStage::step_projected(
                                    binding,
                                    layer,
                                    read.ready(),
                                    &prior,
                                    txn,
                                    cache,
                                    projection,
                                )
                            } else {
                                GdnStage::step(
                                    binding,
                                    layer,
                                    read.ready(),
                                    &prior,
                                    txn,
                                    Some(cache),
                                )
                            },
                        )?;
                        result.validate_origin(&binding.identity())?;
                        result.identity().validate(token, position, layer)?;
                        let pending = result.take_pending()?;
                        txn.stage_gdn(&prior, pending)?;
                        GrStage::prepare_micro_attention_block(
                            binding,
                            &bank,
                            local,
                            read,
                            result.output(),
                            result.identity(),
                            txn,
                        )
                    }
                    BoundLayerKind::Qsa => {
                        let result = {
                            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                            let native = cache
                                .has_native_qsa()
                                .then_some(cache)
                                .map(|cache| {
                                    diagnose(
                                        ForwardPhase::QsaAttention,
                                        layer.get(),
                                        position,
                                        QsaAttentionStage::decode_native(
                                            binding,
                                            layer,
                                            read.ready(),
                                            txn,
                                            cache,
                                        ),
                                    )
                                })
                                .transpose()?;
                            #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
                            let native = None;
                            if let Some(completed) = native {
                                completed
                            } else {
                                let prior = txn.qsa_prior(layer)?;
                                let mut prepared = diagnose(
                                    ForwardPhase::QsaIndex,
                                    layer.get(),
                                    position,
                                    QsaIndexStage::prepare_projected(
                                        binding,
                                        layer,
                                        read.ready(),
                                        position,
                                        &prior,
                                        txn,
                                        cache,
                                        &mut projected[local],
                                    ),
                                )?;
                                prepared.validate_origin(&binding.identity(), layer)?;
                                prepared.identity().validate(token, position, layer)?;
                                let pending = prepared.take_pending()?;
                                txn.stage_qsa(&prior, pending)?;
                                let result = diagnose(
                                    ForwardPhase::QsaAttention,
                                    layer.get(),
                                    position,
                                    QsaAttentionStage::decode_with_scratch(
                                        binding,
                                        layer,
                                        prepared,
                                        txn,
                                        Some(cache),
                                        cache.qsa_attention_workspace(),
                                    ),
                                )?;
                                result
                            }
                        };
                        result.validate_origin(&binding.identity(), layer)?;
                        result.identity().validate(token, position, layer)?;
                        GrStage::prepare_micro_attention_block(
                            binding,
                            &bank,
                            local,
                            read,
                            result.output(),
                            result.identity(),
                            txn,
                        )
                    }
                })
            }?;
            blocks.push(completed.0);
            proofs.push(completed.1);
        }
    }
    if cancelled() {
        return Err(Error::Unsupported(Stage::Executor));
    }
    let reads = chunk
        .batch_outputs(|_| GrStage::inject_micro_attention_ffn(binding, bank, blocks, cache))?;
    if reads.len() != proofs.len() {
        return Err(Error::IdentityMismatch);
    }
    let products = if native_prompt {
        for (proof, read) in proofs.iter().zip(&reads) {
            chunk.validate_prepared_ffn_read(proof, read)?;
        }
        let inputs = reads.iter().map(|read| read.ready()).collect::<Vec<_>>();
        Some(chunk.batch_outputs(|current| {
            let router = cache.router(binding, layer.get())?;
            let transient = super::super::super::moe_prefill_batch::MoePrefillStage::transient_bytes(
                count,
                super::super::super::moe_prefill_batch::MoeBf16Profile::HighOnly,
            )?;
            moe_cache.reserve_mmq_transient(binding, current, transient)?;
            moe_cache.with_native_shared_weights(
                binding,
                current,
                layer,
                transient,
                |context, weights, resources| {
                    cache.retained_context(binding, context)?;
                    let mut workspace = cache
                        .native_batch_workspace(binding, context)?
                        .ok_or(Error::IdentityMismatch)?;
                    let gemm = workspace
                        .gdn_gemm()
                        .map_err(super::super::super::qsa_index::driver_error)?;
                    super::super::super::moe_prefill_batch::MoePrefillStage::route_shared_micro(
                        binding, layer, &inputs, context, router, weights, None, resources, &gemm,
                    )
                },
            )
        })?)
    } else {
        None
    };
    let mut rows = Vec::new();
    rows.try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    for (local, (proof, read)) in proofs.into_iter().zip(reads).enumerate() {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        rows.push(chunk.prepare_ffn_after_attention(proof, read, |txn, read| {
            let route = if let Some(products) = products.as_ref() {
                GrStage::validate_detached_ffn(binding, layer, &read, txn)?;
                super::super::super::moe_route::route_batch_row(
                    binding,
                    read.ready().identity(),
                    products.rows().get(local).ok_or(Error::IdentityMismatch)?,
                )?
            } else {
                diagnose(
                    ForwardPhase::MoeRoute,
                    layer.get(),
                    txn.position(),
                    MoeRouteStage::route_from_ffn(binding, layer, read.ready(), txn, Some(cache)),
                )?
            };
            MoeExpertStage::prepare_chunk_row_detached(binding, layer, read, route, txn)
        })?);
    }
    Ok((rows, products))
}
