//! Methods of `MicroRows`: `reserve`, `push`, `collect`, `inject`. Functions: `prepare_micro_ffn_rows`.
//! Defines `MicroEnv`, `MicroSources`, `MicroBlockSources` and 2 more.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]

use super::{
    BoundLayerKind, DenseWeightCache, Error, ForwardPhase, GdnStage, GrStage, LayerId, ModelBinding, MoeExpertStage,
    MoeRouteStage, MoeWeightCache, Position, QwenChunkTxn, QwenForward, QwenStepTxn, Result, Stage, TokenId, diagnose,
};
use crate::qwen_forward::gdn::chunk_device::GdnChunkDevice;
use crate::qwen_forward::gr::{DetachedGrRead, GrMicroAttentionBank, GrMicroAttentionBlock, MicroBlockRequest};
use crate::qwen_forward::moe_prefill_batch::MoeMicroProducts;
use crate::qwen_forward::q6_attention_columns::ProjectionRow;
use crate::qwen_forward::session::chunk::{ChunkAttentionRow, ChunkFfnRow, PreparedLayerRow};
use leleka_cuda_driver::Context;

#[path = "prepare_micro_ffn_rows/ffn_rows.rs"]
mod ffn_rows;
#[path = "prepare_micro_ffn_rows/gdn_native.rs"]
mod gdn_native;
#[path = "prepare_micro_ffn_rows/plain_rows.rs"]
mod plain_rows;
#[path = "prepare_micro_ffn_rows/qsa_native.rs"]
mod qsa_native;

/// What every phase of the micro FFN preparation reads and none changes.
#[derive(Clone, Copy)]
pub(super) struct MicroEnv<'a, 'ctx> {
    pub(super) binding: &'a ModelBinding,
    pub(super) cache: &'a DenseWeightCache<'ctx>,
    pub(super) layer: LayerId,
    pub(super) kind: BoundLayerKind,
    pub(super) native_prompt: bool,
}

/// The attention rows of the window and the projections computed for them.
type MicroSources<'source, 'm, 'ctx> = (&'source [ChunkAttentionRow], &'m mut [Vec<ProjectionRow<'source, 'ctx>>]);

/// What the attention blocks of a micro window are built from: the attention rows with their projected columns, the
/// retained GR bank that reads them and the device GDN owner of the layer (when it has one).
struct MicroBlockSources<'a, 'source, 'ctx> {
    rows: MicroSources<'source, 'a, 'ctx>,
    bank: &'a GrMicroAttentionBank<'ctx>,
    device_gdn: Option<&'a mut GdnChunkDevice<'ctx>>,
}

/// The FFN rows and, for the native prompt, the routed shared products of the window.
type MicroFfn<'driver> = (Vec<ChunkFfnRow>, Option<MoeMicroProducts<'driver>>);

/// The attention blocks of the window and the layer-row proofs of the rows that produced them, in window order.
struct MicroRows {
    blocks: Vec<GrMicroAttentionBlock>,
    proofs: Vec<PreparedLayerRow>,
}

impl MicroRows {
    fn reserve(count: usize) -> Result<Self> {
        let mut blocks = Vec::new();
        let mut proofs = Vec::new();
        blocks.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
        proofs.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
        Ok(Self { blocks, proofs })
    }

    fn push(&mut self, (block, proof): (GrMicroAttentionBlock, PreparedLayerRow)) {
        self.blocks.push(block);
        self.proofs.push(proof);
    }

    /// The attention blocks of every row, produced the way the layer kind and the policy select.
    fn collect<'source, 'ctx, 'driver>(
        &mut self,
        env: MicroEnv<'_, 'ctx>,
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        sources: MicroBlockSources<'_, 'source, 'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let MicroBlockSources { rows, bank, device_gdn } = sources;
        match (env.native_prompt, env.kind) {
            (true, BoundLayerKind::Gdn) => {
                gdn_native::gdn_native_blocks(env, chunk, rows.0, (bank, device_gdn), (cancelled, self))
            }
            (true, BoundLayerKind::Qsa) if device_gdn.is_some() => Err(Error::IdentityMismatch),
            (true, BoundLayerKind::Qsa) => qsa_native::qsa_native_blocks(env, chunk, rows.0, bank, (cancelled, self)),
            _ => plain_rows::plain_row_blocks(env, chunk, rows, (bank, device_gdn), (cancelled, self)),
        }
    }

    /// One whole FFN read of the retained bank over the blocks; returns the proofs with their detached reads.
    fn inject<'ctx>(
        self,
        env: MicroEnv<'_, 'ctx>,
        chunk: &mut QwenChunkTxn<'_, '_>,
        bank: GrMicroAttentionBank<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<PreparedLayerRow>, Vec<DetachedGrRead>)> {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let (binding, cache) = (env.binding, env.cache);
        let reads = chunk.batch_outputs(|_| GrStage::inject_micro_attention_ffn(binding, bank, self.blocks, cache))?;
        if reads.len() != self.proofs.len() {
            return Err(Error::IdentityMismatch);
        }
        Ok((self.proofs, reads))
    }
}

/// Causal attention advances once in the real chunk journal. Its completed
/// blocks are coupled to the retained GR bank, which then performs one whole
/// FFN read before actual per-row routing. No detached row is reconstructed.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn prepare_micro_ffn_rows<'source, 'ctx, 'driver>(
    env: MicroEnv<'_, 'ctx>,
    chunk: &mut QwenChunkTxn<'_, 'driver>,
    rows: MicroSources<'source, '_, 'ctx>,
    (bank, device_gdn): (GrMicroAttentionBank<'ctx>, Option<&mut GdnChunkDevice<'ctx>>),
    (moe_cache, cancelled): (&mut MoeWeightCache<'driver>, &mut impl FnMut() -> bool),
) -> Result<MicroFfn<'driver>> {
    let count = chunk.micro_len()?;
    if rows.0.len() != count || rows.1.len() != count || !(1..=64).contains(&count) {
        return Err(Error::IdentityMismatch);
    }
    let mut micro = MicroRows::reserve(count)?;
    micro.collect(env, chunk, MicroBlockSources { rows, bank: &bank, device_gdn }, cancelled)?;
    let (proofs, reads) = micro.inject(env, chunk, bank, cancelled)?;
    let products = ffn_rows::route_native_products(env, chunk, (&proofs, &reads), moe_cache)?;
    let rows = ffn_rows::prepare_ffn_rows(env, chunk, (proofs, reads), (products.as_ref(), cancelled))?;
    Ok((rows, products))
}
