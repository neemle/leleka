//! The FFN read of a chunk attention row: the detached attention residual and the block output (`AttentionHandoff`)
//! go to the retained GR bank. Also the layer-0 pair diagnostic, whose four-row chunk must refuse with the executor
//! error.

use super::{DenseWeightCache, ForwardPhase, GrStage, ModelBinding, Result, diagnose};
#[cfg(test)]
use super::{
    ChunkMoePolicy, Dimension, Error, KarPleCache, MoeWeightCache, OutputStage, PrefillChunkInputs, QwenForward,
    QwenSession, Stage, TokenId,
};
use crate::qwen_forward::gr::AttentionBlockOutput;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use crate::qwen_forward::loaded_target_owners::LoadedTargetOwners;

// Explicit private entry selects the retained path. Normal serving enters
// prepare_prefill_chunk_cached(false) and keeps its original host transport.
/// The detached attention residual and the attention block output that is injected into it.
#[derive(Clone, Copy)]
pub(super) struct AttentionHandoff<'a> {
    residual: &'a super::super::super::gr::DetachedGrRead,
    block: AttentionBlockOutput<'a>,
}

impl<'a> AttentionHandoff<'a> {
    /// The handoff of `block` (the output computed for `identity`) into `residual`.
    pub(super) fn new(
        residual: &'a super::super::super::gr::DetachedGrRead,
        block: &'a [f32],
        identity: super::super::super::contract::TokenLayer,
    ) -> Self {
        Self { residual, block: AttentionBlockOutput { values: block, identity } }
    }
}

pub(super) fn read_chunk_attention_ffn<'cache, 'ctx>(
    binding: &ModelBinding,
    handoff: AttentionHandoff<'_>,
    txn: &mut super::super::super::session::QwenStepTxn,
    cache: &'cache DenseWeightCache<'ctx>,
    retained: bool,
) -> Result<super::super::super::gr::GrRead<'cache, 'ctx>> {
    let AttentionHandoff { residual, block: AttentionBlockOutput { values: block, identity } } = handoff;
    let layer = identity.layer();
    let pos = identity.position();
    if retained {
        let owner = diagnose(
            ForwardPhase::GrAttentionInject,
            layer.get(),
            pos,
            GrStage::inject_retained(binding, residual, handoff.block, txn, cache),
        )?;
        diagnose(ForwardPhase::GrFfn, layer.get(), pos, GrStage::read_retained_ffn(binding, owner, txn, cache))
    } else {
        let result = diagnose(
            ForwardPhase::GrAttentionInject,
            layer.get(),
            pos,
            GrStage::inject_detached(binding, residual, block, identity, txn),
        );
        let injected = residual.finish(result)?;
        diagnose(ForwardPhase::GrFfn, layer.get(), pos, GrStage::read_ffn(binding, layer, &injected, txn, Some(cache)))
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl QwenForward {
    pub(crate) fn test_layer0_pair_on_loaded(
        owners: LoadedTargetOwners<'_, '_, '_, '_, '_, '_>,
    ) -> Result<crate::qwen_forward::layer0_mmq_observation::Report> {
        let LoadedTargetOwners { binding, session, output, kar, moe, dense } = owners;
        let before = session.test_reset_replay_snapshot(binding)?;
        if !before.has_prefix(0, [-1, -1]) {
            return Err(Error::IdentityMismatch);
        }
        let observation = crate::qwen_forward::layer0_mmq_observation::Scope::begin()?;
        Self::run_layer0_diagnostic(binding, session, output, (kar, moe, dense))?;
        let after = session.test_reset_replay_snapshot(binding)?;
        if !before.numeric_eq(&after) {
            return Err(Error::IdentityMismatch);
        }
        observation.take()
    }

    /// The four-row chunk under the layer-0 diagnostic policy must refuse with the executor error.
    fn run_layer0_diagnostic<'driver>(
        binding: &ModelBinding,
        session: &mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        (kar, moe, dense): (&mut KarPleCache<'_>, &mut MoeWeightCache<'driver>, &DenseWeightCache<'_>),
    ) -> Result<()> {
        let vocab = Dimension::new(248320)?;
        let ids = [TokenId::new(0, vocab)?, TokenId::new(1, vocab)?, TokenId::new(0, vocab)?, TokenId::new(1, vocab)?];
        let inputs = PrefillChunkInputs {
            binding,
            tokens: &ids,
            known_next: None,
            output,
            kar_cache: Some(kar),
            dense_cache: dense,
            host_remaining: 512 * 1024 * 1024,
        };
        let result =
            Self::prepare_prefill_chunk_with_policy(inputs, session, moe, || false, ChunkMoePolicy::Layer0Diagnostic);
        match result {
            Err(Error::Unsupported(Stage::Executor)) => Ok(()),
            Err(primary) => Err(primary),
            Ok(txn) => {
                drop(txn);
                Err(Error::IdentityMismatch)
            }
        }
    }
}
