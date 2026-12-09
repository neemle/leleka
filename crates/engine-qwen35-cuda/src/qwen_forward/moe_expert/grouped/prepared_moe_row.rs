//! Per-row entry of the chunk MoE stage: prepares a row from its detached GR read and route, and executes the rows of
//! a chunk layer on the ordinary or the native-prompt path. The chunk transaction validates each row and its micro-
//! batch size (1 to 64 rows) before experts run; the direct packet path is used when the cache allows it. Also holds
//! the row-to-expert inverse grouping.

use super::bound_rows::DirectPacketInputs;
use super::{
    BindingIdentity, ChunkFfnRow, Context, DetachedGrRead, Error, ExpertReady, GrRole, GrStage, K, LayerId,
    ModelBinding, MoeExpertStage, MoeWeightCache, N, Pair, PreparedMoeRow, QwenChunkTxn, QwenStepTxn, Result,
    RoutedExperts, binding_error, execute_bound, prompt_finish, use_direct_packets, validate_values,
};

/// The FFN rows of one chunk layer together with the binding they were sealed against.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ChunkFfnLayer<'a> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) layer: LayerId,
    pub(in crate::qwen_forward) rows: &'a [ChunkFfnRow],
}

impl PreparedMoeRow {
    pub(in crate::qwen_forward) fn validate(
        &self,
        binding: &BindingIdentity,
        token: super::super::super::contract::TokenId,
        position: super::super::super::contract::Position,
        layer: LayerId,
    ) -> Result<()> {
        self.read.ready().validate_origin(binding, GrRole::Ffn(layer.get()))?;
        self.read.ready().identity().validate(token, position, layer)?;
        self.route.validate_binding(binding)?;
        self.route.validate_for(token, position, layer)?;
        if !self.weights.matches(binding, layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(self.read.ready().mixed(), N)
    }
    pub(in crate::qwen_forward) fn into_read(self) -> DetachedGrRead {
        self.read
    }
}
impl MoeExpertStage {
    pub(in crate::qwen_forward) fn prepare_chunk_row(
        binding: &ModelBinding,
        layer: LayerId,
        read: super::super::super::gr::GrRead<'_, '_>,
        route: RoutedExperts,
        txn: &mut QwenStepTxn,
    ) -> Result<PreparedMoeRow> {
        let read = GrStage::detach_ffn(binding, read, txn)?;
        let ids = route.experts().iter().map(|expert| expert.get()).collect::<Vec<u32>>();
        let weights = binding.moe_expert_weights(layer.get(), &ids).map_err(binding_error)?;
        let row = PreparedMoeRow { read, route, weights };
        row.validate(&binding.identity(), txn.token(), txn.position(), layer)?;
        Ok(row)
    }
    /// The microbatch GR producer already completed this actual FFN row. Keep
    /// its owned read rather than issuing a second scalar GR computation.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_chunk_row_detached(
        binding: &ModelBinding,
        layer: LayerId,
        read: DetachedGrRead,
        route: RoutedExperts,
        txn: &mut QwenStepTxn,
    ) -> Result<PreparedMoeRow> {
        GrStage::validate_detached_ffn(binding, layer, &read, txn)?;
        let ids = route.experts().iter().map(|expert| expert.get()).collect::<Vec<u32>>();
        let weights = binding.moe_expert_weights(layer.get(), &ids).map_err(binding_error)?;
        let row = PreparedMoeRow { read, route, weights };
        row.validate(&binding.identity(), txn.token(), txn.position(), layer)?;
        Ok(row)
    }
    pub(in crate::qwen_forward) fn execute_chunk<'ctx>(
        ffn: ChunkFfnLayer<'_>,
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<ExpertReady>> {
        let ChunkFfnLayer { layer, rows, .. } = ffn;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Moe);
        if rows.len() != chunk.micro_len()? || !(1..=64).contains(&rows.len()) {
            return Err(Error::InvalidDimension);
        }
        for (i, row) in rows.iter().enumerate() {
            chunk.validate_ffn_row(chunk.micro_row_index(i)?, layer, row)?;
        }
        if use_direct_packets(cache) {
            return chunk.batch_outputs_ffn(layer, rows, |actual, context| {
                execute_bound_unprompted(context, ffn, cache, cancelled, Some(actual))
            });
        }
        chunk.batch_outputs(|context| execute_bound_unprompted(context, ffn, cache, cancelled, None))
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn execute_chunk_native_prompt<'ctx>(
        ffn: ChunkFfnLayer<'_>,
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        finish: prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
    ) -> Result<Vec<ExpertReady>> {
        let ChunkFfnLayer { layer, rows, .. } = ffn;
        if rows.len() != chunk.micro_len()? || !(1..=64).contains(&rows.len()) || !use_direct_packets(cache) {
            return Err(Error::IdentityMismatch);
        }
        for (index, row) in rows.iter().enumerate() {
            chunk.validate_ffn_row(chunk.micro_row_index(index)?, layer, row)?;
        }
        chunk.batch_outputs_ffn(layer, rows, |actual, context| {
            let direct = DirectPacketInputs { actual: Some(actual), native: Some(finish) };
            execute_bound(context, ffn, cache, cancelled, direct)
        })
    }
}
/// `execute_bound` of the ordinary chunk path: no native prompt finish.
fn execute_bound_unprompted<'ctx>(
    context: &Context<'_>,
    ffn: ChunkFfnLayer<'_>,
    cache: &mut MoeWeightCache<'ctx>,
    cancelled: &mut impl FnMut() -> bool,
    actual: Option<&QwenChunkTxn<'_, 'ctx>>,
) -> Result<Vec<ExpertReady>> {
    let direct = DirectPacketInputs {
        actual,
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        native: None,
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        marker: std::marker::PhantomData,
    };
    execute_bound(context, ffn, cache, cancelled, direct)
} // Actual Strata counts/offsets algorithm, with per-row uniqueness and a checked
// inverse mapping. Private route producers are the only production input.
pub(super) fn grouped_pairs(ids: &[[u32; K]]) -> Result<Vec<Vec<Pair>>> {
    if !(1..=64).contains(&ids.len()) {
        return Err(Error::InvalidDimension);
    }
    let mut groups = Vec::new();
    groups.try_reserve_exact(512).map_err(|_| Error::InputAllocation)?;
    groups.resize_with(512, Vec::new);
    for (row, values) in ids.iter().enumerate() {
        let mut seen = [false; 512];
        for (slot, id) in values.iter().copied().enumerate() {
            let expert = usize::try_from(id).map_err(|_| Error::InvalidExpert)?;
            if expert >= 512 || seen[expert] {
                return Err(Error::InvalidExpert);
            }
            seen[expert] = true;
            groups[expert].try_reserve(1).map_err(|_| Error::InputAllocation)?;
            groups[expert].push(Pair { row, slot });
        }
    }
    Ok(groups)
}
