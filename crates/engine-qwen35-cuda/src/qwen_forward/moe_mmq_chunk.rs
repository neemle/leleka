//! Explicit experimental adaptive MMQ chunk producer. Native T1 stays native.
//! Real sealed rows, one source/Q8 layer batch, real group leases, one slotpack.
use super::resident_slotpack::{SealedLayer, SlotPacks};
use super::{
    BoundExpert, Cell, ChunkFfnLayer, ChunkFfnRow, Context, DEVICE_PEAK, DeviceBuffer, DownScope, DriverError, Error,
    ExpertReady, K, LayerId, MmqChunkRequest, ModelBinding, MoeExpertSelection, MoeExpertStage, MoeExpertWeights,
    MoeMatrixKind, MoeMatrixRole, MoeWeightCache, N, Pair, QwenChunkTxn, Rc, Result, Stage, TransportBuffer,
    binding_error, driver_error, grouped_pairs,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;
use leleka_cuda_driver::MmqWorkspace;
#[path = "moe_mmq_chunk/admission_fns.rs"]
mod admission_fns;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_mmq_adaptive.rs"]
mod original_adaptive;
#[path = "moe_mmq_chunk/resident_layer.rs"]
mod resident_layer;
use admission_fns::{mmq_triplets, rows_supported};
use resident_layer::{Resident, execute_resident};

impl MoeExpertStage {
    pub(in crate::qwen_forward) fn execute_chunk_mmq<'ctx>(
        ffn: ChunkFfnLayer<'_>,
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<ExpertReady>> {
        Self::execute_chunk_mmq_with_finish(
            ffn,
            chunk,
            cache,
            cancelled,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            None,
        )
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn execute_chunk_mmq_native_prompt<'ctx>(
        ffn: ChunkFfnLayer<'_>,
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        finish: super::prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
    ) -> Result<Vec<ExpertReady>> {
        Self::execute_chunk_mmq_with_finish(ffn, chunk, cache, cancelled, Some(finish))
    }
    fn execute_chunk_mmq_with_finish<'ctx>(
        ffn: ChunkFfnLayer<'_>,
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native: Option<
            super::prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
        >,
    ) -> Result<Vec<ExpertReady>> {
        let ChunkFfnLayer { binding, layer, rows } = ffn;
        if rows.len() != chunk.micro_len()? || !(1..=64).contains(&rows.len()) {
            return Err(Error::InvalidDimension);
        }
        ChunkCall {
            binding,
            layer,
            rows,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native,
            #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
            marker: std::marker::PhantomData,
        }
        .run(chunk, cache, cancelled)
    }
}

/// The sealed chunk transaction a resident batch reads and the device context it runs on.
pub(super) struct ActualChunk<'a, 'ctx> {
    pub(super) txn: &'a QwenChunkTxn<'a, 'ctx>,
    pub(super) context: &'ctx Context<'ctx>,
}

/// One MMQ layer batch: the rows plus the optional native prompt finish.
pub(super) struct ChunkCall<'a, 'ctx, 'l, 'd> {
    pub(super) binding: &'a ModelBinding,
    pub(super) layer: LayerId,
    pub(super) rows: &'a [ChunkFfnRow],
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) native: Option<super::prompt_finish::NativePromptFinish<'l, 'ctx, 'd>>,
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) marker: std::marker::PhantomData<(&'ctx (), &'l (), &'d ())>,
}

impl<'ctx> ChunkCall<'_, 'ctx, '_, '_> {
    /// The original prompt operator is selected only with the native prompt finish and an original-prompt cache.
    fn original_prompt(&self, cache: &MoeWeightCache<'ctx>) -> bool {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        return self.native.is_some() && cache.has_original_prompt_mmq();
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        return false;
    }

    fn run(
        self,
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<ExpertReady>> {
        match self.admit(chunk, cache)? {
            Some(admission) => self.execute_admitted(chunk, cache, cancelled, &admission),
            None => self.execute_unsupported(chunk, cache, cancelled),
        }
    }

    /// The MMQ admission of the batch; `None` when any slot kind or the cache policy is unsupported.
    fn admit(
        &self,
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
    ) -> Result<Option<crate::qwen_forward::moe_weight_cache::MmqChunkAdmission>> {
        let (binding, layer, rows) = (self.binding, self.layer, self.rows);
        let original_prompt = self.original_prompt(cache);
        let supported = rows_supported(chunk, layer, rows, original_prompt, original_prompt || rows.len() > 1)?;
        if !supported {
            return Ok(None);
        }
        let triplets = if original_prompt || cache.requires_iq3_mmq_admission() {
            mmq_triplets(binding, layer, rows)?
        } else {
            Vec::new()
        };
        cache.admit_mmq_chunk(
            binding,
            chunk.context()?,
            MmqChunkRequest { row_count: rows.len(), triplets: &triplets, original_prompt },
        )
    }

    /// Actual21/23, T1 and GU22 under the IQ3-only policy take native. This is an admission decision BEFORE MMQ
    /// numerics, not error fallback.
    fn execute_unsupported(
        self,
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<ExpertReady>> {
        let (binding, layer, rows) = (self.binding, self.layer, self.rows);
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(finish) = self.native {
            let ffn = ChunkFfnLayer { binding, layer, rows };
            return MoeExpertStage::execute_chunk_native_prompt(ffn, chunk, cache, cancelled, finish);
        }
        let result = MoeExpertStage::execute_chunk(ChunkFfnLayer { binding, layer, rows }, chunk, cache, cancelled);
        #[cfg(test)]
        if result.is_ok() {
            cache.note_test_mmq_dispatch(false, rows.len());
        }
        result
    }

    fn execute_admitted(
        self,
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        admission: &crate::qwen_forward::moe_weight_cache::MmqChunkAdmission,
    ) -> Result<Vec<ExpertReady>> {
        let (binding, layer, rows) = (self.binding, self.layer, self.rows);
        let context = cache.mmq_context(binding, chunk.context()?)?;
        let result = chunk.batch_outputs_ffn(layer, rows, |actual, observed| {
            if !std::ptr::eq(context, observed) {
                return Err(Error::IdentityMismatch);
            }
            cache.with_mmq_workspace(binding, context, admission, |cache, workspace| {
                self.resident(ActualChunk { txn: actual, context }, cache, workspace, cancelled)
            })
        });
        #[cfg(test)]
        if result.is_ok() {
            // Actual GU/Up/Down, all ten slot copies, shared/combine, finite
            // output and explicit cleanup succeeded before this observation.
            cache.note_test_mmq_dispatch(true, rows.len());
        }
        result
    }

    fn resident(
        self,
        actual: ActualChunk<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        workspace: &mut MmqWorkspace<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<ExpertReady>> {
        let resident = Resident {
            txn: actual.txn,
            context: actual.context,
            binding: self.binding,
            layer: self.layer,
            rows: self.rows,
        };
        execute_resident(
            resident,
            cache,
            workspace,
            cancelled,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            self.native,
        )
    }
}
fn mmq_error(error: DriverError) -> Error {
    match error {
        DriverError::InvalidQ8Activation | DriverError::NonFiniteMmqOutput(_) => Error::NonFinite,
        other => driver_error(other),
    }
}
