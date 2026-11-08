//! STRA-338 size: the input phase of `OriginalPromptExecutor::forward` (staging, row upload, PLE read-ahead).

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::kar_ple_cache::KarPleStaged;

/// What the staging of one chunk's inputs leaves behind: the chunk-wide staged input, the staged PLE rows and the
/// two tokens before the chunk (the per-token host path stages nothing).
type StagedPrompt = (Option<StagedInput>, Option<KarPleStaged>, Option<[i32; 2]>);

impl<'ctx> OriginalPromptExecutor<'ctx> {
    pub(super) fn stage_prompt_inputs(
        binding: &ModelBinding,
        txn: &mut OriginalPromptTxn<'_, 'ctx>,
        tokens: &[TokenId],
        kar: &mut Option<&mut KarPleCache<'ctx>>,
    ) -> Result<StagedPrompt> {
        let input_span = prof::span(PStage::Input, None);
        // KAR inputs are staged chunk-wide: embeddings broadcast and PLE rows decoded on the device
        // (LELEKA_PREFILL_STAGED_INPUT=0: the per-token host path, the A/B arm).
        let staged = if binding.kar_ple_binding().is_some() && staged_input_enabled() {
            Self::stage_inputs_batched(binding, txn, tokens, kar)?
        } else {
            Self::stage_inputs_per_token(binding, txn, tokens, kar)?;
            (None, None, None)
        };
        drop(input_span);
        Ok(staged)
    }

    fn stage_inputs_batched(
        binding: &ModelBinding,
        txn: &mut OriginalPromptTxn<'_, 'ctx>,
        tokens: &[TokenId],
        kar: &mut Option<&mut KarPleCache<'ctx>>,
    ) -> Result<StagedPrompt> {
        let mut first_predecessors: Option<[i32; 2]> = None;
        let mut staged = StagedInput::default();
        for &token in tokens {
            txn.stage_input(|step| {
                let pos = step.position();
                if first_predecessors.is_none() {
                    first_predecessors = Some(step.input_predecessors()?);
                }
                match kar.as_deref() {
                    Some(cache) => {
                        let input = crate::qwen_forward::input::PositionedToken { token, position: pos };
                        InputStage::consume_kar_deferred(binding, cache, input, step, &mut staged)
                    }
                    None => Err(Error::IdentityMismatch),
                }
            })?;
        }
        let cache = kar.as_deref_mut().ok_or(Error::IdentityMismatch)?;
        let kar_binding = binding.kar_ple_binding().ok_or(Error::IdentityMismatch)?;
        let _ple_span = prof::span(PStage::InputPle, None);
        let staged_ple = Some(cache.stage_batch(kar_binding, staged.ple_rows())?);
        Ok((Some(staged), staged_ple, first_predecessors))
    }

    fn stage_inputs_per_token(
        binding: &ModelBinding,
        txn: &mut OriginalPromptTxn<'_, 'ctx>,
        tokens: &[TokenId],
        kar: &mut Option<&mut KarPleCache<'ctx>>,
    ) -> Result<()> {
        for &token in tokens {
            txn.stage_input(|step| {
                let pos = step.position();
                match (binding.kar_ple_binding(), kar.as_deref_mut()) {
                    (None, None) => InputStage::consume(binding, token, pos, step),
                    (Some(_), Some(cache)) => InputStage::consume_kar(binding, cache, token, pos, step),
                    _ => Err(Error::IdentityMismatch),
                }
            })?;
        }
        Ok(())
    }

    /// Source rows, upload and device initialization of the chunk's rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn initialize_prompt_rows<'arena, 'loan>(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, 'ctx>,
        tokens: &[TokenId],
        kar: &mut Option<&mut KarPleCache<'ctx>>,
        arena: &'arena mut OriginalPrefillArena<'loan, 'ctx>,
        (staged_input, staged_ple): (Option<&StagedInput>, Option<KarPleStaged>),
    ) -> Result<PromptDeviceRows<'static, 'arena, 'loan, 'ctx>> {
        let drain = Some(self.context as &dyn prof::Drain);
        let init_span = prof::span(PStage::Initialize, drain);
        let sources = Self::prompt_sources(binding, self.context, txn, tokens.len())?;
        let upload_span = prof::span(PStage::InitUpload, drain);
        let prompt = self.prompt.as_mut().ok_or(Error::IdentityMismatch)?;
        let lease = arena.begin_rows(tokens.len()).map_err(driver_error)?;
        let rows = match (staged_input, staged_ple) {
            (Some(input), Some(ple)) => {
                let cache = kar.as_deref_mut().ok_or(Error::IdentityMismatch)?;
                Self::initialize_staged_rows(binding, dense, self.context, prompt, cache, lease, sources, (input, ple))?
            }
            _ => PromptDeviceRows::initialize(binding, dense, self.context, prompt, lease, sources, None)?,
        };
        drop(upload_span);
        drop(init_span);
        Ok(rows)
    }

    /// The device scatters the staged embedding and PLE rows; the PLE cache learns them only after that succeeded.
    #[allow(clippy::too_many_arguments)]
    fn initialize_staged_rows<'arena, 'loan>(
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        context: &'ctx Context<'ctx>,
        prompt: &mut OriginalPromptDevice<'ctx>,
        cache: &mut KarPleCache<'ctx>,
        lease: leleka_cuda_driver::OriginalPromptRows<'arena, 'loan, 'ctx>,
        sources: Vec<PromptDeviceSource<'static, 'ctx>>,
        (input, ple): (&StagedInput, KarPleStaged),
    ) -> Result<PromptDeviceRows<'static, 'arena, 'loan, 'ctx>> {
        let result = Self::scatter_staged_rows(binding, dense, context, (prompt, cache), (lease, sources, input, &ple));
        match result {
            Ok(rows) => {
                cache.commit(ple);
                Ok(rows)
            }
            // the device may already hold part of the scatter: the cache is not trusted again
            Err(error) => {
                cache.invalidate();
                Err(error)
            }
        }
    }

    /// One source row per token of the chunk.
    fn prompt_sources(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        txn: &OriginalPromptTxn<'_, 'ctx>,
        rows: usize,
    ) -> Result<Vec<PromptDeviceSource<'static, 'ctx>>> {
        let mut sources = Vec::new();
        sources.try_reserve_exact(rows).map_err(|_| Error::InputAllocation)?;
        let sources_span = prof::span(PStage::InitSources, None);
        for local in 0..rows {
            sources.push(PromptDeviceSource::from_original(binding, context, txn, local)?);
        }
        drop(sources_span);
        Ok(sources)
    }

    /// The device initialization with the embedding rows and the PLE updates of the chunk staged in place.
    fn scatter_staged_rows<'arena, 'loan>(
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        context: &'ctx Context<'ctx>,
        (prompt, cache): (&mut OriginalPromptDevice<'ctx>, &mut KarPleCache<'ctx>),
        (lease, sources, input, ple): (
            leleka_cuda_driver::OriginalPromptRows<'arena, 'loan, 'ctx>,
            Vec<PromptDeviceSource<'static, 'ctx>>,
            &StagedInput,
            &KarPleStaged,
        ),
    ) -> Result<PromptDeviceRows<'static, 'arena, 'loan, 'ctx>> {
        let (ple_cache, ple_books) = cache.device_parts();
        let stage = PromptInputStage {
            embedding_rows: input.embedding_rows(),
            embedding_index: input.embedding_index(),
            ple_cache,
            ple_books,
            ple_updates: ple.updates(),
            ple_slots: ple.slots(),
        };
        PromptDeviceRows::initialize(binding, dense, context, prompt, lease, sources, Some(stage))
    }

    /// The PLE packets of the next chunk are read from the archive on a thread of their own while this chunk computes
    /// (they are a function of the tokens and the archive only); `stage_batch` of that chunk takes them from there.
    pub(super) fn read_ahead_next_chunk(
        &self,
        binding: &ModelBinding,
        source: &std::rc::Rc<OriginalPromptInput>,
        (tokens, first_position): (&[TokenId], u64),
        kar: &mut Option<&mut KarPleCache<'ctx>>,
        first_predecessors: Option<[i32; 2]>,
    ) {
        let (Some(cache), Some(kar_binding), Some(mut before)) =
            (kar.as_deref_mut(), binding.kar_ple_binding(), first_predecessors)
        else {
            return;
        };
        let next_first = first_position + tokens.len() as u64;
        let want = self.capacity.min(source.len().saturating_sub(next_first as usize));
        if want == 0 {
            return;
        }
        let Ok(next) = source.window(binding, next_first, want) else { return };
        for &token in tokens {
            before = [before[1], token.get() as i32];
        }
        if let Ok(rows) = InputStage::ple_rows_ahead(binding, before, next) {
            cache.read_ahead(kar_binding, &rows);
        }
    }
}
