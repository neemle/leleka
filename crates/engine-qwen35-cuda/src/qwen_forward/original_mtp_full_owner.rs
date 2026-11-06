//! Whole `MtpDrafter::load` + `bind` ownership port for the selected Original path.
//! The constructor follows the source acquisition order: immutable MTP roles
//! (RT directory bank or the pinned pack), native output head, optional
//! `draft_vocab.bin` head gather, one shared scalar/full physical layout, then
//! the sole draft-session ring, and finally the loaded `OriginalMtpActor` that
//! links `idle/device/kv_restore/set_*/draft*` to those owners.  It performs no
//! launch and does not manufacture a verifier receipt; the serving adapter
//! supplies those at a later boundary.

use super::{
    contract::{Error, Result, Stage},
    executor::original_prompt::embedding::OriginalPromptEmbedding,
    moe_weight_cache::{MoeWeightCache, RetainedOriginalMtpWeights},
    output_native::{OriginalMtpNativeHead, OriginalNativeOutput},
    session::{QwenSession, original_prompt::draft::OriginalDraftSession},
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding};
use leleka_cuda_driver::{
    Context, MtpOriginalInt8, OriginalMtpActor, OriginalMtpCapture, OriginalMtpDraftHead, OriginalMtpDrafter,
    OriginalMtpKvStartup, OriginalMtpLoadFailure, OriginalMtpLoadMeter, OriginalMtpLoadPlan, OriginalMtpPlanError,
    OriginalMtpRetainedFullWeights, OriginalMtpRetainedPrefix,
};
use std::{path::Path, rc::Rc};

/// Everything `MtpDrafter::load(rt_dir, g, ss, max_t, err, window)` receives
/// besides geometry (which comes from the binding) and the RT directory.
#[derive(Clone, Copy, Debug)]
pub(in crate::qwen_forward) struct OriginalMtpRequest {
    pub(in crate::qwen_forward) max_t: usize,
    /// Prompt chunk capacity of the scalar-prefill records.
    pub(in crate::qwen_forward) prompt_capacity: usize,
    /// `coupled_draft_env()`: a preference, resolved against the real subset
    /// width into the actual layout by the load plan.
    pub(in crate::qwen_forward) coupled: bool,
    /// `load(..., window)`; Original default 32768.
    pub(in crate::qwen_forward) window: i64,
    pub(in crate::qwen_forward) kv: OriginalMtpKvStartup,
}
impl OriginalMtpRequest {
    /// Original defaults: window 32768 and the INT8 window-ring draft state.
    pub(in crate::qwen_forward) fn ring_int8(
        max_t: usize,
        prompt_capacity: usize,
        coupled: bool,
        resident_cells: u64,
    ) -> Self {
        Self {
            max_t,
            prompt_capacity,
            coupled,
            window: leleka_cuda_driver::MTP_ORIGINAL_WINDOW as i64,
            kv: OriginalMtpKvStartup::ring_int8(resident_cells),
        }
    }
}

/// A load refusal: the fixed runtime error plus, when the driver produced one,
/// the Original `mtp: ...` text the caller may print as `strata generate: ...`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::qwen_forward) struct OriginalMtpLoadError {
    pub(in crate::qwen_forward) error: Error,
    pub(in crate::qwen_forward) message: Option<String>,
}
impl From<Error> for OriginalMtpLoadError {
    fn from(error: Error) -> Self {
        Self { error, message: None }
    }
}
impl From<OriginalMtpLoadFailure> for OriginalMtpLoadError {
    fn from(failure: OriginalMtpLoadFailure) -> Self {
        let error = match failure.cause() {
            Some(leleka_cuda_driver::Error::BudgetExceeded | leleka_cuda_driver::Error::HostAllocation) => {
                Error::InputAllocation
            }
            Some(leleka_cuda_driver::Error::ContextMismatch) => Error::IdentityMismatch,
            Some(
                leleka_cuda_driver::Error::InvalidQwenShape
                | leleka_cuda_driver::Error::InvalidSize
                | leleka_cuda_driver::Error::ShapeMismatch { .. },
            ) => Error::InvalidDimension,
            Some(leleka_cuda_driver::Error::UnsupportedQwenOperation) => Error::Unsupported(Stage::Session),
            Some(_) => Error::CudaExecution,
            None => Error::InputRead,
        };
        Self { error, message: Some(failure.message().to_owned()) }
    }
}
fn plan_error(error: OriginalMtpPlanError) -> OriginalMtpLoadError {
    let kind = match error {
        OriginalMtpPlanError::ClosedProfile(_) => Error::Unsupported(Stage::Session),
        OriginalMtpPlanError::Overflow => Error::Overflow,
        _ => Error::InvalidDimension,
    };
    OriginalMtpLoadError { error: kind, message: Some(error.message()) }
}

/// Model-affine full MTP graphs, their immutable role bank and the loaded
/// actor.  The canonical `OriginalDraftSession` receives the one ring created
/// by the same driver shared-layout allocation; it is deliberately kept outside
/// this owner so the genuine prompt/verification transaction remains its sole
/// mutator.
pub(in crate::qwen_forward) struct OriginalMtpFullOwner<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    actor: Option<OriginalMtpActor<'ctx>>,
    max_t: usize,
    failed: bool,
}

/// What the source-ordered preparation of a load hands to the later assembly steps.
struct PreparedLoad<'ctx> {
    meter: OriginalMtpLoadMeter,
    head: OriginalMtpNativeHead<'ctx>,
    plan: OriginalMtpLoadPlan,
    draft_head: Option<OriginalMtpDraftHead<'ctx>>,
    coupled_layout: bool,
}
/// The drafter, the KV ring and the shared full-forward weights an actor adopts.
type AdoptParts<'ctx> = (OriginalMtpDrafter<'ctx>, MtpOriginalInt8<'ctx>, Rc<OriginalMtpRetainedFullWeights<'ctx>>);

/// The only construction output accepted by the runtime.  The graph owner and
/// draft session are born from the identical original physical layout; callers
/// cannot join an arbitrary standalone MTP ring to the full-forward graphs.
pub(in crate::qwen_forward) struct OriginalMtpFullAssembly<'ctx> {
    pub(in crate::qwen_forward) draft: OriginalDraftSession<'ctx>,
    pub(in crate::qwen_forward) owner: OriginalMtpFullOwner<'ctx>,
}

fn capture_of(
    binding: &ModelBinding,
    context: &Context<'_>,
    request: &OriginalMtpRequest,
    vocabulary: usize,
) -> OriginalMtpCapture {
    OriginalMtpCapture {
        // `cudaGetDevice` at load, `g.n_expert`, `ss.k`, `max_cells` of the primary QSA state.
        device: context.device_ordinal(),
        n_expert: u64::from(binding.expert_count()),
        top_k: u64::from(binding.expert_used_count()),
        max_cells: u64::from(binding.input_constants().context_length()),
        max_t: request.max_t as u64,
        window: request.window,
        vocabulary: vocabulary as u64,
        kv: request.kv,
        coupled_requested: request.coupled,
    }
}

impl<'ctx> OriginalMtpFullOwner<'ctx> {
    /// `bind_bytes` for the startup reserve (generate.cpp `mtp.bind_bytes(...)`):
    /// computed from the real native head and the RT directory, before any
    /// device bank exists.
    pub(in crate::qwen_forward) fn bind_reserve(
        binding: &ModelBinding,
        context: &Context<'_>,
        output: &OriginalNativeOutput<'ctx>,
        request: &OriginalMtpRequest,
        rt_directory: &Path,
    ) -> Result<u64> {
        let head = output.mtp_head(binding)?;
        let capture = capture_of(binding, context, request, head.vocabulary());
        let row_bytes = leleka_cuda_driver::native_head_row_bytes(head.kind(), head.columns())
            .map_err(|_| Error::InvalidDimension)?;
        leleka_cuda_driver::original_mtp_bind_reserve(
            &capture,
            leleka_cuda_driver::original_mtp_draft_vocab_bytes(rt_directory),
            row_bytes as u64,
        )
        .map_err(|e| plan_error(e).error)
    }

    /// Literal `MtpDrafter::load` + `bind` from an RT directory.  The caller
    /// has already loaded the bank into `retained` (`Context::original_mtp_rt_bank`
    /// then `RetainedOriginalMtpWeights::from_rt_bank`); `rt_directory` is read
    /// again here only for the optional `draft_vocab.bin`, exactly where
    /// `bind` reads it.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn assemble_rt(
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        context: &'ctx Context<'ctx>,
        retained: &RetainedOriginalMtpWeights<'ctx>,
        embedding: &OriginalPromptEmbedding<'ctx>,
        output: &OriginalNativeOutput<'ctx>,
        request: &OriginalMtpRequest,
        rt_directory: &Path,
    ) -> std::result::Result<OriginalMtpFullAssembly<'ctx>, OriginalMtpLoadError> {
        Self::assemble_core(binding, session, context, retained, embedding, output, request, Some(rt_directory))
    }

    /// Same assembly over the digest-pinned pack held by the MoE cache (no RT
    /// directory, hence no draft-vocab subset).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn assemble(
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        context: &'ctx Context<'ctx>,
        moe: &MoeWeightCache<'ctx>,
        embedding: &OriginalPromptEmbedding<'ctx>,
        output: &OriginalNativeOutput<'ctx>,
        request: &OriginalMtpRequest,
    ) -> std::result::Result<OriginalMtpFullAssembly<'ctx>, OriginalMtpLoadError> {
        // Source keeps all MTP roles immutable for the life of cached graphs.
        let retained = moe.retain_original_mtp_weights(binding, context)?;
        Self::assemble_core(binding, session, context, &retained, embedding, output, request, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_core(
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        context: &'ctx Context<'ctx>,
        retained: &RetainedOriginalMtpWeights<'ctx>,
        embedding: &OriginalPromptEmbedding<'ctx>,
        output: &OriginalNativeOutput<'ctx>,
        request: &OriginalMtpRequest,
        rt_directory: Option<&Path>,
    ) -> std::result::Result<OriginalMtpFullAssembly<'ctx>, OriginalMtpLoadError> {
        Self::admit_core(binding, session, context, request)?;
        let prepared = Self::prepare_load(binding, context, (retained, output), (request, rt_directory))?;
        let weights = Self::retained_weights(binding, context, (retained, embedding), &prepared)?;
        // This returns exactly one main arena and mapped records shared by
        // scalar prefill and full forward, plus the matching physical KV ring.
        let shape = (request.max_t, request.prompt_capacity, prepared.coupled_layout);
        let (ring, drafter) = Self::shared_drafter(context, &weights, shape)?;
        let (actor, ring) = Self::adopt_actor(context, prepared, (drafter, ring, weights), retained)?;
        let draft = match OriginalDraftSession::from_original_ring(binding, session, context, ring) {
            Ok(value) => value,
            Err(primary) => {
                let _ = actor.close();
                return Err(primary.into());
            }
        };
        let owner =
            Self { binding: binding.identity(), context, actor: Some(actor), max_t: request.max_t, failed: false };
        Ok(OriginalMtpFullAssembly { draft, owner })
    }
    fn admit_core(
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        context: &'ctx Context<'ctx>,
        request: &OriginalMtpRequest,
    ) -> std::result::Result<(), OriginalMtpLoadError> {
        let (max_t, prompt_capacity) = (request.max_t, request.prompt_capacity);
        if binding.layer_count() != 48
            || !(1..=8).contains(&max_t)
            || !(1..=8192).contains(&prompt_capacity)
            || !std::ptr::eq(context, session.mtp_context()?)
        {
            return Err(Error::IdentityMismatch.into());
        }
        Ok(())
    }
    /// The load meter, the native head, the checked plan and the optional draft head, in source order.
    fn prepare_load(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        (retained, output): (&RetainedOriginalMtpWeights<'ctx>, &OriginalNativeOutput<'ctx>),
        (request, rt_directory): (&OriginalMtpRequest, Option<&Path>),
    ) -> std::result::Result<PreparedLoad<'ctx>, OriginalMtpLoadError> {
        // Fresh ledger window: the bank's own bytes are added by `finish`.
        let meter = OriginalMtpLoadMeter::start(context);
        let head = output.mtp_head(binding)?;
        // geometry/session/device capture -> checked plan (refuses what the
        // retained owners cannot represent instead of planning around it)
        let capture = capture_of(binding, context, request, head.vocabulary());
        let plan = OriginalMtpLoadPlan::new(capture, retained.dense_file_bytes()).map_err(plan_error)?;
        // ---- bind: optional draft head (needs the main head's weights)
        let draft_head: Option<OriginalMtpDraftHead<'ctx>> = match rt_directory {
            Some(directory) => {
                let weights = head.weights();
                context.original_mtp_draft_head(directory, &weights, head.kind(), head.columns(), head.vocabulary())?
            }
            None => None,
        };
        let subset = draft_head.as_ref().map(|h| h.count() as u64);
        let coupled_layout = plan.coupled_layout(subset).map_err(plan_error)?;
        Ok(PreparedLoad { meter, head, plan, draft_head, coupled_layout })
    }
    fn retained_weights(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        (retained, embedding): (&RetainedOriginalMtpWeights<'ctx>, &OriginalPromptEmbedding<'ctx>),
        prepared: &PreparedLoad<'ctx>,
    ) -> std::result::Result<Rc<OriginalMtpRetainedFullWeights<'ctx>>, OriginalMtpLoadError> {
        let head = &prepared.head;
        let scalar = retained.scalar_prefill_weights(binding, context, embedding)?;
        let prefix = Rc::new(OriginalMtpRetainedPrefix::from_scalar(scalar).map_err(driver_error)?);
        let draft_head = prepared.draft_head.as_ref();
        Ok(retained.full_forward_weights(binding, context, prefix, head, head.vocabulary(), draft_head)?)
    }
    fn shared_drafter(
        context: &'ctx Context<'ctx>,
        weights: &Rc<OriginalMtpRetainedFullWeights<'ctx>>,
        (max_t, prompt_capacity, coupled_layout): (usize, usize, bool),
    ) -> std::result::Result<(MtpOriginalInt8<'ctx>, OriginalMtpDrafter<'ctx>), OriginalMtpLoadError> {
        let (ring, scalar, full) = context
            .original_mtp_shared_layout_with_ring(Rc::clone(weights), max_t, prompt_capacity, coupled_layout)
            .map_err(driver_error)?;
        match OriginalMtpDrafter::new(full, scalar) {
            Ok(drafter) => Ok((ring, drafter)),
            Err(primary) => {
                let close = ring.close().map_err(driver_error);
                Err(match close {
                    Err(cleanup) => cleanup,
                    Ok(()) => driver_error(primary),
                }
                .into())
            }
        }
    }
    /// Meters the finished load and adopts drafter, ring and weights into the actor; the failure paths close what exists.
    fn adopt_actor(
        context: &'ctx Context<'ctx>,
        prepared: PreparedLoad<'ctx>,
        (drafter, ring, weights): AdoptParts<'ctx>,
        retained: &RetainedOriginalMtpWeights<'ctx>,
    ) -> std::result::Result<(OriginalMtpActor<'ctx>, MtpOriginalInt8<'ctx>), OriginalMtpLoadError> {
        let PreparedLoad { meter, plan, draft_head, .. } = prepared;
        let evidence = match meter.finish(context, draft_head.as_ref(), retained.loaded_bytes()) {
            Ok(value) => value,
            Err(primary) => {
                let _ = drafter.close();
                let _ = ring.close();
                return Err(primary.into());
            }
        };
        match OriginalMtpActor::adopt(context, plan, drafter, &ring, weights, evidence) {
            Ok(actor) => Ok((actor, ring)),
            Err(primary) => {
                let _ = ring.close();
                Err(primary.into())
            }
        }
    }

    pub(in crate::qwen_forward) fn validate(
        &self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
        max_t: usize,
    ) -> Result<()> {
        if self.failed
            || self.max_t != max_t
            || !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, context)
        {
            return Err(Error::IdentityMismatch);
        }
        self.actor.as_ref().ok_or(Error::IdentityMismatch)?.validate_context(context).map_err(driver_error)
    }

    /// The verified-session adapter loans the canonical ring from
    /// `OriginalDraftSession::with_pending_ring` and invokes this exact actor.
    /// No public mutable ring reference escapes this module.
    pub(in crate::qwen_forward) fn actor_mut(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
        max_t: usize,
    ) -> Result<&mut OriginalMtpActor<'ctx>> {
        self.validate(binding, context, max_t)?;
        self.actor.as_mut().ok_or(Error::IdentityMismatch)
    }
    /// Read-only view for `device()`, `vram_bytes()`, `first_needed()`, plans.
    pub(in crate::qwen_forward) fn actor(&self) -> Result<&OriginalMtpActor<'ctx>> {
        self.actor.as_ref().ok_or(Error::IdentityMismatch)
    }

    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        // The actor drains its stream and closes the drafter before the retained
        // weights it holds are released, the same order as the source.
        self.actor.take().map_or(Ok(()), |owner| owner.close().map_err(driver_error))
    }
}
impl Drop for OriginalMtpFullOwner<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

fn driver_error(error: leleka_cuda_driver::Error) -> Error {
    if crate::driver_errors_traced() {
        eprintln!("driver error: {error:?}");
    }
    match error {
        leleka_cuda_driver::Error::ContextMismatch => Error::IdentityMismatch,
        leleka_cuda_driver::Error::InvalidQwenShape
        | leleka_cuda_driver::Error::InvalidSize
        | leleka_cuda_driver::Error::InvalidProjectionShape => Error::InvalidDimension,
        leleka_cuda_driver::Error::BudgetExceeded | leleka_cuda_driver::Error::HostAllocation => Error::InputAllocation,
        leleka_cuda_driver::Error::UnsupportedQwenOperation => Error::Unsupported(Stage::Session),
        _ => Error::CudaExecution,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_refusals_map_to_fixed_errors_and_keep_the_original_text() {
        let cases = [
            (OriginalMtpPlanError::MaxTOutOfRange, Error::InvalidDimension, "mtp: max_t out of range"),
            (OriginalMtpPlanError::Geometry, Error::InvalidDimension, "mtp: invalid geometry"),
            (OriginalMtpPlanError::Overflow, Error::Overflow, "mtp: resource size overflow"),
            (
                OriginalMtpPlanError::RingMode,
                Error::InvalidDimension,
                "mtp: the draft K/V ring does not match the planned KV mode",
            ),
            (
                OriginalMtpPlanError::ClosedProfile("draft attention window"),
                Error::Unsupported(Stage::Session),
                "mtp: unsupported draft attention window for the retained Original owners",
            ),
        ];
        for (plan, error, text) in cases {
            let mapped = plan_error(plan);
            assert_eq!(mapped.error, error);
            assert_eq!(mapped.message.as_deref(), Some(text));
        }
        // a runtime-only error carries no driver text
        assert_eq!(
            OriginalMtpLoadError::from(Error::IdentityMismatch),
            OriginalMtpLoadError { error: Error::IdentityMismatch, message: None }
        );
    }

    #[test]
    fn default_request_is_the_original_window_over_the_int8_ring() {
        let request = OriginalMtpRequest::ring_int8(4, 512, true, 20480);
        assert_eq!((request.max_t, request.prompt_capacity, request.coupled), (4, 512, true));
        assert_eq!(request.window, 32768);
        assert_eq!(request.kv, OriginalMtpKvStartup::ring_int8(20480));
        assert!(
            request.kv.int8 && !request.kv.q4 && !request.kv.hybrid && !request.kv.ring_off && !request.kv.main_off
        );
    }
}
