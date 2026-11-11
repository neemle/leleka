//! Model-affine literal NativeHead bank. Actual row/epoch/accepted-prefix authority
//! stays with the existing actor transaction; this module never mints it.
use super::contract::{Error, Result, Stage};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding, NativeOutputRole};
use leleka_cuda_driver::{
    Context, DeviceBuffer, NativeHeadDispatch, NativeHeadPayload, NativeHeadSampling, NativeHeadSelection,
    OriginalGpuGraph, OriginalGpuStream, OriginalNativeEmbed, OriginalNativeHead, OriginalNativeHeadGraphResources,
    OriginalNativeHeadRows,
};
use std::rc::Rc;
#[path = "output_native_history.rs"]
mod history;
pub(in crate::qwen_forward) use history::{HeadSamplerChoice, OriginalNativePenaltyHistory, SamplingWindow};
/// The exact `NativeHead::weights()` allocation borrowed by the original MTP
/// drafter. This carries no host copy, row staging buffer, or replacement
/// dispatch setting; `OriginalNativeOutput` remains the model-affine source.
pub(in crate::qwen_forward) struct OriginalMtpNativeHead<'ctx> {
    weights: Rc<DeviceBuffer<'ctx>>,
    kind: u32,
    columns: usize,
    vocabulary: usize,
    dispatch: NativeHeadDispatch,
}
impl<'ctx> OriginalMtpNativeHead<'ctx> {
    pub(in crate::qwen_forward) fn weights(&self) -> Rc<DeviceBuffer<'ctx>> {
        Rc::clone(&self.weights)
    }
    pub(in crate::qwen_forward) fn kind(&self) -> u32 {
        self.kind
    }
    pub(in crate::qwen_forward) fn columns(&self) -> usize {
        self.columns
    }
    pub(in crate::qwen_forward) fn vocabulary(&self) -> usize {
        self.vocabulary
    }
    pub(in crate::qwen_forward) fn dispatch(&self) -> NativeHeadDispatch {
        self.dispatch
    }
    /// This head as the main head the draft head is gathered from, over its own `weights` allocation.
    pub(in crate::qwen_forward) fn main_head<'a>(
        &self,
        weights: &'a DeviceBuffer<'ctx>,
    ) -> leleka_cuda_driver::OriginalMainHead<'a, 'ctx> {
        let (kind, columns, vocabulary) = (self.kind, self.columns, self.vocabulary);
        leleka_cuda_driver::OriginalMainHead { weights, kind, columns, vocabulary }
    }
}
/// The native-head graph and the GPU stream it is launched on; they are always used together.
pub(in crate::qwen_forward) struct NativeHeadLaunch<'a, 'ctx, R: OriginalNativeHeadGraphResources<'ctx>> {
    pub(in crate::qwen_forward) graph: &'a mut OriginalGpuGraph<'ctx, R>,
    pub(in crate::qwen_forward) stream: &'a mut OriginalGpuStream<'ctx>,
}
pub(in crate::qwen_forward) struct OriginalNativeOutput<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    head: Option<OriginalNativeHead<'ctx>>,
    embed: Option<OriginalNativeEmbed<'ctx>>,
}
fn driver(e: leleka_cuda_driver::Error) -> Error {
    use leleka_cuda_driver::Error as D;
    match e {
        D::UnsupportedQwenOperation => Error::Unsupported(Stage::Output),
        D::HostAllocation | D::BudgetExceeded => Error::InputAllocation,
        D::InvalidQwenShape
        | D::InvalidQ6KProjectionShape
        | D::InvalidQ8Activation
        | D::InvalidSize
        | D::ShapeMismatch { .. } => Error::InvalidDimension,
        D::ContextMismatch | D::UnexpectedContext => Error::IdentityMismatch,
        _ => Error::CudaExecution,
    }
}
impl<'ctx> OriginalNativeOutput<'ctx> {
    pub(in crate::qwen_forward) fn load(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        dispatch: NativeHeadDispatch,
        with_embedding: bool,
    ) -> Result<Self> {
        let head = Self::load_head(binding, context, dispatch)?;
        let mut owner = Self { binding: binding.identity(), context, head: Some(head), embed: None };
        if with_embedding {
            match Self::load_embedding(binding, context) {
                Ok(embed) => owner.embed = Some(embed),
                Err(primary) => {
                    let _ = owner.close();
                    return Err(primary);
                }
            }
        }
        Ok(owner)
    }
    fn load_head(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        dispatch: NativeHeadDispatch,
    ) -> Result<OriginalNativeHead<'ctx>> {
        // A refusal here is reported with its cause on stderr: the class alone (InvalidDimension) hides which of the
        // binding, the weight block or the driver refused.
        let weights = binding.native_output_block(NativeOutputRole::Head).map_err(|e| {
            eprintln!("OriginalNativeOutput::load: head block refused: {e:?}");
            Error::InvalidDimension
        })?;
        if !weights.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        let head = NativeHeadPayload {
            kind: weights.kind(),
            columns: weights.columns(),
            vocabulary: weights.vocabulary(),
            bytes: weights.bytes(),
        };
        context.original_native_head(head, dispatch).map_err(|e| {
            eprintln!("OriginalNativeOutput::load: native head refused: {e:?}");
            driver(e)
        })
    }
    fn load_embedding(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<OriginalNativeEmbed<'ctx>> {
        let embedding = binding.native_output_block(NativeOutputRole::Embedding).map_err(|e| {
            eprintln!("OriginalNativeOutput::load: embedding block refused: {e:?}");
            Error::InvalidDimension
        })?;
        if !embedding.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        context
            .original_native_embed(embedding.kind(), embedding.columns(), embedding.vocabulary(), embedding.bytes())
            .map_err(|e| {
                eprintln!("OriginalNativeOutput::load: native embedding refused: {e:?}");
                driver(e)
            })
    }
    fn validate(&self, binding: &ModelBinding, context: &Context<'_>) -> Result<()> {
        if !self.binding.matches(&binding.identity()) || !std::ptr::eq(context, self.context) {
            return Err(Error::IdentityMismatch);
        }
        self.head.as_ref().ok_or(Error::IdentityMismatch)?.validate_context(context).map_err(driver)
    }
    /// Literal MtpDrafter::bind dependency: lend the native output matrix itself.
    /// The direct port cannot call this against another model identity or context.
    pub(in crate::qwen_forward) fn mtp_head(&self, binding: &ModelBinding) -> Result<OriginalMtpNativeHead<'ctx>> {
        self.validate(binding, self.context)?;
        let head = self.head.as_ref().ok_or(Error::IdentityMismatch)?;
        Ok(OriginalMtpNativeHead {
            weights: head.retain_weights().map_err(driver)?,
            kind: head.kind(),
            columns: head.columns(),
            vocabulary: head.vocabulary(),
            dispatch: head.dispatch(),
        })
    }
    pub(in crate::qwen_forward) fn rows(
        &self,
        binding: &ModelBinding,
        t: usize,
    ) -> Result<OriginalNativeHeadRows<'ctx>> {
        self.validate(binding, self.context)?;
        self.head.as_ref().ok_or(Error::IdentityMismatch)?.rows(t).map_err(driver)
    }
    pub(in crate::qwen_forward) fn embedding(&self, binding: &ModelBinding) -> Result<&OriginalNativeEmbed<'ctx>> {
        self.validate(binding, self.context)?;
        self.embed.as_ref().ok_or(Error::IdentityMismatch)
    }
    /// The graph is made with the REAL head row resource by the actor. `authenticate`
    /// validates genuine current target rows before any wait/resample and after ALL
    /// actual sampled IDs are complete. It is not a host-float readiness constructor.
    pub(in crate::qwen_forward) fn finish_verification<R: OriginalNativeHeadGraphResources<'ctx>>(
        &self,
        binding: &ModelBinding,
        launch: NativeHeadLaunch<'_, 'ctx, R>,
        sampling: NativeHeadSampling<'_, 'ctx>,
        mut authenticate: impl FnMut() -> Result<()>,
    ) -> Result<NativeHeadSelection> {
        let NativeHeadLaunch { graph, stream } = launch;
        self.validate(binding, self.context)?;
        authenticate()?;
        graph.validate_native_head(self.head.as_ref().ok_or(Error::IdentityMismatch)?).map_err(driver)?;
        let selected = graph.native_head_after_launch(stream, sampling).map_err(driver)?;
        self.validate(binding, self.context)?;
        authenticate()?;
        self.check_selected(&selected, sampling.position)?;
        Ok(selected)
    }
    fn check_selected(&self, selected: &NativeHeadSelection, position: u64) -> Result<()> {
        if selected.position() != position
            || selected.vocabulary() != self.head.as_ref().ok_or(Error::IdentityMismatch)?.vocabulary()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        let embed = self.embed.take().map_or(Ok(()), |e| e.close().map_err(driver));
        let head = self.head.take().map_or(Ok(()), |h| h.close().map_err(driver));
        match (embed, head) {
            (Err(primary), _) => Err(primary),
            (Ok(()), other) => other,
        }
    }
}
