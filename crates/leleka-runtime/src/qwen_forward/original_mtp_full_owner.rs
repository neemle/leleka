//! Whole `MtpDrafter::init` ownership port for the selected Original path.
//! The constructor follows the source acquisition order: immutable MTP roles,
//! native output head, one shared scalar/full physical layout, then the sole
//! draft-session ring.  It performs no launch and does not manufacture a
//! verifier receipt; the serving adapter supplies those at a later boundary.

use super::{contract::{Error,Result,Stage},executor::original_prompt::embedding::OriginalPromptEmbedding,
    moe_weight_cache::{MoeWeightCache,RetainedOriginalMtpWeights},output_native::OriginalNativeOutput,
    session::{QwenSession,original_prompt::draft::OriginalDraftSession}};
use crate::model_binding::qwen4exp_input::{BindingIdentity,ModelBinding};
use leleka_cuda_driver::{Context,DeviceBuffer,OriginalMtpDrafter,OriginalMtpRetainedFullWeights,
    OriginalMtpRetainedPrefix};
use std::rc::Rc;

/// Model-affine full MTP graphs and their immutable role bank.  The canonical
/// `OriginalDraftSession` receives the one ring created by the same driver
/// shared-layout allocation; it is deliberately kept outside this owner so
/// the genuine prompt/verification transaction remains its sole mutator.
pub(in crate::qwen_forward) struct OriginalMtpFullOwner<'ctx>{
    binding:BindingIdentity,context:&'ctx Context<'ctx>,weights:Rc<OriginalMtpRetainedFullWeights<'ctx>>,
    drafter:Option<OriginalMtpDrafter<'ctx>>,max_t:usize,coupled:bool,failed:bool,
}

/// The only construction output accepted by the runtime.  The graph owner and
/// draft session are born from the identical original physical layout; callers
/// cannot join an arbitrary standalone MTP ring to the full-forward graphs.
pub(in crate::qwen_forward) struct OriginalMtpFullAssembly<'ctx>{
    pub(in crate::qwen_forward) draft:OriginalDraftSession<'ctx>,
    pub(in crate::qwen_forward) owner:OriginalMtpFullOwner<'ctx>,
}

impl<'ctx> OriginalMtpFullOwner<'ctx>{
    /// Builds source-selected KAR/PLE MTP resources. `id_vocab` and an optional
    /// subset pair are the real model mapping inputs; `retain` rejects a fake
    /// head, incompatible vocabulary mapping, or any overlapping device range.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn assemble(binding:&ModelBinding,session:&QwenSession<'ctx>,
        context:&'ctx Context<'ctx>,moe:&MoeWeightCache<'ctx>,embedding:&OriginalPromptEmbedding<'ctx>,
        output:&OriginalNativeOutput<'ctx>,max_t:usize,prompt_capacity:usize,coupled:bool,
        id_vocab:usize,subset:Option<(Rc<DeviceBuffer<'ctx>>,Rc<DeviceBuffer<'ctx>>)>)
        ->Result<OriginalMtpFullAssembly<'ctx>>{
        if binding.layer_count()!=48||!(1..=8).contains(&max_t)||!(1..=8192).contains(&prompt_capacity)
            ||!std::ptr::eq(context,session.mtp_context()?) {return Err(Error::IdentityMismatch);}
        // Source keeps all MTP roles immutable for the life of cached graphs.
        let retained:RetainedOriginalMtpWeights<'ctx>=moe.retain_original_mtp_weights(binding,context)?;
        let scalar=retained.scalar_prefill_weights(binding,context,embedding)?;
        let prefix=Rc::new(OriginalMtpRetainedPrefix::from_scalar(scalar).map_err(driver_error)?);
        let head=output.mtp_head(binding)?;
        let weights=retained.full_forward_weights(binding,context,prefix,&head,id_vocab,subset)?;
        // This returns exactly one main arena and mapped records shared by
        // scalar prefill and full forward, plus the matching physical KV ring.
        let (ring,scalar,full)=context.original_mtp_shared_layout_with_ring(
            Rc::clone(&weights),max_t,prompt_capacity,coupled).map_err(driver_error)?;
        let drafter=match OriginalMtpDrafter::new(full,scalar){
            Ok(value)=>value,
            Err(primary)=>{let close=ring.close().map_err(driver_error);return match close {Err(cleanup)=>Err(cleanup),Ok(())=>Err(driver_error(primary))};}
        };
        let draft=match OriginalDraftSession::from_original_ring(binding,session,context,ring){
            Ok(value)=>value,
            Err(primary)=>{let close=drafter.close().map_err(driver_error);return match close {Err(cleanup)=>Err(cleanup),Ok(())=>Err(primary)};}
        };
        Ok(OriginalMtpFullAssembly{draft,owner:Self{binding:binding.identity(),context,weights,
            drafter:Some(drafter),max_t,coupled,failed:false}})
    }

    pub(in crate::qwen_forward) fn validate(&self,binding:&ModelBinding,context:&Context<'ctx>,
        coupled:bool,max_t:usize)->Result<()> {
        if self.failed||self.coupled!=coupled||self.max_t!=max_t
            ||!self.binding.matches(&binding.identity())||!std::ptr::eq(self.context,context){return Err(Error::IdentityMismatch);}
        self.weights.validate_context(context).map_err(driver_error)?;
        self.drafter.as_ref().ok_or(Error::IdentityMismatch)?.validate_context(context).map_err(driver_error)
    }

    /// The verified-session adapter loans the canonical ring from
    /// `OriginalDraftSession::with_pending_ring` and invokes this exact owner.
    /// No public mutable ring reference escapes this module.
    pub(in crate::qwen_forward) fn drafter_mut(&mut self,binding:&ModelBinding,
        context:&Context<'ctx>,coupled:bool,max_t:usize)->Result<&mut OriginalMtpDrafter<'ctx>>{
        self.validate(binding,context,coupled,max_t)?;
        self.drafter.as_mut().ok_or(Error::IdentityMismatch)
    }

    pub(in crate::qwen_forward) fn close(mut self)->Result<()> {self.close_inner()}
    fn close_inner(&mut self)->Result<()> {
        self.failed=true;
        // `weights` is an Rc bank. Dropping it after the drafter has closed
        // releases the final immutable loan in the same order as the source.
        self.drafter.take().map_or(Ok(()),|owner|owner.close().map_err(driver_error))
    }
}
impl Drop for OriginalMtpFullOwner<'_>{fn drop(&mut self){let _=self.close_inner();}}

fn driver_error(error:leleka_cuda_driver::Error)->Error{
    match error{
        leleka_cuda_driver::Error::ContextMismatch=>Error::IdentityMismatch,
        leleka_cuda_driver::Error::InvalidQwenShape|leleka_cuda_driver::Error::InvalidSize
            |leleka_cuda_driver::Error::InvalidProjectionShape=>Error::InvalidDimension,
        leleka_cuda_driver::Error::BudgetExceeded|leleka_cuda_driver::Error::HostAllocation=>Error::InputAllocation,
        leleka_cuda_driver::Error::UnsupportedQwenOperation=>Error::Unsupported(Stage::Session),
        _=>Error::CudaExecution,
    }
}
