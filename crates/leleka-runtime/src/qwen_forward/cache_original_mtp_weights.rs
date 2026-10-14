//! Model-lifetime immutable MTP allocations. Cached CUDA graphs own real Rc
//! allocations, so a per-call matrix borrow can never outlive its weight bank.
use super::*;
use super::super::output_native::OriginalMtpNativeHead;
struct RetainedDense<'ctx>{role:MtpRole,kind:MtpKind,rows:usize,columns:usize,buffer:Rc<DeviceBuffer<'ctx>>}
pub(in crate::qwen_forward) struct RetainedOriginalMtpWeights<'ctx>{
    binding:BindingIdentity,context:&'ctx Context<'ctx>,dense:Vec<RetainedDense<'ctx>>,
    experts:Rc<DeviceBuffer<'ctx>>,
}
impl<'ctx> MoeWeightCache<'ctx>{
    pub(in crate::qwen_forward) fn retain_original_mtp_weights(&self,binding:&ModelBinding,
        context:&Context<'ctx>)->Result<RetainedOriginalMtpWeights<'ctx>>{
        self.validate(binding,context)?;
        let pack=binding.mtp_weights().map_err(binding_error)?;
        let roles=pack.dense_roles(binding).map_err(binding_error)?;
        if roles.len()!=self.dense.len(){return Err(Error::IdentityMismatch);}
        let mut dense=Vec::new();dense.try_reserve_exact(roles.len()).map_err(|_|Error::InputAllocation)?;
        for role in roles{
            let(kind,rows,columns,_)=self.mtp_matrix(binding,context,role)?;
            let entry=self.dense.iter().find(|entry|entry.role==role).ok_or(Error::IdentityMismatch)?;
            if self.dense.iter().filter(|entry|entry.role==role).count()!=1{return Err(Error::IdentityMismatch);}
            dense.push(RetainedDense{role,kind,rows,columns,buffer:Rc::clone(&entry.buffer)});
        }
        let experts=Rc::clone(self.bank.as_ref().ok_or(Error::IdentityMismatch)?);
        if experts.len()!=707_788_800{return Err(Error::InvalidDimension);}
        Ok(RetainedOriginalMtpWeights{binding:binding.identity(),context:self.context,dense,experts})
    }
}
impl<'ctx> RetainedOriginalMtpWeights<'ctx>{
    fn validate(&self,binding:&ModelBinding,context:&Context<'ctx>)->Result<()> {
        if self.context.is_poisoned(){return Err(Error::CudaExecution);}
        if !self.binding.matches(&binding.identity())||!std::ptr::eq(context,self.context){return Err(Error::IdentityMismatch);}
        binding.mtp_weights().map_err(binding_error)?.validate_sources(binding).map_err(binding_error)
    }
    pub(in crate::qwen_forward) fn matrix(&self,binding:&ModelBinding,context:&Context<'ctx>,role:MtpRole)
        ->Result<(MtpKind,usize,usize,Rc<DeviceBuffer<'ctx>>)>{
        self.validate(binding,context)?;
        let entry=self.dense.iter().find(|entry|entry.role==role).ok_or(Error::IdentityMismatch)?;
        if binding.mtp_weights().map_err(binding_error)?.dense_shape(binding,role).map_err(binding_error)?
            !=(entry.kind,entry.rows,entry.columns){return Err(Error::IdentityMismatch);}
        Ok((entry.kind,entry.rows,entry.columns,Rc::clone(&entry.buffer)))
    }
    pub(in crate::qwen_forward) fn expert_bank(&self,binding:&ModelBinding,context:&Context<'ctx>)
        ->Result<Rc<DeviceBuffer<'ctx>>>{self.validate(binding,context)?;Ok(Rc::clone(&self.experts))}
    /// The scalar prefill graphs retain these exact model allocations, including
    /// the genuine whole embedding table. Shape metadata cannot replace an Rc
    /// owner or permit a different allocation to be substituted during capture.
    pub(in crate::qwen_forward) fn scalar_prefill_weights(&self,binding:&ModelBinding,
        context:&Context<'ctx>,
        embedding:&super::super::executor::original_prompt::embedding::OriginalPromptEmbedding<'ctx>)
        ->Result<Rc<leleka_cuda_driver::OriginalMtpRetainedScalarWeights<'ctx>>>{
        self.validate(binding,context)?;
        let acquire=|role,expected|->Result<Rc<DeviceBuffer<'ctx>>>{
            let(kind,rows,columns,owner)=self.matrix(binding,context,role)?;
            if (kind,rows,columns)!=expected{return Err(Error::InvalidDimension);}
            Ok(owner)
        };
        let roles=[
            acquire(MtpRole::EmbeddingNorm,(MtpKind::F32,1,2560))?,
            acquire(MtpRole::FcEmbedding,(MtpKind::Q8_0,2560,2560))?,
            acquire(MtpRole::HiddenNorm,(MtpKind::F32,1,10240))?,
            acquire(MtpRole::FcHidden,(MtpKind::Q8_0,2560,2560))?,
            acquire(MtpRole::AttentionNorm,(MtpKind::F32,1,10240))?,
            acquire(MtpRole::AttentionDown,(MtpKind::Bf16,320,10240))?,
            acquire(MtpRole::AttentionUp,(MtpKind::Bf16,10240,320))?,
            acquire(MtpRole::KeyProjection,(MtpKind::Q8_0,512,2560))?,
            acquire(MtpRole::ValueProjection,(MtpKind::Q8_0,512,2560))?,
            acquire(MtpRole::KeyNorm,(MtpKind::F32,1,256))?,
            acquire(MtpRole::AttentionInject,(MtpKind::Bf16,4,10240))?,
        ];
        let(table,_,_,_)=embedding.retain(binding,context)?;
        let descriptor=embedding.borrow(binding,context)?;
        let bank=leleka_cuda_driver::OriginalMtpRetainedScalarWeights::retain(self.context,roles,table,&descriptor)
            .map_err(driver_error)?;
        self.validate(binding,context)?;
        Ok(Rc::new(bank))
    }
    /// Exact full MTP forward role order. The caller lends the model-affine
    /// native-head allocation from `OriginalNativeOutput::mtp_head`; this
    /// cache never fabricates a replacement head buffer or dispatch profile.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn full_forward_weights(
        &self,binding:&ModelBinding,context:&'ctx Context<'ctx>,
        prefix:Rc<leleka_cuda_driver::OriginalMtpRetainedPrefix<'ctx>>,
        head:&OriginalMtpNativeHead<'ctx>,id_vocab:usize,
        subset:Option<(Rc<DeviceBuffer<'ctx>>,Rc<DeviceBuffer<'ctx>>)>,
    )->Result<Rc<leleka_cuda_driver::OriginalMtpRetainedFullWeights<'ctx>>>{
        self.validate(binding,context)?;
        if head.columns()!=2560{return Err(Error::InvalidDimension);}
        let acquire=|role,expected|->Result<Rc<DeviceBuffer<'ctx>>>{
            let(kind,rows,columns,owner)=self.matrix(binding,context,role)?;
            if (kind,rows,columns)!=expected{return Err(Error::InvalidDimension);}
            Ok(owner)
        };
        let roles=[
            acquire(MtpRole::QueryProjection,(MtpKind::Q8_0,12288,2560))?,
            acquire(MtpRole::QueryNorm,(MtpKind::F32,1,256))?,
            acquire(MtpRole::AttentionOutput,(MtpKind::Q8_0,2560,6144))?,
            acquire(MtpRole::AttentionNorm,(MtpKind::F32,1,10240))?,
            acquire(MtpRole::AttentionDown,(MtpKind::Bf16,320,10240))?,
            acquire(MtpRole::AttentionUp,(MtpKind::Bf16,10240,320))?,
            acquire(MtpRole::AttentionInject,(MtpKind::Bf16,4,10240))?,
            acquire(MtpRole::Router,(MtpKind::Bf16,512,2560))?,
            acquire(MtpRole::SharedDown,(MtpKind::Q8_0,2560,640))?,
            acquire(MtpRole::SharedGate,(MtpKind::Q8_0,640,2560))?,
            acquire(MtpRole::SharedUp,(MtpKind::Q8_0,640,2560))?,
            acquire(MtpRole::SharedScalar,(MtpKind::Bf16,1,2560))?,
            acquire(MtpRole::FfnNorm,(MtpKind::F32,1,10240))?,
            acquire(MtpRole::FfnDown,(MtpKind::Bf16,320,10240))?,
            acquire(MtpRole::FfnUp,(MtpKind::Bf16,10240,320))?,
        ];
        let experts=self.expert_bank(binding,context)?;
        let weights=leleka_cuda_driver::OriginalMtpRetainedFullWeights::retain(
            context,prefix,roles,experts,head.weights(),head.kind(),head.vocabulary(),id_vocab,subset,head.dispatch(),
        ).map_err(driver_error)?;
        self.validate(binding,context)?;
        Ok(Rc::new(weights))
    }
    pub(in crate::qwen_forward) fn metadata_bytes(&self)->Result<usize>{
        self.dense.capacity().checked_mul(std::mem::size_of::<RetainedDense<'ctx>>())
            .and_then(|n|n.checked_add(std::mem::size_of::<Self>())).ok_or(Error::Overflow)
    }
}
