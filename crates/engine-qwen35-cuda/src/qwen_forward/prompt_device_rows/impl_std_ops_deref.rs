//! Moved out of the parent module by STRA-338: impl std_ops_Deref, impl PromptDeviceSource, impl PromptDeviceFinal, impl Sources, impl PromptDeviceRows.

#[allow(unused_imports)]
use super::*;

impl std::ops::Deref for SourceInput<'_>{type Target=InputReady;fn deref(&self)->&InputReady{match self{Self::Borrowed(input)=>input,Self::Owned(input)=>input.as_ref()}}}
impl<'source,'ctx> PromptDeviceSource<'source,'ctx>{
    pub(in super::super) fn from_current(binding:&ModelBinding,context:&'ctx Context<'ctx>,input:&'source InputReady,txn:&QwenStepTxn<'_, '_>)->Result<Self>{
        txn.validate_binding(&binding.identity())?;
        txn.validate_binding(input.binding_identity())?;
        txn.validate_input(input.token(),input.position())?;
        if !std::ptr::eq(context,txn.cuda_context()?)||!std::ptr::eq(txn.input()?.as_ref(),input){return Err(Error::IdentityMismatch)}
        if input.streams().values().len()!=10240||input.ple_embedding().len()!=2560{return Err(Error::InvalidDimension)}
        if input.streams().values().iter().chain(input.ple_embedding()).any(|x|!x.is_finite()){return Err(Error::NonFinite)}
        Ok(Self{binding:binding.identity(),context,input:SourceInput::Borrowed(input),original:None})
    }
    pub(in crate::qwen_forward) fn from_original(binding:&ModelBinding,context:&'ctx Context<'ctx>,
        txn:&OriginalPromptTxn<'_, '_>,index:usize)->Result<PromptDeviceSource<'static,'ctx>>{
        let input=txn.input(index)?;let key=txn.source_key(index,&input,context)?;
        // A deferred input (the batched KAR prompt path) keeps its values on the device; the driver checks them there.
        if !input.is_deferred(){
            if input.streams().values().len()!=10240||input.ple_embedding().len()!=2560{return Err(Error::InvalidDimension)}
            if input.streams().values().iter().chain(input.ple_embedding()).any(|x|!x.is_finite()){return Err(Error::NonFinite)}
        }
        key.validate_initial(&binding.identity(),&input)?;
        Ok(PromptDeviceSource{binding:binding.identity(),context,input:SourceInput::Owned(input),original:Some(key)})
    }
}
impl PromptDeviceFinal{
    pub(in crate::qwen_forward) fn validate(&self,phase:&OriginalPromptPhase,binding:&BindingIdentity)->Result<()>{
        if !self.binding.matches(binding)||!self.phase.same(phase){return Err(Error::IdentityMismatch)}
        if let FinalProduct::Host(streams)=&self.product{
            if streams.len()!=10240{return Err(Error::IdentityMismatch)}
            if streams.iter().any(|value|!value.is_finite()){return Err(Error::NonFinite)}
        }Ok(())
    }
    pub(in crate::qwen_forward) fn token(&self)->TokenId{self.token}
    pub(in crate::qwen_forward) fn position(&self)->Position{self.position}
    pub(in crate::qwen_forward) fn streams(&self)->Result<&[f32]>{
        match &self.product{FinalProduct::Host(streams)=>Ok(streams),FinalProduct::DeviceConditioning{..}=>Err(Error::IdentityMismatch)}
    }
    pub(in crate::qwen_forward) fn validate_conditioning(&self,next:TokenId)->Result<()>{
        match &self.product{FinalProduct::DeviceConditioning{known_next}if *known_next==next=>Ok(()),_=>Err(Error::IdentityMismatch)}
    }
}
impl Sources<'_, '_>{
    pub(super) fn original_phase(&self)->Result<Option<Rc<OriginalPromptPhase>>>{
        let first=self.rows.first().ok_or(Error::IdentityMismatch)?.original.as_ref().map(OriginalPromptRowKey::phase);
        for row in &self.rows{match(&first,&row.original){(Some(first),Some(row))if first.same(&row.phase())=>{},(None,None)=>{},_=>return Err(Error::IdentityMismatch)}}
        Ok(first)
    }
    /// Every row's chronological key against the current phase. The whole-set checks (binding, Context, dense
    /// cache, consecutive positions) do not depend on the row, so they run once for the set, not once per row:
    /// the per-row form was quadratic in the chunk and re-checked the dense sources for every row.
    pub(super) fn original_all(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'_>,read:bool)->Result<()>{
        if self.validated!=0{return Err(Error::IdentityMismatch)}
        if self.rows.is_empty(){return Ok(())}
        self.validate(binding,cache)?;
        for index in 0..self.rows.len(){self.original_row(index,read)?;self.validated+=1;}
        Ok(())
    }
    pub(super) fn original_row(&self,index:usize,read:bool)->Result<TokenLayer>{
        let row=self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        let key=row.original.as_ref().ok_or(Error::IdentityMismatch)?;
        if key.ordinal()!=index{return Err(Error::IdentityMismatch)}
        key.validate(&self.binding,&row.input,self.role,read)
    }
    pub(super) fn validate(&self,binding:&ModelBinding,cache:&DenseWeightCache<'_>)->Result<()>{
        if !self.binding.matches(&binding.identity())||!std::ptr::eq(self.context,cache.retained_context(binding,self.context)?){return Err(Error::IdentityMismatch)}
        cache.validate(binding)?;
        for(row,s)in self.rows.iter().enumerate(){
            if !s.binding.matches(&self.binding)||!std::ptr::eq(s.context,self.context)
                || s.input.position().get()!=self.rows[0].input.position().get().checked_add(row as u64).ok_or(Error::Overflow)?{return Err(Error::IdentityMismatch)}
        }Ok(())
    }
    pub(super) fn current(&self,binding:&ModelBinding,cache:&DenseWeightCache<'_>,txn:&QwenStepTxn<'_, '_>,index:usize,role:GrRole)->Result<TokenLayer>{
        self.validate(binding,cache)?;
        if self.role!=role||!std::ptr::eq(self.context,txn.cuda_context()?){return Err(Error::IdentityMismatch)}
        txn.validate_binding(&self.binding)?;let s=self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        txn.validate_input(s.input.token(),s.input.position())?;
        let layer=match role{GrRole::Attention(l)|GrRole::Ffn(l)=>l,GrRole::Final=>return Err(Error::IdentityMismatch)};
        let layer=LayerId::new(u64::from(layer),Dimension::new(u64::from(binding.layer_count()))?)?;
        let identity=TokenLayer::new(s.input.token(),s.input.position(),layer);
        identity.validate(txn.token(),txn.position(),layer)?;Ok(identity)
    }
}
impl<'source,'arena,'loan,'ctx> PromptDeviceRows<'source,'arena,'loan,'ctx>{
    /// Original Prefill consumes only the known-next conditioning prefix.
    /// Keep the genuine all-row residual on device for the shifted MTP input;
    /// the final seed is handled by Verifier, not by this prefill producer.
    pub(in crate::qwen_forward) fn preview_conditioning(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,
        txn:&OriginalPromptTxn<'_, '_>)->Result<PromptDeviceFinal>{
        self.sources.validate(binding,cache)?;txn.validate_phase(GrRole::Final,false)?;
        if self.sources.role!=GrRole::Final||self.sources.rows.len()!=txn.len(){return Err(Error::IdentityMismatch)}
        let phase=self.sources.original_phase()?.ok_or(Error::IdentityMismatch)?;
        if !phase.same(&txn.phase()){return Err(Error::IdentityMismatch)}
        let last=self.sources.rows.last().ok_or(Error::IdentityMismatch)?;
        if last.input.position().get().checked_add(1)!=Some(txn.end_position()){return Err(Error::IdentityMismatch)}
        let known_next=txn.known_prompt_next()?.ok_or(Error::IdentityMismatch)?;
        let lease_identity=self.device.lease_identity();
        self.device.resolve_guards().map_err(micro_driver_error)?;
        phase.seal_final()?;
        Ok(PromptDeviceFinal{binding:binding.identity(),phase,token:last.input.token(),position:last.input.position(),
            product:FinalProduct::DeviceConditioning{known_next},lease_identity})
    }
    /// Read the real head row while retaining all physical R rows for MTP.
    /// The resulting final product is tied to this actual arena lease.
    pub(in crate::qwen_forward) fn preview_final(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,
        txn:&OriginalPromptTxn<'_, '_>)->Result<PromptDeviceFinal>{
        self.sources.validate(binding,cache)?;txn.validate_phase(GrRole::Final,false)?;
        if self.sources.role!=GrRole::Final||self.sources.rows.len()!=txn.len(){return Err(Error::IdentityMismatch)}
        let phase=self.sources.original_phase()?.ok_or(Error::IdentityMismatch)?;
        if !phase.same(&txn.phase()){return Err(Error::IdentityMismatch)}
        let last=self.sources.rows.last().ok_or(Error::IdentityMismatch)?;
        if last.input.position().get().checked_add(1)!=Some(txn.end_position()){return Err(Error::IdentityMismatch)}
        let lease_identity=self.device.lease_identity();
        let streams=self.device.read_prompt_row(txn.len()-1).map_err(micro_driver_error)?;
        self.sources.validate(binding,cache)?;
        if !lease_identity.same_lease(&self.device.lease_identity()){return Err(Error::IdentityMismatch)}
        phase.seal_final()?;
        Ok(PromptDeviceFinal{binding:binding.identity(),phase,token:last.input.token(),position:last.input.position(),product:FinalProduct::Host(streams),lease_identity})
    }
    /// Only the actual final-phase owner can lend the retained all-row R to
    /// the genuine MTP producer. No host reconstruction substitutes for it.
    pub(in crate::qwen_forward) fn with_final_residual<R>(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,
        txn:&OriginalPromptTxn<'_, '_>,completed:&PromptDeviceFinal,
        execute:impl FnOnce(&mut OriginalDeviceResidual<'arena,'loan,'ctx>)->Result<R>)->Result<R>{
        self.validate_preview(binding,cache,txn,completed)?;
        let value=execute(&mut self.device)?;
        self.validate_preview(binding,cache,txn,completed)?;Ok(value)
    }
    pub(super) fn validate_preview(&self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,txn:&OriginalPromptTxn<'_, '_>,
        completed:&PromptDeviceFinal)->Result<()>{
        self.sources.validate(binding,cache)?;txn.validate_final(completed)?;
        if self.sources.role!=GrRole::Final||self.sources.rows.len()!=txn.len()
            ||!completed.lease_identity.same_lease(&self.device.lease_identity())
            ||self.sources.original_phase()?.is_none_or(|phase|!phase.same(&txn.phase())){return Err(Error::IdentityMismatch)}
        Ok(())
    }
    pub(in crate::qwen_forward) fn finish_after_preview(self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,
        txn:&OriginalPromptTxn<'_, '_>,completed:&PromptDeviceFinal)->Result<()>{
        self.validate_preview(binding,cache,txn,completed)?;
        self.device.finish_after_preview().map_err(micro_driver_error)?;
        txn.validate_final(completed)
    }
    pub(in crate::qwen_forward) fn finish_after_preview_rows(self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,
        txn:&OriginalPromptTxn<'_, '_>,completed:&PromptDeviceFinal)->Result<OriginalPromptRows<'arena,'loan,'ctx>>{
        self.validate_preview(binding,cache,txn,completed)?;
        let rows=self.device.into_rows_after_preview().map_err(micro_driver_error)?;
        txn.validate_final(completed)?;
        Ok(rows)
    }
    pub(in crate::qwen_forward) fn finish(self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,
        txn:&OriginalPromptTxn<'_, '_>)->Result<PromptDeviceFinal>{
        self.sources.validate(binding,cache)?;txn.validate_phase(GrRole::Final,false)?;
        if self.sources.role!=GrRole::Final||self.sources.rows.len()!=txn.len(){return Err(Error::IdentityMismatch)}
        let phase=self.sources.original_phase()?.ok_or(Error::IdentityMismatch)?;
        if !phase.same(&txn.phase()){return Err(Error::IdentityMismatch)}
        let last=self.sources.rows.last().ok_or(Error::IdentityMismatch)?;
        if last.input.position().get().checked_add(1)!=Some(txn.end_position()){return Err(Error::IdentityMismatch)}
        let lease_identity=self.device.lease_identity();
        let streams=self.device.finish_prompt_row(txn.len()-1).map_err(micro_driver_error)?;
        self.sources.validate(binding,cache)?;phase.seal_final()?;
        Ok(PromptDeviceFinal{binding:binding.identity(),phase,token:last.input.token(),position:last.input.position(),product:FinalProduct::Host(streams),lease_identity})
    }
    pub(in crate::qwen_forward) fn initialize(binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,context:&Context<'_>,producer:&mut OriginalPromptDevice<'ctx>,lease:OriginalPromptRows<'arena,'loan,'ctx>,rows:Vec<PromptDeviceSource<'source,'ctx>>,
        stage:Option<leleka_cuda_driver::PromptInputStage<'_,'ctx>>)->Result<Self>{
        let context=cache.retained_context(binding,context)?;
        if rows.is_empty()||rows.len()!=lease.rows(){return Err(Error::InvalidDimension)}
        let sources=Sources{binding:binding.identity(),context,rows,role:GrRole::Attention(0),validated:0};sources.validate(binding,cache)?;
        // Only initial real source staging: Original also uploads initial R
        // and PLE embeddings. Later layer phases retain this same device R.
        // The driver stages every row's streams and PLE embedding in place (one pass, same bytes and refusals).
        let deferred=sources.rows.iter().filter(|s|s.input.is_deferred()).count();
        if deferred!=0&&(deferred!=sources.rows.len()||stage.is_none())||deferred==0&&stage.is_some(){return Err(Error::IdentityMismatch)}
        let result=if let Some(stage)=stage{
            (||{let mut workspace=cache.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
                producer.initialize_staged(lease,&mut workspace,stage).map_err(micro_driver_error)})()
        }else{
            let mut slices=Vec::new();slices.try_reserve_exact(sources.rows.len()).map_err(|_|Error::InputAllocation)?;
            for s in &sources.rows{slices.push((s.input.streams().values(),s.input.ple_embedding()));}
            (||{let mut workspace=cache.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
                producer.initialize_rows(lease,&mut workspace,&slices).map_err(micro_driver_error)})()
        };
        if producer.is_failed(){cache.transport_failure_flag(binding,context)?.set(true)}
        let device=result?;sources.validate(binding,cache)?;
        if let Some(phase)=sources.original_phase()?{phase.initialize(sources.rows.len())?;}
        Ok(Self{sources,device})
    }
    pub(in crate::qwen_forward) fn validate_original_rows(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'_>)->Result<()>{
        self.sources.original_all(binding,cache,false)
    }
    pub(in crate::qwen_forward) fn validate_row(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'_>,txn:&QwenStepTxn<'_, '_>,index:usize,role:GrRole)->Result<TokenLayer>{if index!=self.sources.validated{return Err(Error::IdentityMismatch)}let id=self.sources.current(binding,cache,txn,index,role)?;self.sources.validated+=1;Ok(id)}
    pub(in crate::qwen_forward) fn apply_ple(mut self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,producer:&mut OriginalPromptDevice<'ctx>,history:&mut PromptPleHistory<'ctx>)->Result<Self>{
        self.sources.validate(binding,cache)?;
        if self.sources.validated!=self.sources.rows.len()||self.sources.role!=GrRole::Attention(1)||!history.binding.matches(&binding.identity())
            ||history.completed_rows.is_some()||history.prior.next_position()!=self.sources.rows[0].input.position().get(){return Err(Error::IdentityMismatch)}
        let context=self.sources.context;let entry=cache.ple(binding,context)?;
        if !entry.weights.matches(&binding.identity()){return Err(Error::IdentityMismatch)}
        let weights=leleka_cuda_driver::PleClosedWeights{key:cache.ple_key(entry)?,value:cache.ple_value(entry)?,aux:cache.ple_aux(entry)?};
        let result=(||{let mut workspace=cache.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
            producer.apply_ple(self.device,&mut workspace,weights,&mut history.device).map_err(micro_driver_error)})();
        if producer.is_failed(){cache.transport_failure_flag(binding,context)?.set(true)}
        self.device=result?;self.sources.validate(binding,cache)?;history.completed_rows=Some(self.sources.rows.len());
        if let Some(phase)=self.sources.original_phase()?{phase.ple_complete()?;}
        self.sources.validated=0;Ok(self)
    }
    pub(in crate::qwen_forward) fn read(self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,producer:&mut OriginalPromptDevice<'ctx>,role:GrRole)->Result<PromptDeviceRead<'source,'arena,'loan,'ctx>>{
        self.sources.validate(binding,cache)?;if self.sources.validated!=self.sources.rows.len()||self.sources.role!=role{return Err(Error::IdentityMismatch)}
        if let Some(phase)=self.sources.original_phase()?{phase.prepare_read(role)?;}
        let context=self.sources.context;let resident=cache.gr(binding,role)?;
        if !resident.weights.matches(&binding.identity(),role){return Err(Error::IdentityMismatch)}
        let [gamma,down,up,inject]=cache.gr_buffers(resident)?.map(|w|w.ok_or(Error::IdentityMismatch));
        let result=(||{let mut workspace=cache.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
            producer.read_gr(self.device,&mut workspace,[gamma?,down?,up?,inject?],resident.weights.epsilon()).map_err(micro_driver_error)})();
        if producer.is_failed(){cache.transport_failure_flag(binding,context)?.set(true)}
        let device=result?;self.sources.validate(binding,cache)?;
        if let Some(phase)=self.sources.original_phase()?{phase.read(role)?;}
        let mut sources=self.sources;sources.validated=0;Ok(PromptDeviceRead{sources,device})
    }
}
