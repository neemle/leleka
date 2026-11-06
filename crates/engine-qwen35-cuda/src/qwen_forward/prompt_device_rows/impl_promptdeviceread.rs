//! Moved out of the parent module by STRA-338: impl PromptDeviceRead, fn produce_original_gdn, fn produce_original_qsa, impl PromptDeviceNormedRows, impl PromptDeviceRead.

#[allow(unused_imports)]
use super::*;

impl<'source,'arena,'loan,'ctx> PromptDeviceRead<'source,'arena,'loan,'ctx>{
    pub(in crate::qwen_forward) fn validate_original_rows(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'_>)->Result<()>{
        self.sources.original_all(binding,cache,true)
    }
    pub(in crate::qwen_forward) fn validate_row(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'_>,txn:&QwenStepTxn<'_, '_>,index:usize,role:GrRole)->Result<TokenLayer>{if index!=self.sources.validated{return Err(Error::IdentityMismatch)}let id=self.sources.current(binding,cache,txn,index,role)?;self.sources.validated+=1;Ok(id)}
    pub(in crate::qwen_forward) fn device(&self)->&OriginalDeviceGrRead<'arena,'loan,'ctx>{&self.device}
    /// Full prompt GDN projections/conv/recurrence/Out consume the real Read.
    /// Only its genuine completed end recurrence/history enters the journal.
    pub(in crate::qwen_forward) fn complete_original_gdn(
        self,binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,txn:&OriginalPromptTxn<'_, '_>,
        producer:&mut OriginalPromptDevice<'ctx>,gdn:&mut leleka_cuda_driver::OriginalGdnPromptDevice<'ctx>,
    )->Result<PromptDeviceRows<'source,'arena,'loan,'ctx>>{
        let layer=match self.sources.role{GrRole::Attention(layer)=>layer,_=>return Err(Error::IdentityMismatch)};
        let layer=LayerId::new(layer as u64,Dimension::new(48)?)?;
        let context=self.sources.context;
        if self.sources.original_phase()?.is_none_or(|phase|!phase.same(&txn.phase())){return Err(Error::IdentityMismatch)}
        self.complete_with(binding,dense,producer,GrRole::Ffn(layer.get()),|read|{
            let prior=txn.gdn_prior(layer)?;
            let(start,rows)=super::super::session::chunk::GdnChunkStart::from_original_prompt(txn,layer,&prior)?;
            let mut owner=super::super::gdn::chunk_device::GdnChunkDevice::new(binding,context,dense,start.clone())?;
            let mut workspace=dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
            let(block,edges)=super::super::gdn::GdnStage::produce_prompt_device(binding,layer,dense,context,
                &mut owner,rows,read,gdn,&mut workspace)?;
            drop(workspace);
            let seal=super::super::session::chunk::GdnChunkSeal::from_original_prompt(txn,&start,edges)?;
            let next=owner.finish(seal,binding,dense)?;
            txn.stage_gdn(&prior,next)?;Ok(block)
        })
    }
    pub(in crate::qwen_forward) fn complete_original_gdn_normed<'weight>(
        self,binding:&ModelBinding,dense:&'weight DenseWeightCache<'ctx>,txn:&OriginalPromptTxn<'_, '_>,
        producer:&mut OriginalPromptDevice<'ctx>,gdn:&mut leleka_cuda_driver::OriginalGdnPromptDevice<'ctx>,
    )->Result<PromptDeviceNormedRows<'weight,'source,'arena,'loan,'ctx>>{
        let layer=match self.sources.role{GrRole::Attention(layer)=>layer,_=>return Err(Error::IdentityMismatch)};
        let layer=LayerId::new(layer as u64,Dimension::new(48)?)?;let context=self.sources.context;
        if self.sources.original_phase()?.is_none_or(|phase|!phase.same(&txn.phase())){return Err(Error::IdentityMismatch)}
        self.complete_with_normed(binding,dense,producer,GrRole::Ffn(layer.get()),|read|{
            produce_original_gdn(binding,dense,txn,context,layer,read,gdn)
        })
    }
    pub(in crate::qwen_forward) fn complete_original_qsa(
        self,binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,txn:&OriginalPromptTxn<'_, 'ctx>,
        producer:&mut OriginalPromptDevice<'ctx>,layer_owner:&mut super::super::qsa_index::prompt_device::resident_device::ResidentQsaLayer<'ctx>,
        qsa:&mut leleka_cuda_driver::OriginalQsaResidentPromptDevice<'ctx>,
        transport:&mut leleka_cuda_driver::OriginalQsaResidentTransport<'ctx>,attention:&mut leleka_cuda_driver::OriginalQsaResidentAttention<'ctx>,
    )->Result<PromptDeviceRows<'source,'arena,'loan,'ctx>>{
        let layer=match self.sources.role{GrRole::Attention(layer)=>layer,_=>return Err(Error::IdentityMismatch)};
        let layer=LayerId::new(layer as u64,Dimension::new(48)?)?;let context=self.sources.context;
        if self.sources.original_phase()?.is_none_or(|phase|!phase.same(&txn.phase())){return Err(Error::IdentityMismatch)}
        self.complete_with(binding,dense,producer,GrRole::Ffn(layer.get()),|read|{
            produce_original_qsa(binding,dense,txn,context,layer,read,layer_owner,qsa,transport,attention)
        })
    }
    pub(in crate::qwen_forward) fn complete_original_qsa_normed<'weight>(
        self,binding:&ModelBinding,dense:&'weight DenseWeightCache<'ctx>,txn:&OriginalPromptTxn<'_, 'ctx>,
        producer:&mut OriginalPromptDevice<'ctx>,layer_owner:&mut super::super::qsa_index::prompt_device::resident_device::ResidentQsaLayer<'ctx>,
        qsa:&mut leleka_cuda_driver::OriginalQsaResidentPromptDevice<'ctx>,
        transport:&mut leleka_cuda_driver::OriginalQsaResidentTransport<'ctx>,attention:&mut leleka_cuda_driver::OriginalQsaResidentAttention<'ctx>,
    )->Result<PromptDeviceNormedRows<'weight,'source,'arena,'loan,'ctx>>{
        let layer=match self.sources.role{GrRole::Attention(layer)=>layer,_=>return Err(Error::IdentityMismatch)};
        let layer=LayerId::new(layer as u64,Dimension::new(48)?)?;let context=self.sources.context;
        if self.sources.original_phase()?.is_none_or(|phase|!phase.same(&txn.phase())){return Err(Error::IdentityMismatch)}
        self.complete_with_normed(binding,dense,producer,GrRole::Ffn(layer.get()),|read|{
            produce_original_qsa(binding,dense,txn,context,layer,read,layer_owner,qsa,transport,attention)
        })
    }
    /// Complete actual FFN arithmetic on the same physical arena, then the
    /// actual following GR injection. Every current row must have passed the
    /// chronological session validation, exactly as for attention consumers.
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    pub(in crate::qwen_forward) fn complete_original_moe(
        self, binding:&ModelBinding, dense:&DenseWeightCache<'ctx>,
        cache:&mut super::super::moe_weight_cache::MoeWeightCache<'ctx>,
        producer:&mut OriginalPromptDevice<'ctx>,
    )->Result<PromptDeviceRows<'source,'arena,'loan,'ctx>>{
        let layer=match self.sources.role{GrRole::Ffn(layer)=>layer,_=>return Err(Error::IdentityMismatch)};
        let id=LayerId::new(u64::from(layer),Dimension::new(u64::from(binding.layer_count()))?)?;
        let next=layer.checked_add(1).ok_or(Error::Overflow)?;
        let role=if next==binding.layer_count(){GrRole::Final}else{GrRole::Attention(next)};
        let context=self.sources.context;
        self.complete_with(binding,dense,producer,role,|read|{
            let mut workspace=dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
            cache.original_prompt_moe(binding,dense,id,read,&mut workspace)
        })
    }
    /// Original fused injection carries the next gamma norm on device. PLE
    /// layer-one and final-head boundaries use the plain variant above.
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    pub(in crate::qwen_forward) fn complete_original_moe_normed<'weight>(
        self, binding:&ModelBinding, dense:&'weight DenseWeightCache<'ctx>,
        cache:&mut super::super::moe_weight_cache::MoeWeightCache<'ctx>,
        producer:&mut OriginalPromptDevice<'ctx>,
    )->Result<PromptDeviceNormedRows<'weight,'source,'arena,'loan,'ctx>>{
        let layer=match self.sources.role{GrRole::Ffn(layer)=>layer,_=>return Err(Error::IdentityMismatch)};
        let id=LayerId::new(u64::from(layer),Dimension::new(u64::from(binding.layer_count()))?)?;
        let next=layer.checked_add(1).ok_or(Error::Overflow)?;
        let context=self.sources.context;
        self.complete_with_normed(binding,dense,producer,GrRole::Attention(next),|read|{
            let mut workspace=dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
            cache.original_prompt_moe(binding,dense,id,read,&mut workspace)
        })
    }
    /// Actual producer must consume `device` and return its affine completed
    /// Block. Root retains chronological source proof and all causal journals.
    pub(in crate::qwen_forward) fn complete_with(self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,producer:&mut OriginalPromptDevice<'ctx>,next_role:GrRole,produce:impl FnOnce(OriginalDeviceGrRead<'arena,'loan,'ctx>)->Result<OriginalDeviceBlock<'arena,'loan,'ctx>>)->Result<PromptDeviceRows<'source,'arena,'loan,'ctx>>{
        self.sources.validate(binding,cache)?;
        if self.sources.validated!=self.sources.rows.len(){return Err(Error::IdentityMismatch)}
        let expected=match self.sources.role{GrRole::Attention(l)=>GrRole::Ffn(l),GrRole::Ffn(l)=>{
            let next=l.checked_add(1).ok_or(Error::Overflow)?;
            if next==binding.layer_count(){GrRole::Final}else{GrRole::Attention(next)}
        },GrRole::Final=>return Err(Error::IdentityMismatch)};
        if next_role!=expected{return Err(Error::IdentityMismatch)}
        let identity=self.device.lease_identity();
        let block=produce(self.device)?;
        if !identity.same_lease(&block.lease_identity()){return Err(Error::IdentityMismatch)}
        self.sources.validate(binding,cache)?;
        let context=self.sources.context;
        let inject_span=super::super::prefill_profile::span(super::super::prefill_profile::Stage::Inject,Some(context as &dyn super::super::prefill_profile::Drain));
        let result=(||{let mut workspace=cache.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;producer.inject_gr(block,&mut workspace).map_err(micro_driver_error)})();
        drop(inject_span);
        if producer.is_failed(){cache.transport_failure_flag(binding,context)?.set(true)}
        let device=result?;self.sources.validate(binding,cache)?;
        if let Some(phase)=self.sources.original_phase()?{phase.inject(self.sources.role,next_role)?;}
        let mut sources=self.sources;sources.role=next_role;sources.validated=0;
        Ok(PromptDeviceRows{sources,device})
    }
}
/// End-state is staged only from the same completed whole-layer producer.
pub(super) fn produce_original_gdn<'arena,'loan,'ctx>(binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
    txn:&OriginalPromptTxn<'_, '_>,context:&'ctx Context<'ctx>,layer:LayerId,
    read:OriginalDeviceGrRead<'arena,'loan,'ctx>,gdn:&mut leleka_cuda_driver::OriginalGdnPromptDevice<'ctx>,
)->Result<OriginalDeviceBlock<'arena,'loan,'ctx>>{
    use super::super::prefill_profile::{span,Stage as P,Drain};
    let drain=Some(context as &dyn Drain);
    let timed=leleka_cuda_driver::command_profile::enabled();let mut mark=std::time::Instant::now();
    let mut lap=|index:usize,label:&'static str|{if timed{leleka_cuda_driver::command_profile::record("gdn-host",index,label,mark.elapsed());mark=std::time::Instant::now();}};
    let state_in=span(P::GdnStateIn,drain);
    let prior=txn.gdn_prior(layer)?;
    lap(1,"in: gdn_prior");
    let(start,rows)=super::super::session::chunk::GdnChunkStart::from_original_prompt(txn,layer,&prior)?;
    lap(2,"in: chunk start + row keys");
    let mut owner=super::super::gdn::chunk_device::GdnChunkDevice::new(binding,context,dense,start.clone())?;
    lap(3,"in: chunk device (state upload, alloc)");
    drop(state_in);
    let compute=span(P::GdnCompute,drain);
    let mut workspace=dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
    let(block,edges)=super::super::gdn::GdnStage::produce_prompt_device(binding,layer,dense,context,
        &mut owner,rows,read,gdn,&mut workspace)?;
    drop(workspace);
    drop(compute);
    lap(4,"compute: produce_prompt_device");
    let _state_out=span(P::GdnStateOut,drain);
    let seal=super::super::session::chunk::GdnChunkSeal::from_original_prompt(txn,&start,edges)?;
    lap(5,"out: seal (row edges)");
    let next=owner.finish(seal,binding,dense)?;lap(6,"out: owner.finish (download, mirror)");txn.stage_gdn(&prior,next)?;lap(7,"out: stage_gdn");Ok(block)
}
#[allow(clippy::too_many_arguments)]
pub(super) fn produce_original_qsa<'arena,'loan,'ctx>(binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
    txn:&OriginalPromptTxn<'_, 'ctx>,context:&'ctx Context<'ctx>,layer:LayerId,read:OriginalDeviceGrRead<'arena,'loan,'ctx>,
    layer_owner:&mut super::super::qsa_index::prompt_device::resident_device::ResidentQsaLayer<'ctx>,
    qsa:&mut leleka_cuda_driver::OriginalQsaResidentPromptDevice<'ctx>,transport:&mut leleka_cuda_driver::OriginalQsaResidentTransport<'ctx>,
    attention:&mut leleka_cuda_driver::OriginalQsaResidentAttention<'ctx>,
)->Result<OriginalDeviceBlock<'arena,'loan,'ctx>>{
    let timed=leleka_cuda_driver::command_profile::enabled();let mut mark=std::time::Instant::now();
    let mut lap=|index:usize,label:&'static str|{if timed{leleka_cuda_driver::command_profile::record("qsa-host",index,label,mark.elapsed());mark=std::time::Instant::now();}};
    txn.validate_phase(GrRole::Attention(layer.get()),true)?;
    let inputs=txn.input_references()?;let prior=txn.qsa_prior(binding,layer)?;
    let mut workspace=dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
    lap(1,"host setup");
    // the layer's prior-KV prefix copy starts on a side stream now and overlaps the projections and the indexer (a no-op unless LELEKA_PREFILL_QSA_PREFETCH)
    layer_owner.begin_prefix(&mut workspace,transport,&prior,&read)?;
    let selected=match layer_owner.prepare(binding,dense,txn.original_session(),&inputs,&prior,qsa,read,&mut workspace){
        Ok(selected)=>selected,
        Err(error)=>{let _=transport.cancel_prefix();return Err(error)}
    };
    lap(2,"prepare (index, projections)");
    let(block,completed)=selected.complete(binding,dense,txn.original_session(),&mut workspace,transport,attention)?;
    lap(3,"complete (kv, attention, out)");
    completed.validate_rows(binding,dense,txn.original_session(),&inputs)?;
    lap(4,"validate_rows");
    let seal=completed.seal_prefix(binding,dense,txn.original_session(),&inputs,qsa,&mut workspace,txn.len())?;
    lap(5,"seal_prefix");
    drop(workspace);txn.stage_qsa(binding,dense,seal)?;lap(6,"stage_qsa");Ok(block)
}
impl<'weight,'source,'arena,'loan,'ctx> PromptDeviceNormedRows<'weight,'source,'arena,'loan,'ctx>{
    pub(in crate::qwen_forward) fn validate_original_rows(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'_>)->Result<()>{
        self.sources.original_all(binding,cache,false)
    }
    pub(in crate::qwen_forward) fn validate_row(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'_>,txn:&QwenStepTxn<'_, '_>,index:usize,role:GrRole)->Result<TokenLayer>{
        if index!=self.sources.validated{return Err(Error::IdentityMismatch)}
        let id=self.sources.current(binding,cache,txn,index,role)?;self.sources.validated+=1;Ok(id)
    }
    pub(in crate::qwen_forward) fn read(self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,producer:&mut OriginalPromptDevice<'ctx>)->Result<PromptDeviceRead<'source,'arena,'loan,'ctx>>{
        self.sources.validate(binding,cache)?;if self.sources.validated!=self.sources.rows.len(){return Err(Error::IdentityMismatch)}
        if let Some(phase)=self.sources.original_phase()?{phase.prepare_read(self.sources.role)?;}
        let context=self.sources.context;let resident=cache.gr(binding,self.sources.role)?;
        if !resident.weights.matches(&binding.identity(),self.sources.role){return Err(Error::IdentityMismatch)}
        let [gamma,down,up,inject]=cache.gr_buffers(resident)?.map(|w|w.ok_or(Error::IdentityMismatch));
        let result=(||{let mut workspace=cache.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
            producer.read_gr_normed(self.device,&mut workspace,[gamma?,down?,up?,inject?],resident.weights.epsilon()).map_err(micro_driver_error)})();
        if producer.is_failed(){cache.transport_failure_flag(binding,context)?.set(true)}
        let device=result?;self.sources.validate(binding,cache)?;
        if let Some(phase)=self.sources.original_phase()?{phase.read(self.sources.role)?;}
        let mut sources=self.sources;sources.validated=0;Ok(PromptDeviceRead{sources,device})
    }
}
impl<'source,'arena,'loan,'ctx> PromptDeviceRead<'source,'arena,'loan,'ctx>{
    /// Original caller eligibility additionally excludes cvec/unfused modes.
    /// This selected native path cannot carry a norm across the actual PLE
    /// boundary or final layer. Those use complete_with and plain next read.
    pub(in crate::qwen_forward) fn complete_with_normed<'weight>(self,binding:&ModelBinding,cache:&'weight DenseWeightCache<'ctx>,producer:&mut OriginalPromptDevice<'ctx>,next_role:GrRole,produce:impl FnOnce(OriginalDeviceGrRead<'arena,'loan,'ctx>)->Result<OriginalDeviceBlock<'arena,'loan,'ctx>>)->Result<PromptDeviceNormedRows<'weight,'source,'arena,'loan,'ctx>>{
        self.sources.validate(binding,cache)?;
        if self.sources.validated!=self.sources.rows.len(){return Err(Error::IdentityMismatch)}
        let expected=match self.sources.role{GrRole::Attention(l)=>GrRole::Ffn(l),GrRole::Ffn(l)=>GrRole::Attention(l.checked_add(1).ok_or(Error::Overflow)?),GrRole::Final=>return Err(Error::IdentityMismatch)};
        let layer=match next_role{GrRole::Attention(l)|GrRole::Ffn(l)=>l,GrRole::Final=>return Err(Error::IdentityMismatch)};
        if next_role!=expected||next_role==GrRole::Attention(1)||layer>=binding.layer_count(){return Err(Error::IdentityMismatch)}
        let resident=cache.gr(binding,next_role)?;
        if !resident.weights.matches(&binding.identity(),next_role){return Err(Error::IdentityMismatch)}
        let gamma=cache.gr_buffers(resident)?[0].ok_or(Error::IdentityMismatch)?;
        let identity=self.device.lease_identity();
        let block=produce(self.device)?;
        if !identity.same_lease(&block.lease_identity()){return Err(Error::IdentityMismatch)}
        self.sources.validate(binding,cache)?;let context=self.sources.context;
        let inject_span=super::super::prefill_profile::span(super::super::prefill_profile::Stage::Inject,Some(context as &dyn super::super::prefill_profile::Drain));
        let result=(||{let mut workspace=cache.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
            producer.inject_gr_fused(block,&mut workspace,gamma,resident.weights.epsilon()).map_err(micro_driver_error)})();
        drop(inject_span);
        if producer.is_failed(){cache.transport_failure_flag(binding,context)?.set(true)}
        let device=result?;self.sources.validate(binding,cache)?;
        if let Some(phase)=self.sources.original_phase()?{phase.inject(self.sources.role,next_role)?;}
        let mut sources=self.sources;sources.role=next_role;sources.validated=0;
        Ok(PromptDeviceNormedRows{sources,device})
    }
}
