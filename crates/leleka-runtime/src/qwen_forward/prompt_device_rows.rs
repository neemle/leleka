//! Genuine prompt source metadata coupled to affine physical device phases.
//! Does not manufacture scalar ResidualReady/PleReady or intermediate history.
//! Root's chronological chunk journal authenticates each current row before
//! consuming a phase and publishes only the completed whole prompt state.
use super::{contract::{Dimension,Error,LayerId,Result,TokenLayer},
    dense_weight_cache::DenseWeightCache,input::{InputReady,PlePrior},
    session::QwenStepTxn};
use crate::model_binding::qwen4exp_input::{BindingIdentity,GrRole,ModelBinding};
use super::session::original_prompt::{OriginalPromptTxn,OriginalPromptPhase,OriginalPromptRowKey};
use std::rc::Rc;
use super::contract::{TokenId,Position};
use leleka_cuda_driver::{Context,OriginalPromptRows,OriginalPromptDevice,
    OriginalDeviceResidual,OriginalDeviceNormedResidual,OriginalDeviceGrRead,OriginalDeviceBlock,OriginalPleHistory};

pub(in crate::qwen_forward) struct PromptDeviceSource<'source,'ctx>{
    binding:BindingIdentity,context:&'ctx Context<'ctx>,
    input:SourceInput<'source>,original:Option<OriginalPromptRowKey>,
}
enum SourceInput<'source>{Borrowed(&'source InputReady),Owned(Rc<InputReady>)}
impl std::ops::Deref for SourceInput<'_>{type Target=InputReady;fn deref(&self)->&InputReady{match self{Self::Borrowed(input)=>input,Self::Owned(input)=>input.as_ref()}}}
impl<'source,'ctx> PromptDeviceSource<'source,'ctx>{
    pub(super) fn from_current(binding:&ModelBinding,context:&'ctx Context<'ctx>,input:&'source InputReady,txn:&QwenStepTxn<'_, '_>)->Result<Self>{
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
struct Sources<'source,'ctx>{binding:BindingIdentity,context:&'ctx Context<'ctx>,rows:Vec<PromptDeviceSource<'source,'ctx>>,role:GrRole,validated:usize}
pub(in crate::qwen_forward) struct PromptDeviceRows<'source,'arena,'loan,'ctx>{sources:Sources<'source,'ctx>,device:OriginalDeviceResidual<'arena,'loan,'ctx>}
pub(in crate::qwen_forward) struct PromptDeviceNormedRows<'weight,'source,'arena,'loan,'ctx>{sources:Sources<'source,'ctx>,device:OriginalDeviceNormedResidual<'weight,'arena,'loan,'ctx>}
pub(in crate::qwen_forward) struct PromptDeviceRead<'source,'arena,'loan,'ctx>{sources:Sources<'source,'ctx>,device:OriginalDeviceGrRead<'arena,'loan,'ctx>}
/// Actual last-row product of the complete physical 48-layer prompt. Sole
/// construction below consumes the arena product and the authenticated phase.
pub(in crate::qwen_forward) struct PromptDeviceFinal{
    binding:BindingIdentity,phase:Rc<OriginalPromptPhase>,token:TokenId,position:Position,product:FinalProduct,
    lease_identity:leleka_cuda_driver::OriginalPromptLeaseIdentity,
}
// Conditioning prefill retains the actual all-row device R. It has no output
// head and does not download its final row. This variant is an affine physical
// phase descriptor, never a certificate for host float values.
enum FinalProduct{Host(Box<[f32]>),DeviceConditioning{known_next:TokenId}}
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
    fn original_phase(&self)->Result<Option<Rc<OriginalPromptPhase>>>{
        let first=self.rows.first().ok_or(Error::IdentityMismatch)?.original.as_ref().map(OriginalPromptRowKey::phase);
        for row in &self.rows{match(&first,&row.original){(Some(first),Some(row))if first.same(&row.phase())=>{},(None,None)=>{},_=>return Err(Error::IdentityMismatch)}}
        Ok(first)
    }
    /// Every row's chronological key against the current phase. The whole-set checks (binding, Context, dense
    /// cache, consecutive positions) do not depend on the row, so they run once for the set, not once per row:
    /// the per-row form was quadratic in the chunk and re-checked the dense sources for every row.
    fn original_all(&mut self,binding:&ModelBinding,cache:&DenseWeightCache<'_>,read:bool)->Result<()>{
        if self.validated!=0{return Err(Error::IdentityMismatch)}
        if self.rows.is_empty(){return Ok(())}
        self.validate(binding,cache)?;
        for index in 0..self.rows.len(){self.original_row(index,read)?;self.validated+=1;}
        Ok(())
    }
    fn original_row(&self,index:usize,read:bool)->Result<TokenLayer>{
        let row=self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        let key=row.original.as_ref().ok_or(Error::IdentityMismatch)?;
        if key.ordinal()!=index{return Err(Error::IdentityMismatch)}
        key.validate(&self.binding,&row.input,self.role,read)
    }
    fn validate(&self,binding:&ModelBinding,cache:&DenseWeightCache<'_>)->Result<()>{
        if !self.binding.matches(&binding.identity())||!std::ptr::eq(self.context,cache.retained_context(binding,self.context)?){return Err(Error::IdentityMismatch)}
        cache.validate(binding)?;
        for(row,s)in self.rows.iter().enumerate(){
            if !s.binding.matches(&self.binding)||!std::ptr::eq(s.context,self.context)
                || s.input.position().get()!=self.rows[0].input.position().get().checked_add(row as u64).ok_or(Error::Overflow)?{return Err(Error::IdentityMismatch)}
        }Ok(())
    }
    fn current(&self,binding:&ModelBinding,cache:&DenseWeightCache<'_>,txn:&QwenStepTxn<'_, '_>,index:usize,role:GrRole)->Result<TokenLayer>{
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
    fn validate_preview(&self,binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,txn:&OriginalPromptTxn<'_, '_>,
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
            let(start,rows)=super::session::chunk::GdnChunkStart::from_original_prompt(txn,layer,&prior)?;
            let mut owner=super::gdn::chunk_device::GdnChunkDevice::new(binding,context,dense,start.clone())?;
            let mut workspace=dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
            let(block,edges)=super::gdn::GdnStage::produce_prompt_device(binding,layer,dense,context,
                &mut owner,rows,read,gdn,&mut workspace)?;
            drop(workspace);
            let seal=super::session::chunk::GdnChunkSeal::from_original_prompt(txn,&start,edges)?;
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
        producer:&mut OriginalPromptDevice<'ctx>,layer_owner:&mut super::qsa_index::prompt_device::resident_device::ResidentQsaLayer<'ctx>,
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
        producer:&mut OriginalPromptDevice<'ctx>,layer_owner:&mut super::qsa_index::prompt_device::resident_device::ResidentQsaLayer<'ctx>,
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
        cache:&mut super::moe_weight_cache::MoeWeightCache<'ctx>,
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
        cache:&mut super::moe_weight_cache::MoeWeightCache<'ctx>,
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
        let inject_span=super::prefill_profile::span(super::prefill_profile::Stage::Inject,Some(context as &dyn super::prefill_profile::Drain));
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
fn produce_original_gdn<'arena,'loan,'ctx>(binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
    txn:&OriginalPromptTxn<'_, '_>,context:&'ctx Context<'ctx>,layer:LayerId,
    read:OriginalDeviceGrRead<'arena,'loan,'ctx>,gdn:&mut leleka_cuda_driver::OriginalGdnPromptDevice<'ctx>,
)->Result<OriginalDeviceBlock<'arena,'loan,'ctx>>{
    use super::prefill_profile::{span,Stage as P,Drain};
    let drain=Some(context as &dyn Drain);
    let timed=leleka_cuda_driver::command_profile::enabled();let mut mark=std::time::Instant::now();
    let mut lap=|index:usize,label:&'static str|{if timed{leleka_cuda_driver::command_profile::record("gdn-host",index,label,mark.elapsed());mark=std::time::Instant::now();}};
    let state_in=span(P::GdnStateIn,drain);
    let prior=txn.gdn_prior(layer)?;
    lap(1,"in: gdn_prior");
    let(start,rows)=super::session::chunk::GdnChunkStart::from_original_prompt(txn,layer,&prior)?;
    lap(2,"in: chunk start + row keys");
    let mut owner=super::gdn::chunk_device::GdnChunkDevice::new(binding,context,dense,start.clone())?;
    lap(3,"in: chunk device (state upload, alloc)");
    drop(state_in);
    let compute=span(P::GdnCompute,drain);
    let mut workspace=dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
    let(block,edges)=super::gdn::GdnStage::produce_prompt_device(binding,layer,dense,context,
        &mut owner,rows,read,gdn,&mut workspace)?;
    drop(workspace);
    drop(compute);
    lap(4,"compute: produce_prompt_device");
    let _state_out=span(P::GdnStateOut,drain);
    let seal=super::session::chunk::GdnChunkSeal::from_original_prompt(txn,&start,edges)?;
    lap(5,"out: seal (row edges)");
    let next=owner.finish(seal,binding,dense)?;lap(6,"out: owner.finish (download, mirror)");txn.stage_gdn(&prior,next)?;lap(7,"out: stage_gdn");Ok(block)
}
#[allow(clippy::too_many_arguments)]
fn produce_original_qsa<'arena,'loan,'ctx>(binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
    txn:&OriginalPromptTxn<'_, 'ctx>,context:&'ctx Context<'ctx>,layer:LayerId,read:OriginalDeviceGrRead<'arena,'loan,'ctx>,
    layer_owner:&mut super::qsa_index::prompt_device::resident_device::ResidentQsaLayer<'ctx>,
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
        let inject_span=super::prefill_profile::span(super::prefill_profile::Stage::Inject,Some(context as &dyn super::prefill_profile::Drain));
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
/// One actual layer-one prior and end-only history owner. This cannot construct
/// a PlePending for an earlier row or impersonate a scalar host PleReady.
pub(in crate::qwen_forward) struct PromptPleHistory<'ctx>{binding:BindingIdentity,prior:PlePrior,device:OriginalPleHistory<'ctx>,completed_rows:Option<usize>}
impl<'ctx> PromptPleHistory<'ctx>{
    pub(super) fn from_prior(binding:BindingIdentity,prior:PlePrior,device:OriginalPleHistory<'ctx>)->Self{Self{binding,prior,device,completed_rows:None}}
    pub(super) fn into_completed(self,binding:&ModelBinding,prior:&PlePrior)->Result<(PlePrior,usize,Box<[f32]>)>{
        if !self.binding.matches(&binding.identity())||!self.prior.same_state(prior){return Err(Error::IdentityMismatch)}
        let count=self.completed_rows.ok_or(Error::IdentityMismatch)?;
        let result=self.device.final_values().map_err(micro_driver_error);
        let close=self.device.close().map_err(micro_driver_error);
        let values=match result{Err(e)=>return Err(e),Ok(v)=>{close?;v}};Ok((self.prior,count,values))
    }
    pub(in crate::qwen_forward) fn close(self)->Result<()>{self.device.close().map_err(micro_driver_error)}
}

// Same closed GR transport classification; numeric flags remain NonFinite.
fn micro_driver_error(error:leleka_cuda_driver::Error)->Error{
    use leleka_cuda_driver::Error as E;
    crate::bringup_trace!("DBG micro_driver_error(prompt_device_rows): {error:?}");
    match error{
        E::NonFiniteMmqOutput(_)=>Error::NonFinite,
        E::UnsupportedQwenOperation|E::Disabled|E::UnsupportedPlatform|E::LibraryUnavailable=>Error::Unsupported(super::contract::Stage::Gr),
        E::BudgetExceeded|E::HostAllocation=>Error::InputAllocation,
        E::ContextMismatch=>Error::IdentityMismatch,
        E::InvalidQwenShape|E::InvalidBf16ProjectionShape|E::ShapeMismatch{..}|E::InvalidSize=>Error::InvalidDimension,
        _=>Error::CudaExecution,
    }
}

#[path="original_mtp_prefill.rs"]
mod mtp_prefill;
pub(in crate::qwen_forward) use mtp_prefill::{OriginalDraftKvPending,OriginalPromptDraftOutcome};
