//! Real-arena resident continuation. No host state image or fake pending state.
use super::*;
use crate::qsa_prompt_index::{OriginalQsaResidentIndex,OriginalQsaIndexCheckpoint,OriginalQsaIndexBatch};
use crate::qsa_prompt_kv::{OriginalQsaMappedJournal,OriginalQsaMappedPrefix,OriginalQsaMappedAppend,OriginalQsaResidentTransport};
pub struct OriginalQsaResidentSelection<'lease,'index,'weights,'arena,'loan,'ctx>{owner:&'lease mut OriginalQsaPromptDevice<'ctx>,read:OriginalDeviceGrRead<'arena,'loan,'ctx>,p0:u32,batch:OriginalQsaIndexBatch<'index,'weights,'ctx>}
impl<'ctx> OriginalQsaPromptDevice<'ctx>{
    #[allow(clippy::too_many_arguments)]
    fn prepare_resident<'lease,'index,'weights,'arena,'loan>(&'lease mut self,read:OriginalDeviceGrRead<'arena,'loan,'ctx>,ws:&mut NativeBatchWorkspace<'ctx>,resident:&'index mut OriginalQsaResidentIndex<'ctx>,prior:&OriginalQsaIndexCheckpoint<'ctx>,weights:OriginalQsaPromptWeights<'weights,'ctx>)->Result<OriginalQsaResidentSelection<'lease,'index,'weights,'arena,'loan,'ctx>>{
        resident.validate_checkpoint(prior)?;
        if resident.in_flight||resident.unpublished||resident.next_position()!=prior.next_position()||!std::ptr::eq(resident.context,self.context){return Err(Error::InvalidQwenShape)}
        let p=prior.next_position();let p0=u32::try_from(p).map_err(|_|Error::InvalidQwenShape)?;let t=read.rows();
        if t==0||t>self.capacity{return Err(Error::InvalidQwenShape)}
        if p.checked_add(t).is_none_or(|end|end>crate::serving_context::geometry().cells()){return Err(Error::InvalidQwenShape)}
        let needed=(t*512).checked_add(2564+RESERVE).ok_or(Error::BudgetExceeded)?;
        if self.context.allocated_bytes().checked_add(needed).is_none_or(|x|x>self.context.budget_bytes())||self.context.memory_info()?.0<needed{return Err(Error::BudgetExceeded)}
        let start=resident.checkpoint(ws)?;let raw_rows=self.context.allocate(t*512)?;
        let(w,gamma)=self.admit(&read,&weights,ws)?;let half=common(&read,S::MixedHalf,5120)?;let high=common(&read,S::MixedHigh,5120)?;
        let timed=crate::command_profile::enabled();let mut mark=std::time::Instant::now();
        for(i,name,n)in[(0,"Kc",512),(1,"Vc",512),(2,"Qf",12288),(3,"idx_raw",128),(4,"q_idx",512)]{self.project(&read,ws,w[i],if i<3{Some(weights.kinds[i])}else{None},n,2560,if i<3{half}else{high},arena_span(&read,name,n*4)?)?;
            if timed{crate::command_profile::add("qsa",i+1,["proj K","proj V","proj Q","proj idxK","proj idxQ"][i],mark.elapsed());mark=std::time::Instant::now();}}
        let steps=self.own(self.steps.as_ref().ok_or(Error::ContextPoisoned)?,self.capacity*16,4)?.checked_subspan(self.capacity*16,0,t*16)?;
        let out=[arena_span(&read,"Kc",2048)?,arena_span(&read,"Vc",2048)?,arena_span(&read,"q",24576)?,arena_span(&read,"sel_ids",CAP*4)?,steps];
        let raw=arena_span(&read,"idx_raw",512)?;let qfull=arena_span(&read,"Qf",49152)?;let iq=arena_span(&read,"q_idx",2048)?;
        let index=self.index.as_mut().ok_or(Error::ContextPoisoned)?;
        resident.in_flight=true;resident.unpublished=true;
        let operation=resident.placed(index,|w|w.run_resident_arena(p0,t as u32,raw,qfull,iq,gamma,out,ws,false));
        if timed{crate::command_profile::add("qsa",6,"index+norm+rope run",mark.elapsed());mark=std::time::Instant::now();}
        if let Err(primary)=operation{let cleanup=resident.restore_private(ws,&start);if cleanup.is_ok(){resident.in_flight=false;}if self.context.is_poisoned(){std::mem::forget(raw_rows)}else{drop(raw_rows)}return combine(Err(primary),cleanup)}
        let retained=raw_rows.handle.ok_or(Error::ContextPoisoned)?;
        if let Err(primary)=resident.copy_ranges(ws,&[(raw,retained,t*512)]){let cleanup=resident.restore_private(ws,&start);if cleanup.is_ok(){resident.in_flight=false;}if self.context.is_poisoned(){std::mem::forget(raw_rows)}else{drop(raw_rows)}return combine(Err(primary),cleanup)}
        if timed{crate::command_profile::add("qsa",7,"copy raw rows",mark.elapsed());}
        resident.provisional_end(p+t);
        let batch=OriginalQsaIndexBatch{owner:resident,start,raw:Some(raw_rows),gamma:weights.norms[3],rows:t};
        Ok(OriginalQsaResidentSelection{owner:self,read,p0,batch})
    }
}
impl<'lease,'index,'weights,'arena,'loan,'ctx> OriginalQsaResidentSelection<'lease,'index,'weights,'arena,'loan,'ctx>{
    pub fn rows(&self)->usize{self.read.rows()}pub fn first_position(&self)->usize{self.p0 as usize}
    fn validate(&self,c:&Context<'_>)->Result<()>{if self.owner.is_failed()||self.read.lease().is_failed(){return Err(Error::ContextPoisoned)}if !self.read.context_matches(c)||!std::ptr::eq(self.owner.context,c){return Err(Error::ContextMismatch)}Ok(())}
    pub(crate) fn kv_spans(&self,c:&Context<'_>)->Result<(ffi::BufferHandle,ffi::BufferHandle)>{self.validate(c)?;Ok((arena_span(&self.read,"Kc",2048)?,arena_span(&self.read,"Vc",2048)?))}
    pub(crate) fn attention_spans(&self,c:&Context<'_>)->Result<(ffi::BufferHandle,ffi::BufferHandle,ffi::BufferHandle,ffi::BufferHandle)>{self.validate(c)?;let b=self.owner.steps.as_ref().ok_or(Error::ContextPoisoned)?;Ok((arena_span(&self.read,"q",24576)?,arena_span(&self.read,"sel_ids",CAP*4)?,b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.len(),0,self.rows()*16)?,arena_span(&self.read,"attn",24576)?))}
    pub(crate) fn kv_stage_spans(&self,c:&Context<'_>)->Result<[ffi::BufferHandle;4]>{
        self.validate(c)?;kv_stage_spans_of(&self.read,self.rows())
    }
}
/// The four KV stage spans of a read lease for `rows` rows (the arena's `kv_k_q`, `kv_v_q`, `kv_k_scale`, `kv_v_scale`), each checked against the layer's
/// working spans. The stage is the same four arena spans for every QSA layer of a chunk, so they are known before the layer's indexer runs.
pub(crate) fn kv_stage_spans_of(read:&OriginalDeviceGrRead<'_,'_,'_>,rows:usize)->Result<[ffi::BufferHandle;4]>{
    {let mut spans=Vec::new();spans.try_reserve_exact(4).map_err(|_|Error::HostAllocation)?;
        let runs=crate::serving_context::geometry().stage_runs().map_err(|_|Error::InvalidSize)?;
        for(name,bytes)in[("kv_k_q",runs[0]),("kv_v_q",runs[1]),("kv_k_scale",runs[2]),("kv_v_scale",runs[3])]{
            let(h,n)=read.lease().span(PrefillPhase::Common,name)?;if n!=bytes{return Err(Error::InvalidQwenShape)}h.validate_projection_extent(n,256)?;
            for(old,size)in &spans{if h.overlaps(n,*old,*size){return Err(Error::OutputAliasesInput)}}
            for(q,nq)in [(arena_span(read,"Kc",2048)?,rows*2048),(arena_span(read,"Vc",2048)?,rows*2048),(arena_span(read,"q",24576)?,rows*24576),(arena_span(read,"sel_ids",CAP*4)?,rows*CAP*4),(arena_span(read,"attn",24576)?,rows*24576),(common(read,S::Block,10240)?,rows*10240)]{if h.overlaps(n,q,nq){return Err(Error::OutputAliasesInput)}}spans.push((h,n));
        }Ok([spans[0].0,spans[1].0,spans[2].0,spans[3].0])}
}
impl<'lease,'index,'weights,'arena,'loan,'ctx> OriginalQsaResidentSelection<'lease,'index,'weights,'arena,'loan,'ctx>{
    pub fn abort(mut self,ws:&mut NativeBatchWorkspace<'ctx>,kv:&mut OriginalQsaMappedJournal<'ctx>,prior:&OriginalQsaMappedPrefix)->Result<()>{
        let index=match self.owner.index.as_mut(){Some(w)=>self.batch.abort(ws,w).map(|_|()),None=>Err(Error::ContextPoisoned)};let mapped=kv.rollback(ws,prior);combine(index,mapped)
    }
    /// Full INT8 append, MMA/exp2 attention, literal strided Qf gate, native
    /// FP16 Out. Only actual completed source/causal runtime may publish state.
    #[allow(clippy::too_many_arguments)]
    pub fn complete(mut self,ws:&mut NativeBatchWorkspace<'ctx>,kv:&mut OriginalQsaMappedJournal<'ctx>,stage:&mut OriginalQsaResidentTransport<'ctx>,prior:&OriginalQsaMappedPrefix,attention:&mut crate::qsa_prompt_attention::OriginalQsaResidentAttention<'ctx>,out_weight:&DeviceBuffer<'ctx>,out_kind:QsaNativeKind)->Result<(OriginalDeviceBlock<'arena,'loan,'ctx>,OriginalQsaIndexBatch<'index,'weights,'ctx>,OriginalQsaMappedAppend)>{
        match self.complete_inner(ws,kv,stage,prior,attention,out_weight,out_kind){
            Ok(appended)=>Ok((self.read.from_completed_block(),self.batch,appended)),
            Err(primary)=>{let kv_restore=kv.rollback(ws,prior);let index_restore=match self.owner.index.as_mut(){Some(w)=>self.batch.abort(ws,w).map(|_|()),None=>Err(Error::ContextPoisoned)};
                combine(Err(primary),combine(kv_restore,index_restore))}
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn complete_inner(&mut self,ws:&mut NativeBatchWorkspace<'ctx>,kv:&mut OriginalQsaMappedJournal<'ctx>,stage:&mut OriginalQsaResidentTransport<'ctx>,prior:&OriginalQsaMappedPrefix,attention:&mut crate::qsa_prompt_attention::OriginalQsaResidentAttention<'ctx>,out_weight:&DeviceBuffer<'ctx>,out_kind:QsaNativeKind)->Result<OriginalQsaMappedAppend>{
        self.validate(self.owner.context)?;
        let t=self.rows();let bytes=2560*(6144/256)*native_block(out_kind);let weight=self.owner.own(out_weight,bytes,2)?;
        // Real Out owner admission again; no weight identity is inferred from
        // earlier role bytes or a caller range. Runtime rechecks binding role.
        ws.reject_alias(weight,bytes)?;
        for b in self.owner.index.as_ref().ok_or(Error::ContextPoisoned)?.buffers.iter().flatten().chain(self.owner.scratch.iter()).chain(self.owner.steps.iter()){
            if weight.overlaps(bytes,b.handle.ok_or(Error::ContextPoisoned)?,b.len()){return Err(Error::OutputAliasesInput)}
        }
        for(name,width)in[("attn",24576),("attn_h",12288),("Qf",49152)]{if weight.overlaps(bytes,arena_span(&self.read,name,width)?,t*width){return Err(Error::OutputAliasesInput)}}
        if weight.overlaps(bytes,common(&self.read,S::Block,10240)?,t*10240){return Err(Error::OutputAliasesInput)}
        let timed=crate::command_profile::enabled();let mut mark=std::time::Instant::now();
        let appended=kv.append_resident_arena(ws,stage,prior,&self)?;
        if timed{crate::command_profile::add("qsa",11,"kv append",mark.elapsed());mark=std::time::Instant::now();}
        attention.attend_resident_arena(ws,stage,kv,appended.final_prefix(),&self)?;
        if timed{crate::command_profile::add("qsa",12,"attend",mark.elapsed());mark=std::time::Instant::now();}
        let input=arena_span(&self.read,"attn",24576)?;let qf=arena_span(&self.read,"Qf",49152)?;let half=arena_span(&self.read,"attn_h",12288)?;
        let mut args=KernelArguments::new(vec![B::Address(input),B::Address(qf),B::Address(half),B::I64(t as i64)]);
        let context=self.owner.context;let blas=ws.blas()?;let guard=context.enter().map_err(|e|{context.poison();context.retain_driver();e})?;
        let op=self.owner.gate.as_ref().ok_or(Error::ContextPoisoned)?.launch(0,(t*6144).div_ceil(256)as u32,256,blas.stream(),&mut args);
        let sync=blas.synchronize();let pop=guard.finish();if op.is_err()||sync.is_err()||pop.is_err(){self.owner.failed=true;context.poison();context.retain_driver()}
        if sync.is_err()||pop.is_err(){std::mem::forget(args)}let result=combine(combine(op,sync),pop);if result.is_err(){ws.mark_failed();return result.map(|()|unreachable!("failed gate"))}
        if timed{crate::command_profile::add("qsa",13,"gate",mark.elapsed());mark=std::time::Instant::now();}
        self.owner.project(&self.read,ws,weight,Some(out_kind),2560,6144,half,common(&self.read,S::Block,10240)?)?;
        if timed{crate::command_profile::add("qsa",14,"proj out",mark.elapsed());}
        Ok(appended)
    }
}

/// Closed resident-only producer: four 4B placeholders instead of a duplicate
/// 33MiB canonical image. Actual image is exclusively placed only while used.
pub struct OriginalQsaResidentPromptDevice<'ctx>{inner:OriginalQsaPromptDevice<'ctx>}
impl<'ctx> Context<'ctx>{pub fn original_qsa_resident_prompt_device(&'ctx self,capacity:usize,packing:QsaNativePacking)->Result<OriginalQsaResidentPromptDevice<'ctx>>{Ok(OriginalQsaResidentPromptDevice{inner:OriginalQsaPromptDevice::new_resident(self,capacity,packing)?})}}
impl<'ctx> OriginalQsaResidentPromptDevice<'ctx>{
 pub fn device_bytes(capacity:usize)->Result<usize>{OriginalQsaPromptDevice::device_bytes(capacity)?.checked_sub({let z=sizes();z[0]+z[1]+z[2]+z[3]}).and_then(|n|n.checked_add(16)).ok_or(Error::BudgetExceeded)}
 pub fn allocated_bytes(&self)->usize{self.inner.allocated_bytes()}pub fn is_failed(&self)->bool{self.inner.is_failed()}
 #[allow(clippy::too_many_arguments)]
 pub fn prepare<'lease,'index,'weights,'arena,'loan>(&'lease mut self,read:OriginalDeviceGrRead<'arena,'loan,'ctx>,ws:&mut NativeBatchWorkspace<'ctx>,resident:&'index mut OriginalQsaResidentIndex<'ctx>,prior:&OriginalQsaIndexCheckpoint<'ctx>,weights:OriginalQsaPromptWeights<'weights,'ctx>)->Result<OriginalQsaResidentSelection<'lease,'index,'weights,'arena,'loan,'ctx>>{self.inner.prepare_resident(read,ws,resident,prior,weights)}
 pub fn commit_prefix<'index,'weights>(&mut self,ws:&mut NativeBatchWorkspace<'ctx>,batch:&mut OriginalQsaIndexBatch<'index,'weights,'ctx>,accepted:usize)->Result<OriginalQsaIndexCheckpoint<'ctx>>{if self.inner.is_failed(){return Err(Error::ContextPoisoned)}batch.commit_prefix(ws,self.inner.index.as_mut().ok_or(Error::ContextPoisoned)?,accepted)}
 pub fn close(self)->Result<()>{self.inner.close()}
}
impl<'ctx> OriginalQsaPromptDevice<'ctx>{
    fn new_resident(context:&'ctx Context<'ctx>,capacity:usize,packing:QsaNativePacking)->Result<Self>{
        let required=OriginalQsaResidentPromptDevice::device_bytes(capacity)?.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if GATE_PTX.len()<2||GATE_PTX.last()!=Some(&0)||GATE_PTX[..GATE_PTX.len()-1].contains(&0)||crate::qwen_ffi::sha256(&GATE_PTX[..GATE_PTX.len()-1])!=GATE_SHA{return Err(Error::UnsupportedQwenOperation)}
        if [INDEX,SELECT,POSTOPS,DECODE_POSTOPS].iter().any(|x|x.starts_with(b"// UNSEALED")){return Err(Error::UnsupportedQwenOperation)}
        if context.is_poisoned(){return Err(Error::ContextPoisoned)}
        if context.allocated_bytes().checked_add(required).is_none_or(|x|x>context.budget_bytes())||context.memory_info()?.0<required{return Err(Error::BudgetExceeded)}
        let mut sizes=sizes();for n in &mut sizes[..4]{*n=4;}for i in [4,5,6,7,8]{sizes[i]=4}sizes[9]=capacity.min(256)*max_blocks()*4;
        let index=QsaPromptIndexWorkspace{capacity,sizes,context,buffers:std::array::from_fn(|_|None),module:None,late:None,failed:false};
        let mut owner=Self{context,capacity,packing,index:Some(index),scratch:None,steps:None,dequant:None,pack:None,gate:None,failed:false};
        let operation=(||->Result<()>{for(i,n)in sizes.into_iter().enumerate(){owner.index.as_mut().ok_or(Error::ContextPoisoned)?.buffers[i]=Some(context.allocate(n)?)}
            owner.scratch=Some(context.allocate(SCRATCH)?);owner.steps=Some(context.allocate(capacity*16)?);
            let guard=context.enter().map_err(|e|{context.poison();context.retain_driver();e})?;
            let load=(||->Result<()>{owner.index.as_mut().ok_or(Error::ContextPoisoned)?.module=Some(Module::load(INDEX,SELECT,POSTOPS,DECODE_POSTOPS)?);
                owner.dequant=Some(if crate::prefill_stage::fast_dequant(){KernelModule::load(crate::prefill_stage::PTX,crate::prefill_stage::ENTRIES)?}else{KernelModule::load(concat!(include_str!("offline_native_dequant_f16.ptx"),"\0").as_bytes(),&[c"leleka_native_dequant_f16_q4_k",c"leleka_native_dequant_f16_q5_k",c"leleka_native_dequant_f16_q6_k",c"leleka_native_dequant_f16_iq4_xs"])?});
                owner.pack=Some(KernelModule::load(concat!(include_str!("qsa_native_batch.ptx"),"\0").as_bytes(),&[c"qsa_pack",c"qsa_gate_pack",c"qsa_scan_half"])?);
                owner.gate=Some(KernelModule::load(GATE_PTX,&[c"qsa_prompt_device_gate"])?);Ok(())})();
            let pop=guard.finish();if pop.is_err(){context.poison();context.retain_driver()}combine(load,pop)?;
            if context.memory_info()?.0<RESERVE{return Err(Error::BudgetExceeded)}Ok(())})();
        if let Err(e)=operation{let _=owner.close();return Err(e)}Ok(owner)
    }
}
