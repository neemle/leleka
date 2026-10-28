//! Physical Original QSA prompt pipeline. Opaque selection retains the actual
//! affine GR read and immutable completed index; no Buffer/address certificate.
use super::*;
use crate::{OriginalDeviceGrRead,OriginalDeviceBlock,QsaNativeKind,QsaNativePacking,QsaPromptKv,QsaPromptStage,QsaKvSnapshot,QsaPromptAttention,CompletedQsaKvAppend};
use crate::original_prefill_arena::OriginalPromptSpan as S;
use crate::original_prefill_layout::PrefillPhase;
use crate::ple_batch_ffi::{KernelModule,KernelArguments,BatchArg as B};
const SCRATCH:usize=64<<20;
const GATE_PTX:&[u8]=concat!(include_str!("qsa_prompt_device_gate.ptx"),"\0").as_bytes();
const GATE_SHA:[u8;32]=[0x69,0xf0,0x3b,0xe1,0x7d,0xb1,0x7a,0xba,0x2f,0x82,0x8c,0xf4,0x37,0x91,0x0a,0x4d,0xb6,0x63,0x23,0x97,0x3d,0xaa,0x8b,0x1a,0x45,0x9c,0x24,0x18,0xf9,0x11,0x45,0xd4];
pub struct OriginalQsaPromptDevice<'ctx>{
    context:&'ctx Context<'ctx>,capacity:usize,packing:QsaNativePacking,index:Option<QsaPromptIndexWorkspace<'ctx>>,
    scratch:Option<DeviceBuffer<'ctx>>,steps:Option<DeviceBuffer<'ctx>>,dequant:Option<KernelModule>,pack:Option<KernelModule>,gate:Option<KernelModule>,failed:bool,
}
pub struct OriginalQsaPromptWeights<'w,'ctx>{pub projections:[&'w DeviceBuffer<'ctx>;6],pub kinds:[QsaNativeKind;4],pub norms:[&'w DeviceBuffer<'ctx>;4]}
pub struct OriginalQsaDeviceSelection<'lease,'arena,'loan,'ctx>{owner:&'lease mut OriginalQsaPromptDevice<'ctx>,read:OriginalDeviceGrRead<'arena,'loan,'ctx>,p0:u32,state:QsaPromptIndexState}
impl<'ctx> Context<'ctx>{pub fn original_qsa_prompt_device(&'ctx self,capacity:usize,packing:QsaNativePacking)->Result<OriginalQsaPromptDevice<'ctx>>{OriginalQsaPromptDevice::new(self,capacity,packing)}}
fn native_block(kind:QsaNativeKind)->usize{match kind{QsaNativeKind::Q4K=>144,QsaNativeKind::Q5K=>176,QsaNativeKind::Q6K=>210,QsaNativeKind::Iq4Xs=>136}}
fn native_entry(kind:QsaNativeKind)->usize{match kind{QsaNativeKind::Q4K=>0,QsaNativeKind::Q5K=>1,QsaNativeKind::Q6K=>2,QsaNativeKind::Iq4Xs=>3}}
fn arena_span(read:&OriginalDeviceGrRead<'_, '_, '_>,name:&str,width:usize)->Result<ffi::BufferHandle>{let(h,n)=read.lease().span(PrefillPhase::Qsa,name)?;h.checked_subspan(n,0,read.rows()*width)}
fn common(read:&OriginalDeviceGrRead<'_, '_, '_>,role:S,width:usize)->Result<ffi::BufferHandle>{let(h,n)=read.lease().common_span(role)?;h.checked_subspan(n,0,read.rows()*width)}
impl<'ctx> OriginalQsaPromptDevice<'ctx>{
    pub fn device_bytes(capacity:usize)->Result<usize>{if !(1..=8192).contains(&capacity){return Err(Error::InvalidQwenShape)}
        // Only real index images and a <=256 score tile persist. All row
        // projection/normalized/IDs/attn/Out payloads are actual arena spans.
        (SCRATCH+{let z=sizes();z[0]+z[1]+z[2]+z[3]}+5*4+64).checked_add(capacity.min(256)*max_blocks()*4).and_then(|x|x.checked_add(capacity*16)).ok_or(Error::BudgetExceeded)
    }
    fn new(context:&'ctx Context<'ctx>,capacity:usize,packing:QsaNativePacking)->Result<Self>{
        let required=Self::device_bytes(capacity)?.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if GATE_PTX.len()<2||GATE_PTX.last()!=Some(&0)||GATE_PTX[..GATE_PTX.len()-1].contains(&0)||crate::qwen_ffi::sha256(&GATE_PTX[..GATE_PTX.len()-1])!=GATE_SHA{return Err(Error::UnsupportedQwenOperation)}
        if [INDEX,SELECT,POSTOPS,DECODE_POSTOPS].iter().any(|x|x.starts_with(b"// UNSEALED")){return Err(Error::UnsupportedQwenOperation)}
        if context.is_poisoned(){return Err(Error::ContextPoisoned)}
        if context.allocated_bytes().checked_add(required).is_none_or(|x|x>context.budget_bytes())||context.memory_info()?.0<required{return Err(Error::BudgetExceeded)}
        let mut sizes=sizes();for i in [4,5,6,7,8]{sizes[i]=4}sizes[9]=capacity.min(256)*max_blocks()*4;
        let index=QsaPromptIndexWorkspace{capacity,sizes,context,buffers:std::array::from_fn(|_|None),module:None,late:None,failed:false};
        let mut owner=Self{context,capacity,packing,index:Some(index),scratch:None,steps:None,dequant:None,pack:None,gate:None,failed:false};
        let operation=(||->Result<()>{for(i,n)in sizes.into_iter().enumerate(){owner.index.as_mut().ok_or(Error::ContextPoisoned)?.buffers[i]=Some(context.allocate(n)?)}
            owner.scratch=Some(context.allocate(SCRATCH)?);owner.steps=Some(context.allocate(capacity*16)?);
            let guard=context.enter().map_err(|e|{context.poison();context.retain_driver();e})?;
            let load=(||->Result<()>{owner.index.as_mut().ok_or(Error::ContextPoisoned)?.module=Some(Module::load(INDEX,SELECT,POSTOPS,DECODE_POSTOPS)?);
                owner.dequant=Some(if crate::prefill_stage::fast_dequant(){KernelModule::load(crate::prefill_stage::PTX,crate::prefill_stage::ENTRIES)?}
                    else{KernelModule::load(concat!(include_str!("offline_native_dequant_f16.ptx"),"\0").as_bytes(),&[c"leleka_native_dequant_f16_q4_k",c"leleka_native_dequant_f16_q5_k",c"leleka_native_dequant_f16_q6_k",c"leleka_native_dequant_f16_iq4_xs"])?});
                owner.pack=Some(KernelModule::load(concat!(include_str!("qsa_native_batch.ptx"),"\0").as_bytes(),&[c"qsa_pack",c"qsa_gate_pack",c"qsa_scan_half"])?);
                owner.gate=Some(KernelModule::load(GATE_PTX,&[c"qsa_prompt_device_gate"])?);Ok(())})();
            let pop=guard.finish();if pop.is_err(){context.poison();context.retain_driver()}combine(load,pop)?;
            if context.memory_info()?.0<RESERVE{return Err(Error::BudgetExceeded)}Ok(())})();
        if let Err(e)=operation{let _=owner.close();return Err(e)}Ok(owner)
    }
    pub fn is_failed(&self)->bool{self.failed||self.context.is_poisoned()||self.index.as_ref().is_none_or(QsaPromptIndexWorkspace::is_failed)}
    pub fn allocated_bytes(&self)->usize{self.index.as_ref().map_or(0,QsaPromptIndexWorkspace::allocated_bytes)+self.scratch.as_ref().map_or(0,DeviceBuffer::len)+self.steps.as_ref().map_or(0,DeviceBuffer::len)}
    fn own(&self,b:&DeviceBuffer<'_>,bytes:usize,alignment:u64)->Result<ffi::BufferHandle>{if !std::ptr::eq(self.context,b.context){return Err(Error::ContextMismatch)}if b.len()!=bytes{return Err(Error::InvalidQwenShape)}let h=b.handle.ok_or(Error::ContextPoisoned)?;h.validate_projection_extent(bytes,alignment)?;Ok(h)}
    fn admit(&self,read:&OriginalDeviceGrRead<'_, '_, '_>,w:&OriginalQsaPromptWeights<'_,'ctx>,ws:&NativeBatchWorkspace<'_>)->Result<([ffi::BufferHandle;6],[ffi::BufferHandle;4])>{
        if self.is_failed()||read.lease().is_failed(){return Err(Error::ContextPoisoned)}if !read.context_matches(self.context){return Err(Error::ContextMismatch)}if !(1..=self.capacity).contains(&read.rows()){return Err(Error::InvalidQwenShape)}ws.validate_context(self.context)?;
        let sizes=[512*(2560/256)*native_block(w.kinds[0]),512*(2560/256)*native_block(w.kinds[1]),12288*(2560/256)*native_block(w.kinds[2]),128*2560*2,512*2560*2,2560*(6144/256)*native_block(w.kinds[3])];
        let mut matrices=[self.own(w.projections[0],sizes[0],2)?;6];for(i,b)in w.projections.iter().enumerate(){matrices[i]=self.own(b,sizes[i],2)?;ws.reject_alias(matrices[i],sizes[i])?;}
        let mut norms=[matrices[0];4];for(i,b)in w.norms.iter().enumerate(){let n=if i<2{1024}else{512};norms[i]=self.own(b,n,4)?;ws.reject_alias(norms[i],n)?;}
        let mut all=Vec::new();all.try_reserve_exact(32).map_err(|_|Error::HostAllocation)?;
        for b in self.index.as_ref().ok_or(Error::ContextPoisoned)?.buffers.iter().flatten().chain(self.scratch.iter()).chain(self.steps.iter()){all.push((self.own(b,b.len(),4)?,b.len()));}
        for(role,width)in[(S::MixedHalf,5120),(S::MixedHigh,5120),(S::Block,10240)]{all.push((common(read,role,width)?,read.rows()*width));}
        if self.packing==QsaNativePacking::HighAndLow{all.push((common(read,S::MixedLow,5120)?,read.rows()*5120));}
        for(name,width)in[("Kc",2048),("Vc",2048),("Qf",49152),("q",24576),("idx_raw",512),("q_idx",2048),("attn",24576),("attn_h",12288),("sel_ids",CAP*4)]{all.push((arena_span(read,name,width)?,read.rows()*width));}
        for(i,(h,n))in all.iter().enumerate(){h.validate_projection_extent(*n,2)?;ws.reject_alias(*h,*n)?;for(a,b)in &all[..i]{if h.overlaps(*n,*a,*b){return Err(Error::OutputAliasesInput)}}for(j,wh)in matrices.iter().enumerate(){if h.overlaps(*n,*wh,sizes[j]){return Err(Error::OutputAliasesInput)}}for(j,wh)in norms.iter().enumerate(){if h.overlaps(*n,*wh,if j<2{1024}else{512}){return Err(Error::OutputAliasesInput)}}}
        Ok((matrices,norms))
    }
    fn project(&mut self,read:&OriginalDeviceGrRead<'_, '_, '_>,ws:&mut NativeBatchWorkspace<'ctx>,weight:ffi::BufferHandle,kind:Option<QsaNativeKind>,n:usize,k:usize,x:ffi::BufferHandle,output:ffi::BufferHandle)->Result<()>{
        let t=read.rows();let status=self.index.as_ref().ok_or(Error::ContextPoisoned)?.handle(10,64)?;
        let scratch=self.own(self.scratch.as_ref().ok_or(Error::ContextPoisoned)?,SCRATCH,4)?.checked_subspan(SCRATCH,0,n*k*2)?;
        // element-parallel dequantization of prefill_stage.cu (same FP16 bits) unless LELEKA_PREFILL_FAST_DEQUANT=0
        let fast=crate::prefill_stage::fast_dequant();
        let mut dequant=if fast{KernelArguments::new(vec![B::Address(weight),B::I64((k/256*kind.map_or(0,native_block))as i64),B::I64((n*k)as i64),B::I64((k/32)as i64),B::Address(scratch)])}
            else{KernelArguments::new(vec![B::Address(weight),B::I64((k/256*kind.map_or(0,native_block))as i64),B::I64(0),B::I64(n as i64),B::I64((k/32)as i64),B::Address(scratch)])};
        let mut input=KernelArguments::new(vec![B::Address(x),B::Address(status),B::I64((t*k)as i64),B::U32(0),B::U32(if kind.is_some(){0x7c00}else{0x7f80})]);
        let lower=if self.packing==QsaNativePacking::HighAndLow&&kind.is_none(){Some(common(read,S::MixedLow,5120)?)}else{None};
        let mut low=lower.map(|h|KernelArguments::new(vec![B::Address(h),B::Address(status),B::I64((t*k)as i64),B::U32(0),B::U32(0x7f80)]));
        let mut weight_scan=KernelArguments::new(vec![B::Address(scratch),B::Address(status),B::I64((n*k)as i64),B::U32(1),B::U32(0x7c00)]);
        let mut scan=Arguments::new(vec![A::Address(output),A::I64((t*n)as i64),A::Address(status),A::U32(2)])?;
        let zero=[0u8;64];let mut flags=[0u8;64];let context=self.context;let blas=ws.blas()?;
        let guard=context.enter().map_err(|e|{context.poison();context.retain_driver();e})?;
        let op=(||->Result<()>{context.driver.api.copy_from(status,&zero)?;context.driver.api.synchronize()?;
            self.pack.as_ref().ok_or(Error::ContextPoisoned)?.launch(2,(t*k).div_ceil(256)as u32,256,blas.stream(),&mut input)?;
            if let Some(args)=&mut low{self.pack.as_ref().ok_or(Error::ContextPoisoned)?.launch(2,(t*k).div_ceil(256)as u32,256,blas.stream(),args)?;}
            if let Some(kind)=kind{
                if fast{self.dequant.as_ref().ok_or(Error::ContextPoisoned)?.launch(crate::prefill_stage::DEQUANT_FIRST+match kind{QsaNativeKind::Q4K=>1,QsaNativeKind::Q5K=>2,QsaNativeKind::Q6K=>3,QsaNativeKind::Iq4Xs=>5},(n*k).div_ceil(256)as u32,256,blas.stream(),&mut dequant)?;}
                else{self.dequant.as_ref().ok_or(Error::ContextPoisoned)?.launch(native_entry(kind),(n*k/32).div_ceil(256)as u32,256,blas.stream(),&mut dequant)?;}
                self.pack.as_ref().ok_or(Error::ContextPoisoned)?.launch(2,(n*k).div_ceil(256)as u32,256,blas.stream(),&mut weight_scan)?;blas.gemm_f16(x,scratch,output,t as i32,n as i32,k as i32,&1.,&0.)?;
            }else{blas.gemm_bf16(x,weight,output,t as i32,n as i32,k as i32,&1.,&0.)?;if let Some(lower)=lower{blas.gemm_bf16(lower,weight,output,t as i32,n as i32,k as i32,&1.,&1.)?;}}
            self.index.as_ref().and_then(|i|i.module.as_ref()).ok_or(Error::ContextPoisoned)?.launch(Launch::Scan((t*n)as u32),blas.stream(),&mut scan)?;Ok(())})();
        let sync=blas.synchronize();let copy=if sync.is_ok(){context.driver.api.copy_to(status,&mut flags)}else{Ok(())};let all=context.driver.api.synchronize();let pop=guard.finish();
        if op.is_err()||sync.is_err()||copy.is_err()||all.is_err()||pop.is_err(){self.failed=true;context.poison();context.retain_driver()}
        if sync.is_err()||all.is_err()||pop.is_err(){std::mem::forget((dequant,input,low,weight_scan,scan));}
        let result=combine(combine(combine(combine(op,sync),copy),all),pop);if result.is_err(){ws.mark_failed();return result}
        for word in flags.as_chunks::<4>().0{if u32::from_le_bytes(*word)>1{self.failed=true;context.poison();context.retain_driver();return Err(Error::InvalidDriverValue("QSA projection status"))}}
        if flags[12..].iter().any(|x|*x!=0){self.failed=true;context.poison();context.retain_driver();return Err(Error::InvalidDriverValue("QSA unused status"))}
        if flags[..12].iter().any(|x|*x!=0){return Err(Error::NonFiniteMmqOutput("QSA native projection"))}Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn prepare<'lease,'arena,'loan>(&'lease mut self,read:OriginalDeviceGrRead<'arena,'loan,'ctx>,ws:&mut NativeBatchWorkspace<'ctx>,p0:u32,pooled:&[f32],tail:&[f32],dead:&[f32],weights:OriginalQsaPromptWeights<'_,'ctx>)->Result<OriginalQsaDeviceSelection<'lease,'arena,'loan,'ctx>>{
        let t=read.rows();let p=p0 as usize;
        if p.checked_add(t).is_none_or(|end|end>crate::serving_context::geometry().cells())||pooled.len()!=p/4*128||tail.len()!=384||dead.len()!=128{return Err(Error::InvalidQwenShape)}
        if pooled.iter().chain(tail).chain(dead).any(|x|!x.is_finite()){return Err(Error::NonFiniteMmqOutput("QSA prior"))}
        let(w,gamma)=self.admit(&read,&weights,ws)?;let half=common(&read,S::MixedHalf,5120)?;let high=common(&read,S::MixedHigh,5120)?;
        for(i,name,n)in[(0,"Kc",512),(1,"Vc",512),(2,"Qf",12288),(3,"idx_raw",128),(4,"q_idx",512)]{self.project(&read,ws,w[i],if i<3{Some(weights.kinds[i])}else{None},n,2560,if i<3{half}else{high},arena_span(&read,name,n*4)?)?;}
        let steps=self.own(self.steps.as_ref().ok_or(Error::ContextPoisoned)?,self.capacity*16,4)?.checked_subspan(self.capacity*16,0,t*16)?;
        let out=[arena_span(&read,"Kc",2048)?,arena_span(&read,"Vc",2048)?,arena_span(&read,"q",24576)?,arena_span(&read,"sel_ids",CAP*4)?,steps];
        let raw=arena_span(&read,"idx_raw",512)?;let qfull=arena_span(&read,"Qf",49152)?;let iq=arena_span(&read,"q_idx",2048)?;
        let index=self.index.as_mut().ok_or(Error::ContextPoisoned)?;
        index.run_original_arena(p0,t as u32,pooled,tail,dead,raw,qfull,iq,gamma,out,ws,false)?;
        let state=index.final_state_original_arena(p,t,tail,raw)?;
        Ok(OriginalQsaDeviceSelection{owner:self,read,p0,state})
    }
    pub fn close(mut self)->Result<()>{self.close_inner()}
    fn close_inner(&mut self)->Result<()>{self.failed=true;let mut result=Ok(());for m in [self.dequant.take(),self.pack.take(),self.gate.take()].into_iter().flatten(){let r=if self.context.is_poisoned(){std::mem::forget(m);Err(Error::ContextPoisoned)}else{match self.context.enter(){Ok(g)=>combine(m.close(),g.finish()),Err(e)=>{std::mem::forget(m);Err(e)}}};if r.is_err(){self.context.poison();self.context.retain_driver()}result=combine(result,r)}
        for b in [self.scratch.take(),self.steps.take()].into_iter().flatten(){let r=if self.context.is_poisoned(){std::mem::forget(b);Err(Error::ContextPoisoned)}else{b.release()};if r.is_err(){self.context.poison();self.context.retain_driver()}result=combine(result,r)}
        if let Some(i)=self.index.take(){let r=if self.context.is_poisoned(){std::mem::forget(i);Err(Error::ContextPoisoned)}else{i.close()};result=combine(result,r)}result}
}
impl Drop for OriginalQsaPromptDevice<'_>{fn drop(&mut self){let _=self.close_inner();}}
impl<'lease,'arena,'loan,'ctx> OriginalQsaDeviceSelection<'lease,'arena,'loan,'ctx>{
    pub fn rows(&self)->usize{self.read.rows()}pub fn first_position(&self)->usize{self.p0 as usize}pub fn final_index(&self)->&QsaPromptIndexState{&self.state}
    fn validate(&self,c:&Context<'_>)->Result<()>{if self.owner.is_failed()||self.read.lease().is_failed(){return Err(Error::ContextPoisoned)}if !self.read.context_matches(c)||!std::ptr::eq(self.owner.context,c){return Err(Error::ContextMismatch)}Ok(())}
    pub(crate) fn kv_spans(&self,c:&Context<'_>)->Result<(ffi::BufferHandle,ffi::BufferHandle)>{self.validate(c)?;Ok((arena_span(&self.read,"Kc",2048)?,arena_span(&self.read,"Vc",2048)?))}
    pub(crate) fn attention_spans(&self,c:&Context<'_>)->Result<(ffi::BufferHandle,ffi::BufferHandle,ffi::BufferHandle,ffi::BufferHandle)>{self.validate(c)?;let b=self.owner.steps.as_ref().ok_or(Error::ContextPoisoned)?;Ok((arena_span(&self.read,"q",24576)?,arena_span(&self.read,"sel_ids",CAP*4)?,b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.len(),0,self.rows()*16)?,arena_span(&self.read,"attn",24576)?))}
    /// Full INT8 append, MMA/exp2 attention, literal strided Qf gate, native
    /// FP16 Out. Only actual completed source/causal runtime may publish state.
    #[allow(clippy::too_many_arguments)]
    pub fn complete(self,ws:&mut NativeBatchWorkspace<'ctx>,kv:&mut QsaPromptKv<'ctx>,stage:&mut QsaPromptStage<'ctx>,prior:&QsaKvSnapshot,attention:&mut QsaPromptAttention<'ctx>,out_weight:&DeviceBuffer<'ctx>,out_kind:QsaNativeKind)->Result<(OriginalDeviceBlock<'arena,'loan,'ctx>,QsaPromptIndexState,CompletedQsaKvAppend)>{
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
        let appended=kv.append_original_arena(ws,stage,prior,&self)?;
        attention.attend_original_arena(ws,stage,kv,appended.final_snapshot(),&self)?;
        let input=arena_span(&self.read,"attn",24576)?;let qf=arena_span(&self.read,"Qf",49152)?;let half=arena_span(&self.read,"attn_h",12288)?;
        let mut args=KernelArguments::new(vec![B::Address(input),B::Address(qf),B::Address(half),B::I64(t as i64)]);
        let context=self.owner.context;let blas=ws.blas()?;let guard=context.enter().map_err(|e|{context.poison();context.retain_driver();e})?;
        let op=self.owner.gate.as_ref().ok_or(Error::ContextPoisoned)?.launch(0,(t*6144).div_ceil(256)as u32,256,blas.stream(),&mut args);
        let sync=blas.synchronize();let pop=guard.finish();if op.is_err()||sync.is_err()||pop.is_err(){self.owner.failed=true;context.poison();context.retain_driver()}
        if sync.is_err()||pop.is_err(){std::mem::forget(args)}let result=combine(combine(op,sync),pop);if result.is_err(){ws.mark_failed();return result.map(|()|unreachable!("failed gate"))}
        self.owner.project(&self.read,ws,weight,Some(out_kind),2560,6144,half,common(&self.read,S::Block,10240)?)?;
        Ok((self.read.from_completed_block(),self.state,appended))
    }
}

#[path="qsa_resident_device.rs"]
mod resident_device;
pub use resident_device::{OriginalQsaResidentSelection,OriginalQsaResidentPromptDevice};
pub(crate) use resident_device::kv_stage_spans_of;
