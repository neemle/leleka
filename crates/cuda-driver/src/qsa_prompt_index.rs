//! Closed literal Original prompt RMS/RoPE, three-launch index append and TC/radix selection.
//! Output buffers are genuine exact-T owners, not fabricated active-prefix DeviceBuffers.
use super::*;
use crate::{NativeBatchWorkspace,qsa_index_ffi::{Arg as A,Arguments,Launch,Module}};
const INDEX:&[u8]=include_bytes!("qsa_prompt_indexer.ptx");
const SELECT:&[u8]=include_bytes!("qsa_prompt_select.ptx");
const POSTOPS:&[u8]=include_bytes!("qsa_prompt_postops.ptx");
const DECODE_POSTOPS:&[u8]=include_bytes!("qsa_decode_postops.ptx");
const CAP:usize=2051;const RESERVE:usize=128*1024*1024;
/// Score row stride (blocks plus tail and spare) of the configured serving context: `65538` at 262144 cells.
fn max_blocks()->usize{crate::serving_context::geometry().max_blocks()}
// pooled,tail,dead,block_position,raw,K,V,Qfull,IndexQ,scores,status.
fn sizes()->[usize;11]{let g=crate::serving_context::geometry();[g.pooled_rows()*128*4,384*4,128*4,4,64*128*4,4,4,64*12288*4,64*512*4,64*g.max_blocks()*4,64]}
/// Frozen trained-context (262144 cells) value; internal sizing uses `sizes()` of the serving context.
pub const QSA_PROMPT_INDEX_BYTES:usize=65537*128*4+384*4+128*4+4+64*(128+12288+512+65538)*4+64+8;
pub struct QsaPromptIndexWorkspace<'ctx>{capacity:usize,sizes:[usize;11],context:&'ctx Context<'ctx>,buffers:[Option<DeviceBuffer<'ctx>>;11],module:Option<Module>,late:Option<crate::ple_batch_ffi::KernelModule>,failed:bool}
impl Context<'_>{pub fn qsa_prompt_index_workspace(&self)->Result<QsaPromptIndexWorkspace<'_>>{QsaPromptIndexWorkspace::new(self)}
    pub fn qsa_prompt_index_workspace_for_capacity(&self,capacity:usize)->Result<QsaPromptIndexWorkspace<'_>>{QsaPromptIndexWorkspace::new_capacity(self,capacity)}}
fn encode(values:&[f32])->Result<Vec<u8>>{let mut v=Vec::new();v.try_reserve_exact(values.len()*4).map_err(|_|Error::HostAllocation)?;v.extend(values.iter().flat_map(|x|x.to_le_bytes()));Ok(v)}
impl<'ctx> QsaPromptIndexWorkspace<'ctx>{
    fn new(context:&'ctx Context<'ctx>)->Result<Self>{
        Self::new_capacity(context,64)
    }
    fn new_capacity(context:&'ctx Context<'ctx>,capacity:usize)->Result<Self>{
        if !(1..=8192).contains(&capacity){return Err(Error::InvalidQwenShape);}
        let mut sizes=sizes();for i in [4,7,8]{sizes[i]=(sizes[i]/64).checked_mul(capacity).ok_or(Error::BudgetExceeded)?;}
        sizes[9]=capacity.min(256)*max_blocks()*4;
        let output_bytes=capacity*(512*2+6144+CAP+4)*4;
        if INDEX.starts_with(b"// UNSEALED")||SELECT.starts_with(b"// UNSEALED")||POSTOPS.starts_with(b"// UNSEALED")||DECODE_POSTOPS.starts_with(b"// UNSEALED"){return Err(Error::InvalidDriverValue("QSA index assets unsealed"));}
        if context.is_poisoned(){return Err(Error::ContextPoisoned);}let peak=sizes.iter().try_fold(0usize,|sum,n|sum.checked_add(*n).ok_or(Error::BudgetExceeded))?.checked_add(output_bytes+RESERVE).ok_or(Error::BudgetExceeded)?;
        if context.allocated_bytes().checked_add(peak).is_none_or(|n|n>context.budget_bytes())||context.memory_info()?.0<peak{return Err(Error::BudgetExceeded);}
        let mut owner=Self{capacity,sizes,context,buffers:std::array::from_fn(|_|None),module:None,late:None,failed:false};
        let operation=(||{for(i,n)in sizes.into_iter().enumerate(){owner.buffers[i]=Some(context.allocate(n)?);}
            let g=context.enter().map_err(|error|{owner.failed=true;context.poison();context.retain_driver();error})?;let loaded=Module::load(INDEX,SELECT,POSTOPS,DECODE_POSTOPS);let pop=g.finish();
            if pop.is_err(){context.poison();context.retain_driver();}owner.module=Some(loaded?);pop?;
            if context.memory_info()?.0<output_bytes+RESERVE{return Err(Error::BudgetExceeded);}Ok(())})();
        if let Err(primary)=operation{let _=owner.close();return Err(primary);}Ok(owner)
    }
    pub fn prompt_device_bytes(capacity:usize)->Result<usize>{
        if !(1..=8192).contains(&capacity){return Err(Error::InvalidQwenShape);}
        let s=sizes();Ok(s[0]+s[1]+s[2]+s[3]+8+64+capacity*(128+12288+512)*4+capacity.min(256)*max_blocks()*4)
    }
    pub fn prompt_output_bytes(capacity:usize)->Result<usize>{if !(1..=8192).contains(&capacity){return Err(Error::InvalidQwenShape);}Ok(capacity*(512*2+6144+CAP+4)*4)}
    pub fn capacity(&self)->usize{self.capacity}
    pub fn allocated_bytes(&self)->usize{self.buffers.iter().flatten().map(DeviceBuffer::len).sum()}
    pub fn is_failed(&self)->bool{self.failed||self.context.is_poisoned()}
    fn handle(&self,i:usize,n:usize)->Result<ffi::BufferHandle>{let b=self.buffers.get(i).and_then(Option::as_ref).ok_or(Error::ContextPoisoned)?;
        if self.is_failed(){return Err(Error::ContextPoisoned);}if !std::ptr::eq(b.context,self.context)||b.len()!=self.sizes[i]||n==0||n>b.len(){return Err(Error::InvalidQwenShape);}
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.len(),0,n)}
    fn upload(&mut self,i:usize,v:&[f32])->Result<()>{let bytes=encode(v)?;let result=self.buffers[i].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0,&bytes);if result.is_err(){self.failed=true;}result}
    fn weights(&self,weights:[&DeviceBuffer<'_>;4],ws:&NativeBatchWorkspace<'_>)->Result<[ffi::BufferHandle;4]>{
        ws.validate_context(self.context)?;let mut out=[self.handle(10,4)?;4];
        for(i,w)in weights.into_iter().enumerate(){let n=if i<2{256}else{128}*4;
            if !std::ptr::eq(w.context,self.context){return Err(Error::ContextMismatch);}if w.len()!=n{return Err(Error::InvalidQwenShape);}
            out[i]=w.handle.ok_or(Error::ContextPoisoned)?;out[i].validate_projection_extent(n,4)?;ws.reject_alias(out[i],n)?;
            for(j,b)in self.buffers.iter().enumerate(){let b=b.as_ref().ok_or(Error::ContextPoisoned)?;let h=self.handle(j,b.len())?;
                ws.reject_alias(h,b.len())?;if h.overlaps(b.len(),out[i],n){return Err(Error::OutputAliasesInput);}
                for earlier in self.buffers[..j].iter().flatten(){if h.overlaps(b.len(),earlier.handle.ok_or(Error::ContextPoisoned)?,earlier.len()){return Err(Error::OutputAliasesInput);}}
            }
        }Ok(out)
    }
    #[allow(clippy::too_many_arguments)] // Closed original fixed QSA geometry and genuine prior image.
    pub fn append_select<'lease>(&'lease mut self,p0:u32,t:u32,prior_pooled:&[f32],prior_tail:&[f32],prior_dead:&[f32],
        raw:&[f32],k:&[f32],v:&[f32],qfull:&[f32],index_q:&[f32],weights:[&DeviceBuffer<'_>;4],ws:&mut NativeBatchWorkspace<'ctx>)
        ->Result<QsaPromptSelection<'lease,'ctx>>{
        self.append_select_inner(p0,t,prior_pooled,prior_tail,prior_dead,raw,k,v,qfull,index_q,weights,ws,false)
    }
    /// T1 Original decode index: scalar native append and FP32 warp scores.
    #[allow(clippy::too_many_arguments)]
    pub fn append_select_decode<'lease>(&'lease mut self,p0:u32,prior_pooled:&[f32],prior_tail:&[f32],prior_dead:&[f32],
        raw:&[f32],k:&[f32],v:&[f32],qfull:&[f32],index_q:&[f32],weights:[&DeviceBuffer<'_>;4],ws:&mut NativeBatchWorkspace<'ctx>)
        ->Result<QsaPromptSelection<'lease,'ctx>>{
        self.append_select_inner(p0,1,prior_pooled,prior_tail,prior_dead,raw,k,v,qfull,index_q,weights,ws,true)
    }
    #[allow(clippy::too_many_arguments)]
    fn append_select_inner<'lease>(&'lease mut self,p0:u32,t:u32,prior_pooled:&[f32],prior_tail:&[f32],prior_dead:&[f32],
        raw:&[f32],k:&[f32],v:&[f32],qfull:&[f32],index_q:&[f32],weights:[&DeviceBuffer<'_>;4],ws:&mut NativeBatchWorkspace<'ctx>,decode:bool)
        ->Result<QsaPromptSelection<'lease,'ctx>>{
        if decode && t!=1 {return Err(Error::InvalidQwenShape);}
        let n=t as usize;let p=p0 as usize;
        if n==0||n>self.capacity||p.checked_add(n).is_none_or(|e|e>crate::serving_context::geometry().cells())||prior_pooled.len()!=p/4*128
            ||prior_tail.len()!=384||prior_dead.len()!=128||raw.len()!=n*128||k.len()!=n*512||v.len()!=n*512||qfull.len()!=n*12288||index_q.len()!=n*512{return Err(Error::InvalidQwenShape);}
        if [prior_pooled,prior_tail,prior_dead,raw,k,v,qfull,index_q].into_iter().any(|x|x.iter().any(|v|!v.is_finite())){return Err(Error::NonFiniteMmqOutput("QSA prompt input/prior"));}
        let gamma=self.weights(weights,ws)?;let output_bytes=n*(512*2+6144+CAP+4)*4;
        if self.context.allocated_bytes().checked_add(output_bytes+RESERVE).is_none_or(|x|x>self.context.budget_bytes())||self.context.memory_info()?.0<output_bytes+RESERVE{return Err(Error::BudgetExceeded);}
        let mut outputs:[Option<DeviceBuffer<'ctx>>;5]=std::array::from_fn(|_|None);
        let sizes=[n*512*4,n*512*4,n*6144*4,n*CAP*4,n*4*4];
        let operation=(||{for(i,size)in sizes.iter().enumerate(){outputs[i]=Some(self.context.allocate(*size)?);}Ok(())})();
        if let Err(primary)=operation{for b in outputs.into_iter().flatten(){let _=b.release();}return Err(primary);}
        let handles:[ffi::BufferHandle;5]=std::array::from_fn(|i|outputs[i].as_ref().and_then(|b|b.handle).expect("allocated exact owner"));
        let admission=(|| {
            for (i,b) in outputs.iter().enumerate(){let b=b.as_ref().ok_or(Error::ContextPoisoned)?;
                if !std::ptr::eq(b.context,self.context)||b.len()!=sizes[i]{return Err(Error::InvalidQwenShape);}
                handles[i].validate_projection_extent(sizes[i],4)?;ws.reject_alias(handles[i],sizes[i])?;
                for other in self.buffers.iter().flatten(){if handles[i].overlaps(sizes[i],other.handle.ok_or(Error::ContextPoisoned)?,other.len()){return Err(Error::OutputAliasesInput);}}
                for j in 0..i{if handles[i].overlaps(sizes[i],handles[j],sizes[j]){return Err(Error::OutputAliasesInput);}}
                for (j,g) in gamma.iter().enumerate(){if handles[i].overlaps(sizes[i],*g,if j<2{1024}else{512}){return Err(Error::OutputAliasesInput);}}
            }Ok(())
        })();if let Err(primary)=admission{for b in outputs.into_iter().flatten(){let _=b.release();}return Err(primary);}
        let operation=self.run(p0,t,prior_pooled,prior_tail,prior_dead,raw,k,v,qfull,index_q,gamma,handles,ws,decode);
        if let Err(primary)=operation{if self.context.is_poisoned(){std::mem::forget(outputs);}else{for b in outputs.into_iter().flatten(){let _=b.release();}}return Err(primary);}
        let state=self.final_state(p,n,prior_tail);
        match state{Ok(state)=>Ok(QsaPromptSelection{owner:self,outputs,t,p0,state}),Err(primary)=>{if self.context.is_poisoned(){std::mem::forget(outputs);}else{for b in outputs.into_iter().flatten(){let _=b.release();}}Err(primary)}}
    }
    #[allow(clippy::too_many_arguments)]
    fn run(&mut self,p0:u32,t:u32,pooled:&[f32],tail:&[f32],dead:&[f32],raw:&[f32],k:&[f32],v:&[f32],qfull:&[f32],iq:&[f32],
        gamma:[ffi::BufferHandle;4],out:[ffi::BufferHandle;5],ws:&mut NativeBatchWorkspace<'ctx>,decode:bool)->Result<()>{
        let n=t as usize;let p=p0 as usize;let end=p+n;let nb=end/4;
        if !pooled.is_empty(){self.upload(0,pooled)?;}
        // The current spare is genuine prior state even when this batch completes no block.
        let spare=encode(dead)?;let result=self.buffers[0].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(p/4*128*4,&spare);
        if result.is_err(){self.failed=true;}result?;
        self.upload(1,tail)?;self.upload(2,dead)?;
        for(i,x)in [(4,raw),(7,qfull),(8,iq)]{self.upload(i,x)?;}
        let mut steps=Vec::new();steps.try_reserve_exact(n*16).map_err(|_|Error::HostAllocation)?;
        for row in 0..n{let pos=p+row;for x in [pos,pos+1,(pos+1)/4,(pos+1).min(CAP)]{steps.extend((x as i32).to_le_bytes());}}
        let zero=vec![0u8;64];let mut flags=vec![0u8;64];let status=self.handle(10,64)?;let mut commands:Vec<(Launch,Arguments)>=Vec::new();commands.try_reserve_exact(32+4*n.div_ceil(256)).map_err(|_|Error::HostAllocation)?;
        let mut push=|shape,args|->Result<()>{commands.push((shape,Arguments::for_launch(shape,args)?));Ok(())};
        let theta=crate::qsa_index_ffi::theta();if !theta.is_finite()||theta<=0.0{return Err(Error::InvalidDriverValue("QSA theta"));}
        let mut decode_positions=Vec::new();
        let positions=if decode {
            decode_positions.try_reserve_exact(24*4).map_err(|_|Error::HostAllocation)?;
            for _ in 0..24{decode_positions.extend((p0 as i32).to_le_bytes());}
            let b=self.buffers[4].as_ref().ok_or(Error::ContextPoisoned)?;
            let full=self.handle(4,self.sizes[4])?;
            let h=full.checked_subspan(b.len(),self.sizes[4]-24*4,24*4)?;
            h.validate_projection_extent(24*4,4)?;
            if h.overlaps(24*4,self.handle(4,n*128*4)?,n*128*4){return Err(Error::OutputAliasesInput);}
            Some(h)
        }else{None};
        let raw_h=self.handle(4,n*128*4)?;let k_h=out[0];let iq_h=self.handle(8,n*512*4)?;let pooled_h=self.handle(0,self.sizes[0])?;let tail_h=self.handle(1,self.sizes[1])?;let dead_h=self.handle(2,self.sizes[2])?;
        if let Some(positions)=positions {
            push(Launch::DecodeRms(2),vec![A::Address(k_h),A::Address(gamma[1]),A::Address(k_h),A::I32(256),A::F32(1e-6)])?;
            push(Launch::DecodeRope(2),vec![A::Address(k_h),A::Address(k_h),A::I32(2),A::I32(256),A::F32(theta),A::Address(positions)])?;
        }else{
        push(Launch::Rms(t*2),vec![A::Address(k_h),A::Address(gamma[1]),A::I64(256),A::I64(256),A::F32(1e-6)])?;
        push(Launch::Rope(t*2),vec![A::Address(k_h),A::I64(2),A::I64(256),A::I64(512),A::I64(p0 as i64),A::F32(theta)])?;
        }
        push(Launch::Scan((n*512)as u32),vec![A::Address(k_h),A::I64((n*512)as i64),A::Address(status),A::U32(0)])?;
        push(Launch::Split((n*6144)as u32),vec![A::Address(self.handle(7,n*12288*4)?),A::Address(out[2]),A::I64(t as i64)])?;
        if let Some(positions)=positions {
            push(Launch::DecodeRms(24),vec![A::Address(out[2]),A::Address(gamma[0]),A::Address(out[2]),A::I32(256),A::F32(1e-6)])?;
            push(Launch::DecodeRope(24),vec![A::Address(out[2]),A::Address(out[2]),A::I32(24),A::I32(256),A::F32(theta),A::Address(positions)])?;
        }else{
        push(Launch::Rms(t*24),vec![A::Address(out[2]),A::Address(gamma[0]),A::I64(256),A::I64(256),A::F32(1e-6)])?;
        push(Launch::Rope(t*24),vec![A::Address(out[2]),A::I64(24),A::I64(256),A::I64(6144),A::I64(p0 as i64),A::F32(theta)])?;
        }
        push(Launch::Scan((n*6144)as u32),vec![A::Address(out[2]),A::I64((n*6144)as i64),A::Address(status),A::U32(1)])?;
        if let Some(positions)=positions {
            push(Launch::DecodeRms(4),vec![A::Address(iq_h),A::Address(gamma[2]),A::Address(iq_h),A::I32(128),A::F32(1e-6)])?;
            push(Launch::DecodeRope(4),vec![A::Address(iq_h),A::Address(iq_h),A::I32(4),A::I32(128),A::F32(theta),A::Address(positions)])?;
        }else{
        push(Launch::Rms(t*4),vec![A::Address(iq_h),A::Address(gamma[2]),A::I64(128),A::I64(128),A::F32(1e-6)])?;
        push(Launch::Rope(t*4),vec![A::Address(iq_h),A::I64(4),A::I64(128),A::I64(512),A::I64(p0 as i64),A::F32(theta)])?;
        }
        push(Launch::Scan((n*512)as u32),vec![A::Address(iq_h),A::I64((n*512)as i64),A::Address(status),A::U32(2)])?;
        if decode {
            push(Launch::DecodeAppend,vec![A::Address(raw_h),A::Address(out[4]),A::I32(0),A::Address(gamma[3]),A::F32(1e-6),A::Address(tail_h),A::Address(dead_h),A::Address(pooled_h),A::Address(self.handle(3,4)?),A::I32(crate::serving_context::geometry().cells() as i32),A::F32(theta)])?;
        } else {
        if p==0{push(Launch::First,vec![A::Address(raw_h),A::Address(gamma[3]),A::F32(1e-6),A::Address(dead_h),A::Address(pooled_h),A::F32(theta)])?;}
        let first=if p<=3{0}else{(p-3).div_ceil(4)};let hi=if end-1>=3{Some((end-4)/4)}else{None};
        if let Some(hi)=hi.filter(|hi|*hi>=first){push(Launch::Blocks((hi-first+1)as u32),vec![A::Address(raw_h),A::I64(t as i64),A::I64(p0 as i64),A::I32(0),A::Address(gamma[3]),A::F32(1e-6),A::Address(tail_h),A::Address(dead_h),A::Address(pooled_h),A::Address(self.handle(3,4)?),A::I64(first as i64),A::I64(hi as i64),A::F32(theta)])?;}
        push(Launch::Tail,vec![A::Address(raw_h),A::I64(t as i64),A::I64(p0 as i64),A::Address(tail_h)])?;
        }
        for (h,count) in [(pooled_h,(nb+1)*128),(tail_h,384),(dead_h,128)]{push(Launch::Scan(count as u32),vec![A::Address(h),A::I64(count as i64),A::Address(status),A::U32(3)])?;}
        // Original prompt selection reuses one 256-row score tile. Every
        // offset is checked against the actual whole producer allocation.
        let tile_rows=if decode {1}else{n.min(256)};
        let scores=self.handle(9,tile_rows*max_blocks()*4)?;
        for first_row in (0..n).step_by(256) {
            let count=(n-first_row).min(256);let ct=count as u32;
            let iq_tile=iq_h.checked_subspan(n*512*4,first_row*512*4,count*512*4)?;
            let steps_tile=out[4].checked_subspan(n*16,first_row*16,count*16)?;
            let ids_tile=out[3].checked_subspan(n*CAP*4,first_row*CAP*4,count*CAP*4)?;
            let tile_reach=(p+first_row+count)/4+1;
            if decode {
                push(Launch::DecodeScores,vec![A::Address(pooled_h),A::Address(dead_h),A::Address(iq_tile),A::Address(steps_tile),A::I32(1),A::I64(max_blocks() as i64),A::Address(scores)])?;
            } else {
                push(Launch::Tc{t:ct,reach:tile_reach as u32},vec![A::Address(pooled_h),A::Address(iq_tile),A::Address(steps_tile),A::I64(count as i64),A::I64(max_blocks() as i64),A::I64(tile_reach as i64),A::Address(scores)])?;
                push(Launch::ScoreTail(ct),vec![A::Address(dead_h),A::Address(iq_tile),A::Address(steps_tile),A::I64(max_blocks() as i64),A::Address(scores)])?;
            }
            push(Launch::ScoreScan((count*max_blocks())as u32),vec![A::Address(scores),A::Address(steps_tile),A::I32(count as i32),A::I64(max_blocks() as i64),A::Address(status),A::U32(4)])?;
            push(Launch::Topk(ct),vec![A::Address(scores),A::Address(steps_tile),A::I64(max_blocks() as i64),A::I64(CAP as i64),A::Address(ids_tile)])?;
        }
        push(Launch::Round((n*128)as u32),vec![A::Address(raw_h),A::I64((n*128)as i64)])?;
        push(Launch::Scan((n*128)as u32),vec![A::Address(raw_h),A::I64((n*128)as i64),A::Address(status),A::U32(5)])?;
        let k_bytes=encode(k)?;let v_bytes=encode(v)?;let context=self.context;let blas=ws.blas()?;let guard=match context.enter(){Ok(guard)=>guard,Err(error)=>{self.failed=true;ws.mark_failed();context.poison();context.retain_driver();return Err(error);}};
        let operation=(||{context.driver.api.copy_from(status,&zero)?;context.driver.api.copy_from(out[4],&steps)?;
            context.driver.api.copy_from(out[0],&k_bytes)?;context.driver.api.copy_from(out[1],&v_bytes)?;
            if let Some(positions)=positions{context.driver.api.copy_from(positions,&decode_positions)?;}
            // Pageable uploads/status have a real dependency before the nonblocking shared stream.
            context.driver.api.synchronize()?;let module=self.module.as_ref().ok_or(Error::ContextPoisoned)?;
            for(shape,args)in &mut commands{module.launch(*shape,blas.stream(),args)?;}Ok(())})();
        let sync=blas.synchronize();let read=if sync.is_ok(){context.driver.api.copy_to(status,&mut flags)}else{Ok(())};let pop=guard.finish();
        if operation.is_err()||sync.is_err()||read.is_err()||pop.is_err(){self.failed=true;ws.mark_failed();context.poison();context.retain_driver();
            std::mem::forget((commands,steps,zero,flags,k_bytes,v_bytes,decode_positions));return combine(combine(combine(operation,sync),read),pop);}
        combine(combine(combine(operation,sync),read),pop)?;
        for flag in flags.as_chunks::<4>().0{if u32::from_le_bytes(*flag)>1{self.failed=true;return Err(Error::InvalidDriverValue("QSA finite status"));}}
        if flags[24..].iter().any(|x|*x!=0){self.failed=true;return Err(Error::InvalidDriverValue("QSA unused status"));}
        if flags[..24].iter().any(|x|*x!=0){return Err(Error::NonFiniteMmqOutput("QSA prompt normalized/index/scores"));}
        let ids=self.read(out[3],n*CAP*4)?;
        for row in 0..n{let width=(p+row+1).min(CAP);let mut last=None;for i in 0..width{
            let at=(row*CAP+i)*4;let id=i32::from_le_bytes(ids[at..at+4].try_into().map_err(|_|Error::InvalidSize)?);
            if id<0||id as usize>p+row||last.is_some_and(|old|old>=id){return Err(Error::InvalidDriverValue("QSA selected IDs"));}last=Some(id);
        }}Ok(())
    }
    fn read(&mut self,h:ffi::BufferHandle,n:usize)->Result<Vec<u8>>{let mut bytes=Vec::new();bytes.try_reserve_exact(n).map_err(|_|Error::HostAllocation)?;bytes.resize(n,0);
        let g=self.context.enter().map_err(|error|{self.failed=true;self.context.poison();self.context.retain_driver();error})?;let copy=self.context.driver.api.copy_to(h,&mut bytes);let sync=self.context.driver.api.synchronize();let pop=g.finish();
        if copy.is_err()||sync.is_err()||pop.is_err(){self.failed=true;self.context.poison();self.context.retain_driver();std::mem::forget(bytes);return combine(combine(copy,sync),pop).map(|()|unreachable!("failed readback remains primary"));}
        combine(combine(copy,sync),pop)?;Ok(bytes)}
    fn final_state(&mut self,p0:usize,t:usize,initial_tail:&[f32])->Result<QsaPromptIndexState>{let end=p0+t;let sizes=[(end/4+1)*128*4,384*4,128*4];let mut values:Vec<Box<[f32]>>=Vec::new();values.try_reserve_exact(3).map_err(|_|Error::HostAllocation)?;
        for(i,size)in sizes.into_iter().enumerate(){let bytes=self.read(self.handle(i,size)?,size)?;let mut v=Vec::new();v.try_reserve_exact(size/4).map_err(|_|Error::HostAllocation)?;v.extend(bytes.as_chunks::<4>().0.iter().map(|x|f32::from_le_bytes(*x)));if v.iter().any(|x|!x.is_finite()){return Err(Error::NonFiniteMmqOutput("QSA final index"));}values.push(v.into_boxed_slice());}
        let bytes=self.read(self.handle(4,t*128*4)?,t*128*4)?;
        let mut rounded=Vec::new();rounded.try_reserve_exact(t*128).map_err(|_|Error::HostAllocation)?;
        rounded.extend(bytes.as_chunks::<4>().0.iter().map(|x|f32::from_le_bytes(*x)));
        if rounded.iter().any(|x|!x.is_finite()){return Err(Error::NonFiniteMmqOutput("QSA rounded index rows"));}
        let mut old_tail=[0.0;384];old_tail.copy_from_slice(initial_tail);
        Ok(QsaPromptIndexState{end:end as u32,p0:p0 as u32,t:t as u32,initial_tail:old_tail,rounded:rounded.into_boxed_slice(),pooled:values.remove(0),tail:values.remove(0),dead:values.remove(0)})}
    pub fn close(mut self)->Result<()>{self.close_inner()}
    fn close_inner(&mut self)->Result<()>{let mut result=Ok(());self.failed=true;
        if let Some(m)=self.late.take(){let close=if self.context.is_poisoned(){std::mem::forget(m);Err(Error::ContextPoisoned)}else{match self.context.enter(){Ok(g)=>combine(m.close(),g.finish()),Err(e)=>{std::mem::forget(m);Err(e)}}};result=combine(result,close);}
        if let Some(m)=self.module.take(){let close=if self.context.is_poisoned(){std::mem::forget(m);Err(Error::ContextPoisoned)}else{match self.context.enter(){Ok(g)=>combine(m.close(),g.finish()),Err(e)=>{std::mem::forget(m);Err(e)}}};result=combine(result,close);}
        for b in &mut self.buffers{if let Some(b)=b.take(){let close=if self.context.is_poisoned(){std::mem::forget(b);Err(Error::ContextPoisoned)}else{b.release()};result=combine(result,close);}}
        if result.is_err(){self.context.poison();self.context.retain_driver();}result}
}
impl Drop for QsaPromptIndexWorkspace<'_>{fn drop(&mut self){let _=self.close_inner();}}
pub struct QsaPromptIndexState{end:u32,p0:u32,t:u32,initial_tail:[f32;384],rounded:Box<[f32]>,pooled:Box<[f32]>,tail:Box<[f32]>,dead:Box<[f32]>}
pub struct QsaPromptIndexPrefix<'state>{state:&'state QsaPromptIndexState,end:u32,tail:[f32;384]}
impl QsaPromptIndexPrefix<'_>{pub fn end_position(&self)->u32{self.end}pub fn pooled(&self)->&[f32]{&self.state.pooled[..self.end as usize/4*128]}pub fn tail(&self)->&[f32]{&self.tail}pub fn dead(&self)->&[f32]{&self.state.dead}}
impl QsaPromptIndexState{
    pub fn completed_prefix(&self,rows:u32)->Result<QsaPromptIndexPrefix<'_>>{
        if rows==0||rows>self.t{return Err(Error::InvalidQwenShape);}let mut tail=self.initial_tail;
        for row in 0..rows as usize{let slot=(self.p0 as usize+row)%4;if slot<3{tail[slot*128..(slot+1)*128].copy_from_slice(&self.rounded[row*128..(row+1)*128]);}}
        Ok(QsaPromptIndexPrefix{state:self,end:self.p0+rows,tail})
    }
    pub fn end_position(&self)->u32{self.end}pub fn pooled(&self)->&[f32]{&self.pooled}pub fn tail(&self)->&[f32]{&self.tail}pub fn dead(&self)->&[f32]{&self.dead}}
pub struct QsaPromptSelection<'lease,'ctx>{owner:&'lease mut QsaPromptIndexWorkspace<'ctx>,outputs:[Option<DeviceBuffer<'ctx>>;5],t:u32,p0:u32,state:QsaPromptIndexState}
impl QsaPromptSelection<'_, '_>{
    pub fn rows(&self)->u32{self.t}pub fn first_position(&self)->u32{self.p0}pub fn final_index(&self)->&QsaPromptIndexState{&self.state}
    pub fn with_completed_buffers<T>(&self,f:impl FnOnce(&DeviceBuffer<'_>,&DeviceBuffer<'_>,&DeviceBuffer<'_>)->Result<T>)->Result<T>{if self.owner.is_failed(){return Err(Error::ContextPoisoned);}f(self.outputs[2].as_ref().ok_or(Error::ContextPoisoned)?,self.outputs[3].as_ref().ok_or(Error::ContextPoisoned)?,self.outputs[4].as_ref().ok_or(Error::ContextPoisoned)?)}
    pub fn with_completed_kv<T>(&self,f:impl FnOnce(&DeviceBuffer<'_>,&DeviceBuffer<'_>)->Result<T>)->Result<T>{if self.owner.is_failed(){return Err(Error::ContextPoisoned);}f(self.outputs[0].as_ref().ok_or(Error::ContextPoisoned)?,self.outputs[1].as_ref().ok_or(Error::ContextPoisoned)?)}
}
impl QsaPromptSelection<'_, '_>{
    pub fn close(mut self)->Result<()>{self.close_inner()}
    fn close_inner(&mut self)->Result<()>{let mut result=Ok(());for b in &mut self.outputs{if let Some(b)=b.take(){let close=if self.owner.context.is_poisoned(){std::mem::forget(b);Err(Error::ContextPoisoned)}else{b.release()};if close.is_err(){self.owner.failed=true;self.owner.context.poison();self.owner.context.retain_driver();}result=combine(result,close);}}result}
}
impl Drop for QsaPromptSelection<'_, '_>{fn drop(&mut self){let _=self.close_inner();}}

#[path = "qsa_prompt_device_index.rs"]
mod device_index;

#[path = "qsa_prompt_device.rs"]
mod prompt_device;
pub use prompt_device::{OriginalQsaPromptDevice,OriginalQsaDeviceSelection,OriginalQsaPromptWeights};
pub(crate) use prompt_device::kv_stage_spans_of;

#[path="qsa_resident_index.rs"]
mod resident_index;
pub use resident_index::{OriginalQsaResidentIndex,OriginalQsaIndexCheckpoint,OriginalQsaIndexBatch};
#[path="qsa_resident_index_program.rs"]
mod resident_program;

#[path="qsa_resident_transfer.rs"]
#[allow(unsafe_code)]
pub(crate) mod resident_transfer;

pub use prompt_device::{OriginalQsaResidentSelection,OriginalQsaResidentPromptDevice};
#[path="qsa_resident_scalar_index.rs"]
mod resident_scalar_index;
pub use resident_scalar_index::{OriginalQsaResidentScalarIndex,OriginalQsaResidentScalarSelection};

#[cfg(all(feature="cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width="64"))]
pub use resident_index::verification_commit::{OriginalVerifyQsaJournal,OriginalVerifyRope};
