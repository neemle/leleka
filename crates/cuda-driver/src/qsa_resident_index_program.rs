//! Same literal index program over real resident image; no prior upload,
//! host final image, raw FP16 round, or selected-ID payload readback.
use super::*;
impl<'ctx> QsaPromptIndexWorkspace<'ctx>{
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_resident_arena(&mut self,p0:u32,t:u32,raw_h:ffi::BufferHandle,qfull_h:ffi::BufferHandle,iq_h:ffi::BufferHandle,
        gamma:[ffi::BufferHandle;4],out:[ffi::BufferHandle;5],ws:&mut NativeBatchWorkspace<'ctx>,decode:bool)->Result<()>{
        let n=t as usize;let p=p0 as usize;let end=p+n;let nb=end/4;
        let mut steps=Vec::new();steps.try_reserve_exact(n*16).map_err(|_|Error::HostAllocation)?;
        for row in 0..n{let pos=p+row;for x in [pos,pos+1,(pos+1)/4,(pos+1).min(CAP)]{steps.extend((x as i32).to_le_bytes());}}
        let zero=vec![0u8;64];let mut flags=vec![0u8;64];let status=self.handle(10,64)?;let mut commands:Vec<(Launch,Arguments)>=Vec::new();commands.try_reserve_exact(32+4*n.div_ceil(256)).map_err(|_|Error::HostAllocation)?;
        // (position in `commands` it runs before, grid, qsa_late entry, arguments)
        let mut late:Vec<(usize,u32,usize,u32,crate::ple_batch_ffi::KernelArguments)>=Vec::new();
        let fast_select=!decode&&crate::qsa_late::usable(self.context);
        let pushed=std::cell::Cell::new(0usize);
        let mut push=|shape,args|->Result<()>{commands.push((shape,Arguments::for_launch(shape,args)?));pushed.set(pushed.get()+1);Ok(())};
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
        let k_h=out[0];let pooled_h=self.handle(0,self.sizes[0])?;let tail_h=self.handle(1,self.sizes[1])?;let dead_h=self.handle(2,self.sizes[2])?;
        if let Some(positions)=positions {
            push(Launch::DecodeRms(2),vec![A::Address(k_h),A::Address(gamma[1]),A::Address(k_h),A::I32(256),A::F32(1e-6)])?;
            push(Launch::DecodeRope(2),vec![A::Address(k_h),A::Address(k_h),A::I32(2),A::I32(256),A::F32(theta),A::Address(positions)])?;
        }else{
        push(Launch::Rms(t*2),vec![A::Address(k_h),A::Address(gamma[1]),A::I64(256),A::I64(256),A::F32(1e-6)])?;
        push(Launch::Rope(t*2),vec![A::Address(k_h),A::I64(2),A::I64(256),A::I64(512),A::I64(p0 as i64),A::F32(theta)])?;
        }
        push(Launch::Scan((n*512)as u32),vec![A::Address(k_h),A::I64((n*512)as i64),A::Address(status),A::U32(0)])?;
        push(Launch::Split((n*6144)as u32),vec![A::Address(qfull_h),A::Address(out[2]),A::I64(t as i64)])?;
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
            if fast_select&&!decode{
                // qsa_late.cu: the same flag over the blocks the tile can hold, and the same ids from coalesced reads
                late.push((pushed.get(),(count*tile_reach).div_ceil(256)as u32,crate::qsa_late::SCORE_SCAN_FAST,256,crate::ple_batch_ffi::KernelArguments::new(vec![
                    crate::ple_batch_ffi::BatchArg::Address(scores),crate::ple_batch_ffi::BatchArg::Address(steps_tile),crate::ple_batch_ffi::BatchArg::I32(count as i32),
                    crate::ple_batch_ffi::BatchArg::I64(max_blocks() as i64),crate::ple_batch_ffi::BatchArg::I64(tile_reach as i64),crate::ple_batch_ffi::BatchArg::Address(status),crate::ple_batch_ffi::BatchArg::U32(4)])));
                let(topk_entry,topk_block)=crate::qsa_late::topk_entry(tile_reach);
                late.push((pushed.get(),ct,topk_entry,topk_block,crate::ple_batch_ffi::KernelArguments::new(vec![
                    crate::ple_batch_ffi::BatchArg::Address(scores),crate::ple_batch_ffi::BatchArg::Address(steps_tile),crate::ple_batch_ffi::BatchArg::I64(max_blocks() as i64),
                    crate::ple_batch_ffi::BatchArg::I64(CAP as i64),crate::ple_batch_ffi::BatchArg::Address(ids_tile)])));
            }else{
            push(Launch::ScoreScan((count*max_blocks())as u32),vec![A::Address(scores),A::Address(steps_tile),A::I32(count as i32),A::I64(max_blocks() as i64),A::Address(status),A::U32(4)])?;
            push(Launch::Topk(ct),vec![A::Address(scores),A::Address(steps_tile),A::I64(max_blocks() as i64),A::I64(CAP as i64),A::Address(ids_tile)])?;
            }
        }
        push(Launch::Scan((n*128)as u32),vec![A::Address(raw_h),A::I64((n*128)as i64),A::Address(status),A::U32(5)])?;
        let context=self.context;let guard=match context.enter(){Ok(guard)=>guard,Err(error)=>{self.failed=true;ws.mark_failed();context.poison();context.retain_driver();return Err(error);}};let blas=ws.blas()?;
        let operation=(||{context.driver.api.copy_from(status,&zero)?;context.driver.api.copy_from(out[4],&steps)?;
            if let Some(positions)=positions{context.driver.api.copy_from(positions,&decode_positions)?;}
            // Pageable uploads/status have a real dependency before the nonblocking shared stream.
            context.driver.api.synchronize()?;
            // LELEKA_PREFILL_PROFILE_SYNC: every launch drained on its own and charged to its kind (qsa-index#kind)
            let timed=crate::command_profile::enabled();
            if !late.is_empty()&&self.late.is_none(){self.late=Some(crate::ple_batch_ffi::KernelModule::load(crate::qsa_late::PTX,crate::qsa_late::ENTRIES)?);}
            let module=self.module.as_ref().ok_or(Error::ContextPoisoned)?;
            let mut next=0usize;
            let mut run_late=|upto:usize,late:&mut Vec<(usize,u32,usize,u32,crate::ple_batch_ffi::KernelArguments)>,next:&mut usize|->Result<()>{
                while *next<late.len()&&late[*next].0<=upto{let started=std::time::Instant::now();let(_,grid,entry,block,args)=&mut late[*next];
                    self.late.as_ref().ok_or(Error::ContextPoisoned)?.launch(*entry,*grid,*block,blas.stream(),args)?;
                    if timed{blas.synchronize()?;let topk=*entry!=crate::qsa_late::SCORE_SCAN_FAST;crate::command_profile::add("qsa-index",if topk{22}else{21},if *entry==crate::qsa_late::TOPK_WIDE{"topk (wide)"}else if topk{"topk (fast)"}else{"score scan (fast)"},started.elapsed());}
                    *next+=1;}Ok(())};
            for(i,(shape,args))in commands.iter_mut().enumerate(){run_late(i,&mut late,&mut next)?;let started=std::time::Instant::now();module.launch(*shape,blas.stream(),args)?;
                if timed{blas.synchronize()?;let(i,l)=launch_label(shape);crate::command_profile::add("qsa-index",i,l,started.elapsed());}}
            run_late(usize::MAX,&mut late,&mut next)?;Ok(())})();
        let sync=blas.synchronize();let read=if sync.is_ok(){context.driver.api.copy_to(status,&mut flags)}else{Ok(())};let pop=guard.finish();
        if operation.is_err()||sync.is_err()||read.is_err()||pop.is_err(){self.failed=true;ws.mark_failed();context.poison();context.retain_driver();
            std::mem::forget((commands,steps,zero,flags,decode_positions));return combine(combine(combine(operation,sync),read),pop);}
        combine(combine(combine(operation,sync),read),pop)?;
        for flag in flags.as_chunks::<4>().0{if u32::from_le_bytes(*flag)>1{self.failed=true;return Err(Error::InvalidDriverValue("QSA finite status"));}}
        if flags[24..].iter().any(|x|*x!=0){self.failed=true;return Err(Error::InvalidDriverValue("QSA unused status"));}
        if flags[..24].iter().any(|x|*x!=0){return Err(Error::NonFiniteMmqOutput("QSA prompt normalized/index/scores"));}
        Ok(())
    }
}
impl<'ctx> QsaPromptIndexWorkspace<'ctx>{
    pub(super) fn replay_resident_prefix(&mut self,p0:usize,t:usize,raw:ffi::BufferHandle,gamma:ffi::BufferHandle,ws:&mut NativeBatchWorkspace<'ctx>)->Result<()>{
        if !(1..=8192).contains(&t)||p0.checked_add(t).is_none_or(|x|x>crate::serving_context::geometry().cells()){return Err(Error::InvalidQwenShape)}
        ws.validate_context(self.context)?;raw.validate_projection_extent(t*512,4)?;gamma.validate_projection_extent(512,4)?;
        let status=self.handle(10,64)?;let pooled=self.handle(0,self.sizes[0])?;let tail=self.handle(1,1536)?;let dead=self.handle(2,512)?;let bp=self.handle(3,4)?;
        let mut steps=Vec::new();steps.try_reserve_exact(t*16).map_err(|_|Error::HostAllocation)?;
        for row in 0..t{let p=p0+row;for x in [p,p+1,(p+1)/4,(p+1).min(CAP)]{steps.extend((x as i32).to_le_bytes());}}
        let mut step=self.context.allocate(t*16)?;step.copy_from(&steps)?;let sh=step.handle.ok_or(Error::ContextPoisoned)?;
        let mut commands=Vec::new();commands.try_reserve_exact(t*4).map_err(|_|Error::HostAllocation)?;let theta=crate::qsa_index_ffi::theta();
        if !theta.is_finite()||theta<=0.0{return Err(Error::InvalidDriverValue("QSA theta"))}
        for row in 0..t{let p=p0+row;let key=raw.checked_subspan(t*512,row*512,512)?;let pos=sh.checked_subspan(t*16,row*16,4)?;
            commands.push((Launch::DecodeAppend,Arguments::for_launch(Launch::DecodeAppend,vec![A::Address(key),A::Address(pos),A::I32(0),A::Address(gamma),A::F32(1e-6),A::Address(tail),A::Address(dead),A::Address(pooled),A::Address(bp),A::I32(crate::serving_context::geometry().cells() as i32),A::F32(theta)])?));
            for(h,n)in[(pooled,((p+1)/4+1)*128),(tail,384),(dead,128)]{commands.push((Launch::Scan(n as u32),Arguments::new(vec![A::Address(h),A::I64(n as i64),A::Address(status),A::U32(0)])?));}
        }
        let c=self.context;let g=c.enter().map_err(|e|{self.failed=true;ws.mark_failed();c.poison();c.retain_driver();e})?;let blas=ws.blas()?;
        let zero=[0u8;64];let mut flags=[0u8;64];
        let op=(||->Result<()>{c.driver.api.copy_from(status,&zero)?;c.driver.api.synchronize()?;for(shape,args)in &mut commands{self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(*shape,blas.stream(),args)?;}Ok(())})();
        let sync=blas.synchronize();let read=if sync.is_ok(){c.driver.api.copy_to(status,&mut flags)}else{Ok(())};let pop=g.finish();
        if op.is_err()||sync.is_err()||read.is_err()||pop.is_err(){self.failed=true;ws.mark_failed();c.poison();c.retain_driver();if sync.is_err()||pop.is_err(){std::mem::forget((commands,step));}return combine(combine(combine(op,sync),read),pop)}
        if flags[4..].iter().any(|x|*x!=0)||u32::from_le_bytes(flags[..4].try_into().map_err(|_|Error::InvalidSize)?)>1{self.failed=true;c.poison();c.retain_driver();return Err(Error::InvalidDriverValue("QSA replay finite flags"))}
        if flags[0]!=0{return Err(Error::NonFiniteMmqOutput("QSA accepted index replay"))}Ok(())
    }
}

fn launch_label(launch:&Launch)->(usize,&'static str){match launch{
    Launch::First=>(1,"first"),Launch::Blocks(_)=>(2,"blocks (pool)"),Launch::Tail=>(3,"tail"),Launch::Rms(_)=>(4,"rms"),Launch::Rope(_)=>(5,"rope"),
    Launch::Split(_)=>(6,"split"),Launch::Scan(_)=>(7,"finite scan"),Launch::ScoreScan(_)=>(8,"score scan"),Launch::Round(_)=>(9,"round"),
    Launch::Tc{..}=>(10,"tc scores"),Launch::ScoreTail(_)=>(11,"score tail"),Launch::Topk(_)=>(12,"topk"),
    Launch::DecodeAppend=>(13,"decode append"),Launch::DecodeScores=>(14,"decode scores"),Launch::DecodeRms(_)=>(15,"decode rms"),Launch::DecodeRope(_)=>(16,"decode rope")}}
