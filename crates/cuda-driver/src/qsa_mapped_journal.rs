//! Original positional mapped KV is one authoritative initialized-address owner.
//! Prefix checkpoints are coverage, not byte copies or finite certificates.
use super::*;
use std::cell::Cell;
use crate::OriginalDeviceGrRead;
struct Coverage{end:Cell<usize>}
#[derive(Clone)]
pub struct OriginalQsaMappedPrefix{origin:QsaKvOwnerId,epoch:u64,coverage:Rc<Coverage>,end:usize}
impl OriginalQsaMappedPrefix{pub fn next_position(&self)->usize{self.end}pub fn owner_id(&self)->QsaKvOwnerId{self.origin.clone()}pub fn validate_retained(&self)->Result<()>{if self.end>crate::serving_context::geometry().cells()||self.end>self.coverage.end.get(){return Err(Error::InvalidQwenShape)}Ok(())}}
pub struct OriginalQsaMappedAppend{first:usize,rows:usize,final_prefix:OriginalQsaMappedPrefix}
impl OriginalQsaMappedAppend{
 pub fn rows(&self)->usize{self.rows}pub fn first_position(&self)->usize{self.first}
 pub fn prefix_after(&self,row:usize)->Result<OriginalQsaMappedPrefix>{if row>=self.rows{return Err(Error::InvalidQwenShape)}let end=self.first+row+1;if end>self.final_prefix.coverage.end.get(){return Err(Error::InvalidQwenShape)}Ok(OriginalQsaMappedPrefix{end,..self.final_prefix.clone()})}
 pub fn final_prefix(&self)->&OriginalQsaMappedPrefix{&self.final_prefix}
}
pub struct OriginalQsaMappedJournal<'ctx>{owner:QsaPromptKv<'ctx>,epoch:u64,coverage:Rc<Coverage>,end:usize,stage_table:Option<u64>,stage_addresses:Option<[u64;4]>,resolver_ready:bool,failed:bool}
impl<'ctx> QsaPromptKv<'ctx>{
 /// Actual fresh owner only. Existing immutable snapshot APIs are not silently
 /// promoted to resident storage, nor used after this consuming handoff.
 pub fn into_original_mapped_journal(self)->Result<OriginalQsaMappedJournal<'ctx>>{self.validate()?;if self.current.is_some()||self.mapped_current.is_some(){return Err(Error::InvalidQwenShape)}Ok(OriginalQsaMappedJournal{owner:self,epoch:0,coverage:Rc::new(Coverage{end:Cell::new(0)}),end:0,stage_table:None,stage_addresses:None,resolver_ready:false,failed:false})}
}
impl<'ctx> OriginalQsaMappedJournal<'ctx>{
 pub fn owner_id(&self)->QsaKvOwnerId{self.owner.owner_id()}
 pub fn allocated_bytes(&self)->usize{self.owner.allocated_bytes()}
 pub fn mapped_host_bytes(&self)->usize{self.owner.pinned_host_bytes()}
 pub fn next_position(&self)->usize{self.end}
 pub fn is_failed(&self)->bool{self.failed||self.owner.is_failed()}
 pub fn validate_context(&self,c:&Context<'_>)->Result<()>{self.owner.validate_context(c)?;if self.is_failed(){return Err(Error::ContextPoisoned)}Ok(())}
 pub fn empty_prefix(&self)->Result<OriginalQsaMappedPrefix>{self.validate_context(self.owner.context)?;if self.end!=0{return Err(Error::InvalidQwenShape)}Ok(self.prefix())}
 fn prefix(&self)->OriginalQsaMappedPrefix{OriginalQsaMappedPrefix{origin:self.owner.owner_id(),epoch:self.epoch,coverage:self.coverage.clone(),end:self.end}}
 /// The prefix currently reachable through this journal (its committed end), for session lineage after a
 /// verifier accepted-prefix commit. The journal is the sole authority; this mints no append or copy.
 pub fn current_prefix(&self)->Result<OriginalQsaMappedPrefix>{self.validate_context(self.owner.context)?;Ok(self.prefix())}
 pub fn validate_prefix(&self,p:&OriginalQsaMappedPrefix)->Result<()>{self.validate_context(self.owner.context)?;if !p.origin.same_owner(&self.owner.owner_id())||p.epoch!=self.epoch||p.end>p.coverage.end.get()||p.end>self.end||p.end>crate::serving_context::geometry().cells(){return Err(Error::InvalidQwenShape)}Ok(())}
 pub fn rollback(&mut self,w:&mut NativeBatchWorkspace<'ctx>,p:&OriginalQsaMappedPrefix)->Result<()>{self.validate_prefix(p)?;w.validate_context(self.owner.context)?;
  // Every producer has drained before coverage changes. Positional rejected
  // cells remain initialized but become unreachable through genuine bounds.
  self.owner.context.synchronize().map_err(|e|{self.failed=true;e})?;
  // Original commit/rewind changes reachable end only. Future cached cells
  // are excluded by the actual prefix bound; the next real append rewrites
  // its exact cell in both mapped and resident pools. No extra clock reset.
  self.coverage.end.set(self.coverage.end.get().min(p.end));self.coverage=Rc::new(Coverage{end:Cell::new(p.end)});self.end=p.end;Ok(())
 }
 pub fn accept_prefix(&mut self,w:&mut NativeBatchWorkspace<'ctx>,batch:&OriginalQsaMappedAppend,accepted:usize)->Result<OriginalQsaMappedPrefix>{
  if accepted>batch.rows||self.end!=batch.first+batch.rows{return Err(Error::InvalidQwenShape)}self.validate_prefix(&batch.final_prefix)?;
  let p=OriginalQsaMappedPrefix{end:batch.first+accepted,..batch.final_prefix.clone()};self.rollback(w,&p)?;Ok(self.prefix())
 }
 pub fn reset(&mut self,w:&mut NativeBatchWorkspace<'ctx>)->Result<OriginalQsaMappedPrefix>{self.validate_context(self.owner.context)?;let epoch=self.epoch.checked_add(1).ok_or(Error::InvalidQwenShape)?;w.validate_context(self.owner.context)?;
  self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(w,self.owner.pools.table()?)?;self.coverage.end.set(0);self.coverage=Rc::new(Coverage{end:Cell::new(0)});self.epoch=epoch;self.end=0;self.stage_table=None;self.stage_addresses=None;self.resolver_ready=true;Ok(self.prefix())
 }
 /// Host publication of the K/V rows a verifier window appended on the GPU (`mtp_original_append` writes the resident pool and
 /// the host copy per row): the reachable end moves from `position` to `position + keep`. Rows past `keep` stay initialised but
 /// unreachable, as after `rollback`. Only the accepted-prefix commit calls this, after its commit graph drained.
 pub(crate) fn publish_window_rows(&mut self,position:usize,keep:usize)->Result<()>{
  self.validate_context(self.owner.context)?;
  let end=position.checked_add(keep).ok_or(Error::InvalidSize)?;
  if keep==0||self.end!=position||end>crate::serving_context::geometry().cells(){return Err(Error::InvalidQwenShape)}
  self.end=end;self.coverage.end.set(end);Ok(())
 }
 pub(crate) fn reject_span(&self,h:crate::ffi::BufferHandle,n:usize)->Result<()>{self.owner.reject_original_span(h,n)}
 pub(crate) fn completed_addresses(&self,stage:&OriginalQsaResidentTransport<'ctx>,p:&OriginalQsaMappedPrefix,inputs:&crate::qsa_prompt_index::OriginalQsaResidentSelection<'_, '_, '_, '_, '_, 'ctx>)->Result<([u64;4],u64,usize)>{self.validate_prefix(p)?;stage.validate(self.owner.context)?;let table=stage.table()?;if self.stage_table!=Some(table)||self.stage_addresses!=Some(inputs.kv_stage_spans(self.owner.context)?.map(|h|h.qwen_address())){return Err(Error::InvalidQwenShape)}Ok((inputs.kv_stage_spans(self.owner.context)?.map(|h|h.qwen_address()),table,p.end))}
 pub fn close(self)->Result<()>{self.owner.close()}
    /// Start the KV prefix copy of the layer that is about to run on a side stream (`LELEKA_PREFILL_QSA_PREFETCH`, see `OriginalQsaResidentTransport::begin_prefix`):
    /// the same copy `append_resident_arena` makes, from the same host mirror into the same stage spans, started before the layer's projections and indexer.
    /// Nothing changes when the switch is off. `read` is the layer's read lease; `prior` the prefix `append_resident_arena` will be given.
    pub fn begin_stage_prefix(&self,workspace:&mut NativeBatchWorkspace<'ctx>,stage:&mut OriginalQsaResidentTransport<'ctx>,prior:&OriginalQsaMappedPrefix,read:&OriginalDeviceGrRead<'_,'_,'ctx>)->Result<()>{
        if !OriginalQsaResidentTransport::prefetch_enabled(){return Ok(())}
        self.validate_prefix(prior)?;stage.validate(self.owner.context)?;workspace.validate_context(self.owner.context)?;
        if !read.context_matches(self.owner.context){return Err(Error::ContextMismatch)}
        if prior.end!=self.end{return Err(Error::InvalidQwenShape)}
        let stage_spans=crate::qsa_prompt_index::kv_stage_spans_of(read,read.rows())?;
        for(i,h)in stage_spans.iter().enumerate(){self.owner.reject_original_span(*h,stage_runs()?[i])?;}
        let hp=self.owner.host_addresses()?;
        stage.begin_prefix(workspace,hp,stage_spans,prior.end.div_ceil(4))
    }
    pub(crate) fn append_resident_arena(&mut self,workspace:&mut NativeBatchWorkspace<'ctx>,stage:&mut OriginalQsaResidentTransport<'ctx>,prior:&OriginalQsaMappedPrefix,inputs:&crate::qsa_prompt_index::OriginalQsaResidentSelection<'_, '_, '_, '_, '_, 'ctx>)->Result<OriginalQsaMappedAppend>{
        let t=inputs.rows();if inputs.first_position()!=prior.next_position(){return Err(Error::InvalidQwenShape)}
        self.validate_prefix(prior)?;
        stage.validate(self.owner.context)?;
        workspace.validate_context(self.owner.context)?;
        if !(1..=8192).contains(&t)
            || prior
                .end
                .checked_add(t)
                .is_none_or(|n| n > crate::serving_context::geometry().cells())
        {
            return Err(Error::InvalidQwenShape);
        }
        let end = prior.end + t;
        let (kh,vh)=inputs.kv_spans(self.owner.context)?;
        let (k,v)=(kh.qwen_address(),vh.qwen_address());
        self.owner.reject_original_span(kh,t*512*4)?;
        self.owner.reject_original_span(vh,t*512*4)?;
        stage.reject_span(kh,t*512*4)?;
        stage.reject_span(vh,t*512*4)?;
        workspace.reject_alias(kh,t*512*4)?;workspace.reject_alias(vh,t*512*4)?;
        if prior.end!=self.end{return Err(Error::InvalidQwenShape)}
        let table=stage.table()?;
        if self.stage_table.is_some_and(|old|old!=table){return Err(Error::InvalidQwenShape)}
        // Whole original mapped storage/staging has fixed addresses. Only new
        // cells are written; preceding prefix bytes remain actual owners.
        let status = stage.status()?;
        status.copy_from(&[0; 4])?;
        let sa = checked(self.owner.context, status, 4)?;
        let rp = self.owner.pools.addresses()?;
        let sp = inputs.kv_stage_spans(self.owner.context)?.map(|h|h.qwen_address());
        if !self.resolver_ready{self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(workspace,self.owner.pools.table()?)?;self.resolver_ready=true;}
        let hp = self.owner.host_addresses()?;
        // Original kv_stage_from_host: shared arena stage belongs to another
        // layer/chunk until the authoritative real mapped prefix is copied.
        let stage_spans=inputs.kv_stage_spans(self.owner.context)?;
        for(i,h)in stage_spans.iter().enumerate(){self.owner.reject_original_span(*h,stage_runs()?[i])?;}
        let timed=crate::command_profile::enabled();let started=std::time::Instant::now();
        stage.copy_prefix(workspace,hp,stage_spans,prior.end.div_ceil(4))?;
        if timed{crate::command_profile::add("qsa-kv",1,"stage copy_prefix (host -> arena stage)",started.elapsed());}
        let started=std::time::Instant::now();
        let guard = Arguments::new(vec![
            Arg::U64(k),
            Arg::U64(v),
            Arg::I32((t * 512) as i32),
            Arg::U64(sa),
        ])?;
        stage.run(
            workspace,
            0,
            [(t * 512).div_ceil(256) as u32, 1, 1],
            256,
            guard,
        )?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        let args = Arguments::new(vec![
            Arg::U64(k),
            Arg::U64(v),
            Arg::I64(prior.end as i64),
            Arg::U64(self.owner.pools.table()?),
            Arg::I64(4),
            Arg::U64(rp[0]),
            Arg::U64(rp[1]),
            Arg::U64(rp[2]),
            Arg::U64(rp[3]),
            Arg::U64(sp[0]),
            Arg::U64(sp[1]),
            Arg::U64(sp[2]),
            Arg::U64(sp[3]),
            Arg::U64(hp[0]),
            Arg::U64(hp[1]),
            Arg::U64(hp[2]),
            Arg::U64(hp[3]),
        ])?;
        let scales = Arguments::new(vec![
            Arg::U64(sp[2]),
            Arg::U64(sp[3]),
            Arg::I32(prior.end as i32),
            Arg::I32(end as i32),
            Arg::U64(sa),
        ])?;
        
        self.owner.current = None;
        self.owner.mapped_current = None;
        stage.run(workspace, 1, [t as u32, 2, 8], 64, args)?;
        stage.run(workspace, 2, [1, 1, 1], 256, scales)?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        if timed{crate::command_profile::add("qsa-kv",2,"append kernels (quantize, write, scales)",started.elapsed());}
        self.end=end;self.coverage.end.set(end);self.stage_table=Some(table);self.stage_addresses=Some(sp);
        Ok(OriginalQsaMappedAppend{first:prior.end,rows:t,final_prefix:self.prefix()})
    }
}

impl<'ctx> OriginalQsaMappedJournal<'ctx>{
 /// Fixed device addresses the captured verifier window binds for this layer's streamed INT8 KV:
 /// (resident pools `[k_q, v_q, k_scale, v_scale]`, page table, host copy `[k_q, v_q, k_scale, v_scale]`,
 /// resolver `[table, slot_block, slot_stamp, slot_ref, ctl, miss_block, miss_slot]`, resident page count).
 /// Read only: no coverage, epoch or resolver state changes.
 pub(crate) fn window_kv_addresses(&self)->Result<([u64;4],u64,[u64;4],[u64;7],usize)>{
  self.validate_context(self.owner.context)?;
  // The captured window launches the resolver against these slots: it must have been reset (zeroed
  // page table / slot stamps) by an owner call first, exactly like the prompt paths do lazily.
  if !self.resolver_ready{return Err(Error::InvalidDriverValue("Original verifier producer unavailable: qsa_resolve: the streamed KV resolver was not initialised (reset) before the window capture"))}
  let table=self.owner.pools.table()?;
  let r=self.owner.resolver.as_ref().ok_or(Error::ContextPoisoned)?;let resolver=r.window_addresses(table)?;
  Ok((self.owner.pools.addresses()?,table,self.owner.host_addresses()?,resolver,r.n_slots()))
 }
 /// Initialise the streamed-KV resolver if no owner call has done so yet, exactly as the first prompt append
 /// does lazily (`append_resident_arena`). A ONE-token prompt runs no append before the first verifier window,
 /// so the serve path calls this for every layer before the window capture. Unlike `reset` it changes neither
 /// the epoch, the coverage nor the reachable end: every prefix minted before stays valid. Idempotent.
 pub fn ensure_resolver(&mut self,w:&mut NativeBatchWorkspace<'ctx>)->Result<()>{
  self.validate_context(self.owner.context)?;w.validate_context(self.owner.context)?;
  if self.resolver_ready{return Ok(())}
  let table=self.owner.pools.table()?;
  let result=self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(w,table);
  if result.is_err()&&self.owner.context.is_poisoned(){self.failed=true;}
  result?;self.resolver_ready=true;Ok(())
 }
 /// Whether the streamed-KV resolver has been initialised (the window capture requires it).
 pub fn resolver_ready(&self)->bool{self.resolver_ready}
 pub(crate) fn resolved_addresses(&mut self,w:&mut NativeBatchWorkspace<'ctx>,prefix:&OriginalQsaMappedPrefix,ids:&DeviceBuffer<'_>,steps:&DeviceBuffer<'_>,t:usize)->Result<([u64;4],u64,usize)>{
  self.validate_prefix(prefix)?;w.validate_context(self.owner.context)?;if !(1..=3).contains(&t){return Err(Error::InvalidQwenShape)}
  let ids=checked(self.owner.context,ids,t*2051*4)?;let steps=checked(self.owner.context,steps,t*16)?;
  let host=self.owner.host_addresses()?;let resident=self.owner.pools.addresses()?;let table=self.owner.pools.table()?;
  if !self.resolver_ready{self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(w,table)?;self.resolver_ready=true;}
  let result=self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.resolve(w,table,ids,steps,t,host,resident);
  if result.is_err()&&self.owner.context.is_poisoned(){self.failed=true;}result?;Ok((resident,table,prefix.end))
 }
 pub(crate) fn reject_alias(&self,b:&DeviceBuffer<'_>)->Result<()>{self.owner.reject_alias(b)}
 /// Resident pages (VRAM slots) of this layer's streamed KV (`--kv-resident` / 4).
 pub fn resident_pages(&self)->usize{self.owner.resident_pages()}
 /// `kv_stream_counters` of this layer (synchronous; the Original prints them at the end of a request).
 pub fn stream_counters(&self)->Result<crate::KvStreamCounters>{self.validate_context(self.owner.context)?;self.owner.resolver.as_ref().ok_or(Error::ContextPoisoned)?.counters()}
}

impl<'ctx> OriginalQsaMappedJournal<'ctx>{
    pub fn append_resident_decode(&mut self,workspace:&mut NativeBatchWorkspace<'ctx>,stage:&mut OriginalQsaResidentTransport<'ctx>,prior:&OriginalQsaMappedPrefix,inputs:&crate::qsa_prompt_index::OriginalQsaResidentScalarSelection<'_, '_, '_, 'ctx>)->Result<OriginalQsaMappedAppend>{
        let t=1;if inputs.first_position()!=prior.next_position(){return Err(Error::InvalidQwenShape)}
        self.validate_prefix(prior)?;
        stage.validate(self.owner.context)?;
        workspace.validate_context(self.owner.context)?;
        if !(1..=8192).contains(&t)
            || prior
                .end
                .checked_add(t)
                .is_none_or(|n| n > crate::serving_context::geometry().cells())
        {
            return Err(Error::InvalidQwenShape);
        }
        let end = prior.end + t;
        let (kh,vh)=inputs.with_completed_kv(|k,v|{checked(self.owner.context,k,2048)?;checked(self.owner.context,v,2048)?;Ok((k.handle.ok_or(Error::ContextPoisoned)?,v.handle.ok_or(Error::ContextPoisoned)?))})?;
        let (k,v)=(kh.qwen_address(),vh.qwen_address());
        self.owner.reject_original_span(kh,t*512*4)?;
        self.owner.reject_original_span(vh,t*512*4)?;
        stage.reject_span(kh,t*512*4)?;
        stage.reject_span(vh,t*512*4)?;
        workspace.reject_alias(kh,t*512*4)?;workspace.reject_alias(vh,t*512*4)?;
        if prior.end!=self.end{return Err(Error::InvalidQwenShape)}
        let table=stage.table()?;
        if self.stage_table.is_some_and(|old|old!=table){return Err(Error::InvalidQwenShape)}
        // Whole original mapped storage/staging has fixed addresses. Only new
        // cells are written; preceding prefix bytes remain actual owners.
        let status = stage.status()?;
        status.copy_from(&[0; 4])?;
        let sa = checked(self.owner.context, status, 4)?;
        let rp = self.owner.pools.addresses()?;
        let sp=[0u64;4];
        if !self.resolver_ready{self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(workspace,self.owner.pools.table()?)?;self.resolver_ready=true;}
        let hp = self.owner.host_addresses()?;

        let guard = Arguments::new(vec![
            Arg::U64(k),
            Arg::U64(v),
            Arg::I32((t * 512) as i32),
            Arg::U64(sa),
        ])?;
        stage.run(
            workspace,
            0,
            [(t * 512).div_ceil(256) as u32, 1, 1],
            256,
            guard,
        )?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        let args = Arguments::new(vec![
            Arg::U64(k),
            Arg::U64(v),
            Arg::I64(prior.end as i64),
            Arg::U64(self.owner.pools.table()?),
            Arg::I64(4),
            Arg::U64(rp[0]),
            Arg::U64(rp[1]),
            Arg::U64(rp[2]),
            Arg::U64(rp[3]),
            Arg::U64(sp[0]),
            Arg::U64(sp[1]),
            Arg::U64(hp[2]),
            Arg::U64(hp[3]),
            Arg::U64(hp[0]),
            Arg::U64(hp[1]),
            Arg::U64(hp[2]),
            Arg::U64(hp[3]),
        ])?;
        let scales = Arguments::new(vec![
            Arg::U64(hp[2]),
            Arg::U64(hp[3]),
            Arg::I32(prior.end as i32),
            Arg::I32(end as i32),
            Arg::U64(sa),
        ])?;
        
        self.owner.current = None;
        self.owner.mapped_current = None;
        stage.run(workspace, 1, [t as u32, 2, 8], 64, args)?;
        stage.run(workspace, 2, [1, 1, 1], 256, scales)?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        self.end=end;self.coverage.end.set(end);self.stage_table=Some(table);self.stage_addresses=None;
        Ok(OriginalQsaMappedAppend{first:prior.end,rows:t,final_prefix:self.prefix()})
    }
}

/// Prefix-cache transfer of the host K/V image (`docs/prefix-cache.md`). The host image is the authority for every
/// reachable cell (every writer writes it), so a prefix parked in host RAM is a byte copy of whole 4-cell pages
/// and putting it back is a byte copy plus one invalidation of the VRAM resident window.
///
/// A span of `n` pages is stored run-major, exactly like the image itself: `[K codes n*2048 | V codes n*2048 |
/// K scales n*64 | V scales n*64]` = `n * HOST_PAGE_BYTES` bytes.
impl<'ctx> OriginalQsaMappedJournal<'ctx>{
 /// Bytes of one 4-cell page of the host image (1056 B per cell).
 pub const HOST_PAGE_BYTES:usize=QSA_PROMPT_HOST_PAGE_BYTES;
 /// Copy the pages `first_page..first_page + pages` of the reachable prefix out of the host image.
 pub fn export_pages(&self,first_page:usize,pages:usize,out:&mut Vec<u8>)->Result<()>{
  self.validate_context(self.owner.context)?;
  // whole pages up to the one holding the last reachable cell (a request-end checkpoint ends inside a page)
  if pages==0||first_page.checked_add(pages).is_none_or(|e|e>self.end.div_ceil(4)){return Err(Error::InvalidQwenShape)}
  // the GPU wrote these cells through the mapped alias; every public writer drains, this keeps the read ordered after it
  self.owner.context.synchronize()?;
  out.clear();out.try_reserve_exact(pages*Self::HOST_PAGE_BYTES).map_err(|_|Error::HostAllocation)?;out.resize(pages*Self::HOST_PAGE_BYTES,0);
  let m=self.owner.mapped.as_ref().ok_or(Error::ContextPoisoned)?;let offsets=super::offsets()?;let mut at=0;
  for(i,&page)in super::PAGE.iter().enumerate(){let n=pages*page;m.read(offsets[i]+first_page*page,&mut out[at..at+n])?;at+=n;}
  Ok(())
 }
 /// Put parked spans `(first_page, bytes)` back into the host image and make the journal's reachable prefix end at
 /// `end` cells: the cells below `end` that no span names must already hold the prefix (the caller's live-prefix
 /// bookkeeping). Any written cell may have a stale copy in the VRAM resident window, so the resolver is reset
 /// (as `QsaPromptKv::restore` does); with no span nothing is written and nothing is reset. The epoch does not
 /// change: prefixes minted before are fenced by the new coverage, exactly as after `rollback`.
 pub fn import_pages(&mut self,w:&mut NativeBatchWorkspace<'ctx>,spans:&[(usize,&[u8])],end:usize)->Result<OriginalQsaMappedPrefix>{
  self.validate_context(self.owner.context)?;w.validate_context(self.owner.context)?;
  if end>crate::serving_context::geometry().cells(){return Err(Error::InvalidQwenShape)}
  let page_limit=crate::serving_context::geometry().pages();
  for(first,bytes)in spans{
   if bytes.is_empty()||bytes.len()%Self::HOST_PAGE_BYTES!=0||first.checked_add(bytes.len()/Self::HOST_PAGE_BYTES).is_none_or(|e|e>page_limit)||(first+bytes.len()/Self::HOST_PAGE_BYTES)*4>end.div_ceil(4)*4{return Err(Error::InvalidQwenShape)}
  }
  // no CPU host write may race a stream use of the old cells
  self.owner.context.synchronize().map_err(|e|{self.failed=true;e})?;
  if !spans.is_empty(){
   let offsets=super::offsets()?;let m=self.owner.mapped.as_mut().ok_or(Error::ContextPoisoned)?;
   for(first,bytes)in spans{let pages=bytes.len()/Self::HOST_PAGE_BYTES;let mut at=0;
    for(i,&page)in super::PAGE.iter().enumerate(){let n=pages*page;m.write(offsets[i]+first*page,&bytes[at..at+n]).map_err(|e|{self.failed=true;e})?;at+=n;}}
   let table=self.owner.pools.table()?;
   self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(w,table).map_err(|e|{self.failed=true;e})?;
   self.resolver_ready=true;
  }
  self.owner.current=None;self.owner.mapped_current=None;
  self.coverage.end.set(self.coverage.end.get().min(end));self.coverage=Rc::new(Coverage{end:Cell::new(end)});self.end=end;
  Ok(self.prefix())
 }
}

/// Model-free GPU proof of the one-token-prompt fix: a journal no prompt append has touched refuses the window
/// capture until `ensure_resolver`, which initialises the resolver WITHOUT changing the epoch (prefixes minted
/// before stay valid, unlike `reset`) and is idempotent.
#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod resolver_tests {
    use super::*;

    #[test]
    #[ignore = "GPU: one bounded context, no model"]
    fn a_fresh_journal_needs_the_resolver_before_the_window_and_ensure_keeps_the_epoch() {
        let driver = crate::Driver::load().unwrap();
        let device = driver.device(0).unwrap();
        let context = device.create_context(4 << 30).unwrap();
        {
            let mut ws = context.native_batch_workspace().unwrap();
            let mut journal = context.qsa_prompt_kv().unwrap().into_original_mapped_journal().unwrap();
            let empty = journal.empty_prefix().unwrap();
            assert!(!journal.resolver_ready());
            assert!(
                matches!(journal.window_kv_addresses(), Err(Error::InvalidDriverValue(_))),
                "a one-token prompt reaches the window capture with no resolver"
            );
            journal.ensure_resolver(&mut ws).unwrap();
            assert!(journal.resolver_ready());
            let (_, table, _, resolver, _) = journal.window_kv_addresses().unwrap();
            assert_ne!(table, 0);
            assert!(resolver.iter().all(|&a| a != 0));
            // the epoch did not move: the prefix minted before is still this journal's own
            journal.validate_prefix(&empty).unwrap();
            assert_eq!(journal.next_position(), 0);
            // idempotent, and `reset` (the epoch-changing path) would invalidate the old prefix
            journal.ensure_resolver(&mut ws).unwrap();
            journal.validate_prefix(&empty).unwrap();
            journal.reset(&mut ws).unwrap();
            assert!(journal.validate_prefix(&empty).is_err(), "reset changes the epoch");
            journal.close().unwrap();
            drop(ws);
        }
        context.close().unwrap();
    }
}

/// Model-free GPU proof of the prefix-cache transfer (`docs/prefix-cache.md`): parked host K/V pages and index rows
/// written back into a journal / index come out byte for byte, the ends and coverage follow, the resolver is reset
/// when cells were written, and a span can be written back in pieces.
#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod parked_tests {
    use super::*;
    use crate::OriginalQsaResidentIndex;

    fn bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (state >> 56) as u8
            })
            .collect()
    }

    /// The run-major bytes of pages `from..to` of a run-major span covering pages `0..pages`.
    fn sub_span(all: &[u8], pages: usize, from: usize, to: usize) -> Vec<u8> {
        let mut out = Vec::new();
        let mut at = 0;
        for page in super::PAGE {
            out.extend_from_slice(&all[at + from * page..at + to * page]);
            at += pages * page;
        }
        out
    }

    #[test]
    #[ignore = "GPU: one bounded context, no model"]
    fn parked_pages_and_index_rows_round_trip_through_the_owners() {
        let driver = crate::Driver::load().unwrap();
        let device = driver.device(0).unwrap();
        let context = device.create_context(4 << 30).unwrap();
        {
            let mut ws = context.native_batch_workspace().unwrap();
            let mut journal = context.qsa_prompt_kv().unwrap().into_original_mapped_journal().unwrap();
            let mut index = context.original_qsa_resident_index().unwrap();
            let (cells, pages) = (2048usize, 512usize);
            let kv = bytes(1, pages * QSA_PROMPT_HOST_PAGE_BYTES);

            // nothing reachable yet: nothing to export
            let mut out = Vec::new();
            assert!(journal.export_pages(0, 1, &mut out).is_err());
            // write everything back at once
            let prefix = journal.import_pages(&mut ws, &[(0, &kv)], cells).unwrap();
            assert_eq!((journal.next_position(), prefix.next_position()), (cells, cells));
            journal.validate_prefix(&prefix).unwrap();
            journal.export_pages(0, pages, &mut out).unwrap();
            assert_eq!(out, kv, "the whole span comes back byte for byte");
            // a sub-range exports the matching sub-span
            journal.export_pages(100, 50, &mut out).unwrap();
            assert_eq!(out, sub_span(&kv, pages, 100, 150));
            // beyond the reachable end is refused
            assert!(journal.export_pages(500, 13, &mut out).is_err());

            // roll back, then write it back in two pieces (the second at an offset), as a restore of a partly live buffer does
            let empty = journal.empty_prefix();
            let _ = empty;
            journal.import_pages(&mut ws, &[], 1000).unwrap();
            assert_eq!(journal.next_position(), 1000, "no span: only the end moves (the cells are the caller's claim)");
            let head = sub_span(&kv, pages, 0, 256);
            let tail = sub_span(&kv, pages, 256, 512);
            let prefix = journal.import_pages(&mut ws, &[(0, &head), (256, &tail)], cells).unwrap();
            journal.validate_prefix(&prefix).unwrap();
            journal.export_pages(0, pages, &mut out).unwrap();
            assert_eq!(out, kv, "two pieces make the same image");
            // malformed spans are refused and touch nothing
            assert!(journal.import_pages(&mut ws, &[(0, &kv[..100])], cells).is_err());
            assert!(journal.import_pages(&mut ws, &[(pages, &head)], cells).is_err(), "a span beyond the end");
            journal.export_pages(0, pages, &mut out).unwrap();
            assert_eq!(out, kv);

            // the index: pooled rows below end/4 plus a 2564-byte tail
            let rows = bytes(2, (cells / 4) * OriginalQsaResidentIndex::ROW_BYTES);
            let tail_bytes = bytes(3, OriginalQsaResidentIndex::TAIL_BYTES);
            assert!(index.export_rows(0, 1, &mut out).is_err(), "an empty image has no rows");
            let checkpoint = index.import(&mut ws, &[(0, &rows)], &tail_bytes, cells).unwrap();
            assert_eq!((index.next_position(), checkpoint.next_position()), (cells, cells));
            index.validate_checkpoint(&checkpoint).unwrap();
            index.export_rows(0, cells / 4, &mut out).unwrap();
            assert_eq!(out, rows, "the pooled rows come back");
            assert_eq!(index.export_tail(&checkpoint).unwrap(), tail_bytes, "the tail round-trips through the image");
            // partial write-back: only the second half of the rows, on top of an image that already holds the first
            let second = rows[(cells / 8) * OriginalQsaResidentIndex::ROW_BYTES..].to_vec();
            let checkpoint2 = index.import(&mut ws, &[(cells / 8, &second)], &tail_bytes, cells).unwrap();
            index.export_rows(0, cells / 4, &mut out).unwrap();
            assert_eq!(out, rows);
            assert_eq!(index.export_tail(&checkpoint2).unwrap(), tail_bytes);
            // a restore to the minted checkpoint works like any other
            index.restore(&mut ws, &checkpoint2).unwrap();
            assert!(index.import(&mut ws, &[(cells / 4, &second)], &tail_bytes, cells).is_err(), "rows beyond end / 4 are refused");

            journal.close().unwrap();
            drop(index);
            drop(ws);
        }
        context.close().unwrap();
    }
}
