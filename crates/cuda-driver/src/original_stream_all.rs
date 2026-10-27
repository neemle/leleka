//! Literal prefill.cpp1159..1286/1830..1854 stream_all. All nonresident
//! experts, even unused ones, advance in layer/expert order. This actor is
//! private to a synchronous scope: a caller cannot forget an asynchronous
//! guard and reuse/free the borrowed actual arena while its issuer is running.
use super::*;
use crate::{OriginalPromptRows,ffi::BufferHandle};
const GPU_RING_MAX:usize=512;
#[derive(Clone,Copy)]
pub struct OriginalStreamAllOptions {pub minimum_rows:usize,pub issuer:bool}
impl OriginalStreamAllOptions {
 pub fn from_environment()->Self {
  fn atoi(s:&str)->i64{let mut bytes=s.trim_start().bytes().peekable();let negative=bytes.peek()==Some(&b'-');if bytes.peek().is_some_and(|c|*c==b'-'||*c==b'+'){bytes.next();}let mut n=0i64;while let Some(c@b'0'..=b'9')=bytes.next(){n=n.saturating_mul(10).saturating_add(i64::from(c-b'0'));}if negative{n.saturating_neg()}else{n}}
  Self{minimum_rows:std::env::var("STRATA_PREFILL_STREAM_MIN").ok().as_deref().map_or(1024,|s|atoi(s).max(0) as usize),issuer:std::env::var("STRATA_PREFILL_ISSUER").ok().as_deref().is_none_or(|s|atoi(s)!=0)}
 }
 pub fn eligible(self,actual_rows:usize,actual_ring:usize)->bool{actual_ring>8&&actual_rows>=self.minimum_rows}
}
#[derive(Clone,Copy)]
struct Entry {layer:u8,expert:u32,bytes:usize,job:usize}
pub(super) struct EventBank{copied:Vec<usize>,used:Vec<usize>,live:Vec<AtomicBool>}
impl EventBank{
 pub(super) fn retire(&self,api:&abi::Api)->Result<()>{let mut result=Ok(());for (i,live) in self.live.iter().enumerate(){if live.load(Ordering::Acquire){result=combine(result,api.event_sync(self.copied[i]));result=combine(result,api.event_sync(self.used[i]));}}if result.is_ok(){for e in self.copied.iter().chain(&self.used){result=combine(result,api.event_destroy(*e));}}result}
}
struct Issuer {
 entries:Vec<Entry>,targets:Vec<BufferHandle>,events:Arc<EventBank>,
 issued:AtomicUsize,consumed:AtomicUsize,stop:AtomicBool,failed:AtomicBool,
 error:Mutex<Option<Error>>,ring:usize,
}
impl Issuer {
 fn fail(&self,error:Error){self.failed.store(true,Ordering::Release);self.stop.store(true,Ordering::Release);if let Ok(mut first)=self.error.lock(){if first.is_none(){*first=Some(error);}}}
 fn error(&self)->Error{self.error.lock().ok().and_then(|mut e|e.take()).unwrap_or(Error::ContextPoisoned)}
 fn issue_one(&self,api:&abi::Api,stager:&Shared,copy:usize,k:usize)->Result<()> {
  if self.failed.load(Ordering::Acquire)||stager.failed.load(Ordering::Acquire){return Err(Error::ContextPoisoned);}
  let entry=self.entries.get(k).ok_or(Error::InvalidSize)?;let sl=k%self.ring;
  // stage_live is equivalent to k>=ring for this fresh chronological sequence.
  if self.events.live[sl].load(Ordering::Acquire) {api.wait(copy,self.events.used[sl])?;}
  while stager.ready[entry.job].load(Ordering::Acquire)==0 {
   if self.stop.load(Ordering::Acquire){return Ok(());}if stager.failed.load(Ordering::Acquire){return Err(Error::ContextPoisoned);}thread::yield_now();
  }
  let hs=stager.slots[entry.job%stager.slots.len()];
  api.copy_slot(self.targets[sl],hs,entry.bytes,copy)?; // exactly ONE contiguous GUD H2D
  api.record(hs.event,copy)?;
  stager.issued.store(entry.job+1,Ordering::Release);
  api.record(self.events.copied[sl],copy)?;
  self.events.live[sl].store(true,Ordering::Release);
  self.issued.store(k+1,Ordering::Release);Ok(())
 }
}
fn issuer_thread(api:Arc<abi::Api>,shared:Arc<Issuer>,stager:Arc<Shared>,context:usize,copy:usize){
 let entered=api.worker_enter(context);
 if let Err(e)=entered{shared.fail(e);return;}
 let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
  for k in 0..shared.entries.len(){
   while k>=shared.consumed.load(Ordering::Acquire).saturating_add(shared.ring){
    if shared.stop.load(Ordering::Acquire){return Ok(());}thread::yield_now();
   }
   if shared.stop.load(Ordering::Acquire){return Ok(());}
   shared.issue_one(&api,&stager,copy,k)?;
  }Ok(())
 }));
 match result{Ok(Ok(()))=>{},Ok(Err(e))=>shared.fail(e),Err(_)=>shared.fail(Error::InvalidDriverValue("Original issuer panic"))}
 if let Err(e)=api.worker_leave(context){shared.fail(e);}
}
/// Only borrowed by run_stream_all's consumer; no standalone constructor,
/// owned pending result or arbitrary pointer method. GPU producer callbacks
/// are crate-private and consume checked actual cache/arena handles.
pub struct OriginalStreamAll<'s,'arena,'loan,'ctx>{
 stager:&'s mut OriginalExpertStager<'ctx>,rows:Option<OriginalPromptRows<'arena,'loan,'ctx>>,
 copy:Option<OriginalGpuStream<'ctx>>,compute:Option<OriginalGpuStream<'ctx>>,
 issuer:Arc<Issuer>,thread:Option<JoinHandle<()>>,layer_start:[usize;49],
 first:u8,end:u8,next_layer:u8,cursor:usize,finished:bool,
}
pub struct OriginalStreamAllCompleted<'arena,'loan,'ctx>{rows:OriginalPromptRows<'arena,'loan,'ctx>,copy:OriginalGpuStream<'ctx>,compute:OriginalGpuStream<'ctx>,streamed:usize}
impl<'arena,'loan,'ctx> OriginalStreamAllCompleted<'arena,'loan,'ctx>{
 pub fn streamed_experts(&self)->usize{self.streamed}
 pub fn into_parts(self)->(OriginalPromptRows<'arena,'loan,'ctx>,OriginalGpuStream<'ctx>,OriginalGpuStream<'ctx>){(self.rows,self.copy,self.compute)}
}
impl<'ctx> OriginalExpertStager<'ctx>{
 /// Scope guarantees join/drain even on panic. No callback can extract the
 /// physical parent owner or issuer addresses; source-current/finite/actual
 /// runtime row checks remain mandatory at the caller's producer boundary.
 pub fn run_stream_all<'arena,'loan,T>(&mut self,rows:OriginalPromptRows<'arena,'loan,'ctx>,copy:OriginalGpuStream<'ctx>,compute:OriginalGpuStream<'ctx>,
  first:u8,end:u8,options:OriginalStreamAllOptions,host_allowance:usize,
  consumer:impl FnOnce(&mut OriginalStreamAll<'_,'arena,'loan,'ctx>)->Result<T>)
  ->Result<(T,OriginalStreamAllCompleted<'arena,'loan,'ctx>)>{
  if self.is_failed()||self.external||self.flight.is_some(){return Err(Error::ContextPoisoned);}
  if first>=end||end>48{return Err(Error::InvalidQwenShape);}
  if !std::ptr::eq(rows.context(),self.context){return Err(Error::ContextMismatch);}
  copy.validate_context(self.context)?;compute.validate_context(self.context)?;
  let ring=rows.copy_ring_slots()?;
  if !options.eligible(rows.rows(),ring){return Err(Error::InvalidQwenShape);}
  let source=self.source.as_ref().ok_or(Error::ContextPoisoned)?;source.validate()?;
  let metadata_bytes=MAX_JOBS.checked_mul(size_of::<Entry>()).and_then(|n|n.checked_add(GPU_RING_MAX*size_of::<BufferHandle>()+size_of::<Issuer>()+size_of::<OriginalStreamAll<'_,'_,'_,'_>>()+size_of::<JoinHandle<()>>())).filter(|n|*n<=META_CAP).ok_or(Error::BudgetExceeded)?;
  if self.metadata_bytes.checked_add(metadata_bytes).is_none_or(|n|n>META_CAP){return Err(Error::BudgetExceeded);}
  let extra=metadata_bytes.checked_add(if options.issuer{WORKER_STACK}else{0}).ok_or(Error::BudgetExceeded)?;
  if extra>host_allowance||available_memory()?<extra.checked_add(HEADROOM).ok_or(Error::BudgetExceeded)?
   ||source.charge().checked_add(self.host_bytes as u64).and_then(|n|n.checked_add(extra as u64)).is_none_or(|n|n>SOURCE_CAP){return Err(Error::BudgetExceeded);}
  let mut entries=Vec::new();let mut targets=Vec::new();let mut copied=Vec::new();let mut used=Vec::new();
  entries.try_reserve_exact(MAX_JOBS).map_err(|_|Error::HostAllocation)?;
  targets.try_reserve_exact(GPU_RING_MAX).map_err(|_|Error::HostAllocation)?;
  if entries.capacity()>MAX_JOBS||targets.capacity()>GPU_RING_MAX{return Err(Error::BudgetExceeded);}
  for s in 0..ring {let (h,n)=rows.copy_ring_span(s)?;h.validate_extent(n)?;if n<self.blob_bytes{return Err(Error::InvalidSize);}targets.push(h);}
  let mut layer_start=[0usize;49];
  let generation=self.generation.checked_add(1).ok_or(Error::InvalidSize)?;
  {
   let mut work=self.shared.work.lock().map_err(|_|Error::ContextPoisoned)?;work.jobs.clear();
   for l in first..end {layer_start[l as usize]=entries.len();for e in 0..512u32 {
    if rows.cache_expert_span(l as usize,e as usize)?.is_some(){continue;}
    let raw=source.raw_at(l,e,self.blob_bytes)?;let job=work.jobs.len();
    entries.push(Entry{layer:l,expert:e,bytes:raw.bytes(),job});work.jobs.push(raw);
   }}
   for l in end..=48{layer_start[l as usize]=entries.len();}
  }
  // Persistent Original RING_MAX copied/used bank. Constructor metadata
  // reserves it; same real events/stage_live survive subsequent prompt chunks.
  if self.stream_events.is_none(){
   copied.try_reserve_exact(GPU_RING_MAX).map_err(|_|Error::HostAllocation)?;used.try_reserve_exact(GPU_RING_MAX).map_err(|_|Error::HostAllocation)?;
   if copied.capacity()>GPU_RING_MAX||used.capacity()>GPU_RING_MAX{return Err(Error::BudgetExceeded);}
   let mut live=Vec::new();live.try_reserve_exact(GPU_RING_MAX).map_err(|_|Error::HostAllocation)?;
   if live.capacity()>GPU_RING_MAX{return Err(Error::BudgetExceeded);}live.resize_with(GPU_RING_MAX,||AtomicBool::new(false));
   let guard=self.context.enter().inspect_err(|_|{self.context.poison();self.context.retain_driver();})?;
   let creation:Result<()>=(||{for _ in 0..GPU_RING_MAX{copied.push(self.api.event_create()?);used.push(self.api.event_create()?);}Ok(())})();
   let pop=guard.finish();if pop.is_err(){self.context.poison();self.context.retain_driver();}
   if let Err(primary)=combine(creation,pop){
    if self.context.is_poisoned(){std::mem::forget(copied);std::mem::forget(used);std::mem::forget(self.api.clone());return Err(primary);}
    let cleanup=(||{let guard=self.context.enter()?;let mut r=Ok(());for e in copied.iter().chain(&used){r=combine(r,self.api.event_destroy(*e));}combine(r,guard.finish())})();
    if cleanup.is_err(){self.context.poison();self.context.retain_driver();std::mem::forget(copied);std::mem::forget(used);std::mem::forget(self.api.clone());}return combine(Err(primary),cleanup);
   }
   self.stream_events=Some(Arc::new(EventBank{copied,used,live}));
  }
  let events=self.stream_events.as_ref().ok_or(Error::ContextPoisoned)?.clone();
  let issuer=Arc::new(Issuer{entries,targets,events,issued:AtomicUsize::new(0),consumed:AtomicUsize::new(0),stop:AtomicBool::new(false),failed:AtomicBool::new(false),error:Mutex::new(None),ring});
  let mut scope=OriginalStreamAll{stager:self,rows:Some(rows),copy:Some(copy),compute:Some(compute),issuer,thread:None,layer_start,first,end,next_layer:first,cursor:layer_start[first as usize],finished:false};
  {
   let mut work=scope.stager.shared.work.lock().map_err(|_|Error::ContextPoisoned)?;
   for ready in scope.stager.shared.ready.iter().take(work.jobs.len()){ready.store(0,Ordering::Relaxed);}
   scope.stager.external=true;scope.stager.generation=generation;scope.stager.shared.issued.store(0,Ordering::Release);
   scope.stager.shared.head.store((u64::from(generation)<<32)|((work.jobs.len() as u64)<<16),Ordering::Release);work.generation=generation;
  }
  scope.stager.shared.cv.notify_all();
  let start=if options.issuer{
   let api=scope.stager.api.clone();let shared=scope.issuer.clone();let stager=scope.stager.shared.clone();let token=abi::Api::context_token(scope.stager.context.handle.ok_or(Error::ContextPoisoned)?);
   let stream=scope.copy.as_mut().ok_or(Error::InvalidSize)?.with_enqueue(Ok)?;
   match thread::Builder::new().stack_size(WORKER_STACK).spawn(move||issuer_thread(api,shared,stager,token,stream)){Ok(t)=>{scope.thread=Some(t);Ok(())},Err(_)=>Err(Error::HostAllocation)}
  }else{scope.issue_inline(ring)};
  if let Err(primary)=start{return combine(Err(primary),scope.cleanup());}
  let invoked=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||consumer(&mut scope)));
  let result=match invoked {Ok(result)=>result,Err(panic)=>{let _=scope.cleanup();std::panic::resume_unwind(panic)}};
  let complete=if result.is_ok() && (scope.next_layer!=end||scope.cursor!=scope.issuer.entries.len()){Err(Error::InvalidQwenShape)}else{Ok(())};
  let result=combine(result,complete);let cleanup=scope.cleanup();let value=combine(result,cleanup)?;
  let completed=OriginalStreamAllCompleted{rows:scope.rows.take().ok_or(Error::ContextPoisoned)?,copy:scope.copy.take().ok_or(Error::ContextPoisoned)?,compute:scope.compute.take().ok_or(Error::ContextPoisoned)?,streamed:scope.issuer.issued.load(Ordering::Acquire)};
  Ok((value,completed))
 }
}
impl OriginalStreamAll<'_,'_,'_,'_>{
 fn issue_inline(&mut self,limit:usize)->Result<()> {
  while self.issuer.issued.load(Ordering::Acquire)<limit.min(self.issuer.entries.len()){
   let k=self.issuer.issued.load(Ordering::Acquire);let api=&self.stager.api;let shared=&self.issuer;let stager=&self.stager.shared;
   let r=self.copy.as_mut().ok_or(Error::ContextPoisoned)?.with_enqueue(|s|shared.issue_one(api,stager,s,k));
   if let Err(e)=r{self.issuer.failed.store(true,Ordering::Release);return Err(e);}
  }Ok(())
 }
 fn healthy(&self)->Result<()> {if self.stager.is_failed()||self.issuer.failed.load(Ordering::Acquire){Err(Error::ContextPoisoned)}else{Ok(())}}
 fn give_back(&mut self)->Result<()> {
  self.issuer.consumed.store(self.cursor,Ordering::Release);
  if self.thread.is_none(){self.issue_inline(self.cursor.saturating_add(self.issuer.ring))?;}Ok(())
 }
 fn release_unused(&mut self,end_expert:u32,layer_end:usize)->Result<()> {
  while self.cursor<layer_end && self.issuer.entries[self.cursor].expert<end_expert{
   self.healthy()?;let sl=self.cursor%self.issuer.ring;let api=&self.stager.api;let event=self.issuer.events.used[sl];
   self.compute.as_mut().ok_or(Error::ContextPoisoned)?.with_enqueue(|s|api.record(event,s))?;
   self.cursor+=1;self.give_back()?;
  }Ok(())
 }
 /// Actual producer reads/gathers the blob within this closed callback. It
 /// must enqueue its last blob read before returning; used is recorded then.
 /// No whole finite/model capability is returned by stream transport itself.
 pub(crate) fn consume_layer(&mut self,layer:u8,experts:&[u32],mut producer:impl FnMut(u32,BufferHandle,usize,&mut OriginalGpuStream<'_>)->Result<()>)->Result<()> {
  self.healthy()?;
  if layer!=self.next_layer||layer<self.first||layer>=self.end||experts.len()>512||experts.windows(2).any(|p|p[0]>=p[1])||experts.iter().any(|e|*e>=512){return Err(Error::InvalidQwenShape);}
  let layer_end=self.layer_start[layer as usize+1];
  for &e in experts {
   self.release_unused(e,layer_end)?;self.healthy()?;
   if self.cursor<layer_end && self.issuer.entries[self.cursor].expert==e {
    let k=self.cursor;let entry=self.issuer.entries[k];if entry.layer!=layer{return Err(Error::InvalidQwenShape);}
    while self.issuer.issued.load(Ordering::Acquire)<=k{self.healthy()?;thread::yield_now();}
    let sl=k%self.issuer.ring;let api=&self.stager.api;let copied=self.issuer.events.copied[sl];
    let compute=self.compute.as_mut().ok_or(Error::ContextPoisoned)?;
    compute.with_enqueue(|s|api.wait(s,copied))?;
    producer(e,self.issuer.targets[sl],entry.bytes,compute)?;
    compute.with_enqueue(|s|api.record(self.issuer.events.used[sl],s))?;
    self.cursor+=1;self.give_back()?;
   }else{
    let (h,n)=self.rows.as_ref().ok_or(Error::ContextPoisoned)?.cache_expert_span(layer as usize,e as usize)?.ok_or(Error::InvalidQwenShape)?;
    producer(e,h,n,self.compute.as_mut().ok_or(Error::ContextPoisoned)?)?;
   }
  }
  self.release_unused(512,layer_end)?;self.next_layer+=1;Ok(())
 }
 fn cleanup(&mut self)->Result<()> {
  if self.finished{return Ok(());}
  self.issuer.stop.store(true,Ordering::Release);
  let mut result=Ok(());
  if let Some(t)=self.thread.take(){if t.join().is_err(){result=Err(Error::InvalidDriverValue("Original issuer join"));}}
  if self.issuer.failed.load(Ordering::Acquire){result=combine(result,Err(self.issuer.error()));}
  self.stager.shared.stop(self.stager.generation);
  if let Some(source)=self.stager.source.as_ref(){if let Some(file)=&source.file{result=combine(result,file.lease.validate_current().map_err(|_|Error::InvalidSize));}}
  if self.stager.shared.failed.load(Ordering::Acquire){result=combine(result,Err(self.stager.shared.error()));}
  result=combine(result,self.copy.as_ref().map_or(Err(Error::ContextPoisoned),OriginalGpuStream::synchronize));
  result=combine(result,self.compute.as_ref().map_or(Err(Error::ContextPoisoned),OriginalGpuStream::synchronize));
  if result.is_err()||self.stager.context.is_poisoned(){
   self.stager.shared.failed.store(true,Ordering::Release);self.stager.context.poison();self.stager.context.retain_driver();
   if let Some(mut rows)=self.rows.take(){rows.mark_failed();std::mem::forget(rows);}
   if let Some(s)=self.copy.take(){std::mem::forget(s);}if let Some(s)=self.compute.take(){std::mem::forget(s);}
   std::mem::forget(self.issuer.clone());std::mem::forget(self.stager.api.clone());
  }
  self.stager.external=false;self.finished=true;result
 }
}
impl Drop for OriginalStreamAll<'_,'_,'_,'_>{fn drop(&mut self){let _=self.cleanup();}}


// Closed whole-forward consumer. The original issuer implementation above is
// unchanged; only actual Rows ownership leaves its internal scope temporarily.
// This scope is borrowed synchronously and has no pending/extract operation.
pub struct OriginalStreamAllForward<'f,'s,'arena,'loan,'ctx> {
 scope: &'f mut OriginalStreamAll<'s,'arena,'loan,'ctx>,
 lease: crate::OriginalPromptLeaseIdentity,
 rows: usize,
 resident: Vec<Option<(BufferHandle,usize)>>,
}
impl<'ctx> OriginalExpertStager<'ctx> {
 /// Moves the genuine physical row lease through the whole forward consumer.
 /// Success must return that same lease. On error a consumed/dropped carrier
 /// may return None: stop/join/drain and poison happen inside this synchronous
 /// call before the actual parent arena/cache borrow can be used again.
 pub fn run_stream_all_forward<'arena,'loan,T>(
  &mut self,rows:OriginalPromptRows<'arena,'loan,'ctx>,
  copy:OriginalGpuStream<'ctx>,compute:OriginalGpuStream<'ctx>,
  first:u8,end:u8,options:OriginalStreamAllOptions,host_allowance:usize,
  consumer:impl FnOnce(&mut OriginalStreamAllForward<'_,'_,'arena,'loan,'ctx>,OriginalPromptRows<'arena,'loan,'ctx>)
   ->(Result<T>,Option<OriginalPromptRows<'arena,'loan,'ctx>>),
 ) ->Result<(T,OriginalStreamAllCompleted<'arena,'loan,'ctx>)> {
  if first>=end||end>48{return Err(Error::InvalidQwenShape);}
  if !std::ptr::eq(rows.context(),self.context){return Err(Error::ContextMismatch);}
  let count=usize::from(end-first).checked_mul(512).ok_or(Error::BudgetExceeded)?;
  let extra=count.checked_mul(size_of::<Option<(BufferHandle,usize)>>())
   .and_then(|n|n.checked_add(size_of::<OriginalStreamAllForward<'_,'_,'_,'_,'_>>()))
   .and_then(|n|n.checked_add(crate::OriginalPromptLeaseIdentity::metadata_bytes()))
   .ok_or(Error::BudgetExceeded)?;
  // Add to the original run's conservative MAX_JOBS metadata before any job
  // publication or issuer activity; physical/source caps remain shared.
  let original=MAX_JOBS.checked_mul(size_of::<Entry>())
   .and_then(|n|n.checked_add(GPU_RING_MAX*size_of::<BufferHandle>()+size_of::<Issuer>()+size_of::<OriginalStreamAll<'_,'_,'_,'_>>()+size_of::<JoinHandle<()>>()))
   .ok_or(Error::BudgetExceeded)?;
  if self.metadata_bytes.checked_add(original).and_then(|n|n.checked_add(extra)).is_none_or(|n|n>META_CAP){return Err(Error::BudgetExceeded);}
  let remaining=host_allowance.checked_sub(extra).ok_or(Error::BudgetExceeded)?;
  let source=self.source.as_ref().ok_or(Error::ContextPoisoned)?;source.validate()?;
  let total=original.checked_add(extra).and_then(|n|n.checked_add(if options.issuer{WORKER_STACK}else{0})).ok_or(Error::BudgetExceeded)?;
  if total>host_allowance||available_memory()?<total.checked_add(HEADROOM).ok_or(Error::BudgetExceeded)?
   ||source.charge().checked_add(self.host_bytes as u64).and_then(|n|n.checked_add(total as u64)).is_none_or(|n|n>SOURCE_CAP){return Err(Error::BudgetExceeded);}
  let mut resident=Vec::new();resident.try_reserve_exact(count).map_err(|_|Error::HostAllocation)?;
  if resident.capacity()>count{return Err(Error::BudgetExceeded);}
  for layer in first..end {for expert in 0..512 {resident.push(rows.cache_expert_span(usize::from(layer),expert)?);}}
  let lease=rows.lease_identity();let row_count=rows.rows();
  self.run_stream_all(rows,copy,compute,first,end,options,remaining,move|scope| {
   let actual=scope.rows.take().ok_or(Error::ContextPoisoned)?;
   let mut forward=OriginalStreamAllForward{scope,lease,rows:row_count,resident};
   let invoked=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||consumer(&mut forward,actual)));
   let (result,returned)=match invoked {
    Ok(value)=>value,
    Err(panic)=>{
     forward.scope.stager.context.poison();forward.scope.stager.context.retain_driver();
     // Original outer scope catches this unwind and unconditionally joins and
     // drains before resuming; no successful physical lease escapes.
     std::panic::resume_unwind(panic)
    }
   };
   match returned {
    Some(mut actual)=>{
     let valid=forward.validate_rows(&actual);
     if valid.is_err(){actual.mark_failed();}
     forward.scope.rows=Some(actual);
     combine(result,valid)
    },
    None=>{
     forward.scope.stager.context.poison();forward.scope.stager.context.retain_driver();
     combine(result,Err(Error::ContextPoisoned))
    }
   }
  })
 }
}
impl OriginalStreamAllForward<'_,'_,'_,'_,'_> {
 /// Actual lease identity only, never model/finite/session authority.
 pub fn validate_rows(&self,rows:&OriginalPromptRows<'_,'_,'_>)->Result<()> {
  self.scope.healthy()?;
  if rows.is_failed(){return Err(Error::ContextPoisoned);}
  if !std::ptr::eq(rows.context(),self.scope.stager.context){return Err(Error::ContextMismatch);}
  if rows.rows()!=self.rows||!self.lease.same_lease(&rows.lease_identity()){return Err(Error::InvalidQwenShape);}
  Ok(())
 }
 // The closed consumer already owns the actual Rows. Do not borrow Rows
 // across this callback: real phase producers move that same carrier. Each
 // producer still validates its genuine Rows/source/phase independently.
 pub(crate) fn with_compute<T>(&mut self,consumer:impl FnOnce(&mut OriginalGpuStream<'_>)->Result<T>)->Result<T> {
  self.scope.healthy()?;
  consumer(self.scope.compute.as_mut().ok_or(Error::ContextPoisoned)?)
 }
 /// The cache prefix and Stage handles were admitted from the genuine Rows
 /// before it moved. The exact ascending all-expert issuer/copy/used order is
 /// identical to consume_layer above; this method returns no numerical proof.
 pub(crate) fn consume_layer(&mut self,rows:&OriginalPromptRows<'_,'_,'_>,layer:u8,experts:&[u32],mut producer:impl FnMut(u32,BufferHandle,usize,&mut OriginalGpuStream<'_>)->Result<()>)->Result<()> {
  self.validate_rows(rows)?;
  let scope=&mut self.scope;
  if layer!=scope.next_layer||layer<scope.first||layer>=scope.end||experts.len()>512||experts.windows(2).any(|p|p[0]>=p[1])||experts.iter().any(|e|*e>=512){return Err(Error::InvalidQwenShape);}
  let layer_end=scope.layer_start[layer as usize+1];
  for &e in experts {
   scope.release_unused(e,layer_end)?;scope.healthy()?;
   if scope.cursor<layer_end && scope.issuer.entries[scope.cursor].expert==e {
    let k=scope.cursor;let entry=scope.issuer.entries[k];if entry.layer!=layer{return Err(Error::InvalidQwenShape);}
    while scope.issuer.issued.load(Ordering::Acquire)<=k{scope.healthy()?;thread::yield_now();}
    let sl=k%scope.issuer.ring;let api=&scope.stager.api;let copied=scope.issuer.events.copied[sl];
    let compute=scope.compute.as_mut().ok_or(Error::ContextPoisoned)?;
    compute.with_enqueue(|s|api.wait(s,copied))?;
    producer(e,scope.issuer.targets[sl],entry.bytes,compute)?;
    compute.with_enqueue(|s|api.record(scope.issuer.events.used[sl],s))?;
    scope.cursor+=1;scope.give_back()?;
   }else{
    let index=usize::from(layer-scope.first)*512+e as usize;
    let (h,n)=self.resident.get(index).copied().flatten().ok_or(Error::InvalidQwenShape)?;
    producer(e,h,n,scope.compute.as_mut().ok_or(Error::ContextPoisoned)?)?;
   }
  }
  scope.release_unused(512,layer_end)?;scope.next_layer+=1;Ok(())
 }
}


// Original1751..1784: each blob's LAST read is its gather into real
// persistent grp_gu/grp_d. Release that ring slot immediately after gather,
// NOT after collecting raw pointers or waiting for all sparse group members.
const ORIGINAL_MMQ_GROUP:usize=16;
/// Private callback loan from a current real cache prefix or copied Stage slot.
/// This transport view certifies no format, binding, finite or session state.
pub(crate) struct OriginalStreamAllMember<'member,'ctx> {
 context:&'ctx crate::Context<'ctx>,
 expert:u32,blob:BufferHandle,bytes:usize,
 _borrow:std::marker::PhantomData<&'member ()>,
}
impl<'member,'ctx> OriginalStreamAllMember<'member,'ctx> {
 pub(crate) fn expert(&self)->u32{self.expert}
 pub(crate) fn context(&self)->&'ctx crate::Context<'ctx>{self.context}
 // Driver-only real gather adapter. Never exported to runtime/user code.
 pub(crate) fn checked_blob(&self)->Result<(BufferHandle,usize)>{self.blob.validate_extent(self.bytes)?;Ok((self.blob,self.bytes))}
}
/// The actual members whose gathers returned, not their already released Stage
/// pointers. Root's producer owns the real persistent copied MMQ bank throughout.
pub(crate) struct OriginalStreamAllGatheredGroup<'group> {
 first:usize,experts:&'group [u32],
}
impl OriginalStreamAllGatheredGroup<'_> {
 pub(crate) fn first(&self)->usize{self.first}
 pub(crate) fn experts(&self)->&[u32]{self.experts}
}
/// Closed driver producer implemented only by the actual MMQ layer adapter.
/// gather MUST enqueue its final blob read into its real grp_gu/grp_d slot
/// before returning. project owns those copied destinations and enqueues actual
/// grouped GU/SwiGLU/Q8/Down/scatter on the SAME compute stream. A success return
/// is scheduling progress only; numerical/current-row guards stay with producer.
pub(crate) trait OriginalStreamAllGroupProducer<'ctx> {
 fn validate(&self,context:&crate::Context<'ctx>,rows:&OriginalPromptRows<'_,'_,'ctx>,layer:u8)->Result<()>;
 fn gather(&mut self,member:&OriginalStreamAllMember<'_,'ctx>,group_slot:usize,stream:&mut OriginalGpuStream<'ctx>)->Result<()>;
 fn project(&mut self,group:&OriginalStreamAllGatheredGroup<'_>,stream:&mut OriginalGpuStream<'ctx>)->Result<()>;
}
impl<'f,'s,'arena,'loan,'ctx> OriginalStreamAllForward<'f,'s,'arena,'loan,'ctx> {
 /// Literal ascending global stream walk with default16/actual lastpartial.
 /// No whole-group raw Stage retention, so arbitrarily sparse IDs continue to
 /// release unused entries and advance the real copied/used ring normally.
 pub(crate) fn consume_layer_grouped<P:OriginalStreamAllGroupProducer<'ctx>>(
  &mut self,rows:&OriginalPromptRows<'_,'_,'ctx>,layer:u8,experts:&[u32],producer:&mut P,
 )->Result<()> {
  self.validate_rows(rows)?;
  let scope=&mut self.scope;
  if layer!=scope.next_layer||layer<scope.first||layer>=scope.end||experts.len()>512||experts.windows(2).any(|p|p[0]>=p[1])||experts.iter().any(|e|*e>=512){return Err(Error::InvalidQwenShape);}
  producer.validate(scope.stager.context,rows,layer)?;
  let layer_end=scope.layer_start[layer as usize+1];
  let mut group_ids=[0u32;ORIGINAL_MMQ_GROUP];
  for (j,&expert) in experts.iter().enumerate() {
   scope.release_unused(expert,layer_end)?;scope.healthy()?;
   let group_slot=j%ORIGINAL_MMQ_GROUP;group_ids[group_slot]=expert;
   let last=group_slot+1==ORIGINAL_MMQ_GROUP||j+1==experts.len();
   if scope.cursor<layer_end&&scope.issuer.entries[scope.cursor].expert==expert {
    let k=scope.cursor;let entry=scope.issuer.entries[k];if entry.layer!=layer{return Err(Error::InvalidQwenShape);}
    while scope.issuer.issued.load(Ordering::Acquire)<=k{scope.healthy()?;thread::yield_now();}
    let slot=k%scope.issuer.ring;let api=&scope.stager.api;
    let compute=scope.compute.as_mut().ok_or(Error::ContextPoisoned)?;
    compute.with_enqueue(|s|api.wait(s,scope.issuer.events.copied[slot]))?;
    {
     let member=OriginalStreamAllMember{context:scope.stager.context,expert,blob:scope.issuer.targets[slot],bytes:entry.bytes,_borrow:std::marker::PhantomData};
     producer.gather(&member,group_slot,compute)?;
    }
    // Exact Original used mark AFTER actual gather's last source read, BEFORE
    // the grouped math for the last member. No new host/device synchronization.
    compute.with_enqueue(|s|api.record(scope.issuer.events.used[slot],s))?;
    if last{producer.project(&OriginalStreamAllGatheredGroup{first:j-group_slot,experts:&group_ids[..group_slot+1]},compute)?;}
    // Original gives back this chronological slot after its compute callback
    // (including final-member group launches) returns.
    scope.cursor+=1;scope.give_back()?;
   }else{
    let index=usize::from(layer-scope.first)*512+expert as usize;
    let (blob,bytes)=self.resident.get(index).copied().flatten().ok_or(Error::InvalidQwenShape)?;
    let compute=scope.compute.as_mut().ok_or(Error::ContextPoisoned)?;
    {
     let member=OriginalStreamAllMember{context:scope.stager.context,expert,blob,bytes,_borrow:std::marker::PhantomData};
     producer.gather(&member,group_slot,compute)?;
    }
    if last{producer.project(&OriginalStreamAllGatheredGroup{first:j-group_slot,experts:&group_ids[..group_slot+1]},compute)?;}
   }
  }
  scope.release_unused(512,layer_end)?;scope.next_layer+=1;Ok(())
 }
}
