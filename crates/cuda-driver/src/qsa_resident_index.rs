//! Live Original index image. Only actual checkpoint copies and accepted-key
//! replay create prefix authority; a final image cannot be relabelled earlier.
use super::*;
use std::{cell::{Cell,RefCell},rc::{Rc,Weak}};
use super::resident_transfer::Transfer;
fn image_bytes()->usize{sizes()[0]+1536+512+4}
const CHECKPOINT_BYTES:usize=1536+512+512+4;
struct Origin;
struct Coverage{end:Cell<usize>}
struct Saved<'ctx>{origin:Rc<Origin>,epoch:u64,coverage:Rc<Coverage>,end:usize,bytes:DeviceBuffer<'ctx>,pool:Weak<RefCell<Vec<DeviceBuffer<'ctx>>>>}
/// Checkpoint buffers a live index keeps for reuse: a superseded checkpoint returns its 2564 bytes here instead of
/// `cuMemFree` (which waits for the device), and the next one takes them instead of `cuMemGetInfo` + `cuMemAlloc`.
const POOLED:usize=64;
impl Drop for Saved<'_>{fn drop(&mut self){
 let Some(pool)=self.pool.upgrade() else{return};if self.bytes.context.is_poisoned()||self.bytes.len()!=CHECKPOINT_BYTES{return}
 let Ok(mut pool)=pool.try_borrow_mut() else{return};if pool.len()>=POOLED||pool.try_reserve(1).is_err(){return}
 let Some(handle)=self.bytes.handle.take() else{return};
 // The allocation moves to the pool unchanged (still charged to the context); this owner no longer frees it.
 pool.push(DeviceBuffer{context:self.bytes.context,handle:Some(handle),bytes:self.bytes.bytes,_thread:std::marker::PhantomData,borrowed:false});
}}
#[derive(Clone)]
pub struct OriginalQsaIndexCheckpoint<'ctx>(Rc<Saved<'ctx>>);
impl OriginalQsaIndexCheckpoint<'_>{pub fn next_position(&self)->usize{self.0.end}pub fn device_bytes(&self)->usize{CHECKPOINT_BYTES}pub fn validate_retained(&self,context:&Context<'_>)->Result<()>{if !std::ptr::eq(context,self.0.bytes.context){return Err(Error::ContextMismatch)}if self.0.bytes.context.is_poisoned(){return Err(Error::ContextPoisoned)}if self.0.end>crate::serving_context::geometry().cells()||self.0.end>self.0.coverage.end.get()||self.0.bytes.len()!=CHECKPOINT_BYTES{return Err(Error::InvalidQwenShape)}self.0.bytes.handle.ok_or(Error::ContextPoisoned)?.validate_projection_extent(CHECKPOINT_BYTES,4)}}
pub struct OriginalQsaResidentIndex<'ctx>{
 pub(super) context:&'ctx Context<'ctx>,origin:Rc<Origin>,epoch:u64,coverage:Rc<Coverage>,pub(super) end:usize,
 image:[Option<DeviceBuffer<'ctx>>;4],copy:Option<Transfer>,failed:bool,pub(super) in_flight:bool,pub(super) unpublished:bool,
 pool:Rc<RefCell<Vec<DeviceBuffer<'ctx>>>>,
}
impl<'ctx> Context<'ctx>{pub fn original_qsa_resident_index(&'ctx self)->Result<OriginalQsaResidentIndex<'ctx>>{OriginalQsaResidentIndex::new(self)}}
impl<'ctx> OriginalQsaResidentIndex<'ctx>{
 pub fn device_bytes()->usize{image_bytes()}
 fn new(context:&'ctx Context<'ctx>)->Result<Self>{
  let n=image_bytes().checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
  if context.is_poisoned(){return Err(Error::ContextPoisoned)}
  if context.allocated_bytes().checked_add(n).is_none_or(|x|x>context.budget_bytes())||context.memory_info()?.0<n{return Err(Error::BudgetExceeded)}
  let mut s=Self{context,origin:Rc::new(Origin),epoch:0,coverage:Rc::new(Coverage{end:Cell::new(0)}),end:0,image:std::array::from_fn(|_|None),copy:None,failed:false,in_flight:false,unpublished:false,pool:Rc::new(RefCell::new(Vec::new()))};
  let op=(||->Result<()>{s.copy=Some(Transfer::new()?);
   // One-time bounded initialization, never a whole host index image. Each
   // upload owns its actual staging until completion; no 33MiB host allocation.
   let zero=[0u8;65536];for(i,n)in [sizes()[0],1536,512,4].into_iter().enumerate(){
    s.image[i]=Some(context.allocate(n)?);let b=s.image[i].as_mut().ok_or(Error::ContextPoisoned)?;
    for offset in (0..n).step_by(zero.len()){b.copy_from_range(offset,&zero[..(n-offset).min(zero.len())]).map_err(|e|{if !matches!(e,Error::HostAllocation){context.poison();context.retain_driver();}e})?;}
   }if context.memory_info()?.0<RESERVE{return Err(Error::BudgetExceeded)}Ok(())})();
  if let Err(e)=op{return combine(Err(e),s.close())}Ok(s)
 }
 pub fn is_failed(&self)->bool{self.failed||self.context.is_poisoned()}
 pub fn allocated_bytes(&self)->usize{self.image.iter().flatten().map(DeviceBuffer::len).sum()}
 pub fn next_position(&self)->usize{self.end}
 pub fn validate_context(&self,c:&Context<'_>)->Result<()>{if !std::ptr::eq(c,self.context){return Err(Error::ContextMismatch)}self.validate()}
 pub(super) fn validate(&self)->Result<()>{if self.is_failed()||self.copy.is_none(){return Err(Error::ContextPoisoned)}
  for(i,n)in [sizes()[0],1536,512,4].into_iter().enumerate(){let b=self.image[i].as_ref().ok_or(Error::ContextPoisoned)?;if !std::ptr::eq(b.context,self.context)||b.len()!=n{return Err(Error::InvalidQwenShape)}b.handle.ok_or(Error::ContextPoisoned)?.validate_projection_extent(n,4)?;}Ok(())}
 pub fn validate_checkpoint(&self,s:&OriginalQsaIndexCheckpoint<'ctx>)->Result<()>{self.validate()?;
  if !Rc::ptr_eq(&self.origin,&s.0.origin)||self.epoch!=s.0.epoch||s.0.end>s.0.coverage.end.get()||s.0.end>crate::serving_context::geometry().cells()||!std::ptr::eq(self.context,s.0.bytes.context)||s.0.bytes.len()!=CHECKPOINT_BYTES{return Err(Error::InvalidQwenShape)}Ok(())}
 pub(super) fn h(&self,i:usize,o:usize,n:usize)->Result<ffi::BufferHandle>{let b=self.image[i].as_ref().ok_or(Error::ContextPoisoned)?;b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.len(),o,n)}
 pub(super) fn copy_ranges(&mut self,ws:&mut NativeBatchWorkspace<'ctx>,ranges:&[(ffi::BufferHandle,ffi::BufferHandle,usize)])->Result<()>{
  self.validate()?;ws.validate_context(self.context)?;
  let mut copies=Vec::new();copies.try_reserve_exact(ranges.len()).map_err(|_|Error::HostAllocation)?;
  for(src,dst,n)in ranges{if *n==0||src.overlaps(*n,*dst,*n){return Err(Error::OutputAliasesInput)}src.validate_projection_extent(*n,1)?;dst.validate_projection_extent(*n,1)?;copies.push((src.qwen_address(),dst.qwen_address(),*n));}
  let result=self.copy.as_ref().ok_or(Error::ContextPoisoned)?.copy(self.context,ws,&copies);
  if result.is_err(){self.failed=true}result
 }
 pub fn checkpoint(&mut self,ws:&mut NativeBatchWorkspace<'ctx>)->Result<OriginalQsaIndexCheckpoint<'ctx>>{self.validate()?;if self.in_flight||self.unpublished{return Err(Error::InvalidQwenShape)}self.save(ws)}
 /// A checkpoint buffer: a pooled one, else a new allocation under the usual admission.
 fn checkpoint_buffer(&self)->Result<DeviceBuffer<'ctx>>{
  if let Some(b)=self.pool.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.pop(){if std::ptr::eq(b.context,self.context)&&b.len()==CHECKPOINT_BYTES&&b.handle.is_some(){return Ok(b)}let _=b.release();}
  let n=CHECKPOINT_BYTES+RESERVE;if self.context.allocated_bytes().checked_add(n).is_none_or(|x|x>self.context.budget_bytes())||self.context.memory_info()?.0<n{return Err(Error::BudgetExceeded)}
  self.context.allocate(CHECKPOINT_BYTES)
 }
 /// The four checkpoint copies of the current image into `h` (index image -> checkpoint bytes).
 fn save_ranges(&self,h:ffi::BufferHandle)->Result<[(ffi::BufferHandle,ffi::BufferHandle,usize);4]>{
  Ok([(self.h(1,0,1536)?,h.checked_subspan(CHECKPOINT_BYTES,0,1536)?,1536),(self.h(2,0,512)?,h.checked_subspan(CHECKPOINT_BYTES,1536,512)?,512),(self.h(0,self.end/4*512,512)?,h.checked_subspan(CHECKPOINT_BYTES,2048,512)?,512),(self.h(3,0,4)?,h.checked_subspan(CHECKPOINT_BYTES,2560,4)?,4)])
 }
 fn saved(&self,b:DeviceBuffer<'ctx>)->OriginalQsaIndexCheckpoint<'ctx>{
  OriginalQsaIndexCheckpoint(Rc::new(Saved{origin:self.origin.clone(),epoch:self.epoch,coverage:self.coverage.clone(),end:self.end,bytes:b,pool:Rc::downgrade(&self.pool)}))
 }
 pub(super) fn save(&mut self,ws:&mut NativeBatchWorkspace<'ctx>)->Result<OriginalQsaIndexCheckpoint<'ctx>>{
  let b=self.checkpoint_buffer()?;let h=b.handle.ok_or(Error::ContextPoisoned)?;
  let op=self.save_ranges(h).and_then(|ranges|self.copy_ranges(ws,&ranges));
  if let Err(e)=op{if self.context.is_poisoned(){std::mem::forget(b)}else{let _=b.release();}return Err(e)}
  Ok(self.saved(b))
 }
 /// `checkpoint` of several committed images at once, AFTER the caller fenced every writer of them (the verifier's
 /// commit event): one stream-ordered batch of copies and one stream drain, without the context-wide synchronize a
 /// lone checkpoint makes (that waited for the adaptive expert swaps and the draft too). Same bytes as `checkpoint`.
 pub(crate) fn checkpoint_fenced_all(indices:&mut [&mut OriginalQsaResidentIndex<'ctx>],ws:&mut NativeBatchWorkspace<'ctx>)->Result<Vec<OriginalQsaIndexCheckpoint<'ctx>>>{
  let first=indices.first().ok_or(Error::InvalidQwenShape)?.context;
  for i in indices.iter(){i.validate()?;if !std::ptr::eq(i.context,first){return Err(Error::ContextMismatch)}if i.in_flight||i.unpublished{return Err(Error::InvalidQwenShape)}}
  ws.validate_context(first)?;
  let mut buffers:Vec<DeviceBuffer<'ctx>>=Vec::new();buffers.try_reserve_exact(indices.len()).map_err(|_|Error::HostAllocation)?;
  let mut copies=Vec::new();copies.try_reserve_exact(4*indices.len()).map_err(|_|Error::HostAllocation)?;
  let staged=(||->Result<()>{for i in indices.iter(){let b=i.checkpoint_buffer()?;let h=b.handle.ok_or(Error::ContextPoisoned)?;buffers.push(b);
   for(src,dst,n)in i.save_ranges(h)?{if n==0||src.overlaps(n,dst,n){return Err(Error::OutputAliasesInput)}src.validate_projection_extent(n,1)?;dst.validate_projection_extent(n,1)?;copies.push((src.qwen_address(),dst.qwen_address(),n));}}Ok(())})();
  let copied=staged.and_then(|()|indices[0].copy.as_ref().ok_or(Error::ContextPoisoned)?.copy_fenced(first,ws,&copies));
  if let Err(e)=copied{for i in indices.iter_mut(){i.failed=true}for b in buffers{if first.is_poisoned(){std::mem::forget(b)}else{let _=b.release();}}return Err(e)}
  Ok(indices.iter().zip(buffers).map(|(i,b)|i.saved(b)).collect())
 }
 pub fn restore(&mut self,ws:&mut NativeBatchWorkspace<'ctx>,s:&OriginalQsaIndexCheckpoint<'ctx>)->Result<()>{if self.in_flight{return Err(Error::InvalidQwenShape)}self.restore_private(ws,s)}
 pub(super) fn restore_private(&mut self,ws:&mut NativeBatchWorkspace<'ctx>,s:&OriginalQsaIndexCheckpoint<'ctx>)->Result<()>{self.validate_checkpoint(s)?;
  let h=s.0.bytes.handle.ok_or(Error::ContextPoisoned)?;
  self.copy_ranges(ws,&[(h.checked_subspan(CHECKPOINT_BYTES,0,1536)?,self.h(1,0,1536)?,1536),(h.checked_subspan(CHECKPOINT_BYTES,1536,512)?,self.h(2,0,512)?,512),(h.checked_subspan(CHECKPOINT_BYTES,2048,512)?,self.h(0,s.0.end/4*512,512)?,512),(h.checked_subspan(CHECKPOINT_BYTES,2560,4)?,self.h(3,0,4)?,4)])?;
  self.coverage.end.set(self.coverage.end.get().min(s.0.end));self.coverage=Rc::new(Coverage{end:Cell::new(s.0.end)});self.end=s.0.end;self.unpublished=false;Ok(())
 }
 pub(super) fn placed<R>(&mut self,w:&mut QsaPromptIndexWorkspace<'ctx>,f:impl FnOnce(&mut QsaPromptIndexWorkspace<'ctx>)->Result<R>)->Result<R>{
  self.validate()?;if !std::ptr::eq(self.context,w.context){return Err(Error::ContextMismatch)}
  struct Placement<'a,'ctx>{owner:&'a mut OriginalQsaResidentIndex<'ctx>,workspace:&'a mut QsaPromptIndexWorkspace<'ctx>,sizes:[usize;4]}
  impl Drop for Placement<'_, '_>{fn drop(&mut self){for i in 0..4{std::mem::swap(&mut self.owner.image[i],&mut self.workspace.buffers[i]);self.workspace.sizes[i]=self.sizes[i];}if self.workspace.is_failed(){self.owner.failed=true}}}
  let image_sizes=[sizes()[0],1536,512,4];let sizes=std::array::from_fn(|i|w.sizes[i]);for i in 0..4{std::mem::swap(&mut self.image[i],&mut w.buffers[i]);w.sizes[i]=image_sizes[i];}
  let placement=Placement{owner:self,workspace:w,sizes};f(&mut *placement.workspace)
 }
 pub fn reset(&mut self,ws:&mut NativeBatchWorkspace<'ctx>)->Result<()>{self.validate()?;if self.in_flight{return Err(Error::InvalidQwenShape)}ws.validate_context(self.context)?;
  let epoch=self.epoch.checked_add(1).ok_or(Error::InvalidQwenShape)?;let zero=[0u8;1536];
  for b in self.image[1..].iter_mut().flatten(){let n=b.len();b.copy_from(&zero[..n]).map_err(|e|{if !matches!(e,Error::HostAllocation){self.context.poison();self.context.retain_driver();}e})?;}
  self.image[0].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0,&zero[..512]).map_err(|e|{if !matches!(e,Error::HostAllocation){self.context.poison();self.context.retain_driver();}e})?;
  self.coverage.end.set(0);self.coverage=Rc::new(Coverage{end:Cell::new(0)});self.end=0;self.epoch=epoch;self.unpublished=false;Ok(())
 }
 pub(super) fn provisional_end(&mut self,end:usize){self.end=end;self.coverage.end.set(end);}
 pub fn close(mut self)->Result<()>{self.close_inner()}
 fn close_inner(&mut self)->Result<()>{self.failed=true;let mut result=Ok(());
  if let Ok(mut pool)=self.pool.try_borrow_mut(){for b in pool.drain(..){if self.context.is_poisoned(){std::mem::forget(b)}else{result=combine(result,b.release())}}}
  if let Some(m)=self.copy.take(){if self.context.is_poisoned()||self.in_flight{std::mem::forget(m);result=Err(Error::ContextPoisoned)}else{drop(m)}}
  for b in &mut self.image{if let Some(b)=b.take(){if self.context.is_poisoned()||self.in_flight{std::mem::forget(b);result=combine(result,Err(Error::ContextPoisoned))}else{result=combine(result,b.release())}}}result
 }
}
/// The part of the image a verifier window can disturb and the accepted-prefix graph does not put back (a checkpoint's four pieces):
/// the tail, `dead`, the pooled row of the block in progress (`end / 4`, the spare) and the block position. Read before a window
/// and written back to undo it (`OriginalVerifyQsaJournal::discard_window`); the device must be idle.
impl<'ctx> OriginalQsaResidentIndex<'ctx>{
 pub(crate) const WINDOW_STATE_BYTES:usize=CHECKPOINT_BYTES;
 pub(crate) fn read_window_state(&self,out:&mut [u8])->Result<()>{
  self.validate()?;if out.len()!=CHECKPOINT_BYTES{return Err(Error::InvalidSize)}
  let(tail,rest)=out.split_at_mut(1536);let(dead,rest)=rest.split_at_mut(512);let(row,block)=rest.split_at_mut(512);
  self.image[1].as_ref().ok_or(Error::ContextPoisoned)?.copy_to_range(0,tail)?;
  self.image[2].as_ref().ok_or(Error::ContextPoisoned)?.copy_to_range(0,dead)?;
  self.image[0].as_ref().ok_or(Error::ContextPoisoned)?.copy_to_range(self.end/4*512,row)?;
  self.image[3].as_ref().ok_or(Error::ContextPoisoned)?.copy_to_range(0,block)
 }
 pub(crate) fn write_window_state(&mut self,bytes:&[u8])->Result<()>{
  self.validate()?;if bytes.len()!=CHECKPOINT_BYTES{return Err(Error::InvalidSize)}
  let at=self.end/4*512;
  let result=(||->Result<()>{
   self.image[1].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0,&bytes[..1536])?;
   self.image[2].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0,&bytes[1536..2048])?;
   self.image[0].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(at,&bytes[2048..2560])?;
   self.image[3].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0,&bytes[2560..])
  })();
  if result.is_err(){self.failed=true}result
 }
}
impl Drop for OriginalQsaResidentIndex<'_>{fn drop(&mut self){let _=self.close_inner();}}
/// Prefix-cache transfer of the index image (`docs/prefix-cache.md`): the pooled key rows (512 B per 4-cell block)
/// below the checkpoint's end are plain device bytes, and the checkpoint carries the rest (the running pooling state
/// and the tail row). A parked prefix is therefore `rows` bytes plus `CHECKPOINT_BYTES` of tail, and importing one
/// mints a checkpoint of THIS image's lineage (a parked one belongs to no lineage).
impl<'ctx> OriginalQsaResidentIndex<'ctx>{
 /// Bytes of one pooled key row (four cells).
 pub const ROW_BYTES:usize=512;
 /// Bytes of a checkpoint's tail (`export_tail`).
 pub const TAIL_BYTES:usize=CHECKPOINT_BYTES;
 /// Copy the pooled key rows `first_row..first_row + rows` (all below the current end / 4) to the host.
 pub fn export_rows(&self,first_row:usize,rows:usize,out:&mut Vec<u8>)->Result<()>{
  self.validate()?;if self.in_flight||self.unpublished{return Err(Error::InvalidQwenShape)}
  if rows==0||first_row.checked_add(rows).is_none_or(|e|e>self.end/4){return Err(Error::InvalidQwenShape)}
  out.clear();out.try_reserve_exact(rows*Self::ROW_BYTES).map_err(|_|Error::HostAllocation)?;out.resize(rows*Self::ROW_BYTES,0);
  self.image[0].as_ref().ok_or(Error::ContextPoisoned)?.copy_to_range(first_row*Self::ROW_BYTES,out)
 }
 /// The bytes of a checkpoint of this lineage: everything `import` needs besides the rows below its end.
 pub fn export_tail(&self,s:&OriginalQsaIndexCheckpoint<'ctx>)->Result<Vec<u8>>{
  self.validate()?;self.validate_checkpoint(s)?;
  let mut out=vec![0u8;CHECKPOINT_BYTES];s.0.bytes.copy_to_range(0,&mut out)?;Ok(out)
 }
 /// Write the parked spans `(first_row, bytes)` and the tail `tail` (exported at position `end`), set the image's end
 /// and return a fresh checkpoint of it. The rows below `end / 4` that no span names must already hold the prefix.
 pub fn import(&mut self,ws:&mut NativeBatchWorkspace<'ctx>,spans:&[(usize,&[u8])],tail:&[u8],end:usize)->Result<OriginalQsaIndexCheckpoint<'ctx>>{
  self.validate()?;if self.in_flight{return Err(Error::InvalidQwenShape)}
  if tail.len()!=CHECKPOINT_BYTES||end>crate::serving_context::geometry().cells(){return Err(Error::InvalidQwenShape)}
  for(first,bytes)in spans{if bytes.is_empty()||bytes.len()%Self::ROW_BYTES!=0||first.checked_add(bytes.len()/Self::ROW_BYTES).is_none_or(|e|e>end/4){return Err(Error::InvalidQwenShape)}}
  for(first,bytes)in spans{self.image[0].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(first*Self::ROW_BYTES,bytes)?;}
  let mut b=self.checkpoint_buffer()?;
  if let Err(e)=b.copy_from(tail){if self.context.is_poisoned(){std::mem::forget(b)}else{let _=b.release();}return Err(e)}
  let parked=OriginalQsaIndexCheckpoint(Rc::new(Saved{origin:self.origin.clone(),epoch:self.epoch,coverage:Rc::new(Coverage{end:Cell::new(end)}),end,bytes:b,pool:Rc::downgrade(&self.pool)}));
  self.restore_private(ws,&parked)?;drop(parked);
  self.save(ws)
 }
}
/// Actual pending index batch. Forgetting it leaves owner in-flight/refusing new
/// use; dropping without an explicit replay likewise refuses publication.
pub struct OriginalQsaIndexBatch<'index,'weights,'ctx>{pub(super) owner:&'index mut OriginalQsaResidentIndex<'ctx>,pub(super) start:OriginalQsaIndexCheckpoint<'ctx>,pub(super) raw:Option<DeviceBuffer<'ctx>>,pub(super) gamma:&'weights DeviceBuffer<'ctx>,pub(super) rows:usize}
impl<'index,'weights,'ctx> OriginalQsaIndexBatch<'index,'weights,'ctx>{
 pub fn first_position(&self)->usize{self.start.next_position()}pub fn rows(&self)->usize{self.rows}
 pub fn commit_prefix(&mut self,ws:&mut NativeBatchWorkspace<'ctx>,workspace:&mut QsaPromptIndexWorkspace<'ctx>,accepted:usize)->Result<OriginalQsaIndexCheckpoint<'ctx>>{
  if !self.owner.in_flight||self.raw.is_none()||accepted>self.rows{return Err(Error::InvalidQwenShape)}if accepted==self.rows{if self.owner.end!=self.start.next_position()+self.rows{return Err(Error::InvalidQwenShape)}let saved=self.owner.save(ws)?;self.owner.in_flight=false;self.owner.unpublished=false;if let Some(raw)=self.raw.take(){raw.release()?;}return Ok(saved)}self.owner.restore_private(ws,&self.start)?;
  if accepted>0{let raw=self.raw.as_ref().ok_or(Error::ContextPoisoned)?;let rh=raw.handle.ok_or(Error::ContextPoisoned)?;let gh=self.gamma.handle.ok_or(Error::ContextPoisoned)?;
   self.owner.placed(workspace,|w|w.replay_resident_prefix(self.start.next_position(),accepted,rh,gh,ws))?;
  }
  self.owner.end=self.start.next_position()+accepted;self.owner.coverage.end.set(self.owner.end);
  let saved=self.owner.save(ws)?;self.owner.in_flight=false;self.owner.unpublished=false;if let Some(raw)=self.raw.take(){raw.release()?;}Ok(saved)
 }
 pub fn abort(&mut self,ws:&mut NativeBatchWorkspace<'ctx>,workspace:&mut QsaPromptIndexWorkspace<'ctx>)->Result<OriginalQsaIndexCheckpoint<'ctx>>{self.commit_prefix(ws,workspace,0)}
}
impl Drop for OriginalQsaIndexBatch<'_, '_, '_>{fn drop(&mut self){if let Some(b)=self.raw.take(){if self.owner.context.is_poisoned(){std::mem::forget(b)}else{drop(b)}}// A genuinely drained but abandoned batch is not published. Permit explicit
// restore of its authentic checkpoint after the exclusive borrow ends, while
// checkpoint()/new work refuses this unpublished live image. Forgetting the
// whole batch never runs Drop and leaves in_flight latched.
self.owner.in_flight=false;}}

#[cfg(all(feature="cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width="64"))]
#[path="qsa_verification_commit.rs"]
pub(crate) mod verification_commit;
