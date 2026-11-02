//! Literal Verifier QSA commit over the ACTUAL twelve resident index images.
//! Owns those images; it never constructs an earlier checkpoint from final data.
//! Child of qsa_resident_index. All graph aggregates retain this same Rc journal.
use super::*;
use crate::original_verify::{OriginalVerifyBank,OriginalVerifyGdnJournal};
use crate::original_verify::abi::{Arg,Command};
use crate::OriginalCapture;
use std::cell::RefCell;
/// Resolved Original analytic constants, and actual optional retained device
/// tables. Process policy is fixed before capture by the genuine model adapter.
#[derive(Clone,Copy)]
pub struct OriginalVerifyRope<'a,'ctx>{pub theta_scale:f32,pub freq_scale:f32,pub corr_low:f32,pub corr_high:f32,pub ext_factor:f32,pub magnitude:f32,pub positions:Option<&'a DeviceBuffer<'ctx>>,pub angles:Option<(&'a DeviceBuffer<'ctx>,&'a DeviceBuffer<'ctx>,usize)>}
impl OriginalVerifyRope<'_, '_>{fn validate(&self,c:&Context<'_>,capacity:usize)->Result<()>{
 for v in [self.theta_scale,self.freq_scale,self.corr_low,self.corr_high,self.ext_factor,self.magnitude]{if !v.is_finite(){return Err(Error::InvalidQwenShape)}}if self.theta_scale<=0.0||self.freq_scale<=0.0||self.ext_factor<0.0||self.magnitude<=0.0{return Err(Error::InvalidQwenShape)}
 if let Some(p)=self.positions{whole(c,p,capacity*3*4)?;}if let Some((cos,sin,n))=self.angles{if n==0||n>i32::MAX as usize{return Err(Error::InvalidSize)}let bytes=n.checked_mul(32*4).ok_or(Error::InvalidSize)?;whole(c,cos,bytes)?;whole(c,sin,bytes)?;if overlaps(cos,sin)?{return Err(Error::OutputAliasesInput)}}Ok(())
}}
fn whole(c:&Context<'_>,b:&DeviceBuffer<'_>,bytes:usize)->Result<u64>{if !std::ptr::eq(c,b.context){return Err(Error::ContextMismatch)}if b.len()!=bytes{return Err(Error::ShapeMismatch{expected:bytes,actual:b.len()})}let h=b.handle.ok_or(Error::ContextPoisoned)?;h.validate_projection_extent(bytes,4)?;Ok(h.qwen_address())}
fn overlaps(a:&DeviceBuffer<'_>,b:&DeviceBuffer<'_>)->Result<bool>{Ok(a.handle.ok_or(Error::ContextPoisoned)?.overlaps(a.len(),b.handle.ok_or(Error::ContextPoisoned)?,b.len()))}
/// Addresses of one QSA layer's fixed owners (see `OriginalVerifyQsaJournal::window_addresses`).
pub(crate) struct OriginalVerifyQsaWindowAddresses{pub resident:[u64;4],pub table:u64,pub host:[u64;4],pub resolver:[u64;7],pub slots:usize,pub pooled:u64,pub pooled_bytes:usize,pub dead:u64,pub dead_bytes:usize}
struct Live{generation:u64,position:usize,rows:usize,armed:bool}
/// Actual source gamma references, table owners and index images stay alive
/// through ALL graph captures/replays and accepted-prefix commits.
/// The verifier retains both Original QSA state owners.  The index image alone
/// is insufficient: upstream `verify.cpp` appends the real K/V projections
/// before the indexer and resolves attention from that same K/V prefix.
pub struct OriginalVerifyQsaJournal<'a,'ctx>{context:&'ctx Context<'ctx>,indices:[RefCell<OriginalQsaResidentIndex<'ctx>>;12],mapped:[RefCell<OriginalQsaMappedJournal<'ctx>>;12],gamma:[&'a DeviceBuffer<'ctx>;12],rope:OriginalVerifyRope<'a,'ctx>,live:RefCell<Live>,failed:Cell<bool>,
 /// `set_window_snapshots`: the index state (12 x `WINDOW_STATE_BYTES`) and the PLE history image at the start of every window, for `discard_window`.
 snapshots:Cell<bool>,snapshot:RefCell<Vec<u8>>,ple_snapshot:RefCell<Vec<u8>>}
impl<'a,'ctx> OriginalVerifyQsaJournal<'a,'ctx>{
 pub fn new(context:&'ctx Context<'ctx>,indices:[OriginalQsaResidentIndex<'ctx>;12],mapped:[OriginalQsaMappedJournal<'ctx>;12],gamma:[&'a DeviceBuffer<'ctx>;12],rope:OriginalVerifyRope<'a,'ctx>)->Result<Rc<Self>>{
  let end=indices[0].next_position();for(i,m)in indices.iter().zip(mapped.iter()){i.validate_context(context)?;m.validate_context(context)?;if i.in_flight||i.unpublished||i.end!=end||m.next_position()!=end{return Err(Error::InvalidQwenShape)}}
  for g in gamma{whole(context,g,512)?;for i in &indices{for b in i.image.iter().flatten(){if overlaps(g,b)?{return Err(Error::OutputAliasesInput)}}}}
  rope.validate(context,crate::serving_context::geometry().cells())?;
  for i in &indices{for b in i.image.iter().flatten(){if let Some(p)=rope.positions{if overlaps(p,b)?{return Err(Error::OutputAliasesInput)}}if let Some((cos,sin,_))=rope.angles{if overlaps(cos,b)?||overlaps(sin,b)?{return Err(Error::OutputAliasesInput)}}}}
  Ok(Rc::new(Self{context,indices:indices.map(RefCell::new),mapped:mapped.map(RefCell::new),gamma,rope,live:RefCell::new(Live{generation:0,position:end,rows:0,armed:false}),failed:Cell::new(false),snapshots:Cell::new(false),snapshot:RefCell::new(Vec::new()),ple_snapshot:RefCell::new(Vec::new())}))
 }
 pub fn validate_context(&self,c:&Context<'_>)->Result<()>{if !std::ptr::eq(c,self.context){return Err(Error::ContextMismatch)}if self.failed.get()||c.is_poisoned(){return Err(Error::ContextPoisoned)}for(i,m)in self.indices.iter().zip(self.mapped.iter()){let i=i.try_borrow().map_err(|_|Error::InvalidQwenShape)?;let m=m.try_borrow().map_err(|_|Error::InvalidQwenShape)?;i.validate_context(c)?;m.validate_context(c)?;if i.next_position()!=m.next_position(){return Err(Error::InvalidQwenShape)}}Ok(())}
 pub(crate) fn identity(&self)->usize{self as *const Self as usize}
 /// Only driver siblings can bind actual image pointers into captured kernels.
 /// The aggregate retains this actual owner after the short borrow ends.
 pub(crate) fn with_image<R>(&self,layer:usize,consume:impl FnOnce([&DeviceBuffer<'ctx>;4],&DeviceBuffer<'ctx>)->Result<R>)->Result<R>{self.validate_context(self.context)?;if layer>=12{return Err(Error::InvalidQwenShape)}let i=self.indices[layer].try_borrow().map_err(|_|Error::InvalidQwenShape)?;consume([i.image[0].as_ref().ok_or(Error::ContextPoisoned)?,i.image[1].as_ref().ok_or(Error::ContextPoisoned)?,i.image[2].as_ref().ok_or(Error::ContextPoisoned)?,i.image[3].as_ref().ok_or(Error::ContextPoisoned)?],self.gamma[layer])}
 pub(crate) fn with_committed_index<R>(&self,layer:usize,consume:impl FnOnce(&mut OriginalQsaResidentIndex<'ctx>)->Result<R>)->Result<R>{self.validate_context(self.context)?;if layer>=12||self.live.try_borrow().map_err(|_|Error::InvalidQwenShape)?.armed{return Err(Error::InvalidQwenShape)}let mut i=self.indices[layer].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;if i.in_flight||i.unpublished{return Err(Error::InvalidQwenShape)}consume(&mut i)}
 /// `with_committed_index(.., checkpoint)` of all twelve layers in one fenced batch (`checkpoint_fenced_all`): the
 /// caller (the verifier) has waited its commit event, the only writer of these images.
 pub(crate) fn checkpoint_committed_all(&self,ws:&mut NativeBatchWorkspace<'ctx>)->Result<[OriginalQsaIndexCheckpoint<'ctx>;12]>{
  self.validate_context(self.context)?;if self.live.try_borrow().map_err(|_|Error::InvalidQwenShape)?.armed{return Err(Error::InvalidQwenShape)}
  let mut held=Vec::new();held.try_reserve_exact(12).map_err(|_|Error::HostAllocation)?;
  for i in &self.indices{held.push(i.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?)}
  let mut refs:Vec<&mut OriginalQsaResidentIndex<'ctx>>=held.iter_mut().map(|i|&mut **i).collect();
  let saved=OriginalQsaResidentIndex::checkpoint_fenced_all(&mut refs,ws)?;
  saved.try_into().map_err(|_|Error::InvalidQwenShape)
 }
 /// Access to the genuine mapped K/V owner is restricted to the driver graph
 /// bridge.  A caller cannot mint a prefix from an index snapshot.
 pub(crate) fn with_committed_mapped<R>(&self,layer:usize,consume:impl FnOnce(&mut OriginalQsaMappedJournal<'ctx>)->Result<R>)->Result<R>{self.validate_context(self.context)?;if layer>=12||self.live.try_borrow().map_err(|_|Error::InvalidQwenShape)?.armed{return Err(Error::InvalidQwenShape)}let mut m=self.mapped[layer].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;consume(&mut m)}
 /// The resolved Original RoPE constants and optional retained tables (read only).
 pub(crate) fn rope(&self)->OriginalVerifyRope<'a,'ctx>{self.rope}
 /// Fixed device addresses the captured window kernels of one QSA layer bind: the streamed INT8 KV
 /// (resident pools, page table, host copy, resolver) and the index image's pooled keys and spare key.
 /// Read only; the window recorder may call it while a window is armed because no state changes.
 pub(crate) fn window_addresses(&self,layer:usize)->Result<OriginalVerifyQsaWindowAddresses>{
  self.validate_context(self.context)?;if layer>=12{return Err(Error::InvalidQwenShape)}
  let (resident,table,host,resolver,slots)=self.mapped[layer].try_borrow().map_err(|_|Error::InvalidQwenShape)?.window_kv_addresses()?;
  let i=self.indices[layer].try_borrow().map_err(|_|Error::InvalidQwenShape)?;
  let pooled=i.image[0].as_ref().ok_or(Error::ContextPoisoned)?;let dead=i.image[2].as_ref().ok_or(Error::ContextPoisoned)?;
  let address=|b:&DeviceBuffer<'ctx>|->Result<u64>{Ok(b.handle.ok_or(Error::ContextPoisoned)?.qwen_address())};
  Ok(OriginalVerifyQsaWindowAddresses{resident,table,host,resolver,slots,pooled:address(pooled)?,pooled_bytes:pooled.len(),dead:address(dead)?,dead_bytes:dead.len()})
 }
 pub fn allocated_bytes(&self)->usize{self.indices.iter().map(|i|i.borrow().allocated_bytes()).sum::<usize>()+self.mapped.iter().map(|m|m.borrow().allocated_bytes()).sum::<usize>()}
 pub(crate) fn begin_window(&self,bank:&OriginalVerifyBank<'ctx>)->Result<()>{
  self.validate_context(self.context)?;bank.validate_context(self.context)?;let mut live=self.live.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;if live.armed{return Err(Error::InvalidQwenShape)}
  let (generation,position,rows)=bank.staged_window()?;for(i,m)in self.indices.iter().zip(self.mapped.iter()){let i=i.try_borrow().map_err(|_|Error::InvalidQwenShape)?;let m=m.try_borrow().map_err(|_|Error::InvalidQwenShape)?;if i.in_flight||i.unpublished||i.end!=position||m.next_position()!=position{return Err(Error::InvalidQwenShape)}}
  // The NaN guard's undo (`discard_window`): the state a window disturbs, as it stands before this one. The device is idle here (the
  // previous commit was waited), so these are plain synchronous reads; off, nothing is read.
  if self.snapshots.get(){
   let n=OriginalQsaResidentIndex::WINDOW_STATE_BYTES;let mut snapshot=self.snapshot.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;
   snapshot.clear();snapshot.try_reserve_exact(12*n).map_err(|_|Error::HostAllocation)?;snapshot.resize(12*n,0);
   for(layer,i)in self.indices.iter().enumerate(){let i=i.try_borrow().map_err(|_|Error::InvalidQwenShape)?;i.read_window_state(&mut snapshot[layer*n..(layer+1)*n])?;}
  }
  // All immutable borrows above are gone. This single-thread-affine owner
  // has no escaping RefMut; the fixed pass performs no fallible allocation.
  for i in &self.indices{let mut i=i.borrow_mut();i.in_flight=true;i.unpublished=true;}*live=Live{generation,position,rows,armed:true};Ok(())
 }
 /// Recorded before the layer's first append; actual prior tail survives the
 /// full provisional window and is restored by the accepted-prefix graph.
 pub fn capture_tail_snapshot(&self,journal:&OriginalVerifyGdnJournal<'_, 'ctx>,capture:&mut OriginalCapture<'_, 'ctx>,layer:usize)->Result<()>{
  self.validate_context(journal.context())?;if layer>=12{return Err(Error::InvalidQwenShape)}let i=self.indices[layer].try_borrow().map_err(|_|Error::InvalidQwenShape)?;
  journal.submit(capture,vec![Command::new("verify_copy_from_mapped_kernel",[1,1,1],[256,1,1],0,vec![Arg::Address(journal.address("tail_snap",layer*1536,1536)?),Arg::Address(i.h(1,0,1536)?.qwen_address()),Arg::I64(96)])?])
 }
 /// EXACT Original commit: restore prewindow tail, append all maxT raw rows
 /// using accepted positions or -1. No batched-prompt rounding substitution.
 pub fn capture_commit_layer(&self,journal:&OriginalVerifyGdnJournal<'_, 'ctx>,capture:&mut OriginalCapture<'_, 'ctx>,layer:usize)->Result<()>{
  self.validate_context(journal.context())?;if layer>=12{return Err(Error::InvalidQwenShape)}let i=self.indices[layer].try_borrow().map_err(|_|Error::InvalidQwenShape)?;let t=journal.geometry().max_t;
  journal.submit(capture,vec![Command::new("verify_copy_from_mapped_kernel",[1,1,1],[256,1,1],0,vec![Arg::Address(i.h(1,0,1536)?.qwen_address()),Arg::Address(journal.address("tail_snap",layer*1536,1536)?),Arg::I64(96)])?])?;
  drop(i);self.capture_append(journal,capture,layer,0,t,true)
 }
 /// draft-round (`LELEKA_DRAFT_FUSED_COMMIT=on`): the twelve layers' `capture_commit_layer` (tail restore + all `max_t` row appends) in ONE launch (`draft_commit_qsa_layers`,
 /// one block per layer, rows in order). Only the analytic RoPE variant (`verify_qsa_append_analytic`) is fused: with retained angle tables it returns `Ok(false)` and records nothing.
 pub(crate) fn capture_commit_fused(&self,journal:&OriginalVerifyGdnJournal<'_, 'ctx>,capture:&mut OriginalCapture<'_, 'ctx>)->Result<bool>{
  self.validate_context(journal.context())?;let r=self.rope;if r.angles.is_some(){return Ok(false)}
  let t=journal.geometry().max_t;if t==0||t>8{return Err(Error::InvalidQwenShape)}
  let mut tail=[0u64;12];let mut dead=[0u64;12];let mut pooled=[0u64;12];let mut block_pos=[0u64;12];let mut gamma=[0u64;12];
  for layer in 0..12{
   let i=self.indices[layer].try_borrow().map_err(|_|Error::InvalidQwenShape)?;
   tail[layer]=i.h(1,0,1536)?.qwen_address();dead[layer]=i.h(2,0,512)?.qwen_address();
   pooled[layer]=i.h(0,0,i.image[0].as_ref().ok_or(Error::ContextPoisoned)?.len())?.qwen_address();block_pos[layer]=i.h(3,0,4)?.qwen_address();
   gamma[layer]=whole(self.context,self.gamma[layer],512)?;
  }
  let raw=journal.address("idx_raw_L",0,512)?;let snap=journal.address("tail_snap",0,1536)?;let commit=journal.address("commit",0,(t+2)*4)?;
  // affine layout: the row append of (layer, row) binds idx_raw_L + (layer * t + row) * 512 and the tail snapshot of a layer is at + layer * 1536 (checked at the far end)
  if journal.address("idx_raw_L",(11*t+t-1)*512,512)?!=raw+((11*t+t-1)*512)as u64||journal.address("tail_snap",11*1536,1536)?!=snap+(11*1536)as u64
   ||journal.address("commit",(2+t-1)*4,4)?!=commit+((2+t-1)*4)as u64{return Err(Error::InvalidQwenShape)}
  let positions=r.positions.map(|b|whole(self.context,b,crate::serving_context::geometry().cells()*12)).transpose()?.unwrap_or(0);
  let pack=|a:f32,b:f32|(a.to_bits()as u64)|((b.to_bits()as u64)<<32);
  let mut words:Vec<u64>=Vec::with_capacity(5*12+7+4);
  for v in [&tail,&dead,&pooled,&block_pos,&gamma]{words.extend_from_slice(v)}
  words.extend_from_slice(&[raw,snap,commit,positions,t as u64,journal.geometry().max_cells as u64,0]);
  words.extend_from_slice(&[pack(1e-6,r.theta_scale),pack(r.freq_scale,r.corr_low),pack(r.corr_high,r.ext_factor),pack(r.magnitude,0.0)]);
  journal.submit_launches(capture,vec![crate::original_verify::kernels::Launch::new(&crate::original_verify::draft::DRAFT_COMMIT_QSA,crate::original_verify::draft::E_QSA,[12,1,1],[128,4,1],0,
   vec![crate::original_verify::kernels::A::Words(words)])?])?;
  Ok(true)
 }
 /// Original provisional index append, row by row on the SAME captured stream.
 /// Caller records the tail snapshot before the first group's append.
 pub fn capture_append_rows(&self,journal:&OriginalVerifyGdnJournal<'_, 'ctx>,capture:&mut OriginalCapture<'_, 'ctx>,layer:usize,begin:usize,end:usize)->Result<()>{self.capture_append(journal,capture,layer,begin,end,false)}
 fn capture_append(&self,journal:&OriginalVerifyGdnJournal<'_, 'ctx>,capture:&mut OriginalCapture<'_, 'ctx>,layer:usize,begin:usize,end:usize,commit:bool)->Result<()>{
  self.validate_context(journal.context())?;let t=journal.geometry().max_t;if layer>=12||begin>=end||end>t{return Err(Error::InvalidQwenShape)}let i=self.indices[layer].try_borrow().map_err(|_|Error::InvalidQwenShape)?;let gamma=whole(self.context,self.gamma[layer],512)?;
  let mut commands=Vec::new();commands.try_reserve_exact(end-begin).map_err(|_|Error::HostAllocation)?;let r=self.rope;
  let (name,cos,sin,max_pos)=match r.angles{Some((c,s,n))=>("verify_qsa_append_table",whole(self.context,c,n*128)?,whole(self.context,s,n*128)?,n as i32),None=>("verify_qsa_append_analytic",0,0,0)};
  let positions=r.positions.map(|b|whole(self.context,b,crate::serving_context::geometry().cells()*12)).transpose()?.unwrap_or(0);
  for row in begin..end{commands.push(Command::new(name,[1,1,1],[256,1,1],0,vec![Arg::Address(journal.address("idx_raw_L",(layer*t+row)*512,512)?),Arg::Address(if commit{journal.address("commit",(2+row)*4,4)?}else{journal.address("step",row*16,4)?}),Arg::I32(0),Arg::Address(gamma),Arg::F32(1e-6),Arg::Address(i.h(1,0,1536)?.qwen_address()),Arg::Address(i.h(2,0,512)?.qwen_address()),Arg::Address(i.h(0,0,i.image[0].as_ref().ok_or(Error::ContextPoisoned)?.len())?.qwen_address()),Arg::Address(i.h(3,0,4)?.qwen_address()),Arg::I32(journal.geometry().max_cells as i32),Arg::F32(r.theta_scale),Arg::F32(r.freq_scale),Arg::F32(r.corr_low),Arg::F32(r.corr_high),Arg::F32(r.ext_factor),Arg::F32(r.magnitude),Arg::Address(positions),Arg::Address(cos),Arg::Address(sin),Arg::I32(max_pos)])?);}journal.submit_qsa(capture,commands)
 }
 /// Publish the K/V half of a verifier window only from the append receipts
 /// produced by the full resident QSA sequence.  This is deliberately a
 /// separate, consuming phase: an indexer graph cannot advance K/V coverage.
 pub(crate) fn commit_mapped_prefixes(&self,bank:&OriginalVerifyBank<'ctx>,workspace:&mut NativeBatchWorkspace<'ctx>,appended:[OriginalQsaMappedAppend;12])->Result<()>{
  self.validate_context(self.context)?;workspace.validate_context(self.context)?;
  let live=self.live.try_borrow().map_err(|_|Error::InvalidQwenShape)?;let(generation,position,rows)=bank.staged_window()?;let keep=bank.staged_keep()?;
  if !live.armed||live.generation!=generation||live.position!=position||live.rows!=rows||keep==0||keep>rows{return Err(Error::InvalidQwenShape)}
  for(m,a)in self.mapped.iter().zip(appended.iter()){let m=m.try_borrow().map_err(|_|Error::InvalidQwenShape)?;if a.first_position()!=position||a.rows()!=rows||a.final_prefix().next_position()!=position.checked_add(rows).ok_or(Error::InvalidSize)?{return Err(Error::InvalidQwenShape)}m.validate_prefix(a.final_prefix())?;}
  drop(live);
  for(m,a)in self.mapped.iter().zip(appended){let result=m.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.accept_prefix(workspace,&a,keep);if let Err(e)=result{self.failed.set(true);return Err(e)}}
  Ok(())
 }
 // Called only by the closed graph bridge after its actual commit receipt.
 pub(crate) fn complete_commit(&self,bank:&OriginalVerifyBank<'ctx>)->Result<()>{self.validate_context(self.context)?;let mut live=self.live.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;let (generation,position,rows)=bank.staged_window()?;let keep=bank.staged_keep()?;if !live.armed||live.generation!=generation||live.position!=position||live.rows!=rows||keep==0||keep>rows{return Err(Error::InvalidQwenShape)}let end=position.checked_add(keep).ok_or(Error::InvalidSize)?;
  for i in &self.indices{let i=i.try_borrow().map_err(|_|Error::InvalidQwenShape)?;if !i.in_flight||!i.unpublished{return Err(Error::InvalidQwenShape)}}
  // The window graph appended the actual K/V (resident pool and host copy) before the index images are made visible; publish
  // that K/V half on the host here, after the commit drain, and only then the index half. Do not publish an index-only
  // verifier state: every journal must stand at `position` and every one is advanced together.
  for m in &self.mapped{if m.try_borrow().map_err(|_|Error::InvalidQwenShape)?.next_position()!=position{return Err(Error::InvalidQwenShape)}}
  for m in &self.mapped{m.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.publish_window_rows(position,keep)?;}
  for i in &self.indices{let mut i=i.borrow_mut();i.coverage.end.set(i.coverage.end.get().min(position));i.coverage=Rc::new(Coverage{end:Cell::new(end)});i.end=end;i.in_flight=false;i.unpublished=false;}live.armed=false;Ok(())
 }
 /// Switch on the per-window snapshots `discard_window` needs (the NaN guard, `LELEKA_ORIGINAL_SERVE_NAN_GUARD=on`). They cost twelve small
 /// device-to-host reads and one of the 360 KB PLE history at the start of every window, so they are off unless asked for.
 pub fn set_window_snapshots(&self,on:bool){self.snapshots.set(on);}
 /// The PLE history image as it stands when a window begins (called right after `begin_window`, device idle); nothing unless the snapshots are on.
 pub(crate) fn snapshot_ple(&self,ple:&DeviceBuffer<'ctx>)->Result<()>{
  if !self.snapshots.get(){return Ok(())}
  let mut bytes=self.ple_snapshot.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;
  bytes.clear();bytes.try_reserve_exact(ple.len()).map_err(|_|Error::HostAllocation)?;bytes.resize(ple.len(),0);
  ple.copy_to_range(0,&mut bytes)
 }
 /// Undo the armed window that completed on the GPU and that nothing was committed for (the serve loop's NaN guard refused it and wants
 /// the same rows run again). What a window disturbs in the index images and the accepted-prefix graph would not put back is the tail,
 /// `dead`, the pooled row of the block in progress and the block position (a checkpoint's four pieces; the rows read the spare and the
 /// tail from them, so the same rows staged again at the same position read different values if the window left its own), and the PLE
 /// history, which every window row advances and only the commit graph sets from the kept row's snapshot (the first live attempt that
 /// restored the index state alone got a rerun that differed from the refused window, deterministically, a different one each time): they
 /// are written back from the snapshots taken when the window began. Each index then stands at `position` again, published, and the journal can arm
 /// the next window. The K/V cells and pooled rows above the block in progress that the window wrote lie beyond every coverage, as after
 /// a rejected suffix, and the rerun writes them again before it reads them. The device is idle (the window drained). An error leaves the
 /// journal armed.
 pub(crate) fn discard_window(&self,bank:&OriginalVerifyBank<'ctx>,ple:Option<&DeviceBuffer<'ctx>>)->Result<()>{
  self.validate_context(self.context)?;bank.validate_context(self.context)?;
  let (generation,position,rows)=bank.staged_window()?;
  let n=OriginalQsaResidentIndex::WINDOW_STATE_BYTES;let snapshot=self.snapshot.try_borrow().map_err(|_|Error::InvalidQwenShape)?;
  if !self.snapshots.get()||snapshot.len()!=12*n{return Err(Error::InvalidQwenShape)}
  {
   let live=self.live.try_borrow().map_err(|_|Error::InvalidQwenShape)?;
   if !live.armed||live.generation!=generation||live.position!=position||live.rows!=rows{return Err(Error::InvalidQwenShape)}
   for(i,m)in self.indices.iter().zip(self.mapped.iter()){
    let i=i.try_borrow().map_err(|_|Error::InvalidQwenShape)?;let m=m.try_borrow().map_err(|_|Error::InvalidQwenShape)?;
    if !i.in_flight||!i.unpublished||i.end!=position||m.next_position()!=position{return Err(Error::InvalidQwenShape)}
   }
  }
  // the PLE history: the window advanced it row by row, and only the commit graph sets it (from the kept row's snapshot)
  let ple_snapshot=self.ple_snapshot.try_borrow().map_err(|_|Error::InvalidQwenShape)?;
  if let Some(ple)=ple{if ple_snapshot.len()!=ple.len(){return Err(Error::InvalidQwenShape)}}
  for(layer,i)in self.indices.iter().enumerate(){i.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.write_window_state(&snapshot[layer*n..(layer+1)*n])?;}
  if let Some(ple)=ple{ple.copy_from_range_shared(0,&ple_snapshot)?;}
  let mut live=self.live.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;
  for i in &self.indices{let mut i=i.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;i.in_flight=false;i.unpublished=false;}
  live.armed=false;Ok(())
 }
 pub(crate) fn abandon_after_drain(&self){self.failed.set(true);for i in &self.indices{if let Ok(mut i)=i.try_borrow_mut(){i.in_flight=false;i.unpublished=true;}}}
 /// The real group can be returned only after all captured graphs release it;
 /// an abandoned image remains unpublished until genuine checkpoint restore.
 pub fn into_owners(owner:Rc<Self>)->Result<([OriginalQsaResidentIndex<'ctx>;12],[OriginalQsaMappedJournal<'ctx>;12])>{match Rc::try_unwrap(owner){Ok(s)=>{if s.live.borrow().armed&&!s.failed.get(){return Err(Error::InvalidQwenShape)}Ok((s.indices.map(RefCell::into_inner),s.mapped.map(RefCell::into_inner)))},Err(_)=>Err(Error::InvalidQwenShape)}}
}
