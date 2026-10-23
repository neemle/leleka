//! Literal MTP round/step capture ordering from core/mtp.cpp629–676.
//! The mapped R window is a real owned SessionState-style staging allocation.
//! VerifyWindow's device alias is never relabelled as mapped memory.
use super::*;
use crate::{OriginalVerifyWindow,NativeHeadSelection};

pub(super) struct StagedSource<'ctx>{
 pub(super) window:Rc<OriginalVerifyWindow<'ctx>>,
 pub(super) selection:NativeHeadSelection,
 pub(super) accepted_row:usize,
 pub(super) next_j:usize,
 pub(super) ready:bool,
 pub(super) rows:usize,first_repeat:bool,
}
impl StagedSource<'_>{fn validate(&self,c:&Context<'_>)->Result<()>{self.window.validate_context(c)?;self.window.validate_selection(&self.selection)?;if self.rows==0||self.rows>8||self.accepted_row>=self.rows||if self.first_repeat{self.window.rows()!=1||self.accepted_row!=0}else{self.rows!=self.window.rows()}{return Err(Error::InvalidQwenShape);}Ok(())}}
impl FullOwned<'_>{
 fn mapped_window_offset(&self)->usize{let records=self.max_t*236+384+if self.coupled{64+4096*4}else{0};(records+255)&!255}
 fn validate_staged(&self,j:usize)->Result<()>{
  self.validate(self.context)?;
  let source=self.source.try_borrow().map_err(|_|Error::InvalidQwenShape)?;
  let source=source.as_ref().ok_or(Error::InvalidQwenShape)?;source.validate(self.context)?;
  if !source.ready||source.next_j!=j{return Err(Error::InvalidQwenShape);}Ok(())
 }
}
/// Private stable capture resources retain the actual verifier arena, sampled
/// output receipt, whole model buffers, physical ring and all ABI storage.
pub struct OriginalMtpDraftProgram<'ctx>{
 program:OriginalMtpForwardProgram<'ctx>,
 rows:usize,j:usize,
 before:Vec<FullCommand>,after:Vec<FullCommand>,post:Vec<FullCommand>,
 catchup:Vec<ScalarCommand>,catchup_embed:Option<OriginalMtpNativeGather<'ctx>>,
 coupled_stage:Option<FA>,
 direct_window:Option<Rc<OriginalVerifyWindow<'ctx>>>,
}
impl crate::original_gpu_schedule::resources::Sealed for OriginalMtpDraftProgram<'_>{}
impl OriginalGraphResources for OriginalMtpDraftProgram<'_>{
 fn validate_context(&self,c:&Context<'_>)->Result<()>{self.program.validate_context(c)}
 fn validate_replay_context(&self,c:&Context<'_>)->Result<()>{self.program.validate_context(c)?;self.program.tail.validate_staged(self.j)?;if self.j==0&&self.program.tail.source.try_borrow().map_err(|_|Error::InvalidQwenShape)?.as_ref().is_none_or(|s|s.rows!=self.rows){return Err(Error::InvalidQwenShape);}Ok(())}
}
impl<'ctx> OriginalMtpFullForward<'ctx>{
 pub fn planned_pinned_host_bytes(max_t:usize,coupled:bool)->Result<usize>{if !(1..=8).contains(&max_t){return Err(Error::InvalidQwenShape);}let records=max_t*236+384+if coupled{64+4096*4}else{0};Ok(((records+255)&!255)+max_t*40960)}
 /// Capture is prepared before mapped input writes, as in Original. Only real
 /// stage_verify_window completion can subsequently authorize replay.
 pub fn prepare_round(&self,scalar:&OriginalMtpScalarPrefill<'ctx>,ring:&MtpOriginalInt8<'ctx>,rows:usize,policy:&OriginalMtpFullPolicy)->Result<OriginalMtpDraftProgram<'ctx>>{
  if rows==0||rows>self.inner.max_t||scalar.max_t!=self.inner.max_t||policy.coupled_j.is_some_and(|j|j!=0){return Err(Error::InvalidQwenShape);}
  let (catchup,catchup_embed)=self.prefix_commands(scalar,ring,policy,rows,0)?;
  let ra=2*self.inner.max_t-1;
  let(mut prefix,embedding)=self.prefix_commands(scalar,ring,policy,1,ra)?;
  // One reset before catch-up; later flags OR into the same full-stage safety
  // owner until the final actual drain. Never erase an earlier numerical fault.
  if !matches!(prefix.first(),Some(ScalarCommand::Kernel{asset:0,index:11,..})){return Err(Error::InvalidQwenShape);}prefix.remove(0);
  let mut program=self.program(scalar,ring,prefix,policy,embedding,ra)?;
  let coupled_stage=program.coupled_stage.take();
  let mut before=Vec::new();let mut after=Vec::new();let o=&self.inner;
  mapped_i32(&mut before,scalar.address(12,rows*4)?,o.mapped_address(0,rows*4)?,rows)?;
  mapped_i32(&mut before,o.address(31)?,o.mapped_address(self.inner.max_t*4+64,rows*32)?,rows*8)?;
  mapped_i32(&mut before,o.address(32)?,o.mapped_address(self.inner.max_t*36+128,rows*192)?,rows*48)?;
  mapped_i32(&mut before,o.address(33)?,o.mapped_address(self.inner.max_t*228+192,8)?,2)?;
  let n4=rows*10240/4;push(&mut before,10,1,[n4.div_ceil(256).min(64)as u32,1,1],[256,1,1],0,vec![F::U64(scalar.address(0,rows*40960)?),F::U64(o.mapped_address(o.mapped_window_offset(),rows*40960)?),F::I64(n4 as i64)])?;
  // Selection and late full-step records execute AFTER real catch-up kernels.
  mtp_select(&mut after,scalar.address(0,rows*40960)?,scalar.address(12,rows*4)?,o.address(33)?,scalar.address(0,40960)?,scalar.address(12,4)?,0,0,0,0)?;
  mapped_i32(&mut after,o.address(31)?+(ra*16)as u64,o.mapped_address(self.inner.max_t*4+64+ra*16,16)?,4)?;
  mapped_i32(&mut after,o.address(32)?+(ra*96)as u64,o.mapped_address(self.inner.max_t*36+128+ra*96,96)?,24)?;
  let post=post_select(&program,0)?;Ok(OriginalMtpDraftProgram{program,rows,j:0,before,after,post,catchup,catchup_embed,coupled_stage,direct_window:None})
 }
 pub fn prepare_step(&self,scalar:&OriginalMtpScalarPrefill<'ctx>,ring:&MtpOriginalInt8<'ctx>,j:usize,policy:&OriginalMtpFullPolicy)->Result<OriginalMtpDraftProgram<'ctx>>{
  if j==0||j>=self.inner.max_t-1||scalar.max_t!=self.inner.max_t||policy.coupled_j.is_some_and(|v|v as usize!=j){return Err(Error::InvalidQwenShape);}
  let row=self.inner.max_t+j-1;let(prefix,embedding)=self.prefix_commands(scalar,ring,policy,1,row)?;
  let program=self.program(scalar,ring,prefix,policy,embedding,row)?;let o=&self.inner;let mut before=Vec::new();
  mapped_i32(&mut before,o.address(31)?+(row*16)as u64,o.mapped_address(self.inner.max_t*4+64+row*16,16)?,4)?;
  mapped_i32(&mut before,o.address(32)?+(row*96)as u64,o.mapped_address(self.inner.max_t*36+128+row*96,96)?,24)?;
  let post=post_select(&program,j)?;Ok(OriginalMtpDraftProgram{program,rows:1,j,before,after:Vec::new(),post,catchup:Vec::new(),catchup_embed:None,coupled_stage:None,direct_window:None})
 }
}
fn mapped_i32(v:&mut Vec<FullCommand>,dst:u64,src:u64,n:usize)->Result<()>{push(v,10,2,[1,1,1],[128,1,1],0,vec![F::U64(dst),F::U64(src),F::I32(n as i32)])}
#[allow(clippy::too_many_arguments)]
fn mtp_select(v:&mut Vec<FullCommand>,r:u64,ids:u64,row:u64,rin:u64,tok:u64,out:u64,j:usize,prob:u64,outp:u64)->Result<()>{push(v,12,2,[16,1,1],[256,1,1],0,vec![F::U64(r),F::I64(10240),F::U64(ids),F::U64(row),F::U64(rin),F::U64(tok),F::U64(out),F::I32(j as i32),F::U64(prob),F::U64(outp)])}
fn post_select(p:&OriginalMtpForwardProgram<'_>,j:usize)->Result<Vec<FullCommand>>{
 let mut v=Vec::new();mtp_select(&mut v,p.prefix_scratch.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(p.prefix_scratch.bytes,p.residual_offset,40960)?.qwen_address(),p.tail.address(34)?,p.tail.address(33)?+4,p.input_address,p.token_address,p.tail.mapped_address(p.tail.max_t*228+256,p.tail.max_t*4)?,j,p.tail.address(35)?,p.tail.mapped_address(p.tail.max_t*232+320,p.tail.max_t*4)?)?;Ok(v)
}
impl<'ctx> OriginalMtpDraftProgram<'ctx>{
 fn enqueue_commands(&mut self,c:&mut OriginalCapture<'_, '_>,which:bool)->Result<()>{let stream=c.stream_handle(self.program.context)?;let commands=if which{&mut self.before}else{&mut self.after};for command in commands{self.program.tail.modules[command.asset].launch(command.index,command.grid,command.block,command.shared,stream,&mut command.args)?;}Ok(())}
 pub fn capture(&mut self,c:&mut OriginalCapture<'_, '_>)->Result<()>{
  self.validate_context(self.program.context)?;c.validate_context(self.program.context)?;
  if let Some(window)=&self.direct_window{window.validate_context(self.program.context)?;}
  let stream=c.stream_handle(self.program.context)?;
  let result=(||{
   if let Some(stage)=&mut self.coupled_stage{self.program.tail.modules[20].launch(1,[1,1,1],[256,1,1],0,stream,stage)?;}
   self.enqueue_commands(c,true)?;
   for(i,cmd)in self.catchup.iter_mut().enumerate(){if i==1&&let Some(e)=&mut self.catchup_embed{e.capture(c)?;}match cmd{ScalarCommand::Kernel{asset,index,grid,block,shared,args}=>self.program.prefix_modules[*asset].launch(*index,*grid,*block,*shared,stream,args)?,ScalarCommand::Copy{..}=>return Err(Error::InvalidQwenShape)}}
   self.enqueue_commands(c,false)?;self.program.capture(c)?;
   let p=&self.program;
   for command in &mut self.post{p.tail.modules[command.asset].launch(command.index,command.grid,command.block,command.shared,stream,&mut command.args)?;}
   Ok(())
  })();
  if result.is_err(){self.program.tail.failed.set(true);self.program.context.poison();self.program.context.retain_driver();}result
 }
 pub fn metadata_bytes(&self)->Result<usize>{let mut n=self.program.metadata_bytes()?+std::mem::size_of::<Self>()+self.catchup_embed.as_ref().map_or(0,OriginalMtpNativeGather::metadata_bytes)+self.coupled_stage.as_ref().map_or(0,FA::metadata_bytes);for v in [&self.before,&self.after,&self.post]{n=n.checked_add(v.capacity()*std::mem::size_of::<FullCommand>()).ok_or(Error::BudgetExceeded)?;for c in v{n=n.checked_add(c.args.metadata_bytes()).ok_or(Error::BudgetExceeded)?;}}n=n.checked_add(self.catchup.capacity()*std::mem::size_of::<ScalarCommand>()).ok_or(Error::BudgetExceeded)?;for c in &self.catchup{if let ScalarCommand::Kernel{args,..}=c{n=n.checked_add(args.metadata_bytes()).ok_or(Error::BudgetExceeded)?;}}Ok(n)}
 pub(crate) fn stage_sampling(&self,params:SamplerParams,history:&[i32;4096])->Result<()>{self.program.stage_coupled_after_actual_retirement(params,history)}
 pub(crate) fn stage_round(&mut self,window:Rc<OriginalVerifyWindow<'ctx>>,selection:NativeHeadSelection,a:usize,stream:usize)->Result<()> {
  self.validate_context(self.program.context)?;
  if self.j!=0||self.rows!=window.rows()||a>=self.rows{return Err(Error::InvalidQwenShape);}
  window.validate_context(self.program.context)?;window.validate_selection(&selection)?;window.validate_mtp_geometry()?;
  let o=&self.program.tail;
  if selection.vocabulary()!=o.weights.id_vocab||window.first_position().checked_add(self.rows.max(a+o.max_t.saturating_sub(1))).is_none_or(|n|n>MTP_ORIGINAL_MAX_CELLS){return Err(Error::InvalidProjectionShape);}
  let source=window.residuals()?;
  if let Some(captured)=&self.direct_window{
   // Original bind uses Verifier::final_R_all(), a real DEVICE span.
   if captured.retained_residual_address_for_mtp()?!=source.qwen_address(){return Err(Error::InvalidQwenShape);}
   let new=StagedSource{window:Rc::clone(&window),selection,accepted_row:a,next_j:0,ready:false,rows:self.rows,first_repeat:false};new.validate(self.program.context)?;
   *o.source.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?=Some(new);
   self.direct_window=Some(window);return self.write_mapped_round();
  }
  let dest=o.mapped_address(o.mapped_window_offset(),self.rows*40960)?;
  // Admission precedes every mutation. Prior source retained until actual drain.
  if source.qwen_address()%16!=0||dest%16!=0||overlap(source.qwen_address(),self.rows*40960,dest,self.rows*40960)?{return Err(Error::InvalidSize);}
  let new=StagedSource{window,selection,accepted_row:a,next_j:0,ready:false,rows:self.rows,first_repeat:false};new.validate(self.program.context)?;
  *o.source.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?=Some(new);
  let g=self.program.context.enter().inspect_err(|_|{o.failed.set(true);self.program.context.poison();self.program.context.retain_driver();})?;
  let op=o.modules[13].copy(dest,source.qwen_address(),self.rows*40960,stream);let pop=g.finish();
  if op.is_err()||pop.is_err(){o.failed.set(true);self.program.context.poison();self.program.context.retain_driver();}combine(op,pop)?;
  self.write_mapped_round()
 }
 fn write_mapped_round(&self)->Result<()>{
  let o=&self.program.tail;let b=o.source.try_borrow().map_err(|_|Error::InvalidQwenShape)?;let actual=b.as_ref().ok_or(Error::InvalidQwenShape)?;actual.validate(self.program.context)?;
  if actual.rows!=self.rows{return Err(Error::InvalidQwenShape);}
  let mut borrow=o.mapped.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;let mapped=borrow.as_mut().ok_or(Error::ContextPoisoned)?;
  for i in 0..actual.rows{let id=actual.selection.ids()[if actual.first_repeat{0}else{i}];mapped.write(i*4,&id.to_le_bytes())?;put(mapped,o.max_t,i,actual.window.first_position()+i)?;}
  put(mapped,o.max_t,2*o.max_t-1,actual.window.first_position()+actual.accepted_row)?;
  mapped.write(o.max_t*228+192,&(actual.accepted_row as i32).to_le_bytes())?;mapped.write(o.max_t*228+196,&0i32.to_le_bytes())?;
  std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);Ok(())
 }
 pub(crate) fn stage_first_after_capture(&self)->Result<()>{self.program.tail.validate_staged(0)?;let b=self.program.tail.source.try_borrow().map_err(|_|Error::InvalidQwenShape)?;if b.as_ref().is_none_or(|s|!s.first_repeat||s.rows!=self.rows){return Err(Error::InvalidQwenShape);}drop(b);self.write_mapped_round()}

 pub(crate) fn stage_completed(&self)->Result<()>{let mut b=self.program.tail.source.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;let s=b.as_mut().ok_or(Error::InvalidQwenShape)?;s.validate(self.program.context)?;s.ready=true;Ok(())}
 pub(crate) fn stage_chain(&self)->Result<()>{self.program.tail.validate_staged(self.j)?;let source=self.program.tail.source.try_borrow().map_err(|_|Error::InvalidQwenShape)?;let s=source.as_ref().ok_or(Error::InvalidQwenShape)?;let cell=s.window.first_position().checked_add(s.accepted_row).and_then(|n|n.checked_add(self.j)).ok_or(Error::InvalidQwenShape)?;let mut b=self.program.tail.mapped.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;put(b.as_mut().ok_or(Error::ContextPoisoned)?,self.program.tail.max_t,self.program.tail.max_t+self.j-1,cell)?;std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);Ok(())}
 pub(crate) fn finish_after_drain(&self)->Result<OriginalMtpStepOutput>{
  self.program.tail.validate_staged(self.j)?;self.program.validate_flags_after_actual_drain()?;
  let o=&self.program.tail;let b=o.mapped.try_borrow().map_err(|_|Error::InvalidQwenShape)?;let m=b.as_ref().ok_or(Error::ContextPoisoned)?;let mut id=[0;4];let mut probability=[0;4];m.read(o.max_t*228+256+self.j*4,&mut id)?;m.read(o.max_t*232+320+self.j*4,&mut probability)?;
  let token=i32::from_le_bytes(id);let probability=f32::from_le_bytes(probability);if token<0||token as usize>=o.weights.id_vocab||!probability.is_finite()||!(0.0..=1.0).contains(&probability){return Err(Error::InvalidQ8Activation);}
  let mut b=o.source.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;let s=b.as_mut().ok_or(Error::InvalidQwenShape)?;s.validate(self.program.context)?;s.next_j=self.j+1;Ok(OriginalMtpStepOutput{token,probability})
 }
}
fn put(m:&mut full_mapped::MappedOwner,max_t:usize,row:usize,cell:usize)->Result<()>{if row>=2*max_t||cell>=262144{return Err(Error::InvalidQwenShape);}for(j,n)in [cell,cell+1,(cell+1)/4,cell+1].into_iter().enumerate(){m.write(max_t*4+64+row*16+j*4,&(n as i32).to_le_bytes())?;}for h in 0..24{m.write(max_t*36+128+row*96+h*4,&(cell as i32).to_le_bytes())?;}Ok(())}

impl<'ctx> OriginalMtpFullForward<'ctx>{
 /// Literal draft_first: repeat the ONE genuine completed target residual/token
 /// with synchronous device copies BEFORE the first round's capture. No fake
 /// verifier window of repeated rows is constructed.
 pub(crate) fn stage_first_residual(&self,window:Rc<OriginalVerifyWindow<'ctx>>,selection:NativeHeadSelection,rows:usize)->Result<()>{
  self.validate_context(self.inner.context)?;window.validate_context(self.inner.context)?;window.validate_mtp_geometry()?;window.validate_selection(&selection)?;
  if window.rows()!=1||rows==0||rows>self.inner.max_t||window.first_position().checked_add(rows.max(self.inner.max_t.saturating_sub(1))).is_none_or(|n|n>MTP_ORIGINAL_MAX_CELLS)||selection.vocabulary()!=self.inner.weights.id_vocab{return Err(Error::InvalidQwenShape);}
  let source=window.residuals()?;let o=&self.inner;
  if source.qwen_address()%16!=0{return Err(Error::InvalidSize);}
  let dest=o.mapped_address(o.mapped_window_offset(),rows*40960)?;
  if overlap(source.qwen_address(),40960,dest,rows*40960)?{return Err(Error::OutputAliasesInput);}
  let staged=StagedSource{window,selection,accepted_row:0,next_j:0,ready:false,rows,first_repeat:true};staged.validate(o.context)?;
  *o.source.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?=Some(staged);
  let g=o.context.enter().inspect_err(|_|{o.failed.set(true);o.context.poison();o.context.retain_driver();})?;
  let copies=(||{for t in 0..rows{o.modules[13].copy_sync(dest+(t*40960)as u64,source.qwen_address(),40960)?;}Ok(())})();let pop=g.finish();
  if copies.is_err()||pop.is_err(){o.failed.set(true);o.context.poison();o.context.retain_driver();}combine(copies,pop)?;
  o.source.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.as_mut().ok_or(Error::InvalidQwenShape)?.ready=true;Ok(())
 }
}

fn overlap(a:u64,an:usize,b:u64,bn:usize)->Result<bool>{let ae=a.checked_add(an as u64).ok_or(Error::InvalidSize)?;let be=b.checked_add(bn as u64).ok_or(Error::InvalidSize)?;Ok(a<be&&b<ae)}

impl<'ctx> OriginalMtpFullForward<'ctx>{
 /// Literal Original bind/capture coupling. The completed verifier allocation
 /// is retained BEFORE capture and its actual DEVICE R is the kernel source.
 /// The copy_from_mapped kernel name does not imply the argument is mapped RAM.
 pub fn prepare_round_from_verifier(&self,scalar:&OriginalMtpScalarPrefill<'ctx>,ring:&MtpOriginalInt8<'ctx>,window:Rc<OriginalVerifyWindow<'ctx>>,policy:&OriginalMtpFullPolicy)->Result<OriginalMtpDraftProgram<'ctx>>{
  window.validate_context(self.inner.context)?;window.validate_mtp_geometry()?;
  self.prepare_round_from_verifier_rows(scalar,ring,window.clone(),window.rows(),false,policy)
 }
 pub(super) fn prepare_round_from_verifier_rows(&self,scalar:&OriginalMtpScalarPrefill<'ctx>,ring:&MtpOriginalInt8<'ctx>,window:Rc<OriginalVerifyWindow<'ctx>>,rows:usize,first_repeat:bool,policy:&OriginalMtpFullPolicy)->Result<OriginalMtpDraftProgram<'ctx>>{
  window.validate_context(self.inner.context)?;window.validate_mtp_geometry()?;
  if rows==0||rows>self.inner.max_t||if first_repeat{window.rows()!=1}else{rows!=window.rows()}{return Err(Error::InvalidQwenShape);}
  if first_repeat{let source=self.inner.source.try_borrow().map_err(|_|Error::InvalidQwenShape)?;let source=source.as_ref().ok_or(Error::InvalidQwenShape)?;source.validate(self.inner.context)?;if !source.ready||!source.first_repeat||source.rows!=rows||!Rc::ptr_eq(&source.window,&window){return Err(Error::InvalidQwenShape);}}
  let source=window.actual_mtp_residual_bank(rows)?;let dest=scalar.address(0,rows*40960)?;
  if source.qwen_address()%16!=0||dest%16!=0||overlap(source.qwen_address(),rows*40960,dest,rows*40960)?{return Err(Error::OutputAliasesInput);}
  let mut result=self.prepare_round(scalar,ring,rows,policy)?;
  if result.before.len()!=5||result.before[4].asset!=10||result.before[4].index!=1{return Err(Error::InvalidQwenShape);}
  let n4=rows*10240/4;let mut replacement=Vec::new();
  push(&mut replacement,10,1,[n4.div_ceil(256).min(64)as u32,1,1],[256,1,1],0,vec![F::U64(dest),F::U64(source.qwen_address()),F::I64(n4 as i64)])?;
  result.before[4]=replacement.pop().ok_or(Error::InvalidQwenShape)?;
  result.direct_window=Some(window);Ok(result)
 }
}
impl OriginalMtpDraftProgram<'_>{
 pub(crate) fn uses_direct_verifier_window(&self)->bool{self.direct_window.is_some()}
}
impl<'ctx> OriginalMtpFullForward<'ctx>{
 /// Drop the verifier window the last round staged (the tail owner keeps it until the next stage). The caller drained the stream.
 pub(crate) fn release_staged_source(&self)->Result<()>{
  self.inner.source.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.take();Ok(())
 }
}

/// Bytes of one verifier residual row (10240 f32).
const RESIDUAL_ROW_BYTES:usize=40960;

/// The copies of `stage_first_residual_direct`, then the fence. `cuMemcpy` between device addresses is ordered only on the legacy default
/// stream and does not block the host; the draft graph that reads the rows runs on a NON-blocking stream, which the legacy stream does not
/// order against, so without the fence the graph could read a row before its copy finished (cross-stream race, docs/memory-safety-unsafe.md
/// section 6.2). The fence is `cuStreamSynchronize(0)`: it waits for these copies only, not for a verifier commit queued on another stream.
/// A failed copy skips the fence (the caller poisons the context); a failed fence is an error.
fn copy_rows_then_fence(rows:usize,dst:u64,src:u64,copy:&mut dyn FnMut(u64,u64,usize)->Result<()>,fence:&mut dyn FnMut()->Result<()>)->Result<()>{
 for row in 0..rows{copy(dst+(row*RESIDUAL_ROW_BYTES)as u64,src,RESIDUAL_ROW_BYTES)?;}
 fence()
}

#[cfg(test)]
mod stage_fence_tests{
 use super::*;
 #[test]
 fn the_fence_comes_after_the_last_copy_and_only_once(){
  let log=std::cell::RefCell::new(Vec::<String>::new());
  copy_rows_then_fence(3,0x1000,0x2000,&mut |d,s,n|{log.borrow_mut().push(format!("copy {d:#x}<-{s:#x} {n}"));Ok(())},&mut ||{log.borrow_mut().push("fence".into());Ok(())}).unwrap();
  assert_eq!(*log.borrow(),vec!["copy 0x1000<-0x2000 40960","copy 0xb000<-0x2000 40960","copy 0x15000<-0x2000 40960","fence"]);
 }
 #[test]
 fn a_failed_copy_skips_the_fence_and_a_failed_fence_is_an_error(){
  let fenced=std::cell::Cell::new(0);
  let r=copy_rows_then_fence(4,1,2,&mut |d,_,_|if d>1+40960{Err(Error::InvalidSize)}else{Ok(())},&mut ||{fenced.set(fenced.get()+1);Ok(())});
  assert!(r.is_err()&&fenced.get()==0,"no fence after a failed copy");
  let r=copy_rows_then_fence(1,1,2,&mut |_,_,_|Ok(()),&mut ||Err(Error::InvalidProjectionShape));
  assert!(matches!(r,Err(Error::InvalidProjectionShape)),"a failed fence must not read as success");
  let r=copy_rows_then_fence(0,1,2,&mut |_,_,_|panic!("no rows, no copies"),&mut ||Ok(()));
  assert!(r.is_ok());
 }
}

impl<'ctx> OriginalMtpFullForward<'ctx>{
 /// Literal mtp.cpp834: actual synchronous D2D into Verifier's OWN R bank,
 /// before capture. Repeated scratch rows do not become verification results.
 pub(super) fn stage_first_residual_direct(&self,window:Rc<OriginalVerifyWindow<'ctx>>,selection:NativeHeadSelection,rows:usize)->Result<()>{
  let o=&self.inner;o.validate(o.context)?;window.validate_context(o.context)?;window.validate_mtp_geometry()?;window.validate_selection(&selection)?;
  if window.rows()!=1||rows==0||rows>o.max_t||window.first_position().checked_add(rows.max(o.max_t.saturating_sub(1))).is_none_or(|n|n>MTP_ORIGINAL_MAX_CELLS)||selection.vocabulary()!=o.weights.id_vocab{return Err(Error::InvalidQwenShape);}
  let src=window.residuals()?.qwen_address();let dst=window.actual_mtp_residual_bank(rows)?.qwen_address();
  // Exact row0 self-copy is Original; all later rows are disjoint, whole-owned.
  if src!=dst||src%16!=0{return Err(Error::InvalidProjectionShape);}
  let staged=StagedSource{window,selection,accepted_row:0,next_j:0,ready:false,rows,first_repeat:true};staged.validate(o.context)?;
  *o.source.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?=Some(staged);
  let g=o.context.enter().inspect_err(|_|{o.failed.set(true);o.context.poison();o.context.retain_driver();})?;
  let copies=copy_rows_then_fence(rows,dst,src,&mut |d,s,n|o.modules[13].copy_sync(d,s,n),&mut ||o.modules[13].fence_legacy_stream());let pop=g.finish();
  if copies.is_err()||pop.is_err(){o.failed.set(true);o.context.poison();o.context.retain_driver();}combine(copies,pop)?;
  o.source.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.as_mut().ok_or(Error::InvalidQwenShape)?.ready=true;Ok(())
 }
}

