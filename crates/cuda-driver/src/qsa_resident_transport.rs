//! Original prompt KV staging uses actual cache-tail arena spans. Only the
//! fixed module/status/identity table are owned here; no second full KV bank.
use super::*;
pub struct OriginalQsaResidentTransport<'ctx>{context:&'ctx Context<'ctx>,table:Option<DeviceBuffer<'ctx>>,status:Option<DeviceBuffer<'ctx>>,module:Option<Module>,transfer:Option<crate::qsa_prompt_index::resident_transfer::Transfer>,failed:bool}
impl<'ctx> Context<'ctx>{pub fn original_qsa_resident_transport(&'ctx self)->Result<OriginalQsaResidentTransport<'ctx>>{OriginalQsaResidentTransport::new(self)}}
impl<'ctx> OriginalQsaResidentTransport<'ctx>{
 pub fn device_bytes()->usize{crate::serving_context::geometry().page_table_bytes()+4}
 fn new(context:&'ctx Context<'ctx>)->Result<Self>{admit(context,Self::device_bytes())?;
  let mut s=Self{context,table:None,status:None,module:None,transfer:None,failed:false};let r=(||->Result<()>{
   s.transfer=Some(crate::qsa_prompt_index::resident_transfer::Transfer::new()?);
   let g=context.enter().map_err(|e|{context.poison();context.retain_driver();e})?;let load=Module::load(include_bytes!("qsa_prompt_kv.ptx"),&[c"leleka_qsa_kv_guard",c"leleka_qsa_kv_append",c"leleka_qsa_kv_scale_guard"]);let pop=g.finish();
   if pop.is_err(){context.poison();context.retain_driver()}s.module=Some(load?);pop?;
   let mut table=context.allocate(crate::serving_context::geometry().page_table_bytes())?;table.copy_from(&bytes_i32((0..crate::serving_context::geometry().pages()).map(|p|p as i32))?)?;s.table=Some(table);s.status=Some(context.allocate(4)?);if context.memory_info()?.0<RESERVE{return Err(Error::BudgetExceeded)}Ok(())})();
  if let Err(e)=r{return combine(Err(e),s.close())}Ok(s)
 }
 pub fn allocated_bytes(&self)->usize{self.table.as_ref().map_or(0,DeviceBuffer::len)+self.status.as_ref().map_or(0,DeviceBuffer::len)}
 pub fn is_failed(&self)->bool{self.failed||self.context.is_poisoned()}
 pub(crate) fn validate(&self,c:&Context<'_>)->Result<()>{if !std::ptr::eq(c,self.context){return Err(Error::ContextMismatch)}if self.is_failed()||self.module.is_none(){return Err(Error::ContextPoisoned)}checked(c,self.table.as_ref().ok_or(Error::ContextPoisoned)?,crate::serving_context::geometry().page_table_bytes())?;checked(c,self.status.as_ref().ok_or(Error::ContextPoisoned)?,4)?;Ok(())}
 pub(crate) fn table(&self)->Result<u64>{checked(self.context,self.table.as_ref().ok_or(Error::ContextPoisoned)?,crate::serving_context::geometry().page_table_bytes())}
 pub(crate) fn status(&mut self)->Result<&mut DeviceBuffer<'ctx>>{self.status.as_mut().ok_or(Error::ContextPoisoned)}
 pub(crate) fn flags(&self)->Result<u32>{let b=self.status.as_ref().ok_or(Error::ContextPoisoned)?.copy_to_owned(4)?;Ok(u32::from_le_bytes(b.try_into().map_err(|_|Error::InvalidSize)?))}
 pub(crate) fn reject_span(&self,h:crate::ffi::BufferHandle,n:usize)->Result<()>{for b in self.table.iter().chain(self.status.iter()){if h.overlaps(n,b.handle.ok_or(Error::ContextPoisoned)?,b.len()){return Err(Error::OutputAliasesInput)}}Ok(())}
 pub(crate) fn run(&mut self,w:&mut NativeBatchWorkspace<'ctx>,index:usize,grid:[u32;3],block:u32,mut a:Arguments)->Result<()>{self.validate(self.context)?;w.validate_context(self.context)?;
  let c=self.context;let g=c.enter().map_err(|e|{self.failed=true;w.mark_failed();c.poison();c.retain_driver();e})?;
  let op=c.driver.api.synchronize().and_then(|()|self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(index,grid,block,0,w.blas()?.stream(),&mut a));let sync=w.blas()?.synchronize();let pop=g.finish();
  if op.is_err()||sync.is_err()||pop.is_err(){self.failed=true;w.mark_failed();c.poison();c.retain_driver()}if sync.is_err()||pop.is_err(){std::mem::forget(a)}combine(combine(op,sync),pop)
 }

 pub(crate) fn copy_prefix(&mut self,w:&mut NativeBatchWorkspace<'ctx>,host:[u64;4],stage:[crate::ffi::BufferHandle;4],pages:usize)->Result<()>{
  self.validate(self.context)?;if pages>crate::serving_context::geometry().pages(){return Err(Error::InvalidQwenShape)}if pages==0{return Ok(())}
  let mut ranges=[(0,0,0);4];for i in 0..4{let n=pages*[2048,2048,64,64][i];stage[i].validate_projection_extent(n,1)?;self.reject_span(stage[i],n)?;w.reject_alias(stage[i],n)?;ranges[i]=(host[i],stage[i].qwen_address(),n);}
  let result=self.transfer.as_ref().ok_or(Error::ContextPoisoned)?.copy(self.context,w,&ranges);if result.is_err(){self.failed=true}result
 }
 pub fn close(mut self)->Result<()>{self.close_inner()}
 fn close_inner(&mut self)->Result<()>{self.failed=true;let mut r=Ok(());if let Some(t)=self.transfer.take(){if self.context.is_poisoned(){std::mem::forget(t);r=Err(Error::ContextPoisoned)}else{drop(t)}}if let Some(m)=self.module.take(){if self.context.is_poisoned(){std::mem::forget(m);r=Err(Error::ContextPoisoned)}else{match self.context.enter(){Ok(g)=>{let x=combine(m.close(),g.finish());if x.is_err(){self.context.poison();self.context.retain_driver()}r=combine(r,x)},Err(e)=>{self.context.poison();self.context.retain_driver();std::mem::forget(m);r=combine(r,Err(e))}}}}
  for b in [self.status.take(),self.table.take()].into_iter().flatten(){if self.context.is_poisoned(){std::mem::forget(b);r=combine(r,Err(Error::ContextPoisoned))}else{r=combine(r,b.release())}}r
 }
}
impl Drop for OriginalQsaResidentTransport<'_>{fn drop(&mut self){let _=self.close_inner();}}
