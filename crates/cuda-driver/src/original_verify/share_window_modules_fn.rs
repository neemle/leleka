//! Moved out of the parent module by STRA-338: fn share_window_modules, fn admission, fn handle, fn admit, fn poison, fn transport ....

#[allow(unused_imports)]
use super::*;

/// `LELEKA_WINDOW_MODULE_CACHE=off`: every verifier bank loads its window modules again (A/B control).
pub(super) fn share_window_modules()->bool{static ON:std::sync::OnceLock<bool>=std::sync::OnceLock::new();*ON.get_or_init(||!std::env::var("LELEKA_WINDOW_MODULE_CACHE").is_ok_and(|v|v=="off"||v=="0"))}
pub(super) fn admission(c:&Context<'_>,n:usize)->Result<()>{let need=n.checked_add(RESERVE).ok_or(Error::InvalidSize)?;if c.is_poisoned(){return Err(Error::ContextPoisoned)}if c.allocated_bytes().checked_add(need).is_none_or(|x|x>c.budget_bytes())||c.memory_info()?.0<need{return Err(Error::BudgetExceeded)}Ok(())}
pub(super) fn handle(b:&DeviceBuffer<'_>)->Result<crate::ffi::BufferHandle>{b.handle.ok_or(Error::ContextPoisoned)}
pub(super) fn admit(c:&Context<'_>,b:&DeviceBuffer<'_>,bytes:usize)->Result<u64>{if !std::ptr::eq(c,b.context){return Err(Error::ContextMismatch)}if b.len()!=bytes{return Err(Error::ShapeMismatch{expected:bytes,actual:b.len()})}handle(b)?.validate_projection_extent(bytes,4)?;Ok(handle(b)?.qwen_address())}
pub(super) fn poison(c:&Context<'_>){c.poison();c.retain_driver()}
pub(super) fn transport(e:&Error)->bool{match e{Error::Driver{..}|Error::ContextPoisoned|Error::UnexpectedContext=>true,Error::Multiple{primary,secondary}=>transport(primary)||transport(secondary),_=>false}}
pub(super) fn zero(n:usize)->Result<Vec<u8>>{let mut b=Vec::new();b.try_reserve_exact(n).map_err(|_|Error::HostAllocation)?;b.resize(n,0);Ok(b)}
pub(super) fn check_commands(c:&Vec<Command>)->Result<()>{let mut bytes=c.capacity().checked_mul(std::mem::size_of::<Command>()).ok_or(Error::InvalidSize)?;for x in c{bytes=bytes.checked_add(x.abi_bytes()?).ok_or(Error::InvalidSize)?;}if bytes>16<<20{return Err(Error::HostAllocation)}Ok(())}
pub(super) fn command(name:&'static str,grid:[u32;3],block:[u32;3],args:Vec<Arg>)->Result<Command>{Command::new(name,grid,block,0,args)}
pub(super) fn sealed_asset(asset:&'static[u8],digest:[u8;32])->Result<&'static[u8]>{
 if asset.len()<2||asset.last()!=Some(&0)||asset[..asset.len()-1].contains(&0)||crate::qwen_ffi::sha256(&asset[..asset.len()-1])!=digest{return Err(Error::UnsupportedQwenOperation)}
 Ok(asset)
}
/// Sealed `verify_gather_rows_*` kernels for the Original draft-head gather of
/// `MtpDrafter::bind` (`gather_rows`, mtp.cpp:406). The caller must hold the
/// owning context current and close the module while it still is.
pub(crate) fn gather_rows_module()->Result<Module>{Module::load(sealed_asset(ASSET,ASSET_SHA)?,ENTRIES)}
impl<'ctx> Context<'ctx>{
 pub fn original_verify_canonical_gdn(&'ctx self,states:[&[f32];36],histories:[&[f32];36])->Result<OriginalVerifyCanonicalGdn<'ctx>>{
  let _span_canonical=crate::host_profile::span("drv.canonical_gdn");
  for i in 0..36{if states[i].len()!=STATE_WORDS||histories[i].len()!=HISTORY_WORDS{return Err(Error::InvalidQwenShape)}}
  admission(self,CANONICAL_BYTES)?;let mut owner=Canonical{context:self,buffer:Some(self.allocate(CANONICAL_BYTES)?),failed:Cell::new(false)};
  // One pass per layer converts to little-endian bytes and checks every word finite (two plain slice loops, not a chained
  // iterator: they compile to wide copies); a non-finite word refuses the intake before the layer is uploaded.
  let operation=(||{let mut bytes=zero(LAYER_BYTES)?;for i in 0..36{let(head,tail)=bytes.split_at_mut(STATE_WORDS*4);let mut finite=true;
   for(x,b)in states[i].iter().zip(head.chunks_exact_mut(4)){finite&=x.is_finite();b.copy_from_slice(&x.to_le_bytes())}
   for(x,b)in histories[i].iter().zip(tail.chunks_exact_mut(4)){finite&=x.is_finite();b.copy_from_slice(&x.to_le_bytes())}
   if !finite{return Err(Error::NonFiniteMmqOutput("Original canonical GDN intake"))}
   owner.buffer.as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(i*LAYER_BYTES,&bytes)?;}Ok(())})();
  if let Err(primary)=operation{return combine(Err(primary),owner.close_inner())}Ok(OriginalVerifyCanonicalGdn{inner:Rc::new(owner)})
 }
 pub fn original_verify_bank(&'ctx self,geometry:OriginalVerifyGeometry)->Result<OriginalVerifyBank<'ctx>>{OriginalVerifyBank::new(self,geometry)}
}
impl Canonical<'_>{
 pub fn allocated_bytes(&self)->usize{self.buffer.as_ref().map_or(0,DeviceBuffer::len)}
 pub fn validate_context(&self,c:&Context<'_>)->Result<()>{if !std::ptr::eq(c,self.context){return Err(Error::ContextMismatch)}if self.failed.get()||self.context.is_poisoned(){return Err(Error::ContextPoisoned)}admit(c,self.buffer.as_ref().ok_or(Error::ContextPoisoned)?,CANONICAL_BYTES).map(|_|())}
 pub(super) fn span(&self,layer:usize,history:bool)->Result<u64>{self.validate_context(self.context)?;if layer>=36{return Err(Error::InvalidQwenShape)}let b=self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;let offset=layer*LAYER_BYTES+if history{STATE_WORDS*4}else{0};let bytes=if history{HISTORY_WORDS*4}else{STATE_WORDS*4};Ok(handle(b)?.checked_subspan(b.len(),offset,bytes)?.qwen_address())}
 pub fn with_layer<R>(&self,layer:usize,read:impl FnOnce(&[f32],&[f32])->Result<R>)->Result<R>{
  self.validate_context(self.context)?;if layer>=36{return Err(Error::InvalidQwenShape)}let mut bytes=zero(LAYER_BYTES)?;let b=self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;let h=handle(b)?.checked_subspan(b.len(),layer*LAYER_BYTES,LAYER_BYTES)?;
  let guard=self.context.enter()?;let copy=self.context.driver.api.copy_to(h,&mut bytes);let sync=self.context.driver.api.synchronize();let pop=guard.finish();if copy.as_ref().err().is_some_and(transport)||sync.is_err()||pop.is_err(){poison(self.context);std::mem::forget(bytes);return combine(combine(copy,sync),pop).map(|()|unreachable!())}combine(combine(copy,sync),pop)?;
  let mut values=Vec::new();values.try_reserve_exact(STATE_WORDS+HISTORY_WORDS).map_err(|_|Error::HostAllocation)?;values.extend(bytes.as_chunks::<4>().0.iter().map(|b|f32::from_le_bytes(*b)));if values.iter().any(|x|!x.is_finite()){return Err(Error::NonFiniteMmqOutput("Original committed GDN"))}read(&values[..STATE_WORDS],&values[STATE_WORDS..])
 }
 pub(super) fn close_inner(&mut self)->Result<()>{self.failed.set(true);let Some(b)=self.buffer.take()else{return Ok(())};if self.context.is_poisoned(){std::mem::forget(b);return Err(Error::ContextPoisoned)}b.release()}
}
impl Drop for Canonical<'_>{fn drop(&mut self){let _=self.close_inner();}}
impl OriginalVerifyCanonicalGdn<'_>{
 pub fn allocated_bytes(&self)->usize{self.inner.allocated_bytes()}
 pub fn validate_context(&self,c:&Context<'_>)->Result<()>{self.inner.validate_context(c)}
 pub fn with_layer<R>(&self,layer:usize,read:impl FnOnce(&[f32],&[f32])->Result<R>)->Result<R>{if Rc::strong_count(&self.inner)!=1{return Err(Error::InvalidQwenShape)}self.inner.with_layer(layer,read)}
 pub fn close(self)->Result<()>{match Rc::try_unwrap(self.inner){Ok(mut owner)=>owner.close_inner(),Err(_)=>Err(Error::InvalidQwenShape)}}
}
impl Physical<'_>{
 pub(super) fn validate(&self,c:&Context<'_>)->Result<()>{if !std::ptr::eq(c,self.context){return Err(Error::ContextMismatch)}if self.failed.get()||c.is_poisoned()||self.module.is_none()||self.qsa_module.is_none(){return Err(Error::ContextPoisoned)}admit(c,self.arena.as_ref().ok_or(Error::ContextPoisoned)?,self.layout.bytes).map(|_|())}
 pub(super) fn span(&self,name:&str,offset:usize,bytes:usize)->Result<u64>{self.validate(self.context)?;let s=self.layout.span(name)?;let b=self.arena.as_ref().ok_or(Error::ContextPoisoned)?;if bytes==0||offset.checked_add(bytes).is_none_or(|n|n>s.bytes){return Err(Error::InvalidSize)}Ok(handle(b)?.checked_subspan(b.len(),s.offset+offset,bytes)?.qwen_address())}
 /// Load (once) the sealed PTX modules a window producer launches from. Runs before any capture
 /// (module loading is not capturable). Specs naming the same PTX file share one module (entries
 /// unioned). Every sealed module is loaded; the first unsealed one fails closed AFTER that, by name.
 pub(super) fn ensure_window_assets(&self,specs:&[&'static kernels::AssetSpec])->Result<()>{
  self.validate(self.context)?;
  let started=std::time::Instant::now();
  let mut groups:Vec<(&'static str,&'static kernels::AssetSpec,Vec<&'static str>)>=Vec::new();
  for s in specs{match groups.iter_mut().find(|g|g.0==s.key()){Some(g)=>{for e in s.entries{if !g.2.contains(e){g.2.push(e)}}},None=>groups.push((s.key(),s,s.entries.to_vec()))}}
  let mut ready=Vec::new();let mut unsealed:Result<()>=Ok(());
  {let mut loaded=self.window.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;
   let cache=self.context.window_modules.try_borrow().map_err(|_|Error::InvalidQwenShape)?;
   for(key,spec,entries)in groups{
    if let Some((_,_,have))=loaded.iter().find(|(n,_,_)|*n==key){if entries.iter().all(|e|have.contains(e)){continue}return Err(Error::InvalidDriverValue("Original verifier window module is already loaded without an entry a later graph needs"))}
    // A module an earlier bank of this context loaded (sealed and admitted then) is shared, not loaded again:
    // the same sealed image, the same entries, unloaded with the context.
    if let Some((_,m,have))=cache.iter().find(|(n,_,have)|share_window_modules()&&*n==key&&entries.iter().all(|e|have.contains(e))){loaded.try_reserve(1).map_err(|_|Error::HostAllocation)?;loaded.push((key,Rc::clone(m),have.clone()));continue}
    match spec.sealed(){Ok(ptx)=>ready.push((key,ptx,entries)),Err(error)=>{if unsealed.is_ok(){unsealed=Err(error)}}}
   }}
  if ready.is_empty(){crate::original_gpu_schedule::capture_timing::add(2,started.elapsed().as_secs_f64()*1e3);return unsealed}
  let guard=self.context.enter()?;let mut result=Ok(());
  for(key,ptx,entries)in ready{match Module::load(ptx,&entries){Ok(m)=>{let m=Rc::new(m);
    match self.context.window_modules.try_borrow_mut(){Ok(mut c)=>{c.retain(|(n,_,_)|*n!=key);if c.try_reserve(1).is_ok(){c.push((key,Rc::clone(&m),entries.clone()))}},Err(_)=>{result=combine(result,Err(Error::InvalidQwenShape));break}}
    match self.window.try_borrow_mut(){Ok(mut w)=>w.push((key,m,entries)),Err(_)=>{result=combine(result,Err(Error::InvalidQwenShape));break}}},Err(error)=>{result=combine(result,Err(error));break}}}
  let pop=guard.finish();if result.as_ref().err().is_some_and(transport)||pop.is_err(){self.failed.set(true);poison(self.context)}
  crate::original_gpu_schedule::capture_timing::add(2,started.elapsed().as_secs_f64()*1e3);
  combine(combine(result,pop),unsealed)
 }
 /// `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE)` of loaded window entries, once, before any capture
 /// (what Original does for the fused GR down kernels).
 pub(super) fn configure_window_shared(&self,attrs:&[(&'static kernels::AssetSpec,&'static str,usize)])->Result<()>{
  self.validate(self.context)?;if attrs.is_empty(){return Ok(())}
  let guard=self.context.enter()?;let mut result=Ok(());
  {let loaded=self.window.try_borrow().map_err(|_|Error::InvalidQwenShape)?;for(spec,entry,bytes)in attrs{match loaded.iter().find(|(n,_,_)|*n==spec.key()){Some((_,m,_))=>{result=combine(result,m.set_max_dynamic_shared(entry,*bytes))},None=>{result=combine(result,Err(Error::InvalidDriverValue(spec.unsealed)))}}}}
  let pop=guard.finish();if result.as_ref().err().is_some_and(transport)||pop.is_err(){self.failed.set(true);poison(self.context)}combine(result,pop)
 }
 /// `cuDeviceGetAttribute` of the verifier context's device (compute capability and shared-memory limits that Original
 /// reads when it picks kernel variants).
 pub(super) fn window_device_attribute(&self,attribute:i32)->Result<i32>{
  self.validate(self.context)?;let guard=self.context.enter()?;
  let value=match self.module.as_ref(){Some(m)=>m.device_attribute(attribute),None=>Err(Error::ContextPoisoned)};
  let pop=guard.finish();if value.as_ref().err().is_some_and(transport)||pop.is_err(){self.failed.set(true);poison(self.context)}pop?;value
 }
 pub(super) fn mapped_address(&self,i:usize,offset:usize,bytes:usize)->Result<u64>{self.mapped.get(i).ok_or(Error::InvalidQwenShape)?.try_borrow().map_err(|_|Error::InvalidQwenShape)?.as_ref().ok_or(Error::ContextPoisoned)?.address(offset,bytes)}
 pub(super) fn close(&mut self)->Result<()>{if self.arena.is_none()&&self.prof.is_none()&&self.module.is_none()&&self.qsa_module.is_none()&&self.window.get_mut().is_empty(){return Ok(())}self.failed.set(true);if self.context.is_poisoned(){if let Some(b)=self.arena.take(){std::mem::forget(b)}if let Some(b)=self.prof.take(){std::mem::forget(b)}if let Some(m)=self.module.take(){std::mem::forget(m)}if let Some(m)=self.qsa_module.take(){std::mem::forget(m)}for(_,m,_)in self.window.get_mut().drain(..){std::mem::forget(m)}for m in self.mapped.iter_mut().filter_map(|m|m.get_mut().take()){std::mem::forget(m)}return Err(Error::ContextPoisoned)}let sync=self.context.synchronize();if sync.is_err(){poison(self.context);return combine(sync,self.close())}let mut result=combine(self.arena.take().map_or(Ok(()),DeviceBuffer::release),self.prof.take().map_or(Ok(()),DeviceBuffer::release));if self.context.is_poisoned(){return combine(result,self.close())}let guard=match self.context.enter(){Ok(g)=>g,Err(e)=>return combine(combine(result,Err(e)),self.close())};for mut m in self.mapped.iter_mut().filter_map(|m|m.get_mut().take()){result=combine(result,m.close());if result.is_err(){std::mem::forget(m)}}let mut unload=combine(self.module.take().map_or(Ok(()),Module::close),self.qsa_module.take().map_or(Ok(()),Module::close));for(_,m,_)in self.window.get_mut().drain(..){if let Ok(m)=Rc::try_unwrap(m){unload=combine(unload,m.close());}}let pop=guard.finish();if unload.is_err()||pop.is_err(){poison(self.context)}combine(combine(result,unload),pop)}
}
impl Drop for Physical<'_>{fn drop(&mut self){let _=self.close();}}
impl<'ctx> OriginalVerifyBank<'ctx>{
 pub(super) fn new(context:&'ctx Context<'ctx>,geometry:OriginalVerifyGeometry)->Result<Self>{
  let layout=OriginalVerifyLayout::new(geometry)?;let asset=sealed_asset(ASSET,ASSET_SHA)?;let qsa_asset=sealed_asset(QSA_ASSET,QSA_ASSET_SHA)?;admission(context,layout.bytes)?;
  let mut owner=Physical{context,layout,arena:None,prof:None,mapped:std::array::from_fn(|_|RefCell::new(None)),module:None,qsa_module:None,window:RefCell::new(Vec::new()),generation:Cell::new(0),failed:Cell::new(false)};
  let operation=(||{
   let guard=context.enter()?;
   let loaded=(||{
    owner.module=Some(Module::load(asset,ENTRIES)?);owner.qsa_module=Some(Module::load(qsa_asset,QSA_ENTRIES)?);
    // Original mapped staging is retained and memset before the arena carve.
    for(i,n)in owner.layout.mapped_bytes.into_iter().enumerate(){*owner.mapped[i].get_mut()=Some(MappedAllocation::new(n)?);owner.mapped[i].get_mut().as_mut().ok_or(Error::ContextPoisoned)?.initialize_zero()?;}
    admission(context,owner.layout.bytes)?;owner.arena=Some(context.allocate(owner.layout.bytes)?);
    let arena=owner.arena.as_ref().ok_or(Error::ContextPoisoned)?;context.driver.api.zero(handle(arena)?.qwen_address(),arena.len())?;
    // STRATA_VERIFY_PROFILE: the device stamp words (Verifier::init `prof_`); a failed allocation just turns the profile off.
    if std::env::var_os("STRATA_VERIFY_PROFILE").is_some(){let bytes=profile::profile_stamp_words(48)*8;if let Ok(b)=context.allocate(bytes){let zeroed=handle(&b).and_then(|h|context.driver.api.zero(h.qwen_address(),bytes));if zeroed.is_ok(){owner.prof=Some(b)}else{let _=b.release();}}}
    Ok(())
   })();let sync=context.driver.api.synchronize();let pop=guard.finish();if loaded.as_ref().err().is_some_and(transport)||sync.is_err()||pop.is_err(){poison(context)}combine(combine(loaded,sync),pop)
  })();if let Err(primary)=operation{return combine(Err(primary),owner.close())}Ok(Self{physical:Rc::new(owner),last_t:0,last_position:0,last_tokens:[0;8],generation:0,last_keep:0,released:false,pcie_sources:Vec::new(),pcie_mode:0,pcie_roles:None})
 }
 pub(crate) fn staged_window(&self)->Result<(u64,usize,usize)>{self.validate_context(self.physical.context)?;if self.last_t==0||self.released{return Err(Error::InvalidQwenShape)}Ok((self.generation,self.last_position,self.last_t))}
 pub(crate) fn staged_keep(&self)->Result<usize>{self.staged_window()?;if !(1..=self.last_t).contains(&self.last_keep){return Err(Error::InvalidQwenShape)}Ok(self.last_keep)}
 pub(crate) fn completed_row(&self,row:usize)->Result<OriginalVerifyRow<'ctx>>{self.staged_window()?;if row>=self.last_t{return Err(Error::InvalidQwenShape)}let bytes=self.geometry().hc*self.geometry().n*4;self.physical.span("R",row*bytes,bytes)?;Ok(OriginalVerifyRow{physical:self.physical.clone(),generation:self.generation,row,position:self.last_position+row})}
 pub fn allocated_bytes(&self)->usize{self.physical.layout.bytes}
 pub fn mapped_bytes(&self)->usize{self.physical.layout.mapped_bytes.iter().sum()}
 pub fn geometry(&self)->OriginalVerifyGeometry{self.physical.layout.geometry}
 pub fn validate_context(&self,c:&Context<'_>)->Result<()>{self.physical.validate(c)}
 /// Called only after the previous actual window/commit graph has drained. The
 /// mutable borrow is held by the actor, not copied into an unrelated certificate.
 pub(crate) fn stage(&mut self,tokens:&[i32],position:usize)->Result<u64>{
  self.validate_context(self.physical.context)?;let g=self.geometry();let t=tokens.len();if self.released||!(1..=g.max_t).contains(&t)||position.checked_add(t).is_none_or(|e|e>g.max_cells)||tokens.iter().any(|x|*x<0||*x as usize>=g.vocabulary){return Err(Error::InvalidQwenShape)}
  let generation=self.generation.checked_add(1).ok_or(Error::InvalidSize)?;
  // Invalidate every escaped completed row/window BEFORE the first mapped write.
  // A failed partial staging cannot retain old generation authority.
  self.generation=generation;self.physical.generation.set(generation);self.last_t=0;self.last_keep=0;
  let mapped=&self.physical.mapped;
  for(i,&token)in tokens.iter().enumerate(){let p=position+i;mapped[0].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.as_mut().ok_or(Error::ContextPoisoned)?.write(i*4,&token.to_le_bytes())?;for(j,v)in[p,p+1,(p+1)/4,(p+1).min(g.selection)].into_iter().enumerate(){mapped[1].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.as_mut().ok_or(Error::ContextPoisoned)?.write((i*4+j)*4,&(v as i32).to_le_bytes())?}
   for(offset,heads)in[(0,g.heads),(g.max_t*g.heads,g.kv_heads),(g.max_t*(g.heads+g.kv_heads),g.index_heads)]{for h in 0..heads{mapped[2].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.as_mut().ok_or(Error::ContextPoisoned)?.write((offset+i*heads+h)*4,&(p as i32).to_le_bytes())?}}
  }
  for flag in 9..=12{mapped[flag].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.as_mut().ok_or(Error::ContextPoisoned)?.publish_u32(0,0)?}std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
  self.last_t=t;self.last_position=position;self.last_tokens[..t].copy_from_slice(tokens);self.generation=generation;self.physical.generation.set(generation);self.last_keep=0;Ok(generation)
 }
 pub(crate) fn stage_ple(&mut self,values:&[f32])->Result<()>{self.validate_context(self.physical.context)?;if self.last_t==0||values.len()!=self.last_t*self.geometry().n||values.iter().any(|x|!x.is_finite()){return Err(Error::InvalidQwenShape)}let m=&self.physical.mapped;let mut slot=m[4].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;let m=slot.as_mut().ok_or(Error::ContextPoisoned)?;let mut bytes=Vec::new();bytes.try_reserve_exact(values.len()*4).map_err(|_|Error::HostAllocation)?;for x in values{bytes.extend_from_slice(&x.to_le_bytes())}m.write(0,&bytes)?;Ok(())}
 pub(crate) fn stage_commit(&mut self,keep:usize)->Result<()>{self.validate_context(self.physical.context)?;if !(1..=self.last_t).contains(&keep){return Err(Error::InvalidQwenShape)}let m=&self.physical.mapped;let mut slot=m[3].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;let m=slot.as_mut().ok_or(Error::ContextPoisoned)?;m.write(0,&(keep as i32).to_le_bytes())?;m.write(4,&(keep as i32-1).to_le_bytes())?;for t in 0..self.geometry().max_t{let p=if t<keep{(self.last_position+t)as i32}else{-1};m.write((2+t)*4,&p.to_le_bytes())?}std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);self.last_keep=keep;Ok(())}
 pub(crate) fn release_gpu_waits(&mut self)->Result<()>{self.released=true;let m=&self.physical.mapped;for i in 10..=12{m[i].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.as_mut().ok_or(Error::ContextPoisoned)?.publish_u32(0,u32::MAX)?}std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);Ok(())}
 /// Host words the live release/diagnostic registry may read and raise.
 pub(in crate::original_verify) fn host_words(&self)->Result<diag::HostWords>{let w=|i:usize|->Result<usize>{self.physical.mapped.get(i).ok_or(Error::InvalidQwenShape)?.try_borrow().map_err(|_|Error::InvalidQwenShape)?.as_ref().ok_or(Error::ContextPoisoned)?.host_address(0,4)};Ok(diag::HostWords{seq:w(9)?,served:w(10)?,plan:w(11)?,copies:w(12)?})}
 pub fn profile_enabled(&self)->bool{self.physical.prof.is_some()}
 /// The window's GPU stage stamps, read only after the genuine post-window fences.
 pub(crate) fn read_profile(&self)->Result<Vec<u64>>{
  let b=self.physical.prof.as_ref().ok_or(Error::InvalidQwenShape)?;self.validate_context(self.physical.context)?;
  let words=profile::profile_stamp_words(48);let mut bytes=zero(words*8)?;let guard=self.physical.context.enter()?;
  let copy=self.physical.context.driver.api.copy_to(handle(b)?,&mut bytes);let sync=self.physical.context.driver.api.synchronize();let pop=guard.finish();
  if copy.as_ref().err().is_some_and(transport)||sync.is_err()||pop.is_err(){self.physical.failed.set(true);poison(self.physical.context);std::mem::forget(bytes);return combine(combine(copy,sync),pop).map(|()|unreachable!())}
  combine(combine(copy,sync),pop)?;Ok(bytes.as_chunks::<8>().0.iter().map(|b|u64::from_le_bytes(*b)).collect())
 }
 pub fn doorbell_sequence(&self)->Result<u32>{self.physical.mapped[9].try_borrow().map_err(|_|Error::InvalidQwenShape)?.as_ref().ok_or(Error::ContextPoisoned)?.read_u32(0)}
 pub(crate) fn publish_empty_plan(&mut self,group:usize,ring:u32)->Result<()>{if group>1||ring==0||ring>96{return Err(Error::InvalidQwenShape)}let m=&self.physical.mapped;let mut slot=m[14].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;let p=slot.as_mut().ok_or(Error::ContextPoisoned)?;let base=group*self.physical.layout.plan_i32*4;for o in [0,4,8,16,(self.physical.layout.plan_i32-self.geometry().max_t*self.geometry().k-2)*4]{p.write(base+o,&0i32.to_le_bytes())?}m[11].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.as_mut().ok_or(Error::ContextPoisoned)?.publish_u32(0,ring)?;m[12].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.as_mut().ok_or(Error::ContextPoisoned)?.raise_u32(0,ring)}
 pub(crate) fn retain_pcie_source(&mut self,bank:Rc<crate::MappedExpertBank<'ctx>>)->Result<()>{if !self.pcie_sources.iter().any(|b|Rc::ptr_eq(b,&bank)){self.pcie_sources.try_reserve(1).map_err(|_|Error::HostAllocation)?;self.pcie_sources.push(bank)}Ok(())}
 /// Only after the copy stream drained (the window's own fence).
 pub(crate) fn release_pcie_sources(&mut self){self.pcie_sources.clear()}
 pub fn close(self)->Result<()>{let Self{physical,pcie_sources,..}=self;let closed=match Rc::try_unwrap(physical){Ok(mut owner)=>owner.close(),Err(_)=>Err(Error::InvalidQwenShape)};drop(pcie_sources);closed}
 /// Fixed real layer operands and borrowed source weights remain alive inside
 /// the graph aggregate. No host-made readiness or arbitrary handles enter.
 pub fn gdn_journal<'a>(&self,canonical:&mut OriginalVerifyCanonicalGdn<'ctx>,weights:[OriginalVerifyGdnWeights<'a,'ctx>;36],ple:Option<&'a DeviceBuffer<'ctx>>)->Result<OriginalVerifyGdnJournal<'a,'ctx>>{
  self.validate_context(self.physical.context)?;canonical.validate_context(self.physical.context)?;
  let owned=canonical.inner.buffer.as_ref().ok_or(Error::ContextPoisoned)?;let arena=self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
  if handle(owned)?.overlaps(owned.len(),handle(arena)?,arena.len()){return Err(Error::OutputAliasesInput)}
  for w in &weights{for(b,n)in[(w.conv,10240*4*4),(w.alpha,48*2560*2),(w.beta,48*2560*2),(w.dt,48*4),(w.a,48*4),(w.norm,128*4)]{admit(self.physical.context,b,n)?;if handle(b)?.overlaps(n,handle(owned)?,owned.len())||handle(b)?.overlaps(n,handle(arena)?,arena.len()){return Err(Error::OutputAliasesInput)}}}
  if let Some(history)=ple{admit(self.physical.context,history,9*10240*4)?;if handle(history)?.overlaps(history.len(),handle(arena)?,arena.len())||handle(history)?.overlaps(history.len(),handle(owned)?,owned.len()){return Err(Error::OutputAliasesInput)}}
  Ok(OriginalVerifyGdnJournal{physical:self.physical.clone(),canonical:canonical.inner.clone(),weights,ple,commands:RefCell::new(Vec::new())})
 }
}
impl<'ctx> OriginalVerifyRow<'ctx>{pub fn position(&self)->usize{self.position}pub fn validate_context(&self,c:&Context<'_>)->Result<()>{self.physical.validate(c)?;if self.physical.generation.get()!=self.generation{return Err(Error::InvalidQwenShape)}Ok(())}pub(crate) fn residual(&self)->Result<crate::ffi::BufferHandle>{self.validate_context(self.physical.context)?;let bytes=self.physical.layout.geometry.hc*self.physical.layout.geometry.n*4;let s=self.physical.layout.span("R")?;let b=self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;handle(b)?.checked_subspan(b.len(),s.offset+self.row*bytes,bytes)}}
impl<'ctx> OriginalVerifyWindow<'ctx>{
 pub fn rows(&self)->usize{self.rows}
 pub fn first_position(&self)->usize{self.position}
 pub fn generation(&self)->u64{self.generation}
 pub fn sampled_ids(&self)->Result<&[i32]>{self.validate_context(self.physical.context)?;Ok(&self.sampled_ids[..self.rows])}
 /// Exact outputs of this completed graph, not merely matching dimensions.
 pub fn validate_selection(&self,s:&crate::NativeHeadSelection)->Result<()>{self.validate_context(self.physical.context)?;if s.position()!=self.position as u64||s.vocabulary()!=self.physical.layout.geometry.vocabulary||s.ids()!=&self.sampled_ids[..self.rows]{return Err(Error::InvalidQwenShape)}Ok(())}
 pub fn validate_context(&self,c:&Context<'_>)->Result<()>{self.physical.validate(c)?;if self.physical.generation.get()!=self.generation{return Err(Error::InvalidQwenShape)}Ok(())}
 pub(crate) fn residuals(&self)->Result<crate::ffi::BufferHandle>{self.alias("R",self.rows*self.physical.layout.geometry.hc*self.physical.layout.geometry.n*4)}
 pub(crate) fn tokens(&self)->Result<crate::ffi::BufferHandle>{self.alias("tok",self.rows*4)}
 pub(super) fn alias(&self,name:&str,bytes:usize)->Result<crate::ffi::BufferHandle>{self.validate_context(self.physical.context)?;let span=self.physical.layout.span(name)?;if bytes>span.bytes{return Err(Error::InvalidSize)}let b=self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;handle(b)?.checked_subspan(b.len(),span.offset,bytes)}
}
/// The journal resolves arena spans for the pure window plans.
impl kernels::ArenaMap for OriginalVerifyGdnJournal<'_, '_>{fn span(&self,name:&str,offset:usize,bytes:usize)->Result<u64>{self.physical.span(name,offset,bytes)}}
impl resources::Sealed for OriginalVerifyGdnJournal<'_, '_>{}
impl OriginalGraphResources for OriginalVerifyGdnJournal<'_, '_>{fn validate_context(&self,c:&Context<'_>)->Result<()>{self.physical.validate(c)?;self.canonical.validate_context(c)}}
