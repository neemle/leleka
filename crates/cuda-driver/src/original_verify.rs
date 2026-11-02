//! Original Verifier physical arena, retained GDN operands and accepted-prefix
//! commit. Numerical owners only: the runtime must bind genuine current session
//! lineage before each window and publication. No prompt-GEMM fallback.
#[path="original_verify_ffi.rs"] #[allow(unsafe_code)] pub(crate) mod abi;
#[path="original_verify_mapped.rs"] #[allow(unsafe_code)] mod mapped;
#[path="original_verify_layout.rs"] mod layout;
#[path="original_verify_diag.rs"] #[allow(unsafe_code)] mod diag;
#[path="original_verify_profile.rs"] mod profile;
#[path="original_verify_logits.rs"] mod logits;
#[path="original_verify_window_plan.rs"] pub(crate) mod window_plan;
#[path="original_verify_window_record.rs"] pub(crate) mod window_record;
#[path="original_verify_window_kernels.rs"] pub(crate) mod kernels;
#[path="original_verify_window_proj.rs"] pub(crate) mod proj;
#[path="original_verify_window_gr.rs"] pub(crate) mod gr;
#[path="original_verify_window_qsa.rs"] pub(crate) mod qsa;
#[path="original_verify_window_moe.rs"] pub(crate) mod moe;
#[path="original_verify_window_chain.rs"] pub(crate) mod chain;
#[path="original_verify_window_sm120.rs"] pub(crate) mod sm120;
#[path="original_verify_window_draft.rs"] pub(crate) mod draft;
#[path="original_verify_window_planner.rs"] pub(crate) mod planner;
#[cfg(test)] #[path="original_verify_window_gpu.rs"] mod window_gpu;
pub use layout::{OriginalVerifyGeometry,OriginalVerifyLayout,OriginalVerifySpan};
pub use diag::{OriginalVerifyDiag,original_verify_diagnostics,original_verify_live_count,original_verify_release_live,write_original_verify_diagnostics};
pub use profile::{OriginalVerifyProfile,PROFILE_STAMPS_PER_LAYER,profile_stamp_slot,profile_stamp_words};
pub use logits::{RowLogprob,analyse_row,logpos_topk_from_environment,top_k,write_row_line,write_window_logprobs};
use abi::{Arg,Command,Module};
use mapped::MappedAllocation;
use crate::{Context,DeviceBuffer,Error,Result,combine};
use crate::original_gpu_schedule::{OriginalCapture,OriginalGraphResources,resources};
use std::{cell::{Cell,RefCell},rc::Rc};
const ASSET:&[u8]=concat!(include_str!("original_verify.ptx"),"\0").as_bytes();
const QSA_ASSET:&[u8]=concat!(include_str!("original_verify_qsa.ptx"),"\0").as_bytes();
const ASSET_SHA:[u8;32]=[208,218,218,103,21,251,128,139,179,40,130,145,253,74,92,41,231,143,215,250,110,112,242,185,77,34,15,134,11,180,51,83];
const QSA_ASSET_SHA:[u8;32]=[245,123,65,130,226,25,43,231,245,211,25,231,165,224,47,170,95,194,69,192,97,66,108,210,191,193,57,207,69,58,220,5];
const QSA_ENTRIES:&[&str]=&["verify_qsa_append_analytic","verify_qsa_append_table"];
const RESERVE:usize=128<<20;
const STATE_WORDS:usize=128*48*128;
const HISTORY_WORDS:usize=10240*3;
const LAYER_BYTES:usize=(STATE_WORDS+HISTORY_WORDS)*4;
const CANONICAL_BYTES:usize=36*LAYER_BYTES;
const EPS:f32=1e-6;
const ENTRIES:&[&str]=&["verify_gdn_conv_l2_multi_kernel","verify_gdn_conv_commit_kernel","verify_gdn_ab_multi_kernel","verify_gdn_step_norm_multi_kernel","verify_embedding_gather_dev_kernel","verify_broadcast_streams_kernel","verify_copy_indexed_kernel","verify_fetch_blobs_kernel","verify_rebase_ptrs_kernel","verify_add_streams_broadcast_kernel","verify_ident_hits_kernel","verify_gather_rows_16","verify_gather_rows_4","verify_gather_rows_1","verify_map_ids_kernel","verify_row_top_prob_kernel","verify_mtp_select_kernel","verify_dense_steps_kernel","verify_window_ids_kernel","verify_wait_flag_ge_kernel","verify_resident_plan_kernel","verify_wait_flag_ge_or_kernel","verify_copy_i32_unless_kernel","verify_copy_or_zero_kernel","verify_gpu_stamp_kernel","verify_copy_from_mapped_kernel","verify_copy_rows_from_mapped_kernel","verify_doorbell_publish_kernel","verify_copy_i32_from_mapped_kernel","verify_clear_status","verify_scan_logits"];
/// `LELEKA_WINDOW_MODULE_CACHE=off`: every verifier bank loads its window modules again (A/B control).
fn share_window_modules()->bool{static ON:std::sync::OnceLock<bool>=std::sync::OnceLock::new();*ON.get_or_init(||!std::env::var("LELEKA_WINDOW_MODULE_CACHE").is_ok_and(|v|v=="off"||v=="0"))}
fn admission(c:&Context<'_>,n:usize)->Result<()>{let need=n.checked_add(RESERVE).ok_or(Error::InvalidSize)?;if c.is_poisoned(){return Err(Error::ContextPoisoned)}if c.allocated_bytes().checked_add(need).is_none_or(|x|x>c.budget_bytes())||c.memory_info()?.0<need{return Err(Error::BudgetExceeded)}Ok(())}
fn handle(b:&DeviceBuffer<'_>)->Result<crate::ffi::BufferHandle>{b.handle.ok_or(Error::ContextPoisoned)}
fn admit(c:&Context<'_>,b:&DeviceBuffer<'_>,bytes:usize)->Result<u64>{if !std::ptr::eq(c,b.context){return Err(Error::ContextMismatch)}if b.len()!=bytes{return Err(Error::ShapeMismatch{expected:bytes,actual:b.len()})}handle(b)?.validate_projection_extent(bytes,4)?;Ok(handle(b)?.qwen_address())}
fn poison(c:&Context<'_>){c.poison();c.retain_driver()}
fn transport(e:&Error)->bool{match e{Error::Driver{..}|Error::ContextPoisoned|Error::UnexpectedContext=>true,Error::Multiple{primary,secondary}=>transport(primary)||transport(secondary),_=>false}}
fn zero(n:usize)->Result<Vec<u8>>{let mut b=Vec::new();b.try_reserve_exact(n).map_err(|_|Error::HostAllocation)?;b.resize(n,0);Ok(b)}
fn check_commands(c:&Vec<Command>)->Result<()>{let mut bytes=c.capacity().checked_mul(std::mem::size_of::<Command>()).ok_or(Error::InvalidSize)?;for x in c{bytes=bytes.checked_add(x.abi_bytes()?).ok_or(Error::InvalidSize)?;}if bytes>16<<20{return Err(Error::HostAllocation)}Ok(())}
fn command(name:&'static str,grid:[u32;3],block:[u32;3],args:Vec<Arg>)->Result<Command>{Command::new(name,grid,block,0,args)}
fn sealed_asset(asset:&'static[u8],digest:[u8;32])->Result<&'static[u8]>{
 if asset.len()<2||asset.last()!=Some(&0)||asset[..asset.len()-1].contains(&0)||crate::qwen_ffi::sha256(&asset[..asset.len()-1])!=digest{return Err(Error::UnsupportedQwenOperation)}
 Ok(asset)
}
/// Sealed `verify_gather_rows_*` kernels for the Original draft-head gather of
/// `MtpDrafter::bind` (`gather_rows`, mtp.cpp:406). The caller must hold the
/// owning context current and close the module while it still is.
pub(crate) fn gather_rows_module()->Result<Module>{Module::load(sealed_asset(ASSET,ASSET_SHA)?,ENTRIES)}

/// Real contiguous Original canonical state/history allocation. Constructor
/// takes the ACTUAL prompt-end F32 bytes; no implicit zero/new-session relabel.
/// Runtime authenticates those bytes against its GdnPrior before calling.
struct Canonical<'ctx>{context:&'ctx Context<'ctx>,buffer:Option<DeviceBuffer<'ctx>>,failed:Cell<bool>}
pub struct OriginalVerifyCanonicalGdn<'ctx>{inner:Rc<Canonical<'ctx>>}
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
 fn span(&self,layer:usize,history:bool)->Result<u64>{self.validate_context(self.context)?;if layer>=36{return Err(Error::InvalidQwenShape)}let b=self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;let offset=layer*LAYER_BYTES+if history{STATE_WORDS*4}else{0};let bytes=if history{HISTORY_WORDS*4}else{STATE_WORDS*4};Ok(handle(b)?.checked_subspan(b.len(),offset,bytes)?.qwen_address())}
 pub fn with_layer<R>(&self,layer:usize,read:impl FnOnce(&[f32],&[f32])->Result<R>)->Result<R>{
  self.validate_context(self.context)?;if layer>=36{return Err(Error::InvalidQwenShape)}let mut bytes=zero(LAYER_BYTES)?;let b=self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;let h=handle(b)?.checked_subspan(b.len(),layer*LAYER_BYTES,LAYER_BYTES)?;
  let guard=self.context.enter()?;let copy=self.context.driver.api.copy_to(h,&mut bytes);let sync=self.context.driver.api.synchronize();let pop=guard.finish();if copy.as_ref().err().is_some_and(transport)||sync.is_err()||pop.is_err(){poison(self.context);std::mem::forget(bytes);return combine(combine(copy,sync),pop).map(|()|unreachable!())}combine(combine(copy,sync),pop)?;
  let mut values=Vec::new();values.try_reserve_exact(STATE_WORDS+HISTORY_WORDS).map_err(|_|Error::HostAllocation)?;values.extend(bytes.as_chunks::<4>().0.iter().map(|b|f32::from_le_bytes(*b)));if values.iter().any(|x|!x.is_finite()){return Err(Error::NonFiniteMmqOutput("Original committed GDN"))}read(&values[..STATE_WORDS],&values[STATE_WORDS..])
 }
 fn close_inner(&mut self)->Result<()>{self.failed.set(true);let Some(b)=self.buffer.take()else{return Ok(())};if self.context.is_poisoned(){std::mem::forget(b);return Err(Error::ContextPoisoned)}b.release()}
}
impl Drop for Canonical<'_>{fn drop(&mut self){let _=self.close_inner();}}
impl OriginalVerifyCanonicalGdn<'_>{
 pub fn allocated_bytes(&self)->usize{self.inner.allocated_bytes()}
 pub fn validate_context(&self,c:&Context<'_>)->Result<()>{self.inner.validate_context(c)}
 pub fn with_layer<R>(&self,layer:usize,read:impl FnOnce(&[f32],&[f32])->Result<R>)->Result<R>{if Rc::strong_count(&self.inner)!=1{return Err(Error::InvalidQwenShape)}self.inner.with_layer(layer,read)}
 pub fn close(self)->Result<()>{match Rc::try_unwrap(self.inner){Ok(mut owner)=>owner.close_inner(),Err(_)=>Err(Error::InvalidQwenShape)}}
}

struct Physical<'ctx>{context:&'ctx Context<'ctx>,layout:OriginalVerifyLayout,arena:Option<DeviceBuffer<'ctx>>,prof:Option<DeviceBuffer<'ctx>>,mapped:[RefCell<Option<MappedAllocation>>;15],module:Option<Module>,qsa_module:Option<Module>,window:RefCell<Vec<(&'static str,Rc<Module>,Vec<&'static str>)>>,generation:Cell<u64>,failed:Cell<bool>}
impl Physical<'_>{
 fn validate(&self,c:&Context<'_>)->Result<()>{if !std::ptr::eq(c,self.context){return Err(Error::ContextMismatch)}if self.failed.get()||c.is_poisoned()||self.module.is_none()||self.qsa_module.is_none(){return Err(Error::ContextPoisoned)}admit(c,self.arena.as_ref().ok_or(Error::ContextPoisoned)?,self.layout.bytes).map(|_|())}
 fn span(&self,name:&str,offset:usize,bytes:usize)->Result<u64>{self.validate(self.context)?;let s=self.layout.span(name)?;let b=self.arena.as_ref().ok_or(Error::ContextPoisoned)?;if bytes==0||offset.checked_add(bytes).is_none_or(|n|n>s.bytes){return Err(Error::InvalidSize)}Ok(handle(b)?.checked_subspan(b.len(),s.offset+offset,bytes)?.qwen_address())}
 /// Load (once) the sealed PTX modules a window producer launches from. Runs before any capture
 /// (module loading is not capturable). Specs naming the same PTX file share one module (entries
 /// unioned). Every sealed module is loaded; the first unsealed one fails closed AFTER that, by name.
 fn ensure_window_assets(&self,specs:&[&'static kernels::AssetSpec])->Result<()>{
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
 fn configure_window_shared(&self,attrs:&[(&'static kernels::AssetSpec,&'static str,usize)])->Result<()>{
  self.validate(self.context)?;if attrs.is_empty(){return Ok(())}
  let guard=self.context.enter()?;let mut result=Ok(());
  {let loaded=self.window.try_borrow().map_err(|_|Error::InvalidQwenShape)?;for(spec,entry,bytes)in attrs{match loaded.iter().find(|(n,_,_)|*n==spec.key()){Some((_,m,_))=>{result=combine(result,m.set_max_dynamic_shared(entry,*bytes))},None=>{result=combine(result,Err(Error::InvalidDriverValue(spec.unsealed)))}}}}
  let pop=guard.finish();if result.as_ref().err().is_some_and(transport)||pop.is_err(){self.failed.set(true);poison(self.context)}combine(result,pop)
 }
 /// `cuDeviceGetAttribute` of the verifier context's device (compute capability and shared-memory limits that Original
 /// reads when it picks kernel variants).
 fn window_device_attribute(&self,attribute:i32)->Result<i32>{
  self.validate(self.context)?;let guard=self.context.enter()?;
  let value=match self.module.as_ref(){Some(m)=>m.device_attribute(attribute),None=>Err(Error::ContextPoisoned)};
  let pop=guard.finish();if value.as_ref().err().is_some_and(transport)||pop.is_err(){self.failed.set(true);poison(self.context)}pop?;value
 }
 fn mapped_address(&self,i:usize,offset:usize,bytes:usize)->Result<u64>{self.mapped.get(i).ok_or(Error::InvalidQwenShape)?.try_borrow().map_err(|_|Error::InvalidQwenShape)?.as_ref().ok_or(Error::ContextPoisoned)?.address(offset,bytes)}
 fn close(&mut self)->Result<()>{if self.arena.is_none()&&self.prof.is_none()&&self.module.is_none()&&self.qsa_module.is_none()&&self.window.get_mut().is_empty(){return Ok(())}self.failed.set(true);if self.context.is_poisoned(){if let Some(b)=self.arena.take(){std::mem::forget(b)}if let Some(b)=self.prof.take(){std::mem::forget(b)}if let Some(m)=self.module.take(){std::mem::forget(m)}if let Some(m)=self.qsa_module.take(){std::mem::forget(m)}for(_,m,_)in self.window.get_mut().drain(..){std::mem::forget(m)}for m in self.mapped.iter_mut().filter_map(|m|m.get_mut().take()){std::mem::forget(m)}return Err(Error::ContextPoisoned)}let sync=self.context.synchronize();if sync.is_err(){poison(self.context);return combine(sync,self.close())}let mut result=combine(self.arena.take().map_or(Ok(()),DeviceBuffer::release),self.prof.take().map_or(Ok(()),DeviceBuffer::release));if self.context.is_poisoned(){return combine(result,self.close())}let guard=match self.context.enter(){Ok(g)=>g,Err(e)=>return combine(combine(result,Err(e)),self.close())};for mut m in self.mapped.iter_mut().filter_map(|m|m.get_mut().take()){result=combine(result,m.close());if result.is_err(){std::mem::forget(m)}}let mut unload=combine(self.module.take().map_or(Ok(()),Module::close),self.qsa_module.take().map_or(Ok(()),Module::close));for(_,m,_)in self.window.get_mut().drain(..){if let Ok(m)=Rc::try_unwrap(m){unload=combine(unload,m.close());}}let pop=guard.finish();if unload.is_err()||pop.is_err(){poison(self.context)}combine(combine(result,unload),pop)}
}
impl Drop for Physical<'_>{fn drop(&mut self){let _=self.close();}}
/// One genuine fixed max-T bank. Root keeps this in every captured graph's
/// resource aggregate; commands retain the stable ABI through final graph drain.
pub struct OriginalVerifyBank<'ctx>{physical:Rc<Physical<'ctx>>,last_t:usize,last_position:usize,last_tokens:[i32;8],generation:u64,last_keep:usize,released:bool,
 /// Registered expert banks a window's PCIe DMA reads (`publish_gpu_plan`), held until the copy-stream fence.
 pcie_sources:Vec<Rc<crate::MappedExpertBank<'ctx>>>,
 /// `Verifier::set_pcie_mode` of the recorded window graphs (0 DMA, 2 copy kernel): how `publish_gpu_plan` stages,
 /// and with the copy kernel the per-layer gate/up/down lengths the graphs copy (every published span must match).
 pub(crate) pcie_mode:u8,pub(crate) pcie_roles:Option<[[usize;3];48]>}
impl<'ctx> OriginalVerifyBank<'ctx>{
 fn new(context:&'ctx Context<'ctx>,geometry:OriginalVerifyGeometry)->Result<Self>{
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
/// Actual final residual row from a COMPLETED all-T verification graph. This
/// retains the true arena; old generation refuses before every driver consumer.
/// It carries no session/target provenance: Root binds the genuine txn separately.
pub struct OriginalVerifyRow<'ctx>{physical:Rc<Physical<'ctx>>,generation:u64,row:usize,position:usize}
impl<'ctx> OriginalVerifyRow<'ctx>{pub fn position(&self)->usize{self.position}pub fn validate_context(&self,c:&Context<'_>)->Result<()>{self.physical.validate(c)?;if self.physical.generation.get()!=self.generation{return Err(Error::InvalidQwenShape)}Ok(())}pub(crate) fn residual(&self)->Result<crate::ffi::BufferHandle>{self.validate_context(self.physical.context)?;let bytes=self.physical.layout.geometry.hc*self.physical.layout.geometry.n*4;let s=self.physical.layout.span("R")?;let b=self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;handle(b)?.checked_subspan(b.len(),s.offset+self.row*bytes,bytes)}}
/// Actual whole residual/token bank from a successful completed window.
/// Retains the real allocation, not a mapped-host alias or runtime capability.
/// Consumers validate again before capture/replay; next staging invalidates it.
pub struct OriginalVerifyWindow<'ctx>{physical:Rc<Physical<'ctx>>,generation:u64,rows:usize,position:usize,sampled_ids:[i32;8]}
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
 fn alias(&self,name:&str,bytes:usize)->Result<crate::ffi::BufferHandle>{self.validate_context(self.physical.context)?;let span=self.physical.layout.span(name)?;if bytes>span.bytes{return Err(Error::InvalidSize)}let b=self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;handle(b)?.checked_subspan(b.len(),span.offset,bytes)}
}
/// All actual GDN non-matrix source operands. Matrix projections are Root's
/// genuine native MMVQ producer, ordered before the retained operand consumers.
#[derive(Clone,Copy)]
#[repr(usize)]
pub enum OriginalVerifyGdnStage{Conv=0,AlphaBeta=1,Recurrence=2}
pub struct OriginalVerifyGdnWeights<'a,'ctx>{pub conv:&'a DeviceBuffer<'ctx>,pub alpha:&'a DeviceBuffer<'ctx>,pub beta:&'a DeviceBuffer<'ctx>,pub dt:&'a DeviceBuffer<'ctx>,pub a:&'a DeviceBuffer<'ctx>,pub norm:&'a DeviceBuffer<'ctx>}
pub struct OriginalVerifyGdnJournal<'a,'ctx>{physical:Rc<Physical<'ctx>>,canonical:Rc<Canonical<'ctx>>,weights:[OriginalVerifyGdnWeights<'a,'ctx>;36],ple:Option<&'a DeviceBuffer<'ctx>>,commands:RefCell<Vec<Command>>}
/// The journal resolves arena spans for the pure window plans.
impl kernels::ArenaMap for OriginalVerifyGdnJournal<'_, '_>{fn span(&self,name:&str,offset:usize,bytes:usize)->Result<u64>{self.physical.span(name,offset,bytes)}}
impl resources::Sealed for OriginalVerifyGdnJournal<'_, '_>{}
impl OriginalGraphResources for OriginalVerifyGdnJournal<'_, '_>{fn validate_context(&self,c:&Context<'_>)->Result<()>{self.physical.validate(c)?;self.canonical.validate_context(c)}}
impl<'ctx> OriginalVerifyGdnJournal<'_, 'ctx>{
 /// The device history image the window rows advance (and the commit graph sets from `hist_snap`): the one buffer all aggregates share.
 pub(crate) fn ple_buffer(&self)->Option<&DeviceBuffer<'ctx>>{self.ple}
 pub(crate) fn submit(&self,capture:&mut OriginalCapture<'_, 'ctx>,commands:Vec<Command>)->Result<()>{capture.validate_context(self.physical.context)?;let stream=capture.stream_handle(self.physical.context)?;let module=self.physical.module.as_ref().ok_or(Error::ContextPoisoned)?;for c in &commands{module.admit(c)?}let mut retained=self.commands.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;retained.try_reserve_exact(commands.len()).map_err(|_|Error::HostAllocation)?;let first=retained.len();retained.extend(commands);check_commands(&retained)?;for c in &mut retained[first..]{if let Err(e)=module.launch(stream,c){if transport(&e){self.physical.failed.set(true);poison(self.physical.context)}return Err(e)}}Ok(())}
 pub(crate) fn submit_qsa(&self,capture:&mut OriginalCapture<'_, 'ctx>,commands:Vec<Command>)->Result<()>{
  capture.validate_context(self.physical.context)?;let stream=capture.stream_handle(self.physical.context)?;let module=self.physical.qsa_module.as_ref().ok_or(Error::ContextPoisoned)?;
  for c in &commands{module.admit(c)?;}let mut retained=self.commands.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;retained.try_reserve_exact(commands.len()).map_err(|_|Error::HostAllocation)?;let first=retained.len();retained.extend(commands);check_commands(&retained)?;
  for c in &mut retained[first..]{if let Err(error)=module.launch(stream,c){if transport(&error){self.physical.failed.set(true);poison(self.physical.context)}return Err(error)}}Ok(())
 }
 /// Pre-capture: load the sealed PTX assets the window producers will launch from.
 pub(crate) fn ensure_window_assets(&self,specs:&[&'static kernels::AssetSpec])->Result<()>{self.physical.ensure_window_assets(specs)}
 pub(crate) fn configure_window_shared(&self,attrs:&[(&'static kernels::AssetSpec,&'static str,usize)])->Result<()>{self.physical.configure_window_shared(attrs)}
 pub(crate) fn window_device_attribute(&self,attribute:i32)->Result<i32>{self.physical.window_device_attribute(attribute)}
 /// Launch window kernels (any loaded sealed asset) on the capture stream, in order.
 pub(crate) fn submit_launches(&self,capture:&mut OriginalCapture<'_, 'ctx>,launches:Vec<kernels::Launch>)->Result<()>{
  capture.validate_context(self.physical.context)?;let stream=capture.stream_handle(self.physical.context)?;
  let mut commands=Vec::new();commands.try_reserve_exact(launches.len()).map_err(|_|Error::HostAllocation)?;for l in &launches{commands.push(l.command()?)}
  let modules=self.physical.window.try_borrow().map_err(|_|Error::InvalidQwenShape)?;
  for(l,c)in launches.iter().zip(&commands){let m=modules.iter().find(|(n,_,_)|*n==l.asset.key()).ok_or(Error::InvalidDriverValue(l.asset.unsealed))?;m.1.admit(c)?}
  let mut retained=self.commands.try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;retained.try_reserve_exact(commands.len()).map_err(|_|Error::HostAllocation)?;let first=retained.len();retained.extend(commands);check_commands(&retained)?;
  for(i,c)in retained[first..].iter_mut().enumerate(){let m=modules.iter().find(|(n,_,_)|*n==launches[i].asset.key()).ok_or(Error::InvalidDriverValue(launches[i].asset.unsealed))?;if let Err(e)=m.1.launch(stream,c){if transport(&e){self.physical.failed.set(true);poison(self.physical.context)}return Err(e)}}Ok(())
 }
 pub(crate) fn context(&self)->&'ctx Context<'ctx>{self.physical.context}
 pub(crate) fn address(&self,name:&str,offset:usize,bytes:usize)->Result<u64>{self.physical.span(name,offset,bytes)}
 /// Literal mapped token/step/position copies at the start of each T graph.
 pub fn capture_inputs(&self,capture:&mut OriginalCapture<'_, 'ctx>,t:usize)->Result<()>{
  let g=self.geometry();if !(1..=g.max_t).contains(&t){return Err(Error::InvalidQwenShape)}let mut commands=Vec::new();commands.try_reserve_exact(4).map_err(|_|Error::HostAllocation)?;
  for(name,slot,count)in [("tok",0,t),("step",1,t*4),("pos",2,g.max_t*(g.heads+g.kv_heads+g.index_heads))]{commands.push(command("verify_copy_i32_from_mapped_kernel",[1,1,1],[128,1,1],vec![Arg::Address(self.physical.span(name,0,count*4)?),Arg::Address(self.physical.mapped_address(slot,0,count*4)?),Arg::I32(count as i32)])?);}
  if self.ple.is_some(){let words=t*g.n;commands.push(command("verify_copy_from_mapped_kernel",[(words/4).div_ceil(256).min(64)as u32,1,1],[256,1,1],vec![Arg::Address(self.physical.span("ple",0,words*4)?),Arg::Address(self.physical.mapped_address(4,0,words*4)?),Arg::I64((words/4)as i64)])?);}self.submit(capture,commands)
 }
 /// Literal `gpu_stamp(prof_, l*33+i, cs)` of `STRATA_VERIFY_PROFILE`; recorded for group 0 only
 /// and a no-op when the profile is off, so the captured graph is Original's either way.
 pub fn capture_stamp(&self,capture:&mut OriginalCapture<'_, 'ctx>,layer:usize,stage:usize)->Result<()>{
  let Some(b)=self.physical.prof.as_ref()else{return Ok(())};
  if layer>48||stage>=profile::PROFILE_STAMPS_PER_LAYER||(layer==48&&stage>1){return Err(Error::InvalidQwenShape)}
  let slot=profile::profile_stamp_slot(layer,stage);
  self.submit(capture,vec![command("verify_gpu_stamp_kernel",[1,1,1],[1,1,1],vec![Arg::Address(handle(b)?.qwen_address()),Arg::I32(slot as i32)])?])
 }
 /// Real group doorbell after the original router. The host may borrow only
 /// this completed group's mapped rows, while the captured GPU waits for M/A/B.
 pub fn capture_doorbell(&self,capture:&mut OriginalCapture<'_, 'ctx>,begin:usize,end:usize)->Result<()>{let g=self.geometry();if begin>=end||end>g.max_t{return Err(Error::InvalidQwenShape)}let n=end-begin;
  if chain::flags().glue{
   let a=|name:&str,off:usize,bytes:usize|self.physical.span(name,off,bytes);
   return self.submit_launches(capture,vec![kernels::Launch::new(&chain::CHAIN,chain::E_DOORBELL,[1,1,1],[1024,1,1],0,vec![kernels::A::P(a("mixed",begin*g.n*4,n*g.n*4)?),kernels::A::P(a("ids",begin*g.k*4,n*g.k*4)?),kernels::A::P(a("w",begin*g.k*4,n*g.k*4)?),kernels::A::I32((n*g.n)as i32),kernels::A::I32((n*g.k)as i32),kernels::A::P(self.physical.mapped_address(6,begin*g.n*4,n*g.n*4)?),kernels::A::P(self.physical.mapped_address(7,begin*g.k*4,n*g.k*4)?),kernels::A::P(self.physical.mapped_address(8,begin*g.k*4,n*g.k*4)?),kernels::A::P(self.physical.mapped_address(9,0,4)?)])?]);
  }
  self.submit(capture,vec![command("verify_doorbell_publish_kernel",[1,1,1],[1024,1,1],vec![Arg::Address(self.physical.span("mixed",begin*g.n*4,n*g.n*4)?),Arg::Address(self.physical.span("ids",begin*g.k*4,n*g.k*4)?),Arg::Address(self.physical.span("w",begin*g.k*4,n*g.k*4)?),Arg::I32((n*g.n)as i32),Arg::I32((n*g.k)as i32),Arg::Address(self.physical.mapped_address(6,begin*g.n*4,n*g.n*4)?),Arg::Address(self.physical.mapped_address(7,begin*g.k*4,n*g.k*4)?),Arg::Address(self.physical.mapped_address(8,begin*g.k*4,n*g.k*4)?),Arg::Address(self.physical.mapped_address(9,0,4)?)])?])
 }
 /// Exact batch convolution, BF16 MMVF alpha/beta, and recurrence. Canonical
 /// state/history are READ ONLY; retained qkv/h/gate/beta banks span all36 layers.
 pub fn capture_layer_stage(&self,stage:OriginalVerifyGdnStage,capture:&mut OriginalCapture<'_, 'ctx>,layer:usize,begin:usize,end:usize)->Result<()>{
  self.validate_context(self.physical.context)?;let g=self.physical.layout.geometry;if layer>=36||begin>=end||end>g.max_t{return Err(Error::InvalidQwenShape)}let n=end-begin;let w=&self.weights[layer];let c=self.physical.context;
  let qkv=self.physical.span("qkv_L",layer*g.max_t*g.channels*4,g.max_t*g.channels*4)?;
  let h=self.physical.span("h_L",layer*g.max_t*g.channels*4,g.max_t*g.channels*4)?;
  let gate=self.physical.span("gate_L",layer*g.max_t*g.value_heads*4,g.max_t*g.value_heads*4)?;
  let beta=self.physical.span("beta_L",layer*g.max_t*g.value_heads*4,g.max_t*g.value_heads*4)?;
  let mut commands=Vec::new();commands.try_reserve_exact(3).map_err(|_|Error::HostAllocation)?;
  commands.push(command("verify_gdn_conv_l2_multi_kernel",[80,n as u32,1],[128,1,1],vec![Arg::Address(self.canonical.span(layer,true)?),Arg::Address(qkv),Arg::Address(admit(c,w.conv,10240*4*4)?),Arg::Address(h),Arg::I32(10240),Arg::I32(32),Arg::F32(EPS),Arg::I32(begin as i32)])?);
  commands.push(command("verify_gdn_ab_multi_kernel",[12,1,1],[256,1,1],vec![Arg::Address(self.physical.span("mixed",begin*g.n*4,n*g.n*4)?),Arg::Address(admit(c,w.alpha,48*2560*2)?),Arg::Address(admit(c,w.beta,48*2560*2)?),Arg::Address(admit(c,w.dt,48*4)?),Arg::Address(admit(c,w.a,48*4)?),Arg::Address(gate+(begin*48*4) as u64),Arg::Address(beta+(begin*48*4) as u64),Arg::I32(2560),Arg::I32(48),Arg::I32(n as i32)])?);
  commands.push(command("verify_gdn_step_norm_multi_kernel",[48,1,1],[128,4,1],vec![Arg::Address(self.canonical.span(layer,false)?),Arg::Address(h),Arg::I32(10240),Arg::Address(gate),Arg::Address(beta),Arg::Address(self.physical.span("z",0,g.max_t*6144*4)?),Arg::Address(admit(c,w.norm,128*4)?),Arg::F32(EPS),Arg::Address(self.physical.span("y",0,g.max_t*6144*4)?),Arg::I32(16),Arg::I32(48),Arg::I32(end as i32),Arg::Address(0),Arg::I32(begin as i32)])?);
  if chain::flags().ab&&matches!(stage,OriginalVerifyGdnStage::AlphaBeta){
   let x=self.physical.span("mixed",begin*g.n*4,n*g.n*4)?;
   return self.submit_launches(capture,vec![kernels::Launch::new(&chain::CHAIN,chain::E_GDN_AB,[96,1,1],[32,1,1],0,vec![kernels::A::P(x),kernels::A::P(admit(c,w.alpha,48*2560*2)?),kernels::A::P(admit(c,w.beta,48*2560*2)?),kernels::A::P(admit(c,w.dt,48*4)?),kernels::A::P(admit(c,w.a,48*4)?),kernels::A::P(gate+(begin*48*4) as u64),kernels::A::P(beta+(begin*48*4) as u64),kernels::A::I32(2560),kernels::A::I32(48),kernels::A::I32(n as i32)])?]);
  }
  let mut selected=Vec::new();selected.try_reserve_exact(1).map_err(|_|Error::HostAllocation)?;selected.push(commands.swap_remove(stage as usize));self.submit(capture,selected)
 }
 /// First node of the literal commit graph: accepted count/row/positions.
 pub fn capture_commit_begin(&self,capture:&mut OriginalCapture<'_, 'ctx>)->Result<()>{
  self.validate_context(self.physical.context)?;let g=self.physical.layout.geometry;
  self.submit(capture,vec![command("verify_copy_i32_from_mapped_kernel",[1,1,1],[128,1,1],vec![Arg::Address(self.physical.span("commit",0,(g.max_t+2)*4)?),Arg::Address(self.physical.mapped_address(3,0,(g.max_t+2)*4)?),Arg::I32((g.max_t+2)as i32)])?])
 }
 /// Exactly one actual GDN layer at its original place among all48 layers.
 /// QSA layers are committed by the retained QSA journal between these calls.
 pub fn capture_commit_layer(&self,capture:&mut OriginalCapture<'_, 'ctx>,i:usize)->Result<()>{
  self.validate_context(self.physical.context)?;let g=self.physical.layout.geometry;if i>=36{return Err(Error::InvalidQwenShape)}let commit=self.physical.span("commit",0,(g.max_t+2)*4)?;
  let qkv=self.physical.span("qkv_L",i*g.max_t*10240*4,g.max_t*10240*4)?;let h=self.physical.span("h_L",i*g.max_t*10240*4,g.max_t*10240*4)?;let gate=self.physical.span("gate_L",i*g.max_t*48*4,g.max_t*48*4)?;let beta=self.physical.span("beta_L",i*g.max_t*48*4,g.max_t*48*4)?;
  self.submit(capture,vec![
   command("verify_gdn_conv_commit_kernel",[40,1,1],[256,1,1],vec![Arg::Address(self.canonical.span(i,true)?),Arg::Address(qkv),Arg::I32(10240),Arg::Address(commit)])?,
   command("verify_gdn_step_norm_multi_kernel",[48,1,1],[128,4,1],vec![Arg::Address(self.canonical.span(i,false)?),Arg::Address(h),Arg::I32(10240),Arg::Address(gate),Arg::Address(beta),Arg::Address(self.physical.span("z",0,g.max_t*6144*4)?),Arg::Address(admit(self.physical.context,self.weights[i].norm,128*4)?),Arg::F32(EPS),Arg::Address(self.physical.span("y_dummy",0,g.max_t*6144*4)?),Arg::I32(16),Arg::I32(48),Arg::I32(g.max_t as i32),Arg::Address(commit),Arg::I32(0)])?
  ])
 }
 /// Load the sealed `draft_commit.ptx` module before the commit graph is captured (module loading is not capturable).
 pub(crate) fn load_draft_commit_asset(&self)->Result<()>{self.physical.ensure_window_assets(&[&draft::DRAFT_COMMIT,&draft::DRAFT_COMMIT_QSA])}
 /// draft-round (`LELEKA_DRAFT_FUSED_COMMIT=on`): the 36 GDN layers' conv history commit and recurrence replay of `capture_commit_layer` in ONE launch
 /// (`draft_commit_gdn_layers`: grid (48 heads + 20 conv blocks, 36 layers)). The per-layer operands are affine in the layer (checked against the per-layer spans below).
 pub(crate) fn capture_commit_gdn_fused(&self,capture:&mut OriginalCapture<'_, 'ctx>)->Result<()>{
  self.validate_context(self.physical.context)?;let g=self.physical.layout.geometry;let t=g.max_t;
  let commit=self.physical.span("commit",0,(t+2)*4)?;
  let state0=self.canonical.span(0,false)?;let hist0=self.canonical.span(0,true)?;
  let rows=t*10240*4;let small=t*48*4;
  let qkv=self.physical.span("qkv_L",0,rows)?;let h=self.physical.span("h_L",0,rows)?;let gate=self.physical.span("gate_L",0,small)?;let beta=self.physical.span("beta_L",0,small)?;
  // affine layout: layer i of every operand is base + i * stride (the per-layer spans `capture_commit_layer` binds)
  for i in [1usize,17,35]{
   if self.canonical.span(i,false)?!=state0+(i*LAYER_BYTES)as u64||self.canonical.span(i,true)?!=hist0+(i*LAYER_BYTES)as u64
    ||self.physical.span("qkv_L",i*rows,rows)?!=qkv+(i*rows)as u64||self.physical.span("h_L",i*rows,rows)?!=h+(i*rows)as u64
    ||self.physical.span("gate_L",i*small,small)?!=gate+(i*small)as u64||self.physical.span("beta_L",i*small,small)?!=beta+(i*small)as u64{return Err(Error::InvalidQwenShape)}
  }
  if hist0<state0||(hist0-state0)as usize!=STATE_WORDS*4{return Err(Error::InvalidQwenShape)}
  self.submit_launches(capture,vec![kernels::Launch::new(&draft::DRAFT_COMMIT,draft::E_GDN,[48+20,36,1],[128,4,1],0,
   vec![kernels::A::Words(vec![state0,LAYER_BYTES as u64,(STATE_WORDS*4)as u64,qkv,h,gate,beta,commit,t as u64])])?])
 }
 /// Retain the actual PLE history after each chronological row, before its
 /// subsequent overwrite. Only the actual producer's capture calls this.
 /// Bring-up diagnostic (LELEKA_TRACE_LADDER): copy rows `[begin,end)` of the residual R into frame `frame` of the
 /// `dbg_ladder` region (frame = 2*layer + half). A no-op when the region was not laid out.
 pub fn capture_ladder(&self,capture:&mut OriginalCapture<'_, 'ctx>,frame:usize,begin:usize,end:usize)->Result<()>{
  if self.physical.layout.span("dbg_ladder").is_err(){return Ok(())}
  let g=self.physical.layout.geometry;let row=g.hc*g.n;if frame>=96||end>g.max_t||begin>=end{return Err(Error::InvalidQwenShape)}
  let mut commands=Vec::new();
  for t in begin..end{commands.push(command("verify_copy_from_mapped_kernel",[64,1,1],[256,1,1],vec![Arg::Address(self.physical.span("dbg_ladder",(frame*g.max_t+t)*row*4,row*4)?),Arg::Address(self.physical.span("R",t*row*4,row*4)?),Arg::I64((row/4)as i64)])?);}
  self.submit(capture,commands)
 }
 pub fn capture_ple_snapshot(&self,capture:&mut OriginalCapture<'_, 'ctx>,row:usize)->Result<()>{
  let g=self.physical.layout.geometry;if row>=g.max_t{return Err(Error::InvalidQwenShape)}let history=self.ple.ok_or(Error::InvalidQwenShape)?;let words=9*10240;let src=admit(self.physical.context,history,words*4)?;
  self.submit(capture,vec![command("verify_copy_from_mapped_kernel",[64,1,1],[256,1,1],vec![Arg::Address(self.physical.span("hist_snap",row*words*4,words*4)?),Arg::Address(src),Arg::I64((words/4)as i64)])?])
 }
 /// Post-drain integer exponent scan over the ACTUAL whole head output. This
 /// is an integration finite gate, never an id-as-finite certificate. The four
 /// byte status reuses retired hit_count scratch; no active kernel can alias it.
 pub(crate) fn validate_completed_logits(&self,stream:&mut crate::OriginalGpuStream<'ctx>,logits:&DeviceBuffer<'ctx>,rows:usize)->Result<()>{
  let _span_validate=crate::host_profile::span("head.validate_logits");self.validate_context(self.physical.context)?;stream.validate_context(self.physical.context)?;let g=self.physical.layout.geometry;if !(1..=g.max_t).contains(&rows){return Err(Error::InvalidQwenShape)}let words=rows.checked_mul(g.vocabulary).ok_or(Error::InvalidSize)?;let src=admit(self.physical.context,logits,words.checked_mul(4).ok_or(Error::InvalidSize)?)?;
  let arena=self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;if handle(logits)?.overlaps(logits.len(),handle(arena)?,arena.len()){return Err(Error::OutputAliasesInput)}let status=self.span("hit_count",0,4)?;
  let mut commands=vec![command("verify_clear_status",[1,1,1],[32,1,1],vec![Arg::Address(status.qwen_address())])?,command("verify_scan_logits",[words.div_ceil(256).min(65535)as u32,1,1],[256,1,1],vec![Arg::Address(src),Arg::U64(words as u64),Arg::Address(status.qwen_address())])?];
  let module=self.physical.module.as_ref().ok_or(Error::ContextPoisoned)?;for c in &commands{module.admit(c)?;}let span_vs=crate::host_profile::span("head.validate_stream");let launched=stream.with_enqueue(|h|{for c in &mut commands{module.launch(h,c)?;}Ok(())});let sync=stream.synchronize();drop(span_vs);if sync.is_err(){self.physical.failed.set(true);poison(self.physical.context);std::mem::forget(commands);return combine(launched,sync)}combine(launched,sync)?;
  let span_vc=crate::host_profile::span("head.validate_ctx_copy");let mut bytes=zero(4)?;let guard=self.physical.context.enter()?;let copy=self.physical.context.driver.api.copy_to(status,&mut bytes);let sync=self.physical.context.driver.api.synchronize();let pop=guard.finish();drop(span_vc);if copy.as_ref().err().is_some_and(transport)||sync.is_err()||pop.is_err(){self.physical.failed.set(true);poison(self.physical.context);std::mem::forget(bytes);return combine(combine(copy,sync),pop)}combine(combine(copy,sync),pop)?;if u32::from_le_bytes(bytes[..4].try_into().map_err(|_|Error::InvalidSize)?)!=0{return Err(Error::NonFiniteMmqOutput("Original Verifier full logits"))}Ok(())
 }
 /// Actual original PLE history image; selected accepted row, never final-image
 /// metadata relabel. Borrowed destination must survive the graph aggregate.
 pub fn capture_ple_commit(&self,capture:&mut OriginalCapture<'_, 'ctx>)->Result<()>{let history=self.ple.ok_or(Error::InvalidQwenShape)?;let bytes=9*10240*4;let dst=admit(self.physical.context,history,bytes)?;let arena=self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;if handle(history)?.overlaps(bytes,handle(arena)?,arena.len()){return Err(Error::OutputAliasesInput)}self.submit(capture,vec![command("verify_copy_indexed_kernel",[64,1,1],[256,1,1],vec![Arg::Address(dst),Arg::Address(self.physical.span("hist_snap",0,self.physical.layout.geometry.max_t*bytes)?),Arg::I64((9*10240)as i64),Arg::Address(self.physical.span("commit",4,4)?),Arg::I64((9*10240)as i64)])?])}
 /// Closed driver sibling producers resolve physical slices through the actual
 /// bank owner, not by constructing false whole DeviceBuffers around aliases.
 pub(crate) fn span(&self,name:&str,offset:usize,bytes:usize)->Result<crate::ffi::BufferHandle>{let s=self.physical.layout.span(name)?;if bytes==0||offset.checked_add(bytes).is_none_or(|e|e>s.bytes){return Err(Error::InvalidSize)}let b=self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;handle(b)?.checked_subspan(b.len(),s.offset+offset,bytes)}
}

/// Only real driver graph aggregates can implement this sealed association.
/// Root's all-layer aggregate returns its retained journal; runtime cannot mint it.
pub trait OriginalVerifyGraphResources<'ctx>:OriginalGraphResources{
 fn verifier_qsa(&self)->&crate::OriginalVerifyQsaJournal<'_, 'ctx>;
 fn verifier_journal(&self)->&OriginalVerifyGdnJournal<'_, 'ctx>;
}

/// The concrete all-owner resource aggregate for one captured verification
/// graph.  It retains the GDN state journal, the twelve QSA index images, and
/// the exact native-head output rows as one affine owner.  A graph cannot pair
/// a journal from one context with a head or QSA checkpoint from another.
pub struct OriginalVerifyResources<'a,'ctx>{
 context:&'ctx Context<'ctx>,
 journal:OriginalVerifyGdnJournal<'a,'ctx>,
 qsa:Rc<crate::OriginalVerifyQsaJournal<'a,'ctx>>,
 head:crate::OriginalNativeHeadRows<'ctx>,
}
impl<'a,'ctx> OriginalVerifyResources<'a,'ctx>{
 pub fn new(context:&'ctx Context<'ctx>,journal:OriginalVerifyGdnJournal<'a,'ctx>,
     qsa:Rc<crate::OriginalVerifyQsaJournal<'a,'ctx>>,head:crate::OriginalNativeHeadRows<'ctx>)->Result<Self>{
  journal.validate_context(context)?;
  qsa.validate_context(context)?;
  head.validate_context(context)?;
  Ok(Self{context,journal,qsa,head})
 }
}
impl resources::Sealed for OriginalVerifyResources<'_, '_>{}
impl OriginalGraphResources for OriginalVerifyResources<'_, '_>{
 fn validate_context(&self,context:&Context<'_>)->Result<()>{
  if !std::ptr::eq(self.context,context){return Err(Error::ContextMismatch)}
  self.journal.validate_context(context)?;
  self.qsa.validate_context(context)?;
  self.head.validate_context(context)
 }
}
impl<'ctx> OriginalVerifyGraphResources<'ctx> for OriginalVerifyResources<'_, 'ctx>{
 fn verifier_qsa(&self)->&crate::OriginalVerifyQsaJournal<'_, 'ctx>{self.qsa.as_ref()}
 fn verifier_journal(&self)->&OriginalVerifyGdnJournal<'_, 'ctx>{&self.journal}
}
impl<'ctx> crate::OriginalNativeHeadGraphResources<'ctx> for OriginalVerifyResources<'_, 'ctx>{
 fn native_head_rows(&self)->Result<&crate::OriginalNativeHeadRows<'ctx>>{Ok(&self.head)}
 fn native_head_rows_mut(&mut self)->Result<&mut crate::OriginalNativeHeadRows<'ctx>>{Ok(&mut self.head)}
}

impl OriginalVerifyGdnJournal<'_, '_>{
 pub(crate) fn has_ple(&self)->bool{self.ple.is_some()}
 pub(crate) fn ple_history_address(&self)->Result<Option<u64>>{self.ple.map(|b|Ok(handle(b)?.qwen_address())).transpose()}
 pub(crate) fn canonical_identity(&self)->usize{Rc::as_ptr(&self.canonical)as usize}
 pub(crate) fn geometry(&self)->OriginalVerifyGeometry{self.physical.layout.geometry}
 pub fn validate_bank(&self,bank:&OriginalVerifyBank<'_>)->Result<()>{if !Rc::ptr_eq(&self.physical,&bank.physical){return Err(Error::InvalidQwenShape)}self.validate_context(self.physical.context)}
}
#[path="original_verify_schedule.rs"] mod schedule;
#[path="original_verify_gpu_plan.rs"] mod gpu_plan;
pub use gpu_plan::{MAX_PCIE_FETCHES,OriginalVerifyGpuPlan,OriginalVerifyPcieSource};
#[cfg(any(test,feature="expert-tier-probe"))] #[path="original_verify_expert_probe.rs"] mod expert_probe;
#[cfg(any(test,feature="expert-tier-probe"))] pub use expert_probe::{OriginalExpertTierProbe,expert_probe_geometry};
pub use schedule::{OriginalVerifier,OriginalVerifyWindowResult,OriginalVerifyCpuRows,OriginalVerifyCpuSink};
#[path="original_verify_window_ops.rs"] mod window_ops;
pub use window_ops::{OriginalVerifyExpertLayout,OriginalVerifyWindowResources,UNBOUND_PRODUCERS,unsealed_window_assets};
pub use gr::{HcHalfBuffers,HcLayerBuffers,HcOutputBuffers,OriginalVerifyGrBinding,PleBuffers,PleKeyBuffer,PLE_SCRATCH_BYTES};
pub use moe::{OriginalVerifyExpertFormats,OriginalVerifyMoeBinding,OriginalVerifyMoeLayerWeights};
pub use qsa::{OriginalVerifyQsaBinding,OriginalVerifyQsaKvBinding,OriginalVerifyQsaLayerWeights,OriginalVerifyQsaPolicy,QsaRope};
pub use window_record::{ExpertTier,HcHalf,Projection,QuantSource,Rows,WindowOps,WindowPolicy,record_window};
pub use proj::{OriginalVerifyGdnProjections,OriginalVerifyNativeMatrix,OriginalVerifyProjBinding,OriginalVerifyQsaProjections};
pub use window_plan::{PlanLayout,WINDOW_LAYERS};

impl OriginalVerifyWindow<'_>{
 /// Structural geometry admission, not a numerical/session authority.
 pub(crate) fn validate_mtp_geometry(&self)->Result<()>{self.validate_context(self.physical.context)?;let g=self.physical.layout.geometry;if g.hc!=4||g.n!=2560||!(1..=8).contains(&self.rows){return Err(Error::InvalidQwenShape);}Ok(())}
 /// Only cached MTP graph address comparison may use the retained old physical
 /// owner after a newer completed generation supersedes it. This method mints
 /// no current-window readiness and the new window must validate independently.
 pub(crate) fn retained_residual_address_for_mtp(&self)->Result<u64>{self.physical.validate(self.physical.context)?;let s=self.physical.layout.span("R")?;let b=self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;Ok(handle(b)?.checked_subspan(b.len(),s.offset,self.rows*40960)?.qwen_address())}
}

impl OriginalVerifyWindow<'_>{
 /// Current actual R scratch extent. Extra rows authorize only literal MTP
 /// draft_first repetition; they are NOT completed verifier rows or sampled IDs.
 pub(crate) fn actual_mtp_residual_bank(&self,rows:usize)->Result<crate::ffi::BufferHandle>{self.validate_mtp_geometry()?;if rows==0||rows>self.physical.layout.geometry.max_t||rows>8{return Err(Error::InvalidQwenShape);}let s=self.physical.layout.span("R")?;let b=self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;if rows*40960>s.bytes{return Err(Error::InvalidSize);}handle(b)?.checked_subspan(b.len(),s.offset,rows*40960)}
}

/// Sealed-state of the two compiled verifier assets: the embedded PTX must match its pinned digest
/// (the same check `OriginalVerifyBank::new` performs). Probe only.
pub(crate) fn verify_assets_sealed() -> [(&'static str, bool); 2] {
 [("original_verify", sealed_asset(ASSET,ASSET_SHA).is_ok()),("original_verify_qsa", sealed_asset(QSA_ASSET,QSA_ASSET_SHA).is_ok())]
}
