//! Moved out of the parent module by STRA-338: impl OriginalVerifyGdnJournal, impl OriginalVerifyResources, impl resources_Sealed_for, impl OriginalGraphResources_for_OriginalVerifyResources, impl OriginalVerifyGraphResources_for_OriginalVerifyResources, impl crate_OriginalNativeHeadGraphResources_for ....

#[allow(unused_imports)]
use super::*;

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
