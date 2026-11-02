//! Verifier::run/capture/commit host scheduling. Real graph resources contain
//! the full native layer producers; this controller never substitutes prompt
//! GEMM arithmetic or per-token forward calls for a verification window.
use super::*;
use crate::{OriginalGpuStream,OriginalGpuEvent,OriginalGpuGraph,OriginalCapturePolicy,OriginalStreamKind,OriginalEventKind,NativeHeadSampling,NativeHeadSelection};
use crate::OriginalNativeHeadGraphResources;
use std::time::{Duration,Instant};
use std::io::Write;
/// `STRATA_COMMIT_SYNC`, read once (it sat on the per-round commit path).
fn commit_sync_forced()->bool{static ON:std::sync::OnceLock<bool>=std::sync::OnceLock::new();*ON.get_or_init(||std::env::var_os("STRATA_COMMIT_SYNC").is_some())}
/// CPU source callback receives borrowed actual mapped layer rows. No tensor or
/// source certificate is minted; Root keeps descriptor/cache owners through it.
pub struct OriginalVerifyCpuRows<'a>{pub layer:usize,pub group:usize,pub first_row:usize,pub activation:&'a [f32],pub ids:&'a [i32],pub route_weights:&'a [f32]}
/// Borrowed real mapped destination; CPU writes it directly before M publication.
/// This cannot escape the actual group callback or publish flags independently.
/// `layer`, `group`, `groups` and `ring` name the doorbell this callback serves; the GPU plan of the group
/// (`publish_gpu_plan`, original_verify_gpu_plan.rs) is published through the same sink.
pub struct OriginalVerifyCpuSink<'a,'ctx>{pub(super) bank:&'a mut OriginalVerifyBank<'ctx>,pub(super) first:usize,pub(super) rows:usize,pub(super) layer:usize,pub(super) group:usize,pub(super) groups:usize,pub(super) ring:u32}
impl OriginalVerifyCpuSink<'_, '_>{pub fn with_output<R>(&mut self,produce:impl FnOnce(&mut [f32])->Result<R>)->Result<R>{let g=self.bank.geometry();let mut m=self.bank.physical.mapped[13].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?;m.as_mut().ok_or(Error::ContextPoisoned)?.with_cpu_output(self.first*g.k*g.n*4,self.rows*g.k*g.n,produce)}}
pub struct OriginalVerifyWindowResult{pub selection:NativeHeadSelection,pub generation:u64,pub first_position:usize,pub rows:usize}
pub struct OriginalVerifier<'ctx,R:OriginalVerifyGraphResources<'ctx>+OriginalNativeHeadGraphResources<'ctx>>{
 bank:Option<OriginalVerifyBank<'ctx>>,compute:Option<OriginalGpuStream<'ctx>>,copy:Option<OriginalGpuStream<'ctx>>,
 window:[Option<OriginalGpuGraph<'ctx,R>>;8],commit:Option<OriginalGpuGraph<'ctx,R>>,event:Option<OriginalGpuEvent<'ctx>>,
 split:bool,groups:[usize;8],commit_pending:bool,window_ready:bool,active:bool,failed:bool,windows:u64,commits:u64,resource_keys:Option<(usize,usize)>,completed_generation:Option<u64>,completed_ids:[i32;8],
 registration:Option<diag::Registration>,released:bool,profile:OriginalVerifyProfile,test_stall:u64,
}
impl<'ctx,R:OriginalVerifyGraphResources<'ctx>+OriginalNativeHeadGraphResources<'ctx>> OriginalVerifier<'ctx,R>{
 pub fn new(context:&'ctx Context<'ctx>,geometry:OriginalVerifyGeometry)->Result<Self>{
  let mut owner=Self{bank:None,compute:None,copy:None,window:std::array::from_fn(|_|None),commit:None,event:None,split:false,groups:[0;8],commit_pending:false,window_ready:false,active:false,failed:false,windows:0,commits:0,resource_keys:None,completed_generation:None,completed_ids:[0;8],registration:None,released:false,profile:OriginalVerifyProfile::default(),test_stall:0};
  let operation=(||{owner.bank=Some(context.original_verify_bank(geometry)?);
   // #267 test hook, off unless set: withhold the last layer's flag in the N-th window (1-based).
   owner.test_stall=std::env::var("STRATA_TEST_VERIFY_STALL").ok().and_then(|v|v.trim().parse::<u64>().ok()).unwrap_or(0);
   owner.registration=Some(diag::Registration::new(owner.bank.as_ref().ok_or(Error::ContextPoisoned)?.host_words()?));owner.copy=Some(context.original_gpu_stream(OriginalStreamKind::NonBlocking)?);owner.compute=Some(context.original_gpu_stream(OriginalStreamKind::NonBlocking)?);owner.event=Some(context.original_gpu_event(OriginalEventKind::Completion)?);Ok(())})();
  if let Err(primary)=operation{return combine(Err(primary),owner.close_inner())}Ok(owner)
 }
 pub fn bank(&self)->Result<&OriginalVerifyBank<'ctx>>{self.bank.as_ref().ok_or(Error::ContextPoisoned)}
 pub fn allocated_bytes(&self)->usize{self.bank.as_ref().map_or(0,OriginalVerifyBank::allocated_bytes)}
 fn record_keys(&mut self,r:&R)->Result<()>{r.verifier_journal().validate_bank(self.bank()?)?;r.verifier_qsa().validate_context(self.bank()?.physical.context)?;let keys=(r.verifier_journal().canonical_identity(),r.verifier_qsa().identity());if self.resource_keys.is_some_and(|old|old!=keys){return Err(Error::InvalidQwenShape)}self.resource_keys=Some(keys);Ok(())}
 /// `Verifier::set_pcie_mode` of the graphs about to be recorded (0 DMA, 2 copy kernel; 1, the mapped arena, is not
 /// ported): fixed by the first recorded window, so `publish_gpu_plan` stages the way every graph reads.
 pub(crate) fn set_pcie_mode(&mut self,mode:u8,roles:Option<[[usize;3];48]>)->Result<()>{if self.active||!matches!(mode,0|2)||(mode==2&&roles.is_none()){return Err(Error::InvalidQwenShape)}let recorded=self.window.iter().any(Option::is_some)||self.commit.is_some();let bank=self.bank.as_mut().ok_or(Error::ContextPoisoned)?;if recorded&&(bank.pcie_mode!=mode||bank.pcie_roles!=roles){return Err(Error::InvalidQwenShape)}bank.pcie_mode=mode;bank.pcie_roles=roles;Ok(())}
 pub fn set_split(&mut self,on:bool)->Result<()>{if self.window.iter().any(Option::is_some)||self.active{return Err(Error::InvalidQwenShape)}self.split=on;Ok(())}
 pub fn record_window(&mut self,t:usize,resources:R,record:impl FnOnce(&mut OriginalCapture<'_, 'ctx>,&mut R,usize)->Result<()>)->Result<()>{
  if self.failed||self.active||!(1..=self.bank()?.geometry().max_t).contains(&t)||self.window[t-1].is_some(){return Err(Error::InvalidQwenShape)}self.record_keys(&resources)?;
  if resources.native_head_rows()?.rows()!=t||resources.native_head_rows()?.completed_logits()?.len()!=t*self.bank()?.geometry().vocabulary*4{return Err(Error::InvalidQwenShape)}
  let groups=window_plan::window_groups(t,self.split);let stream=self.compute.as_mut().ok_or(Error::ContextPoisoned)?;
  let graph=stream.capture_owned(OriginalCapturePolicy::VerifierWindow,resources,|capture,r|{r.verifier_journal().capture_inputs(capture,t)?;record(capture,r,groups)})?;
  if crate::host_profile::enabled(){eprintln!("DBG graph window t={t} groups={groups} nodes={:?}",graph.nodes());}
  self.window[t-1]=Some(graph);self.groups[t-1]=groups;Ok(())
 }
 pub fn record_commit(&mut self,resources:R,mut record_extra:impl FnMut(&mut OriginalCapture<'_, 'ctx>,&mut R,usize)->Result<()>)->Result<()>{
  if self.failed||self.active||self.commit.is_some(){return Err(Error::InvalidQwenShape)}self.record_keys(&resources)?;
  // sm_120 only: the fused kernels have no sm_86 companion (ptx-sm86/MANIFEST.json), another card keeps the Original's commit graph
  let fused_commit=crate::original_verify::draft::fused_commit()&&resources.verifier_journal().window_device_attribute(crate::original_verify::gr::ATTR_COMPUTE_CAPABILITY_MAJOR)?==12;
  if fused_commit{resources.verifier_journal().load_draft_commit_asset()?;}
  let stream=self.compute.as_mut().ok_or(Error::ContextPoisoned)?;
  self.commit=Some(stream.capture_owned(OriginalCapturePolicy::VerifierCommit,resources,|capture,r|{
   r.verifier_journal().capture_commit_begin(capture)?;let mut gi=0;let mut qi=0;
   // draft-round: the layers are independent; one launch per kind (GDN, QSA) instead of 182 nodes. A QSA with retained angle tables keeps its per-layer commit.
   if fused_commit{
    r.verifier_journal().capture_commit_gdn_fused(capture)?;
    if r.verifier_qsa().capture_commit_fused(r.verifier_journal(),capture)?{
     for layer in (3..48).step_by(4){record_extra(capture,r,layer)?;}
     if r.verifier_journal().ple.is_some(){r.verifier_journal().capture_ple_commit(capture)?;}return Ok(())
    }
    for layer in 0..48{if layer%4==3{r.verifier_qsa().capture_commit_layer(r.verifier_journal(),capture,qi)?;record_extra(capture,r,layer)?;qi+=1}}
    if r.verifier_journal().ple.is_some(){r.verifier_journal().capture_ple_commit(capture)?;}return Ok(())
   }
   for layer in 0..48{if layer%4==3{r.verifier_qsa().capture_commit_layer(r.verifier_journal(),capture,qi)?;record_extra(capture,r,layer)?;qi+=1}else{r.verifier_journal().capture_commit_layer(capture,gi)?;gi+=1}}
   if r.verifier_journal().ple.is_some(){r.verifier_journal().capture_ple_commit(capture)?;}Ok(())
  })?);if crate::host_profile::enabled(){eprintln!("DBG graph commit nodes={:?}",self.commit.as_ref().and_then(|g|g.nodes()));}Ok(())
 }
 /// Cached real all-T graph; CPU/GPU split and mapped flag rings match Original.
 /// Callback must finish actual expert/source work before returning. An error
 /// releases every wait and drains both streams before preserving that primary.
 pub fn run(&mut self,tokens:&[i32],position:usize,ple:Option<&[f32]>,sampling:NativeHeadSampling<'_,'ctx>,mut pool:impl FnMut(OriginalVerifyCpuRows<'_>,&mut OriginalVerifyCpuSink<'_,'ctx>,&mut OriginalGpuStream<'ctx>)->Result<()>)->Result<OriginalVerifyWindowResult>{
  // #267: a released verifier (a window the GPU never finished) refuses every later window.
  if self.released||self.registration.as_ref().is_some_and(diag::Registration::is_released){return Err(Error::InvalidDriverValue("Verifier released: an earlier window never finished on the GPU (#267)"))}
  if self.failed||self.active||self.window_ready||self.commit.is_none(){return Err(Error::InvalidQwenShape)}if sampling.position!=position as u64{return Err(Error::InvalidQwenShape)}let t=tokens.len();if !(1..=self.bank()?.geometry().max_t).contains(&t)||self.window[t-1].is_none(){return Err(Error::InvalidQwenShape)}
  let wants_ple=self.window[t-1].as_ref().ok_or(Error::InvalidQwenShape)?.verifier_uses_ple()?;
  if wants_ple!=ple.is_some(){return Err(Error::InvalidQwenShape)}
  // The preceding asynchronous commit has the same compute stream. Its actual
  // mapped records are overwritten only after that completed receipt/window.
  let span_wait=crate::host_profile::span("drv.run_wait_commit");
  self.wait_commit()?;
  drop(span_wait);
  let span_stage=crate::host_profile::span("drv.stage");
  let generation=self.bank.as_mut().ok_or(Error::ContextPoisoned)?.stage(tokens,position)?;
  if let Some(ple)=ple{self.bank.as_mut().ok_or(Error::ContextPoisoned)?.stage_ple(ple)?}
  drop(span_stage);
  let span_begin=crate::host_profile::span("drv.begin_window");
  self.window[t-1].as_ref().ok_or(Error::ContextPoisoned)?.verifier_begin_window(self.bank()?)?;
  drop(span_begin);
  self.active=true;if let Some(r)=&self.registration{r.begin_window(t,position as u64)}
  let operation=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||->Result<NativeHeadSelection>{
   let span_launch=crate::host_profile::span("drv.launch");
   self.window[t-1].as_mut().ok_or(Error::ContextPoisoned)?.enqueue(self.compute.as_ref().ok_or(Error::ContextPoisoned)?)?;
   let _=self.compute.as_ref().ok_or(Error::ContextPoisoned)?.query()?;
   drop(span_launch);
   let groups=self.groups[t-1];for k in 0..window_plan::window_rings(groups){
    let layer=k/groups;let group=k%groups;let want=window_plan::ring(layer,groups,group);let start=Instant::now();let mut last_flush=start;let mut spins=0u32;
    if let Some(r)=&self.registration{r.layer_step(want)}
    let span_bell=crate::host_profile::span("drv.doorbell_wait");
    loop{if self.bank()?.doorbell_sequence()?>=want{break}std::hint::spin_loop();spins=spins.wrapping_add(1);if spins&1023!=0{continue}let now=Instant::now();if self.registration.as_ref().is_some_and(diag::Registration::is_released){return Err(Error::InvalidDriverValue("Verifier window released while waiting for a layer (#267)"))}if now.duration_since(last_flush)>Duration::from_micros(2000){last_flush=now;let q=self.compute.as_ref().ok_or(Error::ContextPoisoned)?.query()?;if q&&self.bank()?.doorbell_sequence()?<want{return Err(Error::InvalidDriverValue("Verifier layer never rang"))}}if now.duration_since(start)>Duration::from_secs(20){return Err(Error::InvalidDriverValue("Verifier layer doorbell timeout"))}}
    drop(span_bell);
    let (begin,end)=window_plan::group_rows(t,groups,group);let rows=end-begin;let g=self.bank()?.geometry();let physical=self.bank()?.physical.clone();
    let x=physical.mapped[6].try_borrow().map_err(|_|Error::InvalidQwenShape)?;
    let ids=physical.mapped[7].try_borrow().map_err(|_|Error::InvalidQwenShape)?;
    let w=physical.mapped[8].try_borrow().map_err(|_|Error::InvalidQwenShape)?;
    MappedAllocation::with_cpu_rows(x.as_ref().ok_or(Error::ContextPoisoned)?,ids.as_ref().ok_or(Error::ContextPoisoned)?,w.as_ref().ok_or(Error::ContextPoisoned)?,begin,rows,g.n,g.k,|activation,ids,route_weights|pool(OriginalVerifyCpuRows{layer,group,first_row:begin,activation,ids,route_weights},&mut OriginalVerifyCpuSink{bank:self.bank.as_mut().ok_or(Error::ContextPoisoned)?,first:begin,rows,layer,group,groups,ring:want},self.copy.as_mut().ok_or(Error::ContextPoisoned)?))?;
    drop((x,ids,w));
    // A pool with no GPU plan publishes the literal empty plan; actual DMA
    // producers publish A and raise B only from completed host callbacks.
    let span_flag=crate::host_profile::span("drv.group_publish");
    let flag=self.bank()?.physical.mapped[11].try_borrow().map_err(|_|Error::InvalidQwenShape)?.as_ref().ok_or(Error::ContextPoisoned)?.read_u32(0)?;
    if flag!=want{self.bank.as_mut().ok_or(Error::ContextPoisoned)?.publish_empty_plan(group,want)?}
    let stalled=self.test_stall>0&&self.windows+1==self.test_stall&&k+1==window_plan::window_rings(groups);
    if !stalled{self.bank.as_mut().ok_or(Error::ContextPoisoned)?.physical.mapped[10].try_borrow_mut().map_err(|_|Error::InvalidQwenShape)?.as_mut().ok_or(Error::ContextPoisoned)?.publish_u32(0,want)?;}
    drop(span_flag);
   }
   // Original order: compute fence, then copy-stream fence (no late flag B),
   // then request sampling with Philox counter tied to actual position.
   let span_sync=crate::host_profile::span("drv.sync_compute");
   let receipt=self.compute.as_ref().ok_or(Error::ContextPoisoned)?.synchronize_with_receipt()?;
   drop(span_sync);
   let span_copy=crate::host_profile::span("drv.sync_copy");
   self.copy.as_ref().ok_or(Error::ContextPoisoned)?.synchronize()?;
   drop(span_copy);
   // Every PCIe copy of the window has landed: the registered sources it read may go.
   self.bank.as_mut().ok_or(Error::ContextPoisoned)?.release_pcie_sources();
   // The window's GPU stage stamps (single-group windows only, as in Original).
   if groups==1&&self.bank()?.profile_enabled(){let stamps=self.bank()?.read_profile()?;self.profile.add_window(&stamps,48,|l|l%4==3);}
   let _span_head=crate::host_profile::span("drv.head");
   self.window[t-1].as_mut().ok_or(Error::ContextPoisoned)?.verifier_head_after_drain(self.compute.as_mut().ok_or(Error::ContextPoisoned)?,&receipt,sampling)
  }));
  if let Some(r)=&self.registration{r.end_window()}
  match operation{Ok(Ok(selection))=>{if selection.ids().len()!=t||selection.position()!=position as u64||selection.vocabulary()!=self.bank()?.geometry().vocabulary{self.failed=true;return combine(Err(Error::InvalidQwenShape),self.abort_gpu_waits())}self.completed_ids[..t].copy_from_slice(selection.ids());self.active=false;self.window_ready=true;self.completed_generation=Some(generation);self.windows=self.windows.checked_add(1).ok_or(Error::InvalidSize)?;Ok(OriginalVerifyWindowResult{selection,generation,first_position:position,rows:t})},Ok(Err(primary))=>{self.failed=true;let cleanup=self.abort_gpu_waits();combine(Err(primary),cleanup)},Err(panic)=>{self.failed=true;let _=self.abort_gpu_waits();std::panic::resume_unwind(panic)}}
 }
 /// n_keep is meaningful only after the actual preceding window completes.
 /// Root prepares all genuine accepted-prefix publication permits AFTER this
 /// commit completion; this controller does not forge session capabilities.
 pub fn commit(&mut self,n_keep:usize,async_commit:bool)->Result<()>{
  if self.failed||self.active||!self.window_ready{return Err(Error::InvalidQwenShape)}let span_commit=crate::host_profile::span("drv.commit_enqueue");self.bank.as_mut().ok_or(Error::ContextPoisoned)?.stage_commit(n_keep)?;
  let operation=(||{self.commit.as_mut().ok_or(Error::ContextPoisoned)?.enqueue(self.compute.as_ref().ok_or(Error::ContextPoisoned)?)?;self.window_ready=false;
   let forced=commit_sync_forced();
   if async_commit&&!forced{self.event.as_mut().ok_or(Error::ContextPoisoned)?.record(self.compute.as_ref().ok_or(Error::ContextPoisoned)?)?;self.commit_pending=true;Ok(())}
   else{let receipt=self.compute.as_ref().ok_or(Error::ContextPoisoned)?.synchronize_with_receipt()?;self.commit.as_mut().ok_or(Error::ContextPoisoned)?.resources_after_stream_drain(&receipt)?;self.commit.as_ref().ok_or(Error::ContextPoisoned)?.verifier_complete_commit(self.bank()?)?;self.commits=self.commits.checked_add(1).ok_or(Error::InvalidSize)?;Ok(())}
  })();drop(span_commit);if let Err(primary)=operation{self.failed=true;return combine(Err(primary),self.abort_gpu_waits())}Ok(())
 }
 /// The pending asynchronous commit's completion event (generate.cpp: what the next work on the commit's stream
 /// follows), for another stream to wait on the device. `None` when no commit is outstanding.
 pub fn pending_commit_event(&mut self)->Option<&mut OriginalGpuEvent<'ctx>>{if !self.commit_pending||self.failed{return None}self.event.as_mut()}
 pub fn wait_commit(&mut self)->Result<()>{if !self.commit_pending{return Ok(())}let _span_wait=crate::host_profile::span("drv.commit_event_wait");let operation=(||{self.event.as_ref().ok_or(Error::ContextPoisoned)?.synchronize()?;self.commit.as_mut().ok_or(Error::ContextPoisoned)?.resources_after_event(self.event.as_ref().ok_or(Error::ContextPoisoned)?)?;self.commit.as_ref().ok_or(Error::ContextPoisoned)?.verifier_complete_commit(self.bank()?)?;self.commits=self.commits.checked_add(1).ok_or(Error::InvalidSize)?;Ok(())})();self.commit_pending=false;if let Err(primary)=operation{self.failed=true;return combine(Err(primary),self.abort_gpu_waits())}Ok(())}
 /// Take back a completed window that no commit was enqueued for, so that `run` can stage the same rows again (the serve loop's
 /// NaN guard: the window read as non-finite, both checkpoints were restored, the round starts over). The GDN canonical state is not
 /// written before a commit (the commit graph recomputes it from the journal); the QSA journal writes back the index state and the PLE
 /// history (the window advances it row by row) as they were when the window began (`discard_window` there, which needs
 /// `OriginalVerifyQsaJournal::set_window_snapshots(true)`). No window outstanding is
 /// not an error unless the verifier already failed or was released (then there is nothing to run the rows on). After an error
 /// here the verifier is failed.
 pub fn discard_window(&mut self)->Result<()>{
  if !self.window_ready{return if self.failed||self.released||self.active||self.commit_pending{Err(Error::InvalidQwenShape)}else{Ok(())}}
  if self.failed||self.released||self.active||self.commit_pending{return Err(Error::InvalidQwenShape)}
  let operation={
   let bank=self.bank.as_ref().ok_or(Error::ContextPoisoned)?;
   let resources=self.commit.as_mut().ok_or(Error::ContextPoisoned)?.resources_after_wait()?;
   resources.verifier_qsa().discard_window(bank,resources.verifier_journal().ple_buffer())
  };
  match operation{Ok(())=>{self.window_ready=false;self.completed_generation=None;Ok(())},Err(primary)=>{self.failed=true;combine(Err(primary),self.abort_gpu_waits())}}
 }
 /// Original final_R row, minted only after a genuine completed window.
 pub fn final_row(&self,row:usize)->Result<OriginalVerifyRow<'ctx>>{self.require_completed_window()?;self.bank()?.completed_row(row)}
 fn require_completed_window(&self)->Result<()>{if self.failed||self.active||self.completed_generation!=Some(self.bank()?.generation){return Err(Error::InvalidQwenShape)}self.bank()?.staged_window()?;Ok(())}
 /// Same actual device R/tok retained by the completed verifier graph; no
 /// caller-generated boolean or captured-only graph can mint this handoff.
 pub fn completed_window(&self)->Result<OriginalVerifyWindow<'ctx>>{self.require_completed_window()?;let b=self.bank()?;Ok(OriginalVerifyWindow{physical:b.physical.clone(),generation:b.generation,rows:b.last_t,position:b.last_position,sampled_ids:self.completed_ids})}
 pub fn accepted_tokens(&mut self)->Result<&[i32]>{if self.active||self.failed||self.window_ready{return Err(Error::InvalidQwenShape)}self.wait_commit()?;if self.commits==0{return Err(Error::InvalidQwenShape)}let b=self.bank()?;Ok(&b.last_tokens[..b.staged_keep()?])}
 pub fn with_committed_gdn<T>(&mut self,layer:usize,consume:impl FnOnce(&[f32],&[f32])->Result<T>)->Result<T>{
  if self.active||self.failed||self.window_ready{return Err(Error::InvalidQwenShape)}self.wait_commit()?;if self.commits==0{return Err(Error::InvalidQwenShape)}
  let commit=self.commit.as_mut().ok_or(Error::InvalidQwenShape)?;
  let resources=commit.resources_after_wait()?;resources.verifier_journal().canonical.with_layer(layer,consume)
 }
 pub fn with_committed_qsa<R0>(&mut self,layer:usize,consume:impl FnOnce(&mut crate::OriginalQsaResidentIndex<'ctx>)->Result<R0>)->Result<R0>{if self.active||self.failed||self.window_ready{return Err(Error::InvalidQwenShape)}self.wait_commit()?;if self.commits==0{return Err(Error::InvalidQwenShape)}let commit=self.commit.as_mut().ok_or(Error::InvalidQwenShape)?;let resources=commit.resources_after_wait()?;resources.verifier_qsa().with_committed_index(layer,consume)}
 /// The twelve committed QSA index checkpoints of `with_committed_qsa(l, |i| i.checkpoint(ws))`, taken in one batch
 /// after the commit event (no context-wide synchronize per layer).
 pub fn checkpoint_committed_qsa_all(&mut self,ws:&mut crate::NativeBatchWorkspace<'ctx>)->Result<[crate::OriginalQsaIndexCheckpoint<'ctx>;12]>{if self.active||self.failed||self.window_ready{return Err(Error::InvalidQwenShape)}self.wait_commit()?;if self.commits==0{return Err(Error::InvalidQwenShape)}let commit=self.commit.as_mut().ok_or(Error::InvalidQwenShape)?;let resources=commit.resources_after_wait()?;resources.verifier_qsa().checkpoint_committed_all(ws)}
 /// The watchdog's view of this verifier's window (issue #31 `Verifier::diag`). `None` once closed.
 pub fn diag(&self)->Option<OriginalVerifyDiag>{self.registration.as_ref().map(diag::Registration::snapshot)}
 pub fn write_diag(&self,f:&mut dyn Write)->std::io::Result<()>{match self.diag(){Some(d)=>d.write_to(f),None=>Ok(())}}
 /// True once a release ran: every later window is refused.
 pub fn is_released(&self)->bool{self.released||self.registration.as_ref().is_some_and(diag::Registration::is_released)}
 /// #267 `release_gpu_waits(timeout_ms)` on the owner thread: raise every flag the window's spin
 /// kernels wait on past any ring so a window the GPU cannot finish drains, then wait up to
 /// `timeout` for both streams. `Ok(true)` when they finished. This verifier then refuses every
 /// later window (the window ran on whatever the flags guarded). A watchdog THREAD uses
 /// `original_verify_release_live`, which needs no driver call.
 pub fn release_gpu_waits(&mut self,timeout:Duration)->Result<bool>{
  self.released=true;if let Some(r)=&self.registration{r.mark_released()}
  let mut result=self.bank.as_mut().map_or(Ok(()),OriginalVerifyBank::release_gpu_waits);let start=Instant::now();let mut drained=true;
  for stream in [self.compute.as_ref(),self.copy.as_ref()].into_iter().flatten(){loop{match stream.query(){Ok(true)=>break,Ok(false)=>{if start.elapsed()>timeout{drained=false;break}std::thread::sleep(Duration::from_millis(1))},Err(error)=>{result=combine(result,Err(error));drained=false;break}}}}
  result.map(|()|drained)
 }
 /// `STRATA_VERIFY_PROFILE=1` GPU stage times of the windows since the last call, as one line;
 /// empty when the profile is off or nothing was measured.
 pub fn profile_report(&mut self)->String{self.profile.report()}
 /// The completed window whose head logits may be read: a genuine `run` of the CURRENT staged
 /// generation. A graph that was only captured (or one superseded by a newer stage) never qualifies.
 fn with_completed_logits<T>(&self,read:impl FnOnce(&DeviceBuffer<'ctx>,usize,usize,usize)->Result<T>)->Result<T>{
  self.require_completed_window()?;let bank=self.bank()?;let t=bank.last_t;let vocabulary=bank.geometry().vocabulary;
  let logits=self.window.get(t.wrapping_sub(1)).and_then(Option::as_ref).ok_or(Error::InvalidQwenShape)?.verifier_completed_logits()?;
  if logits.len()!=t.checked_mul(vocabulary).and_then(|n|n.checked_mul(4)).ok_or(Error::InvalidSize)?{return Err(Error::InvalidQwenShape)}
  read(logits,t,vocabulary,bank.last_position)
 }
 fn read_logit_rows(&self,logits:&DeviceBuffer<'ctx>,first_row:usize,rows:usize,vocabulary:usize)->Result<Vec<f32>>{
  let context=self.bank()?.physical.context;let bytes_len=rows.checked_mul(vocabulary).and_then(|n|n.checked_mul(4)).ok_or(Error::InvalidSize)?;
  let span=handle(logits)?.checked_subspan(logits.len(),first_row*vocabulary*4,bytes_len)?;
  let mut bytes=zero(bytes_len)?;let guard=context.enter()?;let copy=context.driver.api.copy_to(span,&mut bytes);let sync=context.driver.api.synchronize();let pop=guard.finish();
  if copy.as_ref().err().is_some_and(transport)||sync.is_err()||pop.is_err(){poison(context);std::mem::forget(bytes);return combine(combine(copy,sync),pop).map(|()|unreachable!())}
  combine(combine(copy,sync),pop)?;
  let mut values=Vec::new();values.try_reserve_exact(rows*vocabulary).map_err(|_|Error::HostAllocation)?;values.extend(bytes.as_chunks::<4>().0.iter().map(|b|f32::from_le_bytes(*b)));Ok(values)
 }
 /// `Verifier::copy_logits`: row `t` of the last completed window's head logits, `vocabulary` floats.
 pub fn copy_logits(&self,t:usize,host:&mut [f32])->Result<()>{
  self.with_completed_logits(|logits,rows,vocabulary,_|{if t>=rows||host.len()!=vocabulary{return Err(Error::InvalidQwenShape)}host.copy_from_slice(&self.read_logit_rows(logits,t,1,vocabulary)?);Ok(())})
 }
 /// `Verifier::window_logprobs` with `STRATA_LOGPOS_TOPK` from the environment: one line per row of
 /// the last completed window. `targets[t]` is the token at `first_position + t + 1`.
 pub fn window_logprobs(&self,targets:&[i32],extra_id:i32,out:&mut dyn Write)->Result<()>{self.window_logprobs_topk(targets,extra_id,logpos_topk_from_environment(),out)}
 pub fn window_logprobs_topk(&self,targets:&[i32],extra_id:i32,topk:usize,out:&mut dyn Write)->Result<()>{
  self.with_completed_logits(|logits,rows,vocabulary,first|{
   if targets.is_empty()||targets.len()>rows{return Err(Error::InvalidQwenShape)}
   let values=self.read_logit_rows(logits,0,targets.len(),vocabulary)?;
   write_window_logprobs(out,&values,vocabulary,targets,first as i64,extra_id,topk).map_err(|_|Error::InvalidDriverValue("window_logprobs output"))
  })
 }
 /// Bring-up diagnostic: the final residual R (`hc*n` f32 per row, all rows) of the last completed window and its first
 /// position. Read-only; same completion guard as the logits readers.
 pub fn window_residual_rows(&self)->Result<(usize,usize,Vec<f32>)>{
  self.require_completed_window()?;let bank=self.bank()?;let t=bank.last_t;let g=bank.geometry();let bytes_len=t.checked_mul(g.hc).and_then(|n|n.checked_mul(g.n)).and_then(|n|n.checked_mul(4)).ok_or(Error::InvalidSize)?;
  let s=bank.physical.layout.span("R")?;let b=bank.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;let span=handle(b)?.checked_subspan(b.len(),s.offset,bytes_len)?;
  let context=bank.physical.context;let mut bytes=zero(bytes_len)?;let guard=context.enter()?;let copy=context.driver.api.copy_to(span,&mut bytes);let sync=context.driver.api.synchronize();let pop=guard.finish();
  if copy.as_ref().err().is_some_and(transport)||sync.is_err()||pop.is_err(){poison(context);std::mem::forget(bytes);return combine(combine(copy,sync),pop).map(|()|unreachable!())}
  combine(combine(copy,sync),pop)?;
  let mut values=Vec::new();values.try_reserve_exact(bytes_len/4).map_err(|_|Error::HostAllocation)?;values.extend(bytes.as_chunks::<4>().0.iter().map(|b|f32::from_le_bytes(*b)));Ok((t,bank.last_position,values))
 }
 /// Bring-up diagnostic: the `dbg_ladder` frames (96 x rows x hc*n f32, frame = 2*layer + half) of the last completed window,
 /// `None` when the region was not laid out (LELEKA_TRACE_LADDER unset at bank creation).
 pub fn window_ladder_rows(&self)->Result<Option<Vec<f32>>>{
  self.require_completed_window()?;let bank=self.bank()?;let t=bank.last_t;let g=bank.geometry();let row=g.hc*g.n;
  let Ok(s)=bank.physical.layout.span("dbg_ladder") else{return Ok(None)};let b=bank.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
  let total=96*g.max_t*row*4;let span=handle(b)?.checked_subspan(b.len(),s.offset,total)?;
  let context=bank.physical.context;let mut bytes=zero(total)?;let guard=context.enter()?;let copy=context.driver.api.copy_to(span,&mut bytes);let sync=context.driver.api.synchronize();let pop=guard.finish();
  if copy.as_ref().err().is_some_and(transport)||sync.is_err()||pop.is_err(){poison(context);std::mem::forget(bytes);return combine(combine(copy,sync),pop).map(|()|unreachable!())}
  combine(combine(copy,sync),pop)?;
  let mut values=Vec::new();values.try_reserve_exact(96*t*row).map_err(|_|Error::HostAllocation)?;
  for frame in 0..96{let at=frame*g.max_t*row*4;values.extend(bytes[at..at+t*row*4].as_chunks::<4>().0.iter().map(|b|f32::from_le_bytes(*b)));}
  Ok(Some(values))
 }
 pub fn windows(&self)->u64{self.windows}
 fn abort_gpu_waits(&mut self)->Result<()>{
  self.released=true;if let Some(r)=&self.registration{r.mark_released()}
  let mut result=self.bank.as_mut().map_or(Ok(()),OriginalVerifyBank::release_gpu_waits);let start=Instant::now();
  // Original #267 bounded release: no blocking wait on a spin kernel forever.
  for s in [self.compute.as_ref(),self.copy.as_ref()].into_iter().flatten(){loop{match s.query(){Ok(true)=>break,Ok(false)=>{if start.elapsed()>Duration::from_millis(5000){if let Some(bank)=&self.bank{poison(bank.physical.context)}result=combine(result,Err(Error::InvalidDriverValue("Verifier release timeout")));break}std::thread::sleep(Duration::from_millis(1));},Err(error)=>{result=combine(result,Err(error));break}}}}
  if result.is_ok(){for graph in self.window.iter_mut().filter_map(Option::as_mut){result=combine(result,graph.verifier_abandon_after_drain());}if let Some(graph)=self.commit.as_mut(){result=combine(result,graph.verifier_abandon_after_drain());}}
  self.active=false;self.commit_pending=false;result
 }
 pub fn close(mut self)->Result<()>{self.close_inner()}
 fn close_inner(&mut self)->Result<()>{let mut result=if self.active||self.failed||self.window_ready{self.abort_gpu_waits()}else{self.wait_commit()};for graph in self.window.iter_mut().filter_map(Option::take).chain(self.commit.take()){result=combine(result,graph.close())}if let Some(e)=self.event.take(){result=combine(result,e.close())}if let Some(s)=self.compute.take(){result=combine(result,s.close())}if let Some(s)=self.copy.take(){result=combine(result,s.close())}self.registration=None;if let Some(b)=self.bank.take(){result=combine(result,b.close())}result}
}
impl<'ctx,R:OriginalVerifyGraphResources<'ctx>+OriginalNativeHeadGraphResources<'ctx>> Drop for OriginalVerifier<'ctx,R>{fn drop(&mut self){let _=self.close_inner();}}
