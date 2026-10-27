//! Source port of core/session.hpp and session.cpp session_bytes/init/release.
//! Carved spans are offsets in one retained ACTUAL whole arena, never device
//! allocations, initialized QSA products, current-row or session certificates.
//! Root must supply the actual QSA mapped-staging/table-builder/registry adapters.
#[path="original_session_rope.rs"] mod rope;
pub(crate) use rope::{OriginalRopeScaling, OriginalRopeScalingType, OriginalRopeTable, OriginalRopeUpload};
#[path="original_session_qsa_init.rs"] mod qsa_init;
#[allow(dead_code)]
#[path="original_conversation_state.rs"] mod conversation;
#[allow(unused_imports)]
pub use conversation::{OriginalGeometryFacts,OriginalHostKv,OriginalIdxKind,OriginalKvLayer,OriginalKvPool,OriginalQsaFacts,OriginalRegion,OriginalSessionBytes,OriginalSessionControl,OriginalSessionFacts};
#[allow(unused_imports)]
pub(crate) use conversation::OriginalConversationAccess;
use crate::{Context, DeviceBuffer, Error, Result, combine};
use std::rc::Rc;

const ALIGN: usize = 256;
const PLE_HIST: usize = 9;
const PLE_DIM: usize = 10240;
fn add(a:usize,b:usize)->Result<usize>{a.checked_add(b).ok_or(Error::InvalidSize)}
fn mul(a:usize,b:usize)->Result<usize>{a.checked_mul(b).ok_or(Error::InvalidSize)}
fn product(v:&[usize])->Result<usize>{v.iter().try_fold(1usize,|n,&v|mul(n,v))}
fn align(n:usize,a:usize)->Result<usize>{Ok(add(n,a-1)?/a*a)}
fn q8k(n:usize)->Result<usize>{mul(n/256,292)}
fn sum(v:&[usize])->Result<usize>{v.iter().try_fold(0usize,|n,&v|add(n,v))}
fn sum16(v:&[usize])->Result<usize>{v.iter().try_fold(0usize,|n,&v|add(n,align(v,16)?))}

/// ModelGeometry values, supplied from the authentic loaded model by Root.
/// This type sizes memory and carries no model-source authority.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) struct OriginalSessionGeometry {
 pub n_embd:usize,pub n_layers:usize,pub qsa_interval:usize,
 pub state_size:usize,pub value_heads:usize,pub conv_width:usize,
 pub conv_channels:usize,pub value_dim:usize,
 pub heads:usize,pub kv_heads:usize,pub head_dim:usize,
 pub index_heads:usize,pub index_dim:usize,pub hc:usize,pub hc_lr:usize,
 pub experts:usize,pub n_ff:usize,
}
impl OriginalSessionGeometry {
 pub(crate) fn original()->Self{Self{n_embd:2560,n_layers:48,qsa_interval:4,state_size:128,value_heads:48,conv_width:4,conv_channels:10240,value_dim:6144,heads:24,kv_heads:2,head_dim:256,index_heads:4,index_dim:128,hc:4,hc_lr:320,experts:512,n_ff:640}}
 fn validate(self)->Result<()>{
  if [self.n_embd,self.n_layers,self.qsa_interval,self.state_size,self.value_heads,self.conv_width,self.conv_channels,self.value_dim,self.heads,self.kv_heads,self.head_dim,self.index_heads,self.index_dim,self.hc,self.hc_lr,self.experts,self.n_ff].contains(&0)||self.conv_width<1{return Err(Error::InvalidQwenShape)}
  // The actual linked split-K scratch kernel has HD=256, CHUNK=64.
  if self.head_dim!=256{return Err(Error::UnsupportedQwenOperation)}
  Ok(())
 }
 fn recurrence_bytes(self)->Result<usize>{product(&[self.state_size,self.value_heads,self.state_size,4])}
 fn history_bytes(self)->Result<usize>{product(&[self.conv_channels,self.conv_width-1,4])}
 fn state_bytes(self)->Result<usize>{add(self.recurrence_bytes()?,self.history_bytes()?)}
 fn gdn_parts(self)->Result<[usize;16]>{Ok([q8k(self.n_embd)?,mul(self.n_embd/32,34)?,mul(self.n_embd,2)?,mul(self.conv_channels,4)?,mul(self.conv_channels,4)?,mul(self.conv_channels,4)?,mul(self.value_heads,4)?,mul(self.value_heads,4)?,mul(self.value_heads,4)?,product(&[self.value_heads,self.state_size,4])?,mul(self.value_dim,4)?,mul(self.value_dim,4)?,q8k(self.value_dim)?,mul(self.value_dim/32,34)?,self.recurrence_bytes()?,self.history_bytes()?])}
 fn gr_parts(self)->Result<[usize;5]>{let n=mul(self.hc,self.n_embd)?;Ok([mul(n,4)?,mul(n,2)?,mul(self.hc_lr,2)?,mul(n,4)?,mul(self.hc_lr,4)?])}
 fn shared_bytes(self)->Result<usize>{sum(&[mul(align(mul(self.n_ff,4)?,16)?,2)?,align(mul(self.n_ff/32,34)?,16)?,align(q8k(self.n_ff)?,16)?,32])}
 fn moe_parts(self,k:usize)->Result<[usize;9]>{Ok([mul(self.n_embd,2)?,mul(self.n_embd,2)?,mul(self.experts,4)?,mul(k,4)?,mul(k,4)?,mul(self.n_embd,4)?,self.shared_bytes()?,mul(self.n_embd/32,34)?,q8k(self.n_embd)?])}
 fn block_parts(self)->Result<[usize;8]>{Ok([product(&[self.hc,self.n_embd,4])?,mul(self.n_embd,4)?,mul(self.n_embd,4)?,mul(self.hc,4)?,mul(self.hc,4)?,mul(self.hc,4)?,q8k(self.n_embd)?,sum16(&self.gr_parts()?)?])}
 fn block_charge(self)->Result<usize>{let p=self.block_parts()?;add(align(add(sum(&p)?,32)?,16)?,256)}
 fn qsa_scratch_parts(self,cells:usize)->Result<[usize;18]>{
  let cap=2051usize;let q=mul(self.heads,self.head_dim)?;let kv=mul(self.kv_heads,self.head_dim)?;
  let attn=add(product(&[cap.div_ceil(64),self.heads,258])?,64)?;
  Ok([q8k(self.n_embd)?,mul(self.n_embd/32,34)?,mul(self.n_embd,2)?,mul(q,8)?,mul(q,4)?,mul(kv,4)?,mul(kv,4)?,mul(self.index_dim,4)?,product(&[self.index_heads,self.index_dim,4])?,mul(cells,4)?,mul(cap,4)?,mul(mul(cap,kv)?,2)?,mul(mul(cap,kv)?,2)?,mul(q,4)?,mul(q,2)?,mul(q,4)?,q8k(q)?,mul(attn,4)?])
 }
 fn qsa_scratch_charge(self,cells:usize)->Result<usize>{add(align(add(sum(&self.qsa_scratch_parts(cells)?)?,16)?,16)?,256)}
}

/// Snapshot of Original startup globals. Main/ring OFF env decisions must be
/// resolved once by the actual operator adapter, never inferred during replay.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) struct OriginalSessionKvPolicy {
 pub resident_cells:usize,pub main_off:bool,pub ring_off:bool,pub ring_cells:isize,pub without_key:bool,
 pub int8:bool,pub int8_rotate:bool,pub q4:bool,pub hybrid:bool,
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) struct OriginalSessionSpan{pub offset:usize,pub bytes:usize}
impl OriginalSessionSpan {
 pub(crate) fn end(self)->Result<usize>{add(self.offset,self.bytes)}
 fn at(self,relative:usize,bytes:usize)->Result<Self>{if add(relative,bytes)?>self.bytes{return Err(Error::InvalidSize)}Ok(Self{offset:add(self.offset,relative)?,bytes})}
}
#[derive(Clone,Debug)]
pub(crate) struct OriginalSessionQsaLayout {
 pub ordinal:usize,pub arena:OriginalSessionSpan,pub mode:u8,pub pages:usize,pub slots:usize,pub pooled_rows:usize,
 pub regions:Vec<(&'static str,OriginalSessionSpan)>,
 pub cos:OriginalSessionSpan,pub sin:OriginalSessionSpan,
 pub host_step_bytes:usize,pub host_position_bytes:usize,pub host_kv_bytes:usize,
 pub kv_int8:bool,pub kv_q4:bool,pub kv_hybrid:bool,pub kv_rotate:bool,
 owns_rope:bool,
}
impl OriginalSessionQsaLayout {
 pub(crate) fn span(&self,name:&str)->Result<OriginalSessionSpan>{self.regions.iter().find_map(|(n,s)|(*n==name).then_some(*s)).ok_or(Error::InvalidQwenShape)}
}
struct Cursor{base:usize,used:usize}
impl Cursor{
 fn take(&mut self,bytes:usize,a:usize)->Result<OriginalSessionSpan>{let s=OriginalSessionSpan{offset:add(self.base,self.used)?,bytes};self.used=align(add(self.used,bytes)?,a)?;Ok(s)}
}
fn parts<const N:usize>(arena:OriginalSessionSpan,bytes:[usize;N])->Result<[OriginalSessionSpan;N]>{
 let mut c=Cursor{base:arena.offset,used:0};let mut out=[OriginalSessionSpan{offset:0,bytes:0};N];
 for(i,n)in bytes.into_iter().enumerate(){out[i]=c.take(n,16)?;}
 if c.used>arena.bytes{return Err(Error::InvalidSize)}Ok(out)
}
struct QsaPrice{mode:u8,pages:usize,slots:usize,pooled_rows:usize,charge:usize}
fn qsa_price(g:OriginalSessionGeometry,cells:usize,p:OriginalSessionKvPolicy,rope:bool)->Result<QsaPrice>{
 // Literal layer.cpp498..519 kv_plan: negative ring_cells forces full
 // residence, positive chooses the drafter ring (mode2), zero chooses the
 // main clock-resident tier (mode1). OFF decisions are startup snapshots.
 let pages=cells.div_ceil(4);let mut slots=pages;let mut mode=0;
 let mut pooled_rows=add(cells/4,2)?;
 if p.resident_cells>0&&p.ring_cells>=0&&!(if p.ring_cells>0{p.ring_off}else{p.main_off}){
  if p.ring_cells>0{
   let ring=(p.ring_cells as usize).div_ceil(4);
   if ring<pages{slots=ring;mode=2;pooled_rows=2;}
  }else{
   let resident=p.resident_cells.max(20480).div_ceil(4);
   if resident<pages{slots=resident;mode=1;}
  }
 }
 let rows=product(&[slots,4,g.kv_heads])?;
 let q4=mul(g.head_dim/32,18)?;let q8cell=mul(g.kv_heads,add(mul(g.head_dim,2)?,mul(g.head_dim/64,4)?)?)?;
 // Preserve kv_pool_bytes decision priority, including without_key before
 // hybrid/Q4. Unsupported combinations remain an init dependency, not recast.
 let pool=if p.without_key{add(mul(mul(slots,4)?,q8cell)?/2,64)?}
  else if p.hybrid&&p.ring_cells<=0{add(sum(&[mul(rows,g.head_dim)?,product(&[rows,g.head_dim/64,2])?,mul(rows,q4)?])?,64)?}
  else if p.q4{add(product(&[slots,4,g.kv_heads,q4,2])?,64)?}
  else if p.int8||p.hybrid{add(product(&[slots,4,q8cell])?,64)?}
  else{product(&[slots,g.kv_heads,4,g.head_dim,4])?};
 let mut n=add(pool,64)?;n=add(n,mul(pages,4)?)?;
 if mode==1{n=add(n,add(add(mul(slots,20)?,64)?,96)?)?;}
 for b in [product(&[3,g.index_dim,4])?,mul(g.index_dim,4)?,product(&[pooled_rows,g.index_dim,4])?,16]{n=add(n,b)?;}
 if rope{n=add(n,product(&[cells,32,4,2])?)?;}
 n=sum(&[n,16,16,mul(g.heads,4)?])?;
 Ok(QsaPrice{mode,pages,slots,pooled_rows,charge:add(align(n,16)?,256)?})
}
fn qsa_carve(g:OriginalSessionGeometry,cells:usize,p:OriginalSessionKvPolicy,ordinal:usize,arena:OriginalSessionSpan,price:&QsaPrice,share:Option<(OriginalSessionSpan,OriginalSessionSpan)>)->Result<OriginalSessionQsaLayout>{
 let mut c=Cursor{base:arena.offset,used:0};let mut regions=Vec::new();regions.try_reserve_exact(28).map_err(|_|Error::HostAllocation)?;
 let mut take=|name,n|->Result<OriginalSessionSpan>{let s=c.take(n,16)?;regions.push((name,s));Ok(s)};
 let rows=product(&[price.slots,g.kv_heads,4])?;let codes=mul(rows,g.head_dim)?;let scales=product(&[rows,g.head_dim/64,2])?;let q4=product(&[rows,g.head_dim/32,18])?;
 let hybrid=p.hybrid&&p.ring_cells<=0;let int8=p.int8&&!p.q4&&!hybrid;let q4_mode=p.q4&&!hybrid;
 if hybrid{take("k_q",codes)?;take("k_scale",scales)?;take("v_q4",q4)?;}
 else if q4_mode{take("k_q4",q4)?;take("v_q4",q4)?;}
 else if int8{if !p.without_key{take("k_q",codes)?;}take("v_q",codes)?;if !p.without_key{take("k_scale",scales)?;}take("v_scale",scales)?;}
 else{take("k_pool",mul(codes,2)?)?;take("v_pool",mul(codes,2)?)?;}
 take("page_table",mul(price.pages,4)?)?;
 if price.mode==1{for n in ["slot_block","slot_stamp","slot_ref","miss_block","miss_slot"]{take(n,mul(price.slots,4)?)?;}take("ctl",64)?;}
 take("idx_tail",product(&[3,g.index_dim,4])?)?;take("idx_dead",mul(g.index_dim,4)?)?;take("idx_pooled",product(&[price.pooled_rows,g.index_dim,4])?)?;take("idx_block_pos",4)?;
 let(cos,sin)=if let Some(s)=share{s}else{(take("cos",product(&[cells,32,4])?)?,take("sin",product(&[cells,32,4])?)?)};
 take("step",16)?;take("attention_status",4)?;take("pos_dev",mul(g.heads,4)?)?;drop(take);
 if c.used>arena.bytes{return Err(Error::InvalidSize)}
 let host_kv_bytes=if price.mode==0{0}else{let block=if q4_mode{product(&[4,g.kv_heads,g.head_dim/32,18,2])?}else if int8{product(&[4,g.kv_heads,add(mul(g.head_dim,2)?,mul(g.head_dim/64,4)?)?])?}else{product(&[4,g.kv_heads,g.head_dim,4])?};add(mul(price.pages,block)?,1024)?};
 Ok(OriginalSessionQsaLayout{ordinal,arena,mode:price.mode,pages:price.pages,slots:price.slots,pooled_rows:price.pooled_rows,regions,cos,sin,host_step_bytes:20,host_position_bytes:mul(g.heads,4)?,host_kv_bytes,kv_int8:int8,kv_q4:q4_mode,kv_hybrid:hybrid,kv_rotate:q4_mode||(int8&&p.int8_rotate),owns_rope:false})
}

/// Pure session_bytes, independent of QSA host initialization and pointer carve.
/// Exact Original clamp/count/sum/align256+4096 sequence on valid geometries.
pub(crate) fn session_bytes(g:OriginalSessionGeometry,cells:usize,k:usize,lo:i64,hi:i64,p:OriginalSessionKvPolicy)->Result<usize>{
 g.validate()?;if cells==0||cells>i32::MAX as usize||k==0||k>64{return Err(Error::InvalidQwenShape)}
 let lo=usize::try_from(lo.max(0)).map_err(|_|Error::InvalidSize)?;
 let hi=if hi<0||hi as u64>g.n_layers as u64{g.n_layers}else{hi as usize};
 if lo>hi{return Err(Error::InvalidQwenShape)}
 let i=g.qsa_interval.max(1);let qr=hi/i-lo/i;let all_q=g.n_layers/g.qsa_interval;
 let qn=qr.max(usize::from(all_q>0));let gn=(hi-lo).saturating_sub(qr);
 let qbytes=if all_q==0{0}else{add(qsa_price(g,cells,p,true)?.charge,mul(qn-1,qsa_price(g,cells,p,false)?.charge)?)?};
 add(align(sum(&[sum16(&g.gdn_parts()?)?,mul(gn,g.state_bytes()?)?,qbytes,g.qsa_scratch_charge(cells)?,sum16(&g.moe_parts(k)?)?,g.block_charge()?,product(&[PLE_HIST,PLE_DIM,4])?])?,ALIGN)?,4096)
}

/// Two distinct Original counts: advertised session_bytes vs aligned init used.
/// Metadata describes actual byte layout; it does not certify initialized state.
pub(crate) struct OriginalSessionLayout {
 pub geometry:OriginalSessionGeometry,pub policy:OriginalSessionKvPolicy,pub max_cells:usize,pub k:usize,
 pub layer_lo:usize,pub layer_hi:usize,pub qsa_ord0:usize,pub qsa_alloc:usize,pub gdn_ord0:usize,pub gdn_alloc:usize,
 pub session_bytes:usize,pub init_used:usize,
 pub gdn:[OriginalSessionSpan;16],pub gdn_state:OriginalSessionSpan,
 pub qsa_state_arena:OriginalSessionSpan,pub qsa:Vec<Option<OriginalSessionQsaLayout>>,
 pub qsa_buffers:[OriginalSessionSpan;18],pub moe:[OriginalSessionSpan;9],pub block:[OriginalSessionSpan;8],pub gr:[OriginalSessionSpan;5],pub ple_hist:OriginalSessionSpan,
}
impl OriginalSessionLayout {
 pub(crate) fn new(g:OriginalSessionGeometry,cells:usize,k:usize,lo:i64,hi:i64,p:OriginalSessionKvPolicy)->Result<Self>{
  g.validate()?;if cells==0||cells>i32::MAX as usize||k==0||k>64{return Err(Error::InvalidQwenShape)}
  let layer_lo=usize::try_from(lo.max(0)).map_err(|_|Error::InvalidSize)?;
  let layer_hi=if hi<0||hi as u64>g.n_layers as u64{g.n_layers}else{hi as usize};
  if layer_lo>=layer_hi||layer_hi>g.n_layers{return Err(Error::InvalidQwenShape)}
  let i=g.qsa_interval.max(1);let all_q=g.n_layers/g.qsa_interval;let qsa_ord0=layer_lo/i;let qr=layer_hi/i-qsa_ord0;
  let qsa_alloc=qr.max(usize::from(all_q>0));let gdn_ord0=layer_lo-layer_lo/i;let gdn_alloc=(layer_hi-layer_lo).saturating_sub(qr);
  if add(qsa_ord0,qsa_alloc)?>all_q{return Err(Error::InvalidQwenShape)}
  let gp=g.gdn_parts()?;let gdn_bytes=sum16(&gp)?;let state=mul(gdn_alloc,g.state_bytes()?)?;
  let first=qsa_price(g,cells,p,true)?;let rest=qsa_price(g,cells,p,false)?;
  let qsa_bytes=if all_q>0{add(first.charge,mul(qsa_alloc-1,rest.charge)?)?}else{0};
  let qb=g.qsa_scratch_charge(cells)?;let mp=g.moe_parts(k)?;let mb=sum16(&mp)?;let bb=g.block_charge()?;let hist=product(&[PLE_HIST,PLE_DIM,4])?;
  let session_bytes=session_bytes(g,cells,k,lo,hi,p)?;
  let mut c=Cursor{base:0,used:0};let ga=c.take(gdn_bytes,ALIGN)?;let gdn_state=c.take(state,ALIGN)?;
  let qsa_state_arena=c.take(qsa_bytes,ALIGN)?;let qa=c.take(qb,ALIGN)?;
  let mut qsa:Vec<Option<OriginalSessionQsaLayout>>=Vec::new();qsa.try_reserve_exact(all_q).map_err(|_|Error::HostAllocation)?;qsa.resize_with(all_q,||None);
  for j in 0..qsa_alloc{
   let offset=if j==0{0}else{add(first.charge,mul(j-1,rest.charge)?)?};let price=if j==0{&first}else{&rest};
   let share=if j==0{None}else{let primary=qsa[qsa_ord0].as_ref().ok_or(Error::InvalidQwenShape)?;Some((primary.cos,primary.sin))};
   qsa[qsa_ord0+j]=Some(qsa_carve(g,cells,p,qsa_ord0+j,qsa_state_arena.at(offset,price.charge)?,price,share)?);
  }
  let ma=c.take(mb,ALIGN)?;let ba=c.take(bb,ALIGN)?;let ple_hist=c.take(hist,ALIGN)?;
  if c.used>session_bytes{return Err(Error::InvalidSize)}
  let block=parts(ba,g.block_parts()?)?;let gr=parts(block[7],g.gr_parts()?)?;
  Ok(Self{geometry:g,policy:p,max_cells:cells,k,layer_lo,layer_hi,qsa_ord0,qsa_alloc,gdn_ord0,gdn_alloc,session_bytes,init_used:c.used,gdn:parts(ga,gp)?,gdn_state,qsa_state_arena,qsa,qsa_buffers:parts(qa,g.qsa_scratch_parts(cells)?)?,moe:parts(ma,mp)?,block,gr,ple_hist})
 }
 pub(crate) fn gdn_point_at(&self,layer:usize)->Result<Option<(OriginalSessionSpan,OriginalSessionSpan)>>{
  if layer<self.layer_lo||layer>=self.layer_hi{return Err(Error::InvalidQwenShape)}let g=self.geometry;
  if layer%g.qsa_interval==g.qsa_interval-1{return Ok(None)}
  let ordinal=layer-layer/g.qsa_interval;let local=ordinal.checked_sub(self.gdn_ord0).ok_or(Error::InvalidQwenShape)?;
  if local>=self.gdn_alloc{return Err(Error::InvalidQwenShape)}let off=mul(local,g.state_bytes()?)?;
  Ok(Some((self.gdn_state.at(off,g.recurrence_bytes()?)?,self.gdn_state.at(add(off,g.recurrence_bytes()?)?,g.history_bytes()?)?)))
 }
 pub(crate) fn qsa_primary(&self)->Result<&OriginalSessionQsaLayout>{self.qsa.get(self.qsa_ord0).and_then(Option::as_ref).ok_or(Error::UnsupportedQwenOperation)}
}

/// Owns the arena and host pointer-array metadata. It deliberately has no
/// initialized()/ready() API: qsa_state_init dependencies are not supplied here.
pub(crate) struct OriginalSessionState<'ctx>{
 context:&'ctx Context<'ctx>,arena:Option<Rc<DeviceBuffer<'ctx>>>,layout:OriginalSessionLayout,
 pub ple_prev:[i32;2],pub ple_token:i32,released:bool,registry_uncertain:bool,
}
impl<'ctx> OriginalSessionState<'ctx>{
 pub(crate) fn session_init_carve(context:&'ctx Context<'ctx>,arena:Rc<DeviceBuffer<'ctx>>,layout:OriginalSessionLayout)->Result<Self>{
  if !std::ptr::eq(context,arena.context){return Err(Error::ContextMismatch)}
  if context.is_poisoned(){return Err(Error::ContextPoisoned)}
  if arena.len()<layout.session_bytes{return Err(Error::ShapeMismatch{expected:layout.session_bytes,actual:arena.len()})}
  arena.handle.ok_or(Error::ContextPoisoned)?.validate_projection_extent(arena.len(),256)?;
  // Original init returns 0 for streamed hybrid before host construction.
  if layout.qsa_alloc>0&&layout.policy.hybrid&&layout.qsa_primary()?.mode==1{return Err(Error::UnsupportedQwenOperation)}
  Ok(Self{context,arena:Some(arena),layout,ple_prev:[-1,-1],ple_token:-1,released:false,registry_uncertain:false})
 }
 pub(crate) fn validate_context(&self,c:&Context<'_>)->Result<()>{if !std::ptr::eq(c,self.context){return Err(Error::ContextMismatch)}if self.released||c.is_poisoned(){return Err(Error::ContextPoisoned)}if self.registry_uncertain{return Err(Error::UnsupportedQwenOperation)}self.arena.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned).map(|_|())}
 pub(crate) fn layout(&self)->&OriginalSessionLayout{&self.layout}
 pub(crate) fn with_carved_arena<T>(&self,c:&Context<'_>,f:impl FnOnce(&DeviceBuffer<'ctx>,&OriginalSessionLayout)->Result<T>)->Result<T>{self.validate_context(c)?;f(self.arena.as_ref().ok_or(Error::ContextPoisoned)?,&self.layout)}
 /// Root's exact table builder/upload/rope_table_set dependency must execute
 /// before returning Ok. This is a registry ownership hook, NOT finite proof.
 pub(crate) fn register_primary_rope(&mut self,register:impl FnOnce(&DeviceBuffer<'ctx>,OriginalSessionSpan,OriginalSessionSpan,usize)->Result<()>)->Result<()>{
  self.validate_context(self.context)?;let q=self.layout.qsa_primary()?;if q.owns_rope{return Err(Error::InvalidQwenShape)}let cos=q.cos;let sin=q.sin;
  self.registry_uncertain=true;
  register(self.arena.as_ref().ok_or(Error::ContextPoisoned)?,cos,sin,self.layout.max_cells)?;
  self.registry_uncertain=false;
  self.layout.qsa[self.layout.qsa_ord0].as_mut().ok_or(Error::InvalidQwenShape)?.owns_rope=true;Ok(())
 }
 /// Exact session_release global-array index order is j, NOT ord0+j.
 /// Root must resolve the Original nonzero-stage registry bug explicitly.
 /// No allocation is freed by this call; release registry BEFORE freeing arena.
 pub(crate) fn session_release(&mut self,mut release:impl FnMut(&DeviceBuffer<'ctx>,OriginalSessionSpan)->Result<()>)->Result<()>{
  self.validate_context(self.context)?;let arena=self.arena.as_ref().ok_or(Error::ContextPoisoned)?;let mut result=Ok(());
  for j in 0..self.layout.qsa_alloc{if let Some(q)=self.layout.qsa.get_mut(j).and_then(Option::as_mut){if q.owns_rope{let r=release(arena,q.cos);if r.is_ok(){q.owns_rope=false;}result=combine(result,r);}}}
  result
 }
 /// Frees only Rust pointer-array ownership; arena is caller/model-owned Rc.
 /// Registered tables must already have been released, including stage primary.
 pub(crate) fn close(mut self)->Result<()>{self.validate_context(self.context)?;if self.registry_uncertain||self.layout.qsa.iter().flatten().any(|q|q.owns_rope){return Err(Error::UnsupportedQwenOperation)}self.released=true;self.arena.take();Ok(())}
}
impl Drop for OriginalSessionState<'_>{fn drop(&mut self){
 // No fake unregister on Drop. If registry still names this arena (or Context
 // is uncertain), retain the actual allocation instead of dangling table refs.
 if self.registry_uncertain||self.context.is_poisoned()||self.layout.qsa.iter().flatten().any(|q|q.owns_rope){if let Some(a)=self.arena.take(){std::mem::forget(a)}}
}}
