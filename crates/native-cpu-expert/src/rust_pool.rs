//! Persistent Original epoch/claim/park protocol over closed Rust-owned jobs.
//! Unsafe sharing is restricted to admitted disjoint row cells. No raw owner escapes.
use std::{cell::UnsafeCell,sync::{Arc,Mutex,Condvar,atomic::{AtomicBool,AtomicU32,AtomicU64,Ordering}},thread,time::{Duration,Instant}};
use super::{PreparedJob,Error,Result,H,FF,MAX_ROWS,MAX_JOBS};
use super::rust_types::{ActQ,Q8K,SplitBuf,NativeFmt};
use super::rust_simd::{dispatch,silu};
#[repr(align(64))]struct Line<T>(T);
#[repr(C,align(64))]struct NativeAct{q:[Q8K;10],padding:[u8;1176]}
impl Default for NativeAct{fn default()->Self{Self{q:[Q8K::default();10],padding:[0;1176]}}}
#[repr(C,align(64))]struct Scratch{a1:ActQ,a2:ActQ,ff:[f32;FF]}
impl Default for Scratch{fn default()->Self{Self{a1:ActQ::default(),a2:ActQ::default(),ff:[0.0;FF]}}}
#[repr(C)]
#[derive(Clone,Copy)]struct Job{gate:*const u8,up:*const u8,down:*const u8,rows:i32,act:[*const ActQ;MAX_ROWS],output:[*mut f32;MAX_ROWS],nact:[*const u8;MAX_ROWS]}
impl Default for Job{fn default()->Self{Self{gate:std::ptr::null(),up:std::ptr::null(),down:std::ptr::null(),rows:0,act:[std::ptr::null();MAX_ROWS],output:[std::ptr::null_mut();MAX_ROWS],nact:[std::ptr::null();MAX_ROWS]}}}
#[repr(C,align(64))]struct SingleSplit{ff:[f32;FF],a2:ActQ}
impl Default for SingleSplit{fn default()->Self{Self{ff:[0.0;FF],a2:ActQ::default()}}}
const _: ()=assert!(std::mem::size_of::<Job>()==224);
const _: ()=assert!(std::mem::size_of::<Scratch>()==9728);
const _: ()=assert!(std::mem::size_of::<SingleSplit>()==6144);
struct Batch{jobs:[Job;MAX_JOBS],format:NativeFmt,count:usize,mode:u32,rows:usize,tasks:usize}
struct Shared {
 head:Line<AtomicU64>,done:Line<AtomicU32>,parked:Line<AtomicU32>,epoch:Line<AtomicU32>,stop:Line<AtomicBool>,sleepers:Line<AtomicU32>,
 sleep_mu:Mutex<()>,sleep_cv:Condvar,spin:Duration,n:usize,
 batch:UnsafeCell<Batch>,act:Vec<UnsafeCell<[ActQ;MAX_ROWS]>>,nact:Vec<UnsafeCell<[NativeAct;MAX_ROWS]>>,split:Vec<UnsafeCell<SplitBuf>>,
 // Borrowed groups quantize every token once (expert_source.cpp act_multi/nact_multi), not once per job row.
 tok_act:Vec<UnsafeCell<[ActQ;MAX_ROWS]>>,tok_nact:Vec<UnsafeCell<[NativeAct;MAX_ROWS]>>,
 // Keep the original per-worker scratch reservation even though native phases
 // require only split storage; it remains owned until all worker joins complete.
 _scratch:Vec<Scratch>,_single_split:Vec<SingleSplit>,
}
// SAFETY: epoch release publishes immutable batch/operands. Every successful
// epoch-tagged CAS claims a disjoint global row interval. No row is accessed by
// another claim. Host mutates batch/activation storage only after done AND parked.
// Both waits are required: a delayed sleeper carries its OLD epoch into claim.
// `batch.jobs` holds raw pointers into CALLER memory that dangle between calls; they are dereferenced only after a
// successful claim of the epoch that published them, and `done == tasks` then `parked == n` precede every return.
// A panicking host is caught by ffi::NativePool, which drops (stops + joins) this pool before the borrows end; a
// panicking worker never reaches `done`, so the host aborts after 60 s instead of returning to the caller.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}
/// `!any(|v| !v.is_finite())` as a branch-free exponent fold that vectorizes (`LELEKA_Q8K=legacy` keeps the element-wise scan).
fn all_finite(v:&[f32])->bool{if !super::rust_quant::q8k_fast(){return !v.iter().any(|x|!x.is_finite());}let mut bad=0u32;for c in v.chunks(256){let mut m=0u32;for x in c{m|=u32::from(x.to_bits()&0x7f80_0000==0x7f80_0000);}bad|=m;}bad==0}
fn allocated<T:Default>(n:usize)->Result<Vec<T>>{let mut v=Vec::new();v.try_reserve_exact(n).map_err(|_|Error::Allocation)?;v.resize_with(n,T::default);Ok(v)}
impl Shared {
 fn publish(&self){self.epoch.0.fetch_add(1,Ordering::SeqCst);if self.sleepers.0.load(Ordering::SeqCst)!=0{let _lock=self.sleep_mu.lock().unwrap_or_else(|p|p.into_inner());self.sleep_cv.notify_all();}}
 fn claim(&self,epoch:u32)->Option<usize>{let mut h=self.head.0.load(Ordering::Acquire);loop{if (h>>32)as u32!=epoch{return None;}let n=((h>>16)&0xffff)as usize;let i=(h&0xffff)as usize;if i>=n{return None;}match self.head.0.compare_exchange_weak(h,h+1,Ordering::AcqRel,Ordering::Acquire){Ok(_)=>return Some(i),Err(next)=>h=next}}}
 fn drain(&self,epoch:u32){while let Some(i)=self.claim(epoch){
  // SAFETY: admission covers whole immutable blobs and output rows. The claim
  // uniquely owns [g0,g1); batch remains alive through done+parked barriers.
  unsafe {self.execute(i);}self.done.0.fetch_add(1,Ordering::Release);
 }}
 /// # Safety
 /// The caller holds a successful epoch-tagged claim of task `i` (so `batch` is published and immutable, and every
 /// gate/up/down/activation/output pointer in `batch.jobs[..count]` is live until the done+parked barriers). Task `i` owns
 /// the row interval `[rows*i/tasks, rows*(i+1)/tasks)`; `rows == count*per` so `at/per < count` for every row.
 unsafe fn execute(&self,i:usize){unsafe {
  let b=&*self.batch.get();let per=match b.mode{5=>FF,6=>H,_=>2*FF+H};let mut at=b.rows*i/b.tasks;let end=b.rows*(i+1)/b.tasks;
  while at<end{let e=at/per;debug_assert!(e<b.count);let r0=at%per;let r1=per.min(r0+end-at);let j=b.jobs[e];let nr=j.rows as usize;let f=b.format;let gate=std::slice::from_raw_parts(j.gate,f.up_off);let up=std::slice::from_raw_parts(j.up,f.up_off);let down=std::slice::from_raw_parts(j.down,f.bytes-f.down_off);
   let slot=self.split[e].get();let mut g=[0.0f32;MAX_ROWS];let mut u=[0.0f32;MAX_ROWS];
   if b.mode==7 {
    // Prefault: read the first and the last byte of every encoded row (rows are contiguous, so every page).
    for r in r0..r1 {let row=if r<FF{&gate[r*f.gu_row..(r+1)*f.gu_row]}else if r<2*FF{&up[(r-FF)*f.gu_row..(r-FF+1)*f.gu_row]}else{&down[(r-2*FF)*f.down_row..(r-2*FF+1)*f.down_row]};
     std::ptr::read_volatile(row.as_ptr());std::ptr::read_volatile(row.as_ptr().add(row.len()-1));}
   } else if b.mode==5 {
    for r in r0..r1 {let gr=&gate[r*f.gu_row..(r+1)*f.gu_row];let ur=&up[r*f.gu_row..(r+1)*f.gu_row];
     if f.gu==42{let mut aa=[&*j.act[0];MAX_ROWS];for t in 0..nr{aa[t]=&*j.act[t];}if dispatch().avx512{super::rust_q2::dot512(gr,&aa[..nr],&mut g[..nr]);super::rust_q2::dot512(ur,&aa[..nr],&mut u[..nr]);}else{super::rust_q2::dot256(gr,&aa[..nr],&mut g[..nr]);super::rust_q2::dot256(ur,&aa[..nr],&mut u[..nr]);}}
     else {let mut yy=[(&*j.nact[0].cast::<NativeAct>()).q.as_slice();MAX_ROWS];for t in 0..nr{yy[t]=(&*j.nact[t].cast::<NativeAct>()).q.as_slice();}let d=dispatch();if (nr as i32)>=d.mt_min&&matches!(f.gu,16|17|18|21|22)&&d.iq512{super::rust_iq::dot_multi512(f.gu,gr,&yy[..nr],&mut g[..nr]);super::rust_iq::dot_multi512(f.gu,ur,&yy[..nr],&mut u[..nr]);}else if (nr as i32)>=d.mt_min&&(matches!(f.gu,16|17|18|21|22)||f.gu==23&&!d.avx512)&&d.iq256{super::rust_iq::dot_multi256(f.gu,gr,&yy[..nr],&mut g[..nr]);super::rust_iq::dot_multi256(f.gu,ur,&yy[..nr],&mut u[..nr]);}else{for t in 0..nr{g[t]=super::rust_iq::dot_single(f.gu,gr,yy[t]);u[t]=super::rust_iq::dot_single(f.gu,ur,yy[t]);}}}
     let dst=std::ptr::addr_of_mut!((*slot).ff).cast::<f32>();for t in 0..nr{dst.add(t*FF+r).write(silu(g[t],u[t]));}
    }
   } else {
    for r in r0..r1{let row=&down[r*f.down_row..(r+1)*f.down_row];
     if f.down==42{let base=std::ptr::addr_of!((*slot).a2).cast::<ActQ>();let mut aa=[&*base;MAX_ROWS];for t in 0..nr{aa[t]=&*base.add(t);}if dispatch().avx512{super::rust_q2::dot512(row,&aa[..nr],&mut g[..nr]);}else{super::rust_q2::dot256(row,&aa[..nr],&mut g[..nr]);}}
     else{let base=std::ptr::addr_of!((*slot).hq).cast::<super::rust_types::NativeHidden>();let empty:&[super::rust_types::Q8Zero]=&[];let mut yy=[empty;MAX_ROWS];for t in 0..nr{yy[t]=&(*base.add(t)).q;}let d=dispatch();let single=(nr as i32)<d.mt_min||!d.iq4nl;super::rust_iq::iq4nl(row,&yy[..nr],&mut g[..nr],single);}
     for t in 0..nr{j.output[t].add(r).write(g[t]);}
    }
   }at+=r1-r0;
  }
 }}
 fn worker(&self,core:i32){super::rust_platform::pin(core);let mut seen=0u32;self.parked.0.fetch_add(1,Ordering::AcqRel);loop {
  let parked_at=Instant::now();let mut spins=0u32;
  while self.epoch.0.load(Ordering::Acquire)==seen{if self.stop.0.load(Ordering::Relaxed){return;}std::hint::spin_loop();spins=spins.wrapping_add(1);if spins&1023!=0||parked_at.elapsed()<self.spin{continue;}
   let mut lock=self.sleep_mu.lock().unwrap_or_else(|p|p.into_inner());self.sleepers.0.fetch_add(1,Ordering::SeqCst);while self.epoch.0.load(Ordering::SeqCst)==seen&&!self.stop.0.load(Ordering::Relaxed){lock=self.sleep_cv.wait(lock).unwrap_or_else(|p|p.into_inner());}self.sleepers.0.fetch_sub(1,Ordering::Relaxed);
  }
  if self.stop.0.load(Ordering::Acquire){return;}seen=self.epoch.0.load(Ordering::Acquire);self.parked.0.fetch_sub(1,Ordering::AcqRel);self.drain(seen);self.parked.0.fetch_add(1,Ordering::AcqRel);
 }}
 fn wait_parked(&self){let mut spins=0u32;let mut t=Instant::now();while self.parked.0.load(Ordering::Acquire)!=self.n as u32 {std::hint::spin_loop();spins=spins.wrapping_add(1);if spins&1023!=0{continue;}if spins==1024{t=Instant::now();}else if t.elapsed()>Duration::from_secs(60){eprintln!("strata: the CPU expert pool stalled waiting for workers to park");std::process::abort();}}}
 fn wait_done(&self,n:usize){let mut spins=0u32;let mut seen=0u32;let mut t=Instant::now();loop{let d=self.done.0.load(Ordering::Acquire);if d>=n as u32{return;}std::hint::spin_loop();spins=spins.wrapping_add(1);if spins&1023!=0{continue;}if spins==1024||d!=seen{t=Instant::now();seen=d;}else if t.elapsed()>Duration::from_secs(60){eprintln!("strata: the CPU expert pool stalled waiting for jobs");std::process::abort();}}}
}
/// `LELEKA_POOL_TIMING=1`: wall time of the host's stages of `compute_borrowed`, summed over calls until taken (ms):
/// 0 pre (validation, token quantization, job table), 1-5 gate/up phase (park wait before, publish, host drain, wait done, park wait after),
/// 6 host requantization, 7-11 down phase (same five), 12 post (output check). Off: no clock is read.
pub const TIMING_STAGES:usize=13;
/// Tasks per participating thread in a phase (pool.cpp `phase_tasks`: 3). `LELEKA_POOL_TASKS_PER_THREAD` (1..=16) is an A/B knob: every row is
/// computed by the same code whatever task holds it, so the output does not depend on it.
fn tasks_per_thread()->usize{static V:std::sync::OnceLock<usize>=std::sync::OnceLock::new();*V.get_or_init(||std::env::var("LELEKA_POOL_TASKS_PER_THREAD").ok().and_then(|v|v.parse().ok()).filter(|v|(1..=16).contains(v)).unwrap_or(3))}
pub(super) struct NativePool{shared:Arc<Shared>,workers:Vec<thread::JoinHandle<()>>,timing:Option<[f64;TIMING_STAGES]>}
impl NativePool {
 pub fn new(workers:i32)->Result<Self>{if !(0..=15).contains(&workers){return Err(Error::Shape);}let stack=super::rust_platform::stack_size()?;if !super::rust_simd::avx2_ok()||super::rust_simd::avx512_ok()&&!super::rust_simd::dq_ok(){return Err(Error::Unsupported);}let cores=super::rust_platform::cores(true);if workers==0&&cores.len()>15{return Err(Error::Unsupported);}let n=if workers>0{workers as usize}else{cores.len().max(1)};
  let spin=std::env::var("STRATA_POOL_SPIN_US").map(|s|Duration::from_micros(super::rust_simd::atoi(&s).max(0)as u64)).unwrap_or(Duration::from_millis(20));
  let shared=Arc::new(Shared{head:Line(AtomicU64::new(0)),done:Line(AtomicU32::new(0)),parked:Line(AtomicU32::new(0)),epoch:Line(AtomicU32::new(0)),stop:Line(AtomicBool::new(false)),sleepers:Line(AtomicU32::new(0)),sleep_mu:Mutex::new(()),sleep_cv:Condvar::new(),spin,n,batch:UnsafeCell::new(Batch{jobs:[Job::default();MAX_JOBS],format:NativeFmt::new(18,42)?,count:0,mode:0,rows:0,tasks:1}),act:allocated(MAX_JOBS)?,nact:allocated(MAX_JOBS)?,split:allocated(MAX_JOBS)?,tok_act:allocated(1)?,tok_nact:allocated(1)?,_scratch:allocated(n+1)?,_single_split:allocated(16)?});
  let timing=std::env::var("LELEKA_POOL_TIMING").is_ok_and(|v|v=="1").then_some([0.0;TIMING_STAGES]);let mut out=Self{shared,workers:Vec::new(),timing};out.workers.try_reserve_exact(n).map_err(|_|Error::Allocation)?;for i in 0..n{let shared=Arc::clone(&out.shared);let core=cores.get(i).copied().unwrap_or(-1);out.workers.push(thread::Builder::new().name(format!("strata-expert-{i}")).stack_size(stack).spawn(move||shared.worker(core)).map_err(|_|Error::Allocation)?);}Ok(out)
 }
 pub fn workers(&self)->Result<usize>{Ok(self.workers.len())}
 fn phase(&mut self,mode:u32,rows:usize){self.phase_timed(mode,rows,0)}
 /// `at`: first of the five timing stages of this phase (ignored when timing is off).
 fn phase_timed(&mut self,mode:u32,rows:usize,at:usize){
  let on=self.timing.is_some();let mut t=[None;6];let mut lap=|i:usize|{if on{t[i]=Some(Instant::now());}};
  lap(0);self.shared.wait_parked();lap(1);let tasks=tasks_per_thread()*(self.shared.n+1);/* SAFETY: wait_parked() above proves every worker finished its previous drain and holds no claim, so the host is the only accessor of `batch` until the Release store of `head` below publishes it. */unsafe {let b=&mut*self.shared.batch.get();b.mode=mode;b.rows=rows;b.tasks=tasks;}self.shared.done.0.store(0,Ordering::Relaxed);let e=self.shared.epoch.0.load(Ordering::Relaxed).wrapping_add(1);self.shared.head.0.store(((e as u64)<<32)|((tasks as u64)<<16),Ordering::Release);self.shared.publish();lap(2);self.shared.drain(e);lap(3);self.shared.wait_done(tasks);lap(4);self.shared.wait_parked();lap(5);
  if let Some(acc)=self.timing.as_mut(){for i in 0..5{if let (Some(a),Some(b))=(t[i],t[i+1]){acc[at+i]+=b.duration_since(a).as_secs_f64()*1e3;}}}
 }
 /// The summed stage times since the last call (see `TIMING_STAGES`), zeroed; `None` when timing is off.
 pub fn take_timing(&mut self)->Option<[f64;TIMING_STAGES]>{self.timing.as_mut().map(|t|std::mem::replace(t,[0.0;TIMING_STAGES]))}
 pub fn compute_batch(&mut self,jobs:&mut [PreparedJob])->Result<()> {
  if !(1..=MAX_JOBS).contains(&jobs.len()){return Err(Error::Shape);}let gu=jobs[0].gu;let down=jobs[0].down;if jobs.iter().any(|j|j.gu!=gu||j.down!=down){return Err(Error::Shape);}let f=NativeFmt::new(gu.kind(),down.kind())?;
  // Validate the ENTIRE batch before touching quantized operands or publication.
  for j in jobs.iter(){if !(1..=MAX_ROWS).contains(&j.rows)||j.input.len()!=j.rows*H||j.output.len()!=j.rows*H||j.gate_bytes!=f.up_off||j.up_bytes!=f.up_off||j.down_bytes!=f.bytes-f.down_off{return Err(Error::Shape);}if j.input.iter().any(|x|!x.is_finite()){return Err(Error::NonFinite);}}
  self.shared.wait_parked();
  // SAFETY: all workers parked; jobs remain exclusively borrowed until both
  // phases finish and workers park again. NativePool::Drop joins before owners.
  unsafe {let b=&mut*self.shared.batch.get();b.format=f;b.count=jobs.len();for (e,j) in jobs.iter_mut().enumerate(){let p=j.blob.as_ptr();b.jobs[e]=Job{gate:p,up:p.add(f.up_off),down:p.add(f.down_off),rows:j.rows as i32,..Job::default()};for t in 0..j.rows{let x=&j.input[t*H..(t+1)*H];b.jobs[e].output[t]=j.output.as_mut_ptr().add(t*H);b.jobs[e].act[t]=(*self.shared.act[e].get()).as_ptr().add(t);b.jobs[e].nact[t]=(*self.shared.nact[e].get()).as_ptr().add(t).cast();let ptr=(*self.shared.act[e].get()).as_mut_ptr().add(t);if f.gu==42{if dispatch().avx512{super::rust_quant::q8_one_avx512(x,&mut*ptr);}else{super::rust_quant::q8_one_avx2(x,&mut*ptr);}}else{let ptr=(*self.shared.nact[e].get()).as_mut_ptr().add(t);super::rust_quant::q8_k(x,&mut(*ptr).q);}}}}
  self.run_published(f,jobs.len());
  if jobs.iter().any(|j|j.output.iter().any(|v|!v.is_finite())){Err(Error::NonFinite)}else{Ok(())}
 }
 /// Gate/up phase, the host requantization of every job's hidden rows, then the down phase, over the
 /// `count` jobs already described in the batch (workers parked).
 fn run_published(&mut self,f:NativeFmt,count:usize){
  self.phase_timed(5,count*FF,1);let t=self.timing.is_some().then(Instant::now);
  // SAFETY: all workers parked after phase 5; job rows were admitted before publication.
  unsafe {let b=&*self.shared.batch.get();for e in 0..count{let rows=b.jobs[e].rows as usize;let s=&mut*self.shared.split[e].get();for t in 0..rows{if f.down==42{if dispatch().avx512{super::rust_quant::q8_one_avx512(&s.ff[t],&mut s.a2[t]);}else{super::rust_quant::q8_one_avx2(&s.ff[t],&mut s.a2[t]);}}else{super::rust_quant::q8_zero(&s.ff[t],&mut s.hq[t].q);}}}}
  if let (Some(t),Some(acc))=(t,self.timing.as_mut()){acc[6]+=t.elapsed().as_secs_f64()*1e3;}
  self.phase_timed(6,count*H,7);
 }
 /// Fault the borrowed matrices in on every worker (and the caller) after `MADV_WILLNEED` on all of
 /// them: a file-mapped source's misses become many outstanding reads instead of one serial stream
 /// (expert_source.cpp `prefetch` on its fetch threads). Reads only; nothing is computed or written.
 pub fn prefetch_borrowed(&mut self,gu:i32,down:i32,experts:&[super::BorrowedExpert<'_>])->Result<()> {
  let f=NativeFmt::new(gu,down)?;
  if !(1..=MAX_JOBS).contains(&experts.len()){return Err(Error::Shape);}
  for x in experts{if x.gate.len()!=f.up_off||x.up.len()!=f.up_off||x.down.len()!=f.bytes-f.down_off{return Err(Error::Shape);}}
  for x in experts{for m in [x.gate,x.up,x.down]{super::rust_platform::will_need(m);}}
  self.shared.wait_parked();
  // SAFETY: all workers parked; the borrowed matrices outlive this call, which returns only after the
  // phase finished and the workers parked again. The phase only reads them.
  unsafe {let b=&mut*self.shared.batch.get();b.format=f;b.count=experts.len();for (e,x) in experts.iter().enumerate(){b.jobs[e]=Job{gate:x.gate.as_ptr(),up:x.up.as_ptr(),down:x.down.as_ptr(),..Job::default()};}}
  self.phase(7,experts.len()*(2*FF+H));
  Ok(())
 }
 /// One whole group straight from borrowed encoded matrices into the caller's output rows: a single
 /// two-phase dispatch, no copy of expert bytes or activations. Every borrow ends before this returns;
 /// the caller holds `group` and `out` exclusively for the call. `out` row `token * stride + slot` of
 /// each pair receives that expert's row; the pairs of all experts must name distinct rows.
 pub fn compute_borrowed(&mut self,gu:i32,down:i32,group:&super::BorrowedGroup<'_>,out:&mut [f32])->Result<()> {
  let t_pre=self.timing.is_some().then(Instant::now);let f=NativeFmt::new(gu,down)?;let experts=group.experts;let tokens=group.tokens;let stride=group.stride;
  if !(1..=MAX_JOBS).contains(&experts.len())||tokens.len()%H!=0||!(1..=MAX_ROWS).contains(&(tokens.len()/H))||stride==0||out.len()%H!=0{return Err(Error::Shape);}
  let ntok=tokens.len()/H;let out_rows=out.len()/H;if out_rows>super::MAX_OUT_ROWS{return Err(Error::Shape);}
  // Validate the ENTIRE group (extents, pair bounds, disjoint destinations, finite inputs) first.
  let mut written=[0u64;super::MAX_OUT_ROWS/64];let mut used=[false;MAX_ROWS];
  for x in experts{
   if x.gate.len()!=f.up_off||x.up.len()!=f.up_off||x.down.len()!=f.bytes-f.down_off||!(1..=MAX_ROWS).contains(&x.pairs.len()){return Err(Error::Shape);}
   for &(token,slot) in x.pairs{
    if token>=ntok||slot>=stride{return Err(Error::Shape);}
    let row=token.checked_mul(stride).and_then(|r|r.checked_add(slot)).ok_or(Error::Shape)?;
    if row>=out_rows||written[row/64]>>(row%64)&1!=0{return Err(Error::Shape);}
    written[row/64]|=1<<(row%64);used[token]=true;
   }
  }
  if !all_finite(tokens){return Err(Error::NonFinite);}
  self.shared.wait_parked();
  // SAFETY: all workers parked; the borrowed matrices, tokens and `out` outlive this call, which returns
  // only after both phases finished and the workers parked again. Destinations are pairwise disjoint rows.
  unsafe {
   let ta=&mut*self.shared.tok_act[0].get();let tn=&mut*self.shared.tok_nact[0].get();
   for t in (0..ntok).filter(|&t|used[t]){let x=&tokens[t*H..(t+1)*H];if f.gu==42{if dispatch().avx512{super::rust_quant::q8_one_avx512(x,&mut ta[t]);}else{super::rust_quant::q8_one_avx2(x,&mut ta[t]);}}else if super::rust_quant::q8k_fast(){super::rust_quant::q8_k_avx2(x,&mut tn[t].q);}else{super::rust_quant::q8_k(x,&mut tn[t].q);}}
   let b=&mut*self.shared.batch.get();b.format=f;b.count=experts.len();let base=out.as_mut_ptr();
   for (e,x) in experts.iter().enumerate(){
    b.jobs[e]=Job{gate:x.gate.as_ptr(),up:x.up.as_ptr(),down:x.down.as_ptr(),rows:x.pairs.len() as i32,..Job::default()};
    for (t,&(token,slot)) in x.pairs.iter().enumerate(){b.jobs[e].act[t]=ta.as_ptr().add(token);b.jobs[e].nact[t]=tn.as_ptr().add(token).cast();b.jobs[e].output[t]=base.add((token*stride+slot)*H);}
   }
  }
  if let (Some(t),Some(acc))=(t_pre,self.timing.as_mut()){acc[0]+=t.elapsed().as_secs_f64()*1e3;}
  self.run_published(f,experts.len());
  let t_post=self.timing.is_some().then(Instant::now);
  for x in experts{for &(token,slot) in x.pairs{let at=(token*stride+slot)*H;if out[at..at+H].iter().any(|v|!v.is_finite()){return Err(Error::NonFinite);}}}
  if let (Some(t),Some(acc))=(t_post,self.timing.as_mut()){acc[12]+=t.elapsed().as_secs_f64()*1e3;}
  Ok(())
 }
}
impl Drop for NativePool{fn drop(&mut self){self.shared.stop.0.store(true,Ordering::Release);self.shared.publish();for t in self.workers.drain(..){let _=t.join();}}}
