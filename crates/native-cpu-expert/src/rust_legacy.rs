//! Original expert.cpp planar Q2, oracle, row-range and scalar benchmark entrypoints.
//! These are numerical owners only; they carry no model/source authority.
use std::{arch::x86_64::*, sync::{OnceLock, atomic::{AtomicBool,Ordering}}};
use super::{Error,Result,H,FF,MAX_ROWS};
use super::rust_types::ActQ;
use super::rust_simd::{silu,hsum_original};
pub const BLOB:usize=1_382_400;
const D_CODES:usize=2*FF*640;
const GU_SCALES:usize=D_CODES+H*160;
const D_SCALES:usize=GU_SCALES+2*FF*40*2;
static ORACLE:AtomicBool=AtomicBool::new(false);
pub fn set_oracle_q8_zero(enabled:bool){ORACLE.store(enabled,Ordering::Relaxed);}
pub fn oracle_q8_zero_enabled()->bool{ORACLE.load(Ordering::Relaxed)}
// Original h2f integer conversion, including half subnormals and signed zero.
pub(super) fn half(bytes:&[u8])->f32{
 let h=u16::from_le_bytes([bytes[0],bytes[1]]);let sign=(h as u32>>15)<<31;
 let mut e=(h as u32>>10)&31;let mut m=h as u32&1023;
 let bits=if e==0{if m==0{sign}else{e=113;while m&1024==0{m<<=1;e-=1;}sign|(e<<23)|((m&1023)<<13)}}else if e==31{sign|0x7f800000|(m<<13)}else{sign|((e+112)<<23)|(m<<13)};
 f32::from_bits(bits)
}
pub(super) fn legacy_supported()->bool{/* SAFETY: CPUID is architectural on x86_64; XGETBV is only executed after the OSXSAVE bit (ecx bit 27) was verified. */unsafe{
 if __cpuid(0).eax<7||__cpuid(1).ecx&(1<<27)==0{return false;}
 let c=__cpuid_count(7,0);_xgetbv(0)&0xe6==0xe6&&[16,17,30,31].iter().all(|b|c.ebx&(1<<b)!=0)&&c.ecx&(1<<11)!=0&&c.ecx&(1<<1)!=0
}}
pub struct PlanarActivation(pub(super) ActQ);
impl Default for PlanarActivation{fn default()->Self{Self(ActQ::default())}}
impl PlanarActivation{
 pub fn quantize(&mut self,x:&[f32])->Result<()>{
  if x.is_empty()||x.len()>H||x.len()%32!=0{return Err(Error::Shape);}
  if !super::rust_simd::avx2_ok(){return Err(Error::Unsupported);}
  if oracle_q8_zero_enabled(){
   let mut q=[super::rust_types::Q8Zero::default();80];/* SAFETY: avx2_ok() above (AVX2+FMA+F16C); x.len() <= H and % 32 == 0 so x.len()/32 <= 80 = q.len(). */unsafe{super::rust_quant::q8_zero(x,&mut q[..x.len()/32]);}
   self.0.nchunks=(x.len()/32)as i32;
   for (k,q) in q[..x.len()/32].iter().enumerate(){self.0.q[k*32..k*32+32].copy_from_slice(&q.qs);let d=half(&q.d.to_le_bytes());let s=q.qs.iter().map(|&v|v as i32).sum::<i32>();self.0.scale[k]=d;self.0.sum[k]=s;self.0.hx[k]=d*s as f32;}
  }else{
   if !legacy_supported(){return Err(Error::Unsupported);}
   /* SAFETY: legacy_supported() above proved AVX-512 F/DQ/BW/VL (+VNNI/VBMI, XCR0); x.len() <= H, % 32 == 0 (asserted by the leaf). */unsafe{super::rust_quant::q8_one_avx512(x,&mut self.0);}
  }Ok(())
 }
 pub fn quantize_native(&mut self,x:&[f32])->Result<()>{if x.is_empty()||x.len()>H||x.len()%32!=0{return Err(Error::Shape);}if !super::rust_simd::avx2_ok(){return Err(Error::Unsupported);}/* SAFETY: avx2_ok() above; the avx512 arm additionally checks dq_ok() before its leaf. */unsafe{if super::rust_simd::dispatch().avx512{if !super::rust_simd::dq_ok(){return Err(Error::Unsupported);}super::rust_quant::q8_one_avx512(x,&mut self.0);}else{super::rust_quant::q8_one_avx2(x,&mut self.0);}}Ok(())}

}
#[repr(C,align(64))]
pub struct PlanarScratch{a2:[PlanarActivation;MAX_ROWS],ff:[[f32;FF];MAX_ROWS],single:SingleScratch}
impl Default for PlanarScratch{fn default()->Self{Self{a2:std::array::from_fn(|_|PlanarActivation::default()),ff:[[0.0;FF];MAX_ROWS],single:SingleScratch::default()}}}
#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
unsafe fn unpack32(p:*const u8)->__m256i{unsafe{
 let q=_mm256_cvtepu16_epi64(_mm_loadl_epi64(p.cast()));
 _mm256_and_si256(_mm256_multishift_epi64_epi8(_mm256_set1_epi64x(0x0e0c0a0806040200),q),_mm256_set1_epi8(3))
}}
#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
unsafe fn dot32(p:*const u8,q:*const i8)->__m256i{unsafe{
 _mm256_dpbusd_epi32(_mm256_setzero_si256(),unpack32(p),_mm256_loadu_si256(q.cast()))
}}
// The correction `corr += d*(hx0+hx1)` is ONE fused multiply-add, as in the pinned C++ (expert.cpp row_dot line 242 and row_dot_multi line 294,
// GCC contracts it under -mfma); a separate mul+add rounds twice (STRA-329; the same rule as rust_q2.rs, STRA-324).
#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
unsafe fn row256(codes:&[u8],scales:&[u8],a:&[&ActQ],out:&mut[f32]){unsafe{
 let mut acc=[_mm256_setzero_ps();MAX_ROWS];let mut corr=[0.0f32;MAX_ROWS];
 assert!(scales.len()/2<=40&&codes.len()>=scales.len()/2*16&&a.len()<=MAX_ROWS);
 for b in 0..scales.len()/2{let d=half(&scales[b*2..]);let lo=unpack32(codes.as_ptr().add(b*16));let hi=unpack32(codes.as_ptr().add(b*16+8));
  for t in 0..a.len(){let x=a[t];let sl=_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(),lo,_mm256_loadu_si256(x.q.as_ptr().add(b*64).cast())));let sh=_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(),hi,_mm256_loadu_si256(x.q.as_ptr().add(b*64+32).cast())));
   acc[t]=_mm256_fmadd_ps(_mm256_set1_ps(d*x.scale[b*2]),sl,acc[t]);acc[t]=_mm256_fmadd_ps(_mm256_set1_ps(d*x.scale[b*2+1]),sh,acc[t]);corr[t]=d.mul_add(x.hx[b*2]+x.hx[b*2+1],corr[t]);
  }
 }for t in 0..a.len(){out[t]=hsum_original(acc[t])-corr[t];}
}}
#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
unsafe fn row512(codes:&[u8],scales:&[u8],a:&[&ActQ],out:&mut[f32]){unsafe{
 let mut acc=[_mm512_setzero_ps();MAX_ROWS];let mut corr=[_mm512_setzero_ps();MAX_ROWS];let nb=scales.len()/2;assert!(nb<=40&&codes.len()>=nb*16&&a.len()<=MAX_ROWS);
 let dup=_mm512_setr_epi32(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7);let base=_mm512_setr_epi32(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1);
 for b0 in (0..nb).step_by(8){let n=(nb-b0).min(8);let m8=if n==8{255}else{(1u16<<n)-1}as u8;let m16=if n==8{65535}else{(1u32<<(2*n))-1}as u16;
  let hs=_mm_maskz_loadu_epi16(m8,scales.as_ptr().add(b0*2).cast());let ds=_mm512_castps256_ps512(_mm256_cvtph_ps(hs));let dd=_mm512_maskz_mov_ps(m16,_mm512_permutexvar_ps(dup,ds));
  let mut p=[_mm512_setzero_ps();MAX_ROWS];for t in 0..a.len(){p[t]=_mm512_mul_ps(dd,_mm512_maskz_loadu_ps(m16,a[t].scale.as_ptr().add(b0*2)));corr[t]=_mm512_fmadd_ps(dd,_mm512_maskz_loadu_ps(m16,a[t].hx.as_ptr().add(b0*2)),corr[t]);}
  for i in 0..n{let b=b0+i;let q=_mm512_cvtepu16_epi64(_mm_loadu_si128(codes.as_ptr().add(b*16).cast()));let q=_mm512_and_si512(_mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x0e0c0a0806040200),q),_mm512_set1_epi8(3));
   for t in 0..a.len(){let dot=_mm512_dpbusd_epi32(_mm512_setzero_si512(),q,_mm512_loadu_si512(a[t].q.as_ptr().add(b*64).cast()));let s=_mm512_permutexvar_ps(_mm512_add_epi32(base,_mm512_set1_epi32((2*i)as i32)),p[t]);acc[t]=_mm512_fmadd_ps(s,_mm512_cvtepi32_ps(dot),acc[t]);}
  }
 }for t in 0..a.len(){out[t]=_mm512_reduce_add_ps(acc[t])-_mm512_reduce_add_ps(corr[t]);}
}}
#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma,f16c")]
unsafe fn row_oracle(codes:&[u8],scales:&[u8],a:&ActQ)->f32{unsafe{
 assert!(scales.len()/2<=40&&codes.len()>=scales.len()/2*16);let mut result=0.0;for b in 0..scales.len()/2{let mut block=0.0;for h in 0..2{let chunk=b*2+h;let x=dot32(codes.as_ptr().add(b*16+h*8),a.q.as_ptr().add(chunk*32));let v=_mm_add_epi32(_mm256_castsi256_si128(x),_mm256_extracti128_si256::<1>(x));let v=_mm_hadd_epi32(v,v);let dot=_mm_cvtsi128_si32(_mm_hadd_epi32(v,v))-a.sum[chunk];block+=a.scale[chunk]*dot as f32;}result+=half(&scales[b*2..])*block;}result
}}
fn row(codes:&[u8],scales:&[u8],a:&[&ActQ],out:&mut[f32],oracle:bool){/* SAFETY: private; every caller (gate_up_rows, down_rows, expert_quantized, whole_single, gate_each, down_each) first passed legacy_supported() -- directly or via ExpertPool::run, run_split and run_split_multi -- and hands 640 B/80 B (gate/up) or 160 B/20 B (down) code/scale slices, i.e. nb <= 40 (asserted in the leaves). */unsafe{
 if oracle{for t in 0..a.len(){out[t]=row_oracle(codes,scales,a[t]);}}
 else{static ZMM:OnceLock<bool>=OnceLock::new();if *ZMM.get_or_init(||std::env::var_os("STRATA_CPU_YMM").is_none()){row512(codes,scales,a,out);}else{row256(codes,scales,a,out);}}
}}
fn admit(blob:&[u8],a:&[&PlanarActivation],out:&[&mut[f32]],width:usize,chunks:i32,r0:usize,r1:usize)->Result<()>{
 if blob.len()!=BLOB||a.is_empty()||a.len()>MAX_ROWS||a.len()!=out.len()||r0>r1||r1>width||out.iter().any(|v|v.len()!=width)||a.iter().any(|x|x.0.nchunks!=chunks){return Err(Error::Shape);}
 if !legacy_supported(){return Err(Error::Unsupported);}Ok(())
}
pub fn gate_up_rows(blob:&[u8],a:&[&PlanarActivation],out:&mut[&mut[f32]],r0:usize,r1:usize)->Result<()>{
 admit(blob,a,out,FF,80,r0,r1)?;let empty=ActQ::default();let mut aa=[&empty;MAX_ROWS];for t in 0..a.len(){aa[t]=&a[t].0;}
 let mut g=[0.0;MAX_ROWS];let mut u=[0.0;MAX_ROWS];
 // Original row-range APIs always use row_dot, even in oracle activation mode.
 for r in r0..r1{row(&blob[(2*r)*640..(2*r+1)*640],&blob[GU_SCALES+2*r*80..GU_SCALES+(2*r+1)*80],&aa[..a.len()],&mut g[..a.len()],false);row(&blob[(2*r+1)*640..(2*r+2)*640],&blob[GU_SCALES+(2*r+1)*80..GU_SCALES+(2*r+2)*80],&aa[..a.len()],&mut u[..a.len()],false);for t in 0..a.len(){out[t][r]=silu(g[t],u[t]);}}Ok(())
}
pub fn down_rows(blob:&[u8],a:&[&PlanarActivation],out:&mut[&mut[f32]],r0:usize,r1:usize)->Result<()>{
 admit(blob,a,out,H,20,r0,r1)?;let empty=ActQ::default();let mut aa=[&empty;MAX_ROWS];for t in 0..a.len(){aa[t]=&a[t].0;}let mut v=[0.0;MAX_ROWS];for r in r0..r1{row(&blob[D_CODES+r*160..D_CODES+(r+1)*160],&blob[D_SCALES+r*20..D_SCALES+(r+1)*20],&aa[..a.len()],&mut v[..a.len()],false);for t in 0..a.len(){out[t][r]=v[t];}}Ok(())
}
pub fn expert_quantized(blob:&[u8],a:&[&PlanarActivation],out:&mut[&mut[f32]],scratch:&mut PlanarScratch)->Result<()>{
 // The Original multi entry falls back to complete per-token experts for
 // oracle mode or a call wider than its eight-row multi scratch.
 if blob.len()!=BLOB||a.is_empty()||a.len()>i32::MAX as usize||a.len()!=out.len()||out.iter().any(|v|v.len()!=H)||a.iter().any(|x|x.0.nchunks!=80){return Err(Error::Shape);}
 if !legacy_supported(){return Err(Error::Unsupported);}
 let oracle=oracle_q8_zero_enabled();
 if oracle||a.len()>MAX_ROWS{for t in 0..a.len(){whole_single(blob,a[t],out[t],&mut scratch.single);}return Ok(());}
 let empty=ActQ::default();let mut aa=[&empty;MAX_ROWS];for t in 0..a.len(){aa[t]=&a[t].0;}let mut g=[0.0;MAX_ROWS];let mut u=[0.0;MAX_ROWS];
 for r in 0..FF{row(&blob[(2*r)*640..(2*r+1)*640],&blob[GU_SCALES+2*r*80..GU_SCALES+(2*r+1)*80],&aa[..a.len()],&mut g[..a.len()],oracle);row(&blob[(2*r+1)*640..(2*r+2)*640],&blob[GU_SCALES+(2*r+1)*80..GU_SCALES+(2*r+2)*80],&aa[..a.len()],&mut u[..a.len()],oracle);for t in 0..a.len(){scratch.ff[t][r]=silu(g[t],u[t]);}}
 for t in 0..a.len(){scratch.a2[t].quantize(&scratch.ff[t])?;}
 for t in 0..a.len(){aa[t]=&scratch.a2[t].0;}
 for r in 0..H{row(&blob[D_CODES+r*160..D_CODES+(r+1)*160],&blob[D_SCALES+r*20..D_SCALES+(r+1)*20],&aa[..a.len()],&mut g[..a.len()],oracle);for t in 0..a.len(){out[t][r]=g[t];}}Ok(())
}
pub fn expert(blob:&[u8],x:&[f32],out:&mut[f32],scratch:&mut PlanarScratch)->Result<()>{if x.len()!=H{return Err(Error::Shape);}let mut a=PlanarActivation::default();a.quantize(x)?;expert_quantized(blob,&[&a],&mut[out],scratch)}
/// Original scalar benchmark, deliberately distinct from VNNI evaluation order.
pub fn expert_scalar(blob:&[u8],x:&[f32],out:&mut[f32],quantized:bool)->Result<()>{
 if blob.len()!=BLOB||x.len()!=H||out.len()!=H{return Err(Error::Shape);}
 let mut xq=[0.0;H];let mut a=PlanarActivation::default();let input=if quantized{a.quantize(x)?;for (i,v) in xq.iter_mut().enumerate(){*v=a.0.scale[i/32]*a.0.q[i]as f32;}&xq[..]}else{x};let mut ff=[0.0;FF];
 for r in 0..FF{let mut sg=0.0;let mut su=0.0;for b in 0..40{let dg=half(&blob[GU_SCALES+2*r*80+2*b..]);let du=half(&blob[GU_SCALES+(2*r+1)*80+2*b..]);for j in 0..64{let o=b*64+j;sg+=(((blob[2*r*640+b*16+j/4]>>(2*(j%4)))&3)as i32-1)as f32*dg*input[o];su+=(((blob[(2*r+1)*640+b*16+j/4]>>(2*(j%4)))&3)as i32-1)as f32*du*input[o];}}ff[r]=silu(sg,su);}
 if quantized{a.quantize(&ff)?;for (i,v) in ff.iter_mut().enumerate(){*v=a.0.scale[i/32]*a.0.q[i]as f32;}}
 for (r,value) in out.iter_mut().enumerate(){let mut sum=0.0;for b in 0..10{let d=half(&blob[D_SCALES+r*20+2*b..]);for j in 0..64{sum+=(((blob[D_CODES+r*160+b*16+j/4]>>(2*(j%4)))&3)as i32-1)as f32*d*ff[b*64+j];}}*value=sum;}Ok(())
}

// Disjoint row cells are written by the pool callback; it never creates an
// overlapping mutable whole-row slice while another worker owns another range.
pub(super) fn gate_each(blob:&[u8],a:&[&PlanarActivation],r0:usize,r1:usize,mut write:impl FnMut(usize,usize,f32)){
 let empty=ActQ::default();let mut aa=[&empty;MAX_ROWS];for t in 0..a.len(){aa[t]=&a[t].0;}let mut g=[0.0;MAX_ROWS];let mut u=g;
 for r in r0..r1{row(&blob[(2*r)*640..(2*r+1)*640],&blob[GU_SCALES+2*r*80..GU_SCALES+(2*r+1)*80],&aa[..a.len()],&mut g[..a.len()],false);row(&blob[(2*r+1)*640..(2*r+2)*640],&blob[GU_SCALES+(2*r+1)*80..GU_SCALES+(2*r+2)*80],&aa[..a.len()],&mut u[..a.len()],false);for t in 0..a.len(){write(t,r,silu(g[t],u[t]));}}
}
pub(super) fn down_each(blob:&[u8],a:&[&PlanarActivation],r0:usize,r1:usize,mut write:impl FnMut(usize,usize,f32)){
 let empty=ActQ::default();let mut aa=[&empty;MAX_ROWS];for t in 0..a.len(){aa[t]=&a[t].0;}let mut v=[0.0;MAX_ROWS];for r in r0..r1{row(&blob[D_CODES+r*160..D_CODES+(r+1)*160],&blob[D_SCALES+r*20..D_SCALES+(r+1)*20],&aa[..a.len()],&mut v[..a.len()],false);for t in 0..a.len(){write(t,r,v[t]);}}
}

#[repr(C,align(64))]
pub(super) struct SingleScratch{_a1:ActQ,a2:PlanarActivation,ff:[f32;FF]}
impl Default for SingleScratch{fn default()->Self{Self{_a1:ActQ::default(),a2:PlanarActivation::default(),ff:[0.0;FF]}}}
pub(super) fn whole_single(blob:&[u8],a:&PlanarActivation,out:&mut[f32],s:&mut SingleScratch){let oracle=oracle_q8_zero_enabled();let mut g=[0.0];let mut u=[0.0];for r in 0..FF{row(&blob[(2*r)*640..(2*r+1)*640],&blob[GU_SCALES+2*r*80..GU_SCALES+(2*r+1)*80],&[&a.0],&mut g,oracle);row(&blob[(2*r+1)*640..(2*r+2)*640],&blob[GU_SCALES+(2*r+1)*80..GU_SCALES+(2*r+2)*80],&[&a.0],&mut u,oracle);s.ff[r]=silu(g[0],u[0]);}s.a2.quantize(&s.ff).expect("admitted legacy whole geometry");for (r,o) in out.iter_mut().enumerate(){row(&blob[D_CODES+r*160..D_CODES+(r+1)*160],&blob[D_SCALES+r*20..D_SCALES+(r+1)*20],&[&s.a2.0],&mut g,oracle);*o=g[0];}}

#[cfg(test)]
mod tests {
 use super::*;
 use std::panic::{catch_unwind,AssertUnwindSafe};
 // The AVX-512 row leaves load a.q / a.scale / a.hx for every 8-byte-code block pair of the row: more than 40 blocks would read
 // past the ActQ, so the leaves refuse it before the first load (the exact-fit 640 B / 80 B row still runs).
 #[test]
 fn leaf_rows_longer_than_the_activation_are_refused() {
  if !legacy_supported(){eprintln!("SKIP: Original AVX-512 capability required");return;}
  let a=ActQ::default();let mut out=[0.0f32];
  let (codes,scales)=(vec![0u8;41*16],vec![0u8;41*2]);
  for oracle in [false,true]{
   assert!(catch_unwind(AssertUnwindSafe(||row(&codes,&scales,&[&a],&mut out,oracle))).is_err(),"41 blocks, oracle={oracle}");
   assert!(catch_unwind(AssertUnwindSafe(||row(&codes[..40*16],&scales[..40*2],&[&a],&mut out,oracle))).is_ok(),"40 blocks, oracle={oracle}");
  }
 }

 // STRA-329: row256 (STRATA_CPU_YMM=1 on an AVX-512 CPU) fuses the weight-scale times activation-sum correction like expert.cpp:242/:294.
 // With an all-zero activation the integer dots vanish, so the result is exactly -corr and the scalar model below is the whole kernel.
 #[test]
 fn row256_correction_is_one_fused_multiply_add() {
  if !legacy_supported(){eprintln!("SKIP: Original AVX-512 capability required");return;}
  let mut seed=0x0329_5eed_1234_abcdu64;let mut next=||{seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;seed};
  let mut differed=0;
  for round in 0..8 {
   let nb=40usize;let mut scales=vec![0u8;nb*2];let mut a=ActQ::default();let mut codes=vec![0u8;nb*16];
   for v in codes.iter_mut(){*v=next()as u8;}
   for b in 0..nb {let e=10+(next()%6)as u16;let m=(next()&0x3ff)as u16;scales[b*2..b*2+2].copy_from_slice(&((e<<10)|m).to_le_bytes());
    for h in 0..2 {a.hx[b*2+h]=((next()%2_000_001)as f32-1_000_000.0)*(0.001+0.37*round as f32);}}
   let (mut fused,mut unfused)=(0.0f32,0.0f32);
   for b in 0..nb {let d=half(&scales[b*2..]);let s=a.hx[b*2]+a.hx[b*2+1];fused=d.mul_add(s,fused);unfused+=d*s;}
   let mut out=[0.0f32];/* SAFETY: legacy_supported() above; 40 blocks of 16 code bytes / 2 scale bytes, the ActQ holds 80 chunks. */unsafe{row256(&codes,&scales,&[&a],&mut out);}
   assert_eq!(out[0].to_bits(),(-fused).to_bits(),"round {round}: -corr must be the fused chain");
   if fused.to_bits()!=unfused.to_bits(){differed+=1;}
  }
  assert!(differed>0,"the fixture must separate the fused and the unfused chain, or the test proves nothing");
 }
}
