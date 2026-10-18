//! Literal Original and pinned GGML activation quantizers.
use std::arch::x86_64::*;
use super::rust_types::{ActQ,Q8K,Q8Zero};
use super::rust_simd::to_half;
// Bounds: q8_zero asserts x.len()==32*y.len() and stores 32 i8 per Q8Zero; q8_one_* assert x.len()<=2560 && %32==0, so
// every store lands in a.q[..x.len()] (H = 2560 i8) and a.scale/sum/hx[..x.len()/32] (80 entries); all vector accesses
// are unaligned (loadu/storeu). Gate: see rust_simd.rs SAFETY CONTRACT.
// ggml nearest_int: signed bit-bias rounding; inputs bounded by signed maximum.
fn nearest_int(x:f32)->i32 {debug_assert!(x.abs()<=4_194_303.0);let y=x+12_582_912.0; (y.to_bits()&0x007f_ffff) as i32-0x0040_0000}
pub(super) fn q8_k(x:&[f32],y:&mut [Q8K]) {
 assert_eq!(x.len(),256*y.len());
 for (xb,y) in x.chunks_exact(256).zip(y) {
  let mut max=0.0f32;let mut amax=0.0f32;
  for &x in xb {let ax=x.abs();if ax>amax{amax=ax;max=x;}}
  if amax==0.0 {y.d=0.0;y.qs.fill(0);continue;}
  let iscale=-127.0/max;
  for (q,&x) in y.qs.iter_mut().zip(xb) {*q=nearest_int(iscale*x).min(127) as i8;}
  for (sum,q) in y.bsums.iter_mut().zip(y.qs.chunks_exact(16)){*sum=q.iter().map(|&v|v as i32).sum::<i32>() as i16;}
  y.d=1.0/iscale;
 }
}
#[target_feature(enable="avx2,fma,f16c")]
pub(super) unsafe fn q8_zero(x:&[f32],y:&mut [Q8Zero]) {unsafe {
 assert_eq!(x.len(),32*y.len());
 for (xb,y) in x.chunks_exact(32).zip(y) {
  let mut v0=_mm256_loadu_ps(xb.as_ptr());let mut v1=_mm256_loadu_ps(xb.as_ptr().add(8));let mut v2=_mm256_loadu_ps(xb.as_ptr().add(16));let mut v3=_mm256_loadu_ps(xb.as_ptr().add(24));
  let sign=_mm256_set1_ps(-0.0);let mut m=_mm256_andnot_ps(sign,v0);
  m=_mm256_max_ps(m,_mm256_andnot_ps(sign,v1));m=_mm256_max_ps(m,_mm256_andnot_ps(sign,v2));m=_mm256_max_ps(m,_mm256_andnot_ps(sign,v3));
  let mut h=_mm_max_ps(_mm256_extractf128_ps::<1>(m),_mm256_castps256_ps128(m));h=_mm_max_ps(h,_mm_movehl_ps(h,h));h=_mm_max_ss(h,_mm_movehdup_ps(h));
  let amax=_mm_cvtss_f32(h);let d=amax/127.0;y.d=to_half(d);
  let inv=_mm256_set1_ps(if amax!=0.0 {127.0/amax}else{0.0});
  v0=_mm256_round_ps::<_MM_FROUND_TO_NEAREST_INT>(_mm256_mul_ps(v0,inv));v1=_mm256_round_ps::<_MM_FROUND_TO_NEAREST_INT>(_mm256_mul_ps(v1,inv));v2=_mm256_round_ps::<_MM_FROUND_TO_NEAREST_INT>(_mm256_mul_ps(v2,inv));v3=_mm256_round_ps::<_MM_FROUND_TO_NEAREST_INT>(_mm256_mul_ps(v3,inv));
  let i0=_mm256_packs_epi32(_mm256_cvtps_epi32(v0),_mm256_cvtps_epi32(v1));let i2=_mm256_packs_epi32(_mm256_cvtps_epi32(v2),_mm256_cvtps_epi32(v3));
  let i0=_mm256_packs_epi16(i0,i2);let i0=_mm256_permutevar8x32_epi32(i0,_mm256_setr_epi32(0,4,1,5,2,6,3,7));
  _mm256_storeu_si256(y.qs.as_mut_ptr().cast(),i0);
 }
}}
#[target_feature(enable="avx2,fma,f16c")]
pub(super) unsafe fn q8_one_avx2(x:&[f32],a:&mut ActQ) {unsafe {
 assert!(x.len()<=2560&&x.len()%32==0);a.nchunks=(x.len()/32)as i32;
 let absmask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));let half=_mm256_set1_ps(0.5);let mhalf=_mm256_set1_ps(-0.5);let zero=_mm256_setzero_ps();let lo=_mm256_set1_epi32(-127);let hi=_mm256_set1_epi32(127);
 for (k,xb) in x.chunks_exact(32).enumerate() {
  let mut v=[_mm256_setzero_ps();4];let mut m=_mm256_setzero_ps();
  for i in 0..4 {v[i]=_mm256_loadu_ps(xb.as_ptr().add(8*i));m=_mm256_max_ps(m,_mm256_and_ps(v[i],absmask));}
  let mut h=_mm_max_ps(_mm256_castps256_ps128(m),_mm256_extractf128_ps::<1>(m));h=_mm_max_ps(h,_mm_movehl_ps(h,h));let amax=_mm_cvtss_f32(_mm_max_ss(h,_mm_movehdup_ps(h)));
  let s=if amax>0.0{amax/127.0}else{0.0};let inv=if s>0.0{1.0/s}else{0.0};let vinv=_mm256_set1_ps(inv);let mut sum=_mm256_setzero_si256();let mut qi=[0i32;32];
  for i in 0..4 {let t=_mm256_mul_ps(v[i],vinv);let r=_mm256_add_ps(t,_mm256_blendv_ps(mhalf,half,_mm256_cmp_ps::<_CMP_GE_OQ>(t,zero)));let q=_mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(r),lo),hi);sum=_mm256_add_epi32(sum,q);_mm256_storeu_si256(qi.as_mut_ptr().add(8*i).cast(),q);}
  for (j,&q) in qi.iter().enumerate(){a.q[k*32+j]=q as i8;}
  let mut s4=_mm_add_epi32(_mm256_castsi256_si128(sum),_mm256_extracti128_si256::<1>(sum));s4=_mm_add_epi32(s4,_mm_shuffle_epi32::<0x4e>(s4));s4=_mm_add_epi32(s4,_mm_shuffle_epi32::<0xb1>(s4));let total=_mm_cvtsi128_si32(s4);
  a.scale[k]=s;a.sum[k]=total;a.hx[k]=s*total as f32;
 }
}}
#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,f16c,fma")]
pub(super) unsafe fn q8_one_avx512(x:&[f32],a:&mut ActQ) {unsafe {
 assert!(x.len()<=2560&&x.len()%32==0);a.nchunks=(x.len()/32)as i32;
 let half=_mm512_set1_ps(0.5);let mhalf=_mm512_set1_ps(-0.5);let zero=_mm512_setzero_ps();let lo=_mm512_set1_epi32(-127);let hi=_mm512_set1_epi32(127);let absmask=_mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
 for (k,xb) in x.chunks_exact(32).enumerate() {
  let x0=_mm512_loadu_ps(xb.as_ptr());let x1=_mm512_loadu_ps(xb.as_ptr().add(16));let amax=_mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(x0,absmask),_mm512_and_ps(x1,absmask)));
  let s=if amax>0.0{amax/127.0}else{0.0};let inv=if s>0.0{1.0/s}else{0.0};let vinv=_mm512_set1_ps(inv);let t0=_mm512_mul_ps(x0,vinv);let t1=_mm512_mul_ps(x1,vinv);
  let r0=_mm512_add_ps(t0,_mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_GE_OQ>(t0,zero),mhalf,half));let r1=_mm512_add_ps(t1,_mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_GE_OQ>(t1,zero),mhalf,half));
  let v0=_mm512_min_epi32(_mm512_max_epi32(_mm512_cvttps_epi32(r0),lo),hi);let v1=_mm512_min_epi32(_mm512_max_epi32(_mm512_cvttps_epi32(r1),lo),hi);
  _mm_storeu_si128(a.q.as_mut_ptr().add(k*32).cast(),_mm512_cvtepi32_epi8(v0));_mm_storeu_si128(a.q.as_mut_ptr().add(k*32+16).cast(),_mm512_cvtepi32_epi8(v1));
  let sum=_mm512_reduce_add_epi32(_mm512_add_epi32(v0,v1));a.scale[k]=s;a.sum[k]=sum;a.hx[k]=s*sum as f32;
 }
}}

#[cfg(test)]
mod tests {
 use super::*;
 // Original expert.cpp scalar rule, evaluated FIRST without SIMD quantization.
 // This bounded transport-free oracle covers tie rounding and the whole public
 // activation extent. It does not qualify IQ dots or model output.
 fn original_scalar(x:&[f32])->ActQ {
  let mut a=ActQ::default();a.nchunks=(x.len()/32)as i32;
  for (k,xb) in x.chunks_exact(32).enumerate() {
   let mut maximum=0.0f32;for &value in xb{maximum=maximum.max(value.abs());}
   let scale=if maximum>0.0{maximum/127.0}else{0.0};
   let inv=if scale>0.0{1.0/scale}else{0.0};let mut sum=0i32;
   for (j,&value) in xb.iter().enumerate(){let t=value*inv;let rounded=t+if t>=0.0{0.5}else{-0.5};let q=(rounded as i32).clamp(-127,127);a.q[k*32+j]=q as i8;sum+=q;}
   a.scale[k]=scale;a.sum[k]=sum;a.hx[k]=scale*sum as f32;
  }a
 }
 fn exact(actual:&ActQ,expected:&ActQ,n:usize){
  assert_eq!(actual.nchunks,expected.nchunks);assert_eq!(&actual.q[..n],&expected.q[..n]);
  assert_eq!(&actual.sum[..n/32],&expected.sum[..n/32]);
  for k in 0..n/32{assert_eq!(actual.scale[k].to_bits(),expected.scale[k].to_bits());assert_eq!(actual.hx[k].to_bits(),expected.hx[k].to_bits());}
 }
 #[test]
 fn original_scalar_first_q8_one_ties_zero_and_full_rows() {
  if !super::super::rust_simd::avx2_ok(){eprintln!("SKIP: Original AVX2/F16C/FMA capability required");return;}
  for n in [640usize,2560]{for changed in [false,true]{
   let mut x=vec![0.0f32;n];
   for (i,value) in x.iter_mut().enumerate(){*value=match i%32{0=>127.0,1=>-127.0,2=>0.5,3=>-0.5,4=>1.5,5=>-1.5,6=>0.0,7=>-0.0,_=>if changed{(i%61)as f32-30.0}else{(i%47)as f32-23.0}};}
   let expected=original_scalar(&x);let mut actual=ActQ::default();
   // SAFETY: actual CPUID/XCR0 admission above; whole sanitized arrays.
   unsafe {q8_one_avx2(&x,&mut actual);}exact(&actual,&expected,n);
   if super::super::rust_simd::avx512_ok()&&super::super::rust_simd::dq_ok(){unsafe {q8_one_avx512(&x,&mut actual);}exact(&actual,&expected,n);}
   x.fill(-0.0);let expected=original_scalar(&x);unsafe {q8_one_avx2(&x,&mut actual);}exact(&actual,&expected,n);
  }}
 }
}
