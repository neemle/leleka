//! Original Q2_0 GGUF block path, preserving distinct AVX2 and ZMM trees.
use std::arch::x86_64::*;
use super::rust_types::ActQ;
use super::rust_simd::half;
// Bounds: for each 18-byte block b of `row`, dot256/dot512 read a.q[b*64..b*64+64], a.scale/hx[2b..2b+2] and row[b*18..(b+1)*18].
// ActQ has 2560 q and 80 scale/hx entries, so `row.len() <= 40*18 = 720` and `a.len() <= 8` are required and asserted
// below (callers pass 720-byte gate/up rows, 180-byte down rows, or q2_rows(width <= H)). Gate: avx2_ok() / avx512_ok()+dq_ok().
#[target_feature(enable="avx2,fma,f16c")]
unsafe fn unpack(c:&[u8])->(__m256i,__m256i) {unsafe {
 let b=_mm_loadu_si128(c.as_ptr().cast());let m=_mm_set1_epi8(3);let c0=_mm_and_si128(b,m);let c1=_mm_and_si128(_mm_srli_epi16::<2>(b),m);let c2=_mm_and_si128(_mm_srli_epi16::<4>(b),m);let c3=_mm_and_si128(_mm_srli_epi16::<6>(b),m);
 let a0=_mm_unpacklo_epi8(c0,c1);let a1=_mm_unpacklo_epi8(c2,c3);let b0=_mm_unpackhi_epi8(c0,c1);let b1=_mm_unpackhi_epi8(c2,c3);
 (_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_unpacklo_epi16(a0,a1)),_mm_unpackhi_epi16(a0,a1)),_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_unpacklo_epi16(b0,b1)),_mm_unpackhi_epi16(b0,b1)))
}}
#[target_feature(enable="avx2,fma,f16c")]
pub(super) unsafe fn dot256(row:&[u8],a:&[&ActQ],r:&mut [f32]) {unsafe {
 assert!(row.len()<=40*18&&a.len()<=8);
 let mut acc=[_mm256_setzero_ps();8];let mut corr=[0.0f32;8];let ones=_mm256_set1_epi16(1);
 for (b,blk) in row.chunks_exact(18).enumerate(){let d=half(u16::from_le_bytes([blk[0],blk[1]]));let (lo,hi)=unpack(&blk[2..]);for (t,a) in a.iter().enumerate(){let q=a.q.as_ptr().add(b*64);let s0=_mm256_madd_epi16(_mm256_maddubs_epi16(lo,_mm256_loadu_si256(q.cast())),ones);let s1=_mm256_madd_epi16(_mm256_maddubs_epi16(hi,_mm256_loadu_si256(q.add(32).cast())),ones);
 acc[t]=_mm256_fmadd_ps(_mm256_set1_ps(d*a.scale[2*b]),_mm256_cvtepi32_ps(s0),acc[t]);acc[t]=_mm256_fmadd_ps(_mm256_set1_ps(d*a.scale[2*b+1]),_mm256_cvtepi32_ps(s1),acc[t]);corr[t]+=d*(a.hx[2*b]+a.hx[2*b+1]);}}
 for (t,r) in r.iter_mut().enumerate(){let h=_mm_add_ps(_mm256_castps256_ps128(acc[t]),_mm256_extractf128_ps::<1>(acc[t]));let s=_mm_add_ps(h,_mm_movehl_ps(h,h));*r=_mm_cvtss_f32(_mm_add_ss(s,_mm_movehdup_ps(s)))-corr[t];}
}}
/// The Q2_0 rows specialised on the token count; the same operations in the same order per token.
#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
pub(super) unsafe fn dot512(row:&[u8],a:&[&ActQ],r:&mut [f32]) {unsafe {
 match a.len(){1=>dot512_n::<1>(row,a,r),2=>dot512_n::<2>(row,a,r),3=>dot512_n::<3>(row,a,r),4=>dot512_n::<4>(row,a,r),5=>dot512_n::<5>(row,a,r),6=>dot512_n::<6>(row,a,r),7=>dot512_n::<7>(row,a,r),8=>dot512_n::<8>(row,a,r),_=>panic!("dot512: 1..=8 tokens")}
}}
#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn dot512_n<const N:usize>(row:&[u8],a:&[&ActQ],r:&mut [f32]) {unsafe {
 assert!(N<=8&&a.len()==N&&r.len()==N&&row.len()<=40*18);
 let mut acc=[_mm512_setzero_ps();8];let mut corr=[_mm512_setzero_ps();8];let base=_mm512_setr_epi32(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1);let dup=_mm512_setr_epi32(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7);let nb=row.len()/18;
 for b0 in (0..nb).step_by(8){let n=(nb-b0).min(8);let mask=if n==8{0xffff}else{((1u32<<(2*n))-1)as u16};let mut sc=[0u16;8];for i in 0..n{sc[i]=u16::from_le_bytes([row[(b0+i)*18],row[(b0+i)*18+1]]);}
 let d8=_mm512_castps256_ps512(_mm256_cvtph_ps(_mm_loadu_si128(sc.as_ptr().cast())));let dd=_mm512_maskz_mov_ps(mask,_mm512_permutexvar_ps(dup,d8));let mut p=[_mm512_setzero_ps();8];
 for t in 0..N {let a=a[t];p[t]=_mm512_mul_ps(dd,_mm512_maskz_loadu_ps(mask,a.scale.as_ptr().add(2*b0)));corr[t]=_mm512_fmadd_ps(dd,_mm512_maskz_loadu_ps(mask,a.hx.as_ptr().add(2*b0)),corr[t]);}
 for i in 0..n{let b=b0+i;let packed=_mm_loadu_si128(row.as_ptr().add(b*18+2).cast());let lanes=_mm512_cvtepu16_epi64(packed);let ctrl=_mm512_set1_epi64(0x0e0c0a0806040200);let w=_mm512_and_si512(_mm512_multishift_epi64_epi8(ctrl,lanes),_mm512_set1_epi8(3));let idx=_mm512_add_epi32(base,_mm512_set1_epi32(2*i as i32));for t in 0..N {let a=a[t];let dot=_mm512_dpbusd_epi32(_mm512_setzero_si512(),w,_mm512_loadu_si512(a.q.as_ptr().add(b*64).cast()));acc[t]=_mm512_fmadd_ps(_mm512_permutexvar_ps(idx,p[t]),_mm512_cvtepi32_ps(dot),acc[t]);}}
 }
 for t in 0..N {r[t]=_mm512_reduce_add_ps(acc[t])-_mm512_reduce_add_ps(corr[t]);}
}}

#[cfg(test)]
mod tests {
 use super::*;
 use std::panic::{catch_unwind,AssertUnwindSafe};
 // A row longer than the 40 blocks an ActQ holds would make the kernels load past `a.q` / `a.scale`: it is refused before any load,
 // while the exact-fit row still runs.
 #[test]
 fn rows_longer_than_the_activation_are_refused_before_any_load() {
  if !super::super::rust_simd::avx2_ok(){eprintln!("SKIP: Original AVX2/F16C/FMA capability required");return;}
  let a=ActQ::default();let row=vec![0u8;41*18];let mut out=[0.0f32];
  // SAFETY: avx2_ok() above; the over-long row panics at the entry assert before any vector load.
  assert!(catch_unwind(AssertUnwindSafe(||unsafe{dot256(&row,&[&a],&mut out)})).is_err());
  // SAFETY: avx2_ok() above; 720 bytes = 40 blocks, the largest row an ActQ covers.
  assert!(catch_unwind(AssertUnwindSafe(||unsafe{dot256(&row[..40*18],&[&a],&mut out)})).is_ok());
  if super::super::rust_simd::avx512_ok()&&super::super::rust_simd::dq_ok(){
   // SAFETY: avx512_ok()+dq_ok() above; same bounds as the AVX2 leaf.
   assert!(catch_unwind(AssertUnwindSafe(||unsafe{dot512(&row,&[&a],&mut out)})).is_err());
   assert!(catch_unwind(AssertUnwindSafe(||unsafe{dot512(&row[..40*18],&[&a],&mut out)})).is_ok());
  }
 }
}
