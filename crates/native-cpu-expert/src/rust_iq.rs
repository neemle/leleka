//! Literal integer format decode and distinct Original/GGML float reductions.
use std::arch::x86_64::*;
use super::rust_codebooks::*;
use super::rust_types::{Q8K,Q8Zero};
use super::rust_simd::{half,hsum_original,hsum_ggml,signs32,prefetch};
// Bounds: `row` is walked with chunks_exact/checked slicing and every activation block is safe-indexed (`y[i]`), so a short
// operand panics instead of reading past it. The raw loads are 32/64 bytes at 64*j+32*h (j<4,h<2) of a 256-byte Q8K.qs, 16
// bytes inside a block (<= block size), and the only data-dependent address is the optional gather: idx <= 255 into
// IQ3XXS_GRID[u32;256] and idx <= 511 into IQ3S_GRID[u32;512]. Gate: avx2_ok() / avx512_ok()+dq_ok().
fn u16(b:&[u8],o:usize)->u16 {u16::from_le_bytes(b[o..o+2].try_into().unwrap())}
fn u32(b:&[u8],o:usize)->u32 {u32::from_le_bytes(b[o..o+4].try_into().unwrap())}
pub(super) fn format_bytes(t:i32)->usize {match t{16=>66,17=>74,18=>98,21=>110,22=>82,23=>136,_=>unreachable!()}}
fn factor(t:i32)->f32 {match t {16|17|22=>0.125,18=>0.25,21|23=>1.0,_=>unreachable!()}}
// Whole 32-value half: magnitude bytes, literal signs and 16-value integer scales.
#[inline(always)]
fn decode(t:i32,b:&[u8],j:usize,h:usize)->([u8;32],u32,[i16;16]) {
 let mut g=[0u8;32];let mut signs=0u32;let (s0,s1);
 match t {
 16=>{let a=u32(b,2+16*j+8*h);let w=u32(b,6+16*j+8*h);for l in 0..4 {g[l*8..l*8+8].copy_from_slice(&IQ2XXS_GRID[((a>>(8*l))&255) as usize].to_le_bytes());signs|=(KSIGNS_IQ2XS[((w>>(7*l))&127)as usize]as u32)<<(8*l);}let s=2*(w>>28)as i16+1;s0=s;s1=s;}
 17=>{for l in 0..4 {let v=u16(b,2+16*j+8*h+2*l);g[l*8..l*8+8].copy_from_slice(&IQ2XS_GRID[(v&511)as usize].to_le_bytes());signs|=(KSIGNS_IQ2XS[(v>>9)as usize]as u32)<<(8*l);}let s=b[66+2*j+h];s0=2*(s&15)as i16+1;s1=2*(s>>4)as i16+1;}
 22=>{let q=&b[2+8*j+4*h..];let high=b[66+2*j+h]as usize;for l in 0..4 {let idx=q[l]as usize|((high<<(8-2*l))&0x300);g[l*8..l*8+8].copy_from_slice(&IQ2S_GRID[idx].to_le_bytes());}signs=u32(b,34+8*j+4*h);let s=b[74+2*j+h];s0=2*(s&15)as i16+1;s1=2*(s>>4)as i16+1;}
 18=>{let q=&b[2+16*j+8*h..];for l in 0..8 {g[l*4..l*4+4].copy_from_slice(&IQ3XXS_GRID[q[l]as usize].to_le_bytes());}let w=u32(b,66+8*j+4*h);for l in 0..4 {signs|=(KSIGNS_IQ2XS[((w>>(7*l))&127)as usize]as u32)<<(8*l);}s0=2*(w>>28)as i16+1;s1=s0;}
 21=>{let q=&b[2+16*j+8*h..];let high=b[66+2*j+h]as usize;for l in 0..8 {g[l*4..l*4+4].copy_from_slice(&IQ3S_GRID[q[l]as usize|(((high>>l)&1)<<8)].to_le_bytes());}signs=u32(b,74+8*j+4*h);let s=b[106+j];s0=2*(if h==0{s&15}else{s>>4})as i16+1;s1=s0;}
 _=>unreachable!()
 }
 let mut sc=[s0;16];sc[8..].fill(s1);(g,signs,sc)
}
#[target_feature(enable="avx2,fma,f16c")]
unsafe fn decoded(t:i32,b:&[u8],j:usize,h:usize)->(__m256i,__m256i,__m256i) {unsafe {
 let (g,s,sc)=decode(t,b,j,h);(_mm256_loadu_si256(g.as_ptr().cast()),signs32(s),_mm256_loadu_si256(sc.as_ptr().cast()))
}}
#[target_feature(enable="avx2,fma,f16c")]
pub(super) unsafe fn dot_multi256(t:i32,row:&[u8],ys:&[&[Q8K]],out:&mut [f32]) {unsafe {
 assert!(ys.len()<=8&&ys.len()==out.len());let nb=ys[0].len();assert_eq!(row.len(),nb*format_bytes(t));
 let mut accf=[_mm256_setzero_ps();8];
 for i in 0..nb {
  let b=&row[i*format_bytes(t)..][..format_bytes(t)];prefetch(b.as_ptr());let mut ai=[_mm256_setzero_si256();8];
  for j in 0..4 {for h in 0..2 {let (g,sgn,sc)=decoded(t,b,j,h);for (k,y) in ys.iter().enumerate(){let v=_mm256_loadu_si256(y[i].qs.as_ptr().add(64*j+32*h).cast());let sy=_mm256_sign_epi8(v,sgn);ai[k]=_mm256_add_epi32(ai[k],_mm256_madd_epi16(_mm256_maddubs_epi16(g,sy),sc));}}}
  let dx=half(u16(b,0))*factor(t);for (k,y) in ys.iter().enumerate(){accf[k]=_mm256_fmadd_ps(_mm256_set1_ps(dx*y[i].d),_mm256_cvtepi32_ps(ai[k]),accf[k]);}
 }
 for (k,r) in out.iter_mut().enumerate(){*r=hsum_original(accf[k]);}
}}
/// The multi-token IQ kernel, specialised on the format and the token count (iq_avx512.cpp templates its
/// `row_dot<TY, NT>` the same way): the same operations in the same order per token, so the same bits.
#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
pub(super) unsafe fn dot_multi512(t:i32,row:&[u8],ys:&[&[Q8K]],out:&mut [f32]) {unsafe {
 macro_rules! by_n {($T:literal)=>{match ys.len(){1=>dot_multi512_tn::<$T,1>(row,ys,out),2=>dot_multi512_tn::<$T,2>(row,ys,out),3=>dot_multi512_tn::<$T,3>(row,ys,out),4=>dot_multi512_tn::<$T,4>(row,ys,out),5=>dot_multi512_tn::<$T,5>(row,ys,out),6=>dot_multi512_tn::<$T,6>(row,ys,out),7=>dot_multi512_tn::<$T,7>(row,ys,out),8=>dot_multi512_tn::<$T,8>(row,ys,out),_=>panic!("dot_multi512: 1..=8 tokens")}}}
 match t {16=>by_n!(16),17=>by_n!(17),18=>by_n!(18),21=>by_n!(21),22=>by_n!(22),_=>unreachable!()}
}}
#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn dot_multi512_tn<const T:i32,const N:usize>(row:&[u8],ys:&[&[Q8K]],out:&mut [f32]) {unsafe {
 let t=T;
 assert!(N<=8&&ys.len()==N&&out.len()==N);let nb=ys[0].len();assert_eq!(row.len(),nb*format_bytes(t));let mut af=[_mm512_setzero_ps();8];let zero=_mm512_setzero_si512();
 for i in 0..nb {let b=&row[i*format_bytes(t)..][..format_bytes(t)];prefetch(b.as_ptr());let mut ai=[_mm512_setzero_si512();8];
  for j in 0..4 {let (g0,s0,sc0)=decode(t,b,j,0);let (g1,s1,sc1)=decode(t,b,j,1);let mut g=[0u8;64];g[..32].copy_from_slice(&g0);g[32..].copy_from_slice(&g1);let mut sc=[0i16;32];sc[..16].copy_from_slice(&sc0);sc[16..].copy_from_slice(&sc1);
   let gv=if super::rust_simd::dispatch().gather&&(t==18||t==21){let q=&b[2+16*j..];let mut idx=_mm512_cvtepu8_epi32(_mm_loadu_si128(q.as_ptr().cast()));if t==21{let m=b[66+2*j]as u16|((b[67+2*j]as u16)<<8);idx=_mm512_mask_add_epi32(idx,m,idx,_mm512_set1_epi32(256));}_mm512_i32gather_epi32::<4>(idx,if t==18{IQ3XXS_GRID.as_ptr().cast()}else{IQ3S_GRID.as_ptr().cast()})}else{_mm512_loadu_si512(g.as_ptr().cast())};
   let sv=_mm512_loadu_si512(sc.as_ptr().cast());let m=s0 as u64|((s1 as u64)<<32);
   for k in 0..N {let y=ys[k];let v=_mm512_loadu_si512(y[i].qs.as_ptr().add(64*j).cast());let sy=_mm512_mask_sub_epi8(v,m,zero,v);ai[k]=_mm512_add_epi32(ai[k],_mm512_madd_epi16(_mm512_maddubs_epi16(gv,sy),sv));}
  }
  let dx=half(u16(b,0))*factor(t);for k in 0..N {let y=ys[k];af[k]=_mm512_fmadd_ps(_mm512_set1_ps(dx*y[i].d),_mm512_cvtepi32_ps(ai[k]),af[k]);}
 }
 for k in 0..N {out[k]=_mm512_reduce_add_ps(af[k]);}
}}
// GGML AVX2 T1: two alternating exact integer accumulators, factor AFTER final reduction.
#[target_feature(enable="avx2,fma,f16c")]
pub(super) unsafe fn dot_single(t:i32,row:&[u8],y:&[Q8K])->f32 {unsafe {
 if t==23{return iq4xs(row,y);}
 let mut af=_mm256_setzero_ps();for (i,b) in row.chunks_exact(format_bytes(t)).enumerate(){let mut a=[_mm256_setzero_si256();2];for j in 0..4 {for h in 0..2 {let (g,s,sc)=decoded(t,b,j,h);let q=_mm256_loadu_si256(y[i].qs.as_ptr().add(64*j+32*h).cast());a[h]=_mm256_add_epi32(a[h],_mm256_madd_epi16(_mm256_maddubs_epi16(g,_mm256_sign_epi8(q,s)),sc));}}let d=half(u16(b,0))*y[i].d;af=_mm256_fmadd_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(_mm256_add_epi32(a[0],a[1])),af);}
 factor(t)*hsum_ggml(af)
}}
#[target_feature(enable="avx2,fma,f16c")]
unsafe fn iq4xs(row:&[u8],y:&[Q8K])->f32 {unsafe {
 let values=_mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast());let m4=_mm_set1_epi8(15);let mut af=_mm256_setzero_ps();
 for (i,b) in row.chunks_exact(136).enumerate(){let mut sh=u16(b,2);let mut sums=[_mm256_setzero_si256();2];for ib in (0..8).step_by(2){for h in 0..2 {let bits=_mm_loadu_si128(b.as_ptr().add(8+16*(ib+h)).cast());let q=_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_shuffle_epi8(values,_mm_and_si128(bits,m4))),_mm_shuffle_epi8(values,_mm_and_si128(_mm_srli_epi16::<4>(bits),m4)));let v=_mm256_loadu_si256(y[i].qs.as_ptr().add(32*(ib+h)).cast());let p=_mm256_maddubs_epi16(_mm256_sign_epi8(q,q),_mm256_sign_epi8(v,q));let ls=if h==0{((b[4+ib/2]&15)as u16|((sh<<4)&48))as i16-32}else{((b[4+ib/2]>>4)as u16|((sh<<2)&48))as i16-32};sums[h]=_mm256_add_epi32(_mm256_madd_epi16(p,_mm256_set1_epi16(ls)),sums[h]);}sh>>=4;}
 af=_mm256_fmadd_ps(_mm256_set1_ps(half(u16(b,0))*y[i].d),_mm256_cvtepi32_ps(_mm256_add_epi32(sums[0],sums[1])),af);
 }hsum_ggml(af)
}}
/// IQ4_NL rows specialised on the token count; the same operations in the same order per token.
#[target_feature(enable="avx2,fma,f16c")]
pub(super) unsafe fn iq4nl(row:&[u8],ys:&[&[Q8Zero]],out:&mut [f32],single:bool) {unsafe {
 match ys.len(){1=>iq4nl_n::<1>(row,ys,out,single),2=>iq4nl_n::<2>(row,ys,out,single),3=>iq4nl_n::<3>(row,ys,out,single),4=>iq4nl_n::<4>(row,ys,out,single),5=>iq4nl_n::<5>(row,ys,out,single),6=>iq4nl_n::<6>(row,ys,out,single),7=>iq4nl_n::<7>(row,ys,out,single),8=>iq4nl_n::<8>(row,ys,out,single),_=>panic!("iq4nl: 1..=8 tokens")}
}}
#[target_feature(enable="avx2,fma,f16c")]
unsafe fn iq4nl_n<const N:usize>(row:&[u8],ys:&[&[Q8Zero]],out:&mut [f32],single:bool) {unsafe {
 assert!(N<=8&&ys.len()==N&&out.len()==N);
 let values=_mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast());let m4=_mm_set1_epi8(15);let ones=_mm256_set1_epi16(1);let mut af=[[_mm256_setzero_ps();2];8];
 for (ib,b) in row.chunks_exact(18).enumerate(){prefetch(b.as_ptr());let bits=_mm_loadu_si128(b.as_ptr().add(2).cast());let q=_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_shuffle_epi8(values,_mm_and_si128(bits,m4))),_mm_shuffle_epi8(values,_mm_and_si128(_mm_srli_epi16::<4>(bits),m4)));let aq=_mm256_sign_epi8(q,q);let dx=half(u16(b,0));
 for t in 0..N {let y=ys[t];let b=&y[ib];let v=_mm256_loadu_si256(b.qs.as_ptr().cast());let p=_mm256_madd_epi16(_mm256_maddubs_epi16(aq,_mm256_sign_epi8(v,q)),ones);let lane=if single{ib&1}else{0};let d=if single{half(b.d)*dx}else{dx*half(b.d)};af[t][lane]=_mm256_fmadd_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(p),af[t][lane]);}
 }for t in 0..N {out[t]=if single{hsum_ggml(_mm256_add_ps(af[t][0],af[t][1]))}else{hsum_original(af[t][0])};}
}}
