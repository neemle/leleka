//! Pinned GGML CPU type traits used by Original NativeFmt, owned activation
//! quantization and row products. Byte/type admission does not mint source proof.
use std::arch::x86_64::*;
use super::{Error,Result};
use super::rust_types::{Q8K,Q8Zero};
use super::rust_kq::Q8One;
use super::rust_simd::{half,to_half,hsum_original,hsum_ggml};
#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub enum Kind{F32,F16,Q4Zero,Q4One,Q5Zero,Q5One,Q8Zero,Q2K,Q3K,Q4K,Q5K,Q6K,Iq2Xxs,Iq2Xs,Iq3Xxs,Iq1S,Iq4Nl,Iq3S,Iq2S,Iq4Xs,Iq1M,Bf16,Tq1,Tq2,MxFp4,NvFp4,Q1Zero,Q2Zero}
impl Kind{
 pub fn from_original(type_id:i32)->Result<Self>{Ok(match type_id{0=>Self::F32,1=>Self::F16,2=>Self::Q4Zero,3=>Self::Q4One,6=>Self::Q5Zero,7=>Self::Q5One,8=>Self::Q8Zero,10=>Self::Q2K,11=>Self::Q3K,12=>Self::Q4K,13=>Self::Q5K,14=>Self::Q6K,16=>Self::Iq2Xxs,17=>Self::Iq2Xs,18=>Self::Iq3Xxs,19=>Self::Iq1S,20=>Self::Iq4Nl,21=>Self::Iq3S,22=>Self::Iq2S,23=>Self::Iq4Xs,29=>Self::Iq1M,30=>Self::Bf16,34=>Self::Tq1,35=>Self::Tq2,39=>Self::MxFp4,40=>Self::NvFp4,41=>Self::Q1Zero,42=>Self::Q2Zero,_=>return Err(Error::Unsupported)})}
 pub fn original_id(self)->i32{match self{Self::F32=>0,Self::F16=>1,Self::Q4Zero=>2,Self::Q4One=>3,Self::Q5Zero=>6,Self::Q5One=>7,Self::Q8Zero=>8,Self::Q2K=>10,Self::Q3K=>11,Self::Q4K=>12,Self::Q5K=>13,Self::Q6K=>14,Self::Iq2Xxs=>16,Self::Iq2Xs=>17,Self::Iq3Xxs=>18,Self::Iq1S=>19,Self::Iq4Nl=>20,Self::Iq3S=>21,Self::Iq2S=>22,Self::Iq4Xs=>23,Self::Iq1M=>29,Self::Bf16=>30,Self::Tq1=>34,Self::Tq2=>35,Self::MxFp4=>39,Self::NvFp4=>40,Self::Q1Zero=>41,Self::Q2Zero=>42}}
 pub fn block(self)->(usize,usize){match self{Self::F32=>(1,4),Self::F16|Self::Bf16=>(1,2),Self::Q4Zero|Self::Iq4Nl=>(32,18),Self::Q4One=>(32,20),Self::Q5Zero=>(32,22),Self::Q5One=>(32,24),Self::Q8Zero=>(32,34),Self::Q2K=>(256,84),Self::Q3K|Self::Iq3S=>(256,110),Self::Q4K=>(256,144),Self::Q5K=>(256,176),Self::Q6K=>(256,210),Self::Iq2Xxs|Self::Tq2=>(256,66),Self::Iq2Xs=>(256,74),Self::Iq3Xxs=>(256,98),Self::Iq1S=>(256,50),Self::Iq2S=>(256,82),Self::Iq4Xs=>(256,136),Self::Iq1M=>(256,56),Self::Tq1=>(256,54),Self::MxFp4=>(32,17),Self::NvFp4=>(64,36),Self::Q1Zero=>(128,18),Self::Q2Zero=>(64,18)}}
 pub fn row_bytes(self,n:usize)->Result<usize>{let (q,b)=self.block();if n%q!=0{return Err(Error::Shape);}n.checked_div(q).and_then(|v|v.checked_mul(b)).ok_or(Error::Shape)}
 pub fn activation_bytes(self,n:usize)->Result<usize>{self.act().bytes(n)}
 pub fn activation_id(self)->i32{match self.act(){ActKind::F32=>0,ActKind::F16=>1,ActKind::Bf16=>30,ActKind::Zero=>8,ActKind::One=>9,ActKind::K=>15}}
 fn act(self)->ActKind{match self{Self::F32=>ActKind::F32,Self::F16=>ActKind::F16,Self::Bf16=>ActKind::Bf16,Self::Q4One|Self::Q5One=>ActKind::One,Self::Q4Zero|Self::Q5Zero|Self::Q8Zero|Self::Iq4Nl|Self::MxFp4|Self::NvFp4|Self::Q1Zero|Self::Q2Zero=>ActKind::Zero,_=>ActKind::K}}
}
#[derive(Clone,Copy,Eq,PartialEq)]enum ActKind{F32,F16,Bf16,Zero,One,K}
impl ActKind{fn bytes(self,n:usize)->Result<usize>{let (q,b)=match self{Self::F32=>(1,4),Self::F16|Self::Bf16=>(1,2),Self::Zero=>(32,34),Self::One=>(32,36),Self::K=>(256,292)};if n%q!=0{return Err(Error::Shape);}n.checked_div(q).and_then(|v|v.checked_mul(b)).ok_or(Error::Shape)}}
enum Storage{F32(Vec<f32>),Half(Vec<u16>),Zero(Vec<Q8Zero>),One(Vec<Q8One>),K(Vec<Q8K>)}
pub struct Activation{kind:ActKind,n:usize,data:Storage}
fn alloc<T:Default>(n:usize)->Result<Vec<T>>{let mut v=Vec::new();v.try_reserve_exact(n).map_err(|_|Error::Allocation)?;v.resize_with(n,T::default);Ok(v)}
impl Activation{
 pub fn quantize(weight_kind:Kind,input:&[f32])->Result<Self>{if !super::rust_simd::avx2_ok(){return Err(Error::Unsupported);}/* SAFETY (every unsafe block below): avx2_ok() above proved AVX2+FMA+F16C; all vector lengths derive from kind.bytes(n) (n % block == 0) and each callee asserts its own slice lengths. */let kind=weight_kind.act();kind.bytes(input.len())?;let n=input.len();let data=match kind{
  ActKind::F32=>{let mut v=alloc(n)?;v.copy_from_slice(input);Storage::F32(v)},
  ActKind::F16=>{let mut v=alloc(n)?;for (&x,v) in input.iter().zip(&mut v){*v=unsafe{to_half(x)};}Storage::Half(v)},
  ActKind::Bf16=>{let mut v=alloc(n)?;if !unsafe{super::rust_ggml_native::convert_bf16(input,&mut v)}{for (&x,v) in input.iter().zip(&mut v){let b=x.to_bits();*v=if b&0x7fffffff>0x7f800000{((b>>16)|64)as u16}else{(b.wrapping_add(0x7fff+((b>>16)&1))>>16)as u16};}}Storage::Half(v)},
  ActKind::Zero=>{let mut v=alloc(n/32)?;unsafe{super::rust_quant::q8_zero(input,&mut v);}Storage::Zero(v)},
  ActKind::One=>{let mut v=alloc(n/32)?;unsafe{super::rust_kq::quant_one(input,&mut v);}Storage::One(v)},
  ActKind::K=>{let mut v=alloc(n/256)?;super::rust_quant::q8_k(input,&mut v);Storage::K(v)},
 };Ok(Self{kind,n,data})}
 pub fn encoded_bytes(&self)->Result<usize>{self.kind.bytes(self.n)}
}
#[derive(Clone)]
pub struct NativeFormat{pub gu:Kind,pub down:Kind,pub n_embd:usize,pub n_ff:usize,pub gu_row:usize,pub down_row:usize,pub up_offset:usize,pub down_offset:usize,pub bytes:usize,pub activation_bytes:usize,pub hidden_bytes:usize}
impl NativeFormat{
 pub fn new(gu:Kind,down:Kind,n_embd:usize,n_ff:usize)->Result<Self>{if n_embd==0||n_ff==0{return Err(Error::Shape);}let gu_row=gu.row_bytes(n_embd)?;let down_row=down.row_bytes(n_ff)?;let activation_bytes=gu.act().bytes(n_embd)?;let hidden_bytes=down.act().bytes(n_ff)?;if activation_bytes>4096||hidden_bytes>1024{return Err(Error::Shape);}let up_offset=gu_row.checked_mul(n_ff).ok_or(Error::Shape)?;let down_offset=up_offset.checked_mul(2).ok_or(Error::Shape)?;let bytes=down_row.checked_mul(n_embd).and_then(|b|b.checked_add(down_offset)).ok_or(Error::Shape)?;Ok(Self{gu,down,n_embd,n_ff,gu_row,down_row,up_offset,down_offset,bytes,activation_bytes,hidden_bytes})}
 pub fn validate(&self)->Result<()>{let f=Self::new(self.gu,self.down,self.n_embd,self.n_ff)?;if self.gu_row!=f.gu_row||self.down_row!=f.down_row||self.up_offset!=f.up_offset||self.down_offset!=f.down_offset||self.bytes!=f.bytes||self.activation_bytes!=f.activation_bytes||self.hidden_bytes!=f.hidden_bytes{return Err(Error::Shape);}Ok(())}
}
pub fn dot(kind:Kind,row:&[u8],activation:&Activation)->Result<f32>{
 if row.len()!=kind.row_bytes(activation.n)?||activation.kind!=kind.act(){return Err(Error::Shape);}if !super::rust_simd::avx2_ok(){return Err(Error::Unsupported);}
 /* SAFETY: avx2_ok() above; `row.len() == row_bytes(n)` and `activation.kind == kind.act()` were checked, and `activation.data` was built by quantize() for exactly n elements of that encoding, so every kernel below gets whole, equal-count blocks. */
 unsafe{match &activation.data{
  Storage::F32(v)=>Ok(float_dot(kind,row,v,&[])),Storage::Half(v)=>Ok(float_dot(kind,row,&[],v)),
  Storage::Zero(v)=>match kind{Kind::Iq4Nl=>{let paired=v.len()/2*2;let mut out=[0.0];super::rust_iq::iq4nl(&row[..paired*18],&[&v[..paired]],&mut out,true);if paired<v.len(){let b=&row[paired*18..];let y=v[paired];let values=&super::rust_codebooks::KVALUES_IQ4NL;let mut a=0i32;let mut c=0i32;for j in 0..16{a+=y.qs[j]as i32*values[(b[2+j]&15)as usize]as i32;c+=y.qs[j+16]as i32*values[(b[2+j]>>4)as usize]as i32;}out[0]+=(half(y.d)*half(u16::from_le_bytes([b[0],b[1]])))*(a+c)as f32;}Ok(out[0])},Kind::Q2Zero=>Ok(q2_generic(row,v)),Kind::Q1Zero=>Ok(q1_dot(row,v)),Kind::MxFp4=>Ok(super::rust_ggml_extra::mxfp4(row,v)),Kind::NvFp4=>Ok(super::rust_ggml_extra::nvfp4(row,v)),Kind::Q4Zero|Kind::Q5Zero|Kind::Q8Zero=>Ok(super::rust_kq::small_dot(kind.original_id(),row,Some(v),None)),_=>Err(Error::Unsupported)},
  Storage::One(v)=>Ok(super::rust_kq::small_dot(kind.original_id(),row,None,Some(v))),
  Storage::K(v)=>match kind{Kind::Iq1S|Kind::Iq1M=>Ok(super::rust_ggml_extra::iq1(kind.original_id(),row,v)),Kind::Tq1|Kind::Tq2=>Ok(super::rust_ggml_extra::ternary(kind.original_id(),row,v)),Kind::Q4K=>{let mut out=[0.0];super::rust_kq::q4_k_dot(row,&[v],&mut out);Ok(out[0])},Kind::Q2K|Kind::Q3K|Kind::Q5K|Kind::Q6K=>Ok(super::rust_k_blocks::dot(kind.original_id(),row,v)),Kind::Iq2Xxs|Kind::Iq2Xs|Kind::Iq3Xxs|Kind::Iq3S|Kind::Iq2S|Kind::Iq4Xs=>Ok(super::rust_iq::dot_single(kind.original_id(),row,v)),_=>Err(Error::Unsupported)},
 }}
}
#[target_feature(enable="avx2,fma,f16c")]
unsafe fn float_dot(kind:Kind,row:&[u8],f:&[f32],h:&[u16])->f32{unsafe{
 let n=if kind==Kind::F32{f.len()}else{h.len()};assert!(row.len()>=n*if kind==Kind::F32{4}else{2});
 if let Some(value)=super::rust_ggml_native::float_dot(kind,row,f,h){return value;}
 let np=n&!31;let mut acc=[_mm256_setzero_ps();4];
 for at in (0..np).step_by(32){for j in 0..4{let i=at+j*8;let (x,y)=match kind{
  Kind::F32=>(_mm256_loadu_ps(row.as_ptr().add(i*4).cast()),_mm256_loadu_ps(f.as_ptr().add(i))),
  Kind::F16=>(_mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(i*2).cast())),_mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr().add(i).cast()))),
  Kind::Bf16=>(_mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(row.as_ptr().add(i*2).cast())))),_mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(h.as_ptr().add(i).cast()))))),_=>unreachable!()};
  acc[j]=if kind==Kind::Bf16{_mm256_add_ps(_mm256_mul_ps(x,y),acc[j])}else{_mm256_fmadd_ps(x,y,acc[j])};
 }}let sum=_mm256_add_ps(_mm256_add_ps(acc[0],acc[2]),_mm256_add_ps(acc[1],acc[3]));
 if kind==Kind::F32{let mut s=hsum_original(sum);for i in np..n{s+=f32::from_le_bytes(row[i*4..i*4+4].try_into().unwrap())*f[i];}s}else{let mut s=if kind==Kind::Bf16{hsum_ggml(sum)}else{hsum_original(sum)}as f64;for i in np..n{let a=u16::from_le_bytes([row[i*2],row[i*2+1]]);let (a,b)=if kind==Kind::Bf16{(f32::from_bits((a as u32)<<16),f32::from_bits((h[i]as u32)<<16))}else{(half(a),half(h[i]))};s+=(a*b)as f64;}s as f32}
}}
// SAFETY (the two `unsafe{half(..)}` below): private; reached only from dot()/dot_raw() after avx2_ok() proved F16C.
fn q2_generic(row:&[u8],y:&[Q8Zero])->f32{let mut total=0.0;for (i,x) in row.chunks_exact(18).enumerate(){let mut sum=0.0;for k in 0..2{let y=y[i*2+k];let mut dot=0i32;for b in 0..8{let q=x[2+k*8+b];for j in 0..4{dot+=(((q>>(j*2))&3)as i32-1)*y.qs[b*4+j]as i32;}}sum+=unsafe{half(y.d)}*dot as f32;}total+=unsafe{half(u16::from_le_bytes([x[0],x[1]]))}*sum;}total}
#[target_feature(enable="avx2,fma,f16c")]
unsafe fn q1_dot(row:&[u8],y:&[Q8Zero])->f32{unsafe{
 let mut acc=_mm256_setzero_ps();for (ib,x) in row.chunks_exact(18).enumerate(){let mut block=_mm256_setzero_ps();for k in 0..4{let mut signs=[0i8;32];for j in 0..32{signs[j]=if x[2+k*4+j/8]&(1<<(j%8))==0{-1}else{0};}let mask=_mm256_loadu_si256(signs.as_ptr().cast());let q=_mm256_loadu_si256(y[ib*4+k].qs.as_ptr().cast());let sy=_mm256_sub_epi8(_mm256_xor_si256(q,mask),mask);let p=_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1),sy),_mm256_set1_epi16(1));let d=_mm256_set1_ps(half(y[ib*4+k].d));block=if k==0{_mm256_mul_ps(d,_mm256_cvtepi32_ps(p))}else{_mm256_fmadd_ps(d,_mm256_cvtepi32_ps(p),block)};}acc=_mm256_fmadd_ps(_mm256_set1_ps(half(u16::from_le_bytes([x[0],x[1]]))),block,acc);}hsum_ggml(acc)
}}

// Callers own initialized aligned banks and admit geometry before this private leaf.
/// # Safety
/// The CPU gate (avx2_ok()). `dst` extent and alignment are asserted here: it must hold `activation_bytes(x.len())` bytes and be
/// aligned for the element it is reinterpreted as (2 for u16/Q8Zero/Q8One, 4 for Q8K). Callers: NativeActivation (bytes at
/// offset 0 of a repr(C, align(64)) struct) and Split.hq rows (offset pinned by the const assert in rust_general_pool).
pub(super) unsafe fn quantize_raw(kind:Kind,x:&[f32],dst:&mut[u8]){unsafe{
 let need=kind.activation_bytes(x.len()).expect("admitted activation geometry");let align=match kind.act(){ActKind::F32=>1,ActKind::K=>std::mem::align_of::<Q8K>(),_=>std::mem::align_of::<u16>()};
 assert!(dst.len()>=need&&dst.as_ptr().align_offset(align)==0);
 match kind.act(){
 ActKind::F32=>std::ptr::copy_nonoverlapping(x.as_ptr().cast::<u8>(),dst.as_mut_ptr(),x.len()*4),
 ActKind::F16|ActKind::Bf16=>{let v=std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u16>(),x.len());if kind.act()==ActKind::Bf16&&super::rust_ggml_native::convert_bf16(x,v){return;}for (&x,v) in x.iter().zip(v){*v=if kind.act()==ActKind::F16{to_half(x)}else{let b=x.to_bits();if b&0x7fffffff>0x7f800000{((b>>16)|64)as u16}else{(b.wrapping_add(0x7fff+((b>>16)&1))>>16)as u16}};}},
 ActKind::Zero=>super::rust_quant::q8_zero(x,std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Q8Zero>(),x.len()/32)),
 ActKind::One=>super::rust_kq::quant_one(x,std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Q8One>(),x.len()/32)),
 ActKind::K=>super::rust_quant::q8_k(x,std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Q8K>(),x.len()/256)),
}}}
/// # Safety
/// The CPU gate (avx2_ok()). `raw` must hold the encoded activation of `n` elements of `kind.act()` (>= activation_bytes(n)),
/// aligned for its element type, and `row` must be a whole weight row (>= row_bytes(n)). Every caller derives both from a
/// NativeActivation (quantize() enforces bytes <= BYTES; check() pins n) and a NativeFormat::validate()d row slice; the
/// 4096/1024-byte caps of NativeFormat::new keep the pool's `hq` rows (1024 B) large enough for Zero/One encodings.
pub(super) unsafe fn dot_raw(kind:Kind,row:&[u8],n:usize,raw:&[u8])->f32{unsafe{
 debug_assert!(kind.activation_bytes(n).is_ok_and(|b|raw.len()>=b)&&kind.row_bytes(n).is_ok_and(|b|row.len()>=b));
 match kind.act(){
 ActKind::F32=>float_dot(kind,row,std::slice::from_raw_parts(raw.as_ptr().cast::<f32>(),n),&[]),
 ActKind::F16|ActKind::Bf16=>float_dot(kind,row,&[],std::slice::from_raw_parts(raw.as_ptr().cast::<u16>(),n)),
 ActKind::One=>super::rust_kq::small_dot(kind.original_id(),row,None,Some(std::slice::from_raw_parts(raw.as_ptr().cast::<Q8One>(),n/32))),
 ActKind::Zero=>{let y=std::slice::from_raw_parts(raw.as_ptr().cast::<Q8Zero>(),n/32);match kind{Kind::Q2Zero=>q2_generic(row,y),Kind::Q1Zero=>q1_dot(row,y),Kind::MxFp4=>super::rust_ggml_extra::mxfp4(row,y),Kind::NvFp4=>super::rust_ggml_extra::nvfp4(row,y),Kind::Iq4Nl=>{let paired=y.len()/2*2;let mut out=[0.0];super::rust_iq::iq4nl(&row[..paired*18],&[&y[..paired]],&mut out,true);if paired<y.len(){let b=&row[paired*18..];let yy=y[paired];let mut a=0i32;let mut c=0i32;for j in 0..16{a+=yy.qs[j]as i32*super::rust_codebooks::KVALUES_IQ4NL[(b[2+j]&15)as usize]as i32;c+=yy.qs[j+16]as i32*super::rust_codebooks::KVALUES_IQ4NL[(b[2+j]>>4)as usize]as i32;}out[0]+=(half(yy.d)*half(u16::from_le_bytes([b[0],b[1]])))*(a+c)as f32;}out[0]},_=>super::rust_kq::small_dot(kind.original_id(),row,Some(y),None)}},
 ActKind::K=>{let y=std::slice::from_raw_parts(raw.as_ptr().cast::<Q8K>(),n/256);match kind{Kind::Iq1S|Kind::Iq1M=>super::rust_ggml_extra::iq1(kind.original_id(),row,y),Kind::Tq1|Kind::Tq2=>super::rust_ggml_extra::ternary(kind.original_id(),row,y),Kind::Q4K=>{let mut out=[0.0];super::rust_kq::q4_k_dot(row,&[y],&mut out);out[0]},Kind::Q2K|Kind::Q3K|Kind::Q5K|Kind::Q6K=>super::rust_k_blocks::dot(kind.original_id(),row,y),_=>super::rust_iq::dot_single(kind.original_id(),row,y)}},
}}}

#[cfg(test)]
mod tests {
 use super::*;
 use std::panic::{catch_unwind,AssertUnwindSafe};
 #[repr(C,align(8))] struct Aligned([u8;512]);
 // quantize_raw reinterprets `dst` as Q8Zero / Q8K / u16: a short or misaligned destination must be refused, not written through.
 #[test]
 fn quantize_raw_refuses_a_short_or_misaligned_destination() {
  let x=[0.5f32;64];let k=[0.5f32;256];let mut a=Aligned([0;512]);
  // SAFETY (all calls): the destination checks are the asserts under test; no CPU leaf runs unless they pass (last block, avx2_ok()).
  assert!(catch_unwind(AssertUnwindSafe(||unsafe{quantize_raw(Kind::Q8Zero,&x,&mut a.0[..67])})).is_err(),"67 < 68 bytes");
  assert!(catch_unwind(AssertUnwindSafe(||unsafe{quantize_raw(Kind::Q8Zero,&x,&mut a.0[1..69])})).is_err(),"odd address");
  assert!(catch_unwind(AssertUnwindSafe(||unsafe{quantize_raw(Kind::Q4K,&k,&mut a.0[2..2+292])})).is_err(),"Q8K needs 4-byte alignment");
  if super::super::rust_simd::avx2_ok(){
   unsafe{quantize_raw(Kind::Q8Zero,&x,&mut a.0[..68]);}
   assert_ne!(&a.0[..2],&[0,0],"FP16 block scale written");
  }
 }
 // The generic float dot reads `row` through raw 256-bit loads sized by the activation: a row shorter than 4 bytes per f32 is refused.
 #[test]
 fn float_dot_refuses_a_row_shorter_than_the_activation() {
  if !super::super::rust_simd::avx2_ok(){eprintln!("SKIP: Original AVX2/F16C/FMA capability required");return;}
  let f=[1.0f32;64];let row=vec![0u8;64*4-1];
  // SAFETY: avx2_ok() above; the short row panics at the entry assert before any load.
  assert!(catch_unwind(AssertUnwindSafe(||unsafe{float_dot(Kind::F32,&row,&f,&[])})).is_err());
  assert!(catch_unwind(AssertUnwindSafe(||unsafe{float_dot(Kind::F32,&vec![0u8;64*4],&f,&[])})).is_ok());
 }
}
