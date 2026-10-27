//! Original native_fmt, quantization and env-selected grouped dispatch.
//! Fixed initialized owned activation bytes mirror the Original pool banks.
use super::{Error,Result};
use super::rust_ggml::{Kind,NativeFormat};
use super::rust_types::{Q8K,Q8Zero};
use super::rust_kq::Q8One;
// Bounds: NativeActivation is `repr(C, align(64))` with `bytes` at offset 0, so the Q8K/Q8Zero/Q8One/u16/f32 views of `raw()`
// are aligned; quantize() guarantees activation_bytes(n) <= BYTES and check(kind, n) pins `self.n == n` and the encoding
// class, so every `from_raw_parts(.., n/block)` stays inside the array. Weight extents come from NativeFormat::validate()
// (recomputed geometry) plus `blob.len() == f.bytes`, `r1 <= rows`, and `out[t].len() == rows`. Gate: avx2_ok().
#[repr(C,align(64))]
pub struct NativeActivation<const BYTES:usize=4096>{bytes:[u8;BYTES],pub(super) n:usize,kind:Kind}
impl<const BYTES:usize> Default for NativeActivation<BYTES>{fn default()->Self{Self{bytes:[0;BYTES],n:0,kind:Kind::F32}}}
impl<const BYTES:usize> NativeActivation<BYTES>{
 pub fn quantize(&mut self,kind:Kind,input:&[f32])->Result<()> {if !super::rust_simd::avx2_ok(){return Err(Error::Unsupported);}let bytes=kind.activation_bytes(input.len())?;if input.is_empty()||bytes>BYTES{return Err(Error::Shape);}/* SAFETY: avx2_ok() above; `bytes == activation_bytes(len) <= BYTES`, and `self.bytes` is at offset 0 of a 64-aligned repr(C) struct. */unsafe{super::rust_ggml::quantize_raw(kind,input,&mut self.bytes[..bytes]);}self.kind=kind;self.n=input.len();Ok(())}
 pub fn encoded_bytes(&self)->Result<usize>{self.kind.activation_bytes(self.n)}
 pub(super) fn check(&self,kind:Kind,n:usize)->Result<()>{if self.n!=n||self.kind.activation_id()!=kind.activation_id(){return Err(Error::Shape);}Ok(())}
 pub(super) fn raw(&self)->&[u8]{&self.bytes}
}
pub fn native_gu_rows(f:&NativeFormat,blob:&[u8],act:&[&NativeActivation],ff:&mut[&mut[f32]],r0:usize,r1:usize)->Result<()> {
 f.validate()?;if !super::rust_simd::avx2_ok(){return Err(Error::Unsupported);}if blob.len()!=f.bytes||act.is_empty()||act.len()>i32::MAX as usize||act.len()!=ff.len()||r0>r1||r1>f.n_ff||ff.iter().any(|v|v.len()!=f.n_ff){return Err(Error::Shape);}for a in act{a.check(f.gu,f.n_embd)?;}let d=super::rust_simd::dispatch();if d.iq512&&(act.len()as i32)>=d.mt_min&&matches!(f.gu.original_id(),16|17|18|21|22)&&!super::rust_simd::dq_ok(){return Err(Error::Unsupported);}
 for r in r0..r1{let gr=&blob[r*f.gu_row..(r+1)*f.gu_row];let ur=&blob[f.up_offset+r*f.gu_row..f.up_offset+(r+1)*f.gu_row];for at in (0..act.len()).step_by(8){let end=(at+8).min(act.len());let chunk=&act[at..end];let mut g=[0.0;8];let mut u=[0.0;8];/* SAFETY: module header; avx2_ok() and (iq512 && dq_ok) checked above, gr/ur are whole rows of a validated blob. */unsafe{group_dot_policy(f.gu,gr,chunk,&mut g[..chunk.len()],d,true,act.len());group_dot_policy(f.gu,ur,chunk,&mut u[..chunk.len()],d,true,act.len());}for t in 0..chunk.len(){ff[at+t][r]=super::rust_simd::silu(g[t],u[t]);}}}Ok(())
}
pub fn native_down_rows<const BYTES:usize>(f:&NativeFormat,blob:&[u8],hq:&[&NativeActivation<BYTES>],out:&mut[&mut[f32]],r0:usize,r1:usize)->Result<()> {
 f.validate()?;if !super::rust_simd::avx2_ok(){return Err(Error::Unsupported);}if blob.len()!=f.bytes||hq.is_empty()||hq.len()>i32::MAX as usize||hq.len()!=out.len()||r0>r1||r1>f.n_embd||out.iter().any(|v|v.len()!=f.n_embd){return Err(Error::Shape);}for a in hq{a.check(f.down,f.n_ff)?;}let d=super::rust_simd::dispatch();for r in r0..r1{let row=&blob[f.down_offset+r*f.down_row..f.down_offset+(r+1)*f.down_row];for at in (0..hq.len()).step_by(8){let end=(at+8).min(hq.len());let chunk=&hq[at..end];let mut v=[0.0;8];/* SAFETY: module header; avx2_ok() checked above, `row` is a whole down row of a validated blob. */unsafe{group_dot_policy(f.down,row,chunk,&mut v[..chunk.len()],d,false,hq.len());}for t in 0..chunk.len(){out[at+t][r]=v[t];}}}Ok(())
}
// Inputs are genuine initialized banks admitted above, never external cast handles.
pub(super) unsafe fn group_dot<const BYTES:usize>(kind:Kind,row:&[u8],act:&[&NativeActivation<BYTES>],out:&mut[f32],d:&super::rust_simd::Dispatch,gu:bool){unsafe{let mut raw:[&[u8];8]=[&[];8];for t in 0..act.len(){raw[t]=act[t].raw();}group_dot_bytes(kind,row,act[0].n,&raw[..act.len()],out,d,gu)}}
pub(super) unsafe fn group_dot_bytes(kind:Kind,row:&[u8],n:usize,act:&[&[u8]],out:&mut[f32],d:&super::rust_simd::Dispatch,gu:bool){unsafe{
 group_dot_bytes_policy(kind,row,n,act,out,d,gu,act.len());
}}
unsafe fn group_dot_policy<const BYTES:usize>(kind:Kind,row:&[u8],act:&[&NativeActivation<BYTES>],out:&mut[f32],d:&super::rust_simd::Dispatch,gu:bool,policy_nt:usize){unsafe{let mut raw:[&[u8];8]=[&[];8];for t in 0..act.len(){raw[t]=act[t].raw();}group_dot_bytes_policy(kind,row,act[0].n,&raw[..act.len()],out,d,gu,policy_nt)}}
unsafe fn group_dot_bytes_policy(kind:Kind,row:&[u8],n:usize,act:&[&[u8]],out:&mut[f32],d:&super::rust_simd::Dispatch,gu:bool,policy_nt:usize){unsafe{
 let nt=act.len();let k=kind.original_id();static KQ:std::sync::OnceLock<bool>=std::sync::OnceLock::new();let kq=*KQ.get_or_init(||std::env::var("STRATA_KQ256").ok().is_some_and(|s|super::rust_simd::atoi(&s)!=0));if kq&&policy_nt>=2&&((gu&&k==12)||(!gu&&matches!(k,7|8))){if k==12{let mut a=[&[][..];8];for t in 0..nt{a[t]=std::slice::from_raw_parts(act[t].as_ptr().cast::<Q8K>(),n/256);}super::rust_kq::q4_k_dot(row,&a[..nt],out);}else if k==7{let mut a:[&[Q8One];8]=[&[];8];for t in 0..nt{a[t]=std::slice::from_raw_parts(act[t].as_ptr().cast(),n/32);}super::rust_kq::q5_one_dot(row,&a[..nt],out);}else{let mut a:[&[Q8Zero];8]=[&[];8];for t in 0..nt{a[t]=std::slice::from_raw_parts(act[t].as_ptr().cast(),n/32);}super::rust_kq::q8_zero_dot(row,&a[..nt],out);}return;}
 if gu&&(policy_nt as i32)>=d.mt_min&&matches!(k,16|17|18|21|22)&&(d.iq512||d.iq256){let mut a:[&[Q8K];8]=[&[];8];for t in 0..nt{a[t]=std::slice::from_raw_parts(act[t].as_ptr().cast(),n/256);}if d.iq512{super::rust_iq::dot_multi512(k,row,&a[..nt],out);}else{super::rust_iq::dot_multi256(k,row,&a[..nt],out);}return;}
 if !gu&&(policy_nt as i32)>=d.mt_min&&k==20&&d.iq4nl{let mut a:[&[Q8Zero];8]=[&[];8];for t in 0..nt{a[t]=std::slice::from_raw_parts(act[t].as_ptr().cast(),n/32);}super::rust_iq::iq4nl(row,&a[..nt],out,false);return;}
 for t in 0..nt{out[t]=super::rust_ggml::dot_raw(kind,row,n,act[t]);}
}}
/// The explicit Original kq256 benchmark API is independent of its env policy.
pub fn kq_rows(kind:Kind,weights:&[u8],width:usize,act:&[&NativeActivation],out:&mut[&mut[f32]],r0:usize,r1:usize)->Result<()>{
 if !matches!(kind,Kind::Q4K|Kind::Q5One|Kind::Q8Zero)||act.is_empty()||act.len()>i32::MAX as usize||act.len()!=out.len()||r0>r1{return Err(Error::Shape);}let stride=kind.row_bytes(width)?;if stride==0||weights.len()%stride!=0||r1>weights.len()/stride||out.iter().any(|o|o.len()!=weights.len()/stride){return Err(Error::Shape);}for a in act{a.check(kind,width)?;}if !super::rust_simd::avx2_ok(){return Err(Error::Unsupported);}/* SAFETY: module header; avx2_ok() checked above, check(kind,width) pinned every activation, row extents are r*stride slices. */unsafe{for base in (0..act.len()).step_by(8){let act=&act[base..(base+8).min(act.len())];for r in r0..r1{let row=&weights[r*stride..(r+1)*stride];let mut v=[0.0;8];match kind{Kind::Q4K=>{let mut a:[&[Q8K];8]=[&[];8];for t in 0..act.len(){a[t]=std::slice::from_raw_parts(act[t].raw().as_ptr().cast(),width/256);}super::rust_kq::q4_k_dot(row,&a[..act.len()],&mut v[..act.len()]);},Kind::Q5One=>{let mut a:[&[Q8One];8]=[&[];8];for t in 0..act.len(){a[t]=std::slice::from_raw_parts(act[t].raw().as_ptr().cast(),width/32);}super::rust_kq::q5_one_dot(row,&a[..act.len()],&mut v[..act.len()]);},Kind::Q8Zero=>{let mut a:[&[Q8Zero];8]=[&[];8];for t in 0..act.len(){a[t]=std::slice::from_raw_parts(act[t].raw().as_ptr().cast(),width/32);}super::rust_kq::q8_zero_dot(row,&a[..act.len()],&mut v[..act.len()]);},_=>unreachable!()}for t in 0..act.len(){out[base+t][r]=v[t];}}}}Ok(())
}

/// Explicit Original IQ256/IQ512 benchmark entry, independent of MT/env policy.
pub fn iq_rows(kind:Kind,weights:&[u8],width:usize,act:&[&NativeActivation],out:&mut[&mut[f32]],r0:usize,r1:usize,avx512:bool)->Result<()> {
 if !matches!(kind.original_id(),16|17|18|21|22)||width==0||act.is_empty()||act.len()>i32::MAX as usize||act.len()!=out.len()||r0>r1{return Err(Error::Shape);}
 let stride=kind.row_bytes(width)?;if weights.len()%stride!=0||r1>weights.len()/stride||out.iter().any(|v|v.len()!=weights.len()/stride){return Err(Error::Shape);}for a in act{a.check(kind,width)?;}
 if !super::rust_simd::avx2_ok()||avx512&&(!super::rust_simd::avx512_ok()||!super::rust_simd::dq_ok()){return Err(Error::Unsupported);}
 /* SAFETY: module header; avx2_ok() (and avx512_ok()+dq_ok() when `avx512`) checked above; width % 256 == 0 via row_bytes(). */unsafe{for base in (0..act.len()).step_by(8){let act=&act[base..(base+8).min(act.len())];let mut a:[&[Q8K];8]=[&[];8];for t in 0..act.len(){a[t]=std::slice::from_raw_parts(act[t].raw().as_ptr().cast(),width/256);}for r in r0..r1{let row=&weights[r*stride..(r+1)*stride];let mut v=[0.0;8];if avx512{super::rust_iq::dot_multi512(kind.original_id(),row,&a[..act.len()],&mut v[..act.len()]);}else{super::rust_iq::dot_multi256(kind.original_id(),row,&a[..act.len()],&mut v[..act.len()]);}for t in 0..act.len(){out[base+t][r]=v[t];}}}}Ok(())
}
pub fn iq_gu_rows(f:&NativeFormat,blob:&[u8],act:&[&NativeActivation],out:&mut[&mut[f32]],r0:usize,r1:usize,avx512:bool)->Result<()> {
 f.validate()?;if !matches!(f.gu.original_id(),16|17|18|21|22)||blob.len()!=f.bytes||act.is_empty()||act.len()>i32::MAX as usize||act.len()!=out.len()||r0>r1||r1>f.n_ff||out.iter().any(|v|v.len()!=f.n_ff){return Err(Error::Shape);}for a in act{a.check(f.gu,f.n_embd)?;}
 if !super::rust_simd::avx2_ok()||avx512&&(!super::rust_simd::avx512_ok()||!super::rust_simd::dq_ok()){return Err(Error::Unsupported);}
 /* SAFETY: module header; gates checked above; f.validate() pinned n_embd % 256 == 0 for these kinds. */unsafe{for base in (0..act.len()).step_by(8){let act=&act[base..(base+8).min(act.len())];let mut a:[&[Q8K];8]=[&[];8];for t in 0..act.len(){a[t]=std::slice::from_raw_parts(act[t].raw().as_ptr().cast(),f.n_embd/256);}for r in r0..r1{let g=&blob[r*f.gu_row..(r+1)*f.gu_row];let u=&blob[f.up_offset+r*f.gu_row..f.up_offset+(r+1)*f.gu_row];let mut gv=[0.0;8];let mut uv=gv;if avx512{super::rust_iq::dot_multi512(f.gu.original_id(),g,&a[..act.len()],&mut gv[..act.len()]);super::rust_iq::dot_multi512(f.gu.original_id(),u,&a[..act.len()],&mut uv[..act.len()]);}else{super::rust_iq::dot_multi256(f.gu.original_id(),g,&a[..act.len()],&mut gv[..act.len()]);super::rust_iq::dot_multi256(f.gu.original_id(),u,&a[..act.len()],&mut uv[..act.len()]);}for t in 0..act.len(){out[base+t][r]=super::rust_simd::silu(gv[t],uv[t]);}}}}Ok(())
}
pub fn iq4nl_rows(weights:&[u8],width:usize,act:&[&NativeActivation],out:&mut[&mut[f32]],r0:usize,r1:usize)->Result<()> {
 if width==0||act.is_empty()||act.len()>i32::MAX as usize||act.len()!=out.len()||r0>r1{return Err(Error::Shape);}let stride=Kind::Iq4Nl.row_bytes(width)?;if weights.len()%stride!=0||r1>weights.len()/stride||out.iter().any(|v|v.len()!=weights.len()/stride){return Err(Error::Shape);}for a in act{a.check(Kind::Iq4Nl,width)?;}if !super::rust_simd::avx2_ok(){return Err(Error::Unsupported);}
 /* SAFETY: module header; avx2_ok() checked above; width % 32 == 0 via row_bytes(). */unsafe{for base in (0..act.len()).step_by(8){let act=&act[base..(base+8).min(act.len())];let mut a:[&[Q8Zero];8]=[&[];8];for t in 0..act.len(){a[t]=std::slice::from_raw_parts(act[t].raw().as_ptr().cast(),width/32);}for r in r0..r1{let mut v=[0.0;8];super::rust_iq::iq4nl(&weights[r*stride..(r+1)*stride],&a[..act.len()],&mut v[..act.len()],false);for t in 0..act.len(){out[base+t][r]=v[t];}}}}Ok(())
}

/// Original header capability predicates. Numerical owners still admit actual
/// CPU capability before entering their instruction leaves.
pub fn native_experts_available()->bool{true}
pub fn kq_supported(kind:Kind)->bool{matches!(kind,Kind::Q4K|Kind::Q5One|Kind::Q8Zero)}
pub fn iq_supported(kind:Kind)->bool{matches!(kind.original_id(),16|17|18|21|22)}
pub fn cpu_avx2_ok()->bool{super::rust_simd::avx2_ok()}
pub fn cpu_avx512_ok()->bool{super::rust_simd::avx512_ok()}

/// Original explicit KQ gate/up entry, independent of STRATA_KQ256.
pub fn kq_gu_rows(f:&NativeFormat,blob:&[u8],act:&[&NativeActivation],out:&mut[&mut[f32]],r0:usize,r1:usize)->Result<()>{
 f.validate()?;if !kq_supported(f.gu)||blob.len()!=f.bytes||act.is_empty()||act.len()>i32::MAX as usize||act.len()!=out.len()||r0>r1||r1>f.n_ff||out.iter().any(|o|o.len()!=f.n_ff){return Err(Error::Shape);}for a in act{a.check(f.gu,f.n_embd)?;}if !super::rust_simd::avx2_ok(){return Err(Error::Unsupported);}
 /* SAFETY: module header; avx2_ok() checked above; f.validate() pinned the geometry and blob.len()==f.bytes. */unsafe{for base in (0..act.len()).step_by(8){let act=&act[base..(base+8).min(act.len())];for r in r0..r1{let mut g=[0.0;8];let mut u=g;for(role,values)in [(0,&mut g),(f.up_offset,&mut u)]{let row=&blob[role+r*f.gu_row..role+(r+1)*f.gu_row];match f.gu{Kind::Q4K=>{let mut a:[&[Q8K];8]=[&[];8];for t in 0..act.len(){a[t]=std::slice::from_raw_parts(act[t].raw().as_ptr().cast(),f.n_embd/256);}super::rust_kq::q4_k_dot(row,&a[..act.len()],&mut values[..act.len()]);},Kind::Q5One=>{let mut a:[&[Q8One];8]=[&[];8];for t in 0..act.len(){a[t]=std::slice::from_raw_parts(act[t].raw().as_ptr().cast(),f.n_embd/32);}super::rust_kq::q5_one_dot(row,&a[..act.len()],&mut values[..act.len()]);},Kind::Q8Zero=>{let mut a:[&[Q8Zero];8]=[&[];8];for t in 0..act.len(){a[t]=std::slice::from_raw_parts(act[t].raw().as_ptr().cast(),f.n_embd/32);}super::rust_kq::q8_zero_dot(row,&a[..act.len()],&mut values[..act.len()]);},_=>unreachable!()}}for t in 0..act.len(){out[base+t][r]=super::rust_simd::silu(g[t],u[t]);}}}}Ok(())
}

/// Original q2_rows_any dispatch on a genuine initialized Planar activation.
pub fn q2_rows(weights:&[u8],width:usize,act:&[&super::rust_legacy::PlanarActivation],out:&mut[&mut[f32]],r0:usize,r1:usize)->Result<()>{
 if width==0||width>super::H||act.is_empty()||act.len()>8||act.len()!=out.len()||r0>r1{return Err(Error::Shape);}let stride=Kind::Q2Zero.row_bytes(width)?;if weights.len()%stride!=0||r1>weights.len()/stride||out.iter().any(|o|o.len()!=weights.len()/stride)||act.iter().any(|a|a.0.nchunks!= (width/32)as i32){return Err(Error::Shape);}if !super::rust_simd::avx2_ok()||super::rust_simd::avx512_ok()&&!super::rust_simd::dq_ok(){return Err(Error::Unsupported);}
 let empty=super::rust_types::ActQ::default();let mut a=[&empty;8];for t in 0..act.len(){a[t]=&act[t].0;}let mut values=[0.0;8];/* SAFETY: avx2_ok() (+dq_ok() if avx512_ok()) checked above; rows are `stride = width/64*18 <= 720` bytes (width <= H) and act.len() <= 8 (see rust_q2 bounds). */unsafe{for r in r0..r1{let row=&weights[r*stride..(r+1)*stride];if super::rust_simd::avx512_ok(){super::rust_q2::dot512(row,&a[..act.len()],&mut values[..act.len()]);}else{super::rust_q2::dot256(row,&a[..act.len()],&mut values[..act.len()]);}for t in 0..act.len(){out[t][r]=values[t];}}}Ok(())
}
