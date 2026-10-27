//! Closed unified CUDA copy ABI for actual private resident checkpoint/stage owners.
//! No public address/range API. All source owners remain borrowed until drain.
use crate::{Context,Error,NativeBatchWorkspace,Result,combine};
#[cfg(all(feature="cuda-driver",any(target_os = "linux", target_os = "windows"),target_pointer_width="64"))]
mod enabled {
 use super::*; use std::ffi::c_void;
 type Copy=unsafe extern "C" fn(u64,u64,usize,*mut c_void)->i32;
 pub(crate) struct Transfer{library:*mut c_void,copy:Copy}
 impl Transfer{
  pub(crate) fn new()->Result<Self>{
   // SAFETY: fixed libcuda ABI; no caller resolver or host pointer conversion. The handle is owned by `Transfer`
   // (closed in Drop, or on the missing-symbol path below).
   let library=unsafe{libc::dlopen(c"libcuda.so.1".as_ptr(),libc::RTLD_NOW|libc::RTLD_LOCAL)};
   if library.is_null(){return Err(Error::LibraryUnavailable)}
   // SAFETY: cuMemcpyAsync unified-address Linux64 signature.
   let p=unsafe{libc::dlsym(library,c"cuMemcpyAsync".as_ptr())};
   // SAFETY: `library` is the handle just opened and not yet shared; closed once on this error path.
   if p.is_null(){unsafe{libc::dlclose(library)};return Err(Error::MissingSymbol("cuMemcpyAsync"))}
   // SAFETY: `Copy` is the exact cuMemcpyAsync(dst, src, bytes, stream) signature.
   let copy=unsafe{std::mem::transmute::<*mut c_void,Copy>(p)};Ok(Self{library,copy})
  }
  pub(crate) fn copy<'ctx>(&self,c:&'ctx Context<'ctx>,w:&mut NativeBatchWorkspace<'ctx>,ranges:&[(u64,u64,usize)])->Result<()>{
   w.validate_context(c)?;if c.is_poisoned(){return Err(Error::ContextPoisoned)}
   // Private callers derive each address and checked byte extent from actual
   // initialized mapped/device owners; reject overflow and overlap prewrite.
   for(src,dst,n)in ranges{if *n==0||*src==0||*dst==0{return Err(Error::InvalidSize)}let se=src.checked_add(*n as u64).ok_or(Error::InvalidSize)?;let de=dst.checked_add(*n as u64).ok_or(Error::InvalidSize)?;if *src<de&&*dst<se{return Err(Error::OutputAliasesInput)}}
   let g=c.enter().map_err(|e|{w.mark_failed();c.poison();c.retain_driver();e})?;let b=w.blas()?;
   let op=(||->Result<()>{c.driver.api.synchronize()?;for(src,dst,n)in ranges{
    // SAFETY: actual checked owner extents, real Context and retained stream;
    // source/destination leases live through the final synchronize below.
    let code=unsafe{(self.copy)(*dst,*src,*n,b.stream() as *mut c_void)};if code!=0{return Err(Error::Driver{operation:"cuMemcpyAsync",code})}
   }Ok(())})();let sync=b.synchronize();let pop=g.finish();
   if op.is_err()||sync.is_err()||pop.is_err(){w.mark_failed();c.poison();c.retain_driver()}
   combine(combine(op,sync),pop)
  }
  /// `copy` for a caller that has already fenced every writer of the sources (a completed verifier commit event):
  /// the same stream-ordered copies and drain, without the context-wide synchronize first.
  pub(crate) fn copy_fenced<'ctx>(&self,c:&'ctx Context<'ctx>,w:&mut NativeBatchWorkspace<'ctx>,ranges:&[(u64,u64,usize)])->Result<()>{
   w.validate_context(c)?;if c.is_poisoned(){return Err(Error::ContextPoisoned)}
   for(src,dst,n)in ranges{if *n==0||*src==0||*dst==0{return Err(Error::InvalidSize)}let se=src.checked_add(*n as u64).ok_or(Error::InvalidSize)?;let de=dst.checked_add(*n as u64).ok_or(Error::InvalidSize)?;if *src<de&&*dst<se{return Err(Error::OutputAliasesInput)}}
   let g=c.enter().map_err(|e|{w.mark_failed();c.poison();c.retain_driver();e})?;let b=w.blas()?;
   let op=(||->Result<()>{for(src,dst,n)in ranges{
    // SAFETY: as `copy`; the caller's fence replaces the context synchronize.
    let code=unsafe{(self.copy)(*dst,*src,*n,b.stream() as *mut c_void)};if code!=0{return Err(Error::Driver{operation:"cuMemcpyAsync",code})}
   }Ok(())})();let sync=b.synchronize();let pop=g.finish();
   if op.is_err()||sync.is_err()||pop.is_err(){w.mark_failed();c.poison();c.retain_driver()}
   combine(combine(op,sync),pop)
  }
 }
 // SAFETY (Drop): `copy` is never called after drop; libcuda itself stays loaded (the driver holds its own reference), and
// every `Transfer::copy*` drains its stream before returning, so no enqueued copy outlives the dlclose.
impl Drop for Transfer{fn drop(&mut self){if !self.library.is_null(){unsafe{libc::dlclose(self.library)};self.library=std::ptr::null_mut();}}}
}
#[cfg(not(all(feature="cuda-driver",any(target_os = "linux", target_os = "windows"),target_pointer_width="64")))]
mod enabled{use super::*;pub(crate) struct Transfer;impl Transfer{pub(crate) fn new()->Result<Self>{Err(Error::LibraryUnavailable)}pub(crate) fn copy<'ctx>(&self,_:&'ctx Context<'ctx>,_:&mut NativeBatchWorkspace<'ctx>,_:&[(u64,u64,usize)])->Result<()>{Err(Error::LibraryUnavailable)}pub(crate) fn copy_fenced<'ctx>(&self,_:&'ctx Context<'ctx>,_:&mut NativeBatchWorkspace<'ctx>,_:&[(u64,u64,usize)])->Result<()>{Err(Error::LibraryUnavailable)}}}
pub(crate) use enabled::Transfer;
