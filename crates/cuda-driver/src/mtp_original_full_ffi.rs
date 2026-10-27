//! Private fixed-symbol ABI for literal Original MTP ring/tail assets.
//! No arbitrary entry, public pointer, or stream ownership escapes this module.
use crate::{Error, Result, combine};
use std::ffi::{CStr, c_void};
pub(crate) enum Arg {
    U64(u64),
    I32(i32),
    I64(i64),
    F32(f32),
    Words3([u64;3]),
    GrMulti(Box<[u64;114]>),
    Params(crate::SamplerParams),
}
pub(crate) struct Arguments {
    values: Box<[Arg]>,
    pointers: Vec<*mut c_void>,
}
impl Arguments {
    pub(crate) fn metadata_bytes(&self)->usize{
        std::mem::size_of::<Self>()+self.values.len()*std::mem::size_of::<Arg>()+self.pointers.capacity()*std::mem::size_of::<*mut c_void>()
        +self.values.iter().map(|a|if matches!(a,Arg::GrMulti(_)){114*8}else{0}).sum::<usize>()
    }

    pub(crate) fn new(values: Vec<Arg>) -> Result<Self> {
        let mut pointers = Vec::new();
        pointers
            .try_reserve_exact(values.len())
            .map_err(|_| Error::HostAllocation)?;
        Ok(Self {
            values: values.into_boxed_slice(),
            pointers,
        })
    }
}
#[repr(C)]
pub(crate) struct Copy2D {src_x:usize,src_y:usize,src_type:u32,src_host:*const c_void,src_dev:u64,src_array:*mut c_void,src_pitch:usize,dst_x:usize,dst_y:usize,dst_type:u32,dst_host:*mut c_void,dst_dev:u64,dst_array:*mut c_void,dst_pitch:usize,width:usize,height:usize}
// Must stay bit-identical to CUDA_MEMCPY2D (LP64): the driver reads it through a raw pointer in `copy2d`.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<Copy2D>() == 128 && std::mem::align_of::<Copy2D>() == 8);
    assert!(std::mem::offset_of!(Copy2D, src_type) == 16 && std::mem::offset_of!(Copy2D, src_host) == 24);
    assert!(std::mem::offset_of!(Copy2D, src_dev) == 32 && std::mem::offset_of!(Copy2D, src_pitch) == 48);
    assert!(std::mem::offset_of!(Copy2D, dst_type) == 72 && std::mem::offset_of!(Copy2D, dst_host) == 80);
    assert!(std::mem::offset_of!(Copy2D, dst_dev) == 88 && std::mem::offset_of!(Copy2D, dst_pitch) == 104);
    assert!(std::mem::offset_of!(Copy2D, width) == 112 && std::mem::offset_of!(Copy2D, height) == 120);
};
impl Copy2D{pub(crate) fn q_split(src:u64,dst:u64)->Self{Self{src_x:0,src_y:0,src_type:2,src_host:std::ptr::null(),src_dev:src,src_array:std::ptr::null_mut(),src_pitch:512*4,dst_x:0,dst_y:0,dst_type:2,dst_host:std::ptr::null_mut(),dst_dev:dst,dst_array:std::ptr::null_mut(),dst_pitch:256*4,width:256*4,height:24}}}
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
mod enabled {
    use super::*;
    type Load = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
    type Function = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const libc::c_char) -> i32;
    type FunctionAttr = unsafe extern "C" fn(*mut c_void,i32,i32)->i32;
    type Unload = unsafe extern "C" fn(*mut c_void) -> i32;
    type CopySync = unsafe extern "C" fn(u64,u64,usize)->i32;
    type StreamSync = unsafe extern "C" fn(*mut c_void)->i32;
    type Copy = unsafe extern "C" fn(u64,u64,usize,*mut c_void)->i32;
    type C2D = unsafe extern "C" fn(*const Copy2D,*mut c_void)->i32;
    type Memset = unsafe extern "C" fn(u64,u8,usize)->i32;
    type H2D = unsafe extern "C" fn(u64,*const c_void,usize,*mut c_void)->i32;
    type Device = unsafe extern "C" fn(*mut i32) -> i32;
    type Attr = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
    type Launch = unsafe extern "C" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32;
    struct Library(*mut c_void);
    impl Drop for Library {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: self.0 is the non-null handle returned by this type's own dlopen; it is closed exactly once, here.
                unsafe {
                    libc::dlclose(self.0);
                }
            }
        }
    }
    fn check(op: &'static str, code: i32) -> Result<()> {
        if code == 0 {
            Ok(())
        } else {
            Err(Error::Driver {
                operation: op,
                code,
            })
        }
    }
    macro_rules! sym {
        ($l:ident,$n:literal,$t:ty) => {{
            // SAFETY: the handle is a live dlopen handle and the symbol name is a NUL-terminated literal; null is rejected right below.
            let p = unsafe { libc::dlsym($l.0, $n.as_ptr()) };
            if p.is_null() {
                return Err(Error::MissingSymbol($n.to_str().expect("static ABI")));
            }
            // SAFETY: p is the non-null address of the named libcuda export and the target type is that export's C signature
            // (a plain pointer-sized fn pointer on 64-bit Linux, the only target this module is compiled for).
            unsafe { std::mem::transmute::<*mut c_void, $t>(p) }
        }};
    }
    pub(crate) struct Module {
        library: Option<Library>,
        module: Option<usize>,
        functions: Vec<usize>,
        launch: Launch,
        unload: Unload,
        copy: Copy,
        copy_sync:CopySync,
        stream_sync:StreamSync,
        h2d: H2D,
        memset:Memset,
        c2d:C2D,
        attr: FunctionAttr,
    }
    impl Module {
        pub(crate) fn metadata_bytes(&self)->usize{std::mem::size_of::<Self>()+self.functions.capacity()*std::mem::size_of::<usize>()+std::mem::size_of::<Library>()}
        pub(crate) fn load(ptx: &'static [u8], entries: &'static [&'static CStr]) -> Result<Self> {
            if ptx.windows(8).any(|w| w == b"UNSEALED") || ptx.last() != Some(&0) {
                return Err(Error::UnsupportedQwenOperation);
            }
            // SAFETY: NUL-terminated literal name; the returned handle is owned by `Library` (dlclose on Drop) and null-checked next.
            let l = Library(unsafe {
                libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
            });
            if l.0.is_null() {
                return Err(Error::LibraryUnavailable);
            }
            let load = sym!(l, c"cuModuleLoadData", Load);
            let get = sym!(l, c"cuModuleGetFunction", Function);
            let dev = sym!(l, c"cuCtxGetDevice", Device);
            let attr = sym!(l, c"cuDeviceGetAttribute", Attr);
            let mut device = 0;
            // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
            // `Context::enter` (module load / geometry probes are never called without it).
            check("cuCtxGetDevice", unsafe { dev(&mut device) })?;
            let mut major = 0;
            let mut shared = 0;
            // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
            // `Context::enter` (module load / geometry probes are never called without it).
            check("cuDeviceGetAttribute", unsafe {
                attr(&mut major, 75, device)
            })?;
            // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
            // `Context::enter` (module load / geometry probes are never called without it).
            check("cuDeviceGetAttribute", unsafe {
                attr(&mut shared, 8, device)
            })?;
            if !crate::arch_ptx::cc_major_ok(major) || shared < 45584 {
                return Err(Error::UnsupportedQwenOperation);
            }
            let mut owner = Self {
                launch: sym!(l, c"cuLaunchKernel", Launch),
                unload: sym!(l, c"cuModuleUnload", Unload),
                copy: sym!(l,c"cuMemcpyAsync",Copy),
                copy_sync:sym!(l,c"cuMemcpy",CopySync),
                stream_sync:sym!(l,c"cuStreamSynchronize",StreamSync),
                h2d: sym!(l,c"cuMemcpyHtoDAsync_v2",H2D),
                memset:sym!(l,c"cuMemsetD8_v2",Memset),
                c2d:sym!(l,c"cuMemcpy2DAsync_v2",C2D),
                attr: sym!(l,c"cuFuncSetAttribute",FunctionAttr),
                library: Some(l),
                module: None,
                functions: Vec::new(),
            };
            owner
                .functions
                .try_reserve_exact(entries.len())
                .map_err(|_| Error::HostAllocation)?;
            let result = (|| {
                let mut m = std::ptr::null_mut();
                // SAFETY: arch_ptx::image yields the 'static, NUL-terminated PTX (NUL checked at entry; sm86 companions come from
                // sealed_ptx::pinned which re-checks it); `m` is a valid out-pointer and the driver is done with the image on return.
                check("cuModuleLoadData", unsafe {
                    load(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast())
                })?;
                if m.is_null() {
                    return Err(Error::InvalidDriverValue("cuModuleLoadData"));
                }
                owner.module = Some(m as usize);
                for n in entries {
                    let mut f = std::ptr::null_mut();
                    // SAFETY: the module handle was loaded just above and is still owned by `owner`; the entry name is a 'static
                    // NUL-terminated literal; the function out-pointer is valid.
                    check("cuModuleGetFunction", unsafe { get(&mut f, m, n.as_ptr()) })?;
                    if f.is_null() {
                        return Err(Error::InvalidDriverValue("cuModuleGetFunction"));
                    }
                    owner.functions.push(f as usize);
                }
                Ok(())
            })();
            if let Err(e) = result {
                return combine(Err(e), owner.close());
            }
            Ok(owner)
        }
        // Literal down_chunk geometry: sm75 uses1280, others2560; preVolta
        // uses actual per-block shared capacity rather than opt-in promise.
        pub(crate) fn configure_gr(&self)->Result<(usize,usize)> {
            let l=self.library.as_ref().ok_or(Error::ContextPoisoned)?;
            let device=sym!(l,c"cuCtxGetDevice",Device);let attr=sym!(l,c"cuDeviceGetAttribute",Attr);
            // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
            // `Context::enter` (module load / geometry probes are never called without it).
            let mut d=0;check("cuCtxGetDevice",unsafe{device(&mut d)})?;
            let mut optin=0;let mut major=0;let mut minor=0;let mut per_block=0;
            for (value,key) in [(&mut optin,97),(&mut major,75),(&mut minor,76),(&mut per_block,8)]{
                // SAFETY: valid out-pointers to live locals; the owning context is current because the caller runs inside
                // `Context::enter` (module load / geometry probes are never called without it).
                check("cuDeviceGetAttribute(GR)",unsafe{attr(value,key,d)})?;
            }
            let tile=if major*10+minor==75{1280}else{2560};
            let usable=if major>=7&&optin>0{optin}else{per_block};
            if usable<=0{return Err(Error::InvalidDriverValue("Original GR shared geometry"));}
            // Original sets both down-kernel attributes once, before launches.
            for (index,want) in [(if tile==1280{4}else{5},8*tile*4),(2,2*8*1280*4)]{
                let want=if optin>0{want.min(optin as usize)}else{want};
                let function=*self.functions.get(index).ok_or(Error::UnsupportedQwenOperation)?;
                // SAFETY: the function handle belongs to this live module and the context is current (caller holds `Context::enter`);
                // attribute id and value are plain integers.
                check("cuFuncSetAttribute",unsafe{(self.attr)(function as *mut c_void,8,want as i32)})?;
            }
            Ok((usable as usize,tile))
        }
        pub(crate) fn launch(
            &self,
            index: usize,
            grid: [u32; 3],
            block: [u32;3],
            shared: u32,
            stream: usize,
            args: &mut Arguments,
        ) -> Result<()> {
            if grid.contains(&0)
                || !(matches!(block,[32,4,1]|[32,8,1]) || block[1..]==[1,1] && (block[0]==1 || block[0]<=1024 && block[0]%32==0))
                || shared>131072
                || stream == 0
            {
                return Err(Error::InvalidQwenShape);
            }
            let f = *self
                .functions
                .get(index)
                .ok_or(Error::UnsupportedQwenOperation)?;
            args.pointers.clear();
            for v in &mut args.values {
                args.pointers.push(match v {
                    Arg::U64(x) => (x as *mut u64).cast(),
                    Arg::I32(x) => (x as *mut i32).cast(),
                    Arg::I64(x) => (x as *mut i64).cast(),
                    Arg::F32(x) => (x as *mut f32).cast(),
                    Arg::Words3(x) => x.as_mut_ptr().cast(),
                    Arg::GrMulti(x) => x.as_mut_ptr().cast(),
                    Arg::Params(x) => (x as *mut crate::SamplerParams).cast(),
                });
            }
            // SAFETY: the function belongs to the module this owner still holds (unloaded only by close_inner/Drop); `stream` is a
            // handle of a live stream owner that is synchronized before it is destroyed; every pointer in `pointers` was rebuilt
            // just above to point into the boxed, never-resized argument storage with the size/type the kernel's .param declares;
            // the driver copies the parameter bytes during this call (also under stream capture), so the storage need not
            // outlive it. Argument/PTX parameter agreement is a producer contract checked by the GPU parity tests, not here.
            check("cuLaunchKernel", unsafe {
                (self.launch)(
                    f as *mut c_void,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared,
                    stream as *mut c_void,
                    args.pointers.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        }
        // Addresses are derived only by this producer from actual whole owners.
        pub(crate) fn copy(&self,dst:u64,src:u64,n:usize,stream:usize)->Result<()> {
            if n==0 || stream==0 || dst==0 || src==0 { return Err(Error::InvalidSize); }
            // SAFETY: dst/src are device or mapped-host (UVA) addresses the producer derived from whole owners with checked extents
            // (checked_subspan / MappedOwner::address); n > 0 and the stream is non-zero. The copy is asynchronous: both owners
            // must outlive the stream drain (graph resources / Context::synchronize on every close path).
            check("cuMemcpyAsync",unsafe{(self.copy)(dst,src,n,stream as *mut c_void)})
        }
        // SAFETY: same address provenance as `copy`; n > 0. cuMemcpy returns after completion only for device->host destinations;
        // a device->device copy is merely ordered on the legacy default stream (callers: mtp_original_full_round.rs).
        pub(crate) fn copy_sync(&self,dst:u64,src:u64,n:usize)->Result<()>{if dst==0||src==0||n==0{return Err(Error::InvalidSize);}check("cuMemcpy",unsafe{(self.copy_sync)(dst,src,n)})}
        // SAFETY: stream handle 0 is the legacy default stream, which `copy_sync` (cuMemcpy) uses; synchronizing it returns once every earlier
        // legacy-stream operation (the D2D copies) has completed, and it does NOT wait for work queued on non-blocking streams (a pending
        // verifier commit), unlike cuCtxSynchronize. After it returns, a launch on a non-blocking stream is ordered after the copies by the host.
        pub(crate) fn fence_legacy_stream(&self)->Result<()>{check("cuStreamSynchronize",unsafe{(self.stream_sync)(std::ptr::null_mut())})}
        // SAFETY: dst/n describe a device range the caller validated against a whole owner. cuMemsetD8_v2 is ordered on the legacy
        // default stream but asynchronous with respect to the host; its only caller (FullOwned::new_internal) fences it.
        pub(crate) fn zero(&self,dst:u64,n:usize)->Result<()>{if dst==0||n==0{return Err(Error::InvalidSize);}check("cuMemsetD8_v2",unsafe{(self.memset)(dst,0,n)})}
        // SAFETY: `descriptor` is a #[repr(C)] CUDA_MEMCPY2D (layout asserted at compile time above) read by the driver during
        // this call only; its src/dst are device addresses of live whole owners sized for pitch*height (see the q_split test).
        pub(crate) fn copy2d(&self,descriptor:&Copy2D,stream:usize)->Result<()>{if stream==0{return Err(Error::InvalidQwenShape);}check("cuMemcpy2DAsync_v2",unsafe{(self.c2d)(descriptor,stream as *mut c_void)})}
        pub(crate) fn copy_host(&self,dst:u64,source:&[u8],stream:usize)->Result<()> {
            if dst==0||source.is_empty()||stream==0{return Err(Error::InvalidSize);}
            // SAFETY: `source` is a live slice for the whole call and `dst` a checked device address. A pageable source is staged by the
            // driver before return; callers additionally retain the bytes (OriginalMtpScalarPrefill::pending_host) until the stream is
            // drained, so even a pinned-source (fully asynchronous) copy would read valid memory.
            check("cuMemcpyHtoDAsync_v2",unsafe{(self.h2d)(dst,source.as_ptr().cast(),source.len(),stream as *mut c_void)})
        }
        pub(crate) fn close(mut self) -> Result<()> {
            self.close_inner()
        }
        fn close_inner(&mut self) -> Result<()> {
            if let Some(m) = self.module.take() {
                // SAFETY: the handle was loaded by this owner and is taken (Option::take) so it is unloaded at most once; on failure the
                // library is forgotten so the stored fn pointers stay valid. Callers drain the stream first; unload is not a fence.
                let r = check("cuModuleUnload", unsafe { (self.unload)(m as *mut c_void) });
                if r.is_err()
                    && let Some(l) = self.library.take()
                {
                    std::mem::forget(l);
                }
                r
            } else {
                Ok(())
            }
        }
    }
    impl Drop for Module {
        fn drop(&mut self) {
            let _ = self.close_inner();
        }
    }
}
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
pub(crate) use enabled::Module;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct Module;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl Module {
    pub(crate) fn metadata_bytes(&self)->usize{std::mem::size_of::<Self>()}
    pub(crate) fn configure_gr(&self)->Result<(usize,usize)>{Err(Error::UnsupportedPlatform)}
    pub(crate) fn load(_: &'static [u8], _: &'static [&'static CStr]) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(
        &self,
        _: usize,
        _: [u32; 3],
        _: [u32;3],
        _: u32,
        _: usize,
        _: &mut Arguments,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy(&self,_:u64,_:u64,_:usize,_:usize)->Result<()> { Err(Error::UnsupportedPlatform) }
    pub(crate) fn copy_sync(&self,_:u64,_:u64,_:usize)->Result<()>{Err(Error::UnsupportedPlatform)}
    pub(crate) fn fence_legacy_stream(&self)->Result<()>{Err(Error::UnsupportedPlatform)}
    pub(crate) fn zero(&self,_:u64,_:usize)->Result<()>{Err(Error::UnsupportedPlatform)}
    pub(crate) fn copy2d(&self,_:&Copy2D,_:usize)->Result<()>{Err(Error::UnsupportedPlatform)}
    pub(crate) fn copy_host(&self,_dst:u64,_source:&[u8],_stream:usize)->Result<()> {Err(Error::UnsupportedPlatform)}
    pub(crate) fn close(self) -> Result<()> {
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    /// `copy2d` hands the driver a raw descriptor of fixed extents; the two owners it names (`TailLayout` roles
    /// 0 = qfull and 1 = qcur, both whole device owners) must cover the last byte it touches for every T.
    #[test]
    fn q_split_descriptor_stays_inside_both_tail_owners() {
        let d = Copy2D::q_split(0x1000, 0x2000_0000);
        assert!(d.width <= d.src_pitch && d.width <= d.dst_pitch);
        let src_end = (d.height - 1) * d.src_pitch + d.width;
        let dst_end = (d.height - 1) * d.dst_pitch + d.width;
        for t in 1..=8 {
            let layout = super::super::TailLayout::new(248_320, t, false).expect("tail layout");
            assert!(src_end <= layout.sizes[0], "T={t}: source span {src_end} > {}", layout.sizes[0]);
            assert!(dst_end <= layout.sizes[1], "T={t}: destination span {dst_end} > {}", layout.sizes[1]);
        }
        // device -> device through UVA addresses only: no host pointer or array may be smuggled in.
        assert_eq!((d.src_type, d.dst_type), (2, 2));
        assert!(d.src_host.is_null() && d.dst_host.is_null() && d.src_array.is_null() && d.dst_array.is_null());
        assert_eq!((d.src_x, d.src_y, d.dst_x, d.dst_y), (0, 0, 0, 0));
    }
}
