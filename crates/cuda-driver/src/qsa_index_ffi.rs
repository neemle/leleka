//! Private fixed Original QSA entries. No stream/Blas ownership or public grid API.
use crate::{Error,Result,combine,ffi::BufferHandle};
use std::ffi::CStr;
pub(crate) enum Arg { Address(BufferHandle),I32(i32),I64(i64),U32(u32),F32(f32) }
enum Value { Address(u64),I32(i32),I64(i64),U32(u32),F32(f32) }
pub(crate) struct Arguments { values:Box<[Value]>, pointers:Vec<*mut std::ffi::c_void> }
impl Arguments {
    pub(crate) fn new(values:Vec<Arg>)->Result<Self> {
        let mut pointers=Vec::new();pointers.try_reserve_exact(values.len()).map_err(|_|Error::HostAllocation)?;
        let mut stored=Vec::new();stored.try_reserve_exact(values.len()).map_err(|_|Error::HostAllocation)?;
        stored.extend(values.into_iter().map(|a|match a{Arg::Address(h)=>Value::Address(h.qwen_address()),Arg::I32(v)=>Value::I32(v),Arg::I64(v)=>Value::I64(v),Arg::U32(v)=>Value::U32(v),Arg::F32(v)=>Value::F32(v)}));
        Ok(Self{values:stored.into_boxed_slice(),pointers})
    }
}
#[derive(Clone,Copy)]
pub(crate) enum Entry {First,Blocks,Tail,Rms, Rope,Split,Scan,ScoreScan,Round,Tc,ScoreTail,Topk,DecodeAppend,DecodeScores,DecodeRms,DecodeRope}
impl Entry {
    fn name(self)-> &'static CStr {match self {
        Self::First=>c"qsa_append_first",Self::Blocks=>c"qsa_append_blocks",Self::Tail=>c"qsa_append_tail",
        Self::Rms=>c"qsa_rms_rows",Self::Rope=>c"qsa_rope_rows",Self::Split=>c"qsa_split_q",
        Self::Round=>c"qsa_round_index_rows",Self::Scan=>c"qsa_index_scan",Self::ScoreScan=>c"qsa_score_scan",Self::Tc=>c"qsa_score_tc",
        Self::ScoreTail=>c"qsa_score_tail",Self::Topk=>c"qsa_topk_ref",Self::DecodeAppend=>c"qsa_decode_append",Self::DecodeScores=>c"qsa_decode_scores",Self::DecodeRms=>c"qsa_decode_rms",Self::DecodeRope=>c"qsa_decode_rope"}}
    fn index(self)->usize {self as usize}
}
#[derive(Clone,Copy)]
pub(crate) enum Launch { First,Blocks(u32),Tail,Rms(u32),Rope(u32),Split(u32),Scan(u32),ScoreScan(u32),Round(u32),Tc{t:u32,reach:u32},ScoreTail(u32),Topk(u32),DecodeAppend,DecodeScores,DecodeRms(u32),DecodeRope(u32) }
impl Launch {
    fn shape(self)->Result<(Entry,u32,u32,u32,u32)> {
        let (entry,x,y,threads,shared)=match self {
            Self::First=>(Entry::First,1,1,256,0),Self::Blocks(n)=>(Entry::Blocks,n,1,256,0),Self::Tail=>(Entry::Tail,3,1,128,0),
            Self::Rms(n)=>(Entry::Rms,n,1,256,0),Self::Rope(n)=>(Entry::Rope,n,1,32,0),Self::Split(n)=>(Entry::Split,n.div_ceil(256),1,256,0),
            Self::Round(n)=>(Entry::Round,n.div_ceil(256),1,256,0),Self::Scan(n)=>(Entry::Scan,n.div_ceil(256),1,256,0),Self::ScoreScan(n)=>(Entry::ScoreScan,n.div_ceil(256),1,256,0),
            Self::Tc{t,reach}=> {if !(1..=256).contains(&t)||reach==0||reach>65538{return Err(Error::InvalidQwenShape);} (Entry::Tc,reach.div_ceil(128),t.div_ceil(16),128,49920)},
            Self::ScoreTail(t)=>(Entry::ScoreTail,t,1,32,0),Self::Topk(t)=>(Entry::Topk,t,1,256,0),
            Self::DecodeRms(n)=>{if ![2,4,24].contains(&n){return Err(Error::InvalidQwenShape);}(Entry::DecodeRms,n,1,256,0)},
            Self::DecodeRope(n)=>{if ![2,4,24].contains(&n){return Err(Error::InvalidQwenShape);}(Entry::DecodeRope,1,n,128,0)},
            Self::DecodeAppend=>(Entry::DecodeAppend,1,1,256,0),Self::DecodeScores=>(Entry::DecodeScores,256,1,256,0),
        };if x==0||y==0{return Err(Error::InvalidQwenShape);}Ok((entry,x,y,threads,shared))
    }
}
#[cfg(all(feature="cuda-driver",target_os="linux",target_pointer_width="64"))]
mod enabled {
    use super::*;use libc::{c_int,c_uint,c_void};
    type Load=unsafe extern "C" fn(*mut *mut c_void,*const c_void)->c_int;
    type Function=unsafe extern "C" fn(*mut *mut c_void,*mut c_void,*const libc::c_char)->c_int;
    type Unload=unsafe extern "C" fn(*mut c_void)->c_int;
    type Attribute=unsafe extern "C" fn(*mut c_void,c_int,c_int)->c_int;
    type CurrentDevice=unsafe extern "C" fn(*mut c_int)->c_int;
    type DeviceAttribute=unsafe extern "C" fn(*mut c_int,c_int,c_int)->c_int;
    type Kernel=unsafe extern "C" fn(*mut c_void,c_uint,c_uint,c_uint,c_uint,c_uint,c_uint,c_uint,*mut c_void,*mut *mut c_void,*mut *mut c_void)->c_int;
    #[link(name="m")]
    unsafe extern "C" {fn powf(x:f32,y:f32)->f32;}
    pub(crate) fn theta()->f32 {
        // SAFETY: exact Original host libm powf, fixed finite arguments.
        unsafe {powf(10000000.0,-2.0/64.0)}
    }
    fn check(op:&'static str,code:c_int)->Result<()> {if code==0{Ok(())}else{Err(Error::Driver{operation:op,code})}}
    struct Library(*mut c_void);
    impl Drop for Library {fn drop(&mut self){ // SAFETY: real owned dlopen handle.
        unsafe {libc::dlclose(self.0);}}}
    macro_rules! symbol {($l:ident,$n:literal,$ty:ty)=>{{
        // SAFETY: fixed private Linux64 CUDA ABI name and signature.
        let p=unsafe{libc::dlsym($l.0,$n.as_ptr())};if p.is_null(){return Err(Error::MissingSymbol($n.to_str().expect("ASCII")));}
        unsafe{std::mem::transmute::<*mut c_void,$ty>(p)}
    }}}
    pub(crate) struct Module {library:Option<Library>,modules:[Option<usize>;4],functions:[usize;16],launch:Kernel,unload:Unload}
    impl Module {
        pub(crate) fn load(index:&'static[u8],select:&'static[u8],postops:&'static[u8],decode_postops:&'static[u8])->Result<Self> {
            if index.last()!=Some(&0)||select.last()!=Some(&0)||postops.last()!=Some(&0)||decode_postops.last()!=Some(&0){return Err(Error::InvalidSize);}
            // SAFETY: fixed CUDA library, owned reference.
            let ptr=unsafe{libc::dlopen(c"libcuda.so.1".as_ptr(),libc::RTLD_NOW|libc::RTLD_LOCAL)};
            if ptr.is_null(){return Err(Error::LibraryUnavailable);}let library=Library(ptr);
            let current=symbol!(library,c"cuCtxGetDevice",CurrentDevice);let device_attr=symbol!(library,c"cuDeviceGetAttribute",DeviceAttribute);
            let mut device=0;let mut major=0;
            // SAFETY: actual current Context device, fixed COMPUTE_CAPABILITY_MAJOR75.
            check("cuCtxGetDevice",unsafe{current(&mut device)})?;
            check("cuDeviceGetAttribute",unsafe{device_attr(&mut major,75,device)})?;
            if major<8{return Err(Error::UnsupportedProjection);}
            let load=symbol!(library,c"cuModuleLoadData",Load);let function=symbol!(library,c"cuModuleGetFunction",Function);
            let attr=symbol!(library,c"cuFuncSetAttribute",Attribute);
            let mut owner=Self{launch:symbol!(library,c"cuLaunchKernel",Kernel),unload:symbol!(library,c"cuModuleUnload",Unload),library:Some(library),modules:[None,None,None,None],functions:[0;16]};
            let operation=(||{
                for (i,asset) in [index,select,postops,decode_postops].into_iter().enumerate(){let mut m=std::ptr::null_mut();
                    // SAFETY: pinned NUL asset and valid current Context.
                    check("cuModuleLoadData",unsafe{load(&mut m,asset.as_ptr().cast())})?;
                    if m.is_null(){return Err(Error::InvalidDriverValue("cuModuleLoadData"));}owner.modules[i]=Some(m as usize);
                }
                for e in [Entry::First,Entry::Blocks,Entry::Tail,Entry::Rms,Entry::Rope,Entry::Split,Entry::Scan,Entry::ScoreScan,Entry::Round,Entry::Tc,Entry::ScoreTail,Entry::Topk,Entry::DecodeAppend,Entry::DecodeScores,Entry::DecodeRms,Entry::DecodeRope]{let mut f=std::ptr::null_mut();
                    let m=owner.modules[match e {Entry::DecodeRms|Entry::DecodeRope=>3,Entry::Rms|Entry::Rope|Entry::Split=>2,Entry::Tc|Entry::ScoreTail|Entry::Topk|Entry::DecodeScores=>1,_=>0}].ok_or(Error::ContextPoisoned)?;
                    // SAFETY: real module and fixed export name.
                    check("cuModuleGetFunction",unsafe{function(&mut f,m as *mut c_void,e.name().as_ptr())})?;
                    if f.is_null(){return Err(Error::InvalidDriverValue("cuModuleGetFunction"));}owner.functions[e.index()]=f as usize;
                }
                // SAFETY: actual ScoreTC function, Original fixed attr max dynamic shared8/49,920.
                check("cuFuncSetAttribute",unsafe{attr(owner.functions[Entry::Tc.index()] as *mut c_void,8,49920)})?;Ok(())
            })();if let Err(primary)=operation{return combine(Err(primary),owner.close());}Ok(owner)
        }
        pub(crate) fn launch(&self,shape:Launch,stream:usize,args:&mut Arguments)->Result<()> {
            if stream==0{return Err(Error::InvalidDriverValue("QSA stream"));}let(e,x,y,block,shared)=shape.shape()?;
            args.pointers.clear();for a in &mut args.values {args.pointers.push(match a{Value::Address(v)=>(v as *mut u64).cast(),Value::I32(v)=>(v as *mut i32).cast(),Value::I64(v)=>(v as *mut i64).cast(),Value::U32(v)=>(v as *mut u32).cast(),Value::F32(v)=>(v as *mut f32).cast()});}
            // SAFETY: closed fixed topology; boxed ABI fields and genuine owners retained until real drain.
            check("cuLaunchKernel",unsafe{(self.launch)(self.functions[e.index()] as *mut c_void,x,y,1,block,1,1,shared,stream as *mut c_void,args.pointers.as_mut_ptr(),std::ptr::null_mut())})
        }
        pub(crate) fn close(mut self)->Result<()> {self.close_inner()}
        fn close_inner(&mut self)->Result<()> {let mut result=Ok(());for m in &mut self.modules {if let Some(m)=m.take(){ // SAFETY: real owned module, after actual drain.
            result=combine(result,check("cuModuleUnload",unsafe{(self.unload)(m as *mut c_void)}));}}
            if result.is_err()&&let Some(l)=self.library.take(){std::mem::forget(l);}result}
    }
    impl Drop for Module {fn drop(&mut self){let _=self.close_inner();}}
}
#[cfg(all(feature="cuda-driver",target_os="linux",target_pointer_width="64"))]
pub(crate) use enabled::{Module,theta};
#[cfg(not(all(feature="cuda-driver",target_os="linux",target_pointer_width="64")))]
pub(crate) struct Module;
#[cfg(not(all(feature="cuda-driver",target_os="linux",target_pointer_width="64")))]
impl Module {
    pub(crate) fn load(_:&'static[u8],_:&'static[u8],_:&'static[u8],_:&'static[u8])->Result<Self>{Err(Error::UnsupportedPlatform)}
    pub(crate) fn launch(&self,_:Launch,_:usize,_:&mut Arguments)->Result<()>{Err(Error::UnsupportedPlatform)}
    pub(crate) fn close(self)->Result<()>{Ok(())}
}
#[cfg(not(all(feature="cuda-driver",target_os="linux",target_pointer_width="64")))]
pub(crate) fn theta()->f32 {0.0} // unsupported platform refuses before any producer.
