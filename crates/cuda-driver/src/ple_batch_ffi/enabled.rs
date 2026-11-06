//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;
use libc::{c_int, c_uint, c_void};
type Create = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type Destroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type SetStream = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type SetWorkspace = unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> c_int;
type SetMath = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type Gemm = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    c_int,
    *const c_void,
    c_int,
    c_int,
    *const c_void,
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
) -> c_int;
type StreamCreate = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
type ModuleLoad = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int;
type ModuleFunction =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const libc::c_char) -> c_int;
type Launch = unsafe extern "C" fn(
    *mut c_void,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;
use crate::launch_ex::{FuncSetAttribute, LaunchAttribute, LaunchConfig, LaunchEx};
struct Library(*mut c_void);
macro_rules! symbol {
    ($l:ident,$name:literal,$ty:ty) => {{
        // SAFETY: private fixed symbol/signature; not a caller resolver.
        let p = unsafe { libc::dlsym($l.0, $name.as_ptr()) };
        if p.is_null() {
            return Err(Error::MissingSymbol(
                $name.to_str().expect("static ASCII ABI"),
            ));
        }
        // SAFETY: exact Linux64 ABI paired with the static name above.
        unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
    }};
}
pub(crate) struct Blas {
    _driver: Option<Library>,
    _vendor: Option<Library>,
    handle: Option<usize>,
    stream: Option<usize>,
    destroy: Destroy,
    stream_destroy: Destroy,
    sync: Destroy,
    gemm: Gemm,
}

pub(crate) struct KernelModule {
    _library: Option<Library>,
    module: Option<usize>,
    functions: Vec<usize>,
    launch: Launch,
    unload: Destroy,
}

#[path = "enabled/impl_library.rs"]
mod impl_library;
#[allow(unused_imports)]
use impl_library::check;
#[path = "enabled/impl_blas.rs"]
mod impl_blas;
#[path = "enabled/impl_blas_2.rs"]
mod impl_blas_2;
