//! The CUDA-driver-backed `Api` of the private C ABI: the libcuda entry points as typed function pointers, and the
//! `KarArgument` launch arguments.
//! Built only with the `cuda-driver` feature on 64-bit Linux and Windows; `ffi.rs` declares stub types for every other
//! build.

use super::{
    BufferHandle, ContextHandle, Error, FixedOperation, FunctionHandle, GdnPrefillArguments, GrReadGuardArguments,
    HeadGreedyArguments, Iq3NativeIntegerArguments, LaunchArguments, MatvecArguments, MmqArguments, MmqFixupArguments,
    MmqOriginalGatherArguments, MmqOriginalSwigluArguments, MmqQuantArguments, MmqResidentArguments, ModuleHandle,
    ProjectionArguments, Q5ProjectionArguments, Q6ProjectionArguments, Q8QuantizeArguments, QsaSelectedArguments,
    Result, projection_entry, projection_ptx, validate_projection_ptx,
};
use libc::{c_int, c_uint, c_void};

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuDevicePtr = u64;
type Init = unsafe extern "C" fn(c_uint) -> CuResult;
type DriverGetVersion = unsafe extern "C" fn(*mut c_int) -> CuResult;
type DeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type ContextCreateV2 = unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
type ContextDestroyV2 = unsafe extern "C" fn(CuContext) -> CuResult;
type ContextPushCurrentV2 = unsafe extern "C" fn(CuContext) -> CuResult;
type ContextPopCurrentV2 = unsafe extern "C" fn(*mut CuContext) -> CuResult;
type ContextSynchronize = unsafe extern "C" fn() -> CuResult;
type StreamSynchronizeRaw = unsafe extern "C" fn(*mut c_void) -> CuResult;
type MemAllocV2 = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
type MemFreeV2 = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
type MemGetInfoV2 = unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult;
type MemcpyHtoDV2 = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type ModuleLoadData = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> CuResult;
type ModuleGetFunction = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const libc::c_char) -> CuResult;
type ModuleUnload = unsafe extern "C" fn(*mut c_void) -> CuResult;
type LaunchKernel = unsafe extern "C" fn(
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
) -> CuResult;
static FIXED_PTX: &[u8] = concat!(include_str!("../vector_add.ptx"), "\0").as_bytes();
static MATVEC_PTX: &[u8] = concat!(include_str!("../matvec.ptx"), "\0").as_bytes();
static Q5_K_PTX: &[u8] = concat!(include_str!("../q5_k_q8_1.ptx"), "\0").as_bytes();
static COMMON_QUANTIZER_PTX: &[u8] = concat!(include_str!("../q8_1_quantize.ptx"), "\0").as_bytes();
static Q6_K_PTX: &[u8] = concat!(include_str!("../q6_k_q8_1.ptx"), "\0").as_bytes();
type MemcpyDtoHV2 = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
type MemcpyDtoDV2 = unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult;
type MemsetD8V2 = unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult;

struct Library(*mut c_void);

pub(crate) struct Api {
    _library: Library,
    init: Init,
    version: DriverGetVersion,
    device: DeviceGet,
    create: ContextCreateV2,
    destroy: ContextDestroyV2,
    push: ContextPushCurrentV2,
    pop: ContextPopCurrentV2,
    synchronize: ContextSynchronize,
    stream_synchronize: StreamSynchronizeRaw,
    allocate: MemAllocV2,
    free: MemFreeV2,
    copy_from: MemcpyHtoDV2,
    copy_to: MemcpyDtoHV2,
    copy_moe_down: MemcpyDtoDV2,
    zero: MemsetD8V2,
    load_module: ModuleLoadData,
    get_function: ModuleGetFunction,
    unload_module: ModuleUnload,
    launch_kernel: LaunchKernel,
}
// Module/function/launch entries of the Strata-prefill GDN and native dequant modules.
#[cfg(target_arch = "x86_64")]
include!("../gdn_native_batch_ffi.rs");
// Module/function entries of the Strata-prefill MoE router / shared-expert module.
#[cfg(target_arch = "x86_64")]
include!("../moe_prefill_batch_ffi.rs");
// Module/function entries of the Original-Strata single-token fused GDN module.
#[cfg(target_arch = "x86_64")]
include!("../gdn_fused_t1_ffi.rs");
// Fixed names/signatures remain explicitly paired. This macro is not a
// caller-selected resolver; a missing symbol exits before initialization.
macro_rules! symbol {
    ($library:ident, $name:literal, $ty:ty) => {{
        // SAFETY: valid owned library handle and static C name.
        let address = unsafe { libc::dlsym($library.0, $name.as_ptr()) };
        if address.is_null() {
            return Err(Error::MissingSymbol($name.to_str().expect("static ASCII symbol")));
        }
        // SAFETY: the fixed ABI name is paired with its exact
        // documented signature. Linux64 supports dlsym function
        // addresses; no generic or caller-selected reinterpretation.
        unsafe { std::mem::transmute::<*mut c_void, $ty>(address) }
    }};
}
// Closed KAR level-decode ABI; kept in its own file, same module scope.
include!("../kar_decode_levels_ffi.rs");

mod library_drop;
#[allow(unused_imports)]
use library_drop::check;
mod api;
mod device_context_memory_copies;
mod library_load_fixed_operations;
mod matvec_projection_launches;
mod mmq_group_symbols;
mod mmq_original_group_launches;
mod mmq_resident_qsa_selected_launches;
use mmq_group_symbols::MMQ_ORIGINAL_GROUP_SYMBOLS;
