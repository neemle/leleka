//! Private audited C ABI boundary. No host or device pointers are exported.
//! Behavior references: CUDA Driver API archive 13.0.1 context management,
//! memory management, and api-sync-behavior.html. Exact create/pointer ABI was
//! checked against the official pinned CUDA 13.0.88 cuda.h (line 25633 declares
//! cuCtxCreate_v2 with THREE arguments; line 90 maps today's cuCtxCreate alias
//! to cuCtxCreate_v4; line 274 defines the 64-bit CUdeviceptr). This header is
//! verification evidence only and is not a production dependency. Do not infer
//! a fixed export ABI from the newer alias.

use crate::{DenseFormat, Error, FixedOperation, ProjectionKind, Result, RoutedFormat};
#[path = "mmq_original_enqueue_ffi.rs"]
pub(crate) mod original_enqueue;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ContextHandle(usize);
#[cfg(all(
    test,
    not(all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    ))
))]
impl ContextHandle {
    pub(super) fn synthetic(address: usize) -> Self {
        Self(address)
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct BufferHandle(u64);

impl BufferHandle {
    /// Only the closed registered-bank owner supplies this actual CUDA alias.
    /// It is a nonowning handle; the caller retains that bank through the drain.
    pub(crate) fn registered_bank_alias(address: u64, bytes: usize) -> Result<Self> {
        let handle = Self(address);
        handle.validate_projection_extent(bytes, 16)?;
        Ok(handle)
    }
    pub(crate) fn checked_subspan(
        self,
        allocation: usize,
        offset: usize,
        bytes: usize,
    ) -> Result<Self> {
        self.validate_extent(allocation)?;
        if bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > allocation) {
            return Err(Error::InvalidSize);
        }
        let address = self
            .0
            .checked_add(u64::try_from(offset).map_err(|_| Error::InvalidSize)?)
            .ok_or(Error::InvalidSize)?;
        let result = Self(address);
        result.validate_extent(bytes)?;
        Ok(result)
    }
    pub(super) fn qwen_address(self) -> u64 {
        self.0
    }
    pub(crate) fn validate_extent(self, bytes: usize) -> Result<()> {
        let bytes = u64::try_from(bytes).map_err(|_| Error::InvalidMatvecShape)?;
        if self.0 == 0 || bytes == 0 || self.0.checked_add(bytes).is_none() {
            return Err(Error::InvalidMatvecShape);
        }
        Ok(())
    }
    pub(crate) fn validate_projection_extent(self, bytes: usize, alignment: u64) -> Result<()> {
        let bytes = u64::try_from(bytes).map_err(|_| Error::InvalidProjectionShape)?;
        if self.0 == 0
            || bytes == 0
            || !self.0.is_multiple_of(alignment)
            || self.0.checked_add(bytes).is_none()
        {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }
    // Admission validates both extents before this half-open range comparison.
    pub(crate) fn overlaps(self, bytes: usize, other: Self, other_bytes: usize) -> bool {
        self.0 < other.0.saturating_add(other_bytes as u64)
            && other.0 < self.0.saturating_add(bytes as u64)
    }
    // A pointer `offset` bytes into an allocation the facade already admitted whole (experimental attention
    // scratch: three partial buffers share one allocation). Overflow refuses.
    pub(super) fn experimental_offset(self, offset: u64) -> Result<Self> {
        Ok(Self(
            self.0
                .checked_add(offset)
                .ok_or(Error::InvalidProjectionShape)?,
        ))
    }
    pub(super) fn moe_group_column(self, total: usize, index: usize) -> Result<Self> {
        if !(1..=64).contains(&total) || index >= total {
            return Err(Error::InvalidProjectionShape);
        }
        self.validate_projection_extent(total * 2560, 4)?;
        let offset = u64::try_from(index * 2560).map_err(|_| Error::InvalidProjectionShape)?;
        Ok(Self(
            self.0
                .checked_add(offset)
                .ok_or(Error::InvalidProjectionShape)?,
        ))
    }
    pub(super) fn moe_group_down_column(self, total: usize, index: usize) -> Result<Self> {
        if !(1..=64).contains(&total) || index >= total {
            return Err(Error::InvalidProjectionShape);
        }
        self.validate_projection_extent(total * 10240, 4)?;
        Ok(Self(
            self.0
                .checked_add((index * 10240) as u64)
                .ok_or(Error::InvalidProjectionShape)?,
        ))
    }
    // The only admitted interior address is one of ten fixed MoE Down slots.
    pub(crate) fn moe_down_slot(self, slot: u32) -> Result<Self> {
        if slot >= 10 {
            return Err(Error::InvalidQwenShape);
        }
        self.validate_projection_extent(102_400, 4)?;
        let offset = u64::from(slot)
            .checked_mul(10_240)
            .ok_or(Error::InvalidQwenShape)?;
        let address = self.0.checked_add(offset).ok_or(Error::InvalidQwenShape)?;
        let end = address.checked_add(10_240).ok_or(Error::InvalidQwenShape)?;
        if end > self.0.checked_add(102_400).ok_or(Error::InvalidQwenShape)? {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Self(address))
    }
    #[cfg(test)]
    pub(crate) fn synthetic(address: u64) -> Self {
        Self(address)
    }
}

// Only genuine frozen producer artifacts may populate this closed map. No
// placeholder PTX or success stand-in is embedded for an unavailable format.
fn projection_ptx(kind: ProjectionKind) -> Option<&'static [u8]> {
    match kind {
        // Root-delivered STRA-146 frozen artifact341abbd0; independent
        // installed-Driver proof precedes this bounded public composition.
        ProjectionKind::Dense(DenseFormat::Q8_0) => {
            Some(concat!(include_str!("q8_0_q8_1.ptx"), "\0").as_bytes())
        }
        // Source-qualified STRA-154 Q4_K dense artifact; its independent
        // qualification receipt is 017f1d90. Keep the original dense entry.
        ProjectionKind::Dense(DenseFormat::Q4_K) => {
            Some(concat!(include_str!("q4_k_q8_1.ptx"), "\0").as_bytes())
        }
        // Root-delivered STRA-148 frozen routed artifact f9c10814; its
        // standalone installed-Driver proof is distinct from composition.
        ProjectionKind::Routed(RoutedFormat::IQ3_XXS) => {
            Some(concat!(include_str!("iq3_xxs_q8_1.ptx"), "\0").as_bytes())
        }
        // Root-delivered STRA-149 frozen routed artifact
        // 94f798c00813c2fb860b4bf77be9225767d408955e3421330ac34a4ebd43978f.
        ProjectionKind::Routed(RoutedFormat::IQ3_S) => {
            Some(concat!(include_str!("iq3_s_q8_1.ptx"), "\0").as_bytes())
        }
        // Root-delivered STRA-150 frozen routed artifact a31e653d.
        ProjectionKind::Routed(RoutedFormat::IQ2_S) => {
            Some(concat!(include_str!("iq2_s_q8_1.ptx"), "\0").as_bytes())
        }
        // Root-delivered STRA-151 frozen paired IQ4_NL artifact 189b02ce.
        // One module contains the separately named dense and routed entries.
        ProjectionKind::Dense(DenseFormat::IQ4_NL)
        | ProjectionKind::Routed(RoutedFormat::IQ4_NL) => {
            Some(concat!(include_str!("iq4_nl_q8_1.ptx"), "\0").as_bytes())
        }
        // Root-delivered STRA-152 frozen paired IQ4_XS artifact 2c853bad.
        // Its dense and routed entries share one isolated cache module.
        ProjectionKind::Dense(DenseFormat::IQ4_XS)
        | ProjectionKind::Routed(RoutedFormat::IQ4_XS) => {
            Some(concat!(include_str!("iq4_xs_q8_1.ptx"), "\0").as_bytes())
        }
        // STRA-153 qualified the routed Q2_0 artifact independently (exact
        // producer source SHA-256: 8e81dbbaa76d8516476339c168f1d9c172341a78ccecda08714a13a5687e3b6e).
        // This fixed arm only composes that frozen asset; public GPU parity is
        // still a separate STRA-154 acceptance gate.
        ProjectionKind::Routed(RoutedFormat::Q2_0) => {
            Some(concat!(include_str!("q2_0_q8_1.ptx"), "\0").as_bytes())
        }
    }
}
#[cfg(any(
    test,
    all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    )
))]
fn validate_projection_ptx(bytes: &[u8]) -> Result<()> {
    // Installed Driver JIT rejects non-ASCII comment bytes even when ptxas
    // accepts them. This guard covers only the new closed asset family.
    if !bytes.is_ascii() {
        return Err(Error::InvalidDriverValue("fixed PTX encoding"));
    }
    Ok(())
}
pub(crate) fn projection_available(kind: ProjectionKind) -> bool {
    projection_ptx(kind).is_some()
}
fn projection_entry(kind: ProjectionKind) -> &'static std::ffi::CStr {
    match kind {
        ProjectionKind::Dense(DenseFormat::Q8_0) => c"leleka_q8_0_q8_1_dense",
        ProjectionKind::Dense(DenseFormat::Q4_K) => c"leleka_q4_k_q8_1_dense",
        ProjectionKind::Routed(RoutedFormat::IQ3_XXS) => c"leleka_iq3_xxs_q8_1_routed",
        ProjectionKind::Routed(RoutedFormat::IQ3_S) => c"leleka_iq3_s_q8_1_routed",
        ProjectionKind::Routed(RoutedFormat::IQ2_S) => c"leleka_iq2_s_q8_1_routed",
        ProjectionKind::Dense(DenseFormat::IQ4_NL) => c"leleka_iq4_nl_q8_1_dense",
        ProjectionKind::Routed(RoutedFormat::IQ4_NL) => c"leleka_iq4_nl_q8_1_routed",
        ProjectionKind::Dense(DenseFormat::IQ4_XS) => c"leleka_iq4_xs_q8_1_dense",
        ProjectionKind::Routed(RoutedFormat::IQ4_XS) => c"leleka_iq4_xs_q8_1_routed",
        ProjectionKind::Routed(RoutedFormat::Q2_0) => c"leleka_q2_0_q8_1_routed",
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ModuleHandle(usize);
#[cfg(any(
    test,
    all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    )
))]
impl ModuleHandle {
    pub(super) fn qwen_success(address: usize) -> Result<Self> {
        if address == 0 {
            Err(Error::InvalidDriverValue("cuModuleLoadData"))
        } else {
            Ok(Self(address))
        }
    }
}
#[cfg(test)]
impl ModuleHandle {
    pub(super) fn synthetic(address: usize) -> Self {
        Self(address)
    }
}
#[derive(Clone, Copy)]
pub(crate) struct FunctionHandle(usize);
#[cfg(any(
    test,
    all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    )
))]
impl FunctionHandle {
    pub(super) fn qwen_success(address: usize) -> Result<Self> {
        if address == 0 {
            Err(Error::InvalidDriverValue("cuModuleGetFunction"))
        } else {
            Ok(Self(address))
        }
    }
}
#[cfg(test)]
impl FunctionHandle {
    pub(super) fn synthetic(address: usize) -> Self {
        Self(address)
    }
}

struct ArgumentStorage {
    addresses: [u64; 3],
    count: u32,
    parameters: [*mut std::ffi::c_void; 4],
}
// Convert the allocation to raw ownership BEFORE forming field pointers.
// A later move or mutable borrow of a Box must not retag/invalidate pointers
// derived from it (std::boxed unsafe-code considerations). This owner moves
// only a NonNull value; it never creates a reference to the pointed-to storage.
// Drop reconstructs the Box once, after completion or before any launch attempt.
pub(crate) struct LaunchArguments {
    storage: std::ptr::NonNull<ArgumentStorage>,
}
impl LaunchArguments {
    pub(crate) fn new(a: BufferHandle, b: BufferHandle, output: BufferHandle, count: u32) -> Self {
        let storage = Box::into_raw(Box::new(ArgumentStorage {
            addresses: [a.0, b.0, output.0],
            count,
            parameters: [std::ptr::null_mut(); 4],
        }));
        // SAFETY: the non-null allocation is now uniquely raw-owned and stable.
        // Initialize all self-referential pointers without borrowing/moving a
        // Box or creating new references to the entire allocation.
        unsafe {
            for i in 0..3 {
                (*storage).parameters[i] = (&raw mut (*storage).addresses[i]).cast();
            }
            (*storage).parameters[3] = (&raw mut (*storage).count).cast();
        }
        Self {
            storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null"),
        }
    }
}
impl Drop for LaunchArguments {
    fn drop(&mut self) {
        // SAFETY: exactly one owner reconstructs this Box. The caller only
        // permits Drop before a launch or after successful synchronization;
        // ambiguous completion forgets this owner and retains the allocation.
        unsafe {
            drop(Box::from_raw(self.storage.as_ptr()));
        }
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
struct GrReadGuardStorage {
    addresses: [u64; 6],
    parameters: [*mut std::ffi::c_void; 6],
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub(crate) struct GrReadGuardArguments {
    storage: std::ptr::NonNull<GrReadGuardStorage>,
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
impl GrReadGuardArguments {
    pub(crate) fn new(handles: [BufferHandle; 6]) -> Self {
        let raw = Box::into_raw(Box::new(GrReadGuardStorage {
            addresses: handles.map(|h| h.0),
            parameters: [std::ptr::null_mut(); 6],
        }));
        // SAFETY: unique pinned box; native arguments borrow these fields until
        // synchronized completion, or the entire owner is deliberately leaked.
        unsafe {
            for i in 0..6 {
                (*raw).parameters[i] = (&raw mut (*raw).addresses[i]).cast();
            }
        }
        Self {
            storage: std::ptr::NonNull::new(raw).expect("Box non-null"),
        }
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
impl Drop for GrReadGuardArguments {
    fn drop(&mut self) {
        // SAFETY: one unique owner, only dropped before launch or known completion.
        unsafe {
            drop(Box::from_raw(self.storage.as_ptr()));
        }
    }
}
struct MatvecStorage {
    addresses: [u64; 3],
    rows: u32,
    columns: u32,
    parameters: [*mut std::ffi::c_void; 5],
}
// Only this NonNull owner moves. No reference/Box is recreated while the
// self-referential field pointers may be read by the native launch.
pub(crate) struct MatvecArguments {
    storage: std::ptr::NonNull<MatvecStorage>,
}
impl MatvecArguments {
    pub(crate) fn new(
        matrix: BufferHandle,
        vector: BufferHandle,
        output: BufferHandle,
        rows: u32,
        columns: u32,
    ) -> Self {
        let storage = Box::into_raw(Box::new(MatvecStorage {
            addresses: [matrix.0, vector.0, output.0],
            rows,
            columns,
            parameters: [std::ptr::null_mut(); 5],
        }));
        // SAFETY: stable uniquely raw-owned allocation; raw projections avoid
        // retagging the storage through a new Box or whole-allocation borrow.
        unsafe {
            for i in 0..3 {
                (*storage).parameters[i] = (&raw mut (*storage).addresses[i]).cast();
            }
            (*storage).parameters[3] = (&raw mut (*storage).rows).cast();
            (*storage).parameters[4] = (&raw mut (*storage).columns).cast();
        }
        Self {
            storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null"),
        }
    }
}

struct Q8QuantizeStorage {
    addresses: [u64; 3],
    elements: u32,
    parameters: [*mut std::ffi::c_void; 4],
}
pub(crate) struct Q8QuantizeArguments {
    storage: std::ptr::NonNull<Q8QuantizeStorage>,
}
impl Q8QuantizeArguments {
    pub(crate) fn new(
        input: BufferHandle,
        scratch: BufferHandle,
        status: BufferHandle,
        elements: u32,
    ) -> Self {
        let storage = Box::into_raw(Box::new(Q8QuantizeStorage {
            addresses: [input.0, scratch.0, status.0],
            elements,
            parameters: [std::ptr::null_mut(); 4],
        }));
        // SAFETY: raw-owned, stable allocation; initialize the exact fixed ABI.
        unsafe {
            for i in 0..3 {
                (*storage).parameters[i] = (&raw mut (*storage).addresses[i]).cast();
            }
            (*storage).parameters[3] = (&raw mut (*storage).elements).cast();
        }
        Self {
            storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null"),
        }
    }
}
impl Drop for Q8QuantizeArguments {
    fn drop(&mut self) {
        // SAFETY: uniquely reconstructed before launch or after confirmed sync.
        unsafe { drop(Box::from_raw(self.storage.as_ptr())) }
    }
}

struct Q5ProjectionStorage {
    addresses: [u64; 3],
    rows: u32,
    columns: u32,
    parameters: [*mut std::ffi::c_void; 5],
}

struct Q6ProjectionStorage {
    addresses: [u64; 3],
    rows: u32,
    columns: u32,
    parameters: [*mut std::ffi::c_void; 5],
}
pub(crate) struct Q6ProjectionArguments {
    storage: std::ptr::NonNull<Q6ProjectionStorage>,
}
impl Q6ProjectionArguments {
    pub(crate) fn new(
        weights: BufferHandle,
        scratch: BufferHandle,
        output: BufferHandle,
        rows: u32,
        columns: u32,
    ) -> Self {
        let storage = Box::into_raw(Box::new(Q6ProjectionStorage {
            addresses: [weights.0, scratch.0, output.0],
            rows,
            columns,
            parameters: [std::ptr::null_mut(); 5],
        }));
        // SAFETY: stable uniquely raw-owned storage for the fixed Q6 ABI.
        unsafe {
            for i in 0..3 {
                (*storage).parameters[i] = (&raw mut (*storage).addresses[i]).cast();
            }
            (*storage).parameters[3] = (&raw mut (*storage).rows).cast();
            (*storage).parameters[4] = (&raw mut (*storage).columns).cast();
        }
        Self {
            storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null"),
        }
    }
}
impl Drop for Q6ProjectionArguments {
    fn drop(&mut self) {
        // SAFETY: caller drops only before launch or after confirmed sync.
        unsafe { drop(Box::from_raw(self.storage.as_ptr())) }
    }
}
struct ProjectionStorage {
    addresses: [u64; 3],
    rows: u32,
    columns: u32,
    parameters: [*mut std::ffi::c_void; 5],
}
pub(crate) struct ProjectionArguments {
    storage: std::ptr::NonNull<ProjectionStorage>,
}
impl ProjectionArguments {
    pub(crate) fn new(
        weights: BufferHandle,
        scratch: BufferHandle,
        output: BufferHandle,
        rows: u32,
        columns: u32,
    ) -> Self {
        let storage = Box::into_raw(Box::new(ProjectionStorage {
            addresses: [weights.0, scratch.0, output.0],
            rows,
            columns,
            parameters: [std::ptr::null_mut(); 5],
        }));
        // SAFETY: stable uniquely raw-owned storage for the fixed common projection ABI.
        unsafe {
            for i in 0..3 {
                (*storage).parameters[i] = (&raw mut (*storage).addresses[i]).cast();
            }
            (*storage).parameters[3] = (&raw mut (*storage).rows).cast();
            (*storage).parameters[4] = (&raw mut (*storage).columns).cast();
        }
        Self {
            storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null"),
        }
    }
}
impl Drop for ProjectionArguments {
    fn drop(&mut self) {
        // SAFETY: caller drops only before launch or after confirmed sync.
        unsafe { drop(Box::from_raw(self.storage.as_ptr())) }
    }
}
pub(crate) struct Q5ProjectionArguments {
    storage: std::ptr::NonNull<Q5ProjectionStorage>,
}
impl Q5ProjectionArguments {
    pub(crate) fn new(
        weights: BufferHandle,
        scratch: BufferHandle,
        output: BufferHandle,
        rows: u32,
        columns: u32,
    ) -> Self {
        let storage = Box::into_raw(Box::new(Q5ProjectionStorage {
            addresses: [weights.0, scratch.0, output.0],
            rows,
            columns,
            parameters: [std::ptr::null_mut(); 5],
        }));
        // SAFETY: raw-owned, stable allocation; initialize the exact fixed ABI.
        unsafe {
            for i in 0..3 {
                (*storage).parameters[i] = (&raw mut (*storage).addresses[i]).cast();
            }
            (*storage).parameters[3] = (&raw mut (*storage).rows).cast();
            (*storage).parameters[4] = (&raw mut (*storage).columns).cast();
        }
        Self {
            storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null"),
        }
    }
}
impl Drop for Q5ProjectionArguments {
    fn drop(&mut self) {
        // SAFETY: uniquely reconstructed before launch or after confirmed sync.
        unsafe { drop(Box::from_raw(self.storage.as_ptr())) }
    }
}
impl Drop for MatvecArguments {
    fn drop(&mut self) {
        // SAFETY: reconstructed exactly once before launch or after successful
        // completion. The caller permanently forgets this owner on sync fault.
        unsafe {
            drop(Box::from_raw(self.storage.as_ptr()));
        }
    }
}

#[path = "mmq_ffi.rs"]
mod mmq_abi;
pub(crate) use mmq_abi::{
    Iq3NativeIntegerArguments, MmqArguments, MmqFixupArguments, MmqOriginalGatherArguments,
    MmqOriginalSwigluArguments, MmqQuantArguments, MmqResidentArguments,
};

// Closed kernel-parameter storage of the Strata-prefill GDN / native dequant modules.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
#[path = "gdn_native_batch_abi.rs"]
mod gdn_native_abi;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub(crate) use gdn_native_abi::{GdnPrefillArguments, KernelArg};

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
mod enabled {
    use super::*;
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
    type ModuleGetFunction =
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const libc::c_char) -> CuResult;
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
    static FIXED_PTX: &[u8] = concat!(include_str!("vector_add.ptx"), "\0").as_bytes();
    static MATVEC_PTX: &[u8] = concat!(include_str!("matvec.ptx"), "\0").as_bytes();
    static Q5_K_PTX: &[u8] = concat!(include_str!("q5_k_q8_1.ptx"), "\0").as_bytes();
    static COMMON_QUANTIZER_PTX: &[u8] =
        concat!(include_str!("q8_1_quantize.ptx"), "\0").as_bytes();
    static Q6_K_PTX: &[u8] = concat!(include_str!("q6_k_q8_1.ptx"), "\0").as_bytes();
    type MemcpyDtoHV2 = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
    type MemcpyDtoDV2 = unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult;
    type MemsetD8V2 = unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult;

    struct Library(*mut c_void);
    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: this is the successful dlopen handle, owned exactly once.
            // All loaded functions live in Api alongside this Library. Driver
            // owner borrows retain Api through all resource operations/cleanup.
            unsafe {
                libc::dlclose(self.0);
            }
        }
    }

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
    fn check(operation: &'static str, code: CuResult) -> Result<()> {
        if code == 0 {
            Ok(())
        } else {
            Err(Error::Driver { operation, code })
        }
    }
    // Module/function/launch entries of the Strata-prefill GDN and native dequant modules.
    #[cfg(target_arch = "x86_64")]
    include!("gdn_native_batch_ffi.rs");
    // Module/function entries of the Strata-prefill MoE router / shared-expert module.
    #[cfg(target_arch = "x86_64")]
    include!("moe_prefill_batch_ffi.rs");
    // Module/function entries of the Original-Strata single-token fused GDN module.
    #[cfg(target_arch = "x86_64")]
    include!("gdn_fused_t1_ffi.rs");
    // Fixed names/signatures remain explicitly paired. This macro is not a
    // caller-selected resolver; a missing symbol exits before initialization.
    macro_rules! symbol {
        ($library:ident, $name:literal, $ty:ty) => {{
            // SAFETY: valid owned library handle and static C name.
            let address = unsafe { libc::dlsym($library.0, $name.as_ptr()) };
            if address.is_null() {
                return Err(Error::MissingSymbol(
                    $name.to_str().expect("static ASCII symbol"),
                ));
            }
            // SAFETY: the fixed ABI name is paired with its exact
            // documented signature. Linux64 supports dlsym function
            // addresses; no generic or caller-selected reinterpretation.
            unsafe { std::mem::transmute::<*mut c_void, $ty>(address) }
        }};
    }
    // Closed KAR level-decode ABI; kept in its own file, same module scope.
    include!("kar_decode_levels_ffi.rs");
    impl Api {
        pub(crate) fn memory_info(&self) -> Result<(usize, usize)> {
            // Lazy fixed resolution leaves unrelated existing/mock APIs intact.
            // A missing query symbol fails explicitly; it never fabricates free VRAM.
            let library = &self._library;
            let query = symbol!(library, c"cuMemGetInfo_v2", MemGetInfoV2);
            let mut free = 0usize;
            let mut total = 0usize;
            // SAFETY: exact Linux64 size_t* ABI, distinct non-null writable
            // outputs live through this synchronous query, owner Context current.
            check("cuMemGetInfo_v2", unsafe { query(&mut free, &mut total) })?;
            if total == 0 || free > total {
                return Err(Error::InvalidDriverValue("cuMemGetInfo_v2"));
            }
            Ok((free, total))
        }
        pub(crate) fn mmq_capabilities(&self) -> Result<u32> {
            let library = &self._library;
            let get = symbol!(
                library,
                c"cuCtxGetDevice",
                unsafe extern "C" fn(*mut c_int) -> CuResult
            );
            let attr = symbol!(
                library,
                c"cuDeviceGetAttribute",
                unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult
            );
            let mut device = 0;
            // SAFETY: fixed optional Driver ABI, owner context current, valid output.
            check("cuCtxGetDevice", unsafe { get(&mut device) })?;
            let mut values = [0; 4];
            for (slot, key) in values.iter_mut().zip([75, 76, 97, 16]) {
                // SAFETY: fixed capability selectors and live device returned above.
                check("cuDeviceGetAttribute", unsafe { attr(slot, key, device) })?;
            }
            if !crate::arch_ptx::mmq_cc_ok(values[0], values[1])
                || values[2] < 52480
                || !(1..=4096).contains(&values[3])
            {
                return Err(Error::InvalidDriverValue("MMQ SM120 capabilities"));
            }
            Ok(crate::arch_ptx::forced_sms(values[3] as u32))
        }
        pub(crate) fn load_mmq(&self, kind: u32) -> Result<ModuleHandle> {
            let ptx = crate::mmq::asset(kind)?;
            let mut module = std::ptr::null_mut();
            // SAFETY: pinned immutable NUL-terminated artifact, live owning current context.
            check("cuModuleLoadData", unsafe {
                (self.load_module)(&mut module, crate::arch_ptx::image(ptx).as_ptr().cast())
            })?;
            ModuleHandle::qwen_success(module as usize)
        }
        pub(crate) fn mmq_function(
            &self,
            module: ModuleHandle,
            format: Option<(crate::mmq::MmqFormat, crate::mmq::Tile)>,
            fixup: bool,
        ) -> Result<FunctionHandle> {
            let entry = match format {
                Some((f, j)) if fixup => f.fixup_entry(j),
                Some((f, j)) => f.entry(j),
                None => crate::mmq::QUANT_ENTRY,
            };
            let mut function = std::ptr::null_mut();
            // SAFETY: fixed entry map, actual owned module and valid writable output.
            check("cuModuleGetFunction", unsafe {
                (self.get_function)(&mut function, module.0 as *mut c_void, entry.as_ptr())
            })?;
            FunctionHandle::qwen_success(function as usize)
        }
        pub(crate) fn mmq_shared(&self, function: FunctionHandle, bytes: u32) -> Result<()> {
            if !matches!(
                bytes,
                40992
                    | 42048
                    | 43104
                    | 44160
                    | 45216
                    | 46272
                    | 48384
                    | 45088
                    | 46144
                    | 47200
                    | 48256
                    | 49312
                    | 50368
                    | 52480
                    | 51520
                    | 53632
                    | 55616
                    | 55744
                    | 57728
                    | 57856
                    | 59840
                    | 61952
            ) {
                return Err(Error::InvalidProjectionShape);
            }
            let library = &self._library;
            let set = symbol!(
                library,
                c"cuFuncSetAttribute",
                unsafe extern "C" fn(*mut c_void, c_int, c_int) -> CuResult
            );
            // SAFETY: fixed attribute8, admitted shared bytes and live owned function.
            check("cuFuncSetAttribute", unsafe {
                set(function.0 as *mut c_void, 8, bytes as c_int)
            })
        }
        pub(crate) fn load_iq3_native_integer(&self) -> Result<ModuleHandle> {
            let ptx = crate::mmq::resident::native_integer::asset()?;
            let mut m = std::ptr::null_mut();
            // SAFETY: ROOT-sealed fixed NUL PTX, actual owning current Context.
            check("cuModuleLoadData", unsafe {
                (self.load_module)(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast())
            })?;
            ModuleHandle::qwen_success(m as usize)
        }
        pub(crate) fn iq3_native_integer_function(
            &self,
            m: ModuleHandle,
            reduce: bool,
        ) -> Result<FunctionHandle> {
            let name = if reduce {
                c"leleka_iq3_native_order_reduce"
            } else {
                c"leleka_iq3_native_integer_dot"
            };
            let mut f = std::ptr::null_mut();
            // SAFETY: closed fixed two-entry map in actual owned module.
            check("cuModuleGetFunction", unsafe {
                (self.get_function)(&mut f, m.0 as *mut c_void, name.as_ptr())
            })?;
            FunctionHandle::qwen_success(f as usize)
        }
        pub(crate) fn launch_iq3_native_integer(
            &self,
            f: FunctionHandle,
            tokens: u32,
            reduce: bool,
            args: &mut Iq3NativeIntegerArguments,
        ) -> Result<()> {
            if !(1..=64).contains(&tokens) {
                return Err(Error::InvalidProjectionShape);
            }
            let (x, y, z, by) = if reduce {
                (160, tokens, 1, 4)
            } else {
                (40, tokens.div_ceil(8), 80, 1)
            };
            // SAFETY: fixed complete M640/K2560/T1..64 grid, exact privately boxed ABI;
            // queue retains every owner through one same-default-stream synchronize/pop.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    f.0 as *mut c_void,
                    x,
                    y,
                    z,
                    32,
                    by,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.parameters(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn load_native_resident_d4(&self) -> Result<ModuleHandle> {
            let ptx = crate::mmq::resident::native_activation::asset()?;
            let mut m = std::ptr::null_mut();
            // SAFETY: pinned immutable NUL PTX in current owned Context.
            check("cuModuleLoadData", unsafe {
                (self.load_module)(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast())
            })?;
            ModuleHandle::qwen_success(m as usize)
        }
        pub(crate) fn native_resident_d4_function(
            &self,
            m: ModuleHandle,
        ) -> Result<FunctionHandle> {
            let mut f = std::ptr::null_mut();
            // SAFETY: fixed entry in actual owned module.
            check("cuModuleGetFunction", unsafe {
                (self.get_function)(
                    &mut f,
                    m.0 as *mut c_void,
                    c"leleka_native_resident_d4".as_ptr(),
                )
            })?;
            FunctionHandle::qwen_success(f as usize)
        }
        pub(crate) fn load_head_greedy(&self) -> Result<ModuleHandle> {
            let asset = crate::head_greedy::asset()?;
            let mut module = std::ptr::null_mut();
            // SAFETY: pinned hand-authored NUL PTX, actual current Context.
            check("cuModuleLoadData", unsafe {
                (self.load_module)(&mut module, crate::arch_ptx::image(asset).as_ptr().cast())
            })?;
            ModuleHandle::qwen_success(module as usize)
        }
        pub(crate) fn head_greedy_function(
            &self,
            module: ModuleHandle,
            last: bool,
        ) -> Result<FunctionHandle> {
            let name = if last {
                c"leleka_head_final"
            } else {
                c"leleka_head_groups"
            };
            let mut function = std::ptr::null_mut();
            // SAFETY: closed two-entry map, actual retained module.
            check("cuModuleGetFunction", unsafe {
                (self.get_function)(&mut function, module.0 as *mut c_void, name.as_ptr())
            })?;
            FunctionHandle::qwen_success(function as usize)
        }
        pub(crate) fn launch_head_greedy(
            &self,
            function: FunctionHandle,
            last: bool,
            args: &mut HeadGreedyArguments,
        ) -> Result<()> {
            // SAFETY: closed whole-vocabulary topology, block256, stable two-pointer ABI.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    if last { 1 } else { 970 },
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.parameters(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn mmq_original_group_shared_limit(&self) -> Result<u32> {
            let library = &self._library;
            let get = symbol!(
                library,
                c"cuCtxGetDevice",
                unsafe extern "C" fn(*mut c_int) -> CuResult
            );
            let attr = symbol!(
                library,
                c"cuDeviceGetAttribute",
                unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult
            );
            let mut device = 0;
            let mut limit = 0;
            // SAFETY: current real Context, fixed attribute97 and live output slots.
            check("cuCtxGetDevice", unsafe { get(&mut device) })?;
            check("cuDeviceGetAttribute", unsafe {
                attr(&mut limit, 97, device)
            })?;
            u32::try_from(limit).map_err(|_| Error::InvalidDriverValue("MMQ shared capacity"))
        }
        pub(crate) fn load_mmq_original_group(&self, kind: u32) -> Result<ModuleHandle> {
            let ptx = crate::mmq::resident::original_group::asset(kind)?;
            let mut module = std::ptr::null_mut();
            // SAFETY: sealed immutable NUL asset, live current Context.
            check("cuModuleLoadData", unsafe {
                (self.load_module)(&mut module, crate::arch_ptx::image(ptx).as_ptr().cast())
            })?;
            ModuleHandle::qwen_success(module as usize)
        }
        pub(crate) fn mmq_original_group_function(
            &self,
            module: ModuleHandle,
            kind: u32,
            width: u32,
            fixup: bool,
        ) -> Result<FunctionHandle> {
            let name=match(kind,width,fixup){
                (0,0,false)=>c"leleka_original_mmq_swiglu",
                (1,0,false)=>c"leleka_original_mmq_gather",
                (2,0,false)=>c"leleka_original_mmq_gu_finite",
                (18,8,false)=>c"_Z9mul_mat_qIL9ggml_type18ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (18,8,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (18,16,false)=>c"_Z9mul_mat_qIL9ggml_type18ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (18,16,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (18,24,false)=>c"_Z9mul_mat_qIL9ggml_type18ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (18,24,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (18,32,false)=>c"_Z9mul_mat_qIL9ggml_type18ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (18,32,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (18,40,false)=>c"_Z9mul_mat_qIL9ggml_type18ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (18,40,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (18,48,false)=>c"_Z9mul_mat_qIL9ggml_type18ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (18,48,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (18,64,false)=>c"_Z9mul_mat_qIL9ggml_type18ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (18,64,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (18,80,false)=>c"_Z9mul_mat_qIL9ggml_type18ELi80ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (18,80,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi80ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (18,96,false)=>c"_Z9mul_mat_qIL9ggml_type18ELi96ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (18,96,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi96ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (18,112,false)=>c"_Z9mul_mat_qIL9ggml_type18ELi112ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (18,112,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi112ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (18,128,false)=>c"_Z9mul_mat_qIL9ggml_type18ELi128ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (18,128,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (22,8,false)=>c"_Z9mul_mat_qIL9ggml_type22ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (22,8,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (22,16,false)=>c"_Z9mul_mat_qIL9ggml_type22ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (22,16,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (22,24,false)=>c"_Z9mul_mat_qIL9ggml_type22ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (22,24,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (22,32,false)=>c"_Z9mul_mat_qIL9ggml_type22ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (22,32,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (22,40,false)=>c"_Z9mul_mat_qIL9ggml_type22ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (22,40,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (22,48,false)=>c"_Z9mul_mat_qIL9ggml_type22ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (22,48,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (22,64,false)=>c"_Z9mul_mat_qIL9ggml_type22ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (22,64,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (22,80,false)=>c"_Z9mul_mat_qIL9ggml_type22ELi80ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (22,80,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi80ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (22,96,false)=>c"_Z9mul_mat_qIL9ggml_type22ELi96ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (22,96,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi96ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (22,112,false)=>c"_Z9mul_mat_qIL9ggml_type22ELi112ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (22,112,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi112ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (22,128,false)=>c"_Z9mul_mat_qIL9ggml_type22ELi128ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (22,128,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (21,8,false)=>c"_Z9mul_mat_qIL9ggml_type21ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (21,8,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (21,16,false)=>c"_Z9mul_mat_qIL9ggml_type21ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (21,16,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (21,24,false)=>c"_Z9mul_mat_qIL9ggml_type21ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (21,24,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (21,32,false)=>c"_Z9mul_mat_qIL9ggml_type21ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (21,32,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (21,40,false)=>c"_Z9mul_mat_qIL9ggml_type21ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (21,40,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (21,48,false)=>c"_Z9mul_mat_qIL9ggml_type21ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (21,48,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (21,64,false)=>c"_Z9mul_mat_qIL9ggml_type21ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (21,64,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (21,80,false)=>c"_Z9mul_mat_qIL9ggml_type21ELi80ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (21,80,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi80ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (21,96,false)=>c"_Z9mul_mat_qIL9ggml_type21ELi96ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (21,96,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi96ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (21,112,false)=>c"_Z9mul_mat_qIL9ggml_type21ELi112ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (21,112,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi112ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (21,128,false)=>c"_Z9mul_mat_qIL9ggml_type21ELi128ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (21,128,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (23,8,false)=>c"_Z9mul_mat_qIL9ggml_type23ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (23,8,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (23,16,false)=>c"_Z9mul_mat_qIL9ggml_type23ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (23,16,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (23,24,false)=>c"_Z9mul_mat_qIL9ggml_type23ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (23,24,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (23,32,false)=>c"_Z9mul_mat_qIL9ggml_type23ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (23,32,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (23,40,false)=>c"_Z9mul_mat_qIL9ggml_type23ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (23,40,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (23,48,false)=>c"_Z9mul_mat_qIL9ggml_type23ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (23,48,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (23,64,false)=>c"_Z9mul_mat_qIL9ggml_type23ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (23,64,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (23,80,false)=>c"_Z9mul_mat_qIL9ggml_type23ELi80ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (23,80,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi80ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (23,96,false)=>c"_Z9mul_mat_qIL9ggml_type23ELi96ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (23,96,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi96ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (23,112,false)=>c"_Z9mul_mat_qIL9ggml_type23ELi112ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (23,112,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi112ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (23,128,false)=>c"_Z9mul_mat_qIL9ggml_type23ELi128ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (23,128,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (20,8,false)=>c"_Z9mul_mat_qIL9ggml_type20ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (20,8,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (20,16,false)=>c"_Z9mul_mat_qIL9ggml_type20ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (20,16,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (20,24,false)=>c"_Z9mul_mat_qIL9ggml_type20ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (20,24,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (20,32,false)=>c"_Z9mul_mat_qIL9ggml_type20ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (20,32,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (20,40,false)=>c"_Z9mul_mat_qIL9ggml_type20ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (20,40,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (20,48,false)=>c"_Z9mul_mat_qIL9ggml_type20ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (20,48,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (20,64,false)=>c"_Z9mul_mat_qIL9ggml_type20ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (20,64,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (20,80,false)=>c"_Z9mul_mat_qIL9ggml_type20ELi80ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (20,80,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi80ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (20,96,false)=>c"_Z9mul_mat_qIL9ggml_type20ELi96ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (20,96,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi96ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (20,112,false)=>c"_Z9mul_mat_qIL9ggml_type20ELi112ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (20,112,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi112ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (20,128,false)=>c"_Z9mul_mat_qIL9ggml_type20ELi128ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (20,128,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (42,8,false)=>c"_Z9mul_mat_qIL9ggml_type42ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (42,8,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (42,16,false)=>c"_Z9mul_mat_qIL9ggml_type42ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (42,16,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (42,24,false)=>c"_Z9mul_mat_qIL9ggml_type42ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (42,24,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (42,32,false)=>c"_Z9mul_mat_qIL9ggml_type42ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (42,32,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (42,40,false)=>c"_Z9mul_mat_qIL9ggml_type42ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (42,40,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (42,48,false)=>c"_Z9mul_mat_qIL9ggml_type42ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (42,48,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (42,64,false)=>c"_Z9mul_mat_qIL9ggml_type42ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (42,64,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (42,80,false)=>c"_Z9mul_mat_qIL9ggml_type42ELi80ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (42,80,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi80ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (42,96,false)=>c"_Z9mul_mat_qIL9ggml_type42ELi96ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (42,96,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi96ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (42,112,false)=>c"_Z9mul_mat_qIL9ggml_type42ELi112ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (42,112,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi112ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                (42,128,false)=>c"_Z9mul_mat_qIL9ggml_type42ELi128ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
                (42,128,true)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
                _=>return Err(Error::InvalidProjectionShape),
            };
            let mut f = std::ptr::null_mut();
            // SAFETY: closed literal Original template symbols only.
            check("cuModuleGetFunction", unsafe {
                (self.get_function)(&mut f, module.0 as *mut c_void, name.as_ptr())
            })?;
            FunctionHandle::qwen_success(f as usize)
        }
        pub(crate) fn launch_mmq_original_gather(
            &self,
            f: FunctionHandle,
            words: u32,
            args: &mut MmqOriginalGatherArguments,
        ) -> Result<()> {
            if words == 0 || words > 172800 {
                return Err(Error::InvalidProjectionShape);
            }
            // SAFETY: literal Original copy16 block256, complete genuine same
            // Context input loans plus actual bank destination retained to drain.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    f.0 as *mut c_void,
                    words.div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.parameters(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn launch_mmq_original_group_helper(
            &self,
            f: FunctionHandle,
            words: u32,
            args: &mut MmqResidentArguments,
        ) -> Result<()> {
            if words == 0 || words > 209715200 {
                return Err(Error::InvalidProjectionShape);
            }
            // SAFETY: same integer helper kernel, closed admitted bank extent
            // <=8192*10*2560 F32 words, retained through unchanged final drain.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    f.0 as *mut c_void,
                    words.div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.parameters(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn launch_mmq_original_swiglu(
            &self,
            f: FunctionHandle,
            rows: u32,
            args: &mut MmqOriginalSwigluArguments,
        ) -> Result<()> {
            if !(1..=81920).contains(&rows) {
                return Err(Error::InvalidProjectionShape);
            }
            // SAFETY: admitted closed whole GU/H roles; literal Original block256 grid.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    f.0 as *mut c_void,
                    (rows * 640).div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.parameters(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn load_mmq_resident(&self) -> Result<ModuleHandle> {
            let ptx = crate::mmq::resident::asset()?;
            let mut module = std::ptr::null_mut();
            // SAFETY: exact pinned immutable NUL PTX, current live Context.
            check("cuModuleLoadData", unsafe {
                (self.load_module)(&mut module, crate::arch_ptx::image(ptx).as_ptr().cast())
            })?;
            ModuleHandle::qwen_success(module as usize)
        }
        pub(crate) fn mmq_resident_function(
            &self,
            module: ModuleHandle,
            kind: u8,
        ) -> Result<FunctionHandle> {
            let name = match kind {
                0 => c"leleka_mmq_zero",
                1 => c"leleka_mmq_finite",
                2 => c"leleka_mmq_gather",
                _ => return Err(Error::InvalidProjectionShape),
            };
            let mut f = std::ptr::null_mut();
            // SAFETY: closed three-entry name map, actual retained helper module.
            check("cuModuleGetFunction", unsafe {
                (self.get_function)(&mut f, module.0 as *mut c_void, name.as_ptr())
            })?;
            FunctionHandle::qwen_success(f as usize)
        }
        pub(crate) fn launch_mmq_resident(
            &self,
            f: FunctionHandle,
            words: u32,
            args: &mut MmqResidentArguments,
        ) -> Result<()> {
            if words == 0 || words > 33554432 {
                return Err(Error::InvalidProjectionShape);
            }
            // SAFETY: fixed helper ABI, block256, checked complete capacity, stable args through sync.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    f.0 as *mut c_void,
                    words.div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.parameters(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn quantize_mmq(
            &self,
            function: FunctionHandle,
            l: crate::mmq::Layout,
            args: &mut MmqQuantArguments,
        ) -> Result<()> {
            // SAFETY: exact closed upstream quantizer ABI, complete disjoint extents, stable args through sync.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    l.tokens,
                    l.padded_columns / 512,
                    1,
                    128,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.parameters(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn project_mmq(
            &self,
            function: FunctionHandle,
            l: crate::mmq::Layout,
            grid: u32,
            args: &mut MmqArguments,
        ) -> Result<()> {
            // SAFETY: exact closed upstream mul ABI and original shared geometry; args retained through sync.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    grid,
                    1,
                    1,
                    32,
                    8,
                    1,
                    l.shared,
                    std::ptr::null_mut(),
                    args.parameters(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn fixup_mmq(
            &self,
            function: FunctionHandle,
            grid: u32,
            args: &mut MmqFixupArguments,
        ) -> Result<()> {
            // SAFETY: closed fixed 13-param ABI, actual same scratch/result after completed mul; args retained through sync.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    grid,
                    4,
                    1,
                    32,
                    4,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.parameters(),
                    std::ptr::null_mut(),
                )
            })
        }

        // Numerical qualification loader exists only in a libtest ELF.
        // Immutable candidate bytes are statically pinned; no external executable input.
        #[cfg(target_arch = "x86_64")]
        pub(crate) fn load_gr_batch_preview_module(&self) -> Result<ModuleHandle> {
            let ptx = crate::qwen_ffi::gr_batch_preview_ptx()?;
            let mut module = std::ptr::null_mut();
            // SAFETY: fixed NUL-terminated immutable proof PTX, current owner context.
            check("cuModuleLoadData", unsafe {
                (self.load_module)(&mut module, crate::arch_ptx::image(ptx).as_ptr().cast())
            })?;
            ModuleHandle::qwen_success(module as usize)
        }
        pub(crate) fn load_qsa_selected(&self) -> Result<ModuleHandle> {
            let ptx = crate::qsa_selected_kv::asset()?;
            let mut module = std::ptr::null_mut();
            // SAFETY: fixed privately pinned NUL-terminated PTX, current owning Context.
            check("cuModuleLoadData", unsafe {
                (self.load_module)(&mut module, crate::arch_ptx::image(ptx).as_ptr().cast())
            })?;
            ModuleHandle::qwen_success(module as usize)
        }
        pub(crate) fn qsa_selected_function(
            &self,
            module: ModuleHandle,
            gather: bool,
        ) -> Result<FunctionHandle> {
            let name = if gather {
                c"leleka_qsa_selected_gather"
            } else {
                c"leleka_qsa_selected_scatter"
            };
            let mut function = std::ptr::null_mut();
            // SAFETY: two fixed entry names, live retained module and writable out pointer.
            check("cuModuleGetFunction", unsafe {
                (self.get_function)(&mut function, module.0 as *mut c_void, name.as_ptr())
            })?;
            FunctionHandle::qwen_success(function as usize)
        }
        pub(crate) fn launch_qsa_selected(
            &self,
            function: FunctionHandle,
            count: u32,
            args: &mut QsaSelectedArguments,
        ) -> Result<()> {
            if !(1..=2051).contains(&count) {
                return Err(Error::InvalidQwenShape);
            }
            // SAFETY: closed seven-argument byte ABI; fixed 256 threads and checked count.
            // Owned argument storage and buffers survive final sync/restore.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    (count * 1024).div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.parameters(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn load_qwen_module(
            &self,
            asset: &crate::qwen_ffi::Asset,
        ) -> Result<ModuleHandle> {
            asset.validate(asset.operation)?;
            let mut module = std::ptr::null_mut();
            // SAFETY: validated immutable closed-map NUL-terminated PTX and
            // current owning context. No caller can supply this asset.
            check("cuModuleLoadData", unsafe {
                (self.load_module)(&mut module, crate::arch_ptx::image(asset.ptx).as_ptr().cast())
            })?;
            ModuleHandle::qwen_success(module as usize)
        }
        pub(crate) fn qwen_function(
            &self,
            module: ModuleHandle,
            operation: crate::qwen_ffi::Operation,
        ) -> Result<FunctionHandle> {
            let mut function = std::ptr::null_mut();
            // SAFETY: live private module, fixed operation-to-entry map and
            // writable output. No external symbol resolver is exposed.
            check("cuModuleGetFunction", unsafe {
                (self.get_function)(
                    &mut function,
                    module.0 as *mut c_void,
                    operation.entry().as_ptr(),
                )
            })?;
            FunctionHandle::qwen_success(function as usize)
        }
        pub(crate) fn launch_qwen(
            &self,
            function: FunctionHandle,
            operation: crate::qwen_ffi::Operation,
            arguments: &mut crate::qwen_ffi::Arguments,
        ) -> Result<()> {
            let layout = arguments.layout();
            let _ = operation;
            // SAFETY: fixed qualified function/geometry, validated complete
            // extents/aliases/ownership and stable raw-owned typed scalars.
            // Caller syncs every launch attempt and retains on uncertainty.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    layout.grid,
                    layout.grid_y,
                    layout.grid_z,
                    layout.block,
                    layout.block_y,
                    1,
                    layout.shared_bytes,
                    std::ptr::null_mut(),
                    arguments.parameters(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn load() -> Result<Self> {
            // SAFETY: fixed NUL-terminated soname and immediate local lookup.
            let handle = unsafe {
                libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
            };
            if handle.is_null() {
                return Err(Error::LibraryUnavailable);
            }
            Self::resolve(Library(handle))
        }
        fn resolve(library: Library) -> Result<Self> {
            // Evaluation order preserves all sixteen pre-init resolutions.
            // The library moves only after every fallible symbol check.
            Ok(Self {
                init: symbol!(library, c"cuInit", Init),
                version: symbol!(library, c"cuDriverGetVersion", DriverGetVersion),
                device: symbol!(library, c"cuDeviceGet", DeviceGet),
                create: symbol!(library, c"cuCtxCreate_v2", ContextCreateV2),
                destroy: symbol!(library, c"cuCtxDestroy_v2", ContextDestroyV2),
                push: symbol!(library, c"cuCtxPushCurrent_v2", ContextPushCurrentV2),
                pop: symbol!(library, c"cuCtxPopCurrent_v2", ContextPopCurrentV2),
                synchronize: symbol!(library, c"cuCtxSynchronize", ContextSynchronize),
                stream_synchronize: symbol!(library, c"cuStreamSynchronize", StreamSynchronizeRaw),
                allocate: symbol!(library, c"cuMemAlloc_v2", MemAllocV2),
                free: symbol!(library, c"cuMemFree_v2", MemFreeV2),
                copy_from: symbol!(library, c"cuMemcpyHtoD_v2", MemcpyHtoDV2),
                copy_to: symbol!(library, c"cuMemcpyDtoH_v2", MemcpyDtoHV2),
                copy_moe_down: symbol!(library, c"cuMemcpyDtoD_v2", MemcpyDtoDV2),
                zero: symbol!(library, c"cuMemsetD8_v2", MemsetD8V2),
                load_module: symbol!(library, c"cuModuleLoadData", ModuleLoadData),
                get_function: symbol!(library, c"cuModuleGetFunction", ModuleGetFunction),
                unload_module: symbol!(library, c"cuModuleUnload", ModuleUnload),
                launch_kernel: symbol!(library, c"cuLaunchKernel", LaunchKernel),
                _library: library,
            })
        }
        #[cfg(target_arch = "x86_64")]
        pub(crate) fn load_q6_batch_preview(&self) -> Result<ModuleHandle> {
            let bytes = crate::qwen_ffi::q6_batch_preview_ptx()?;
            let mut module = std::ptr::null_mut();
            // SAFETY: fixed immutable pinned candidate bytes, NUL terminated,
            // current owned context and writable private opaque output.
            check("cuModuleLoadData", unsafe {
                (self.load_module)(&mut module, crate::arch_ptx::image(bytes).as_ptr().cast())
            })?;
            ModuleHandle::qwen_success(module as usize)
        }
        #[cfg(target_arch = "x86_64")]
        pub(crate) fn quantize_q6_batch(
            &self,
            function: FunctionHandle,
            grid: u32,
            tokens: u32,
            arguments: &mut Q8QuantizeArguments,
        ) -> Result<()> {
            // SAFETY: checked whole matrix spans/context and fixed candidate
            // entry; raw-owned arguments survive synchronization by caller.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    grid,
                    tokens,
                    1,
                    256,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                    std::ptr::null_mut(),
                )
            })
        }
        #[cfg(target_arch = "x86_64")]
        pub(crate) fn project_q6_batch(
            &self,
            function: FunctionHandle,
            grid: u32,
            tokens: u32,
            arguments: &mut Q6ProjectionArguments,
        ) -> Result<()> {
            // SAFETY: checked unchanged weights and whole Q8_1/output matrix
            // spans; scalar geometry except grid_y; retained typed arguments.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    grid,
                    tokens,
                    1,
                    32,
                    4,
                    1,
                    0,
                    std::ptr::null_mut(),
                    (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn load_fixed_module(&self, operation: FixedOperation) -> Result<ModuleHandle> {
            let bytes = match operation {
                FixedOperation::CommonQuantize => COMMON_QUANTIZER_PTX,
                FixedOperation::GroupedSwiglu => {
                    concat!(include_str!("moe_group_swiglu.ptx"), "\0").as_bytes()
                }
                FixedOperation::GroupedDownIq4 => {
                    concat!(include_str!("moe_group_down_iq4_nl.ptx"), "\0").as_bytes()
                }
                FixedOperation::GroupedDownQ2 => {
                    concat!(include_str!("moe_group_down_q2_0.ptx"), "\0").as_bytes()
                }
                FixedOperation::GroupedIq3 => {
                    concat!(include_str!("moe_group_iq3_xxs.ptx"), "\0").as_bytes()
                }
                FixedOperation::GroupedIq2 => {
                    concat!(include_str!("moe_group_iq2_s.ptx"), "\0").as_bytes()
                }
                FixedOperation::GroupedIq3S => {
                    concat!(include_str!("moe_group_iq3_s.ptx"), "\0").as_bytes()
                }
                FixedOperation::GroupedIq4Xs => {
                    concat!(include_str!("moe_group_iq4_xs.ptx"), "\0").as_bytes()
                }
                FixedOperation::GroupedIq3SNc4 => {
                    concat!(include_str!("moe_group_iq3_s_nc4.ptx"), "\0").as_bytes()
                }
                FixedOperation::GroupedIq4XsNc4 => {
                    concat!(include_str!("moe_group_iq4_xs_nc4.ptx"), "\0").as_bytes()
                }
                FixedOperation::Projection(kind) => {
                    projection_ptx(kind).ok_or(Error::UnsupportedProjection)?
                }
                FixedOperation::VectorAdd => FIXED_PTX,
                FixedOperation::GrReadFinite => {
                    concat!(include_str!("gr_read_guard.ptx"), "\0").as_bytes()
                }
                FixedOperation::Matvec => MATVEC_PTX,
                FixedOperation::Q5K | FixedOperation::Q5KQuantize | FixedOperation::Q5KProject => {
                    Q5_K_PTX
                }
                FixedOperation::Q6K | FixedOperation::Q6KQuantize | FixedOperation::Q6KProject => {
                    Q6_K_PTX
                }
            };
            if matches!(
                operation,
                FixedOperation::CommonQuantize
                    | FixedOperation::GroupedSwiglu
                    | FixedOperation::GroupedDownIq4
                    | FixedOperation::GroupedDownQ2
                    | FixedOperation::GroupedIq3
                    | FixedOperation::GroupedIq2
                    | FixedOperation::GroupedIq3S
                    | FixedOperation::GroupedIq4Xs
                    | FixedOperation::GroupedIq3SNc4
                    | FixedOperation::GroupedIq4XsNc4
                    | FixedOperation::Projection(_)
                    | FixedOperation::Q6K
                    | FixedOperation::Q6KQuantize
                    | FixedOperation::Q6KProject
            ) {
                validate_projection_ptx(bytes)?;
            }
            let mut module = std::ptr::null_mut();
            // SAFETY: current owned context, writable module out pointer, and
            // static trusted NUL-terminated PTX remains live indefinitely.
            check("cuModuleLoadData", unsafe {
                (self.load_module)(&mut module, crate::arch_ptx::image(bytes).as_ptr().cast())
            })?;
            if module.is_null() {
                return Err(Error::InvalidDriverValue("cuModuleLoadData"));
            }
            Ok(ModuleHandle(module as usize))
        }
        pub(crate) fn fixed_function(
            &self,
            module: ModuleHandle,
            operation: FixedOperation,
        ) -> Result<FunctionHandle> {
            let mut function = std::ptr::null_mut();
            // SAFETY: live private module in current owner context; fixed C
            // entry name; valid writable opaque function output.
            check("cuModuleGetFunction", unsafe {
                (self.get_function)(
                    &mut function,
                    module.0 as *mut c_void,
                    match operation {
                        FixedOperation::CommonQuantize => c"leleka_quantize_q8_1",
                        FixedOperation::GroupedSwiglu => c"leleka_moe_swiglu_f32_columns",
                        FixedOperation::GroupedDownIq4 => c"leleka_iq4_nl_q8_1_routed_columns",
                        FixedOperation::GroupedDownQ2 => c"leleka_q2_0_q8_1_routed_columns",
                        FixedOperation::GroupedIq3 => c"leleka_iq3_xxs_q8_1_routed_columns",
                        FixedOperation::GroupedIq2 => c"leleka_iq2_s_q8_1_routed_columns",
                        FixedOperation::GroupedIq3S => c"leleka_iq3_s_q8_1_routed_columns",
                        FixedOperation::GroupedIq4Xs => c"leleka_iq4_xs_q8_1_routed_columns",
                        FixedOperation::GroupedIq3SNc4 => c"leleka_iq3_s_q8_1_routed_columns_nc4",
                        FixedOperation::GroupedIq4XsNc4 => c"leleka_iq4_xs_q8_1_routed_columns_nc4",
                        FixedOperation::Projection(kind) => projection_entry(kind),
                        FixedOperation::VectorAdd => c"leleka_vector_add_f32",
                        FixedOperation::GrReadFinite => c"leleka_gr_read_finite",
                        FixedOperation::Matvec => c"leleka_matvec_f32",
                        FixedOperation::Q5K => {
                            return Err(Error::InvalidDriverValue("fixed Q5_K entry selector"));
                        }
                        FixedOperation::Q5KQuantize => c"leleka_quantize_q8_1",
                        FixedOperation::Q5KProject => c"leleka_q5_k_q8_1",
                        FixedOperation::Q6K => {
                            return Err(Error::InvalidDriverValue("fixed Q6_K entry selector"));
                        }
                        FixedOperation::Q6KQuantize => c"leleka_quantize_q8_1",
                        FixedOperation::Q6KProject => c"leleka_q6_k_q8_1",
                    }
                    .as_ptr(),
                )
            })?;
            if function.is_null() {
                return Err(Error::InvalidDriverValue("cuModuleGetFunction"));
            }
            Ok(FunctionHandle(function as usize))
        }
        pub(crate) fn unload(&self, module: ModuleHandle) -> Result<()> {
            // SAFETY: usable handle was consumed before this single attempt,
            // current context owns it, and all prior work completed. It is
            // never retried or reused even when unload reports failure.
            check("cuModuleUnload", unsafe {
                (self.unload_module)(module.0 as *mut c_void)
            })
        }
        pub(crate) fn launch(
            &self,
            function: FunctionHandle,
            grid: u32,
            arguments: &mut LaunchArguments,
        ) -> Result<()> {
            // SAFETY: fixed live function/owner context; checked exact shapes,
            // nonaliasing output and grid; six fixed dimensions + sharedBytes;
            // null stream/extra. Four pointer entries address initialized typed
            // boxed values, NOT device addresses interpreted as host pointers.
            // Caller keeps the entire box/table alive through mandatory sync,
            // and retains it permanently on ambiguous completion.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    grid,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                    std::ptr::null_mut(),
                )
            })
        }

        pub(crate) fn launch_gr_read_guard(
            &self,
            function: FunctionHandle,
            arguments: &mut GrReadGuardArguments,
        ) -> Result<()> {
            // SAFETY: fixed immutable five-stage pointer ABI+private4Bstatus,
            // admitted lengths/current owner and pinned storage until sync.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    80,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn launch_matvec(
            &self,
            function: FunctionHandle,
            grid: u32,
            arguments: &mut MatvecArguments,
        ) -> Result<()> {
            // SAFETY: private trusted function in current owner context;
            // checked shapes/extents/output identity and fixed geometry. Five
            // pointers address initialized typed scalars in stable raw storage.
            // Caller synchronizes each attempt or permanently retains storage.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    grid,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                    std::ptr::null_mut(),
                )
            })
        }

        pub(crate) fn launch_q8_quantize(
            &self,
            function: FunctionHandle,
            grid: u32,
            arguments: &mut Q8QuantizeArguments,
        ) -> Result<()> {
            // SAFETY: fixed entry, exact bounded grid, 256 threads, and stable
            // raw-owned scalar/pointer table retained through synchronization.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    grid,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                    std::ptr::null_mut(),
                )
            })
        }

        pub(crate) fn launch_q5_projection(
            &self,
            function: FunctionHandle,
            grid: u32,
            arguments: &mut Q5ProjectionArguments,
        ) -> Result<()> {
            // SAFETY: fixed entry, 32x4 threads, fixed launch geometry and
            // stable raw-owned argument storage through synchronized completion.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    grid,
                    1,
                    1,
                    32,
                    4,
                    1,
                    0,
                    std::ptr::null_mut(),
                    (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn launch_q6_projection(
            &self,
            function: FunctionHandle,
            grid: u32,
            arguments: &mut Q6ProjectionArguments,
        ) -> Result<()> {
            // SAFETY: fixed entry, checked Q6 geometry, and stable raw-owned
            // pointer/scalar storage retained through synchronized completion.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    grid,
                    1,
                    1,
                    32,
                    4,
                    1,
                    0,
                    std::ptr::null_mut(),
                    (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn launch_projection(
            &self,
            function: FunctionHandle,
            grid: u32,
            arguments: &mut ProjectionArguments,
        ) -> Result<()> {
            // SAFETY: fixed entry, checked common projection geometry, and stable raw-owned
            // pointer/scalar storage retained through synchronized completion.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    grid,
                    1,
                    1,
                    32,
                    4,
                    1,
                    0,
                    std::ptr::null_mut(),
                    (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn launch_grouped_projection(
            &self,
            function: FunctionHandle,
            grid: u32,
            columns: u32,
            arguments: &mut ProjectionArguments,
        ) -> Result<()> {
            // SAFETY: fixed entry, checked common projection geometry, and stable raw-owned
            // pointer/scalar storage retained through synchronized completion.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    grid,
                    columns,
                    1,
                    32,
                    4,
                    1,
                    0,
                    std::ptr::null_mut(),
                    (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn launch_grouped_swiglu(
            &self,
            function: FunctionHandle,
            grid: u32,
            columns: u32,
            arguments: &mut ProjectionArguments,
        ) -> Result<()> {
            // SAFETY: fixed entry, checked common projection geometry, and stable raw-owned
            // pointer/scalar storage retained through synchronized completion.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    grid,
                    columns,
                    1,
                    128,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn init(&self) -> Result<()> {
            // SAFETY: resolved exact ABI, mandated zero flags, live library.
            check("cuInit", unsafe { (self.init)(0) })
        }
        pub(crate) fn version(&self) -> Result<i32> {
            let mut value = 0;
            // SAFETY: resolved ABI and valid initialized writable C int.
            check("cuDriverGetVersion", unsafe { (self.version)(&mut value) })?;
            Ok(value)
        }
        pub(crate) fn device(&self, ordinal: i32) -> Result<i32> {
            let mut value = 0;
            // SAFETY: resolved ABI, valid out pointer, ordinal prevalidated.
            check("cuDeviceGet", unsafe { (self.device)(&mut value, ordinal) })?;
            Ok(value)
        }
        pub(crate) fn create(&self, device: i32) -> Result<ContextHandle> {
            let mut context = std::ptr::null_mut();
            // SAFETY: exact legacy v2 THREE-argument ABI, zero flags, a device
            // returned by cuDeviceGet, and a valid writable context pointer.
            check("cuCtxCreate_v2", unsafe {
                (self.create)(&mut context, 0, device)
            })?;
            if context.is_null() {
                return Err(Error::InvalidDriverValue("cuCtxCreate_v2"));
            }
            Ok(ContextHandle(context as usize))
        }
        pub(crate) fn destroy(&self, context: ContextHandle) -> Result<()> {
            // SAFETY: this handle was created by this Api and remains owned by
            // the caller context. No buffer can outlive the borrow owner. This
            // API explicitly supports destroying a non-current owned context.
            check("cuCtxDestroy_v2", unsafe {
                (self.destroy)(context.0 as CuContext)
            })
        }
        pub(crate) fn push(&self, context: ContextHandle) -> Result<()> {
            // SAFETY: live private context, same creating thread (Rc owners).
            check("cuCtxPushCurrent_v2", unsafe {
                (self.push)(context.0 as CuContext)
            })
        }
        pub(crate) fn pop(&self) -> Result<ContextHandle> {
            let mut context = std::ptr::null_mut();
            // SAFETY: called after successful create/push on the same thread,
            // valid out pointer. Callers verify identity and poison on failure.
            check("cuCtxPopCurrent_v2", unsafe { (self.pop)(&mut context) })?;
            Ok(ContextHandle(context as usize))
        }
        pub(crate) fn synchronize(&self) -> Result<()> {
            if crate::compute_drain::background() != 0 {
                // a chunk expert stream is in flight: queue a few more of its copies behind the work being
                // drained, then wait for the compute streams only (never for the copy stream)
                crate::prefetch_point();
                // SAFETY: caller guard makes its live owned context current; registered live streams.
                return crate::compute_drain::timed(5, || crate::compute_drain::drain(|s| {
                    check("cuStreamSynchronize", unsafe { (self.stream_synchronize)(s as *mut c_void) })
                }));
            }
            // SAFETY: caller guard makes its live owned context current.
            check("cuCtxSynchronize", unsafe { (self.synchronize)() })
        }
        pub(crate) fn allocate(&self, bytes: usize) -> Result<BufferHandle> {
            crate::compute_drain::note_alloc("cuMemAlloc", bytes);
            let mut ptr = 0;
            // SAFETY: current-context guard; nonzero, bounded size validated
            // before mutation; valid u64 CUdeviceptr output on Linux64.
            crate::compute_drain::timed(0, || check("cuMemAlloc_v2", unsafe { (self.allocate)(&mut ptr, bytes) }))?;
            if ptr == 0 {
                return Err(Error::InvalidDriverValue("cuMemAlloc_v2"));
            }
            Ok(BufferHandle(ptr))
        }
        pub(crate) fn free(&self, buffer: BufferHandle) -> Result<()> {
            crate::compute_drain::note_alloc("cuMemFree", 0);
            // SAFETY: uniquely owned allocation, owner context is current.
            // Poisoned/uncertain contexts never enter this operation.
            crate::compute_drain::timed(1, || check("cuMemFree_v2", unsafe { (self.free)(buffer.0) }))
        }
        pub(crate) fn copy_from(&self, buffer: BufferHandle, owned: &[u8]) -> Result<()> {
            // SAFETY: buffer owner is current, exact allocation size checked,
            // and the caller owns this staging allocation. It synchronizes on
            // both success/error and leaks staging on ambiguous completion, so
            // the pointer stays valid even if the call retains it after return.
            if crate::compute_drain::zero_memset() && owned.len() <= 1 << 20 && owned.iter().all(|b| *b == 0) {
                // EXPERIMENT (chunk stream in flight): an all-zero upload is a device memset, which does not queue
                // behind the expert copies on the host-to-device copy engine
                return crate::compute_drain::timed(4, || check("cuMemsetD8_v2", unsafe {
                    (self.zero)(buffer.0, 0, owned.len())
                }));
            }
            crate::compute_drain::timed(2, || check("cuMemcpyHtoD_v2", unsafe {
                (self.copy_from)(buffer.0, owned.as_ptr().cast(), owned.len())
            }))
        }
        pub(crate) fn copy_to(&self, buffer: BufferHandle, owned: &mut [u8]) -> Result<()> {
            // SAFETY: valid owned writable staging of exactly the allocation
            // size; current owner context; caller synchronizes or leaks as
            // above. No borrowed output is passed directly to the driver.
            crate::compute_drain::timed(3, || check("cuMemcpyDtoH_v2", unsafe {
                (self.copy_to)(owned.as_mut_ptr().cast(), buffer.0, owned.len())
            }))
        }
        pub(crate) fn zero(&self, destination: u64, bytes: usize) -> Result<()> {
            if destination == 0 || bytes == 0 {
                return Err(Error::InvalidSize);
            }
            // SAFETY: caller owns the current-context allocation and has
            // validated this exact nonzero extent before dispatch.
            crate::compute_drain::timed(4, || check("cuMemsetD8_v2", unsafe {
                (self.zero)(destination, 0, bytes)
            }))
        }
        pub(crate) fn copy_mmq_weight(
            &self,
            destination: BufferHandle,
            source: BufferHandle,
            bytes: usize,
        ) -> Result<()> {
            if !matches!(bytes, 627200 | 524800 | 704000 | 870400 | 921600 | 460800) {
                return Err(Error::InvalidProjectionShape);
            }
            // SAFETY: the closed MMQ facade validates actual same-context,
            // disjoint whole raw source and padded destination allocations.
            // Owners stay borrowed until synchronize/pop, with poison on uncertainty.
            crate::compute_drain::timed(6, || check("cuMemcpyDtoD_v2", unsafe {
                (self.copy_moe_down)(destination.0, source.0, bytes)
            }))
        }
        pub(crate) fn copy_moe_down(
            &self,
            destination: BufferHandle,
            source: BufferHandle,
        ) -> Result<()> {
            // SAFETY: facade admits exact same-context disjoint owned extents,
            // a checked ten-slot destination address and exactly10240 bytes.
            // Both allocations remain borrowed until sync and context restore;
            // ambiguous completion poisons their context before any later free.
            crate::compute_drain::timed(6, || check("cuMemcpyDtoD_v2", unsafe {
                (self.copy_moe_down)(destination.0, source.0, 10_240)
            }))
        }
        pub(crate) fn copy_original_down_group(
            &self,
            destination: BufferHandle,
            source: BufferHandle,
            bytes: usize,
        ) -> Result<()> {
            if bytes == 0 || !bytes.is_multiple_of(10_240) || bytes > 8192 * 10 * 10_240 {
                return Err(Error::InvalidProjectionShape);
            }
            // SAFETY: actual affine grouped Down producer and prompt arena
            // supply disjoint checked extents; both survive sync and pop.
            crate::compute_drain::timed(6, || check("cuMemcpyDtoD_v2", unsafe {
                (self.copy_moe_down)(destination.0, source.0, bytes)
            }))
        }
        pub(crate) fn copy_moe_group_column(
            &self,
            destination: BufferHandle,
            source: BufferHandle,
        ) -> Result<()> {
            // SAFETY: facade admits exact same-context disjoint owned extents,
            // a checked 64-column destination address and exactly2560 bytes.
            // Both allocations remain borrowed until sync and context restore;
            // ambiguous completion poisons their context before any later free.
            crate::compute_drain::timed(6, || check("cuMemcpyDtoD_v2", unsafe {
                (self.copy_moe_down)(destination.0, source.0, 2560)
            }))
        }
    }
}
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
pub(crate) use enabled::{Api, KarArgument, KarLevelsArgs};

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct Api;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl Api {
    pub(crate) fn memory_info(&self) -> Result<(usize, usize)> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn mmq_capabilities(&self) -> Result<u32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load_mmq(&self, kind: u32) -> Result<ModuleHandle> {
        let _ = crate::mmq::asset(kind);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn mmq_function(
        &self,
        module: ModuleHandle,
        format: Option<(crate::mmq::MmqFormat, crate::mmq::Tile)>,
        fixup: bool,
    ) -> Result<FunctionHandle> {
        let _ = (
            module.0,
            format.map(|(f, j)| if fixup { f.fixup_entry(j) } else { f.entry(j) }),
        );
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn mmq_shared(&self, function: FunctionHandle, bytes: u32) -> Result<()> {
        let _ = (function.0, bytes);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load_iq3_native_integer(&self) -> Result<ModuleHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn iq3_native_integer_function(
        &self,
        m: ModuleHandle,
        reduce: bool,
    ) -> Result<FunctionHandle> {
        let _ = (m.0, reduce);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_iq3_native_integer(
        &self,
        f: FunctionHandle,
        tokens: u32,
        reduce: bool,
        args: &mut Iq3NativeIntegerArguments,
    ) -> Result<()> {
        let _ = (f.0, tokens, reduce, args.parameters());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load_native_resident_d4(&self) -> Result<ModuleHandle> {
        let _ = crate::mmq::resident::native_activation::asset();
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn native_resident_d4_function(&self, m: ModuleHandle) -> Result<FunctionHandle> {
        let _ = m.0;
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load_head_greedy(&self) -> Result<ModuleHandle> {
        let _ = crate::head_greedy::asset();
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn head_greedy_function(
        &self,
        module: ModuleHandle,
        last: bool,
    ) -> Result<FunctionHandle> {
        let _ = (module.0, last);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_head_greedy(
        &self,
        function: FunctionHandle,
        last: bool,
        args: &mut HeadGreedyArguments,
    ) -> Result<()> {
        let _ = (function.0, last, args.parameters());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn mmq_original_group_shared_limit(&self) -> Result<u32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load_mmq_original_group(&self, kind: u32) -> Result<ModuleHandle> {
        let _ = crate::mmq::resident::original_group::asset(kind);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn mmq_original_group_function(
        &self,
        m: ModuleHandle,
        k: u32,
        w: u32,
        f: bool,
    ) -> Result<FunctionHandle> {
        let _ = (m.0, k, w, f);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_mmq_original_gather(
        &self,
        f: FunctionHandle,
        w: u32,
        a: &mut MmqOriginalGatherArguments,
    ) -> Result<()> {
        let _ = (f.0, w, a.parameters());
        Err(Error::UnsupportedPlatform)
    }

    pub(crate) fn launch_mmq_original_group_helper(
        &self,
        f: FunctionHandle,
        w: u32,
        a: &mut MmqResidentArguments,
    ) -> Result<()> {
        let _ = (f.0, w, a.parameters());
        Err(Error::UnsupportedPlatform)
    }

    pub(crate) fn launch_mmq_original_swiglu(
        &self,
        f: FunctionHandle,
        r: u32,
        a: &mut MmqOriginalSwigluArguments,
    ) -> Result<()> {
        let _ = (f.0, r, a.parameters());
        Err(Error::UnsupportedPlatform)
    }

    pub(crate) fn load_mmq_resident(&self) -> Result<ModuleHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn mmq_resident_function(&self, m: ModuleHandle, k: u8) -> Result<FunctionHandle> {
        let _ = (m.0, k);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_mmq_resident(
        &self,
        f: FunctionHandle,
        w: u32,
        a: &mut MmqResidentArguments,
    ) -> Result<()> {
        let _ = (f.0, w, a.parameters());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn quantize_mmq(
        &self,
        function: FunctionHandle,
        l: crate::mmq::Layout,
        args: &mut MmqQuantArguments,
    ) -> Result<()> {
        let _ = (function.0, l, args.parameters());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn project_mmq(
        &self,
        function: FunctionHandle,
        l: crate::mmq::Layout,
        grid: u32,
        args: &mut MmqArguments,
    ) -> Result<()> {
        let _ = (function.0, l, grid, args.parameters());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn fixup_mmq(
        &self,
        function: FunctionHandle,
        grid: u32,
        args: &mut MmqFixupArguments,
    ) -> Result<()> {
        let _ = (function.0, grid, args.parameters());
        Err(Error::UnsupportedPlatform)
    }

    pub(crate) fn load_qsa_selected(&self) -> Result<ModuleHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn qsa_selected_function(
        &self,
        module: ModuleHandle,
        gather: bool,
    ) -> Result<FunctionHandle> {
        let _ = (module.0, gather);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_qsa_selected(
        &self,
        f: FunctionHandle,
        count: u32,
        args: &mut QsaSelectedArguments,
    ) -> Result<()> {
        let _ = (f.0, count, args.parameters());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load_qwen_module(&self, _: &crate::qwen_ffi::Asset) -> Result<ModuleHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn qwen_function(
        &self,
        module: ModuleHandle,
        operation: crate::qwen_ffi::Operation,
    ) -> Result<FunctionHandle> {
        let _ = (module.0, operation.entry());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_qwen(
        &self,
        function: FunctionHandle,
        _: crate::qwen_ffi::Operation,
        arguments: &mut crate::qwen_ffi::Arguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.parameters(), arguments.layout());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load() -> Result<Self> {
        if cfg!(feature = "cuda-driver") {
            Err(Error::UnsupportedPlatform)
        } else {
            Err(Error::Disabled)
        }
    }
    pub(crate) fn load_fixed_module(&self, _: FixedOperation) -> Result<ModuleHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn fixed_function(
        &self,
        module: ModuleHandle,
        operation: FixedOperation,
    ) -> Result<FunctionHandle> {
        if let FixedOperation::Projection(kind) = operation {
            let _ = projection_entry(kind);
        }
        let _ = module.0;
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn unload(&self, module: ModuleHandle) -> Result<()> {
        let _ = module.0;
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(
        &self,
        function: FunctionHandle,
        _: u32,
        arguments: &mut LaunchArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }

    pub(crate) fn launch_matvec(
        &self,
        function: FunctionHandle,
        _: u32,
        arguments: &mut MatvecArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_q8_quantize(
        &self,
        function: FunctionHandle,
        _: u32,
        arguments: &mut Q8QuantizeArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_q5_projection(
        &self,
        function: FunctionHandle,
        _: u32,
        arguments: &mut Q5ProjectionArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_q6_projection(
        &self,
        function: FunctionHandle,
        _: u32,
        arguments: &mut Q6ProjectionArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_projection(
        &self,
        function: FunctionHandle,
        _: u32,
        arguments: &mut ProjectionArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_grouped_projection(
        &self,
        function: FunctionHandle,
        _: u32,
        _: u32,
        arguments: &mut ProjectionArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    // These methods cannot be reached through the safe API: load always fails.
    pub(crate) fn launch_grouped_swiglu(
        &self,
        function: FunctionHandle,
        _: u32,
        _: u32,
        arguments: &mut ProjectionArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    // These methods cannot be reached through the safe API: load always fails.
    pub(crate) fn init(&self) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn version(&self) -> Result<i32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn device(&self, _: i32) -> Result<i32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn create(&self, _: i32) -> Result<ContextHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn destroy(&self, _: ContextHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn push(&self, _: ContextHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn pop(&self) -> Result<ContextHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn synchronize(&self) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn allocate(&self, _: usize) -> Result<BufferHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn free(&self, _: BufferHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_from(&self, _: BufferHandle, _: &[u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_to(&self, _: BufferHandle, _: &mut [u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn zero(&self, _: u64, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_moe_group_column(&self, _: BufferHandle, _: BufferHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_mmq_weight(&self, _: BufferHandle, _: BufferHandle, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_moe_down(&self, _: BufferHandle, _: BufferHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_original_down_group(
        &self,
        _: BufferHandle,
        _: BufferHandle,
        _: usize,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn checked_subspan_refuses_empty_wrap_and_outside_allocation() {
        use crate::Error;
        let h = super::BufferHandle::synthetic(4096);
        assert!(h.checked_subspan(1024, 0, 1024).is_ok());
        assert!(h.checked_subspan(1024, 1023, 1).is_ok());
        for (offset, bytes) in [(0, 0), (1024, 1), (1023, 2), (usize::MAX, 1)] {
            assert!(matches!(
                h.checked_subspan(1024, offset, bytes),
                Err(Error::InvalidSize)
            ));
        }
        assert!(
            super::BufferHandle::synthetic(u64::MAX - 2)
                .checked_subspan(4, 0, 1)
                .is_err()
        );
        assert!(
            super::BufferHandle::synthetic(0)
                .checked_subspan(4, 0, 1)
                .is_err()
        );
    }

    use super::*;
    #[test]
    fn matvec_address_extents() {
        assert_eq!(
            BufferHandle(0).validate_extent(4),
            Err(Error::InvalidMatvecShape)
        );
        assert_eq!(
            BufferHandle(1).validate_extent(0),
            Err(Error::InvalidMatvecShape)
        );
        assert_eq!(
            BufferHandle(u64::MAX - 3).validate_extent(4),
            Err(Error::InvalidMatvecShape)
        );
        assert_eq!(BufferHandle(u64::MAX - 4).validate_extent(4), Ok(()));
    }
    #[test]
    fn matvec_raw_storage_survives_owner_moves() {
        let arguments = MatvecArguments::new(
            BufferHandle(11),
            BufferHandle(22),
            BufferHandle(33),
            129,
            u32::MAX,
        );
        let pointer = arguments.storage.as_ptr();
        let moved = vec![arguments].pop().unwrap();
        let churn: Vec<_> = (0..1024).map(|_| Box::new([0xdeadbeefu64; 8])).collect();
        std::hint::black_box(&churn);
        assert_eq!(moved.storage.as_ptr(), pointer);
        // SAFETY: the still-owned raw allocation and every initialized field
        // pointer remain live. Read exactly their documented scalar widths.
        unsafe {
            for (i, expected) in [11u64, 22, 33].into_iter().enumerate() {
                assert_eq!(*(*pointer).parameters[i].cast::<u64>(), expected);
            }
            assert_eq!(*(*pointer).parameters[3].cast::<u32>(), 129);
            assert_eq!(*(*pointer).parameters[4].cast::<u32>(), u32::MAX);
        }
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;
    #[test]
    fn new_fixed_asset_encoding_refuses_unicode_before_driver_call() {
        assert_eq!(
            validate_projection_ptx(include_bytes!("q6_k_q8_1.ptx")),
            Ok(())
        );
        assert_eq!(
            validate_projection_ptx(include_bytes!("q8_1_quantize.ptx")),
            Ok(())
        );
        assert_eq!(validate_projection_ptx(b"// plain ASCII\n\0"), Ok(()));
        assert_eq!(
            validate_projection_ptx("// \u{d7}\n\0".as_bytes()),
            Err(Error::InvalidDriverValue("fixed PTX encoding"))
        );
    }
    #[test]
    fn q4_k_dense_selector_resolves_only_its_qualified_asset() {
        let kind = ProjectionKind::Dense(DenseFormat::Q4_K);
        let bytes = projection_ptx(kind).expect("fixed Q4_K asset is integrated");
        assert_eq!(
            bytes,
            concat!(include_str!("q4_k_q8_1.ptx"), "\0").as_bytes()
        );
        assert_eq!(validate_projection_ptx(bytes), Ok(()));
        assert_eq!(projection_entry(kind).to_bytes(), b"leleka_q4_k_q8_1_dense");
    }
    #[test]
    fn iq3_s_routed_selector_resolves_only_its_qualified_asset() {
        let kind = ProjectionKind::Routed(RoutedFormat::IQ3_S);
        let bytes = projection_ptx(kind).expect("fixed IQ3_S asset is integrated");
        assert_eq!(
            bytes,
            concat!(include_str!("iq3_s_q8_1.ptx"), "\0").as_bytes()
        );
        assert_eq!(validate_projection_ptx(bytes), Ok(()));
        assert_eq!(
            projection_entry(kind).to_bytes(),
            b"leleka_iq3_s_q8_1_routed"
        );
    }
    #[test]
    fn iq2_s_routed_selector_resolves_only_its_qualified_asset() {
        let kind = ProjectionKind::Routed(RoutedFormat::IQ2_S);
        let bytes = projection_ptx(kind).expect("fixed IQ2_S asset is integrated");
        assert_eq!(
            bytes,
            concat!(include_str!("iq2_s_q8_1.ptx"), "\0").as_bytes()
        );
        assert_eq!(validate_projection_ptx(bytes), Ok(()));
        assert_eq!(
            projection_entry(kind).to_bytes(),
            b"leleka_iq2_s_q8_1_routed"
        );
    }
    #[test]
    fn q2_0_routed_selector_resolves_only_its_qualified_asset() {
        let kind = ProjectionKind::Routed(RoutedFormat::Q2_0);
        let bytes = projection_ptx(kind).expect("fixed Q2_0 asset is integrated");
        assert_eq!(
            bytes,
            concat!(include_str!("q2_0_q8_1.ptx"), "\0").as_bytes()
        );
        assert_eq!(validate_projection_ptx(bytes), Ok(()));
        assert_eq!(
            projection_entry(kind).to_bytes(),
            b"leleka_q2_0_q8_1_routed"
        );
    }
    #[test]
    fn iq4_nl_dense_and_routed_select_distinct_entries_from_one_asset() {
        let dense = ProjectionKind::Dense(DenseFormat::IQ4_NL);
        let routed = ProjectionKind::Routed(RoutedFormat::IQ4_NL);
        let bytes = concat!(include_str!("iq4_nl_q8_1.ptx"), "\0").as_bytes();
        assert_eq!(projection_ptx(dense), Some(bytes));
        assert_eq!(projection_ptx(routed), Some(bytes));
        assert_eq!(validate_projection_ptx(bytes), Ok(()));
        assert_eq!(
            projection_entry(dense).to_bytes(),
            b"leleka_iq4_nl_q8_1_dense"
        );
        assert_eq!(
            projection_entry(routed).to_bytes(),
            b"leleka_iq4_nl_q8_1_routed"
        );
    }
    #[test]
    fn iq4_xs_dense_and_routed_select_distinct_entries_from_one_asset() {
        let dense = ProjectionKind::Dense(DenseFormat::IQ4_XS);
        let routed = ProjectionKind::Routed(RoutedFormat::IQ4_XS);
        let bytes = concat!(include_str!("iq4_xs_q8_1.ptx"), "\0").as_bytes();
        assert_eq!(projection_ptx(dense), Some(bytes));
        assert_eq!(projection_ptx(routed), Some(bytes));
        assert_eq!(validate_projection_ptx(bytes), Ok(()));
        assert_eq!(
            projection_entry(dense).to_bytes(),
            b"leleka_iq4_xs_q8_1_dense"
        );
        assert_eq!(
            projection_entry(routed).to_bytes(),
            b"leleka_iq4_xs_q8_1_routed"
        );
    }
    #[test]
    fn packed_alignment_extents_and_overlap() {
        assert_eq!(BufferHandle(2).validate_projection_extent(34, 2), Ok(()));
        assert_eq!(
            BufferHandle(2).validate_projection_extent(4, 4),
            Err(Error::InvalidProjectionShape)
        );
        assert_eq!(
            BufferHandle(u64::MAX - 1).validate_projection_extent(4, 2),
            Err(Error::InvalidProjectionShape)
        );
        assert!(BufferHandle(16).overlaps(8, BufferHandle(12), 8));
        assert!(!BufferHandle(16).overlaps(8, BufferHandle(8), 8));
    }
    #[test]
    fn common_projection_raw_owner_keeps_exact_parameter_widths() {
        let args = ProjectionArguments::new(
            BufferHandle(11),
            BufferHandle(22),
            BufferHandle(33),
            129,
            u32::MAX,
        );
        let pointer = args.storage.as_ptr();
        let moved = vec![args].pop().unwrap();
        let churn: Vec<_> = (0..1024).map(|_| Box::new([7u64; 8])).collect();
        std::hint::black_box(churn);
        assert_eq!(moved.storage.as_ptr(), pointer);
        // SAFETY: live privately raw-owned fixed fields, read their exact widths.
        unsafe {
            for (i, v) in [11u64, 22, 33].into_iter().enumerate() {
                assert_eq!(*(*pointer).parameters[i].cast::<u64>(), v);
            }
            assert_eq!(*(*pointer).parameters[3].cast::<u32>(), 129);
            assert_eq!(*(*pointer).parameters[4].cast::<u32>(), u32::MAX);
        }
    }
}

// Closed byte-transport ABI, raw-owned stable storage with no self-reference retagging.
#[repr(C)]
struct QsaSelectedStorage {
    pointers: [u64; 5],
    layer: u32,
    count: u32,
    parameters: [*mut std::ffi::c_void; 7],
}
pub(crate) struct QsaSelectedArguments(std::ptr::NonNull<QsaSelectedStorage>);
impl QsaSelectedArguments {
    pub(crate) fn new(handles: [BufferHandle; 5], layer: u32, count: u32) -> Self {
        let raw = Box::into_raw(Box::new(QsaSelectedStorage {
            pointers: handles.map(|h| h.0),
            layer,
            count,
            parameters: [std::ptr::null_mut(); 7],
        }));
        // SAFETY: unique stable Box allocation; no references after raw field pointers form.
        unsafe {
            for i in 0..5 {
                (*raw).parameters[i] = (&raw mut (*raw).pointers[i]).cast();
            }
            (*raw).parameters[5] = (&raw mut (*raw).layer).cast();
            (*raw).parameters[6] = (&raw mut (*raw).count).cast();
        }
        Self(std::ptr::NonNull::new(raw).expect("Box is non-null"))
    }
    fn parameters(&mut self) -> *mut *mut std::ffi::c_void {
        // SAFETY: raw-owned storage retained through final completion/restoration or forgotten.
        unsafe { (&raw mut (*self.0.as_ptr()).parameters).cast() }
    }
}
impl Drop for QsaSelectedArguments {
    fn drop(&mut self) {
        // SAFETY: sole owner; ambiguity permanently retains this allocation instead of dropping.
        unsafe {
            drop(Box::from_raw(self.0.as_ptr()));
        }
    }
}

struct HeadGreedyStorage {
    pointers: [u64; 2],
    parameters: [*mut std::ffi::c_void; 2],
}
pub(crate) struct HeadGreedyArguments(std::ptr::NonNull<HeadGreedyStorage>);
impl HeadGreedyArguments {
    pub(crate) fn new(source: BufferHandle, output: BufferHandle) -> Self {
        let raw = Box::into_raw(Box::new(HeadGreedyStorage {
            pointers: [source.0, output.0],
            parameters: [std::ptr::null_mut(); 2],
        }));
        // SAFETY: uniquely owned stable Box; only raw field pointers form.
        unsafe {
            (*raw).parameters[0] = (&raw mut (*raw).pointers[0]).cast();
            (*raw).parameters[1] = (&raw mut (*raw).pointers[1]).cast();
        }
        Self(std::ptr::NonNull::new(raw).expect("Box non-null"))
    }
    fn parameters(&mut self) -> *mut *mut std::ffi::c_void {
        // SAFETY: retained unique owner through completed launch or permanent leak.
        unsafe { (&raw mut (*self.0.as_ptr()).parameters).cast() }
    }
}
impl Drop for HeadGreedyArguments {
    fn drop(&mut self) {
        // SAFETY: sole owner, uncertain completion retains this entire allocation.
        unsafe {
            drop(Box::from_raw(self.0.as_ptr()));
        }
    }
}

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "original_expert_stager_ffi.rs"]
pub(crate) mod original_stager;

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "original_file_expert_source_ffi.rs"]
pub(crate) mod original_file_source;

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "deferred_status_ffi.rs"]
pub(crate) mod deferred_status;
