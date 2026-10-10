//! Private audited C ABI boundary. No host or device pointers are exported.
//! Behavior references: CUDA Driver API archive 13.0.1 context management,
//! memory management, and api-sync-behavior.html. Exact create/pointer ABI was
//! checked against the official pinned CUDA 13.0.88 cuda.h (line 25633 declares
//! cuCtxCreate_v2 with THREE arguments; line 90 maps today's cuCtxCreate alias
//! to cuCtxCreate_v4; line 274 defines the 64-bit CUdeviceptr). This header is
//! verification evidence only and is not a production dependency. Do not infer
//! a fixed export ABI from the newer alias.

use crate::{DenseFormat, Error, FixedOperation, ProjectionKind, Result, RoutedFormat};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ContextHandle(usize);
#[cfg(all(
    test,
    not(all(
        feature = "cuda-driver",
        target_os = "linux",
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
        target_os = "linux",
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
        target_os = "linux",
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
        target_os = "linux",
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

#[cfg(all(
    feature = "cuda-driver",
    target_os = "linux",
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
    type MemAllocV2 = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
    type MemFreeV2 = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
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
        allocate: MemAllocV2,
        free: MemFreeV2,
        copy_from: MemcpyHtoDV2,
        copy_to: MemcpyDtoHV2,
        copy_moe_down: MemcpyDtoDV2,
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
    impl Api {
        pub(crate) fn load_qwen_module(
            &self,
            asset: &crate::qwen_ffi::Asset,
        ) -> Result<ModuleHandle> {
            asset.validate(asset.operation)?;
            let mut module = std::ptr::null_mut();
            // SAFETY: validated immutable closed-map NUL-terminated PTX and
            // current owning context. No caller can supply this asset.
            check("cuModuleLoadData", unsafe {
                (self.load_module)(&mut module, asset.ptx.as_ptr().cast())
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
                allocate: symbol!(library, c"cuMemAlloc_v2", MemAllocV2),
                free: symbol!(library, c"cuMemFree_v2", MemFreeV2),
                copy_from: symbol!(library, c"cuMemcpyHtoD_v2", MemcpyHtoDV2),
                copy_to: symbol!(library, c"cuMemcpyDtoH_v2", MemcpyDtoHV2),
                copy_moe_down: symbol!(library, c"cuMemcpyDtoD_v2", MemcpyDtoDV2),
                load_module: symbol!(library, c"cuModuleLoadData", ModuleLoadData),
                get_function: symbol!(library, c"cuModuleGetFunction", ModuleGetFunction),
                unload_module: symbol!(library, c"cuModuleUnload", ModuleUnload),
                launch_kernel: symbol!(library, c"cuLaunchKernel", LaunchKernel),
                _library: library,
            })
        }
        pub(crate) fn load_fixed_module(&self, operation: FixedOperation) -> Result<ModuleHandle> {
            let bytes = match operation {
                FixedOperation::CommonQuantize => COMMON_QUANTIZER_PTX,
                FixedOperation::Projection(kind) => {
                    projection_ptx(kind).ok_or(Error::UnsupportedProjection)?
                }
                FixedOperation::VectorAdd => FIXED_PTX,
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
                (self.load_module)(&mut module, bytes.as_ptr().cast())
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
                        FixedOperation::Projection(kind) => projection_entry(kind),
                        FixedOperation::VectorAdd => c"leleka_vector_add_f32",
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
            // SAFETY: caller guard makes its live owned context current.
            check("cuCtxSynchronize", unsafe { (self.synchronize)() })
        }
        pub(crate) fn allocate(&self, bytes: usize) -> Result<BufferHandle> {
            let mut ptr = 0;
            // SAFETY: current-context guard; nonzero, bounded size validated
            // before mutation; valid u64 CUdeviceptr output on Linux64.
            check("cuMemAlloc_v2", unsafe { (self.allocate)(&mut ptr, bytes) })?;
            if ptr == 0 {
                return Err(Error::InvalidDriverValue("cuMemAlloc_v2"));
            }
            Ok(BufferHandle(ptr))
        }
        pub(crate) fn free(&self, buffer: BufferHandle) -> Result<()> {
            // SAFETY: uniquely owned allocation, owner context is current.
            // Poisoned/uncertain contexts never enter this operation.
            check("cuMemFree_v2", unsafe { (self.free)(buffer.0) })
        }
        pub(crate) fn copy_from(&self, buffer: BufferHandle, owned: &[u8]) -> Result<()> {
            // SAFETY: buffer owner is current, exact allocation size checked,
            // and the caller owns this staging allocation. It synchronizes on
            // both success/error and leaks staging on ambiguous completion, so
            // the pointer stays valid even if the call retains it after return.
            check("cuMemcpyHtoD_v2", unsafe {
                (self.copy_from)(buffer.0, owned.as_ptr().cast(), owned.len())
            })
        }
        pub(crate) fn copy_to(&self, buffer: BufferHandle, owned: &mut [u8]) -> Result<()> {
            // SAFETY: valid owned writable staging of exactly the allocation
            // size; current owner context; caller synchronizes or leaks as
            // above. No borrowed output is passed directly to the driver.
            check("cuMemcpyDtoH_v2", unsafe {
                (self.copy_to)(owned.as_mut_ptr().cast(), buffer.0, owned.len())
            })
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
            check("cuMemcpyDtoD_v2", unsafe {
                (self.copy_moe_down)(destination.0, source.0, 10_240)
            })
        }
    }
}
#[cfg(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
))]
pub(crate) use enabled::Api;

#[cfg(not(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
)))]
pub(crate) struct Api;
#[cfg(not(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
)))]
impl Api {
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
    pub(crate) fn copy_moe_down(&self, _: BufferHandle, _: BufferHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
}

#[cfg(test)]
mod tests {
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
