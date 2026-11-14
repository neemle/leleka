// Included into `ffi::driver_backed` (see ffi.rs) so it sees `Api`'s private fields
// and the module-level imports. Linux 64-bit with the `cuda-driver` feature
// only. Closed ABI for the KAR level-decode program: the PTX is a pinned,
// compiled-in asset, entry names are fixed constants, and a caller can only
// supply buffer handles that the facade already admitted plus typed u32
// scalars. No caller-selected symbol, executable or geometry reaches here.
const _: () = assert!(cfg!(target_endian = "little"));

// 24 covers the widest closed experimental entry (18 parameters, experimental.rs); KAR's own entries use <= 8.
pub(crate) const KAR_LEVELS_MAX_ARGUMENTS: usize = 24;

pub(crate) enum KarArgument {
    Pointer(BufferHandle),
    Scalar(u32),
    // A 64-bit integer parameter (`long long`); an optional pointer left null is `Scalar64(0)`.
    Scalar64(u64),
}

struct KarLevelsStorage {
    // Every argument occupies one little-endian u64 slot; a u32 parameter reads
    // its low four bytes, a device pointer reads all eight.
    slots: [u64; KAR_LEVELS_MAX_ARGUMENTS],
    parameters: [*mut c_void; KAR_LEVELS_MAX_ARGUMENTS],
}
// Raw ownership, as in LaunchArguments: pointers into this allocation must not
// be invalidated by a Box move or reborrow, and an ambiguous completion forgets
// this owner so the table stays valid for the rest of the process.
pub(crate) struct KarLevelsArgs {
    storage: std::ptr::NonNull<KarLevelsStorage>,
}
impl KarLevelsArgs {
    pub(crate) fn new(arguments: &[KarArgument]) -> Result<Self> {
        if arguments.is_empty() || arguments.len() > KAR_LEVELS_MAX_ARGUMENTS {
            return Err(Error::InvalidQwenShape);
        }
        let mut slots = [0u64; KAR_LEVELS_MAX_ARGUMENTS];
        for (slot, argument) in slots.iter_mut().zip(arguments) {
            *slot = match argument {
                KarArgument::Pointer(handle) => handle.qwen_address(),
                KarArgument::Scalar(value) => u64::from(*value),
                KarArgument::Scalar64(value) => *value,
            };
        }
        let storage = Box::into_raw(Box::new(KarLevelsStorage {
            slots,
            parameters: [std::ptr::null_mut(); KAR_LEVELS_MAX_ARGUMENTS],
        }));
        // SAFETY: freshly allocated, uniquely raw-owned, non-null. Field
        // pointers are derived without forming a reference to the whole
        // allocation and stay valid until the single Drop below.
        unsafe {
            for i in 0..arguments.len() {
                (*storage).parameters[i] = (&raw mut (*storage).slots[i]).cast();
            }
        }
        Ok(Self {
            storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null"),
        })
    }
    fn parameters(&mut self) -> *mut *mut c_void {
        // SAFETY: the allocation is live while self is; the pointer is only
        // handed to cuLaunchKernel, which copies the argument values.
        unsafe { (&raw mut (*self.storage.as_ptr()).parameters).cast() }
    }
}
impl Drop for KarLevelsArgs {
    fn drop(&mut self) {
        // SAFETY: exactly one owner reconstructs this Box. Callers drop it only
        // before any launch or after a successful synchronization; uncertain
        // completion forgets the owner (poison + leak).
        unsafe {
            drop(Box::from_raw(self.storage.as_ptr()));
        }
    }
}

impl Api {
    pub(crate) fn load_kar_levels_module(&self, ptx: &'static [u8]) -> Result<ModuleHandle> {
        if ptx.last() != Some(&0) {
            return Err(Error::UnsupportedQwenOperation);
        }
        let mut module = std::ptr::null_mut();
        // SAFETY: caller passes the compiled-in, pin-admitted, NUL-terminated
        // PTX with the owning context current; writable module out pointer.
        check("cuModuleLoadData", unsafe {
            (self.load_module)(&mut module, crate::arch_ptx::image(ptx).as_ptr().cast())
        })?;
        ModuleHandle::qwen_success(module as usize)
    }
    pub(crate) fn kar_levels_function(
        &self,
        module: ModuleHandle,
        entry: &'static std::ffi::CStr,
    ) -> Result<FunctionHandle> {
        let mut function = std::ptr::null_mut();
        // SAFETY: live private module and a fixed static C entry name from the
        // closed constants in kar_decode_levels.rs; writable function output.
        check("cuModuleGetFunction", unsafe {
            (self.get_function)(&mut function, module.0 as *mut c_void, entry.as_ptr())
        })?;
        FunctionHandle::qwen_success(function as usize)
    }
    pub(crate) fn launch_kar_levels(
        &self,
        function: FunctionHandle,
        grid: [u32; 3],
        block: [u32; 3],
        arguments: &mut KarLevelsArgs,
    ) -> Result<()> {
        self.launch_closed(function, crate::closed_kernels_gpu::Geometry { grid, block, shared: 0 }, arguments)
    }
    /// The same closed launch with dynamic shared memory (`shared` bytes), for the legacy GEMV reductions. Every
    /// other precondition is `launch_kar_levels`'s: the facade has validated geometry, extents and aliases, and the
    /// parameter table stays alive through the caller's mandatory synchronization.
    pub(crate) fn launch_closed(
        &self,
        function: FunctionHandle,
        geometry: crate::closed_kernels_gpu::Geometry,
        arguments: &mut KarLevelsArgs,
    ) -> Result<()> {
        let crate::closed_kernels_gpu::Geometry { grid, block, shared } = geometry;
        // SAFETY: function belongs to the current context's live module; the
        // facade has validated grid/block/shared size, buffer extents/aliases
        // and scalar geometry, and the parameter table is raw-owned until after
        // the caller's mandatory synchronization (or leaked on uncertainty).
        check("cuLaunchKernel", unsafe {
            (self.launch_kernel)(
                function.0 as *mut c_void,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared,
                std::ptr::null_mut(),
                arguments.parameters(),
                std::ptr::null_mut(),
            )
        })
    }
}
