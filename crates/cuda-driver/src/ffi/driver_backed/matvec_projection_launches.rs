//! Real-driver kernel launches of the dense path: module unload, generic launch, matvec, Q8 quantize, Q5 / Q6 and
//! dense / grouped projections, grouped SwiGLU and the GR read guard, each with its grid and arguments checked.

use super::{
    Api, FunctionHandle, GrReadGuardArguments, LaunchArguments, MatvecArguments, ModuleHandle, ProjectionArguments,
    Q5ProjectionArguments, Q6ProjectionArguments, Q8QuantizeArguments, Result, c_void, check,
};

impl Api {
    pub(crate) fn unload(&self, module: ModuleHandle) -> Result<()> {
        // SAFETY: usable handle was consumed before this single attempt,
        // current context owns it, and all prior work completed. It is
        // never retried or reused even when unload reports failure.
        check("cuModuleUnload", unsafe { (self.unload_module)(module.0 as *mut c_void) })
    }
    pub(crate) fn launch(&self, function: FunctionHandle, grid: u32, arguments: &mut LaunchArguments) -> Result<()> {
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
}
