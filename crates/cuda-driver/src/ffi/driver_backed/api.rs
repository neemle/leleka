//! Api calls of the real driver for the fixed-function kernels of the MMQ family: memory info, MMQ capability and
//! shared-memory limit, IQ3 native integer, resident d4 and head-greedy module loads and launches.

use super::{
    Api, CuDevice, CuResult, Error, FunctionHandle, HeadGreedyArguments, Iq3NativeIntegerArguments, MemGetInfoV2,
    ModuleHandle, Result, c_int, c_void, check,
};

impl Api {
    /// The dynamic shared-memory sizes an MMQ kernel may be raised to: a closed list.
    const MMQ_SHARED_BYTES: [u32; 22] = [
        40992, 42048, 43104, 44160, 45216, 46272, 48384, 45088, 46144, 47200, 48256, 49312, 50368, 52480, 51520, 53632,
        55616, 55744, 57728, 57856, 59840, 61952,
    ];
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
    /// `(major, minor)` of the device of the current context.
    pub(crate) fn compute_capability(&self) -> Result<(i32, i32)> {
        let library = &self._library;
        let get = symbol!(library, c"cuCtxGetDevice", unsafe extern "C" fn(*mut c_int) -> CuResult);
        let attr =
            symbol!(library, c"cuDeviceGetAttribute", unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult);
        let (mut device, mut major, mut minor) = (0, 0, 0);
        // SAFETY: fixed optional Driver ABI, owner context current, valid outputs; 75/76 are the capability selectors.
        unsafe {
            check("cuCtxGetDevice", get(&mut device))?;
            check("cuDeviceGetAttribute", attr(&mut major, 75, device))?;
            check("cuDeviceGetAttribute", attr(&mut minor, 76, device))?;
        }
        Ok((major, minor))
    }
    pub(crate) fn mmq_capabilities(&self) -> Result<u32> {
        let library = &self._library;
        let get = symbol!(library, c"cuCtxGetDevice", unsafe extern "C" fn(*mut c_int) -> CuResult);
        let attr =
            symbol!(library, c"cuDeviceGetAttribute", unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult);
        let mut device = 0;
        // SAFETY: fixed optional Driver ABI, owner context current, valid output.
        check("cuCtxGetDevice", unsafe { get(&mut device) })?;
        let mut values = [0; 4];
        for (slot, key) in values.iter_mut().zip([75, 76, 97, 16]) {
            // SAFETY: fixed capability selectors and live device returned above.
            check("cuDeviceGetAttribute", unsafe { attr(slot, key, device) })?;
        }
        if !crate::arch_ptx::mmq_cc_ok(values[0], values[1]) || values[2] < 52480 || !(1..=4096).contains(&values[3]) {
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
            Some((f, j)) if fixup => f.fixup_entry(j)?,
            Some((f, j)) => f.entry(j)?,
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
        if !Self::MMQ_SHARED_BYTES.contains(&bytes) {
            return Err(Error::InvalidProjectionShape);
        }
        let library = &self._library;
        let set = symbol!(library, c"cuFuncSetAttribute", unsafe extern "C" fn(*mut c_void, c_int, c_int) -> CuResult);
        // SAFETY: fixed attribute8, admitted shared bytes and live owned function.
        check("cuFuncSetAttribute", unsafe { set(function.0 as *mut c_void, 8, bytes as c_int) })
    }
    pub(crate) fn load_iq3_native_integer(&self) -> Result<ModuleHandle> {
        let ptx = crate::mmq::resident::native_integer::asset()?;
        let mut m = std::ptr::null_mut();
        // SAFETY: ROOT-sealed fixed NUL PTX, actual owning current Context.
        check("cuModuleLoadData", unsafe { (self.load_module)(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast()) })?;
        ModuleHandle::qwen_success(m as usize)
    }
    pub(crate) fn iq3_native_integer_function(&self, m: ModuleHandle, reduce: bool) -> Result<FunctionHandle> {
        let name = if reduce { c"leleka_iq3_native_order_reduce" } else { c"leleka_iq3_native_integer_dot" };
        let mut f = std::ptr::null_mut();
        // SAFETY: closed fixed two-entry map in actual owned module.
        check("cuModuleGetFunction", unsafe { (self.get_function)(&mut f, m.0 as *mut c_void, name.as_ptr()) })?;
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
        let (x, y, z, by) = if reduce { (160, tokens, 1, 4) } else { (40, tokens.div_ceil(8), 80, 1) };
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
        check("cuModuleLoadData", unsafe { (self.load_module)(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast()) })?;
        ModuleHandle::qwen_success(m as usize)
    }
    pub(crate) fn native_resident_d4_function(&self, m: ModuleHandle) -> Result<FunctionHandle> {
        let mut f = std::ptr::null_mut();
        // SAFETY: fixed entry in actual owned module.
        check("cuModuleGetFunction", unsafe {
            (self.get_function)(&mut f, m.0 as *mut c_void, c"leleka_native_resident_d4".as_ptr())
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
    pub(crate) fn head_greedy_function(&self, module: ModuleHandle, last: bool) -> Result<FunctionHandle> {
        let name = if last { c"leleka_head_final" } else { c"leleka_head_groups" };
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
}
