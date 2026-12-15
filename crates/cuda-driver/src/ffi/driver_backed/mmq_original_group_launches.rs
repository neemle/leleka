//! Real-driver loads and launches of the Original's grouped MMQ path: shared-memory limit query, group module and
//! function lookup, the gather and group-helper launches.

use super::{
    Api, CuDevice, CuResult, Error, FunctionHandle, MMQ_ORIGINAL_GROUP_SYMBOLS, MmqOriginalGatherArguments,
    MmqResidentArguments, ModuleHandle, Result, c_int, c_void, check, lowbit_symbol,
};

impl Api {
    pub(crate) fn mmq_original_group_shared_limit(&self) -> Result<u32> {
        let library = &self._library;
        let get = symbol!(library, c"cuCtxGetDevice", unsafe extern "C" fn(*mut c_int) -> CuResult);
        let attr =
            symbol!(library, c"cuDeviceGetAttribute", unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult);
        let mut device = 0;
        let mut limit = 0;
        // SAFETY: current real Context, fixed attribute97 and live output slots.
        check("cuCtxGetDevice", unsafe { get(&mut device) })?;
        check("cuDeviceGetAttribute", unsafe { attr(&mut limit, 97, device) })?;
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
        let lowbit = lowbit_symbol(kind, width, fixup);
        let name = match MMQ_ORIGINAL_GROUP_SYMBOLS.iter().find(|(k, w, f, _)| (*k, *w, *f) == (kind, width, fixup)) {
            Some((_, _, _, name)) => *name,
            // kind 5: the entry of the IQ1_M Gate/Up module, a plain C symbol
            None if (kind, width, fixup) == (5, 0, false) => c"leleka_iq1m_group_gate_up",
            // kind 7: the gather of the trellis module, which reorders an expert's planes as it copies them
            None if (kind, width, fixup) == (7, 0, false) => c"leleka_trellis_mmq_gather",
            None => lowbit.as_deref().ok_or(Error::InvalidProjectionShape)?,
        };
        let mut f = std::ptr::null_mut();
        // SAFETY: closed Original template symbols only, literal or built from the closed low-bit kinds and widths.
        check("cuModuleGetFunction", unsafe { (self.get_function)(&mut f, module.0 as *mut c_void, name.as_ptr()) })?;
        FunctionHandle::qwen_success(f as usize)
    }
    pub(crate) fn launch_mmq_original_gather(
        &self,
        f: FunctionHandle,
        words: u32,
        args: &mut MmqOriginalGatherArguments,
    ) -> Result<()> {
        if words == 0 || words > crate::ffi::original_enqueue::GATHER_MAX_WORDS {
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
}
