//! GPU load for the operator (`leleka status`): utilisation, VRAM, power and clock through NVML, loaded with `dlopen`
//! so a host without the library simply reports nothing. Read-only queries; nothing here touches a CUDA context.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NvmlSample {
    pub index: u32,
    pub util_pct: u32,
    pub mem_util_pct: u32,
    pub vram_used_mib: u64,
    pub vram_total_mib: u64,
    pub power_w: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub temp_c: Option<u32>,
    pub name: Option<String>,
    pub mem_clock_mhz: Option<u32>,
    /// PCIe throughput over NVML's sampling window (20 ms), KiB/s.
    pub pcie_tx_kb_s: Option<u32>,
    pub pcie_rx_kb_s: Option<u32>,
    /// `nvmlClocksThrottleReason*` bit mask.
    pub throttle_reasons: Option<u64>,
    pub power_limits: NvmlPowerLimits,
}

/// The board's power limits in watts, as far as the driver reports them. Read only: nothing here sets a limit.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NvmlPowerLimits {
    /// The limit the driver enforces now.
    pub enforced_w: Option<f64>,
    pub default_w: Option<f64>,
    pub max_w: Option<f64>,
}

/// A reusable handle to NVML's device `index`; `None` when the library, the symbols or the device are missing.
pub struct Nvml(imp::Handle);

impl Nvml {
    pub fn open(index: u32) -> Option<Nvml> {
        imp::Handle::open(index).map(Nvml)
    }
    pub fn sample(&self) -> Option<NvmlSample> {
        self.0.sample()
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[allow(unsafe_code)]
mod imp {
    use super::{NvmlPowerLimits, NvmlSample};
    use libc::{c_int, c_uint, c_void};

    type Init = unsafe extern "C" fn() -> c_int;
    type GetHandle = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int;
    #[repr(C)]
    #[derive(Default)]
    struct Utilization {
        gpu: c_uint,
        memory: c_uint,
    }
    #[repr(C)]
    #[derive(Default)]
    struct MemoryInfo {
        total: u64,
        free: u64,
        used: u64,
    }
    type GetUtilization = unsafe extern "C" fn(*mut c_void, *mut Utilization) -> c_int;
    type GetMemory = unsafe extern "C" fn(*mut c_void, *mut MemoryInfo) -> c_int;
    type GetPower = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;
    type GetClock = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;
    type GetTemperature = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;
    type GetName = unsafe extern "C" fn(*mut c_void, *mut std::ffi::c_char, c_uint) -> c_int;
    type GetPcie = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;
    type GetThrottle = unsafe extern "C" fn(*mut c_void, *mut u64) -> c_int;
    type GetLimitRange = unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut c_uint) -> c_int;
    const NVML_CLOCK_SM: c_uint = 1;
    const NVML_CLOCK_MEM: c_uint = 2;
    const NVML_PCIE_UTIL_TX_BYTES: c_uint = 0;
    const NVML_PCIE_UTIL_RX_BYTES: c_uint = 1;
    const NVML_TEMPERATURE_GPU: c_uint = 0;

    pub(super) struct Handle {
        library: *mut c_void,
        device: *mut c_void,
        index: u32,
        utilization: GetUtilization,
        memory: GetMemory,
        power: Option<GetPower>,
        clock: Option<GetClock>,
        temperature: Option<GetTemperature>,
        pcie: Option<GetPcie>,
        throttle: Option<GetThrottle>,
        limits: LimitQueries,
        name: Option<String>,
    }

    // SAFETY: NVML's query functions are thread-safe after nvmlInit; the handle is plain data and the library stays
    // loaded.
    unsafe impl Send for Handle {}
    unsafe impl Sync for Handle {}

    fn symbol(library: *mut c_void, name: &std::ffi::CStr) -> Option<*mut c_void> {
        // SAFETY: a live dlopen handle and a static C name.
        let address = unsafe { libc::dlsym(library, name.as_ptr()) };
        (!address.is_null()).then_some(address)
    }

    /// The NVML entry points: the first four are required, the rest degrade the sample to `None` fields.
    struct Symbols {
        init: Init,
        get_handle: GetHandle,
        utilization: GetUtilization,
        memory: GetMemory,
        power: Option<GetPower>,
        clock: Option<GetClock>,
        temperature: Option<GetTemperature>,
        pcie: Option<GetPcie>,
        throttle: Option<GetThrottle>,
        get_name: Option<GetName>,
    }

    /// The power-limit queries, each optional: a driver or board may not answer one of them.
    struct LimitQueries {
        enforced: Option<GetPower>,
        default: Option<GetPower>,
        range: Option<GetLimitRange>,
    }

    fn load_limit_queries(library: *mut c_void) -> LimitQueries {
        // SAFETY: each transmute names the documented NVML C signature of the symbol it loads.
        unsafe {
            let milliwatts = |name| symbol(library, name).map(|p| std::mem::transmute::<*mut c_void, GetPower>(p));
            LimitQueries {
                enforced: milliwatts(c"nvmlDeviceGetEnforcedPowerLimit"),
                default: milliwatts(c"nvmlDeviceGetPowerManagementDefaultLimit"),
                range: symbol(library, c"nvmlDeviceGetPowerManagementLimitConstraints")
                    .map(|p| std::mem::transmute::<*mut c_void, GetLimitRange>(p)),
            }
        }
    }

    fn open_library() -> *mut c_void {
        // SAFETY: fixed library names and flags.
        unsafe {
            let first = libc::dlopen(c"libnvidia-ml.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if first.is_null() {
                libc::dlopen(c"libnvidia-ml.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
            } else {
                first
            }
        }
    }

    fn load_symbols(library: *mut c_void) -> Option<Symbols> {
        // SAFETY: each transmute names the documented NVML C signature of the symbol it loads.
        unsafe {
            let init: Init = std::mem::transmute(symbol(library, c"nvmlInit_v2")?);
            let get_handle: GetHandle = std::mem::transmute(symbol(library, c"nvmlDeviceGetHandleByIndex_v2")?);
            let utilization: GetUtilization = std::mem::transmute(symbol(library, c"nvmlDeviceGetUtilizationRates")?);
            let memory: GetMemory = std::mem::transmute(symbol(library, c"nvmlDeviceGetMemoryInfo")?);
            let power =
                symbol(library, c"nvmlDeviceGetPowerUsage").map(|p| std::mem::transmute::<*mut c_void, GetPower>(p));
            let clock =
                symbol(library, c"nvmlDeviceGetClockInfo").map(|p| std::mem::transmute::<*mut c_void, GetClock>(p));
            let temperature = symbol(library, c"nvmlDeviceGetTemperature")
                .map(|p| std::mem::transmute::<*mut c_void, GetTemperature>(p));
            let pcie =
                symbol(library, c"nvmlDeviceGetPcieThroughput").map(|p| std::mem::transmute::<*mut c_void, GetPcie>(p));
            // Renamed from ...ClocksThrottleReasons to ...ClocksEventReasons in R535; either answers.
            let throttle = symbol(library, c"nvmlDeviceGetCurrentClocksEventReasons")
                .or_else(|| symbol(library, c"nvmlDeviceGetCurrentClocksThrottleReasons"))
                .map(|p| std::mem::transmute::<*mut c_void, GetThrottle>(p));
            let get_name =
                symbol(library, c"nvmlDeviceGetName").map(|p| std::mem::transmute::<*mut c_void, GetName>(p));
            Some(Symbols { init, get_handle, utilization, memory, power, clock, temperature, pcie, throttle, get_name })
        }
    }

    impl Handle {
        pub(super) fn open(index: u32) -> Option<Handle> {
            let library = open_library();
            if library.is_null() {
                return None;
            }
            let built = load_symbols(library).and_then(|symbols| Self::connect(library, index, symbols));
            if built.is_none() {
                // SAFETY: the reference this call opened.
                unsafe {
                    libc::dlclose(library);
                }
            }
            built
        }

        fn connect(library: *mut c_void, index: u32, symbols: Symbols) -> Option<Handle> {
            let mut device: *mut c_void = std::ptr::null_mut();
            // SAFETY: both functions are the symbols loaded from this live library with their documented C
            // signatures, and `device` is a valid out-pointer.
            let ready = unsafe { (symbols.init)() == 0 && (symbols.get_handle)(index, &mut device) == 0 };
            if !ready || device.is_null() {
                return None;
            }
            // The board name does not change: read it once.
            let name = symbols.get_name.and_then(|f| board_name(f, device));
            Some(Handle {
                library,
                device,
                index,
                utilization: symbols.utilization,
                memory: symbols.memory,
                power: symbols.power,
                clock: symbols.clock,
                temperature: symbols.temperature,
                pcie: symbols.pcie,
                throttle: symbols.throttle,
                limits: load_limit_queries(library),
                name,
            })
        }

        pub(super) fn sample(&self) -> Option<NvmlSample> {
            let mut utilization = Utilization::default();
            let mut memory = MemoryInfo::default();
            // SAFETY: valid device handle, correctly sized out-parameters.
            let (ok_util, ok_mem) = unsafe {
                ((self.utilization)(self.device, &mut utilization) == 0, (self.memory)(self.device, &mut memory) == 0)
            };
            if !ok_util && !ok_mem {
                return None;
            }
            Some(NvmlSample {
                index: self.index,
                util_pct: utilization.gpu,
                mem_util_pct: utilization.memory,
                vram_used_mib: memory.used >> 20,
                vram_total_mib: memory.total >> 20,
                power_w: self.watts(self.power),
                sm_clock_mhz: self.clock_mhz(NVML_CLOCK_SM),
                temp_c: self.temp_c(),
                name: self.name.clone(),
                mem_clock_mhz: self.clock_mhz(NVML_CLOCK_MEM),
                pcie_tx_kb_s: self.pcie_kb_s(NVML_PCIE_UTIL_TX_BYTES),
                pcie_rx_kb_s: self.pcie_kb_s(NVML_PCIE_UTIL_RX_BYTES),
                throttle_reasons: self.throttle_reasons(),
                power_limits: self.power_limits(),
            })
        }

        fn power_limits(&self) -> NvmlPowerLimits {
            NvmlPowerLimits {
                enforced_w: self.watts(self.limits.enforced),
                default_w: self.watts(self.limits.default),
                max_w: self.max_limit_w(),
            }
        }

        fn max_limit_w(&self) -> Option<f64> {
            self.limits.range.and_then(|f| {
                let (mut least, mut most): (c_uint, c_uint) = (0, 0);
                // SAFETY: a valid device handle and two correctly typed out-parameters.
                (unsafe { f(self.device, &mut least, &mut most) } == 0).then(|| f64::from(most) / 1000.0)
            })
        }

        /// One of the queries that answer in milliwatts.
        fn watts(&self, query: Option<GetPower>) -> Option<f64> {
            query.and_then(|f| {
                let mut milliwatts: c_uint = 0;
                // SAFETY: a valid device handle and a correctly typed out-parameter.
                (unsafe { f(self.device, &mut milliwatts) } == 0).then(|| f64::from(milliwatts) / 1000.0)
            })
        }

        fn clock_mhz(&self, clock: c_uint) -> Option<c_uint> {
            self.clock.and_then(|f| {
                let mut mhz: c_uint = 0;
                // SAFETY: a valid device handle and a correctly typed out-parameter.
                (unsafe { f(self.device, clock, &mut mhz) } == 0).then_some(mhz)
            })
        }

        fn temp_c(&self) -> Option<c_uint> {
            self.temperature.and_then(|f| {
                let mut degrees: c_uint = 0;
                // SAFETY: a valid device handle and a correctly typed out-parameter.
                (unsafe { f(self.device, NVML_TEMPERATURE_GPU, &mut degrees) } == 0).then_some(degrees)
            })
        }

        fn pcie_kb_s(&self, counter: c_uint) -> Option<c_uint> {
            self.pcie.and_then(|f| {
                let mut kb_s: c_uint = 0;
                // SAFETY: a valid device handle and a correctly typed out-parameter.
                (unsafe { f(self.device, counter, &mut kb_s) } == 0).then_some(kb_s)
            })
        }

        fn throttle_reasons(&self) -> Option<u64> {
            self.throttle.and_then(|f| {
                let mut mask: u64 = 0;
                // SAFETY: a valid device handle and a correctly typed out-parameter.
                (unsafe { f(self.device, &mut mask) } == 0).then_some(mask)
            })
        }
    }

    fn board_name(f: GetName, device: *mut c_void) -> Option<String> {
        let mut buffer = [0 as std::ffi::c_char; 96];
        // SAFETY: a valid device handle and a buffer of the length passed; NVML NUL-terminates it on success.
        unsafe {
            (f(device, buffer.as_mut_ptr(), buffer.len() as c_uint) == 0)
                .then(|| std::ffi::CStr::from_ptr(buffer.as_ptr()).to_string_lossy().into_owned())
                .filter(|name| !name.is_empty())
        }
    }

    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: the reference `open` took; NVML stays initialised for the process, which is harmless.
            unsafe {
                libc::dlclose(self.library);
            }
        }
    }
}

#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")))]
mod imp {
    use super::NvmlSample;
    pub(super) struct Handle;
    impl Handle {
        pub(super) fn open(_index: u32) -> Option<Handle> {
            None
        }
        pub(super) fn sample(&self) -> Option<NvmlSample> {
            None
        }
    }
}
