//! The loaded OpenVINO library and its entry points.

use super::{
    Arc, CStr, CompileFns, CoreFns, DevicesFns, Error, Fns, Library, ModelFns, RawDevices, RawShape, RequestFns,
    Status, Symbol, TensorFns, c_char, c_void,
};

/// The loaded library and its entry points.
pub struct OpenVino {
    pub(super) fns: Fns,
    pub(super) _lib: Library,
}

impl OpenVino {
    /// Load `openvino_c.dll` (or the platform's name) from `path`.
    pub fn load(path: &std::path::Path) -> Result<Arc<Self>, Error> {
        // SAFETY: loading a library runs its initialisation code; the caller names the file.
        let lib = unsafe { Library::new(path) }.map_err(|e| Error::Load(format!("{}: {e}", path.display())))?;
        let fns = Fns {
            core: load_core(&lib)?,
            devices: load_devices(&lib)?,
            model: load_model(&lib)?,
            compile: load_compile(&lib)?,
            request: load_request(&lib)?,
            tensor: load_tensor(&lib)?,
        };
        Ok(Arc::new(Self { fns, _lib: lib }))
    }

    pub(super) fn check(&self, status: Status, what: &'static str) -> Result<(), Error> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: the function returns a NUL-terminated string owned by the library, or null.
        let message = unsafe {
            let p = (self.fns.core.err_msg)();
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        Err(Error::Call { what, status, message })
    }
}

/// The library and core entry points.
fn load_core(lib: &Library) -> Result<CoreFns, Error> {
    Ok(CoreFns {
        err_msg: load!(lib, "ov_get_last_err_msg", unsafe extern "C" fn() -> *const c_char),
        core_create: load!(lib, "ov_core_create", unsafe extern "C" fn(*mut *mut c_void) -> Status),
        core_free: load!(lib, "ov_core_free", unsafe extern "C" fn(*mut c_void)),
    })
}

/// Device enumeration and properties.
fn load_devices(lib: &Library) -> Result<DevicesFns, Error> {
    Ok(DevicesFns {
        get_devices: load!(
            lib,
            "ov_core_get_available_devices",
            unsafe extern "C" fn(*const c_void, *mut RawDevices) -> Status
        ),
        free_devices: load!(lib, "ov_available_devices_free", unsafe extern "C" fn(*mut RawDevices)),
        get_property: load!(
            lib,
            "ov_core_get_property",
            unsafe extern "C" fn(*const c_void, *const c_char, *const c_char, *mut *mut c_char) -> Status
        ),
        free_str: load!(lib, "ov_free", unsafe extern "C" fn(*const c_char)),
    })
}

/// Reading a model.
fn load_model(lib: &Library) -> Result<ModelFns, Error> {
    Ok(ModelFns {
        read_model_mem: load!(
            lib,
            "ov_core_read_model_from_memory_buffer",
            unsafe extern "C" fn(*const c_void, *const c_char, usize, *const c_void, *mut *mut c_void) -> Status
        ),
        model_free: load!(lib, "ov_model_free", unsafe extern "C" fn(*mut c_void)),
    })
}

/// Compiling a model.
fn load_compile(lib: &Library) -> Result<CompileFns, Error> {
    Ok(CompileFns {
        compile: load!(
            lib,
            "ov_core_compile_model",
            unsafe extern "C" fn(
                *const c_void,
                *const c_void,
                *const c_char,
                usize,
                *mut *mut c_void,
                ...
            ) -> Status
        ),
        compiled_free: load!(lib, "ov_compiled_model_free", unsafe extern "C" fn(*mut c_void)),
    })
}

/// Inference requests.
fn load_request(lib: &Library) -> Result<RequestFns, Error> {
    Ok(RequestFns {
        new_request: load!(
            lib,
            "ov_compiled_model_create_infer_request",
            unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> Status
        ),
        request_free: load!(lib, "ov_infer_request_free", unsafe extern "C" fn(*mut c_void)),
        set_input: load!(
            lib,
            "ov_infer_request_set_input_tensor_by_index",
            unsafe extern "C" fn(*mut c_void, usize, *const c_void) -> Status
        ),
        get_output: load!(
            lib,
            "ov_infer_request_get_output_tensor_by_index",
            unsafe extern "C" fn(*const c_void, usize, *mut *mut c_void) -> Status
        ),
        infer: load!(
            lib,
            "ov_infer_request_infer",
            unsafe extern "C" fn(*mut c_void) -> Status
        ),
    })
}

/// Shapes and tensors.
fn load_tensor(lib: &Library) -> Result<TensorFns, Error> {
    Ok(TensorFns {
        shape_create: load!(
            lib,
            "ov_shape_create",
            unsafe extern "C" fn(i64, *const i64, *mut RawShape) -> Status
        ),
        shape_free: load!(lib, "ov_shape_free", unsafe extern "C" fn(*mut RawShape) -> Status),
        tensor_create: load!(
            lib,
            "ov_tensor_create",
            unsafe extern "C" fn(u32, RawShape, *mut *mut c_void) -> Status
        ),
        tensor_from_host: load!(
            lib,
            "ov_tensor_create_from_host_ptr",
            unsafe extern "C" fn(u32, RawShape, *mut c_void, *mut *mut c_void) -> Status
        ),
        tensor_data: load!(
            lib,
            "ov_tensor_data",
            unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> Status
        ),
        tensor_free: load!(lib, "ov_tensor_free", unsafe extern "C" fn(*mut c_void)),
    })
}
