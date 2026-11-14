//! Devices, model compilation and inference requests.

use super::{Arc, CStr, CString, Element, Error, OpenVino, RawDevices, Tensor, c_void, cstring};

/// An OpenVINO core: device discovery and model compilation.
pub struct Core {
    pub(super) ov: Arc<OpenVino>,
    pub(super) raw: *mut c_void,
    pub(super) cache_dir: Option<CString>,
}

// SAFETY: the core is used from one thread at a time (no Sync), and moving it between threads is allowed by
// the C API.
unsafe impl Send for Core {}

impl Core {
    pub fn new(ov: &Arc<OpenVino>) -> Result<Self, Error> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out pointer.
        ov.check(unsafe { (ov.fns.core.core_create)(&mut raw) }, "ov_core_create")?;
        Ok(Self {
            ov: ov.clone(),
            raw,
            cache_dir: None,
        })
    }

    /// Keep compiled blobs in `dir` (OpenVINO's `CACHE_DIR` property): compiling the same model again, in this
    /// or a later process, imports the blob instead of compiling.
    pub fn with_cache_dir(mut self, dir: &std::path::Path) -> Result<Self, Error> {
        std::fs::create_dir_all(dir).map_err(|e| Error::Invalid(format!("{}: {e}", dir.display())))?;
        self.cache_dir = Some(cstring(&dir.to_string_lossy())?);
        Ok(self)
    }

    /// Names of the devices OpenVINO can use, such as `CPU`, `GPU`, `NPU`.
    pub fn devices(&self) -> Result<Vec<String>, Error> {
        let mut raw = RawDevices {
            devices: std::ptr::null_mut(),
            size: 0,
        };
        // SAFETY: valid core and out pointer.
        self.ov.check(
            unsafe { (self.ov.fns.devices.get_devices)(self.raw, &mut raw) },
            "ov_core_get_available_devices",
        )?;
        let names = (0..raw.size)
            // SAFETY: the array holds `size` NUL-terminated strings until it is freed below.
            .map(|i| {
                unsafe { CStr::from_ptr(*raw.devices.add(i)) }
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        // SAFETY: the structure was filled by the call above and is freed once.
        unsafe { (self.ov.fns.devices.free_devices)(&mut raw) };
        Ok(names)
    }

    /// A string property of a device, such as `FULL_DEVICE_NAME`.
    pub fn property(&self, device: &str, key: &str) -> Result<String, Error> {
        let (d, k) = (cstring(device)?, cstring(key)?);
        let mut out = std::ptr::null_mut();
        // SAFETY: valid core, NUL-terminated strings and out pointer.
        self.ov.check(
            unsafe { (self.ov.fns.devices.get_property)(self.raw, d.as_ptr(), k.as_ptr(), &mut out) },
            "ov_core_get_property",
        )?;
        // SAFETY: on success `out` is a NUL-terminated string allocated by the library, freed once.
        let value = unsafe { CStr::from_ptr(out) }.to_string_lossy().into_owned();
        unsafe { (self.ov.fns.devices.free_str)(out) };
        Ok(value)
    }

    /// Compile the IR model `xml` whose constants are in `weights` for `device`.
    pub fn compile(&self, device: &str, xml: &str, weights: &[u8]) -> Result<Compiled, Error> {
        let wt = Tensor::from_bytes(&self.ov, Element::U8, &[weights.len().max(1) as i64], weights)?;
        let mut model = std::ptr::null_mut();
        // SAFETY: valid core, the XML text with its length, a valid tensor and an out pointer.
        self.ov.check(
            unsafe { (self.ov.fns.model.read_model_mem)(self.raw, xml.as_ptr().cast(), xml.len(), wt.raw, &mut model) },
            "ov_core_read_model_from_memory_buffer",
        )?;
        let compiled = self.compile_model(model, device);
        // SAFETY: the model was created above and is not needed once compiled (or if compiling failed).
        unsafe { (self.ov.fns.model.model_free)(model) };
        Ok(Compiled {
            ov: self.ov.clone(),
            raw: compiled?,
        })
    }

    /// Compile the read model `model` for `device`, with the cache directory when one is set.
    fn compile_model(&self, model: *mut c_void, device: &str) -> Result<*mut c_void, Error> {
        let d = cstring(device)?;
        let mut compiled = std::ptr::null_mut();
        let key = cstring("CACHE_DIR")?;
        // SAFETY: valid core, model and device name; the variadic tail is empty or one (key, value) pair of
        // NUL-terminated strings that live through the call, announced by the count of 2 (the C API counts the
        // arguments, not the pairs).
        let status = unsafe {
            match &self.cache_dir {
                Some(dir) => (self.ov.fns.compile.compile)(
                    self.raw,
                    model,
                    d.as_ptr(),
                    2usize,
                    &mut compiled,
                    key.as_ptr(),
                    dir.as_ptr(),
                ),
                None => (self.ov.fns.compile.compile)(self.raw, model, d.as_ptr(), 0usize, &mut compiled),
            }
        };
        self.ov.check(status, "ov_core_compile_model")?;
        Ok(compiled)
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        // SAFETY: created by ov_core_create, freed once.
        unsafe { (self.ov.fns.core.core_free)(self.raw) };
    }
}

/// A model compiled for a device.
pub struct Compiled {
    pub(super) ov: Arc<OpenVino>,
    pub(super) raw: *mut c_void,
}

// SAFETY: as for `Core`.
unsafe impl Send for Compiled {}

impl Compiled {
    pub fn request(&self) -> Result<Request, Error> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid compiled model and out pointer.
        self.ov.check(
            unsafe { (self.ov.fns.request.new_request)(self.raw, &mut raw) },
            "ov_compiled_model_create_infer_request",
        )?;
        Ok(Request {
            ov: self.ov.clone(),
            raw,
        })
    }
}

impl Drop for Compiled {
    fn drop(&mut self) {
        // SAFETY: created by ov_core_compile_model, freed once.
        unsafe { (self.ov.fns.compile.compiled_free)(self.raw) };
    }
}

/// An inference request: set the inputs, run, read the outputs.
pub struct Request {
    pub(super) ov: Arc<OpenVino>,
    pub(super) raw: *mut c_void,
}

// SAFETY: as for `Core`.
unsafe impl Send for Request {}

impl Request {
    /// Bind `tensor` as input number `index`. The request reads it at every `infer` until it is replaced,
    /// so the tensor must stay alive (and may be rewritten between runs).
    pub fn set_input(&mut self, index: usize, tensor: &Tensor) -> Result<(), Error> {
        // SAFETY: valid request and tensor.
        self.ov.check(
            unsafe { (self.ov.fns.request.set_input)(self.raw, index, tensor.raw) },
            "ov_infer_request_set_input_tensor_by_index",
        )
    }

    pub fn infer(&mut self) -> Result<(), Error> {
        // SAFETY: valid request.
        self.ov
            .check(unsafe { (self.ov.fns.request.infer)(self.raw) }, "ov_infer_request_infer")
    }

    /// Output number `index` of the last run. The tensor is owned by the caller (a handle to the request's
    /// buffer): read it before the next `infer`.
    pub fn output(&self, index: usize) -> Result<Tensor, Error> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid request and out pointer.
        self.ov.check(
            unsafe { (self.ov.fns.request.get_output)(self.raw, index, &mut raw) },
            "ov_infer_request_get_output_tensor_by_index",
        )?;
        Ok(Tensor {
            ov: self.ov.clone(),
            raw,
            bytes: usize::MAX,
        })
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        // SAFETY: created by ov_compiled_model_create_infer_request, freed once.
        unsafe { (self.ov.fns.request.request_free)(self.raw) };
    }
}
