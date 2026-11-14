//! Host tensors and the helpers that build their shapes.

use super::{Arc, CString, Element, Error, OpenVino, RawShape, c_void};

/// A host tensor.
pub struct Tensor {
    pub(super) ov: Arc<OpenVino>,
    pub(super) raw: *mut c_void,
    /// Size in bytes when known (tensors created here); `usize::MAX` for output handles.
    pub(super) bytes: usize,
}

// SAFETY: as for `Core`.
unsafe impl Send for Tensor {}

pub(super) fn cstring(s: &str) -> Result<CString, Error> {
    CString::new(s).map_err(|_| Error::Invalid(format!("{s:?} contains a NUL byte")))
}

pub(super) fn with_shape<T>(
    ov: &OpenVino,
    dims: &[i64],
    f: impl FnOnce(RawShape) -> Result<T, Error>,
) -> Result<T, Error> {
    let mut shape = RawShape {
        rank: 0,
        dims: std::ptr::null_mut(),
    };
    // SAFETY: `dims` is valid for its length and `shape` is a valid out pointer.
    ov.check(
        unsafe { (ov.fns.tensor.shape_create)(dims.len() as i64, dims.as_ptr(), &mut shape) },
        "ov_shape_create",
    )?;
    // The tensor constructors copy the dimensions, so the shape can be freed right after the call.
    let result = f(RawShape {
        rank: shape.rank,
        dims: shape.dims,
    });
    // SAFETY: the shape was created above and is freed once.
    unsafe { (ov.fns.tensor.shape_free)(&mut shape) };
    result
}

impl Tensor {
    /// A new tensor owned by OpenVINO, uninitialised.
    pub fn new(ov: &Arc<OpenVino>, element: Element, dims: &[i64]) -> Result<Self, Error> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: the shape is valid for the call; `raw` is a valid out pointer.
        with_shape(ov, dims, |shape| {
            ov.check(
                unsafe { (ov.fns.tensor.tensor_create)(element as u32, shape, &mut raw) },
                "ov_tensor_create",
            )
        })?;
        let bytes = element.bytes() * dims.iter().product::<i64>().max(0) as usize;
        Ok(Self {
            ov: ov.clone(),
            raw,
            bytes,
        })
    }

    /// A new tensor holding a copy of `data`.
    pub fn from_bytes(ov: &Arc<OpenVino>, element: Element, dims: &[i64], data: &[u8]) -> Result<Self, Error> {
        let mut t = Self::new(ov, element, dims)?;
        t.write(0, data)?;
        Ok(t)
    }

    /// A tensor over caller-owned memory (not copied). The memory must outlive the tensor and the requests
    /// it is bound to.
    ///
    /// # Safety
    /// `ptr` must point to at least `element.bytes() * product(dims)` valid bytes for as long as the tensor
    /// is used, and nothing else may write them during an inference that reads them.
    pub unsafe fn over_memory(ov: &Arc<OpenVino>, element: Element, dims: &[i64], ptr: *mut u8) -> Result<Self, Error> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: forwarded from the caller's contract.
        with_shape(ov, dims, |shape| {
            ov.check(
                unsafe { (ov.fns.tensor.tensor_from_host)(element as u32, shape, ptr.cast(), &mut raw) },
                "ov_tensor_create_from_host_ptr",
            )
        })?;
        let bytes = element.bytes() * dims.iter().product::<i64>().max(0) as usize;
        Ok(Self {
            ov: ov.clone(),
            raw,
            bytes,
        })
    }

    pub(super) fn data_ptr(&self) -> Result<*mut u8, Error> {
        let mut p = std::ptr::null_mut();
        // SAFETY: valid tensor and out pointer.
        self.ov
            .check(unsafe { (self.ov.fns.tensor.tensor_data)(self.raw, &mut p) }, "ov_tensor_data")?;
        Ok(p.cast())
    }

    /// Copy `data` into the tensor at byte `offset`.
    pub fn write(&mut self, offset: usize, data: &[u8]) -> Result<(), Error> {
        if self.bytes != usize::MAX && offset.saturating_add(data.len()) > self.bytes {
            return Err(Error::Invalid(format!(
                "write of {} bytes at {offset} exceeds the tensor's {}",
                data.len(),
                self.bytes
            )));
        }
        let p = self.data_ptr()?;
        // SAFETY: the range was checked against the tensor's size; `data` is separate memory.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p.add(offset), data.len()) };
        Ok(())
    }

    /// Copy `out.len()` bytes at byte `offset` out of the tensor. For an output handle the caller vouches
    /// for the size (it knows the model's output shape).
    pub fn read(&self, offset: usize, out: &mut [u8]) -> Result<(), Error> {
        if self.bytes != usize::MAX && offset.saturating_add(out.len()) > self.bytes {
            return Err(Error::Invalid(format!(
                "read of {} bytes at {offset} exceeds the tensor's {}",
                out.len(),
                self.bytes
            )));
        }
        let p = self.data_ptr()?;
        // SAFETY: as in `write`.
        unsafe { std::ptr::copy_nonoverlapping(p.add(offset), out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    /// The tensor's bytes for filling in place (tensors created here only: their size is known).
    pub fn bytes_mut(&mut self) -> Result<&mut [u8], Error> {
        if self.bytes == usize::MAX {
            return Err(Error::Invalid("the size of an output handle is not known".into()));
        }
        let p = self.data_ptr()?;
        // SAFETY: the tensor owns (or was given) `bytes` valid bytes at `p`, and `&mut self` guarantees no
        // other reference to them exists through this handle.
        Ok(unsafe { std::slice::from_raw_parts_mut(p, self.bytes) })
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        // SAFETY: created by one of the tensor constructors or ov_infer_request_get_output_tensor_by_index,
        // each of which returns a handle that is freed exactly once.
        unsafe { (self.ov.fns.tensor.tensor_free)(self.raw) };
    }
}
