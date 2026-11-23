//! FunctionHandle constructors and the heap-pinned kernel-argument blocks (LaunchArguments, matvec, Q8 quantize,
//! Q5 / Q6 / dense projection, GR read guard): self-referential parameter arrays built once and freed by Drop.

use super::{
    ArgumentStorage, BufferHandle, LaunchArguments, MatvecArguments,
    MatvecStorage, ProjectionArguments, ProjectionStorage, Q5ProjectionArguments, Q5ProjectionStorage,
    Q6ProjectionArguments, Q6ProjectionStorage, Q8QuantizeArguments, Q8QuantizeStorage,
};
// used only with some cargo features or targets of this crate
use super::{Error, FunctionHandle, Result};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
use super::{GrReadGuardArguments, GrReadGuardStorage};

#[cfg(any(
    test,
    all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")
))]
impl FunctionHandle {
    pub(in super::super) fn qwen_success(address: usize) -> Result<Self> {
        if address == 0 { Err(Error::InvalidDriverValue("cuModuleGetFunction")) } else { Ok(Self(address)) }
    }
}
#[cfg(test)]
impl FunctionHandle {
    pub(in super::super) fn synthetic(address: usize) -> Self {
        Self(address)
    }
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
        Self { storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null") }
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
        Self { storage: std::ptr::NonNull::new(raw).expect("Box non-null") }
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
        Self { storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null") }
    }
}
impl Q8QuantizeArguments {
    pub(crate) fn new(input: BufferHandle, scratch: BufferHandle, status: BufferHandle, elements: u32) -> Self {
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
        Self { storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null") }
    }
}
impl Drop for Q8QuantizeArguments {
    fn drop(&mut self) {
        // SAFETY: uniquely reconstructed before launch or after confirmed sync.
        unsafe { drop(Box::from_raw(self.storage.as_ptr())) }
    }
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
        Self { storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null") }
    }
}
impl Drop for Q6ProjectionArguments {
    fn drop(&mut self) {
        // SAFETY: caller drops only before launch or after confirmed sync.
        unsafe { drop(Box::from_raw(self.storage.as_ptr())) }
    }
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
        Self { storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null") }
    }
}
impl Drop for ProjectionArguments {
    fn drop(&mut self) {
        // SAFETY: caller drops only before launch or after confirmed sync.
        unsafe { drop(Box::from_raw(self.storage.as_ptr())) }
    }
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
        Self { storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null") }
    }
}
