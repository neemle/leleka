//! Parameter blocks of two small kernels, QSA selected (five buffers, layer, count) and head greedy (source,
//! output): boxed, self-referential pointer arrays freed once by Drop unless completion was uncertain.

use super::{BufferHandle, HeadGreedyArguments, HeadGreedyStorage, QsaSelectedArguments, QsaSelectedStorage};

impl QsaSelectedArguments {
    pub(crate) fn new(handles: [BufferHandle; 5], layer: u32, count: u32) -> Self {
        let raw = Box::into_raw(Box::new(QsaSelectedStorage {
            pointers: handles.map(|h| h.0),
            layer,
            count,
            parameters: [std::ptr::null_mut(); 7],
        }));
        // SAFETY: unique stable Box allocation; no references after raw field pointers form.
        unsafe {
            for i in 0..5 {
                (*raw).parameters[i] = (&raw mut (*raw).pointers[i]).cast();
            }
            (*raw).parameters[5] = (&raw mut (*raw).layer).cast();
            (*raw).parameters[6] = (&raw mut (*raw).count).cast();
        }
        Self(std::ptr::NonNull::new(raw).expect("Box is non-null"))
    }
    pub(super) fn parameters(&mut self) -> *mut *mut std::ffi::c_void {
        // SAFETY: raw-owned storage retained through final completion/restoration or forgotten.
        unsafe { (&raw mut (*self.0.as_ptr()).parameters).cast() }
    }
}
impl Drop for QsaSelectedArguments {
    fn drop(&mut self) {
        // SAFETY: sole owner; ambiguity permanently retains this allocation instead of dropping.
        unsafe {
            drop(Box::from_raw(self.0.as_ptr()));
        }
    }
}
impl HeadGreedyArguments {
    pub(crate) fn new(source: BufferHandle, output: BufferHandle) -> Self {
        let raw = Box::into_raw(Box::new(HeadGreedyStorage {
            pointers: [source.0, output.0],
            parameters: [std::ptr::null_mut(); 2],
        }));
        // SAFETY: uniquely owned stable Box; only raw field pointers form.
        unsafe {
            (*raw).parameters[0] = (&raw mut (*raw).pointers[0]).cast();
            (*raw).parameters[1] = (&raw mut (*raw).pointers[1]).cast();
        }
        Self(std::ptr::NonNull::new(raw).expect("Box non-null"))
    }
    pub(super) fn parameters(&mut self) -> *mut *mut std::ffi::c_void {
        // SAFETY: retained unique owner through completed launch or permanent leak.
        unsafe { (&raw mut (*self.0.as_ptr()).parameters).cast() }
    }
}
impl Drop for HeadGreedyArguments {
    fn drop(&mut self) {
        // SAFETY: sole owner, uncertain completion retains this entire allocation.
        unsafe {
            drop(Box::from_raw(self.0.as_ptr()));
        }
    }
}
