//! A shared, cloneable handle to a device allocation (or to a range of one).
//!
//! The verify-window aggregates (`OriginalVerifyWindowResources`, the GDN/QSA journals) used to borrow every weight,
//! scratch and history buffer they read from the cache that owns it (`&'a DeviceBuffer`). A value that borrows
//! fields of its owner cannot be stored next to the owner, so the whole recorded graph set had to be dropped and
//! recorded again for every request. A [`DeviceRef`] replaces the borrow by shared ownership of the allocation:
//!
//! * `Clone` is one reference-count increment. Clones happen when an assembly is built, parked or re-armed, never
//!   in the per-step loop; the window code only dereferences (`&*handle`, a pointer read, no count traffic).
//! * It dereferences to the [`DeviceBuffer`] every kernel entry point takes, so `qwen_address()` and the size checks
//!   work on the handle unchanged.
//! * The range is the alias' own: a handle made from a [`DeviceSlice`] names `[offset, offset + len)` of a slab (the
//!   alias is a non-owning `DeviceBuffer` of exactly that range) and keeps the slab alive; a handle made from a
//!   whole `DeviceBuffer` owns it.
//! * The allocation is freed when the last holder drops. An owner that releases its handle while an assembly still
//!   holds another keeps the memory alive (`release` reports `Ok` and leaves the free to the last holder).
//!
//! Single-thread affine like the buffers it wraps (`Rc`).
use crate::{DeviceBuffer, DeviceSlice, Result};
use std::{ops::Deref, rc::Rc};

/// What a handle shares: the buffer it names and, for a range of a slab, the slab that keeps the memory alive.
struct Shared<'ctx> {
    /// Declared first: a non-owning alias drops (and frees nothing) before the slab it points into.
    buffer: DeviceBuffer<'ctx>,
    slab: Option<Rc<DeviceBuffer<'ctx>>>,
}

/// A shared handle to a device allocation; see the module comment.
pub struct DeviceRef<'ctx> {
    shared: Rc<Shared<'ctx>>,
}

impl<'ctx> DeviceRef<'ctx> {
    /// A handle that owns `buffer` (its own allocation).
    pub fn from_buffer(buffer: DeviceBuffer<'ctx>) -> Self {
        Self { shared: Rc::new(Shared { buffer, slab: None }) }
    }

    /// A handle to the buffer of a [`DeviceSlice`] (its own allocation, or its range of a shared slab).
    pub fn from_slice(slice: DeviceSlice<'ctx>) -> Self {
        let (buffer, slab) = slice.into_parts();
        Self { shared: Rc::new(Shared { buffer, slab }) }
    }

    /// Whether both handles name the same allocation range.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.shared, &other.shared)
    }

    /// How many handles share this range (the cache's own plus every held assembly's).
    pub fn holders(&self) -> usize {
        Rc::strong_count(&self.shared)
    }

    /// Give this handle up. The sole holder frees the buffer (the last handle of a slab frees the slab) and returns
    /// the error of that free; with other holders left, they keep the memory alive and free it when they drop.
    pub fn release(self) -> Result<()> {
        let Ok(shared) = Rc::try_unwrap(self.shared) else { return Ok(()) };
        let Shared { buffer, slab } = shared;
        let freed = buffer.release();
        let Some(slab) = slab else { return freed };
        match Rc::try_unwrap(slab) {
            Ok(slab) => crate::combine(freed, slab.release()),
            Err(_) => freed,
        }
    }
}

impl<'ctx> Clone for DeviceRef<'ctx> {
    fn clone(&self) -> Self {
        Self { shared: Rc::clone(&self.shared) }
    }
}

impl<'ctx> Deref for DeviceRef<'ctx> {
    type Target = DeviceBuffer<'ctx>;
    fn deref(&self) -> &DeviceBuffer<'ctx> {
        &self.shared.buffer
    }
}

impl std::fmt::Debug for DeviceRef<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DeviceRef({} bytes, {} holders)", self.shared.buffer.len(), self.holders())
    }
}

impl<'ctx> From<DeviceBuffer<'ctx>> for DeviceRef<'ctx> {
    fn from(buffer: DeviceBuffer<'ctx>) -> Self {
        Self::from_buffer(buffer)
    }
}

impl<'ctx> From<DeviceSlice<'ctx>> for DeviceRef<'ctx> {
    fn from(slice: DeviceSlice<'ctx>) -> Self {
        Self::from_slice(slice)
    }
}

#[cfg(test)]
mod tests;
