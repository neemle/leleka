//! Audited Linux FileExpertSource storage boundary. Address records are private;
//! no Context, Rc, CUDA buffer or source certificate is Send.
use crate::{Error, Result};
use std::{
    ffi::{CStr, c_void},
    sync::Arc,
};
type P = *mut c_void;
type Alloc = unsafe extern "C" fn(*mut P, usize, u32) -> i32;
type Free = unsafe extern "C" fn(P) -> i32;
type Register = unsafe extern "C" fn(P, usize, u32) -> i32;
type DtoH = unsafe extern "C" fn(P, u64, usize, P) -> i32;
type Alias = unsafe extern "C" fn(*mut u64, P, u32) -> i32;
pub(crate) struct Api {
    library: usize,
    alloc: Alloc,
    free: Free,
    register: Register,
    unregister: Free,
    alias: Alias,
    dtoh: DtoH,
}
/// A byte range inside an `Arena`: where a copy lands and how long it is.
#[derive(Clone, Copy)]
pub(crate) struct ArenaSpan {
    pub(crate) offset: usize,
    pub(crate) bytes: usize,
}
/// Raw allocation is not readable until every retained fill job has joined.
/// No Drop CUDA call without a genuine entered Context; actor closes explicitly.
pub(crate) struct Arena {
    address: usize,
    bytes: usize,
    alias: u64,
    full_pin: bool,
    partial: usize,
    locked: usize,
    lock_off: usize,
}
#[derive(Clone, Copy)]
pub(crate) struct Copy {
    source: [(usize, usize); 3],
    destination: usize,
    bytes: usize,
}

#[cfg(test)]
#[path = "original_file_expert_source_ffi/tests.rs"]
mod tests;

#[path = "original_file_expert_source_ffi/check_fn.rs"]
mod check_fn;
#[allow(unused_imports)]
use check_fn::check;
#[path = "original_file_expert_source_ffi/impl_arena.rs"]
mod impl_arena;
#[allow(unused_imports)]
pub(crate) use impl_arena::copy_parts_record;
#[allow(unused_imports)]
pub(crate) use impl_arena::copy_parts_to;
#[allow(unused_imports)]
pub(crate) use impl_arena::partial_pin_cap;
#[allow(unused_imports)]
pub(crate) use impl_arena::warm;
#[allow(unused_imports)]
pub(crate) use impl_arena::worker_stack_bytes;
