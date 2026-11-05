//! Closed GR admission and lifetime machinery. The backend is private and
//! cannot be implemented or selected by callers of the driver crate.
use crate::{
    Context, DeviceBuffer, Error, FixedKernel, Result, combine, ffi,
    qwen_ffi::{self, Arguments, Asset, OPERATIONS, Operation},
};
use std::{cell::Cell, rc::Rc};
#[path = "gr_batch_read.rs"]
pub(crate) mod gr_batch_read;

pub(super) struct Cache {
    slots: [Cell<Option<FixedKernel>>; OPERATIONS.len()],
}

trait Backend {
    fn poisoned(&self) -> bool;
    fn poison(&self);
    fn retain_driver(&self);
    fn push(&self) -> Result<()>;
    fn restore(&self) -> Result<()>;
    fn load(&self, asset: &Asset) -> Result<ffi::ModuleHandle>;
    fn resolve(
        &self,
        module: ffi::ModuleHandle,
        operation: Operation,
    ) -> Result<ffi::FunctionHandle>;
    fn unload(&self, module: ffi::ModuleHandle) -> Result<()>;
    fn launch(
        &self,
        kernel: ffi::FunctionHandle,
        operation: Operation,
        arguments: &mut Arguments,
    ) -> Result<()>;
    fn synchronize(&self) -> Result<()>;
}
struct Admission<'asset> {
    operation: Operation,
    layout: Result<qwen_ffi::Layout>,
    asset: Option<&'asset Asset>,
    epsilon: f32,
    in_place: bool,
}

#[cfg(test)]
mod tests;

#[path = "batch_gr_preview.rs"]
pub(crate) mod batch_gr_preview;

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64",
    feature = "cuda-driver"
))]
mod queued_gr_installed;

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64",
    feature = "cuda-driver"
))]
mod gdn_products_installed;

#[path = "qwen_shared_tail.rs"]
pub(crate) mod qwen_shared_tail;

// Additive closed MTP input prefix; original dispatch stays byte-exact.
#[path = "mtp_input_workspace.rs"]
pub(crate) mod mtp_input_workspace;

// Additive closed GDN row stage queue; original GDN dispatch stays byte-exact.
#[path = "gdn_closed_queue.rs"]
pub(crate) mod gdn_closed_queue;

// Closed batched GDN program of the Strata PREFILL path (option B); needs the
// Root-built PTX images and pins, so it is wired in last (see gdn_native_batch.rs).
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
#[path = "gdn_native_batch.rs"]
pub(crate) mod gdn_native_batch;

// Closed batched MoE router + shared-expert program of the Strata PREFILL path; needs the Root-built PTX image and
// pin, so it is wired in last (see moe_prefill_batch.rs).
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
#[path = "moe_prefill_batch.rs"]
pub(crate) mod moe_prefill_batch;

// Closed single-token fused GDN program of the Original Strata engine (default `no_fused_gdn = false`); needs the
// Root-built PTX image and pin, so it is wired in last (see gdn_fused_t1.rs).
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
#[path = "gdn_fused_t1.rs"]
pub(crate) mod gdn_fused_t1;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
#[path = "gr_batch_inject_workspace.rs"]
pub(crate) mod gr_batch_inject_workspace;

// Closed original PLE whole-role queue; old entry bodies remain unchanged.
#[path = "ple_closed_queue.rs"]
pub(crate) mod ple_closed_queue;

#[path = "gr_native_batch.rs"]
pub(crate) mod gr_native_batch;

mod impl_cache;
#[allow(unused_imports)]
use impl_cache::restore;
#[allow(unused_imports)]
use impl_cache::registered;
#[allow(unused_imports)]
use impl_cache::execute;
#[allow(unused_imports)]
use impl_cache::prepare_pair;
mod prepare_gr_read_set_fn;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
#[allow(unused_imports)]
use prepare_gr_read_set_fn::prepare_gr_read_set;
#[allow(unused_imports)]
use prepare_gr_read_set_fn::unload;
#[cfg(test)]
#[allow(unused_imports)]
use prepare_gr_read_set_fn::ranges;
#[allow(unused_imports)]
use prepare_gr_read_set_fn::ranges_layout;
#[allow(unused_imports)]
use prepare_gr_read_set_fn::native_span;
mod admission_fn;
#[allow(unused_imports)]
use admission_fn::admission;
#[allow(unused_imports)]
use admission_fn::owned_mtp_scratch;
mod impl_context;
