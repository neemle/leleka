//! A minimal, safe-looking binding to the OpenVINO C API (`openvino_c.dll` / `libopenvino_c.so`).
//!
//! The library is loaded at run time from a path the caller gives (nothing is linked, nothing is searched for
//! beyond what the operating system does for the library's own dependencies, so the directory of the other
//! OpenVINO files must be on the loader path). Only what the NPU service needs exists: devices, reading an IR
//! model from memory, compiling it, host tensors, and synchronous inference.
//!
//! Every handle keeps the loaded library alive and frees its C object on drop. OpenVINO objects may be used
//! from one thread at a time; the types are `Send` but not `Sync`.

use libloading::{Library, Symbol};
use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt;
use std::sync::Arc;

macro_rules! load {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: the symbol is looked up by name and given the signature of the OpenVINO C header.
        let s: Symbol<$ty> =
            unsafe { $lib.get($name.as_bytes()) }.map_err(|e| Error::Load(format!("{}: {e}", $name)))?;
        *s
    }};
}

#[cfg(test)]
mod tests;

mod error;
pub use error::Error;
mod c_api_types;
pub use c_api_types::Element;
use c_api_types::{CompileFns, CoreFns, DevicesFns, Fns, ModelFns, RawDevices, RawShape, RequestFns, Status, TensorFns};
mod library;
pub use library::OpenVino;
mod compile_and_infer;
pub use compile_and_infer::{Compiled, Core, Request};
mod tensor;
pub use tensor::Tensor;
use tensor::cstring;
