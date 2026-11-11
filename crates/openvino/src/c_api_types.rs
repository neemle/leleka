//! The C API's element types, raw shapes, status code and the table of entry points.

#[allow(unused_imports)]
use super::*;

/// Element types by their `ov_element_type_e` value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Element {
    F16 = 3,
    F32 = 4,
    I8 = 7,
    I32 = 9,
    U8 = 16,
}

impl Element {
    pub fn bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I8 | Self::U8 => 1,
        }
    }
}

#[repr(C)]
pub(super) struct RawShape {
    pub(super) rank: i64,
    pub(super) dims: *mut i64,
}

#[repr(C)]
pub(super) struct RawDevices {
    pub(super) devices: *mut *mut c_char,
    pub(super) size: usize,
}

pub(super) type Status = i32;

/// The loaded entry points, in the groups of the C header.
pub(super) struct Fns {
    pub(super) core: CoreFns,
    pub(super) devices: DevicesFns,
    pub(super) model: ModelFns,
    pub(super) compile: CompileFns,
    pub(super) request: RequestFns,
    pub(super) tensor: TensorFns,
}

/// The library and core entry points.
pub(super) struct CoreFns {
    pub(super) err_msg: unsafe extern "C" fn() -> *const c_char,
    pub(super) core_create: unsafe extern "C" fn(*mut *mut c_void) -> Status,
    pub(super) core_free: unsafe extern "C" fn(*mut c_void),
}

/// Device enumeration and properties.
pub(super) struct DevicesFns {
    pub(super) get_devices: unsafe extern "C" fn(*const c_void, *mut RawDevices) -> Status,
    pub(super) free_devices: unsafe extern "C" fn(*mut RawDevices),
    pub(super) get_property:
        unsafe extern "C" fn(*const c_void, *const c_char, *const c_char, *mut *mut c_char) -> Status,
    pub(super) free_str: unsafe extern "C" fn(*const c_char),
}

/// Reading a model.
pub(super) struct ModelFns {
    pub(super) read_model_mem:
        unsafe extern "C" fn(*const c_void, *const c_char, usize, *const c_void, *mut *mut c_void) -> Status,
    pub(super) model_free: unsafe extern "C" fn(*mut c_void),
}

/// Compiling a model.
pub(super) struct CompileFns {
    pub(super) compile:
        unsafe extern "C" fn(*const c_void, *const c_void, *const c_char, usize, *mut *mut c_void, ...) -> Status,
    pub(super) compiled_free: unsafe extern "C" fn(*mut c_void),
}

/// Inference requests.
pub(super) struct RequestFns {
    pub(super) new_request: unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> Status,
    pub(super) request_free: unsafe extern "C" fn(*mut c_void),
    pub(super) set_input: unsafe extern "C" fn(*mut c_void, usize, *const c_void) -> Status,
    pub(super) get_output: unsafe extern "C" fn(*const c_void, usize, *mut *mut c_void) -> Status,
    pub(super) infer: unsafe extern "C" fn(*mut c_void) -> Status,
}

/// Shapes and tensors.
pub(super) struct TensorFns {
    pub(super) shape_create: unsafe extern "C" fn(i64, *const i64, *mut RawShape) -> Status,
    pub(super) shape_free: unsafe extern "C" fn(*mut RawShape) -> Status,
    pub(super) tensor_create: unsafe extern "C" fn(u32, RawShape, *mut *mut c_void) -> Status,
    pub(super) tensor_from_host: unsafe extern "C" fn(u32, RawShape, *mut c_void, *mut *mut c_void) -> Status,
    pub(super) tensor_data: unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> Status,
    pub(super) tensor_free: unsafe extern "C" fn(*mut c_void),
}
