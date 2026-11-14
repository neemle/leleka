//! Groups the submodules `closed_kernels_flash_and_s_gemv`, `closed_kernels_open_admit_run`.
//! Split out of `closed_kernels_gpu` to keep its files under the line limit.

use super::{
    Admitted, ClosedKernels, Context, DeviceBuffer, DriverResult, Error, ExperimentalError, FLASH_SHORT,
    FlashStepBuffers, Geometry, Launch, Operand, POISON_F32, Plan, Program, Rc, Result, Role, SForm, SGemvBuffers,
    SGemvDims, Slot, admit, combine, conforms, device_arena, failure, ffi, flash, flash_bytes, flash_slots, invalid,
    poison_slots, s_gemv_entry_index, s_gemv_slots, s_operand_bytes,
};

mod closed_kernels_flash_and_s_gemv;
mod closed_kernels_open_admit_run;
