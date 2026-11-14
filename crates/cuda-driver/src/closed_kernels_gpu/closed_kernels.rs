//! Module root of the ClosedKernels owner on a live context: it shares the imports of its two files, one for
//! opening, admitting and running launches and one for the concrete flash / poison / S-GEMV entry points.

use super::{
    Admitted, ClosedKernels, Context, DeviceBuffer, DriverResult, Error, ExperimentalError, FLASH_SHORT,
    FlashStepBuffers, Geometry, Launch, Operand, POISON_F32, Plan, Program, Rc, Result, Role, SForm, SGemvBuffers,
    SGemvDims, Slot, admit, combine, conforms, device_arena, failure, ffi, flash, flash_bytes, flash_slots, invalid,
    poison_slots, s_gemv_entry_index, s_gemv_slots, s_operand_bytes,
};

mod closed_kernels_flash_and_s_gemv;
mod closed_kernels_open_admit_run;
