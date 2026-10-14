//! Closed CUDA programs for the short-context FlashAttention, the legacy S-form GEMVs and the arena poison fill.
//! Linux 64-bit + `cuda-driver` only; the pure half (pins, entry signatures, argument slots, operand sizes) is
//! `closed_kernels`, the planners and admission rules are `native_flash_attn`, `s_gemv_legacy` and `device_arena`.
//!
//! Contract, in the style of the neighbouring closed programs:
//! - a program only opens when its PTX matches a Root-frozen pin; with the shipped zero pins the first use fails
//!   closed before any driver call, and nothing in the engine selects these programs by default;
//! - the module is loaded once by [`ClosedKernels::open`] and unloaded by [`ClosedKernels::close`];
//! - callers pass only admitted buffers (same context, whole-allocation extents of at least the size the geometry
//!   implies, 16-byte aligned, no overlap with anything a launch writes); entry names and argument layouts are the
//!   fixed tables of `closed_kernels`, cross-checked there against the `.cu` text;
//! - every attempted launch sequence is drained with exactly ONE `cuCtxSynchronize`; an uncertain completion
//!   poisons the context and leaks the raw-owned argument tables.
//!
//! The one change to the shared FFI for these programs is `Api::launch_closed` (a block shape of up to three
//! dimensions was already supported by the KAR launcher this builds on; the S-form split GEMVs also need dynamic
//! shared memory for their reduction tree).
//!
//! STATUS: compiled only by `cargo check --target x86_64-unknown-linux-gnu`. No PTX exists yet and no GPU run has
//! happened; the `#[ignore]`d smokes are in `closed_kernels_gpu_smoke.rs`.

use crate::{
    Context, DeviceBuffer, Error,
    closed_kernels::{
        FLASH_SHORT, POISON_F32, Program, Role, Slot, admit, conforms, flash_bytes, flash_slots,
        poison_slots, s_gemv_entry_index, s_gemv_slots, s_operand_bytes,
    },
    combine, device_arena,
    experimental::{ExperimentalError, Result, invalid},
    ffi, native_flash_attn as flash,
    s_gemv_legacy::{Plan, SForm},
};
use std::rc::Rc;

type DriverResult<T> = std::result::Result<T, Error>;

/// The opened program of one context.
pub struct ClosedKernels<'c> {
    context: &'c Context<'c>,
    program: Program,
    module: ffi::ModuleHandle,
    functions: Vec<ffi::FunctionHandle>,
}

/// A buffer offered for the pointer slots of a role.
struct Operand<'a, 'b> {
    role: Role,
    buffer: &'a DeviceBuffer<'b>,
    min: u64,
    /// Bytes from the start of the allocation.
    offset: u64,
    writes: bool,
}

#[derive(Clone, Copy)]
struct Admitted {
    handle: ffi::BufferHandle,
    bytes: usize,
    writes: bool,
}

struct Launch {
    function: ffi::FunctionHandle,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    args: ffi::KarLevelsArgs,
}

/// A primary driver failure plus the outcome of the mandatory context restore.
fn failure(primary: Error, restore: DriverResult<()>) -> ExperimentalError {
    combine::<()>(Err(primary), restore)
        .expect_err("a primary failure always stays an error")
        .into()
}

impl<'c> ClosedKernels<'c> {
    /// Pin gate, then load the module and resolve every entry; nothing is kept unless all of them resolve.
    pub fn open(context: &'c Context<'c>, program: Program) -> Result<Self> {
        admit(program)?;
        if context.poisoned.get() || context.handle.is_none() {
            return Err(Error::ContextPoisoned.into());
        }
        let api = &context.driver.api;
        let guard = context.enter()?;
        let module = match api.load_kar_levels_module(program.ptx()) {
            Ok(module) => module,
            Err(error) => return Err(failure(error, guard.finish())),
        };
        let mut functions = Vec::with_capacity(program.entries().len());
        let mut resolved: DriverResult<()> = Ok(());
        for entry in program.entries() {
            match api.kar_levels_function(module, entry.name) {
                Ok(function) => functions.push(function),
                Err(error) => {
                    resolved = Err(error);
                    break;
                }
            }
        }
        match resolved {
            Ok(()) => {
                guard.finish()?;
                Ok(Self {
                    context,
                    program,
                    module,
                    functions,
                })
            }
            Err(error) => {
                let cleanup = api.unload(module);
                if cleanup.is_err() {
                    context.poisoned.set(true);
                    std::mem::forget(Rc::clone(api));
                }
                let primary =
                    combine::<()>(Err(error), cleanup).expect_err("resolution failure is primary");
                Err(failure(primary, guard.finish()))
            }
        }
    }

    /// Unload the module. A program that is dropped instead is unloaded with its context.
    pub fn close(self) -> Result<()> {
        let context = self.context;
        if context.poisoned.get() || context.handle.is_none() {
            return Err(Error::ContextPoisoned.into());
        }
        let guard = context.enter()?;
        let unload = context.driver.api.unload(self.module);
        if unload.is_err() {
            context.poisoned.set(true);
            std::mem::forget(Rc::clone(&context.driver.api));
        }
        combine(unload, guard.finish()).map_err(Into::into)
    }

    fn expect(&self, program: Program) -> Result<()> {
        if self.program != program {
            return invalid("this facade call belongs to a different closed program");
        }
        Ok(())
    }

    /// Check the slots against the entry, admit the operands, and build the argument table.
    fn build(
        &self,
        entry: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        slots: &[Slot],
        operands: &[Operand<'_, '_>],
    ) -> Result<Launch> {
        let spec = &self.program.entries()[entry];
        if !conforms(spec, slots) {
            return invalid("closed launch arguments differ from the entry's fixed signature");
        }
        if block.contains(&0)
            || grid.contains(&0)
            || block.iter().map(|b| u64::from(*b)).product::<u64>() > 1024
        {
            return invalid("closed launch geometry is empty or exceeds 1024 threads per block");
        }
        let context = self.context;
        if context.poisoned.get() {
            return Err(Error::ContextPoisoned.into());
        }
        let mut args = Vec::with_capacity(slots.len());
        let mut admitted = Vec::new();
        for slot in slots {
            match *slot {
                Slot::Ptr(role) => {
                    let mut found = operands.iter().filter(|o| o.role == role);
                    let (Some(operand), None) = (found.next(), found.next()) else {
                        return invalid("closed launch needs exactly one buffer per pointer role");
                    };
                    if !std::ptr::eq(context, operand.buffer.context) {
                        return Err(Error::ContextMismatch.into());
                    }
                    let handle = operand.buffer.handle.ok_or(Error::ContextPoisoned)?;
                    let min = usize::try_from(operand.min)
                        .or_else(|_| invalid("closed buffer size exceeds usize"))?;
                    if min == 0 || operand.buffer.bytes < min {
                        return invalid("closed buffer is smaller than the geometry requires");
                    }
                    handle.validate_projection_extent(operand.buffer.bytes, 16)?;
                    admitted.push(Admitted {
                        handle,
                        bytes: operand.buffer.bytes,
                        writes: operand.writes,
                    });
                    let at = handle.experimental_offset(operand.offset)?;
                    args.push(ffi::KarArgument::Scalar64(at.qwen_address()));
                }
                Slot::Null => args.push(ffi::KarArgument::Scalar64(0)),
                Slot::I32(value) => args.push(ffi::KarArgument::Scalar(value as u32)),
                Slot::I64(value) => args.push(ffi::KarArgument::Scalar64(value as u64)),
                Slot::F32(value) => args.push(ffi::KarArgument::Scalar(value.to_bits())),
            }
        }
        for (i, a) in admitted.iter().enumerate() {
            for b in &admitted[i + 1..] {
                if (a.writes || b.writes) && a.handle.overlaps(a.bytes, b.handle, b.bytes) {
                    return Err(Error::OutputAliasesInput.into());
                }
            }
        }
        Ok(Launch {
            function: self.functions[entry],
            grid,
            block,
            shared,
            args: ffi::KarLevelsArgs::new(&args)?,
        })
    }

    /// Launch in order and drain with exactly one synchronize.
    fn run(&self, mut launches: Vec<Launch>) -> Result<()> {
        let context = self.context;
        if context.poisoned.get() {
            return Err(Error::ContextPoisoned.into());
        }
        let guard = context.enter()?;
        let mut launch = Ok(());
        for l in &mut launches {
            launch = context.driver.api.launch_closed(
                l.function,
                l.grid,
                l.block,
                l.shared,
                &mut l.args,
            );
            if launch.is_err() {
                break;
            }
        }
        context
            .complete_launch(launch, launches, guard)
            .map_err(Into::into)
    }

    // --------------------------------------------------------------------------- short FlashAttention

    /// `native_flash_attn_short_step`: one query, Q 24x256 f32, K/V 2x256 f16 cells (`capacity` of them each), device
    /// `step` record `{pos, n_kv, n_bid, width}`, optional additive f16 mask of 256 logits. `out` is 24x256 f32 and
    /// `status` one i32 (0 = success, 1 = the step record is not a valid short step: `out` is then NaN). Launch
    /// geometry is the Original's `<<<24, dim3(32, 4)>>>`; the argument admission is `native_flash_attn::admit`
    /// verbatim (`idx_top_k` is the QSA index's top-k, which the Original also checks).
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn native_flash_attn_short(
        &self,
        q: &DeviceBuffer<'_>,
        k: &DeviceBuffer<'_>,
        v: &DeviceBuffer<'_>,
        step: &DeviceBuffer<'_>,
        mask: Option<&DeviceBuffer<'_>>,
        capacity: i64,
        idx_top_k: i64,
        max_context: i32,
        out: &mut DeviceBuffer<'_>,
        status: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.expect(Program::NativeFlashAttn)?;
        let bytes = flash_bytes(capacity)?;
        let address = |b: &DeviceBuffer<'_>| -> Result<usize> {
            let handle = b.handle.ok_or(Error::ContextPoisoned)?;
            usize::try_from(handle.qwen_address())
                .or_else(|_| invalid("device address exceeds usize"))
        };
        let launch = flash::admit(&flash::Arguments {
            n_head: flash::HEADS as i64,
            n_head_kv: flash::KV_HEADS as i64,
            head_dim: flash::HEAD_DIM as i64,
            idx_block: 4,
            idx_top_k,
            capacity,
            max_context,
            stream_present: true,
            q: address(q)?,
            k: address(k)?,
            v: address(v)?,
            step: address(step)?,
            output: address(out)?,
            status: address(status)?,
            mask: mask.map(address).transpose()?,
        })
        .map_err(|e| ExperimentalError::Invalid(e.message()))?;
        let mut operands = vec![
            Operand {
                role: Role::Q,
                buffer: q,
                min: bytes.q,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::K,
                buffer: k,
                min: bytes.kv,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::V,
                buffer: v,
                min: bytes.kv,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::Step,
                buffer: step,
                min: bytes.step,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::Out,
                buffer: out,
                min: bytes.out,
                offset: 0,
                writes: true,
            },
            Operand {
                role: Role::Status,
                buffer: status,
                min: bytes.status,
                offset: 0,
                writes: true,
            },
        ];
        if let Some(mask) = mask {
            operands.push(Operand {
                role: Role::Mask,
                buffer: mask,
                min: bytes.mask,
                offset: 0,
                writes: false,
            });
        }
        let slots = flash_slots(max_context, mask.is_some());
        let launch = self.build(
            FLASH_SHORT,
            launch.grid,
            launch.block,
            launch.dynamic_shared,
            &slots,
            &operands,
        )?;
        self.run(vec![launch])
    }

    // ------------------------------------------------------------------------------- poison fill

    /// The constructor loop of `DeviceArena` with `poison = true`: fill the buffer with the quiet-NaN pattern
    /// `0x7fc00000`, in slices of at most `0x7FFFFFFF` blocks of 256 threads, under one drain.
    pub fn poison_f32(&self, buffer: &mut DeviceBuffer<'_>) -> Result<()> {
        self.expect(Program::DevicePoison)?;
        let plan =
            device_arena::poison_launches(buffer.bytes as u64, device_arena::POISON_MAX_BLOCKS);
        if plan.is_empty() {
            return invalid("poison needs at least one float");
        }
        let mut launches = Vec::with_capacity(plan.len());
        for slice in plan {
            let operands = [Operand {
                role: Role::Poison,
                buffer,
                min: buffer.bytes as u64,
                offset: slice.float_offset * 4,
                writes: true,
            }];
            let grid = [
                u32::try_from(slice.blocks)
                    .or_else(|_| invalid("poison slice exceeds the grid"))?,
                1,
                1,
            ];
            launches.push(self.build(
                POISON_F32,
                grid,
                [device_arena::POISON_THREADS as u32, 1, 1],
                0,
                &poison_slots(slice.n_floats)?,
                &operands,
            )?);
        }
        self.run(launches)
    }

    // -------------------------------------------------------------------------------- S-form GEMVs

    /// Launch a planned S-form GEMV (`plan_s_gemv*` of `s_gemv_legacy`) over admitted operands: fp16, `block_q8_K` or
    /// `block_q8_0` activation `x` (as the plan's kernel reads it), the packed `codes`, `scales` and (when the form has
    /// one) `offset`, and `y` of `n_out` floats.
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn s_gemv(
        &self,
        plan: &Plan,
        form: &SForm,
        n_in: i64,
        n_out: i64,
        x: &DeviceBuffer<'_>,
        codes: &DeviceBuffer<'_>,
        scales: &DeviceBuffer<'_>,
        offset: Option<&DeviceBuffer<'_>>,
        y: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.expect(Program::SGemvLegacy)?;
        let bytes = s_operand_bytes(plan.kernel, form, n_in, n_out)?;
        if bytes.offset.is_some() != offset.is_some() {
            return invalid("the S-form has an offset exactly when an offset buffer is passed");
        }
        let mut operands = vec![
            Operand {
                role: Role::X,
                buffer: x,
                min: bytes.x,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::Codes,
                buffer: codes,
                min: bytes.codes,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::Scales,
                buffer: scales,
                min: bytes.scales,
                offset: 0,
                writes: false,
            },
            Operand {
                role: Role::Y,
                buffer: y,
                min: bytes.y,
                offset: 0,
                writes: true,
            },
        ];
        if let (Some(buffer), Some(min)) = (offset, bytes.offset) {
            operands.push(Operand {
                role: Role::Offset,
                buffer,
                min,
                offset: 0,
                writes: false,
            });
        }
        let slots = s_gemv_slots(plan, form, n_in, n_out, offset.is_some());
        let launch = self.build(
            s_gemv_entry_index(plan.kernel),
            plan.launch.grid,
            plan.launch.block,
            plan.launch.dynamic_shared,
            &slots,
            &operands,
        )?;
        self.run(vec![launch])
    }

    /// The S2 kernels (`plan_s2_gemv*`): the 2-bit, group-64 form without offsets.
    #[allow(clippy::too_many_arguments)] // closed ABI operands
    pub fn s2_gemv(
        &self,
        plan: &Plan,
        n_in: i64,
        n_out: i64,
        x: &DeviceBuffer<'_>,
        codes: &DeviceBuffer<'_>,
        scales: &DeviceBuffer<'_>,
        y: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.s_gemv(
            plan,
            &SForm::default(),
            n_in,
            n_out,
            x,
            codes,
            scales,
            None,
            y,
        )
    }
}
