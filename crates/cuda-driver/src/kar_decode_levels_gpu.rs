//! Closed CUDA program for KAR NESTED level decode (levels 2..=5) and the
//! plain F32 row multiply that follows it. Linux 64-bit + `cuda-driver` only.
//!
//! Contract, in the style of the neighbouring closed programs:
//! - the PTX is a compiled-in asset that must match a Root-frozen pin; with the
//!   shipped zero pin `open` fails closed before any driver call;
//! - callers pass only admitted buffers and a validated geometry; entry names,
//!   block size and argument layout are fixed constants;
//! - every attempted launch sequence is drained with exactly ONE
//!   `cuCtxSynchronize`; an uncertain completion poisons the context and leaks
//!   the raw-owned argument tables (never freed while the device may read them);
//! - device status bits (bad argument, non-finite scale/book, non-finite
//!   product) and a host finite scan both gate every returned value.
//!
//! STATUS: compiled only by `cargo check --target x86_64-unknown-linux-gnu`.
//! No PTX exists yet and no GPU run has happened; see
//! `docs/experiments/2026-10-14-kar-levels-gpu-port.md`.

use crate::{
    Context, DeviceBuffer, Error, combine, ffi,
    kar_decode_levels::{
        BLOCK_THREADS, DecodeGeometry, ENTRY_DECODE, ENTRY_MULTIPLY, KAR_DECODE_LEVELS_PIN,
        KAR_DECODE_LEVELS_PTX, KarDecodeError, MultiplyGeometry, Result, STATUS_BYTES, admit_ptx,
        check_status,
    },
};
use std::{cell::Cell, rc::Rc};

type DriverResult<T> = std::result::Result<T, Error>;

/// A loaded, pin-admitted module and its two fixed entries, borrowed from one
/// context. Dropping or closing it unloads the module under the context.
pub struct KarDecodeLevels<'c> {
    context: &'c Context<'c>,
    module: Cell<Option<ffi::ModuleHandle>>,
    decode: ffi::FunctionHandle,
    multiply: ffi::FunctionHandle,
}

struct Admitted {
    handle: ffi::BufferHandle,
    bytes: usize,
}

type Launch = (ffi::FunctionHandle, [u32; 3], [u32; 3], ffi::KarLevelsArgs);

impl<'c> KarDecodeLevels<'c> {
    /// Admit the PTX against the pin, then load it. Refuses (`Unpinned`)
    /// without touching the driver while the pin is zero.
    pub fn open(context: &'c Context<'c>) -> Result<Self> {
        admit_ptx(KAR_DECODE_LEVELS_PTX, &KAR_DECODE_LEVELS_PIN)?;
        Self::load(context, KAR_DECODE_LEVELS_PTX)
    }

    fn load(context: &'c Context<'c>, ptx: &'static [u8]) -> Result<Self> {
        if context.poisoned.get() {
            return Err(Error::ContextPoisoned.into());
        }
        let api = &context.driver.api;
        let guard = context.enter()?;
        let module = match api.load_kar_levels_module(ptx) {
            Ok(module) => module,
            Err(error) => return Err(failure(error, guard.finish())),
        };
        let resolved = api
            .kar_levels_function(module, ENTRY_DECODE)
            .and_then(|decode| {
                api.kar_levels_function(module, ENTRY_MULTIPLY)
                    .map(|multiply| (decode, multiply))
            });
        match resolved {
            Ok((decode, multiply)) => {
                // A failed pop poisons the context; the module then stays
                // loaded until context destruction, and no handle escapes.
                guard.finish()?;
                Ok(Self {
                    context,
                    module: Cell::new(Some(module)),
                    decode,
                    multiply,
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

    /// Unload the module and report the failure. Borrow rules keep the context
    /// alive until this program is dropped or closed.
    pub fn close(mut self) -> Result<()> {
        self.unload().map_err(Into::into)
    }

    fn unload(&mut self) -> DriverResult<()> {
        // Take BEFORE the only attempt; a handle is never retried.
        let Some(module) = self.module.take() else {
            return Ok(());
        };
        let context = self.context;
        if context.poisoned.get() {
            std::mem::forget(Rc::clone(&context.driver.api));
            return Ok(());
        }
        let guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                context.poisoned.set(true);
                return Err(error);
            }
        };
        let unload = context.driver.api.unload(module);
        if unload.is_err() {
            context.poisoned.set(true);
            std::mem::forget(Rc::clone(&context.driver.api));
        }
        combine(unload, guard.finish())
    }

    // ------------------------------------------------------------ admission

    fn admit(&self, buffer: &DeviceBuffer<'_>, bytes: usize, exact: bool) -> Result<Admitted> {
        if self.context.poisoned.get() {
            return Err(Error::ContextPoisoned.into());
        }
        if !std::ptr::eq(self.context, buffer.context) {
            return Err(Error::ContextMismatch.into());
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        if bytes == 0
            || if exact {
                buffer.bytes != bytes
            } else {
                buffer.bytes < bytes
            }
        {
            return Err(KarDecodeError::Invalid(
                "KAR buffer is smaller than (or differs from) the geometry requires",
            ));
        }
        handle.validate_projection_extent(buffer.bytes, 16)?;
        Ok(Admitted {
            handle,
            bytes: buffer.bytes,
        })
    }

    fn disjoint(buffers: &[&Admitted]) -> Result<()> {
        for (i, a) in buffers.iter().enumerate() {
            for b in &buffers[i + 1..] {
                if a.handle.overlaps(a.bytes, b.handle, b.bytes) {
                    return Err(Error::OutputAliasesInput.into());
                }
            }
        }
        Ok(())
    }

    // --------------------------------------------------------------- launch

    /// Launch every entry in order and drain with exactly one synchronize.
    /// A launch error stops further launches but still drains and restores.
    fn launch_all(&self, mut launches: Vec<Launch>) -> Result<()> {
        let context = self.context;
        if context.poisoned.get() {
            return Err(Error::ContextPoisoned.into());
        }
        let guard = context.enter()?;
        let mut launch = Ok(());
        for (function, grid, block, arguments) in &mut launches {
            launch = context
                .driver
                .api
                .launch_kar_levels(*function, *grid, *block, arguments);
            if launch.is_err() {
                break;
            }
        }
        // Single drain; on sync/restore uncertainty the context is poisoned and
        // the argument tables are forgotten (leaked), not freed.
        context
            .complete_launch(launch, launches, guard)
            .map_err(Into::into)
    }

    fn scalars(arguments: &mut Vec<ffi::KarArgument>, values: &[u32]) {
        arguments.extend(values.iter().copied().map(ffi::KarArgument::Scalar));
    }

    /// Decode the staged packet into `output` (F32). `status` must be a zeroed
    /// 4-byte buffer; bits accumulate across launches until the host reads and
    /// clears it. Returns after the single drain; the caller must still read
    /// the status before trusting `output`.
    pub fn decode(
        &self,
        packet: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        status: &mut DeviceBuffer<'_>,
        geometry: &DecodeGeometry,
    ) -> Result<()> {
        geometry.validate()?;
        let packet = self.admit(packet, geometry.packet_len(), false)?;
        let output = self.admit(output, geometry.output_len(), false)?;
        let status = self.admit(status, STATUS_BYTES, true)?;
        Self::disjoint(&[&packet, &output, &status])?;
        let mut arguments = vec![
            ffi::KarArgument::Pointer(packet.handle),
            ffi::KarArgument::Pointer(output.handle),
            ffi::KarArgument::Pointer(status.handle),
        ];
        Self::scalars(&mut arguments, &geometry.scalars());
        let arguments = ffi::KarLevelsArgs::new(&arguments)?;
        self.launch_all(vec![(
            self.decode,
            [geometry.grid(), 1, 1],
            [BLOCK_THREADS, 1, 1],
            arguments,
        )])
    }

    /// Decode a whole-row window into `weights` and multiply it by `input`
    /// (`[tokens][columns]`) into `output` (`[tokens][rows]`), both kernels
    /// under one drain. `decode.count` must equal `columns * rows`.
    #[allow(clippy::too_many_arguments)] // closed ABI operands, not caller-selected geometry
    pub fn decode_multiply(
        &self,
        packet: &DeviceBuffer<'_>,
        weights: &mut DeviceBuffer<'_>,
        input: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        status: &mut DeviceBuffer<'_>,
        decode: &DecodeGeometry,
        multiply: &MultiplyGeometry,
    ) -> Result<()> {
        decode.validate()?;
        multiply.validate()?;
        if u64::from(decode.count) != u64::from(multiply.columns) * u64::from(multiply.rows) {
            return Err(KarDecodeError::Invalid(
                "KAR decode window is not exactly columns * rows weights",
            ));
        }
        let packet = self.admit(packet, decode.packet_len(), false)?;
        let weights = self.admit(weights, multiply.weights_len(), false)?;
        let input = self.admit(input, multiply.input_len(), false)?;
        let output = self.admit(output, multiply.output_len(), false)?;
        let status = self.admit(status, STATUS_BYTES, true)?;
        Self::disjoint(&[&packet, &weights, &input, &output, &status])?;
        let mut decode_arguments = vec![
            ffi::KarArgument::Pointer(packet.handle),
            ffi::KarArgument::Pointer(weights.handle),
            ffi::KarArgument::Pointer(status.handle),
        ];
        Self::scalars(&mut decode_arguments, &decode.scalars());
        let decode_arguments = ffi::KarLevelsArgs::new(&decode_arguments)?;
        let mut multiply_arguments = vec![
            ffi::KarArgument::Pointer(weights.handle),
            ffi::KarArgument::Pointer(input.handle),
            ffi::KarArgument::Pointer(output.handle),
            ffi::KarArgument::Pointer(status.handle),
        ];
        Self::scalars(&mut multiply_arguments, &[multiply.columns, multiply.rows]);
        let multiply_arguments = ffi::KarLevelsArgs::new(&multiply_arguments)?;
        self.launch_all(vec![
            (
                self.decode,
                [decode.grid(), 1, 1],
                [BLOCK_THREADS, 1, 1],
                decode_arguments,
            ),
            (
                self.multiply,
                [multiply.rows, multiply.tokens, 1],
                [BLOCK_THREADS, 1, 1],
                multiply_arguments,
            ),
        ])
    }

    /// Zero the 4-byte status word.
    pub fn clear_status(&self, status: &mut DeviceBuffer<'_>) -> Result<()> {
        self.admit(status, STATUS_BYTES, true)?;
        status.copy_from(&[0; STATUS_BYTES])?;
        Ok(())
    }

    /// Read the raw status bits (does not interpret them).
    pub fn read_status(&self, status: &DeviceBuffer<'_>) -> Result<u32> {
        self.admit(status, STATUS_BYTES, true)?;
        let mut bytes = [0u8; STATUS_BYTES];
        status.copy_to(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    // ------------------------------------------------------- host-visible API

    /// Stage a packet, decode it and return the F32 window. Allocates and
    /// releases its own scratch (charged to the context budget). Nothing is
    /// returned unless the device status is zero and every value is finite.
    pub fn decode_to_host(&self, geometry: &DecodeGeometry, packet: &[u8]) -> Result<Vec<f32>> {
        geometry.validate()?;
        if packet.len() != geometry.packet_len() {
            return Err(KarDecodeError::Invalid(
                "KAR packet byte length differs from the geometry",
            ));
        }
        let context = self.context;
        let mut packet_buffer = context.allocate(geometry.packet_len())?;
        let mut output_buffer = context.allocate(geometry.output_len())?;
        let mut status_buffer = context.allocate(STATUS_BYTES)?;
        packet_buffer.copy_from(packet)?;
        status_buffer.copy_from(&[0; STATUS_BYTES])?;
        self.decode(
            &packet_buffer,
            &mut output_buffer,
            &mut status_buffer,
            geometry,
        )?;
        let flags = self.read_status(&status_buffer)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(geometry.output_len())
            .map_err(|_| Error::HostAllocation)?;
        bytes.resize(geometry.output_len(), 0);
        output_buffer.copy_to(&mut bytes)?;
        release_all([packet_buffer, output_buffer, status_buffer])?;
        check_status(flags)?;
        finite_f32(&bytes)
    }

    /// `decode_to_host` plus the F32 multiply, one drain; returns
    /// `[tokens][rows]`. `input` is `[tokens][columns]` F32.
    pub fn decode_multiply_to_host(
        &self,
        decode: &DecodeGeometry,
        multiply: &MultiplyGeometry,
        packet: &[u8],
        input: &[f32],
    ) -> Result<Vec<f32>> {
        decode.validate()?;
        multiply.validate()?;
        if packet.len() != decode.packet_len()
            || input.len() * 4 != multiply.input_len()
            || input.iter().any(|v| !v.is_finite())
        {
            return Err(KarDecodeError::Invalid(
                "KAR packet or finite input length differs from the geometry",
            ));
        }
        let context = self.context;
        let mut packet_buffer = context.allocate(decode.packet_len())?;
        let mut weights = context.allocate(multiply.weights_len())?;
        let mut input_buffer = context.allocate(multiply.input_len())?;
        let mut output_buffer = context.allocate(multiply.output_len())?;
        let mut status_buffer = context.allocate(STATUS_BYTES)?;
        packet_buffer.copy_from(packet)?;
        let input_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
        input_buffer.copy_from(&input_bytes)?;
        status_buffer.copy_from(&[0; STATUS_BYTES])?;
        self.decode_multiply(
            &packet_buffer,
            &mut weights,
            &input_buffer,
            &mut output_buffer,
            &mut status_buffer,
            decode,
            multiply,
        )?;
        let flags = self.read_status(&status_buffer)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(multiply.output_len())
            .map_err(|_| Error::HostAllocation)?;
        bytes.resize(multiply.output_len(), 0);
        output_buffer.copy_to(&mut bytes)?;
        release_all([
            packet_buffer,
            weights,
            input_buffer,
            output_buffer,
            status_buffer,
        ])?;
        check_status(flags)?;
        finite_f32(&bytes)
    }
}

impl Drop for KarDecodeLevels<'_> {
    fn drop(&mut self) {
        let _ = self.unload();
    }
}

/// A primary driver failure plus the outcome of the mandatory context restore.
fn failure(primary: Error, restore: DriverResult<()>) -> KarDecodeError {
    combine::<()>(Err(primary), restore)
        .expect_err("a primary failure always stays an error")
        .into()
}

fn release_all<const N: usize>(buffers: [DeviceBuffer<'_>; N]) -> Result<()> {
    let mut result: DriverResult<()> = Ok(());
    for buffer in buffers {
        result = combine(result, buffer.release());
    }
    result.map_err(Into::into)
}

fn finite_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(KarDecodeError::NonFinite);
    }
    Ok(values)
}
