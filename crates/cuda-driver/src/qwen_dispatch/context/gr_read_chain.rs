//! The GR read chain: five fixed stages (norm, down, down-silu, up, layer gate) plus a finite guard, run on one stream
//! with a single completion fence; cross-stage alias checks live here. Also the single-stage GR projection/norm calls.

use super::fixed_operands::{GrReadInputs, GrReadOutputs};
use super::{
    Admission, Asset, Context, DeviceBuffer, Error, Operation, Result, admission, ffi, qwen_ffi,
};
// used only with some cargo features or targets of this crate
use super::{Arguments, FixedKernel, combine};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
use super::prepare_gr_read_set;

/// One admitted stage of the GR read chain: its sealed asset, layout and operand handles.
type GrStage<'a> = (&'a Asset, qwen_ffi::Layout, [ffi::BufferHandle; 9]);
/// Per-stage alias checks alone cannot see future weights or another stage output.
/// Refuse every cross-stage alias before the first write.
fn gr_check_aliases(inputs: &[&DeviceBuffer<'_>; 4], outputs: &[&DeviceBuffer<'_>; 6]) -> Result<()> {
    for (i, output) in outputs.iter().enumerate() {
        let handle = output.handle.ok_or(Error::ContextPoisoned)?;
        for input in inputs {
            if handle.overlaps(output.bytes, input.handle.ok_or(Error::ContextPoisoned)?, input.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for prior in &outputs[..i] {
            if handle.overlaps(output.bytes, prior.handle.ok_or(Error::ContextPoisoned)?, prior.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
    }
    Ok(())
}
/// The five stages' arguments, the finite guard's arguments and the host buffers they use; they are leaked
/// together when the device may still read them.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
struct GrChain {
    arguments: [Arguments; 5],
    finite_arguments: ffi::GrReadGuardArguments,
    zero: Vec<u8>,
    readback: Vec<u8>,
}
/// The admitted stages, their epsilon and the five written outputs of a chain.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
struct GrIo<'a, 'b> {
    admitted: [GrStage<'a>; 5],
    epsilon: f32,
    outputs: [&'b DeviceBuffer<'b>; 5],
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
impl GrChain {
    fn new(io: &GrIo<'_, '_>, handles: [ffi::BufferHandle; 6]) -> Self {
        let arguments = std::array::from_fn(|i| {
            let (asset, layout, handles) = io.admitted[i];
            Arguments::with_layout(asset.operation, layout, handles, io.epsilon)
        });
        // Owned host buffers outlive all attempted commands; never
        // pass stack/borrowed readback storage to an uncertain driver.
        Self {
            arguments,
            finite_arguments: ffi::GrReadGuardArguments::new(handles),
            zero: vec![0u8; 4],
            readback: vec![0u8; 4],
        }
    }
}
/// The handles of the five outputs and the status word.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
fn gr_chain_handles(outputs: &[&DeviceBuffer<'_>; 5], status: ffi::BufferHandle) -> Result<[ffi::BufferHandle; 6]> {
    Ok([
        outputs[0].handle.ok_or(Error::ContextPoisoned)?,
        outputs[1].handle.ok_or(Error::ContextPoisoned)?,
        outputs[2].handle.ok_or(Error::ContextPoisoned)?,
        outputs[3].handle.ok_or(Error::ContextPoisoned)?,
        outputs[4].handle.ok_or(Error::ContextPoisoned)?,
        status,
    ])
}
/// The finite mask read back from the status word.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
fn gr_mask(readback: &[u8]) -> Result<u32> {
    let mask = u32::from_le_bytes(readback.try_into().map_err(|_| Error::InvalidQwenShape)?);
    if mask & !31 != 0 {
        return Err(Error::InvalidDriverValue("GR finite witness"));
    }
    Ok(mask)
}
impl Context<'_> {
    /// Complete one fixed layer GR read using the original five kernels and
    /// original finite mask. Bit i denotes nonfinite values at stage i; the
    /// caller uses the first set bit before publishing a stage result. This
    /// opt-in composite has one final completion fence, never a pending result
    /// or generic asynchronous capability. The old per-launch methods remain.
    pub fn gr_read_chain_queued(
        &self,
        read: GrReadInputs<'_, '_>,
        epsilon: f32,
        written: GrReadOutputs<'_, '_>,
    ) -> Result<u32> {
        let GrReadInputs { residual, gamma, down_weights, up_weights } = read;
        let GrReadOutputs { normalized: xn, down, activated, gates, products, mixed } = written;
        let inputs = [residual, gamma, down_weights, up_weights];
        let outputs = [&*xn, &*down, &*activated, &*gates, &*products, &*mixed];
        // Original per-operation layout, asset, Context and native index
        // checks, all completed before any registration/allocation/mutation.
        let admitted = self.admit_gr_read(inputs, &outputs, epsilon)?;
        gr_check_aliases(&inputs, &outputs)?;
        if self.allocated.get().checked_add(4).ok_or(Error::InvalidQwenShape)? > self.budget {
            return Err(Error::BudgetExceeded);
        }
        self.gr_run_chain(admitted, epsilon, [&*xn, &*down, &*activated, &*gates, &*products])
    }
    /// The five stages' admission, in chain order.
    fn admit_gr_read(
        &self,
        inputs: [&DeviceBuffer<'_>; 4],
        outputs: &[&DeviceBuffer<'_>; 6],
        epsilon: f32,
    ) -> Result<[GrStage<'static>; 5]> {
        let [residual, gamma, down_weights, up_weights] = inputs;
        let [xn, down, activated, gates, products, mixed] = *outputs;
        Ok([
            self.gr_stage(Operation::Norm, &[residual, gamma, xn], epsilon)?,
            self.gr_stage(Operation::Down, &[down_weights, xn, down], epsilon)?,
            self.gr_stage(Operation::DownSilu, &[down, activated], epsilon)?,
            self.gr_stage(Operation::Up, &[up_weights, activated, gates], epsilon)?,
            self.gr_stage(Operation::LayerGate, &[xn, gates, products, mixed], epsilon)?,
        ])
    }
    fn gr_stage(&self, operation: Operation, buffers: &[&DeviceBuffer<'_>], epsilon: f32) -> Result<GrStage<'static>> {
        let layout = Ok(operation.layout());
        admission(
            self,
            buffers,
            Admission { operation, layout, asset: qwen_ffi::asset(operation), epsilon, in_place: false },
        )
    }
    /// Register the six kernels, run the five stages and the finite guard with one fence, and read the mask.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
    fn gr_run_chain(
        &self,
        admitted: [GrStage<'static>; 5],
        epsilon: f32,
        outputs: [&DeviceBuffer<'_>; 5],
    ) -> Result<u32> {
        let io = GrIo { admitted, epsilon, outputs };
        let assets = std::array::from_fn(|i| io.admitted[i].0);
        let kernels = prepare_gr_read_set(self, assets)?;
        let status = self.allocate(4)?;
        let result = self.gr_chain_launch(&status, &io, &kernels);
        combine(result, status.release())
    }
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver")))]
    fn gr_run_chain(&self, _: [GrStage<'static>; 5], _: f32, _: [&DeviceBuffer<'_>; 5]) -> Result<u32> {
        Err(Error::UnsupportedPlatform)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
    fn gr_chain_launch(&self, status: &DeviceBuffer<'_>, io: &GrIo<'_, '_>, kernels: &[FixedKernel; 6]) -> Result<u32> {
        let status_handle = status.handle.ok_or(Error::ContextPoisoned)?;
        let handles = gr_chain_handles(&io.outputs, status_handle)?;
        let mut chain = GrChain::new(io, handles);
        let guard = self.enter()?;
        let commands = self.gr_enqueue(status_handle, io, kernels, &mut chain);
        // Fence ALL attempted same-stream commands even on a failed
        // enqueue. Launch/copy -> sync -> restore retains precedence.
        let sync = self.driver.api.synchronize();
        if sync.is_err() {
            self.poison();
            self.retain_driver();
        }
        let pop = guard.finish();
        if sync.is_err() || pop.is_err() {
            std::mem::forget(chain);
            return combine(combine(commands, sync), pop).map(|()| 0);
        }
        combine(combine(commands, sync), pop)?;
        gr_mask(&chain.readback)
    }
    /// Clear the status word, enqueue the five stages and the finite guard, and read the status back.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
    fn gr_enqueue(
        &self,
        status: ffi::BufferHandle,
        io: &GrIo<'_, '_>,
        kernels: &[FixedKernel; 6],
        chain: &mut GrChain,
    ) -> Result<()> {
        let mut commands = self.driver.api.copy_from(status, &chain.zero);
        for (i, argument) in chain.arguments.iter_mut().enumerate() {
            if commands.is_err() {
                break;
            }
            commands = self.driver.api.launch_qwen(kernels[i].function, io.admitted[i].0.operation, argument);
        }
        if commands.is_ok() {
            commands = self.driver.api.launch_gr_read_guard(kernels[5].function, &mut chain.finite_arguments);
        }
        if commands.is_ok() {
            commands = self.driver.api.copy_to(status, &mut chain.readback);
        }
        commands
    }

    /// BF16[320,10240] weights × unchanged F32[10240] -> F32[320].
    /// The fixed asset must have a separate numerical qualification receipt.
    pub fn gr_down_projection_bf16_f32(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::Down, &[weights, activation, output], 0.0, false)
    }
    /// BF16[10240,320] weights × unchanged F32[320] -> F32[10240].
    pub fn gr_up_projection_bf16_f32(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::Up, &[weights, activation, output], 0.0, false)
    }
    /// BF16[4,10240] weights × unchanged F32[10240] -> F32[4].
    pub fn gr_inject_projection_bf16_f32(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::InjectProjection, &[weights, activation, output], 0.0, false)
    }
    /// Weighted RMS over four streams of2560 F32 elements. Epsilon is finite
    /// and nonnegative (including -0.0), matching the native launch refusal.
    /// Outputs publish only after completion and restoration.
    pub fn gr_norm_f32(
        &self,
        residual: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        epsilon: f32,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::Norm, &[residual, gamma, output], epsilon, false)
    }
    /// Fixed source-ordered division byHC=4 followed by SiLU on320 F32 values.
    pub fn gr_down_silu_hc_f32(&self, down: &DeviceBuffer<'_>, output: &mut DeviceBuffer<'_>) -> Result<()> {
        self.qwen_call(Operation::DownSilu, &[down, output], 0.0, false)
    }
}
