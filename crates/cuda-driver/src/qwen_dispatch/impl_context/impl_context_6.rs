//! Moved out of the parent module by STRA-338: impl Context (6).

#[allow(unused_imports)]
use super::*;



impl Context<'_> {

    /// Complete one fixed layer GR read using the original five kernels and
    /// original finite mask. Bit i denotes nonfinite values at stage i; the
    /// caller uses the first set bit before publishing a stage result. This
    /// opt-in composite has one final completion fence, never a pending result
    /// or generic asynchronous capability. The old per-launch methods remain.
    #[allow(clippy::too_many_arguments)] // Exact closed five-operation operand set.
    pub fn gr_read_chain_queued(
        &self,
        residual: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        down_weights: &DeviceBuffer<'_>,
        up_weights: &DeviceBuffer<'_>,
        epsilon: f32,
        xn: &mut DeviceBuffer<'_>,
        down: &mut DeviceBuffer<'_>,
        activated: &mut DeviceBuffer<'_>,
        gates: &mut DeviceBuffer<'_>,
        products: &mut DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<u32> {
        let inputs = [residual, gamma, down_weights, up_weights];
        let outputs = [&*xn, &*down, &*activated, &*gates, &*products, &*mixed];
        // Original per-operation layout, asset, Context and native index
        // checks, all completed before any registration/allocation/mutation.
        let admitted = [
            admission(
                self,
                &[residual, gamma, &*xn],
                Admission {
                    operation: Operation::Norm,
                    layout: Ok(Operation::Norm.layout()),
                    asset: qwen_ffi::asset(Operation::Norm),
                    epsilon,
                    in_place: false,
                },
            )?,
            admission(
                self,
                &[down_weights, &*xn, &*down],
                Admission {
                    operation: Operation::Down,
                    layout: Ok(Operation::Down.layout()),
                    asset: qwen_ffi::asset(Operation::Down),
                    epsilon,
                    in_place: false,
                },
            )?,
            admission(
                self,
                &[&*down, &*activated],
                Admission {
                    operation: Operation::DownSilu,
                    layout: Ok(Operation::DownSilu.layout()),
                    asset: qwen_ffi::asset(Operation::DownSilu),
                    epsilon,
                    in_place: false,
                },
            )?,
            admission(
                self,
                &[up_weights, &*activated, &*gates],
                Admission {
                    operation: Operation::Up,
                    layout: Ok(Operation::Up.layout()),
                    asset: qwen_ffi::asset(Operation::Up),
                    epsilon,
                    in_place: false,
                },
            )?,
            admission(
                self,
                &[&*xn, &*gates, &*products, &*mixed],
                Admission {
                    operation: Operation::LayerGate,
                    layout: Ok(Operation::LayerGate.layout()),
                    asset: qwen_ffi::asset(Operation::LayerGate),
                    epsilon,
                    in_place: false,
                },
            )?,
        ];
        // Per-stage alias checks alone cannot see future weights or another
        // stage output. Refuse every cross-stage alias before the first write.
        for (i, output) in outputs.iter().enumerate() {
            let handle = output.handle.ok_or(Error::ContextPoisoned)?;
            for input in inputs {
                if handle.overlaps(
                    output.bytes,
                    input.handle.ok_or(Error::ContextPoisoned)?,
                    input.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for prior in &outputs[..i] {
                if handle.overlaps(
                    output.bytes,
                    prior.handle.ok_or(Error::ContextPoisoned)?,
                    prior.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        if self
            .allocated
            .get()
            .checked_add(4)
            .ok_or(Error::InvalidQwenShape)?
            > self.budget
        {
            return Err(Error::BudgetExceeded);
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver")))]
        {
            return Err(Error::UnsupportedPlatform);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
        {
            let assets = std::array::from_fn(|i| admitted[i].0);
            let kernels = prepare_gr_read_set(self, assets)?;
            let status = self.allocate(4)?;
            let result = (|| {
                let status_handle = status.handle.ok_or(Error::ContextPoisoned)?;
                let mut arguments: [Arguments; 5] = std::array::from_fn(|i| {
                    let (asset, layout, handles) = admitted[i];
                    Arguments::with_layout(asset.operation, layout, handles, epsilon)
                });
                let handles = [
                    xn.handle.ok_or(Error::ContextPoisoned)?,
                    down.handle.ok_or(Error::ContextPoisoned)?,
                    activated.handle.ok_or(Error::ContextPoisoned)?,
                    gates.handle.ok_or(Error::ContextPoisoned)?,
                    products.handle.ok_or(Error::ContextPoisoned)?,
                    status_handle,
                ];
                let mut finite_arguments = ffi::GrReadGuardArguments::new(handles);
                // Owned host buffers outlive all attempted commands; never
                // pass stack/borrowed readback storage to an uncertain driver.
                let zero = vec![0u8; 4];
                let mut readback = vec![0u8; 4];
                let guard = self.enter()?;
                let mut commands = self.driver.api.copy_from(status_handle, &zero);
                for (i, argument) in arguments.iter_mut().enumerate() {
                    if commands.is_err() {
                        break;
                    }
                    commands = self.driver.api.launch_qwen(
                        kernels[i].function,
                        assets[i].operation,
                        argument,
                    );
                }
                if commands.is_ok() {
                    commands = self
                        .driver
                        .api
                        .launch_gr_read_guard(kernels[5].function, &mut finite_arguments);
                }
                if commands.is_ok() {
                    commands = self.driver.api.copy_to(status_handle, &mut readback);
                }
                // Fence ALL attempted same-stream commands even on a failed
                // enqueue. Launch/copy -> sync -> restore retains precedence.
                let sync = self.driver.api.synchronize();
                if sync.is_err() {
                    self.poison();
                    self.retain_driver();
                }
                let pop = guard.finish();
                if sync.is_err() || pop.is_err() {
                    std::mem::forget((arguments, finite_arguments, zero, readback));
                    return combine(combine(commands, sync), pop).map(|()| 0);
                }
                combine(combine(commands, sync), pop)?;
                let mask = u32::from_le_bytes(
                    readback
                        .as_slice()
                        .try_into()
                        .map_err(|_| Error::InvalidQwenShape)?,
                );
                if mask & !31 != 0 {
                    return Err(Error::InvalidDriverValue("GR finite witness"));
                }
                Ok(mask)
            })();
            combine(result, status.release())
        }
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
        self.qwen_call(
            Operation::InjectProjection,
            &[weights, activation, output],
            0.0,
            false,
        )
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
    pub fn gr_down_silu_hc_f32(
        &self,
        down: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::DownSilu, &[down, output], 0.0, false)
    }
}
