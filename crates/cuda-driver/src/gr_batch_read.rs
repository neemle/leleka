//! Closed T-bank adapter for the original GR arithmetic. No host scalar read
//! loop: all actual row offsets are admitted before one queued completion.
//! This preserves MMVF F32 operands/reduction; it does not claim Strata GEMM
//! rounding equivalence or expose a model/row/finite capability.
use super::*;

const SIZES: [usize; 11] = [
    40960, 40960, 1280, 1280, 40960, 40960, 10240, 16, 10240, 40960, 32,
];
const OPS: [Operation; 6] = [
    Operation::Norm,
    Operation::Down,
    Operation::DownSilu,
    Operation::Up,
    Operation::LayerGate,
    Operation::InjectProjection,
];
const RESERVE: usize = 128 * 1024 * 1024;

/// Complete host outputs from the actual corresponding whole T banks.
pub struct GrMicroValues {
    pub mixed: Box<[f32]>,
    pub inject: Box<[f32]>,
}

/// One actual current microbatch, exclusively owned through attention write
/// and the immediate FFN read. Whole candidate/residual owners are swapped
/// only after completed full finite readback; no arbitrary subview is public.
pub struct GrMicrobatchRead<'ctx> {
    context: &'ctx Context<'ctx>,
    tokens: usize,
    buffers: [Option<DeviceBuffer<'ctx>>; 11],
    finite_module: Option<ffi::ModuleHandle>,
    finite: Option<ffi::FunctionHandle>,
    phase: u8,
    failed: bool,
}
impl Context<'_> {
    pub fn gr_microbatch_read(
        &self,
        tokens: usize,
        streams: &[f32],
    ) -> Result<GrMicrobatchRead<'_>> {
        GrMicrobatchRead::new(self, tokens, streams)
    }
}
fn checked_row(tokens: usize, index: usize, bytes: usize) -> Result<(usize, usize)> {
    if !(1..=64).contains(&tokens) || index >= tokens || bytes == 0 || !bytes.is_multiple_of(4) {
        return Err(Error::InvalidQwenShape);
    }
    Ok((
        tokens.checked_mul(bytes).ok_or(Error::InvalidQwenShape)?,
        index.checked_mul(bytes).ok_or(Error::InvalidQwenShape)?,
    ))
}
fn encode(values: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::HostAllocation)?)
        .map_err(|_| Error::HostAllocation)?;
    bytes.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    Ok(bytes)
}
impl<'ctx> GrMicrobatchRead<'ctx> {
    fn new(context: &'ctx Context<'ctx>, tokens: usize, streams: &[f32]) -> Result<Self> {
        checked_row(tokens, 0, 40960)?;
        if streams.len() != tokens * 10240 {
            return Err(Error::InvalidQwenShape);
        }
        if streams.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidDriverValue("GR micro input finite"));
        }
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let required = SIZES.iter().try_fold(RESERVE, |sum, n| {
            sum.checked_add(n * tokens).ok_or(Error::BudgetExceeded)
        })?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let staging = encode(streams)?;
        let mut owner = Self {
            context,
            tokens,
            buffers: std::array::from_fn(|_| None),
            finite_module: None,
            finite: None,
            phase: 0,
            failed: false,
        };
        let result = (|| {
            for (slot, size) in SIZES.into_iter().enumerate() {
                owner.buffers[slot] = Some(context.allocate(size * tokens)?);
            }
            let guard = context.enter()?;
            let load = (|| {
                let module = context.driver.api.load_mmq_resident()?;
                owner.finite_module = Some(module);
                owner.finite = Some(context.driver.api.mmq_resident_function(module, 1)?);
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poison();
                context.retain_driver();
            }
            combine(load, pop)?;
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            owner.buffers[0]
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .copy_from_owned(staging)?;
            Ok(())
        })();
        if let Err(primary) = result {
            return combine(Err(primary), owner.close());
        }
        Ok(owner)
    }
    pub fn tokens(&self) -> usize {
        self.tokens
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(DeviceBuffer::len).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    fn buffer(&self, slot: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        self.buffers
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or(Error::ContextPoisoned)
    }
    fn handle(&self, slot: usize, row: usize) -> Result<ffi::BufferHandle> {
        let buffer = self.buffer(slot)?;
        let (whole, offset) = checked_row(self.tokens, row, SIZES[slot])?;
        if !std::ptr::eq(self.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.len() != whole {
            return Err(Error::InvalidQwenShape);
        }
        buffer
            .handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(whole, offset, SIZES[slot])
    }
    fn validate(&self, weights: &[&DeviceBuffer<'_>]) -> Result<()> {
        if self.is_failed() || self.finite_module.is_none() || self.finite.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for (i, buffer) in self.buffers.iter().enumerate() {
            let buffer = buffer.as_ref().ok_or(Error::ContextPoisoned)?;
            self.handle(i, self.tokens - 1)?;
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            for prior in self.buffers[..i].iter().flatten() {
                if handle.overlaps(
                    buffer.bytes,
                    prior.handle.ok_or(Error::ContextPoisoned)?,
                    prior.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for weight in weights {
                if !std::ptr::eq(self.context, weight.context) {
                    return Err(Error::ContextMismatch);
                }
                if handle.overlaps(
                    buffer.bytes,
                    weight.handle.ok_or(Error::ContextPoisoned)?,
                    weight.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    fn row_arguments(
        &self,
        row: usize,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
    ) -> Result<[Arguments; 6]> {
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(Error::InvalidQwenShape);
        }
        let sizes = [40960, 6553600, 6553600, 81920];
        let mut w = [self.handle(0, row)?; 4];
        for (i, weight) in weights.iter().enumerate() {
            if weight.len() != sizes[i] {
                return Err(Error::InvalidQwenShape);
            }
            w[i] = weight.handle.ok_or(Error::ContextPoisoned)?;
        }
        let mut h = [self.handle(0, row)?; 8];
        for (i, handle) in h.iter_mut().enumerate() {
            *handle = self.handle(i, row)?;
        }
        let sets: [&[ffi::BufferHandle]; 6] = [
            &[h[0], w[0], h[1]],
            &[w[1], h[1], h[2]],
            &[h[2], h[3]],
            &[w[2], h[3], h[4]],
            &[h[1], h[4], h[5], h[6]],
            &[w[3], h[1], h[7]],
        ];
        let mut prepared = Vec::new();
        prepared
            .try_reserve_exact(6)
            .map_err(|_| Error::HostAllocation)?;
        for (operation, set) in OPS.into_iter().zip(sets) {
            let asset = qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
            asset.validate(operation)?;
            let layout = operation.layout();
            let mut handles = [set[0]; 9];
            handles[..set.len()].copy_from_slice(set);
            ranges_layout(operation, layout, handles, layout.bytes, false)?;
            prepared.push(Arguments::with_layout(operation, layout, handles, epsilon));
        }
        prepared.try_into().map_err(|_| Error::InvalidQwenShape)
    }
    // Seven separate actual status words per row preserve complete ordered
    // Norm/Down/Silu/Up/products/mixed/inject refusal arbitration. The reused
    // integer finite kernel sets bit0 only and scans every actual F32 word.
    pub fn read(&mut self, weights: [&DeviceBuffer<'_>; 4], epsilon: f32) -> Result<GrMicroValues> {
        if self.phase != 0 {
            return Err(Error::InvalidQwenShape);
        }
        self.validate(&weights)?;
        let mut arguments = Vec::new();
        arguments
            .try_reserve_exact(self.tokens)
            .map_err(|_| Error::HostAllocation)?;
        let mut scans = Vec::new();
        scans
            .try_reserve_exact(self.tokens * 7)
            .map_err(|_| Error::HostAllocation)?;
        for row in 0..self.tokens {
            arguments.push(self.row_arguments(row, weights, epsilon)?);
            for (stage, slot) in [1, 2, 3, 4, 5, 6, 7].into_iter().enumerate() {
                let status = self.handle(10, row)?.checked_subspan(32, stage * 4, 4)?;
                scans.push(ffi::MmqResidentArguments::finite(
                    self.handle(slot, row)?,
                    status,
                    0,
                    (SIZES[slot] / 4) as u32,
                    0,
                ));
            }
        }
        let zero = vec![0u8; 32 * self.tokens];
        let mut readback = vec![0u8; 32 * self.tokens];
        let guard = self.context.enter()?;
        let kernels = (|| {
            let mut result = Vec::new();
            result
                .try_reserve_exact(6)
                .map_err(|_| Error::HostAllocation)?;
            for operation in OPS {
                result.push(registered(
                    self.context,
                    &self.context.qwen_kernels,
                    qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?,
                )?);
            }
            Ok(result)
        })();
        let kernels = match kernels {
            Ok(kernels) => kernels,
            Err(error) => {
                let pop = guard.finish();
                if pop.is_err() {
                    self.failed = true;
                    self.context.poison();
                    self.context.retain_driver();
                }
                return combine(Err(error), pop);
            }
        };
        let status = self.buffer(10)?.handle.ok_or(Error::ContextPoisoned)?;
        let finite = self.finite.ok_or(Error::ContextPoisoned)?;
        let mut commands = self.context.driver.api.copy_from(status, &zero);
        let initialized = commands.is_ok();
        let mut completed_scans = 0usize;
        for (row, row_args) in arguments.iter_mut().enumerate() {
            for stage in 0..6 {
                if commands.is_err() {
                    break;
                }
                commands = self.context.driver.api.launch_qwen(
                    kernels[stage].function,
                    OPS[stage],
                    &mut row_args[stage],
                );
                if commands.is_ok() {
                    let scan_stage = if stage == 5 { 6 } else { stage };
                    let words = SIZES[[1, 2, 3, 4, 5, 7][stage]] / 4;
                    commands = self.context.driver.api.launch_mmq_resident(
                        finite,
                        words as u32,
                        &mut scans[row * 7 + scan_stage],
                    );
                    if commands.is_ok() {
                        completed_scans += 1;
                    }
                }
                if stage == 4 && commands.is_ok() {
                    commands = self.context.driver.api.launch_mmq_resident(
                        finite,
                        2560,
                        &mut scans[row * 7 + 5],
                    );
                    if commands.is_ok() {
                        completed_scans += 1;
                    }
                }
            }
            if commands.is_err() {
                break;
            }
        }
        let read_status = if initialized {
            self.context.driver.api.copy_to(status, &mut readback)
        } else {
            Ok(())
        };
        let status_read = initialized && read_status.is_ok();
        let commands = combine(commands, read_status);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if commands.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
        }
        if sync.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
            std::mem::forget((arguments, scans, zero, readback));
        } else {
            // A later enqueue failure cannot replace an earlier completed
            // numeric refusal. Only actually enqueued scans, successful
            // status readback and confirmed sync/pop authorize this ordering.
            if status_read {
                let mut scan_index = 0usize;
                for row in readback.chunks_exact(32) {
                    for (stage, bytes) in row.chunks_exact(4).take(7).enumerate() {
                        if scan_index >= completed_scans {
                            break;
                        }
                        scan_index += 1;
                        let flag = u32::from_le_bytes(
                            bytes.try_into().map_err(|_| Error::InvalidQwenShape)?,
                        );
                        if flag & !1 != 0 {
                            self.failed = true;
                            return Err(Error::InvalidDriverValue("GR micro finite status"));
                        }
                        if flag != 0 {
                            return Err(Error::NonFiniteMmqOutput(STAGES[stage]));
                        }
                    }
                }
            }
            combine(combine(commands, sync), pop)?;
            let mixed = decode(self.buffer(6)?)?;
            let inject = decode(self.buffer(7)?)?;
            self.phase = 1;
            return Ok(GrMicroValues { mixed, inject });
        }
        combine(combine(commands, sync), pop)
            .map(|()| unreachable!("uncertain completion is an error"))
    }
    /// Original residual write consumes retained real input and injection banks.
    /// Blocks are the only new upload. Completed candidate is retained as the
    /// next input bank, while canonical host values remain truthful.
    pub fn inject(&mut self, blocks: &[f32]) -> Result<Box<[f32]>> {
        if self.phase != 1 {
            return Err(Error::InvalidQwenShape);
        }
        self.validate(&[])?;
        if blocks.len() != self.tokens * 2560 {
            return Err(Error::InvalidQwenShape);
        }
        if blocks.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidDriverValue("GR micro block finite"));
        }
        let staging = encode(blocks)?;
        let mut arguments = Vec::new();
        let mut scans = Vec::new();
        arguments
            .try_reserve_exact(self.tokens)
            .map_err(|_| Error::HostAllocation)?;
        scans
            .try_reserve_exact(self.tokens)
            .map_err(|_| Error::HostAllocation)?;
        let operation = Operation::InjectResidual;
        let asset = qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
        asset.validate(operation)?;
        for row in 0..self.tokens {
            let layout = operation.layout();
            let mut handles = [self.handle(0, row)?; 9];
            for (i, slot) in [0, 8, 7, 9].into_iter().enumerate() {
                handles[i] = self.handle(slot, row)?;
            }
            ranges_layout(operation, layout, handles, layout.bytes, false)?;
            arguments.push(Arguments::with_layout(operation, layout, handles, 0.));
            scans.push(ffi::MmqResidentArguments::finite(
                handles[3],
                self.handle(10, row)?.checked_subspan(32, 28, 4)?,
                0,
                10240,
                0,
            ));
        }
        let zero = vec![0u8; 32 * self.tokens];
        let mut readback = vec![0u8; 32 * self.tokens];
        let status = self.buffer(10)?.handle.ok_or(Error::ContextPoisoned)?;
        let block = self.buffer(8)?.handle.ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter()?;
        let kernel = match registered(self.context, &self.context.qwen_kernels, asset) {
            Ok(kernel) => kernel,
            Err(error) => {
                let pop = guard.finish();
                if pop.is_err() {
                    self.failed = true;
                    self.context.poison();
                    self.context.retain_driver();
                }
                return combine(Err(error), pop);
            }
        };
        let mut commands = self.context.driver.api.copy_from(block, &staging);
        if commands.is_ok() {
            commands = self.context.driver.api.copy_from(status, &zero);
        }
        let initialized = commands.is_ok();
        let mut completed_scans = 0usize;
        for (args, scan) in arguments.iter_mut().zip(scans.iter_mut()) {
            if commands.is_err() {
                break;
            }
            commands = self
                .context
                .driver
                .api
                .launch_qwen(kernel.function, operation, args);
            if commands.is_ok() {
                commands = self.context.driver.api.launch_mmq_resident(
                    self.finite.ok_or(Error::ContextPoisoned)?,
                    10240,
                    scan,
                );
            }
            if commands.is_ok() {
                completed_scans += 1;
            }
        }
        let read_status = if initialized {
            self.context.driver.api.copy_to(status, &mut readback)
        } else {
            Ok(())
        };
        let status_read = initialized && read_status.is_ok();
        let commands = combine(commands, read_status);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if commands.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
        }
        if sync.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
            std::mem::forget((arguments, scans, staging, zero, readback));
            return combine(combine(commands, sync), pop)
                .map(|()| unreachable!("uncertain completion"));
        }
        if status_read {
            for row in readback.chunks_exact(32).take(completed_scans) {
                let flag = u32::from_le_bytes(
                    row[28..32]
                        .try_into()
                        .map_err(|_| Error::InvalidQwenShape)?,
                );
                if flag & !1 != 0 {
                    self.failed = true;
                    return Err(Error::InvalidDriverValue("GR micro candidate status"));
                }
                if flag != 0 {
                    return Err(Error::NonFiniteMmqOutput("GR inject candidate"));
                }
            }
        }
        combine(combine(commands, sync), pop)?;
        let values = decode(self.buffer(9)?)?;
        self.buffers.swap(0, 9);
        self.phase = 0;
        Ok(values)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        for slot in self.buffers.iter_mut().rev() {
            if let Some(buffer) = slot.take() {
                let release = if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    self.context.retain_driver();
                    Err(Error::ContextPoisoned)
                } else {
                    buffer.release()
                };
                if release.is_err() {
                    self.context.poison();
                    self.context.retain_driver();
                }
                result = combine(result, release);
            }
        }
        self.finite = None;
        if let Some(module) = self.finite_module.take() {
            let release = if self.context.is_poisoned() {
                self.context.retain_driver();
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(guard) => combine(self.context.driver.api.unload(module), guard.finish()),
                    Err(error) => Err(error),
                }
            };
            if release.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            result = combine(result, release);
        }
        result
    }
}
const STAGES: [&str; 7] = [
    "GR norm",
    "GR down",
    "GR silu",
    "GR up",
    "GR products",
    "GR mixed",
    "GR inject",
];
impl Drop for GrMicrobatchRead<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
fn decode(buffer: &DeviceBuffer<'_>) -> Result<Box<[f32]>> {
    let bytes = buffer.copy_to_owned(buffer.len())?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes.len() / 4)
        .map_err(|_| Error::HostAllocation)?;
    values.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word)),
    );
    if values.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFiniteMmqOutput("GR canonical readback"));
    }
    Ok(values.into_boxed_slice())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn closed_micro_offsets_cover_disjoint_whole_banks_without_tail_views() {
        for tokens in [1, 2, 3, 63, 64] {
            for bytes in SIZES {
                let mut end = 0;
                for row in 0..tokens {
                    let (whole, offset) = checked_row(tokens, row, bytes).unwrap();
                    assert_eq!(offset, end);
                    end = offset + bytes;
                    assert!(end <= whole);
                }
                assert_eq!(end, tokens * bytes);
                assert_eq!(
                    checked_row(tokens, tokens, bytes),
                    Err(Error::InvalidQwenShape)
                );
            }
        }
        for invalid in [0, 65, usize::MAX] {
            assert_eq!(checked_row(invalid, 0, 40960), Err(Error::InvalidQwenShape));
        }
    }
}

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64",
    feature = "cuda-driver"
))]
mod installed {
    use super::*;
    use crate::Driver;

    fn upload<'a>(context: &'a Context<'a>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
        let mut buffer = context.allocate(bytes.len())?;
        buffer.copy_from(bytes)?;
        Ok(buffer)
    }
    type OriginalValues = (Box<[f32]>, Box<[f32]>, Box<[f32]>);
    fn original(
        context: &Context<'_>,
        weights: [&DeviceBuffer<'_>; 4],
        streams: &[f32],
        block: &[f32],
    ) -> Result<OriginalValues> {
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(10)
            .map_err(|_| Error::HostAllocation)?;
        for bytes in SIZES.iter().take(10) {
            buffers.push(context.allocate(*bytes)?);
        }
        let result = (|| {
            buffers[0].copy_from_owned(encode(streams)?)?;
            let [
                residual,
                xn,
                down,
                activated,
                gates,
                products,
                mixed,
                inject,
                output,
                candidate,
            ] = buffers.as_mut_slice()
            else {
                return Err(Error::InvalidQwenShape);
            };
            // Original independently completed calls and complete readback
            // are evaluated FIRST, including every intermediate finite check.
            context.gr_norm_f32(residual, weights[0], 1e-6, xn)?;
            decode(xn)?;
            context.gr_down_projection_bf16_f32(weights[1], xn, down)?;
            decode(down)?;
            context.gr_down_silu_hc_f32(down, activated)?;
            decode(activated)?;
            context.gr_up_projection_bf16_f32(weights[2], activated, gates)?;
            decode(gates)?;
            context.gr_gate_mean_layer_fused_f32(xn, gates, products, mixed)?;
            decode(products)?;
            let mixed_values = decode(mixed)?;
            context.gr_inject_projection_bf16_f32(weights[3], xn, inject)?;
            let injection_values = decode(inject)?;
            output.copy_from_owned(encode(block)?)?;
            context.gr_inject_residual_f32(residual, output, inject, candidate)?;
            Ok((mixed_values, injection_values, decode(candidate)?))
        })();
        let cleanup = buffers
            .into_iter()
            .rev()
            .fold(Ok(()), |old, buffer| combine(old, buffer.release()));
        combine(result, cleanup)
    }
    #[test]
    #[ignore = "Root-only changed genuine T-bank transport arithmetic gate"]
    fn original_first_microbank_read_inject_ffn_all_rows_bits_and_cleanup() {
        assert_eq!(
            std::env::var("LELEKA_STRA169_RUN_GR_MICROBATCH").as_deref(),
            Ok("yes")
        );
        let driver = Driver::load().unwrap();
        let device = driver.device(0).unwrap();
        let context = device.create_context(192 * 1024 * 1024).unwrap();
        let mut weights = Vec::new();
        for (count, bf16) in [
            (10240, false),
            (320 * 10240, true),
            (10240 * 320, true),
            (4 * 10240, true),
        ] {
            let mut bytes = Vec::new();
            for i in 0..count {
                let value = if bf16 {
                    if i % 13 == 0 { 0.015625f32 } else { 0.0 }
                } else {
                    1.0f32
                };
                if bf16 {
                    bytes.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
                } else {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            weights.push(upload(&context, &bytes).unwrap());
        }
        let result = (|| -> Result<usize> {
            let refs: [&DeviceBuffer<'_>; 4] = weights
                .iter()
                .collect::<Vec<_>>()
                .try_into()
                .map_err(|_| Error::InvalidQwenShape)?;
            let mut words = 0usize;
            for tokens in [1usize, 3, 64] {
                let streams: Vec<f32> = (0..tokens * 10240)
                    .map(|i| {
                        if i % 29 == 0 {
                            -0.0
                        } else {
                            ((i % 97) as f32 - 48.) * 0.00390625
                        }
                    })
                    .collect();
                let blocks: Vec<f32> = (0..tokens * 2560)
                    .map(|i| ((i % 19) as f32 - 9.) * 0.015625)
                    .collect();
                let mut expected_mixed = Vec::new();
                let mut expected_inject = Vec::new();
                let mut expected_streams = Vec::new();
                for row in 0..tokens {
                    let (mixed, inject, next) = original(
                        &context,
                        refs,
                        &streams[row * 10240..(row + 1) * 10240],
                        &blocks[row * 2560..(row + 1) * 2560],
                    )?;
                    expected_mixed.extend_from_slice(&mixed);
                    expected_inject.extend_from_slice(&inject);
                    expected_streams.extend_from_slice(&next);
                }
                let mut expected_ffn_mixed = Vec::new();
                let mut expected_ffn_inject = Vec::new();
                for row in 0..tokens {
                    let (mixed, inject, _) = original(
                        &context,
                        refs,
                        &expected_streams[row * 10240..(row + 1) * 10240],
                        &blocks[row * 2560..(row + 1) * 2560],
                    )?;
                    expected_ffn_mixed.extend_from_slice(&mixed);
                    expected_ffn_inject.extend_from_slice(&inject);
                }
                let mut bank = context.gr_microbatch_read(tokens, &streams)?;
                let attempted = (|| {
                    let first = bank.read(refs, 1e-6)?;
                    let injected = bank.inject(&blocks)?;
                    let ffn = bank.read(refs, 1e-6)?;
                    let actual = first
                        .mixed
                        .iter()
                        .chain(first.inject.iter())
                        .chain(injected.iter())
                        .chain(ffn.mixed.iter())
                        .chain(ffn.inject.iter());
                    let expected = expected_mixed
                        .iter()
                        .chain(expected_inject.iter())
                        .chain(expected_streams.iter())
                        .chain(expected_ffn_mixed.iter())
                        .chain(expected_ffn_inject.iter());
                    let mut same = true;
                    for (a, b) in actual.zip(expected) {
                        same &= a.to_bits() == b.to_bits();
                        words += 1;
                    }
                    Ok(same)
                })();
                // Release all real T banks before turning a numerical mismatch
                // into a gate failure. No fake model/current-row authority.
                let same = combine(attempted, bank.close())?;
                if !same {
                    return Err(Error::InvalidDriverValue("GR micro old-first bit mismatch"));
                }
            }
            // Same ONE changed-bank entry: a late gamma NaN/Inf is
            // observed by the old full read FIRST, then ordered bank status;
            // valid weights reuse the completed numerical-refusal owner.
            let streams: Vec<f32> = (0..3 * 10240)
                .map(|i| ((i % 31) as f32 + 1.) / 32.)
                .collect();
            let blocks = vec![0.125f32; 3 * 2560];
            let expected = original(&context, refs, &streams[..10240], &blocks[..2560])?.0;
            let mut bank = context.gr_microbatch_read(3, &streams)?;
            let faults = (|| {
                let mut observations = 0;
                for invalid in [f32::NAN, f32::INFINITY] {
                    let mut gamma = vec![1f32; 10240];
                    gamma[10239] = invalid;
                    let bad = upload(&context, &encode(&gamma)?)?;
                    let bad_refs = [&bad, refs[1], refs[2], refs[3]];
                    let old = original(&context, bad_refs, &streams[..10240], &blocks[..2560]);
                    let changed = bank.read(bad_refs, 1e-6);
                    let refused = matches!(old, Err(Error::NonFiniteMmqOutput(_)))
                        && matches!(changed, Err(Error::NonFiniteMmqOutput("GR norm")))
                        && !bank.is_failed();
                    bad.release()?;
                    if !refused {
                        return Err(Error::InvalidDriverValue(
                            "GR micro full finite arbitration",
                        ));
                    }
                    let valid = bank.read(refs, 1e-6)?;
                    if !valid.mixed[..2560]
                        .iter()
                        .zip(expected.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                    {
                        return Err(Error::InvalidDriverValue("GR micro status reset"));
                    }
                    let mut invalid_block = blocks.clone();
                    let last = invalid_block.len() - 1;
                    invalid_block[last] = invalid;
                    let before = bank.phase;
                    if !matches!(
                        bank.inject(&invalid_block),
                        Err(Error::InvalidDriverValue("GR micro block finite"))
                    ) || bank.phase != before
                        || bank.is_failed()
                    {
                        return Err(Error::InvalidDriverValue("GR micro prewrite refusal"));
                    }
                    bank.inject(&blocks)?;
                    observations += 3;
                    // Healthy bank reuse is already bit-tested above. Restore
                    // the same FIRST-reference input for the next fault pair.
                    let replacement = context.gr_microbatch_read(3, &streams)?;
                    let old_bank = std::mem::replace(&mut bank, replacement);
                    old_bank.close()?;
                }
                Ok(observations)
            })();
            let observations = combine(faults, bank.close())?;
            if observations != 6 {
                return Err(Error::InvalidDriverValue("GR micro guard count"));
            }
            Ok(words)
        })();
        let cleanup = weights
            .into_iter()
            .rev()
            .fold(Ok(()), |old, buffer| combine(old, buffer.release()));
        let allocated = context.allocated_bytes();
        let closed = context.close();
        let words = combine(combine(result, cleanup), closed).unwrap();
        assert_eq!(allocated, 0);
        eprintln!(
            "GR microbank original-FIRST words={words} bit_exact=true allocated0=true context_closed=true"
        );
    }
}
