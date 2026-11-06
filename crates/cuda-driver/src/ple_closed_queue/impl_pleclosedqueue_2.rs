//! Moved out of the parent module by STRA-338: impl PleClosedQueue (2), impl Drop_for_PleClosedQueue, fn staging, fn float_staging.

#[allow(unused_imports)]
use super::*;

impl<'ctx> PleClosedQueue<'ctx> {
    /// All actual weights are borrowed through the completed drain. No source,
    /// history, position, phase or session authority can be minted by this API.
    pub fn compose<'loan>(
        &'loan mut self,
        weights: PleClosedWeights<'_, '_>,
        embedding: &[f32],
        streams: &[f32],
        history: &[f32],
    ) -> Result<PleClosedCompletion<'loan, 'ctx>> {
        let handles = self.handles()?;
        for (values, words) in [(embedding, 2560), (streams, 10240), (history, 92160)] {
            if values.len() != words {
                return Err(Error::InvalidQwenShape);
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(Error::InvalidDriverValue("PLE finite source"));
            }
        }
        self.weight(weights.key, 52_428_800, 2)?;
        self.weight(weights.value, 13_107_200, 2)?;
        for weight in weights.aux.iter().take(3) {
            self.weight(weight, 40960, 4)?;
        }
        self.weight(weights.aux[3], 81920, 2)?;
        let mut commands = Vec::new();
        commands.try_reserve_exact(19).map_err(|_| Error::HostAllocation)?;
        self.qwen(
            &mut commands,
            Operation::Bf16,
            &[weights.key, self.buffer(0)?, self.buffer(3)?],
            qwen_ffi::bf16_layout(10240, 2560)?,
        )?;
        self.scan(&mut commands, 0)?;
        self.qwen(
            &mut commands,
            Operation::Bf16,
            &[weights.value, self.buffer(0)?, self.buffer(4)?],
            qwen_ffi::bf16_layout(2560, 2560)?,
        )?;
        self.scan(&mut commands, 1)?;
        self.qwen(
            &mut commands,
            Operation::PleNorm,
            &[self.buffer(3)?, weights.aux[0], self.buffer(5)?],
            Operation::PleNorm.layout(),
        )?;
        self.scan(&mut commands, 2)?;
        self.qwen(
            &mut commands,
            Operation::PleNorm,
            &[self.buffer(1)?, weights.aux[1], self.buffer(6)?],
            Operation::PleNorm.layout(),
        )?;
        self.scan(&mut commands, 3)?;
        self.qwen(
            &mut commands,
            Operation::PleGate,
            &[self.buffer(5)?, self.buffer(6)?, self.buffer(7)?],
            Operation::PleGate.layout(),
        )?;
        self.scan(&mut commands, 4)?;
        self.qwen(
            &mut commands,
            Operation::PleBroadcast,
            &[self.buffer(4)?, self.buffer(7)?, self.buffer(8)?],
            Operation::PleBroadcast.layout(),
        )?;
        self.scan(&mut commands, 5)?;
        self.qwen(
            &mut commands,
            Operation::PleNorm,
            &[self.buffer(8)?, weights.aux[2], self.buffer(9)?],
            Operation::PleNorm.layout(),
        )?;
        self.scan(&mut commands, 6)?;
        self.qwen(
            &mut commands,
            Operation::PleConv,
            &[self.buffer(2)?, self.buffer(9)?, weights.aux[3], self.buffer(10)?, self.buffer(11)?],
            Operation::PleConv.layout(),
        )?;
        self.scan(&mut commands, 7)?;
        self.scan(&mut commands, 8)?;
        self.qwen(
            &mut commands,
            Operation::PleResidual,
            &[self.buffer(1)?, self.buffer(8)?, self.buffer(10)?, self.buffer(12)?],
            Operation::PleResidual.layout(),
        )?;
        self.scan(&mut commands, 9)?;
        let mut embedding_bytes = float_staging(embedding)?;
        let mut streams_bytes = float_staging(streams)?;
        let mut history_bytes = float_staging(history)?;
        let mut statuses = staging(40)?;
        let mut streams_out = staging(40960)?;
        let mut history_out = staging(368640)?;
        let mut streams_values = float_owner(10240)?;
        let mut history_values = float_owner(92160)?;
        let mut reset = ffi::MmqResidentArguments::zero(handles[13], 10);
        let context = self.context;
        let guard = context.enter()?;
        let mut operation = context.driver.api.copy_from(handles[0], &embedding_bytes);
        if operation.is_ok() {
            operation = context.driver.api.copy_from(handles[1], &streams_bytes);
        }
        if operation.is_ok() {
            operation = context.driver.api.copy_from(handles[2], &history_bytes);
        }
        if operation.is_ok() {
            operation =
                context.driver.api.launch_mmq_resident(self.finite.ok_or(Error::ContextPoisoned)?[0], 10, &mut reset);
        }
        for command in &mut commands {
            if operation.is_err() {
                break;
            }
            operation = command.launch(context);
        }
        if operation.is_ok() {
            operation = context.driver.api.copy_to(handles[13], &mut statuses);
        }
        if operation.is_ok() {
            operation = context.driver.api.copy_to(handles[12], &mut streams_out);
        }
        if operation.is_ok() {
            operation = context.driver.api.copy_to(handles[11], &mut history_out);
        }
        let sync = context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((
                commands,
                reset,
                embedding_bytes,
                streams_bytes,
                history_bytes,
                statuses,
                streams_out,
                history_out,
                streams_values,
                history_values,
                weights,
            ));
            context.retain_driver();
            return combine(combine(operation, sync), pop).map(|()| unreachable!("uncertain PLE drain"));
        }
        combine(combine(operation, sync), pop)?;
        let mut flags = [0; 10];
        for (flag, bytes) in flags.iter_mut().zip(statuses.as_chunks::<4>().0) {
            *flag = u32::from_le_bytes(*bytes);
            if *flag > 1 {
                self.failed = true;
                context.poisoned.set(true);
                return Err(Error::InvalidDriverValue("PLE finite status"));
            }
        }
        for (value, bytes) in streams_values.iter_mut().zip(streams_out.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*bytes);
        }
        for (value, bytes) in history_values.iter_mut().zip(history_out.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*bytes);
        }
        // Staging is no longer exposed or used once the actual completion drains.
        embedding_bytes.clear();
        streams_bytes.clear();
        history_bytes.clear();
        Ok(PleClosedCompletion {
            owner: self,
            flags,
            streams: streams_values.into_boxed_slice(),
            history: history_values.into_boxed_slice(),
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.functions = None;
        self.finite = None;
        let mut result = Ok(());
        for slot in &mut self.buffers {
            if let Some(buffer) = slot.take() {
                let release = if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    Err(Error::ContextPoisoned)
                } else {
                    buffer.release()
                };
                if release.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, release);
            }
        }
        if let Some(module) = self.module.take() {
            let release = if self.context.is_poisoned() {
                self.context.retain_driver();
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(guard) => {
                        let unload = self.context.driver.api.unload(module);
                        let pop = guard.finish();
                        combine(unload, pop)
                    }
                    Err(error) => Err(error),
                }
            };
            if release.is_err() {
                self.context.poisoned.set(true);
                self.context.retain_driver();
            }
            result = combine(result, release);
        }
        result
    }
}
impl Drop for PleClosedQueue<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
pub(super) fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result.try_reserve_exact(bytes).map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}
pub(super) fn float_staging(values: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = staging(values.len().checked_mul(4).ok_or(Error::HostAllocation)?)?;
    for (value, out) in values.iter().zip(bytes.as_chunks_mut::<4>().0) {
        out.copy_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}
