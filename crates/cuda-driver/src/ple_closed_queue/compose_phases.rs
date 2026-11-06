//! STRA-338 size: the phases of `PleClosedQueue::compose`, extracted in command order.

#[allow(unused_imports)]
use super::*;

/// Host buffers one compose stages its uploads in and reads its results back into.
pub(super) struct ComposeHost {
    pub(super) embedding_bytes: Vec<u8>,
    pub(super) streams_bytes: Vec<u8>,
    pub(super) history_bytes: Vec<u8>,
    pub(super) statuses: Vec<u8>,
    pub(super) streams_out: Vec<u8>,
    pub(super) history_out: Vec<u8>,
    pub(super) streams_values: Vec<f32>,
    pub(super) history_values: Vec<f32>,
}

impl ComposeHost {
    pub(super) fn new(embedding: &[f32], streams: &[f32], history: &[f32]) -> Result<Self> {
        Ok(Self {
            embedding_bytes: float_staging(embedding)?,
            streams_bytes: float_staging(streams)?,
            history_bytes: float_staging(history)?,
            statuses: staging(40)?,
            streams_out: staging(40960)?,
            history_out: staging(368640)?,
            streams_values: float_owner(10240)?,
            history_values: float_owner(92160)?,
        })
    }

    /// Decodes the drained status words and result rows; a status above 1 is a failed finite check.
    pub(super) fn decode_flags(&mut self) -> Option<[u32; 10]> {
        let mut flags = [0; 10];
        for (flag, bytes) in flags.iter_mut().zip(self.statuses.as_chunks::<4>().0) {
            *flag = u32::from_le_bytes(*bytes);
            if *flag > 1 {
                return None;
            }
        }
        for (value, bytes) in self.streams_values.iter_mut().zip(self.streams_out.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*bytes);
        }
        for (value, bytes) in self.history_values.iter_mut().zip(self.history_out.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*bytes);
        }
        Some(flags)
    }
}

impl<'ctx> PleClosedQueue<'ctx> {
    /// Checks the source lengths and finiteness, then every weight's size and alignment.
    pub(super) fn check_compose_inputs(
        &self,
        weights: &PleClosedWeights<'_, '_>,
        (embedding, streams, history): (&[f32], &[f32], &[f32]),
    ) -> Result<()> {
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
        self.weight(weights.aux[3], 81920, 2)
    }

    /// The nineteen launches of one compose: both BF16 projections, the norms, gate, broadcast, conv and residual.
    pub(super) fn compose_commands(&self, weights: &PleClosedWeights<'_, '_>) -> Result<Vec<Command>> {
        let mut commands = Vec::new();
        commands.try_reserve_exact(19).map_err(|_| Error::HostAllocation)?;
        self.push_projections(&mut commands, weights)?;
        self.push_norms(&mut commands, weights)?;
        self.push_mix(&mut commands)?;
        self.push_late_norm(&mut commands, weights)?;
        self.push_conv(&mut commands, weights)?;
        self.push_residual(&mut commands)?;
        Ok(commands)
    }

    fn push_projections(&self, commands: &mut Vec<Command>, weights: &PleClosedWeights<'_, '_>) -> Result<()> {
        self.qwen(
            commands,
            Operation::Bf16,
            &[weights.key, self.buffer(0)?, self.buffer(3)?],
            qwen_ffi::bf16_layout(10240, 2560)?,
        )?;
        self.scan(commands, 0)?;
        self.qwen(
            commands,
            Operation::Bf16,
            &[weights.value, self.buffer(0)?, self.buffer(4)?],
            qwen_ffi::bf16_layout(2560, 2560)?,
        )?;
        self.scan(commands, 1)
    }

    fn push_norms(&self, commands: &mut Vec<Command>, weights: &PleClosedWeights<'_, '_>) -> Result<()> {
        self.qwen(
            commands,
            Operation::PleNorm,
            &[self.buffer(3)?, weights.aux[0], self.buffer(5)?],
            Operation::PleNorm.layout(),
        )?;
        self.scan(commands, 2)?;
        self.qwen(
            commands,
            Operation::PleNorm,
            &[self.buffer(1)?, weights.aux[1], self.buffer(6)?],
            Operation::PleNorm.layout(),
        )?;
        self.scan(commands, 3)
    }

    fn push_mix(&self, commands: &mut Vec<Command>) -> Result<()> {
        self.qwen(
            commands,
            Operation::PleGate,
            &[self.buffer(5)?, self.buffer(6)?, self.buffer(7)?],
            Operation::PleGate.layout(),
        )?;
        self.scan(commands, 4)?;
        self.qwen(
            commands,
            Operation::PleBroadcast,
            &[self.buffer(4)?, self.buffer(7)?, self.buffer(8)?],
            Operation::PleBroadcast.layout(),
        )?;
        self.scan(commands, 5)
    }

    fn push_late_norm(&self, commands: &mut Vec<Command>, weights: &PleClosedWeights<'_, '_>) -> Result<()> {
        self.qwen(
            commands,
            Operation::PleNorm,
            &[self.buffer(8)?, weights.aux[2], self.buffer(9)?],
            Operation::PleNorm.layout(),
        )?;
        self.scan(commands, 6)
    }

    fn push_conv(&self, commands: &mut Vec<Command>, weights: &PleClosedWeights<'_, '_>) -> Result<()> {
        self.qwen(
            commands,
            Operation::PleConv,
            &[self.buffer(2)?, self.buffer(9)?, weights.aux[3], self.buffer(10)?, self.buffer(11)?],
            Operation::PleConv.layout(),
        )?;
        self.scan(commands, 7)?;
        self.scan(commands, 8)
    }

    fn push_residual(&self, commands: &mut Vec<Command>) -> Result<()> {
        self.qwen(
            commands,
            Operation::PleResidual,
            &[self.buffer(1)?, self.buffer(8)?, self.buffer(10)?, self.buffer(12)?],
            Operation::PleResidual.layout(),
        )?;
        self.scan(commands, 9)
    }

    /// Uploads the sources, resets the finite flags, launches every command and downloads status, streams and
    /// history; the first failure stops the rest.
    pub(super) fn drain_ops(
        &self,
        handles: &[ffi::BufferHandle; 14],
        commands: &mut [Command],
        reset: &mut ffi::MmqResidentArguments,
        host: &mut ComposeHost,
    ) -> Result<()> {
        let context = self.context;
        context.driver.api.copy_from(handles[0], &host.embedding_bytes)?;
        context.driver.api.copy_from(handles[1], &host.streams_bytes)?;
        context.driver.api.copy_from(handles[2], &host.history_bytes)?;
        context.driver.api.launch_mmq_resident(self.finite.ok_or(Error::ContextPoisoned)?[0], 10, reset)?;
        for command in commands {
            command.launch(context)?;
        }
        context.driver.api.copy_to(handles[13], &mut host.statuses)?;
        context.driver.api.copy_to(handles[12], &mut host.streams_out)?;
        context.driver.api.copy_to(handles[11], &mut host.history_out)
    }
}
