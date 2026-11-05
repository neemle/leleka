//! Moved out of the parent module by STRA-338: impl OriginalSampler (2).

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalSampler<'ctx> {
    pub(in super::super) fn run(
        &mut self,
        commands: &mut [Launch],
        read_ids: bool,
        prob: bool,
    ) -> Result<(Vec<u8>, [u8; 4])> {
        self.validate_context(self.context)?;
        let mut ids = Vec::new();
        if read_ids {
            ids.try_reserve_exact(self.rows * 4)
                .map_err(|_| Error::HostAllocation)?;
            ids.resize(self.rows * 4, 0);
        }
        let mut probability = Vec::new();
        if prob {
            probability
                .try_reserve_exact(4)
                .map_err(|_| Error::HostAllocation)?;
            probability.resize(4, 0);
        }
        let guard = self.context.enter()?;
        let mut operation = Ok(());
        for command in commands {
            if operation.is_ok() {
                operation = self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                    command.entry,
                    command.grid,
                    command.block,
                    command.shared,
                    &mut command.args,
                );
            }
        }
        if operation.is_ok() && read_ids {
            operation = self.context.driver.api.copy_to(
                self.buffer(2)?.handle.ok_or(Error::ContextPoisoned)?,
                &mut ids,
            );
        }
        if operation.is_ok() && prob {
            operation = self.context.driver.api.copy_to(
                self.buffer(5)?.handle.ok_or(Error::ContextPoisoned)?,
                &mut probability,
            );
        }
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((ids, probability));
            return combine(combine(operation, sync), pop).map(|()| (Vec::new(), [0; 4]));
        }
        combine(combine(operation, sync), pop)?;
        Ok((
            ids,
            if prob {
                probability.try_into().expect("four bytes")
            } else {
                [0; 4]
            },
        ))
    }
    /// One actual verify window. Histories are actual row-specific IDs from the
    /// caller's consumed tail/window, not a capability or inferred accepted prefix.
    pub fn sample(
        &mut self,
        logits: &DeviceBuffer<'_>,
        rows: usize,
        histories: &[i32],
        params: SamplerParams,
        path: SamplerPath,
        captured: bool,
    ) -> Result<Box<[i32]>> {
        params.validate()?;
        if rows == 0
            || rows > self.rows
            || histories.len() != rows * self.history
            || params.counter.checked_add(rows as u64 - 1).is_none()
        {
            return Err(Error::InvalidQwenShape);
        }
        if params.penalty_last_n > 0 && self.history == 0 {
            return Err(Error::InvalidQwenShape);
        }
        self.admit(logits, rows * self.vocab * 4)?;
        let split = path == SamplerPath::Split
            && !captured
            && !params.greedy
            && params.temperature > 0.0
            && self.split_scratch(rows.max(16) * self.vocab.div_ceil(4096) * 64)?;
        let mut h = Vec::new();
        h.try_reserve_exact(self.rows * self.history.max(1) * 4)
            .map_err(|_| Error::HostAllocation)?;
        for id in histories {
            h.extend_from_slice(&id.to_le_bytes());
        }
        h.resize(self.rows * self.history.max(1) * 4, 0xff);
        self.upload(1, &h)?;
        let source = logits.handle.ok_or(Error::ContextPoisoned)?.qwen_address();
        let history = if self.history > 0 {
            Arg::Address(self.address(1)?)
        } else {
            Arg::NullAddress
        };
        let output = self.address(2)?;
        let nv = self.vocab as i32;
        let nt = rows as i32;
        let shared = if params.penalty_last_n > 0 {
            self.vocab.div_ceil(32) as u32 * 4
        } else {
            0
        };
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(2)
            .map_err(|_| Error::HostAllocation)?;
        if params.greedy || params.temperature <= 0.0 {
            commands.push(Launch::new(
                0,
                [rows as u32, 1],
                1024,
                shared,
                vec![
                    Arg::Address(source),
                    Arg::I32(nv),
                    history,
                    Arg::I32(self.history as i32),
                    Arg::Params(params),
                    Arg::I32(params.penalty_last_n),
                    Arg::I32(params.penalty_last_n),
                    Arg::Address(output),
                ],
            ));
        } else if path == SamplerPath::Old {
            commands.push(Launch::new(
                1,
                [rows as u32, 1],
                1024,
                shared,
                vec![
                    Arg::Address(source),
                    Arg::I32(nv),
                    Arg::I32(nt),
                    history,
                    Arg::I32(self.history as i32),
                    Arg::Params(params),
                    Arg::Address(output),
                ],
            ));
        } else if split {
            let k = (if params.top_k > 0 && params.top_k < 64 {
                params.top_k
            } else {
                64
            })
            .min(nv);
            let blocks = self.vocab.div_ceil(4096) as i32;
            commands.push(Launch::new(
                3,
                [blocks as u32, rows as u32],
                128,
                0,
                vec![
                    Arg::Address(source),
                    Arg::I32(nv),
                    history,
                    Arg::I32(self.history as i32),
                    Arg::Params(params),
                    Arg::I32(k),
                    Arg::I32(blocks),
                    Arg::Address(self.address(0)?),
                ],
            ));
            commands.push(Launch::new(
                4,
                [rows as u32, 1],
                32,
                0,
                vec![
                    Arg::Address(self.address(0)?),
                    Arg::I32(blocks),
                    Arg::I32(nv),
                    Arg::Params(params),
                    Arg::I32(k),
                    Arg::Address(output),
                ],
            ));
        } else {
            commands.push(Launch::new(
                2,
                [rows as u32, 1],
                1024,
                shared,
                vec![
                    Arg::Address(source),
                    Arg::I32(nv),
                    history,
                    Arg::I32(self.history as i32),
                    Arg::Params(params),
                    Arg::Address(output),
                ],
            ));
        }
        let result = self.run(&mut commands, true, false);
        if self.context.is_poisoned() {
            std::mem::forget(commands);
        }
        let (bytes, _) = result?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(rows)
            .map_err(|_| Error::HostAllocation)?;
        for b in bytes[..rows * 4].chunks_exact(4) {
            let id = i32::from_le_bytes(b.try_into().expect("word"));
            if id < 0 || id >= nv {
                self.failed = true;
                return Err(Error::InvalidDriverValue("Original sampler token"));
            }
            ids.push(id);
        }
        Ok(ids.into_boxed_slice())
    }
}
