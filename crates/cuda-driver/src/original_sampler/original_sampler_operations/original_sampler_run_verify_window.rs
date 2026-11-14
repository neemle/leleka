//! Verify-window sampling of the Original sampler: uploads row histories, launches the greedy, fused or split-merge
//! kernels, reads the sampled ids back and settles the drain. Launch arguments are built here.

use super::{
    Arg, Error, Launch, OriginalSampler, Result, SampleRequest, SampleWindow, SamplerLaunchShape, SamplerParams,
    SamplerPath, combine,
};

impl<'ctx> OriginalSampler<'ctx> {
    pub(in super::super) fn run(
        &mut self,
        commands: &mut [Launch],
        read_ids: bool,
        prob: bool,
    ) -> Result<(Vec<u8>, [u8; 4])> {
        self.validate_context(self.context)?;
        let mut ids = zeroed(self.rows * 4, read_ids)?;
        let mut probability = zeroed(4, prob)?;
        let settled = self.issue_guarded(commands, (read_ids, prob), (&mut ids, &mut probability))?;
        self.settle(settled, (&mut ids, &mut probability))?;
        Ok((ids, if prob { probability.try_into().expect("four bytes") } else { [0; 4] }))
    }
    /// Launches, reads the requested outputs back and drains inside one entered context;
    /// returns the `(operation, sync, pop)` results.
    fn issue_guarded(
        &self,
        commands: &mut [Launch],
        (read_ids, prob): (bool, bool),
        (ids, probability): (&mut [u8], &mut [u8]),
    ) -> Result<(Result<()>, Result<()>, Result<()>)> {
        let guard = self.context.enter()?;
        let operation = self.launch_all(commands)?;
        let operation = self.read_outputs(operation, (read_ids, prob), (ids, probability))?;
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        Ok((operation, sync, pop))
    }
    fn launch_all(&self, commands: &mut [Launch]) -> Result<Result<()>> {
        let mut operation = Ok(());
        for command in commands {
            if operation.is_ok() {
                let shape = SamplerLaunchShape { grid: command.grid, block: command.block, shared: command.shared };
                operation =
                    self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(command.entry, shape, &mut command.args);
            }
        }
        Ok(operation)
    }
    fn read_outputs(
        &self,
        mut operation: Result<()>,
        (read_ids, prob): (bool, bool),
        (ids, probability): (&mut [u8], &mut [u8]),
    ) -> Result<Result<()>> {
        if operation.is_ok() && read_ids {
            operation = self.copy_buffer_out(2, ids)?;
        }
        if operation.is_ok() && prob {
            operation = self.copy_buffer_out(5, probability)?;
        }
        Ok(operation)
    }
    fn copy_buffer_out(&self, slot: usize, bytes: &mut [u8]) -> Result<Result<()>> {
        let handle = self.buffer(slot)?.handle.ok_or(Error::ContextPoisoned)?;
        Ok(self.context.driver.api.copy_to(handle, bytes))
    }
    /// A failed drain or pop retains the host buffers (the device may still write them) and reports the combined error.
    fn settle(
        &mut self,
        (operation, sync, pop): (Result<()>, Result<()>, Result<()>),
        (ids, probability): (&mut Vec<u8>, &mut Vec<u8>),
    ) -> Result<()> {
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((std::mem::take(ids), std::mem::take(probability)));
        }
        combine(combine(operation, sync), pop)
    }
    /// One actual verify window. Histories are actual row-specific IDs from the
    /// caller's consumed tail/window, not a capability or inferred accepted prefix.
    pub fn sample(&mut self, window: SampleWindow<'_, '_>, request: SampleRequest) -> Result<Box<[i32]>> {
        let SampleWindow { logits, rows, histories } = window;
        let SampleRequest { params, path, is_captured: captured } = request;
        params.validate()?;
        self.check_sample_request(rows, histories, &params)?;
        self.admit(logits, rows * self.vocab * 4)?;
        let split = self.wants_split(rows, &params, path, captured)?;
        self.upload_histories(histories)?;
        let mut commands = self.sample_commands(window, request, split)?;
        let result = self.run(&mut commands, true, false);
        if self.context.is_poisoned() {
            std::mem::forget(commands);
        }
        let (bytes, _) = result?;
        self.decode_ids(&bytes, rows)
    }
    fn check_sample_request(&self, rows: usize, histories: &[i32], params: &SamplerParams) -> Result<()> {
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
        Ok(())
    }
    fn wants_split(&mut self, rows: usize, params: &SamplerParams, path: SamplerPath, captured: bool) -> Result<bool> {
        Ok(path == SamplerPath::Split
            && !captured
            && !params.greedy
            && params.temperature > 0.0
            && self.split_scratch(rows.max(16) * self.vocab.div_ceil(4096) * 64)?)
    }
    /// The row histories, little endian and `-1` padded, into the history buffer.
    fn upload_histories(&mut self, histories: &[i32]) -> Result<()> {
        let mut h = Vec::new();
        h.try_reserve_exact(self.rows * self.history.max(1) * 4).map_err(|_| Error::HostAllocation)?;
        for id in histories {
            h.extend_from_slice(&id.to_le_bytes());
        }
        h.resize(self.rows * self.history.max(1) * 4, 0xff);
        self.upload(1, &h)
    }
    fn sample_commands(
        &self,
        window: SampleWindow<'_, '_>,
        request: SampleRequest,
        split: bool,
    ) -> Result<Vec<Launch>> {
        let SampleWindow { logits, rows, .. } = window;
        let SampleRequest { params, path, .. } = request;
        let source = logits.handle.ok_or(Error::ContextPoisoned)?.qwen_address();
        let history = if self.history > 0 { Arg::Address(self.address(1)?) } else { Arg::NullAddress };
        let output = self.address(2)?;
        let shared = if params.penalty_last_n > 0 { self.vocab.div_ceil(32) as u32 * 4 } else { 0 };
        let mut commands = Vec::new();
        commands.try_reserve_exact(2).map_err(|_| Error::HostAllocation)?;
        let a = SampleArgs { source, history, output, shared, rows, nv: self.vocab as i32, hist: self.history as i32 };
        self.push_commands(&mut commands, a, params, (path, split))?;
        Ok(commands)
    }
    fn push_commands(
        &self,
        commands: &mut Vec<Launch>,
        a: SampleArgs,
        params: SamplerParams,
        (path, split): (SamplerPath, bool),
    ) -> Result<()> {
        if params.greedy || params.temperature <= 0.0 {
            commands.push(a.greedy(params));
        } else if path == SamplerPath::Old {
            commands.push(a.old(params));
        } else if split {
            self.push_split(commands, a, params)?;
        } else {
            commands.push(a.fused(params));
        }
        Ok(())
    }
    fn push_split(&self, commands: &mut Vec<Launch>, a: SampleArgs, params: SamplerParams) -> Result<()> {
        let k = (if params.top_k > 0 && params.top_k < 64 { params.top_k } else { 64 }).min(a.nv);
        let blocks = self.vocab.div_ceil(4096) as i32;
        let (rows, nv, output) = (a.rows, a.nv, a.output);
        commands.push(a.split_partial(params, (k, blocks), self.address(0)?));
        commands.push(split_merge((rows, nv, output), params, (k, blocks), self.address(0)?));
        Ok(())
    }
    /// The sampled token ids of the rows; an id outside the vocabulary fails the sampler.
    fn decode_ids(&mut self, bytes: &[u8], rows: usize) -> Result<Box<[i32]>> {
        let nv = self.vocab as i32;
        let mut ids = Vec::new();
        ids.try_reserve_exact(rows).map_err(|_| Error::HostAllocation)?;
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

/// `n` zeroed bytes when `wanted`, else nothing.
fn zeroed(n: usize, wanted: bool) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    if wanted {
        v.try_reserve_exact(n).map_err(|_| Error::HostAllocation)?;
        v.resize(n, 0);
    }
    Ok(v)
}

/// The values every launch of one verify window shares.
struct SampleArgs {
    source: u64,
    history: Arg,
    output: u64,
    shared: u32,
    rows: usize,
    nv: i32,
    hist: i32,
}

fn split_merge(
    (rows, nv, output): (usize, i32, u64),
    params: SamplerParams,
    (k, blocks): (i32, i32),
    scratch: u64,
) -> Launch {
    Launch::new(
        4,
        [rows as u32, 1],
        32,
        0,
        vec![
            Arg::Address(scratch),
            Arg::I32(blocks),
            Arg::I32(nv),
            Arg::Params(params),
            Arg::I32(k),
            Arg::Address(output),
        ],
    )
}

impl SampleArgs {
    fn split_partial(self, params: SamplerParams, (k, blocks): (i32, i32), scratch: u64) -> Launch {
        Launch::new(
            3,
            [blocks as u32, self.rows as u32],
            128,
            0,
            vec![
                Arg::Address(self.source),
                Arg::I32(self.nv),
                self.history,
                Arg::I32(self.hist),
                Arg::Params(params),
                Arg::I32(k),
                Arg::I32(blocks),
                Arg::Address(scratch),
            ],
        )
    }
    fn greedy(self, params: SamplerParams) -> Launch {
        Launch::new(
            0,
            [self.rows as u32, 1],
            1024,
            self.shared,
            vec![
                Arg::Address(self.source),
                Arg::I32(self.nv),
                self.history,
                Arg::I32(self.hist),
                Arg::Params(params),
                Arg::I32(params.penalty_last_n),
                Arg::I32(params.penalty_last_n),
                Arg::Address(self.output),
            ],
        )
    }
    fn old(self, params: SamplerParams) -> Launch {
        Launch::new(
            1,
            [self.rows as u32, 1],
            1024,
            self.shared,
            vec![
                Arg::Address(self.source),
                Arg::I32(self.nv),
                Arg::I32(self.rows as i32),
                self.history,
                Arg::I32(self.hist),
                Arg::Params(params),
                Arg::Address(self.output),
            ],
        )
    }
    fn fused(self, params: SamplerParams) -> Launch {
        Launch::new(
            2,
            [self.rows as u32, 1],
            1024,
            self.shared,
            vec![
                Arg::Address(self.source),
                Arg::I32(self.nv),
                self.history,
                Arg::I32(self.hist),
                Arg::Params(params),
                Arg::Address(self.output),
            ],
        )
    }
}
