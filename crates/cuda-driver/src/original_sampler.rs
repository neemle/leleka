//! Original sampler host dispatch and model-owned resources. This producer samples
//! actual logits; it does not mint model/session/accepted-prefix authority.
use crate::original_sampler_ffi::{Arg, Command, KernelModule};
use crate::original_sampler_mapped::MappedAllocation;
use crate::{Context, DeviceBuffer, Error, Result, combine};
use std::ffi::CStr;
const HIST: usize = 4096;
const DRAFTS: usize = 8;
const RESERVE: usize = 128 * 1024 * 1024;
const ENTRIES: &[&CStr] = &[
    c"sampler_greedy_kernel",
    c"sampler_kernel",
    c"sampler_one_block_kernel",
    c"sampler_split_part_kernel",
    c"sampler_split_merge_kernel",
    c"coupled_stage_kernel",
    c"coupled_penalize_kernel",
    c"coupled_merge_kernel",
];
// Root supplies only a pinned NUL-terminated compiled Original asset after integration.
// No executable placeholder and no environment substitution.
const ASSET_PIN: Option<(usize, [u8; 32])> = Some((475756, [89, 26, 163, 221, 165, 47, 65, 240, 209, 149, 65, 108, 240, 147, 150, 37, 104, 210, 248, 61, 111, 118, 42, 150, 120, 190, 97, 148, 108, 236, 183, 91]));
fn asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("original_sampler.ptx"), "\0").as_bytes(), ASSET_PIN)
}
pub use crate::original_sampler_params::SamplerParams;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerPath {
    Split,
    OneBlock,
    Old,
}
struct Launch {
    entry: usize,
    grid: [u32; 2],
    block: u32,
    shared: u32,
    args: Command,
}
impl Launch {
    fn new(entry: usize, grid: [u32; 2], block: u32, shared: u32, args: Vec<Arg>) -> Self {
        Self {
            entry,
            grid,
            block,
            shared,
            args: Command::new(args),
        }
    }
}
pub struct OriginalSampler<'ctx> {
    context: &'ctx Context<'ctx>,
    module: Option<KernelModule>,
    mapped: Option<MappedAllocation>,
    // scratch/history/output/params/ring/prob/cell/sub_to_id/id_to_sub
    buffers: [Option<DeviceBuffer<'ctx>>; 9],
    rows: usize,
    vocab: usize,
    history: usize,
    subset: Option<usize>,
    next_draft: Option<usize>,
    failed: bool,
    scratch_entries: usize,
    scratch_failed: usize,
    retired: Vec<DeviceBuffer<'ctx>>,
}
impl Context<'_> {
    pub fn original_sampler(
        &self,
        rows: usize,
        vocab: usize,
        history: usize,
    ) -> Result<OriginalSampler<'_>> {
        OriginalSampler::new(self, rows, vocab, history)
    }
}
impl<'ctx> OriginalSampler<'ctx> {
    fn new(
        context: &'ctx Context<'ctx>,
        rows: usize,
        vocab: usize,
        history: usize,
    ) -> Result<Self> {
        if !(1..=64).contains(&rows) || !(1..=262144).contains(&vocab) || history > HIST {
            return Err(Error::InvalidQwenShape);
        }
        let ptx = asset().ok_or(Error::UnsupportedQwenOperation)?;
        let sizes = [
            0,
            rows * history.max(1) * 4,
            rows * 4,
            64,
            (HIST + DRAFTS) * 4,
            4,
            4,
            vocab * 4,
            vocab * 4,
        ];
        let charge = sizes
            .iter()
            .try_fold(0usize, |a, b| a.checked_add(*b))
            .ok_or(Error::InvalidSize)?;
        let required = charge.checked_add(RESERVE).ok_or(Error::InvalidSize)?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            module: None,
            mapped: None,
            buffers: std::array::from_fn(|_| None),
            rows,
            vocab,
            history,
            subset: None,
            next_draft: None,
            failed: false,
            scratch_entries: 0,
            scratch_failed: 0,
            retired: Vec::new(),
        };
        let operation = (|| {
            for (slot, bytes) in owner.buffers.iter_mut().zip(sizes) {
                if bytes > 0 {
                    *slot = Some(context.allocate(bytes)?);
                }
            }
            let guard = context.enter()?;
            let load: Result<()> = (|| {
                owner.module = Some(KernelModule::load(ptx, ENTRIES)?);
                owner.mapped = Some(MappedAllocation::new()?);
                Ok(())
            })();
            let pop = guard.finish();
            if load.is_err() || pop.is_err() {
                context.poisoned.set(true);
            }
            combine(load, pop)?;
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(primary) = operation {
            return combine(Err(primary), owner.close());
        }
        Ok(owner)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers
            .iter()
            .flatten()
            .chain(self.retired.iter())
            .map(DeviceBuffer::len)
            .sum()
    }
    pub fn host_bytes(&self) -> usize {
        self.mapped.as_ref().map_or(0, MappedAllocation::bytes)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.is_failed() || self.module.is_none() || self.mapped.is_none() {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    fn buffer(&self, i: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.buffers
            .get(i)
            .and_then(Option::as_ref)
            .ok_or(Error::ContextPoisoned)
    }
    fn address(&self, i: usize) -> Result<u64> {
        Ok(self
            .buffer(i)?
            .handle
            .ok_or(Error::ContextPoisoned)?
            .qwen_address())
    }
    fn admit(&self, buffer: &DeviceBuffer<'_>, bytes: usize) -> Result<()> {
        self.validate_context(self.context)?;
        if !std::ptr::eq(buffer.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != bytes {
            return Err(Error::ShapeMismatch {
                expected: bytes,
                actual: buffer.bytes,
            });
        }
        let h = buffer.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(bytes, 4)?;
        for b in self.buffers.iter().flatten().chain(self.retired.iter()) {
            let o = b.handle.ok_or(Error::ContextPoisoned)?;
            if h.overlaps(bytes, o, b.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    // Original per-stream scratch growth, doubling/retirement/failure memory.
    // This exclusive actor owner is the stream slot; previously handed addresses
    // remain owned until teardown, even though each public call already drains.
    fn split_scratch(&mut self, entries: usize) -> Result<bool> {
        const CAP: usize = 64 * 64 * 64;
        if entries == 0 || entries > CAP {
            return Err(Error::InvalidQwenShape);
        }
        if self.scratch_entries >= entries {
            return Ok(true);
        }
        if self.scratch_failed != 0 && entries >= self.scratch_failed {
            return Ok(false);
        }
        self.retired
            .try_reserve(1)
            .map_err(|_| Error::HostAllocation)?;
        let want = (self.scratch_entries * 2).min(CAP).max(entries);
        for n in [want, entries] {
            let bytes = n * 8;
            let required = bytes + RESERVE;
            if self
                .context
                .allocated_bytes()
                .checked_add(required)
                .is_none_or(|v| v > self.context.budget)
                || self.context.memory_info()?.0 < required
            {
                continue;
            }
            match self.context.allocate(bytes) {
                Ok(buffer) => {
                    if let Some(old) = self.buffers[0].replace(buffer) {
                        self.retired.push(old);
                    }
                    self.scratch_entries = n;
                    return Ok(true);
                }
                Err(Error::BudgetExceeded)
                | Err(Error::Driver {
                    operation: "cuMemAlloc_v2",
                    code: 2,
                }) => {}
                Err(error) => {
                    self.failed = true;
                    return Err(error);
                }
            }
        }
        self.scratch_failed = entries;
        Ok(false)
    }
    fn upload(&mut self, i: usize, bytes: &[u8]) -> Result<()> {
        let r = self.buffers[i]
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .copy_from(bytes);
        if r.is_err() {
            self.failed = true;
        }
        r
    }
    fn run(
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
    /// Install the actual draft-head vocabulary once. Empty means whole vocabulary.
    /// Literal `MtpDrafter::setup_coupled`: `sub_to_id` is the draft head's raw `dvocab_` array
    /// (every entry as stored); `id_to_sub` maps a token id to its FIRST subset index, ignoring
    /// entries outside `[0, n_vocab)` and later duplicates - neither is an error in the Original.
    pub fn set_subset(&mut self, subset: &[i32]) -> Result<()> {
        self.validate_context(self.context)?;
        if self.next_draft.is_some() || subset.len() > self.vocab {
            return Err(Error::InvalidQwenShape);
        }
        let mut forward = Vec::new();
        forward
            .try_reserve_exact(self.vocab)
            .map_err(|_| Error::HostAllocation)?;
        forward.resize(self.vocab, -1i32);
        forward[..subset.len()].copy_from_slice(subset);
        let inverse = crate::original_mtp_coupled::subset_inverse(self.vocab, subset)
            .map_err(|_| Error::InvalidQwenShape)?;
        for (slot, values) in [(7, forward), (8, inverse)] {
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(self.vocab * 4)
                .map_err(|_| Error::HostAllocation)?;
            for v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.upload(slot, &bytes)?;
        }
        self.subset = (!subset.is_empty()).then_some(subset.len());
        Ok(())
    }
    /// Actual mapped parameter/history staging, original coupled_stage kernel.
    /// `base` is the full 4096-slot authentic caller history, -1 padded in front.
    pub fn stage_coupled_round(&mut self, params: SamplerParams, base: &[i32; HIST]) -> Result<()> {
        self.validate_context(self.context)?;
        params.validate()?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(HIST * 4)
            .map_err(|_| Error::HostAllocation)?;
        for v in base {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let guard = self.context.enter()?;
        let mapped = self.mapped.as_mut().ok_or(Error::ContextPoisoned)?;
        let operation = (|| {
            mapped.write(0, &params.bytes())?;
            mapped.write(64, &bytes)?;
            Ok(())
        })();
        let pop = guard.finish();
        if operation.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        combine(operation, pop)?;
        let mapped = self.mapped.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut commands = [Launch::new(
            5,
            [1, 1],
            256,
            0,
            vec![
                Arg::Address(mapped.address(0, 64)?),
                Arg::Address(mapped.address(64, HIST * 4)?),
                Arg::Address(self.address(3)?),
                Arg::Address(self.address(4)?),
                Arg::I32(HIST as i32),
            ],
        )];
        let result = self.run(&mut commands, false, false);
        if self.context.is_poisoned() {
            std::mem::forget(commands);
        }
        result?;
        self.next_draft = Some(0);
        Ok(())
    }
    /// Actual single draft logits, genuine caller's cell, successive j in one round.
    /// Literal penalties -> widest split -> coupled merge writes the real ring.
    pub fn sample_coupled(
        &mut self,
        logits: &mut DeviceBuffer<'_>,
        cell: i32,
        j: usize,
    ) -> Result<(i32, f32)> {
        // cell -1 is `draft_first` for a window at p = 0 (counter 0); see coupled_draft_counter.
        if cell < -1 || j >= DRAFTS || self.next_draft != Some(j) {
            return Err(Error::InvalidQwenShape);
        }
        let nv = self.subset.unwrap_or(self.vocab);
        self.admit(logits, nv * 4)?;
        if !self.split_scratch(nv.div_ceil(4096) * 64)? {
            return Err(Error::BudgetExceeded);
        }
        self.upload(6, &cell.to_le_bytes())?;
        let blocks = nv.div_ceil(4096) as i32;
        let kpart = nv.min(64) as i32;
        let sub = if self.subset.is_some() {
            Arg::Address(self.address(7)?)
        } else {
            Arg::NullAddress
        };
        let inverse = if self.subset.is_some() {
            Arg::Address(self.address(8)?)
        } else {
            Arg::NullAddress
        };
        let l = logits.handle.ok_or(Error::ContextPoisoned)?.qwen_address();
        let mut commands = [
            Launch::new(
                6,
                [1, 1],
                1024,
                nv.div_ceil(32) as u32 * 4,
                vec![
                    Arg::Address(l),
                    Arg::I32(nv as i32),
                    inverse,
                    Arg::I32(self.vocab as i32),
                    Arg::Address(self.address(3)?),
                    Arg::Address(self.address(4)?),
                    Arg::I32(HIST as i32),
                    Arg::I32(j as i32),
                ],
            ),
            Launch::new(
                3,
                [blocks as u32, 1],
                128,
                0,
                vec![
                    Arg::Address(l),
                    Arg::I32(nv as i32),
                    Arg::NullAddress,
                    Arg::I32(0),
                    Arg::Params(SamplerParams::default()),
                    Arg::I32(kpart),
                    Arg::I32(blocks),
                    Arg::Address(self.address(0)?),
                ],
            ),
            Launch::new(
                7,
                [1, 1],
                32,
                0,
                vec![
                    Arg::Address(self.address(0)?),
                    Arg::I32(blocks),
                    Arg::I32(nv as i32),
                    Arg::I32(kpart),
                    Arg::Address(self.address(3)?),
                    Arg::Address(self.address(6)?),
                    sub,
                    Arg::Address(self.address(4)?),
                    Arg::I32(HIST as i32),
                    Arg::I32(j as i32),
                    Arg::Address(self.address(2)?),
                    Arg::Address(self.address(5)?),
                ],
            ),
        ];
        let result = self.run(&mut commands, true, true);
        if self.context.is_poisoned() {
            std::mem::forget(commands);
        }
        let (ids, p) = result?;
        let id = i32::from_le_bytes(ids[..4].try_into().expect("word"));
        let probability = f32::from_le_bytes(p);
        if id < 0
            || id as usize >= self.vocab
            || !probability.is_finite()
            || !(0.0..=1.0).contains(&probability)
        {
            self.failed = true;
            return Err(Error::InvalidDriverValue("Original coupled pick"));
        }
        self.next_draft = Some(j + 1);
        Ok((id, probability))
    }
    pub fn finish_coupled_round(&mut self) {
        self.next_draft = None;
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        if self.module.is_none()
            && self.mapped.is_none()
            && self.buffers.iter().all(Option::is_none)
            && self.retired.is_empty()
        {
            return Ok(());
        }
        self.failed = true;
        self.next_draft = None;
        let mut result = Ok(());
        for buffer in self.retired.drain(..) {
            let r = if self.context.is_poisoned() {
                std::mem::forget(buffer);
                Err(Error::ContextPoisoned)
            } else {
                buffer.release()
            };
            if r.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, r);
        }
        for slot in &mut self.buffers {
            if let Some(buffer) = slot.take() {
                let r = if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    Err(Error::ContextPoisoned)
                } else {
                    buffer.release()
                };
                if r.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, r);
            }
        }
        if self.context.is_poisoned() {
            if let Some(module) = self.module.take() {
                std::mem::forget(module);
            }
            if let Some(mapped) = self.mapped.take() {
                std::mem::forget(mapped);
            }
            return combine(result, Err(Error::ContextPoisoned));
        }
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                if let Some(m) = self.module.take() {
                    std::mem::forget(m);
                }
                if let Some(m) = self.mapped.take() {
                    std::mem::forget(m);
                }
                return combine(result, Err(e));
            }
        };
        let module = self.module.take().map_or(Ok(()), KernelModule::close);
        let mapped = self.mapped.take().map_or(Ok(()), |mut m| m.close());
        let pop = guard.finish();
        if module.is_err() || mapped.is_err() || pop.is_err() {
            self.context.poisoned.set(true);
        }
        combine(combine(combine(result, module), mapped), pop)
    }
}
impl Drop for OriginalSampler<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// Sealed-state of the compiled Original sampler asset (probe only; see `native_head::head_assets_sealed`).
pub(crate) fn sampler_asset_sealed() -> bool {
    asset().is_some()
}
