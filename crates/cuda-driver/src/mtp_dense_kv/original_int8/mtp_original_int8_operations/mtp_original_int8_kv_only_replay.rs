//! KV-only replay of the original MTP int8 ring (record_forward(false) attention tail): quantize, K/V projections,
//! K norm, rope and the per-row int8 append, with finite guards, alias checks and the resulting snapshot.

use super::{
    Arg, Command, CompletedMtpKvReplay, DeviceBuffer, Error, LaunchDims, MtpInt8Snapshot, MtpOriginalInt8,
    MtpOriginalMixed, NativeBatchWorkspace, PAGE_BYTES, Page, Pages, Rc, Result, STATUS_WORDS, Snapshot, rows_range,
    zero_bytes,
};

impl<'ctx> MtpOriginalInt8<'ctx> {
    /// Exact attention tail of record_forward(false). Real input+GR has already
    /// produced this opaque mixed owner; no full MLP/head work is performed here.
    pub fn record_kv_only<'loan, 'buffers, 'weights>(
        &'loan mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        prior: &MtpInt8Snapshot,
        input: &'loan MtpOriginalMixed<'loan, 'buffers>,
        weights: [&'loan DeviceBuffer<'weights>; 3],
    ) -> Result<CompletedMtpKvReplay<'loan, 'ctx, 'buffers, 'weights>> {
        let addresses = self.kv_only_admit(w, prior, input, &weights)?;
        let generation = self.generation.checked_add(1).ok_or(Error::InvalidQwenShape)?;
        let end = input.first + input.rows;
        let n_pages = end.div_ceil(4);
        let first_page = input.first / 4;
        // All new host ownership is fallibly allocated before the first command.
        let (mut pages, changed) = Self::kv_only_pages(prior, first_page, n_pages)?;
        self.kv_only_stage(w, prior, input)?;
        self.kv_only_run(w, input.rows, addresses)?;
        self.kv_only_read_pages(&mut pages, changed, first_page)?;
        let snapshot = self.kv_only_snapshot(pages, end, generation);
        Ok(CompletedMtpKvReplay {
            owner: self,
            snapshot,
            _mixed: input,
            _weights: weights,
            first: input.first,
            rows: input.rows,
        })
    }

    /// Validates the prior snapshot, workspace and rows; returns the `[mixed, wk, wv, gamma]` device addresses.
    fn kv_only_admit(
        &self,
        w: &mut NativeBatchWorkspace<'ctx>,
        prior: &MtpInt8Snapshot,
        input: &MtpOriginalMixed<'_, '_>,
        weights: &[&DeviceBuffer<'_>; 3],
    ) -> Result<[u64; 4]> {
        self.validate_snapshot(prior)?;
        w.validate_context(self.context)?;
        rows_range(input.first, input.rows, self.max_t)?;
        if input.first > prior.0.end {
            return Err(Error::InvalidQwenShape);
        }
        let shape = self.context.serving().draft_shape();
        let projection = shape.kv_width() * (shape.n / 32 * 34);
        let mixed = self.external(w, input.mixed, input.rows * shape.n * 4)?;
        let wk = self.external(w, weights[0], projection)?;
        let wv = self.external(w, weights[1], projection)?;
        let gamma = self.external(w, weights[2], 256 * 4)?;
        Self::kv_only_reject_aliases(input, weights)?;
        Ok([mixed, wk, wv, gamma])
    }

    /// Rewinds the ring to the genuine prior and uploads the position, step and status words of the replay.
    fn kv_only_stage(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        prior: &MtpInt8Snapshot,
        input: &MtpOriginalMixed<'_, '_>,
    ) -> Result<()> {
        let (pos, steps) = self.kv_only_positions(input)?;
        let replay_prior = Self::kv_only_replay_prior(prior, input.first);
        self.restore(w, &replay_prior)?;
        self.copy_from_physical(8, &pos)?;
        self.copy_from_physical(9, &steps)?;
        self.copy_from_physical(10, &[0; STATUS_WORDS * 4])
    }

    /// Runs the numeric admission, then the append that mutates the ring.
    fn kv_only_run(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        rows: usize,
        [mixed, wk, wv, gamma]: [u64; 4],
    ) -> Result<()> {
        let commands = self.kv_only_commands(rows, (mixed, wk, wv, gamma))?;
        // First failed upstream full scan/quant wins. No host/ring write before
        // successful numeric admission of all real K/V rows.
        self.execute(w, commands)?;
        self.kv_only_check_flags(rows)?;
        let append = self.kv_only_append_commands(rows)?;
        self.current = None; // source pages and resident ring mutate only after invalidation
        self.execute(w, append)?;
        if self.flags()?[4 + 2 * self.max_t] != 0 {
            return Err(Error::NonFiniteMmqOutput("mtp-int8-scale"));
        }
        Ok(())
    }

    /// Reads the rewritten pages back from the ring and appends them to `pages`.
    fn kv_only_read_pages(
        &self,
        pages: &mut Vec<Rc<Page>>,
        mut changed: Vec<[Vec<u8>; 4]>,
        first_page: usize,
    ) -> Result<()> {
        for (p, runs) in changed.iter_mut().enumerate() {
            self.read_encoded_page(p + first_page, runs)?;
        }
        for runs in changed {
            pages.push(Rc::new(Page { runs: runs.map(Vec::into_boxed_slice) }));
        }
        Ok(())
    }

    fn kv_only_snapshot(&mut self, pages: Vec<Rc<Page>>, end: usize, generation: u64) -> MtpInt8Snapshot {
        let snapshot = MtpInt8Snapshot(Rc::new(Snapshot {
            origin: self.origin.clone(),
            pages: Pages::from_vec(pages),
            end,
            checked: std::cell::Cell::new(false),
        }));
        self.current = Some(snapshot.clone());
        self.generation = generation;
        snapshot
    }

    /// The mixed input and the three weights must not partially overlap one another.
    fn kv_only_reject_aliases(input: &MtpOriginalMixed<'_, '_>, weights: &[&DeviceBuffer<'_>; 3]) -> Result<()> {
        let spans = [
            (input.mixed.handle.ok_or(Error::ContextPoisoned)?, input.mixed.bytes),
            (weights[0].handle.ok_or(Error::ContextPoisoned)?, weights[0].bytes),
            (weights[1].handle.ok_or(Error::ContextPoisoned)?, weights[1].bytes),
            (weights[2].handle.ok_or(Error::ContextPoisoned)?, weights[2].bytes),
        ];
        for (i, (a, an)) in spans.iter().enumerate() {
            for (b, bn) in spans.iter().take(i) {
                let exact = a.qwen_address() == b.qwen_address() && an == bn;
                if !exact && a.overlaps(*an, *b, *bn) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }

    /// Unchanged prior pages, and zeroed-then-copied run buffers for the pages the replay rewrites.
    #[allow(clippy::type_complexity)]
    fn kv_only_pages(
        prior: &MtpInt8Snapshot,
        first_page: usize,
        n_pages: usize,
    ) -> Result<(Vec<Rc<Page>>, Vec<[Vec<u8>; 4]>)> {
        let mut pages = Vec::new();
        pages.try_reserve_exact(n_pages).map_err(|_| Error::HostAllocation)?;
        for page in prior.0.pages.iter().take(first_page) {
            pages.push(page.clone());
        }
        let mut changed = Vec::new();
        changed.try_reserve_exact(n_pages - first_page).map_err(|_| Error::HostAllocation)?;
        for p in first_page..n_pages {
            let mut runs: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                runs[i] = zero_bytes(n)?;
                if let Some(old) = prior.0.pages.get(p) {
                    runs[i].copy_from_slice(&old.runs[i]);
                }
            }
            changed.push(runs);
        }
        Ok((pages, changed))
    }

    /// Host images of the position and step records for the replayed rows.
    fn kv_only_positions(&self, input: &MtpOriginalMixed<'_, '_>) -> Result<(Vec<u8>, Vec<u8>)> {
        let mut pos = zero_bytes(self.sizes[8])?;
        let mut steps = zero_bytes(self.sizes[9])?;
        for t in 0..input.rows {
            let p = input.first + t;
            for h in 0..24 {
                pos[(t * 24 + h) * 4..(t * 24 + h + 1) * 4].copy_from_slice(&(p as i32).to_le_bytes());
            }
            for (i, v) in [p, p + 1, (p + 1) / 4, p + 1].into_iter().enumerate() {
                steps[(t * 4 + i) * 4..(t * 4 + i + 1) * 4].copy_from_slice(&(v as i32).to_le_bytes());
            }
        }
        Ok((pos, steps))
    }

    // The real mixed producer supplies the rewind position. Restoring the
    // longer prior's ring would keep future blocks after a shorter replay.
    // This private prefix is bounded by that genuine prior, never caller-minted.
    fn kv_only_replay_prior(prior: &MtpInt8Snapshot, first: usize) -> MtpInt8Snapshot {
        if first == prior.0.end {
            prior.clone()
        } else {
            MtpInt8Snapshot(Rc::new(Snapshot {
                origin: prior.0.origin.clone(),
                pages: prior.0.pages.clone(),
                end: first,
                checked: std::cell::Cell::new(prior.0.checked.get()),
            }))
        }
    }

    /// Quantize, K/V projections, K norm and rope with a finite guard after every stage.
    fn kv_only_commands(&self, rows: usize, (mixed, wk, wv, gamma): (u64, u64, u64, u64)) -> Result<Vec<Command>> {
        let mut commands = Vec::new();
        commands.try_reserve_exact(32 + rows * 5).map_err(|_| Error::HostAllocation)?;
        self.kv_only_quantize(&mut commands, rows, mixed)?;
        for (weight, out, status) in [(wk, 6, 2), (wv, 7, 3)] {
            self.kv_only_project(&mut commands, rows, (weight, out, status))?;
        }
        for t in 0..rows {
            self.kv_only_norm_rope(&mut commands, gamma, t)?;
        }
        Ok(commands)
    }

    fn kv_only_quantize(&self, commands: &mut Vec<Command>, rows: usize, mixed: u64) -> Result<()> {
        let n = self.context.serving().draft_shape().n;
        self.finite(commands, mixed, rows * n, 0)?;
        Self::push(
            commands,
            0,
            0,
            LaunchDims { grid: [(rows * n).div_ceil(256) as u32, 1, 1], block: [256, 1, 1] },
            vec![Arg::U64(mixed), Arg::U64(self.address(5)?), Arg::I32((rows * n) as i32)],
        )?;
        Self::push(
            commands,
            0,
            12,
            LaunchDims { grid: [64, 1, 1], block: [256, 1, 1] },
            vec![Arg::U64(self.address(5)?), Arg::I32((rows * n / 32) as i32), Arg::U64(self.sub(10, 4, 4)?)],
        )
    }

    fn kv_only_project(
        &self,
        commands: &mut Vec<Command>,
        rows: usize,
        (weight, out, status): (u64, usize, usize),
    ) -> Result<()> {
        let shape = self.context.serving().draft_shape();
        let kv_width = shape.kv_width();
        Self::push(
            commands,
            0,
            rows,
            LaunchDims { grid: [kv_width as u32, 1, 1], block: [32, 4, 1] },
            vec![
                Arg::U64(weight),
                Arg::U64(self.address(5)?),
                Arg::U64(self.address(out)?),
                Arg::I32(shape.n as i32),
                Arg::I32(kv_width as i32),
            ],
        )?;
        self.finite(commands, self.address(out)?, rows * kv_width, status)
    }

    fn kv_only_norm_rope(&self, commands: &mut Vec<Command>, gamma: u64, t: usize) -> Result<()> {
        let k = self.sub(6, t * 2048, 2048)?;
        Self::push(
            commands,
            0,
            9,
            LaunchDims { grid: [2, 1, 1], block: [256, 1, 1] },
            vec![Arg::U64(k), Arg::U64(gamma), Arg::U64(k), Arg::I32(256), Arg::F32(1.0e-6)],
        )?;
        self.finite(commands, k, 512, 4 + 2 * t)?;
        Self::push(
            commands,
            0,
            10,
            LaunchDims { grid: [1, 2, 1], block: [128, 1, 1] },
            vec![
                Arg::U64(k),
                Arg::U64(k),
                Arg::I32(2),
                Arg::I32(256),
                Arg::F32(crate::qsa_index_ffi::theta()),
                Arg::U64(self.sub(8, t * 96, 8)?),
            ],
        )?;
        self.finite(commands, k, 512, 5 + 2 * t)
    }

    fn kv_only_check_flags(&mut self, rows: usize) -> Result<()> {
        let flags = self.flags()?;
        for (i, v) in flags.iter().enumerate().take(4 + 2 * rows) {
            if *v != 0 {
                return Err(if i == 1 { Error::InvalidQ8Activation } else { Error::NonFiniteMmqOutput("mtp-kv-only") });
            }
        }
        Ok(())
    }

    /// One literal int8 append kernel per row and the closing scale publication.
    fn kv_only_append_commands(&self, rows: usize) -> Result<Vec<Command>> {
        let mut append = Vec::new();
        append.try_reserve_exact(rows * 2).map_err(|_| Error::HostAllocation)?;
        let host = self.host_addresses()?;
        for t in 0..rows {
            self.kv_only_append_row(&mut append, host, t)?;
        }
        Self::push(
            &mut append,
            1,
            3,
            LaunchDims { grid: [64, 1, 1], block: [256, 1, 1] },
            vec![
                Arg::U64(self.address(2)?),
                Arg::U64(self.address(3)?),
                Arg::I32((self.slots * 32) as i32),
                Arg::U64(self.sub(10, (4 + 2 * self.max_t) * 4, 4)?),
            ],
        )?;
        Ok(append)
    }

    fn kv_only_append_row(&self, append: &mut Vec<Command>, host: [u64; 4], t: usize) -> Result<()> {
        Self::push(
            append,
            1,
            0,
            LaunchDims { grid: [2, 4, 2], block: [64, 1, 1] },
            vec![
                Arg::U64(self.address(0)?),
                Arg::U64(self.address(1)?),
                Arg::U64(self.address(2)?),
                Arg::U64(self.address(3)?),
                Arg::U64(self.address(4)?),
                Arg::U64(self.sub(9, t * 16, 16)?),
                Arg::U64(self.sub(6, t * 2048, 2048)?),
                Arg::U64(self.sub(7, t * 2048, 2048)?),
                Arg::I32(2),
                Arg::I32(256),
                Arg::I32(4),
                Arg::U64(host[0]),
                Arg::U64(host[1]),
                Arg::U64(host[2]),
                Arg::U64(host[3]),
            ],
        )
    }
}
