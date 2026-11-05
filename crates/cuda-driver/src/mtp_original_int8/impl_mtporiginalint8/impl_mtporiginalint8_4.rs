//! Moved out of the parent module by STRA-338: impl MtpOriginalInt8 (4).

#[allow(unused_imports)]
use super::*;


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
        self.validate_snapshot(prior)?;
        w.validate_context(self.context)?;
        rows_range(input.first, input.rows, self.max_t)?;
        if input.first > prior.0.end {
            return Err(Error::InvalidQwenShape);
        }
        let mixed = self.external(w, input.mixed, input.rows * 10240)?;
        let wk = self.external(w, weights[0], 512 * 80 * 34)?;
        let wv = self.external(w, weights[1], 512 * 80 * 34)?;
        let gamma = self.external(w, weights[2], 256 * 4)?;
        let spans = [
            (
                input.mixed.handle.ok_or(Error::ContextPoisoned)?,
                input.mixed.bytes,
            ),
            (
                weights[0].handle.ok_or(Error::ContextPoisoned)?,
                weights[0].bytes,
            ),
            (
                weights[1].handle.ok_or(Error::ContextPoisoned)?,
                weights[1].bytes,
            ),
            (
                weights[2].handle.ok_or(Error::ContextPoisoned)?,
                weights[2].bytes,
            ),
        ];
        for (i, (a, an)) in spans.iter().enumerate() {
            for (b, bn) in spans.iter().take(i) {
                let exact = a.qwen_address() == b.qwen_address() && an == bn;
                if !exact && a.overlaps(*an, *b, *bn) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let generation = self
            .generation
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        let end = input.first + input.rows;
        let n_pages = end.div_ceil(4);
        let first_page = input.first / 4;
        // All new host ownership is fallibly allocated before the first command.
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(n_pages)
            .map_err(|_| Error::HostAllocation)?;
        for page in prior.0.pages.iter().take(first_page) {
            pages.push(page.clone());
        }
        let mut changed = Vec::new();
        changed
            .try_reserve_exact(n_pages - first_page)
            .map_err(|_| Error::HostAllocation)?;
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
        let mut pos = zero_bytes(self.sizes[8])?;
        let mut steps = zero_bytes(self.sizes[9])?;
        for t in 0..input.rows {
            let p = input.first + t;
            for h in 0..24 {
                pos[(t * 24 + h) * 4..(t * 24 + h + 1) * 4]
                    .copy_from_slice(&(p as i32).to_le_bytes());
            }
            for (i, v) in [p, p + 1, (p + 1) / 4, p + 1].into_iter().enumerate() {
                steps[(t * 4 + i) * 4..(t * 4 + i + 1) * 4]
                    .copy_from_slice(&(v as i32).to_le_bytes());
            }
        }
        // The real mixed producer supplies the rewind position. Restoring the
        // longer prior's ring would keep future blocks after a shorter replay.
        // This private prefix is bounded by that genuine prior, never caller-minted.
        let replay_prior = if input.first == prior.0.end {
            prior.clone()
        } else {
            MtpInt8Snapshot(Rc::new(Snapshot {
                origin: prior.0.origin.clone(),
                pages: prior.0.pages.clone(),
                end: input.first,
                checked: std::cell::Cell::new(prior.0.checked.get()),
            }))
        };
        self.restore(w, &replay_prior)?;
        self.copy_from_physical(8, &pos)?;
        self.copy_from_physical(9, &steps)?;
        self.copy_from_physical(10, &[0; STATUS_WORDS * 4])?;
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(32 + input.rows * 5)
            .map_err(|_| Error::HostAllocation)?;
        self.finite(&mut commands, mixed, input.rows * 2560, 0)?;
        Self::push(
            &mut commands,
            0,
            0,
            [(input.rows * 2560).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            vec![
                Arg::U64(mixed),
                Arg::U64(self.address(5)?),
                Arg::I32((input.rows * 2560) as i32),
            ],
        )?;
        Self::push(
            &mut commands,
            0,
            12,
            [64, 1, 1],
            [256, 1, 1],
            vec![
                Arg::U64(self.address(5)?),
                Arg::I32((input.rows * 80) as i32),
                Arg::U64(self.sub(10, 4, 4)?),
            ],
        )?;
        for (weight, out, status) in [(wk, 6, 2), (wv, 7, 3)] {
            Self::push(
                &mut commands,
                0,
                input.rows,
                [512, 1, 1],
                [32, 4, 1],
                vec![
                    Arg::U64(weight),
                    Arg::U64(self.address(5)?),
                    Arg::U64(self.address(out)?),
                    Arg::I32(2560),
                    Arg::I32(512),
                ],
            )?;
            self.finite(&mut commands, self.address(out)?, input.rows * 512, status)?;
        }
        for t in 0..input.rows {
            let k = self.sub(6, t * 2048, 2048)?;
            Self::push(
                &mut commands,
                0,
                9,
                [2, 1, 1],
                [256, 1, 1],
                vec![
                    Arg::U64(k),
                    Arg::U64(gamma),
                    Arg::U64(k),
                    Arg::I32(256),
                    Arg::F32(1.0e-6),
                ],
            )?;
            self.finite(&mut commands, k, 512, 4 + 2 * t)?;
            Self::push(
                &mut commands,
                0,
                10,
                [1, 2, 1],
                [128, 1, 1],
                vec![
                    Arg::U64(k),
                    Arg::U64(k),
                    Arg::I32(2),
                    Arg::I32(256),
                    Arg::F32(crate::qsa_index_ffi::theta()),
                    Arg::U64(self.sub(8, t * 96, 8)?),
                ],
            )?;
            self.finite(&mut commands, k, 512, 5 + 2 * t)?;
        }
        // First failed upstream full scan/quant wins. No host/ring write before
        // successful numeric admission of all real K/V rows.
        self.execute(w, commands)?;
        let flags = self.flags()?;
        for (i, v) in flags.iter().enumerate().take(4 + 2 * input.rows) {
            if *v != 0 {
                return Err(if i == 1 {
                    Error::InvalidQ8Activation
                } else {
                    Error::NonFiniteMmqOutput("mtp-kv-only")
                });
            }
        }
        let mut append = Vec::new();
        append
            .try_reserve_exact(input.rows * 2)
            .map_err(|_| Error::HostAllocation)?;
        let host = self.host_addresses()?;
        for t in 0..input.rows {
            Self::push(
                &mut append,
                1,
                0,
                [2, 4, 2],
                [64, 1, 1],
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
            )?;
        }
        Self::push(
            &mut append,
            1,
            3,
            [64, 1, 1],
            [256, 1, 1],
            vec![
                Arg::U64(self.address(2)?),
                Arg::U64(self.address(3)?),
                Arg::I32((self.slots * 32) as i32),
                Arg::U64(self.sub(10, (4 + 2 * self.max_t) * 4, 4)?),
            ],
        )?;
        self.current = None; // source pages and resident ring mutate only after invalidation
        self.execute(w, append)?;
        if self.flags()?[4 + 2 * self.max_t] != 0 {
            return Err(Error::NonFiniteMmqOutput("mtp-int8-scale"));
        }
        for (p, runs) in changed.iter_mut().enumerate() {
            self.read_encoded_page(p + first_page, runs)?;
        }
        for runs in changed {
            pages.push(Rc::new(Page {
                runs: runs.map(Vec::into_boxed_slice),
            }));
        }
        let snapshot = MtpInt8Snapshot(Rc::new(Snapshot {
            origin: self.origin.clone(),
            pages: Pages::from_vec(pages),
            end,
            checked: std::cell::Cell::new(false),
        }));
        self.current = Some(snapshot.clone());
        self.generation = generation;
        Ok(CompletedMtpKvReplay {
            owner: self,
            snapshot,
            _mixed: input,
            _weights: weights,
            first: input.first,
            rows: input.rows,
        })
    }
}
