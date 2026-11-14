//! Coupled draft sampling of the Original sampler: installs the draft-head vocabulary subset, stages a round's
//! parameters and history, and runs penalties, widest split and coupled merge for one draft logits row.

use super::{Arg, DRAFTS, DeviceBuffer, Error, HIST, Launch, OriginalSampler, Result, SamplerParams, combine};

impl<'ctx> OriginalSampler<'ctx> {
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
        forward.try_reserve_exact(self.vocab).map_err(|_| Error::HostAllocation)?;
        forward.resize(self.vocab, -1i32);
        forward[..subset.len()].copy_from_slice(subset);
        let inverse =
            crate::original_mtp_coupled::subset_inverse(self.vocab, subset).map_err(|_| Error::InvalidQwenShape)?;
        for (slot, values) in [(7, forward), (8, inverse)] {
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(self.vocab * 4).map_err(|_| Error::HostAllocation)?;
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
        bytes.try_reserve_exact(HIST * 4).map_err(|_| Error::HostAllocation)?;
        for v in base {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.write_round_staging(params, &bytes)?;
        self.launch_stage()?;
        self.next_draft = Some(0);
        Ok(())
    }
    fn write_round_staging(&mut self, params: SamplerParams, bytes: &[u8]) -> Result<()> {
        let guard = self.context.enter()?;
        let mapped = self.mapped.as_mut().ok_or(Error::ContextPoisoned)?;
        let operation = (|| {
            mapped.write(0, &params.bytes())?;
            mapped.write(64, bytes)?;
            Ok(())
        })();
        let pop = guard.finish();
        if operation.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        combine(operation, pop)
    }
    fn launch_stage(&mut self) -> Result<()> {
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
        Ok(())
    }
    /// Actual single draft logits, genuine caller's cell, successive j in one round.
    /// Literal penalties -> widest split -> coupled merge writes the real ring.
    pub fn sample_coupled(&mut self, logits: &mut DeviceBuffer<'_>, cell: i32, j: usize) -> Result<(i32, f32)> {
        self.check_coupled_request(cell, j)?;
        let nv = self.subset.unwrap_or(self.vocab);
        self.admit(logits, nv * 4)?;
        if !self.split_scratch(nv.div_ceil(4096) * 64)? {
            return Err(Error::BudgetExceeded);
        }
        self.upload(6, &cell.to_le_bytes())?;
        let subset_args = self.coupled_subset_args()?;
        let l = logits.handle.ok_or(Error::ContextPoisoned)?.qwen_address();
        let (ids, p) = self.run_coupled(l, (nv, j), subset_args)?;
        self.accept_coupled(&ids, p, j)
    }
    /// Cell -1 is `draft_first` for a window at p = 0 (counter 0); see coupled_draft_counter.
    fn check_coupled_request(&self, cell: i32, j: usize) -> Result<()> {
        if cell < -1 || j >= DRAFTS || self.next_draft != Some(j) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    fn run_coupled(&mut self, l: u64, (nv, j): (usize, usize), subset_args: (Arg, Arg)) -> Result<(Vec<u8>, [u8; 4])> {
        let mut commands = self.coupled_launches(l, nv, j, subset_args)?;
        let result = self.run(&mut commands, true, true);
        if self.context.is_poisoned() {
            std::mem::forget(commands);
        }
        result
    }
    /// The subset id map and its inverse as launch arguments (null for the whole vocabulary).
    fn coupled_subset_args(&self) -> Result<(Arg, Arg)> {
        let sub = if self.subset.is_some() { Arg::Address(self.address(7)?) } else { Arg::NullAddress };
        let inverse = if self.subset.is_some() { Arg::Address(self.address(8)?) } else { Arg::NullAddress };
        Ok((sub, inverse))
    }
    /// Literal penalties -> widest split -> coupled merge.
    fn coupled_launches(&self, l: u64, nv: usize, j: usize, (sub, inverse): (Arg, Arg)) -> Result<[Launch; 3]> {
        let blocks = nv.div_ceil(4096) as i32;
        let kpart = nv.min(64) as i32;
        Ok([
            self.coupled_penalty_launch(l, nv, j, inverse)?,
            self.coupled_partial_launch(l, nv, (blocks, kpart))?,
            self.coupled_merge_launch(nv, j, (blocks, kpart), sub)?,
        ])
    }
    fn coupled_penalty_launch(&self, l: u64, nv: usize, j: usize, inverse: Arg) -> Result<Launch> {
        Ok(Launch::new(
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
        ))
    }
    fn coupled_partial_launch(&self, l: u64, nv: usize, (blocks, kpart): (i32, i32)) -> Result<Launch> {
        Ok(Launch::new(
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
        ))
    }
    fn coupled_merge_launch(&self, nv: usize, j: usize, (blocks, kpart): (i32, i32), sub: Arg) -> Result<Launch> {
        Ok(Launch::new(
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
        ))
    }
    /// The coupled pick of the round's `j`-th draft; an id or probability out of range fails the sampler.
    fn accept_coupled(&mut self, ids: &[u8], p: [u8; 4], j: usize) -> Result<(i32, f32)> {
        let id = i32::from_le_bytes(ids[..4].try_into().expect("word"));
        let probability = f32::from_le_bytes(p);
        if id < 0 || id as usize >= self.vocab || !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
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
}
