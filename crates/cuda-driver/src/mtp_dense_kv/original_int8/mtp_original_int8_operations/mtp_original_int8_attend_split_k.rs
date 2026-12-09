//! Dense-window INT8 split-K attention of the original MTP ring: admits the query, enqueues the chunk reset,
//! split-K partials and merge launches with a finite check, and the close of the ring.

use super::{
    Arg, CHUNKS, Command, CompletedMtpAttention, Error, LaunchDims, MTP_ORIGINAL_WINDOW, MtpInt8Snapshot,
    MtpOriginalInt8, MtpOriginalQuery, NativeBatchWorkspace, Rc, Result, SCRATCH_FLOATS, STATUS_WORDS,
};

impl<'ctx> MtpOriginalInt8<'ctx> {
    /// Literal Original dense-window INT8 split-K attention. No selected index,
    /// clock resolver, prompt MMA or F16 intermediate pool stands in for the ring.
    pub fn attend<'loan, 'buffers>(
        &'loan mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        snapshot: &'loan MtpInt8Snapshot,
        position: usize,
        query: &'loan MtpOriginalQuery<'loan, 'buffers>,
    ) -> Result<CompletedMtpAttention<'loan, 'ctx, 'buffers>> {
        self.check_attend(w, snapshot, position)?;
        let q = self.external(w, query.query, self.context.serving().draft_shape().attention_width() * 4)?;
        self.restore(w, snapshot)?;
        self.admit_query(w, q, position)?;
        let commands = self.attend_commands(q)?;
        self.execute(w, commands)?;
        if self.flags()?[1] != 0 {
            return Err(Error::NonFiniteMmqOutput("mtp-int8-attention"));
        }
        Ok(CompletedMtpAttention { owner: self, _snapshot: snapshot, _query: query })
    }
    fn check_attend(&self, w: &NativeBatchWorkspace<'ctx>, snapshot: &MtpInt8Snapshot, position: usize) -> Result<()> {
        self.validate_snapshot(snapshot)?;
        w.validate_context(self.context)?;
        if position >= snapshot.0.end {
            return Err(Error::InvalidQwenShape);
        }
        // Snapshot may contain the whole verified suffix. Its ring's extra4*S+64
        // cells cover every legal earlier query in that same completed replay.
        let b1 = snapshot.0.end.div_ceil(4);
        let oldest = (position + 1).saturating_sub(MTP_ORIGINAL_WINDOW);
        if oldest / 4 < b1.saturating_sub(self.slots) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// Clear the status words, publish the step record and run the finite admission of the query.
    fn admit_query(&mut self, w: &mut NativeBatchWorkspace<'ctx>, q: u64, position: usize) -> Result<()> {
        self.copy_from_physical(10, &[0; STATUS_WORDS * 4])?;
        let mut steps = [0u8; 16];
        for (i, v) in [position, position + 1, (position + 1) / 4, position + 1].into_iter().enumerate() {
            steps[i * 4..i * 4 + 4].copy_from_slice(&(v as i32).to_le_bytes());
        }
        self.copy_from_physical(14, &steps)?;
        let mut admission = Vec::new();
        self.finite(&mut admission, q, self.context.serving().draft_shape().attention_width(), 0)?;
        self.execute(w, admission)?;
        if self.flags()?[0] != 0 {
            return Err(Error::NonFiniteMmqOutput("mtp-query"));
        }
        Ok(())
    }
    /// Device addresses of the pools `indexes`, in order.
    fn addresses<const N: usize>(&self, indexes: [usize; N]) -> Result<[u64; N]> {
        let mut out = [0; N];
        for (slot, i) in out.iter_mut().zip(indexes) {
            *slot = self.address(i)?;
        }
        Ok(out)
    }
    /// The three attention launches: the chunk reset, the split-K partials and the merge, then the finite check.
    fn attend_commands(&self, q: u64) -> Result<Vec<Command>> {
        let mut commands = Vec::new();
        commands.try_reserve_exact(4).map_err(|_| Error::HostAllocation)?;
        let [steps, positions] = self.addresses([14, 13])?;
        Self::push(
            &mut commands,
            1,
            2,
            LaunchDims { grid: [8, 1, 1], block: [256, 1, 1] },
            vec![Arg::U64(steps), Arg::I32(32768), Arg::U64(positions), Arg::I64(32768)],
        )?;
        let partials = self.partials()?;
        self.push_split_k(&mut commands, q, partials)?;
        self.push_merge(&mut commands, partials)?;
        self.finite(&mut commands, self.address(11)?, self.context.serving().draft_shape().attention_width(), 1)?;
        Ok(commands)
    }
    /// The accumulator, running-max and running-sum partial spans of the split-K scratch pool.
    fn partials(&self) -> Result<[u64; 3]> {
        Ok([
            self.address(12)?,
            self.sub(12, CHUNKS * 24 * 256 * 4, CHUNKS * 24 * 4)?,
            self.sub(12, CHUNKS * 24 * 257 * 4, CHUNKS * 24 * 4)?,
        ])
    }
    fn push_split_k(&self, commands: &mut Vec<Command>, q: u64, [pa, pm, pl]: [u64; 3]) -> Result<()> {
        let [a0, a1, a2, a3, a4, a13, a14] = self.addresses([0, 1, 2, 3, 4, 13, 14])?;
        Self::push(
            commands,
            2,
            1,
            LaunchDims { grid: [CHUNKS as u32, 2, 1], block: [256, 1, 1] },
            vec![
                Arg::U64(q),
                Arg::U64(a0),
                Arg::U64(a1),
                Arg::U64(a2),
                Arg::U64(a3),
                Arg::U64(a4),
                Arg::U64(a13),
                Arg::U64(a14),
                Arg::I32(2),
                Arg::I32(4),
                Arg::F32(1.0 / 16.0),
                Arg::U64(pa),
                Arg::U64(pm),
                Arg::U64(pl),
                Arg::I32(CHUNKS as i32),
                Arg::I32(32768),
                Arg::I64(SCRATCH_FLOATS as i64),
            ],
        )
    }
    fn push_merge(&self, commands: &mut Vec<Command>, [pa, pm, pl]: [u64; 3]) -> Result<()> {
        Self::push(
            commands,
            2,
            2,
            LaunchDims { grid: [self.context.serving().draft_shape().heads as u32, 1, 1], block: [256, 1, 1] },
            vec![
                Arg::U64(pa),
                Arg::U64(pm),
                Arg::U64(pl),
                Arg::I32(CHUNKS as i32),
                Arg::U64(self.address(11)?),
                Arg::I64(SCRATCH_FLOATS as i64),
            ],
        )
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.current = None;
        let Some(mut physical) = self.physical.take() else {
            return Ok(());
        };
        physical.active.set(false);
        // Explicit close requires graph retirement first. Dropping this logical
        // ring never frees allocations retained by a real graph resource token.
        if Rc::strong_count(&physical) != 1 {
            return Err(Error::InvalidQwenShape);
        }
        Rc::get_mut(&mut physical).ok_or(Error::InvalidQwenShape)?.close_inner()
    }
}
