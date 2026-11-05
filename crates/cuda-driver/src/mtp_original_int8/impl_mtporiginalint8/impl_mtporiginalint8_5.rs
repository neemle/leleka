//! Moved out of the parent module by STRA-338: impl MtpOriginalInt8 (5).

#[allow(unused_imports)]
use super::*;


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
        let q = self.external(w, query.query, 24576)?;
        self.restore(w, snapshot)?;
        self.copy_from_physical(10, &[0; STATUS_WORDS * 4])?;
        let mut steps = [0u8; 16];
        for (i, v) in [position, position + 1, (position + 1) / 4, position + 1]
            .into_iter()
            .enumerate()
        {
            steps[i * 4..i * 4 + 4].copy_from_slice(&(v as i32).to_le_bytes());
        }
        self.copy_from_physical(14, &steps)?;
        let mut admission = Vec::new();
        self.finite(&mut admission, q, 6144, 0)?;
        self.execute(w, admission)?;
        if self.flags()?[0] != 0 {
            return Err(Error::NonFiniteMmqOutput("mtp-query"));
        }
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(4)
            .map_err(|_| Error::HostAllocation)?;
        Self::push(
            &mut commands,
            1,
            2,
            [8, 1, 1],
            [256, 1, 1],
            vec![
                Arg::U64(self.address(14)?),
                Arg::I32(32768),
                Arg::U64(self.address(13)?),
                Arg::I64(32768),
            ],
        )?;
        let pa = self.address(12)?;
        let pm = self.sub(12, CHUNKS * 24 * 256 * 4, CHUNKS * 24 * 4)?;
        let pl = self.sub(12, CHUNKS * 24 * 257 * 4, CHUNKS * 24 * 4)?;
        Self::push(
            &mut commands,
            2,
            1,
            [CHUNKS as u32, 2, 1],
            [256, 1, 1],
            vec![
                Arg::U64(q),
                Arg::U64(self.address(0)?),
                Arg::U64(self.address(1)?),
                Arg::U64(self.address(2)?),
                Arg::U64(self.address(3)?),
                Arg::U64(self.address(4)?),
                Arg::U64(self.address(13)?),
                Arg::U64(self.address(14)?),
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
        )?;
        Self::push(
            &mut commands,
            2,
            2,
            [24, 1, 1],
            [256, 1, 1],
            vec![
                Arg::U64(pa),
                Arg::U64(pm),
                Arg::U64(pl),
                Arg::I32(CHUNKS as i32),
                Arg::U64(self.address(11)?),
                Arg::I64(SCRATCH_FLOATS as i64),
            ],
        )?;
        self.finite(&mut commands, self.address(11)?, 6144, 1)?;
        self.execute(w, commands)?;
        if self.flags()?[1] != 0 {
            return Err(Error::NonFiniteMmqOutput("mtp-int8-attention"));
        }
        Ok(CompletedMtpAttention {
            owner: self,
            _snapshot: snapshot,
            _query: query,
        })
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
        Rc::get_mut(&mut physical)
            .ok_or(Error::InvalidQwenShape)?
            .close_inner()
    }
}
