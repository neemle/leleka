//! Literal native decode attention over the real resident mapped journal.
//! No page restore, no host snapshot/image. Full scans and actual clock remain.
use super::*;
use crate::qsa_prompt_kv::{OriginalQsaMappedJournal,OriginalQsaMappedPrefix};
pub struct OriginalQsaResidentDecodeCompletion<'loan,'ctx>{owner:&'loan mut QsaNativeDecode<'ctx>,_kv:&'loan mut OriginalQsaMappedJournal<'ctx>,_snapshot:&'loan OriginalQsaMappedPrefix,t:usize}
impl<'ctx> QsaNativeDecode<'ctx>{
    pub fn attend_resident<'loan>(
        &'loan mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        kv: &'loan mut OriginalQsaMappedJournal<'ctx>,
        snapshot: &'loan OriginalQsaMappedPrefix,
        inputs: &QsaAttentionInputs<'_, '_>,
    ) -> Result<OriginalQsaResidentDecodeCompletion<'loan, 'ctx>> {
        let (q, ids, steps, t) = (inputs.q, inputs.ids, inputs.steps, inputs.t);
        self.validate()?;
        w.validate_context(self.context)?;
        kv.validate_context(self.context)?;
        kv.validate_prefix(snapshot)?;
        if !(1..=3).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let qh = checked(self.context, q, t * 6144 * 4)?;
        let ih = checked(self.context, ids, t * 2051 * 4)?;
        let sh = checked(self.context, steps, t * 4 * 4)?;
        for b in [q, ids, steps] {
            kv.reject_alias(b)?;
            w.reject_alias(b.handle.ok_or(Error::ContextPoisoned)?, b.bytes)?;
            for own in self
                .output
                .iter()
                .chain(self.status.iter())
                .chain(self.scratch.iter())
            {
                if own.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                    own.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        for a in [q, ids, steps] {
            for b in [q, ids, steps] {
                if !std::ptr::eq(a, b)
                    && a.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                        a.bytes,
                        b.handle.ok_or(Error::ContextPoisoned)?,
                        b.bytes,
                    )
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let end = snapshot.next_position();
        self.status
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .copy_from(&[0; 4])?;
        let status = checked(
            self.context,
            self.status.as_ref().ok_or(Error::ContextPoisoned)?,
            4,
        )?;
        let out = self
            .output
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .handle
            .ok_or(Error::ContextPoisoned)?
            .qwen_address();
        // Pre-admission scan and fence are mandatory before selected IDs can address pools.
        let guard = Arguments::new(vec![
            Arg::U64(qh),
            Arg::U64(ih),
            Arg::U64(sh),
            Arg::I32(t as i32),
            Arg::I32(2051),
            Arg::I32(end as i32),
            Arg::U64(status),
        ])?;
        self.run(w, 0, [64, 1, 1], 256, 0, guard)?;
        let flags = self.flags()?;
        if flags & 2 != 0 {
            return Err(Error::InvalidQwenShape);
        }
        if flags & 1 != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        let (pools, table, _) = kv.resolved_addresses(w, snapshot, ids, steps, t)?;
        let scratch = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        let handle = scratch.handle.ok_or(Error::ContextPoisoned)?;
        let pa = handle.qwen_address();
        let pm = handle
            .checked_subspan(scratch.bytes, 811008, 3168)?
            .qwen_address();
        let pl = handle
            .checked_subspan(scratch.bytes, 814176, 3168)?
            .qwen_address();
        // Each query owns817600B; internal checked offsets mirror original single scratch layout.
        let args = Arguments::new(vec![
            Arg::U64(qh),
            Arg::U64(pools[0]),
            Arg::U64(pools[1]),
            Arg::U64(pools[2]),
            Arg::U64(pools[3]),
            Arg::U64(table),
            Arg::U64(ih),
            Arg::U64(sh),
            Arg::I32(2),
            Arg::I32(4),
            Arg::F32(1.0 / 16.0),
            Arg::U64(pa),
            Arg::U64(pm),
            Arg::U64(pl),
            Arg::I32(33),
            Arg::I32(2051),
            Arg::I64(204400),
        ])?;
        self.run(w, 1, [33, 2, t as u32], 256, 0, args)?;
        let merge = Arguments::new(vec![
            Arg::U64(pa),
            Arg::U64(pm),
            Arg::U64(pl),
            Arg::I32(33),
            Arg::U64(out),
            Arg::I64(204400),
        ])?;
        self.run(w, 2, [24, t as u32, 1], 256, 0, merge)?;
        let scan = Arguments::new(vec![
            Arg::U64(out),
            Arg::I32((t * 6144) as i32),
            Arg::U64(status),
        ])?;
        self.run(w, 3, [64, 1, 1], 256, 0, scan)?;
        if self.flags()? != 0 {
            return Err(Error::NonFiniteMmqOutput("qsa-prompt-attention"));
        }
        Ok(OriginalQsaResidentDecodeCompletion {
            owner: self,
            _kv: kv,
            _snapshot: snapshot,
            t,
        })
    }
}
impl OriginalQsaResidentDecodeCompletion<'_, '_>{pub fn rows(&self)->usize{self.t}
    pub fn with_output<R>(
        &self,
        f: impl FnOnce(&DeviceBuffer<'_>, usize) -> Result<R>,
    ) -> Result<R> {
        self.owner.validate()?;
        f(
            self.owner.output.as_ref().ok_or(Error::ContextPoisoned)?,
            self.t,
        )
    }
    pub fn into_values(self) -> Result<Box<[f32]>> {
        self.owner.validate()?;
        let mut all = Vec::new();
        all.try_reserve_exact(self.t * 6144 * 4)
            .map_err(|_| Error::HostAllocation)?;
        all.resize(self.t * 6144 * 4, 0);
        crate::qsa_prompt_kv::read_range(
            self.owner.output.as_ref().ok_or(Error::ContextPoisoned)?,
            0,
            &mut all,
        )?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(self.t * 6144)
            .map_err(|_| Error::HostAllocation)?;
        for b in all[..self.t * 6144 * 4].chunks_exact(4) {
            values.push(f32::from_le_bytes(
                b.try_into().map_err(|_| Error::InvalidSize)?,
            ));
        }
        Ok(values.into_boxed_slice())
    }
}
