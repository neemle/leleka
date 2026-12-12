//! File expert source stages and blobs: the layout plan, an LRU of staged experts, and blob reads from arena,
//! exchange, stage or the file itself (blob, copy_blob, warm, prefetch), with read counters.

use super::{
    EXPERTS, Error, Instant, LAYERS, N, NONE, OriginalFileExpertSource, OriginalFileSourceBlob, Result, Stage, abi,
    size_of, vec_filled,
};

impl<'ctx> OriginalFileExpertSource<'ctx> {
    pub(in super::super) fn plan(
        &self,
        primary: &[(i32, i32, usize)],
        additional: &[(i32, i32)],
    ) -> Result<(Vec<usize>, usize)> {
        let omit = self.omit_table(primary, additional)?;
        let mut offsets = vec_filled(N, NONE)?;
        let mut bytes = 0usize;
        for l in 0..self.layers {
            if self.layer_bytes[l] == 0 {
                return Err(Error::InvalidSize);
            }
            for e in 0..self.experts {
                let i = l * EXPERTS + e;
                if omit[i] == 0 {
                    offsets[i] = bytes;
                    bytes = bytes.checked_add(self.layer_bytes[l]).ok_or(Error::InvalidSize)?;
                }
            }
        }
        Ok((offsets, bytes))
    }
    pub(in super::super) fn claim_stage(&mut self, k: usize) -> Result<(usize, bool)> {
        self.seq = self.seq.wrapping_add(1);
        let seq = self.seq;
        if let Some(&v) = self.stage_of.get(&k) {
            let s = &mut self.stage[v];
            s.epoch = self.epoch;
            s.used = seq;
            return Ok((v, false));
        }
        let victim = self.stage_victim(seq);
        self.stage_of.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        let v = if let Some(v) = victim {
            self.stage_of.remove(&self.stage[v].key);
            v
        } else {
            self.grow_stage()?
        };
        self.metadata_bytes()?;
        let s = &mut self.stage[v];
        s.key = k;
        s.epoch = self.epoch;
        s.used = seq;
        s.busy = true;
        self.stage_of.insert(k, v);
        Ok((v, true))
    }
    /// The least recently used idle stage that is stale by epoch or by use count.
    fn stage_victim(&self, seq: u64) -> Option<usize> {
        self.stage
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.busy && (s.epoch.wrapping_add(3) <= self.epoch || s.used.wrapping_add(256) <= seq))
            .min_by_key(|(_, s)| s.used)
            .map(|(i, _)| i)
    }
    /// Adds one zeroed stage of `maximum` bytes after the host charge admits it; returns its index.
    fn grow_stage(&mut self) -> Result<usize> {
        self.admit_extra(self.maximum + size_of::<Stage>())?;
        self.stage.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        let mut data = Vec::new();
        data.try_reserve_exact(self.maximum).map_err(|_| Error::HostAllocation)?;
        data.resize(self.maximum, 0);
        let v = self.stage.len();
        self.stage.push(Stage { data: data.into_boxed_slice(), key: NONE, epoch: 0, used: 0, busy: false });
        Ok(v)
    }
    pub(in super::super) fn fill_stage(&mut self, v: usize, k: usize) -> Result<()> {
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let t = Instant::now();
        let operation = (|| {
            let parts = self.parts(k / EXPERTS, k % EXPERTS)?;
            // Source slices and destination are disjoint fields; capture private records
            // before the mutable stage borrow to avoid re-borrowing the artifact owner.
            let owned = parts.map(|p| (p.as_ptr() as usize, p.len()));
            let stage = &mut self.stage[v];
            abi::copy_parts_to(owned, &mut stage.data)?;
            self.lease.validate_current().map_err(|_| Error::InvalidSize)
        })();
        let mut c = self.counts.get();
        c.file_us = c.file_us.wrapping_add(t.elapsed().as_micros() as u64);
        if operation.is_ok() {
            c.file_read_bytes = c.file_read_bytes.wrapping_add(self.layer_bytes[k / EXPERTS] as u64);
            c.file_blob_bytes = c.file_blob_bytes.wrapping_add(self.layer_bytes[k / EXPERTS] as u64);
        }
        self.counts.set(c);
        self.stage[v].busy = false;
        if operation.is_err() {
            self.stage_of.remove(&k);
            self.stage[v].key = NONE;
        }
        operation
    }
    pub fn prepare_blob(&mut self, l: usize, e: usize) -> Result<()> {
        self.live()?;
        let k = self.key(l, e)?;
        if self.has_resident(l, e) || self.overrides.get(k).copied().unwrap_or(NONE) != NONE {
            return Ok(());
        }
        let (v, fill) = self.claim_stage(k)?;
        if fill {
            self.fill_stage(v, k)?;
        } else if self.stage[v].busy {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
    pub fn blob(&self, l: usize, e: usize) -> Result<OriginalFileSourceBlob<'_, 'ctx>> {
        self.live()?;
        let k = self.key(l, e)?;
        let off = self.offsets.get(k).copied().unwrap_or(NONE);
        let n = self.layer_bytes[l];
        let (bytes, alias) = if off != NONE {
            self.arena_blob(off, n)?
        } else if let Some(q) = self.override_slot(k) {
            (self.exchange_part(q, n)?, None)
        } else {
            (self.staged_part(k, n)?, None)
        };
        self.count_blob_read(k, off);
        Ok(OriginalFileSourceBlob { source: self, layer: l, expert: e, bytes, alias })
    }
    /// The exchange slot that holds expert key `k`, if any.
    fn override_slot(&self, k: usize) -> Option<usize> {
        self.overrides.get(k).copied().filter(|q| *q != NONE)
    }
    fn arena_blob(&self, off: usize, n: usize) -> Result<(&[u8], Option<u64>)> {
        let a = self.arena.as_ref().ok_or(Error::InvalidSize)?;
        Ok((a.part(off, n)?, a.alias(off, n)?))
    }
    fn arena_part(&self, off: usize, n: usize) -> Result<&[u8]> {
        self.arena.as_ref().ok_or(Error::InvalidSize)?.part(off, n)
    }
    fn exchange_part(&self, q: usize, n: usize) -> Result<&[u8]> {
        self.exchange.as_ref().ok_or(Error::InvalidSize)?.part(q * self.maximum, n)
    }
    /// The staged bytes of key `k`; an idle or re-keyed stage is an error.
    fn staged_part(&self, k: usize, n: usize) -> Result<&[u8]> {
        let v = *self.stage_of.get(&k).ok_or(Error::InvalidSize)?;
        let s = &self.stage[v];
        if s.busy || s.key != k {
            return Err(Error::InvalidSize);
        }
        Ok(&s.data[..n])
    }
    fn count_blob_read(&self, k: usize, off: usize) {
        let mut c = self.counts.get();
        if off != NONE {
            c.ram_reads = c.ram_reads.wrapping_add(1);
        } else if self.ready && self.override_slot(k).is_none() {
            c.file_reads = c.file_reads.wrapping_add(1);
        }
        c.reads = c.reads.wrapping_add(1);
        self.counts.set(c);
    }
    pub fn copy_blob(&self, l: usize, e: usize, out: &mut [u8]) -> Result<()> {
        self.live()?;
        let k = self.key(l, e)?;
        let n = self.layer_bytes[l];
        if out.len() != n {
            return Err(Error::InvalidSize);
        }
        let off = self.offsets.get(k).copied().unwrap_or(NONE);
        if off != NONE {
            out.copy_from_slice(self.arena_part(off, n)?);
            return Ok(());
        }
        if let Some(q) = self.override_slot(k) {
            out.copy_from_slice(self.exchange_part(q, n)?);
            return Ok(());
        }
        self.copy_blob_from_file(l, e, out)
    }
    fn copy_blob_from_file(&self, l: usize, e: usize, out: &mut [u8]) -> Result<()> {
        let n = self.layer_bytes[l];
        let t = Instant::now();
        let result = abi::Copy::into_slice(self.parts(l, e)?, out)?.run();
        let mut c = self.counts.get();
        c.file_us = c.file_us.wrapping_add(t.elapsed().as_micros() as u64);
        if result.is_ok() {
            c.file_read_bytes = c.file_read_bytes.wrapping_add(n as u64);
        }
        self.counts.set(c);
        result?;
        self.lease.validate_current().map_err(|_| Error::InvalidSize)
    }
    pub fn warm(&mut self, l: usize, experts: &[i64]) -> Result<()> {
        self.live()?;
        if l >= self.layers {
            return Ok(());
        }
        for &e in experts {
            if e < 0 || e >= self.experts as i64 || self.has_resident(l, e as usize) {
                continue;
            }
            let k = l * EXPERTS + e as usize;
            self.warm_stamp[k] = (self.epoch.wrapping_add(1)) as u32;
            let mut c = self.counts.get();
            c.warmed = c.warmed.wrapping_add(1);
            self.counts.set(c);
            abi::warm(self.parts(l, e as usize)?);
        }
        Ok(())
    }
    pub fn prefetch(&mut self, l: usize, experts: &[i64]) -> Result<()> {
        let result = self.prefetch_impl(l, experts);
        if result.is_err() {
            for s in &mut self.stage {
                if s.busy {
                    self.stage_of.remove(&s.key);
                    s.key = NONE;
                    s.busy = false;
                }
            }
        }
        result
    }
}

impl OriginalFileExpertSource<'_> {
    /// Per expert: bit 0 = a primary (resident) member, bit 1 = an additional one; refuses duplicates.
    fn omit_table(&self, primary: &[(i32, i32, usize)], additional: &[(i32, i32)]) -> Result<Vec<u8>> {
        let mut omit = vec_filled(N, 0u8)?;
        for &(l, e, _) in primary {
            let i = self.key(l as usize, e as usize)?;
            if omit[i] & 1 != 0 {
                return Err(Error::InvalidSize);
            }
            omit[i] |= 1;
        }
        for &(l, e) in additional {
            if l < 0 || e < 0 {
                return Err(Error::InvalidSize);
            }
            let i = self.key(l as usize, e as usize)?;
            if omit[i] != 0 {
                return Err(Error::InvalidSize);
            }
            omit[i] |= 2;
        }
        Ok(omit)
    }
}
