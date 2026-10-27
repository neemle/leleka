//! Actual normalized K/V arena loans; original snapshot/quantize/readback unchanged.
use super::*;
impl<'ctx> QsaPromptKv<'ctx>{
    pub(crate) fn append_original_arena(&mut self,workspace:&mut NativeBatchWorkspace<'ctx>,stage:&mut QsaPromptStage<'ctx>,prior:&QsaKvSnapshot,inputs:&crate::qsa_prompt_index::OriginalQsaDeviceSelection<'_, '_, '_, 'ctx>)->Result<CompletedQsaKvAppend>{
        let t=inputs.rows();if inputs.first_position()!=prior.next_position(){return Err(Error::InvalidQwenShape)}
        self.validate_snapshot(prior)?;
        stage.validate(self.context)?;
        workspace.validate_context(self.context)?;
        if !(1..=8192).contains(&t)
            || prior
                .0
                .end
                .checked_add(t)
                .is_none_or(|n| n > crate::serving_context::geometry().cells())
        {
            return Err(Error::InvalidQwenShape);
        }
        let end = prior.0.end + t;
        let (kh,vh)=inputs.kv_spans(self.context)?;
        let (k,v)=(kh.qwen_address(),vh.qwen_address());
        self.reject_original_span(kh,t*512*4)?;
        self.reject_original_span(vh,t*512*4)?;
        stage.reject_original_span(kh,t*512*4)?;
        stage.reject_original_span(vh,t*512*4)?;
        workspace.reject_alias(kh,t*512*4)?;workspace.reject_alias(vh,t*512*4)?;
        // Reserve snapshot metadata and completed page storage BEFORE device writes.
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(end.div_ceil(4))
            .map_err(|_| Error::HostAllocation)?;
        pages.extend(prior.0.pages[..prior.0.end.div_ceil(4)].iter().cloned());
        let first = prior.0.end / 4;
        let mut completed = Vec::new();
        completed
            .try_reserve_exact(end.div_ceil(4)-first)
            .map_err(|_| Error::HostAllocation)?;
        for _ in first..end.div_ceil(4) {
            let mut a = Vec::new();
            a.try_reserve_exact(4).map_err(|_| Error::HostAllocation)?;
            for n in PAGE {
                let mut b = Vec::new();
                b.try_reserve_exact(n).map_err(|_| Error::HostAllocation)?;
                b.resize(n, 0);
                a.push(b);
            }
            completed.push(a);
        }
        stage.restore(self, prior)?;
        self.restore(workspace, prior)?;
        // Initialize new host-page tails; no uninitialized bytes enter canonical snapshots.
        for p in prior.0.end.div_ceil(4)..end.div_ceil(4) {
            for i in 0..4 {
                stage.pools.buffers[i]
                    .as_mut()
                    .ok_or(Error::ContextPoisoned)?
                    .copy_from_range(p * PAGE[i], &completed[p - first][i])?;
            }
        }
        let status = stage.status.as_mut().ok_or(Error::ContextPoisoned)?;
        status.copy_from(&[0; 4])?;
        let sa = checked(self.context, status, 4)?;
        let rp = self.pools.addresses()?;
        let sp = stage.pools.addresses()?;
        let hp = self.host_addresses()?;
        let guard = Arguments::new(vec![
            Arg::U64(k),
            Arg::U64(v),
            Arg::I32((t * 512) as i32),
            Arg::U64(sa),
        ])?;
        stage.run(
            workspace,
            0,
            [(t * 512).div_ceil(256) as u32, 1, 1],
            256,
            guard,
        )?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        let args = Arguments::new(vec![
            Arg::U64(k),
            Arg::U64(v),
            Arg::I64(prior.0.end as i64),
            Arg::U64(self.pools.table()?),
            Arg::I64(4),
            Arg::U64(rp[0]),
            Arg::U64(rp[1]),
            Arg::U64(rp[2]),
            Arg::U64(rp[3]),
            Arg::U64(sp[0]),
            Arg::U64(sp[1]),
            Arg::U64(sp[2]),
            Arg::U64(sp[3]),
            Arg::U64(hp[0]),
            Arg::U64(hp[1]),
            Arg::U64(hp[2]),
            Arg::U64(hp[3]),
        ])?;
        let scales = Arguments::new(vec![
            Arg::U64(sp[2]),
            Arg::U64(sp[3]),
            Arg::I32(prior.0.end as i32),
            Arg::I32(end as i32),
            Arg::U64(sa),
        ])?;
        stage.current = None;
        self.current = None;
        self.mapped_current = None;
        stage.run(workspace, 1, [t as u32, 2, 8], 64, args)?;
        stage.run(workspace, 2, [1, 1, 1], 256, scales)?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        for (p, bufs) in (first..end.div_ceil(4)).zip(completed.iter_mut()) {
            for (i, b) in bufs.iter_mut().enumerate() {
                let pool = stage.pools.buffers[i]
                    .as_ref()
                    .ok_or(Error::ContextPoisoned)?;
                read_range(pool, p * PAGE[i], b)?;
            }
        }
        for (p, bufs) in (first..end.div_ceil(4)).zip(completed) {
            let mut it = bufs.into_iter();
            let page = Rc::new(Page {
                bytes: [
                    it.next().ok_or(Error::InvalidSize)?.into_boxed_slice(),
                    it.next().ok_or(Error::InvalidSize)?.into_boxed_slice(),
                    it.next().ok_or(Error::InvalidSize)?.into_boxed_slice(),
                    it.next().ok_or(Error::InvalidSize)?.into_boxed_slice(),
                ],
            });
            if p < pages.len() {
                pages[p] = page;
            } else {
                pages.push(page);
            }
        }
        let result = QsaKvSnapshot(Rc::new(Snapshot {
            origin: self.origin.clone(),
            pages: Rc::new(pages.into_boxed_slice()),
            end,
        }));
        stage.current = Some(result.0.clone());
        self.current = Some(result.0.clone());
        self.mapped_current = Some(result.0.clone());
        Ok(CompletedQsaKvAppend {
            final_snapshot: result,
            first: prior.0.end,
            rows: t,
        })
    }

    pub(crate) fn reject_original_span(&self,h:crate::ffi::BufferHandle,n:usize)->Result<()>{
        for b in self.pools.buffers.iter().flatten().chain(self.pools.table.iter()){
            if h.overlaps(n,b.handle.ok_or(Error::ContextPoisoned)?,b.len()){return Err(Error::OutputAliasesInput)}
        }self.resolver.as_ref().ok_or(Error::ContextPoisoned)?.reject_original_span(h,n)
    }
}
impl QsaPromptStage<'_>{
    pub(crate) fn reject_original_span(&self,h:crate::ffi::BufferHandle,n:usize)->Result<()>{
        for b in self.pools.buffers.iter().flatten().chain(self.pools.table.iter()).chain(self.status.iter()){
            if h.overlaps(n,b.handle.ok_or(Error::ContextPoisoned)?,b.len()){return Err(Error::OutputAliasesInput)}
        }Ok(())
    }
}
