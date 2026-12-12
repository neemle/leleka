//! The scratch layout accessors and the kernel command emitters (`kernel`, `finite`, `q8_guard`, `quant`, `project`,
//! `gr_args`) of `OriginalMtpScalarPrefill` (STRA-338).

use super::{
    Arg, Arguments, BufferHandle, DeviceBuffer, DraftShape, Error, ExternalOwners, LaunchShape,
    MTP_ORIGINAL_PINNED_HOST_BYTES, Module, MtpOriginalInt8, OriginalGpuStream, OriginalMtpScalarPrefill,
    OriginalPromptSpan, ProjectionBuffers, Rc, Result, SCALAR_FLAGS, ScalarCommand, checked,
};

impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    pub(in super::super) fn validate(&self) -> Result<()> {
        if self.is_failed()
            || self.modules.iter().any(Option::is_none)
            || self.stream.as_ref().is_none_or(OriginalGpuStream::is_failed)
        {
            return Err(Error::ContextPoisoned);
        }
        for (b, n) in [
            (&self.scratch, self.layout.bytes),
            (&self.records, self.prompt_cap * 29 * 4),
            (&self.status, (self.prompt_cap.div_ceil(self.max_t) + 1) * SCALAR_FLAGS * 4),
        ] {
            let b = b.as_ref().ok_or(Error::ContextPoisoned)?;
            checked(self.context, b, n)?;
        }
        Ok(())
    }
    pub(in super::super) fn poison(&mut self) {
        self.failed = true;
        self.context.poison();
        self.context.retain_driver();
    }
    pub(in super::super) fn module(&self, i: usize) -> Result<&Module> {
        self.modules.get(i).and_then(Option::as_ref).map(Rc::as_ref).ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn scratch(&self, i: usize, n: usize) -> Result<BufferHandle> {
        let b = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        if n == 0 || n > self.layout.sizes[i] {
            return Err(Error::InvalidSize);
        }
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.bytes, self.layout.offsets[i], n)
    }
    pub(in super::super) fn address(&self, i: usize, n: usize) -> Result<u64> {
        Ok(self.scratch(i, n)?.qwen_address())
    }
    pub(in super::super) fn current_kv(&self, ring: &MtpOriginalInt8<'ctx>) -> Result<(u64, u64)> {
        match &self.original_layout {
            Some(l) => {
                let b = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
                Ok((
                    l.span(b, 22, 0, self.max_t * 2048)?.qwen_address(),
                    l.span(b, 23, 0, self.max_t * 2048)?.qwen_address(),
                ))
            }
            None => Ok((ring.address(6)?, ring.address(7)?)),
        }
    }
    pub(in super::super) fn flag(&self, group: usize, stage: usize) -> Result<u64> {
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        if stage >= SCALAR_FLAGS {
            return Err(Error::InvalidSize);
        }
        Ok(b.handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(b.bytes, (group * SCALAR_FLAGS + stage) * 4, 4)?
            .qwen_address())
    }
    /// Appends the launch of kernel `index` of module `asset` with `args` to the command list.
    pub(in super::super) fn kernel(
        cmds: &mut Vec<ScalarCommand>,
        asset: usize,
        index: usize,
        shape: LaunchShape,
        args: Vec<Arg>,
    ) -> Result<()> {
        cmds.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        cmds.push(ScalarCommand::Kernel { asset, index, shape, args: Arguments::new(args)? });
        Ok(())
    }
    pub(in super::super) fn finite(&self, cmds: &mut Vec<ScalarCommand>, data: u64, n: usize, s: usize) -> Result<()> {
        Self::kernel(
            cmds,
            2,
            11,
            LaunchShape::new([n.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0),
            vec![Arg::U64(data), Arg::I32(n as i32), Arg::U64(self.flag(0, s)?)],
        )
    }
    pub(in super::super) fn q8_guard(
        &self,
        cmds: &mut Vec<ScalarCommand>,
        q: u64,
        rows: usize,
        s: usize,
    ) -> Result<()> {
        // One 32-value block per word of the guard.
        let blocks = self.shape.n / 32;
        Self::kernel(
            cmds,
            2,
            12,
            LaunchShape::new([(rows * blocks).div_ceil(256) as u32, 1, 1], [256, 1, 1], 0),
            vec![Arg::U64(q), Arg::I32((rows * blocks) as i32), Arg::U64(self.flag(0, s)?)],
        )
    }
    /// The Q8_1 quantization of `rows` activation rows of `width` values.
    pub(in super::super) fn quant(
        cmds: &mut Vec<ScalarCommand>,
        x: u64,
        q: u64,
        (rows, width): (usize, usize),
    ) -> Result<()> {
        Self::kernel(
            cmds,
            2,
            0,
            LaunchShape::new([(rows * width).div_ceil(256) as u32, 1, 1], [256, 1, 1], 0),
            vec![Arg::U64(x), Arg::U64(q), Arg::I32((rows * width) as i32)],
        )
    }
    /// A Q8_0 matrix-vector projection of `rows` quantized rows to `out` values each; the width of the activation
    /// is the hidden width and `out` is the hidden width or the width of the keys.
    pub(in super::super) fn project(
        cmds: &mut Vec<ScalarCommand>,
        buffers: ProjectionBuffers,
        shape: &DraftShape,
        (rows, out): (usize, usize),
    ) -> Result<()> {
        if !(1..=8).contains(&rows) || (out != shape.kv_width() && out != shape.n) {
            return Err(Error::InvalidProjectionShape);
        }
        let ProjectionBuffers { weight, quantised, output } = buffers;
        Self::kernel(
            cmds,
            2,
            rows,
            LaunchShape::new([out as u32, 1, 1], [32, 4, 1], 0),
            vec![
                Arg::U64(weight),
                Arg::U64(quantised),
                Arg::U64(output),
                Arg::I32(shape.n as i32),
                Arg::I32(out as i32),
            ],
        )
    }
    pub(in super::super) fn external(
        &self,
        owners: &ExternalOwners<'_, '_, '_, '_>,
        b: &DeviceBuffer<'_>,
        n: usize,
    ) -> Result<BufferHandle> {
        let ExternalOwners { rows, workspace: w, ring } = *owners;
        checked(self.context, b, n)?;
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        w.reject_alias(h, n)?;
        let (r, rn) = rows.common_span(OriginalPromptSpan::R)?;
        if h.overlaps(n, r, rn) {
            return Err(Error::OutputAliasesInput);
        }
        self.reject_owner_alias(ring, h, n)?;
        ring.reject_state_alias(b)?;
        Self::reject_pinned_alias(ring, h, n)?;
        Ok(h)
    }
    fn reject_pinned_alias(ring: &MtpOriginalInt8<'_>, h: BufferHandle, n: usize) -> Result<()> {
        if !ring.fully_resident()? {
            let mapped = ring.mapped()?;
            let host = mapped.address(0, MTP_ORIGINAL_PINNED_HOST_BYTES)?;
            if h.qwen_address() < host + MTP_ORIGINAL_PINNED_HOST_BYTES as u64 && host < h.qwen_address() + n as u64 {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    fn reject_owner_alias(&self, ring: &MtpOriginalInt8<'_>, h: BufferHandle, n: usize) -> Result<()> {
        for own in [&self.scratch, &self.records, &self.status].into_iter().flatten() {
            if h.overlaps(n, own.handle.ok_or(Error::ContextPoisoned)?, own.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for own in ring.buffers()?.iter().flatten() {
            if h.overlaps(n, own.handle.ok_or(Error::ContextPoisoned)?, own.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    // Exact FusedGrArgs/GrMulti by-value ABI (static assertions in source asset).
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn gr_args(&self, start: usize, t: usize, wh: &[BufferHandle; 11], xn: u64) -> Result<Arg> {
        let mut words = Box::new([0u64; 114]);
        let s = &self.shape;
        let (n4, hw4, lr4, hc4) = (4 * s.n, 4 * s.hc_width(), 4 * s.hc_lr, 4 * s.hc);
        for i in 0..t {
            let row = start + i;
            let a = &mut words[i * 14..i * 14 + 14];
            a[0] = self.address(1, self.max_t * hw4)? + (row * hw4) as u64;
            a[1] = a[0];
            a[2] = 0; // apply=false, exact null previous writers
            a[5] = wh[4].qwen_address();
            a[6] = wh[5].qwen_address();
            a[7] = wh[6].qwen_address();
            a[8] = wh[10].qwen_address();
            a[9] = u64::from(1e-6f32.to_bits());
            a[10] = self.address(8, self.max_t * lr4)? + (row * lr4) as u64;
            a[11] = self.address(9, self.max_t * hc4)? + (row * hc4) as u64;
            a[12] = self.address(10, self.max_t * hc4)? + (row * hc4) as u64;
            a[13] = self.address(11, self.max_t * n4)? + (row * n4) as u64;
        }
        words[112] = xn;
        words[113] = t as u64;
        Ok(Arg::GrMulti(words))
    }
}
