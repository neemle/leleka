//! Moved out of the parent module by STRA-338: impl QsaPromptIndexWorkspace, fn launch_label.

#[allow(unused_imports)]
use super::*;

impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    pub(in super::super) fn replay_resident_prefix(
        &mut self,
        p0: usize,
        t: usize,
        raw: ffi::BufferHandle,
        gamma: ffi::BufferHandle,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<()> {
        if !(1..=8192).contains(&t) || p0.checked_add(t).is_none_or(|x| x > crate::serving_context::geometry().cells())
        {
            return Err(Error::InvalidQwenShape);
        }
        ws.validate_context(self.context)?;
        raw.validate_projection_extent(t * 512, 4)?;
        gamma.validate_projection_extent(512, 4)?;
        let status = self.handle(10, 64)?;
        let pooled = self.handle(0, self.sizes[0])?;
        let tail = self.handle(1, 1536)?;
        let dead = self.handle(2, 512)?;
        let bp = self.handle(3, 4)?;
        let mut steps = Vec::new();
        steps.try_reserve_exact(t * 16).map_err(|_| Error::HostAllocation)?;
        for row in 0..t {
            let p = p0 + row;
            for x in [p, p + 1, (p + 1) / 4, (p + 1).min(CAP)] {
                steps.extend((x as i32).to_le_bytes());
            }
        }
        let mut step = self.context.allocate(t * 16)?;
        step.copy_from(&steps)?;
        let sh = step.handle.ok_or(Error::ContextPoisoned)?;
        let mut commands = Vec::new();
        commands.try_reserve_exact(t * 4).map_err(|_| Error::HostAllocation)?;
        let theta = crate::qsa_index_ffi::theta();
        if !theta.is_finite() || theta <= 0.0 {
            return Err(Error::InvalidDriverValue("QSA theta"));
        }
        for row in 0..t {
            let p = p0 + row;
            let key = raw.checked_subspan(t * 512, row * 512, 512)?;
            let pos = sh.checked_subspan(t * 16, row * 16, 4)?;
            commands.push((
                Launch::DecodeAppend,
                Arguments::for_launch(
                    Launch::DecodeAppend,
                    vec![
                        A::Address(key),
                        A::Address(pos),
                        A::I32(0),
                        A::Address(gamma),
                        A::F32(1e-6),
                        A::Address(tail),
                        A::Address(dead),
                        A::Address(pooled),
                        A::Address(bp),
                        A::I32(crate::serving_context::geometry().cells() as i32),
                        A::F32(theta),
                    ],
                )?,
            ));
            for (h, n) in [(pooled, ((p + 1) / 4 + 1) * 128), (tail, 384), (dead, 128)] {
                commands.push((
                    Launch::Scan(n as u32),
                    Arguments::new(vec![A::Address(h), A::I64(n as i64), A::Address(status), A::U32(0)])?,
                ));
            }
        }
        let c = self.context;
        let g = c.enter().map_err(|e| {
            self.failed = true;
            ws.mark_failed();
            c.poison();
            c.retain_driver();
            e
        })?;
        let blas = ws.blas()?;
        let zero = [0u8; 64];
        let mut flags = [0u8; 64];
        let op = (|| -> Result<()> {
            c.driver.api.copy_from(status, &zero)?;
            c.driver.api.synchronize()?;
            for (shape, args) in &mut commands {
                self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(*shape, blas.stream(), args)?;
            }
            Ok(())
        })();
        let sync = blas.synchronize();
        let read = if sync.is_ok() { c.driver.api.copy_to(status, &mut flags) } else { Ok(()) };
        let pop = g.finish();
        if op.is_err() || sync.is_err() || read.is_err() || pop.is_err() {
            self.failed = true;
            ws.mark_failed();
            c.poison();
            c.retain_driver();
            if sync.is_err() || pop.is_err() {
                std::mem::forget((commands, step));
            }
            return combine(combine(combine(op, sync), read), pop);
        }
        if flags[4..].iter().any(|x| *x != 0)
            || u32::from_le_bytes(flags[..4].try_into().map_err(|_| Error::InvalidSize)?) > 1
        {
            self.failed = true;
            c.poison();
            c.retain_driver();
            return Err(Error::InvalidDriverValue("QSA replay finite flags"));
        }
        if flags[0] != 0 {
            return Err(Error::NonFiniteMmqOutput("QSA accepted index replay"));
        }
        Ok(())
    }
}

pub(super) fn launch_label(launch: &Launch) -> (usize, &'static str) {
    match launch {
        Launch::First => (1, "first"),
        Launch::Blocks(_) => (2, "blocks (pool)"),
        Launch::Tail => (3, "tail"),
        Launch::Rms(_) => (4, "rms"),
        Launch::Rope(_) => (5, "rope"),
        Launch::Split(_) => (6, "split"),
        Launch::Scan(_) => (7, "finite scan"),
        Launch::ScoreScan(_) => (8, "score scan"),
        Launch::Round(_) => (9, "round"),
        Launch::Tc { .. } => (10, "tc scores"),
        Launch::ScoreTail(_) => (11, "score tail"),
        Launch::Topk(_) => (12, "topk"),
        Launch::DecodeAppend => (13, "decode append"),
        Launch::DecodeScores => (14, "decode scores"),
        Launch::DecodeRms(_) => (15, "decode rms"),
        Launch::DecodeRope(_) => (16, "decode rope"),
    }
}
