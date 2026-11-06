//! Private real-arena continuation of the exact old prompt program.
use super::*;
impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_original_arena(
        &mut self,
        p0: u32,
        t: u32,
        pooled: &[f32],
        tail: &[f32],
        dead: &[f32],
        raw_h: ffi::BufferHandle,
        qfull_h: ffi::BufferHandle,
        iq_h: ffi::BufferHandle,
        gamma: [ffi::BufferHandle; 4],
        out: [ffi::BufferHandle; 5],
        ws: &mut NativeBatchWorkspace<'ctx>,
        decode: bool,
    ) -> Result<()> {
        let n = t as usize;
        let p = p0 as usize;
        let end = p + n;
        let nb = end / 4;
        if !pooled.is_empty() {
            self.upload(0, pooled)?;
        }
        // The current spare is genuine prior state even when this batch completes no block.
        let spare = encode(dead)?;
        let result = self.buffers[0].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(p / 4 * 128 * 4, &spare);
        if result.is_err() {
            self.failed = true;
        }
        result?;
        self.upload(1, tail)?;
        self.upload(2, dead)?;
        let mut steps = Vec::new();
        steps.try_reserve_exact(n * 16).map_err(|_| Error::HostAllocation)?;
        for row in 0..n {
            let pos = p + row;
            for x in [pos, pos + 1, (pos + 1) / 4, (pos + 1).min(CAP)] {
                steps.extend((x as i32).to_le_bytes());
            }
        }
        let zero = vec![0u8; 64];
        let mut flags = vec![0u8; 64];
        let status = self.handle(10, 64)?;
        let mut commands: Vec<(Launch, Arguments)> = Vec::new();
        commands.try_reserve_exact(32 + 4 * n.div_ceil(256)).map_err(|_| Error::HostAllocation)?;
        let mut push = |shape, args| -> Result<()> {
            commands.push((shape, Arguments::for_launch(shape, args)?));
            Ok(())
        };
        let theta = crate::qsa_index_ffi::theta();
        if !theta.is_finite() || theta <= 0.0 {
            return Err(Error::InvalidDriverValue("QSA theta"));
        }
        let mut decode_positions = Vec::new();
        let positions = if decode {
            decode_positions.try_reserve_exact(24 * 4).map_err(|_| Error::HostAllocation)?;
            for _ in 0..24 {
                decode_positions.extend((p0 as i32).to_le_bytes());
            }
            let b = self.buffers[4].as_ref().ok_or(Error::ContextPoisoned)?;
            let full = self.handle(4, self.sizes[4])?;
            let h = full.checked_subspan(b.len(), self.sizes[4] - 24 * 4, 24 * 4)?;
            h.validate_projection_extent(24 * 4, 4)?;
            if h.overlaps(24 * 4, self.handle(4, n * 128 * 4)?, n * 128 * 4) {
                return Err(Error::OutputAliasesInput);
            }
            Some(h)
        } else {
            None
        };
        let k_h = out[0];
        let pooled_h = self.handle(0, self.sizes[0])?;
        let tail_h = self.handle(1, self.sizes[1])?;
        let dead_h = self.handle(2, self.sizes[2])?;
        if let Some(positions) = positions {
            push(
                Launch::DecodeRms(2),
                vec![A::Address(k_h), A::Address(gamma[1]), A::Address(k_h), A::I32(256), A::F32(1e-6)],
            )?;
            push(
                Launch::DecodeRope(2),
                vec![A::Address(k_h), A::Address(k_h), A::I32(2), A::I32(256), A::F32(theta), A::Address(positions)],
            )?;
        } else {
            push(
                Launch::Rms(t * 2),
                vec![A::Address(k_h), A::Address(gamma[1]), A::I64(256), A::I64(256), A::F32(1e-6)],
            )?;
            push(
                Launch::Rope(t * 2),
                vec![A::Address(k_h), A::I64(2), A::I64(256), A::I64(512), A::I64(p0 as i64), A::F32(theta)],
            )?;
        }
        push(
            Launch::Scan((n * 512) as u32),
            vec![A::Address(k_h), A::I64((n * 512) as i64), A::Address(status), A::U32(0)],
        )?;
        push(Launch::Split((n * 6144) as u32), vec![A::Address(qfull_h), A::Address(out[2]), A::I64(t as i64)])?;
        if let Some(positions) = positions {
            push(
                Launch::DecodeRms(24),
                vec![A::Address(out[2]), A::Address(gamma[0]), A::Address(out[2]), A::I32(256), A::F32(1e-6)],
            )?;
            push(
                Launch::DecodeRope(24),
                vec![
                    A::Address(out[2]),
                    A::Address(out[2]),
                    A::I32(24),
                    A::I32(256),
                    A::F32(theta),
                    A::Address(positions),
                ],
            )?;
        } else {
            push(
                Launch::Rms(t * 24),
                vec![A::Address(out[2]), A::Address(gamma[0]), A::I64(256), A::I64(256), A::F32(1e-6)],
            )?;
            push(
                Launch::Rope(t * 24),
                vec![A::Address(out[2]), A::I64(24), A::I64(256), A::I64(6144), A::I64(p0 as i64), A::F32(theta)],
            )?;
        }
        push(
            Launch::Scan((n * 6144) as u32),
            vec![A::Address(out[2]), A::I64((n * 6144) as i64), A::Address(status), A::U32(1)],
        )?;
        if let Some(positions) = positions {
            push(
                Launch::DecodeRms(4),
                vec![A::Address(iq_h), A::Address(gamma[2]), A::Address(iq_h), A::I32(128), A::F32(1e-6)],
            )?;
            push(
                Launch::DecodeRope(4),
                vec![A::Address(iq_h), A::Address(iq_h), A::I32(4), A::I32(128), A::F32(theta), A::Address(positions)],
            )?;
        } else {
            push(
                Launch::Rms(t * 4),
                vec![A::Address(iq_h), A::Address(gamma[2]), A::I64(128), A::I64(128), A::F32(1e-6)],
            )?;
            push(
                Launch::Rope(t * 4),
                vec![A::Address(iq_h), A::I64(4), A::I64(128), A::I64(512), A::I64(p0 as i64), A::F32(theta)],
            )?;
        }
        push(
            Launch::Scan((n * 512) as u32),
            vec![A::Address(iq_h), A::I64((n * 512) as i64), A::Address(status), A::U32(2)],
        )?;
        if decode {
            push(
                Launch::DecodeAppend,
                vec![
                    A::Address(raw_h),
                    A::Address(out[4]),
                    A::I32(0),
                    A::Address(gamma[3]),
                    A::F32(1e-6),
                    A::Address(tail_h),
                    A::Address(dead_h),
                    A::Address(pooled_h),
                    A::Address(self.handle(3, 4)?),
                    A::I32(crate::serving_context::geometry().cells() as i32),
                    A::F32(theta),
                ],
            )?;
        } else {
            if p == 0 {
                push(
                    Launch::First,
                    vec![
                        A::Address(raw_h),
                        A::Address(gamma[3]),
                        A::F32(1e-6),
                        A::Address(dead_h),
                        A::Address(pooled_h),
                        A::F32(theta),
                    ],
                )?;
            }
            let first = if p <= 3 { 0 } else { (p - 3).div_ceil(4) };
            let hi = if end - 1 >= 3 { Some((end - 4) / 4) } else { None };
            if let Some(hi) = hi.filter(|hi| *hi >= first) {
                push(
                    Launch::Blocks((hi - first + 1) as u32),
                    vec![
                        A::Address(raw_h),
                        A::I64(t as i64),
                        A::I64(p0 as i64),
                        A::I32(0),
                        A::Address(gamma[3]),
                        A::F32(1e-6),
                        A::Address(tail_h),
                        A::Address(dead_h),
                        A::Address(pooled_h),
                        A::Address(self.handle(3, 4)?),
                        A::I64(first as i64),
                        A::I64(hi as i64),
                        A::F32(theta),
                    ],
                )?;
            }
            push(Launch::Tail, vec![A::Address(raw_h), A::I64(t as i64), A::I64(p0 as i64), A::Address(tail_h)])?;
        }
        for (h, count) in [(pooled_h, (nb + 1) * 128), (tail_h, 384), (dead_h, 128)] {
            push(Launch::Scan(count as u32), vec![A::Address(h), A::I64(count as i64), A::Address(status), A::U32(3)])?;
        }
        // Original prompt selection reuses one 256-row score tile. Every
        // offset is checked against the actual whole producer allocation.
        let tile_rows = if decode { 1 } else { n.min(256) };
        let scores = self.handle(9, tile_rows * max_blocks() * 4)?;
        for first_row in (0..n).step_by(256) {
            let count = (n - first_row).min(256);
            let ct = count as u32;
            let iq_tile = iq_h.checked_subspan(n * 512 * 4, first_row * 512 * 4, count * 512 * 4)?;
            let steps_tile = out[4].checked_subspan(n * 16, first_row * 16, count * 16)?;
            let ids_tile = out[3].checked_subspan(n * CAP * 4, first_row * CAP * 4, count * CAP * 4)?;
            let tile_reach = (p + first_row + count) / 4 + 1;
            if decode {
                push(
                    Launch::DecodeScores,
                    vec![
                        A::Address(pooled_h),
                        A::Address(dead_h),
                        A::Address(iq_tile),
                        A::Address(steps_tile),
                        A::I32(1),
                        A::I64(max_blocks() as i64),
                        A::Address(scores),
                    ],
                )?;
            } else {
                push(
                    Launch::Tc { t: ct, reach: tile_reach as u32 },
                    vec![
                        A::Address(pooled_h),
                        A::Address(iq_tile),
                        A::Address(steps_tile),
                        A::I64(count as i64),
                        A::I64(max_blocks() as i64),
                        A::I64(tile_reach as i64),
                        A::Address(scores),
                    ],
                )?;
                push(
                    Launch::ScoreTail(ct),
                    vec![
                        A::Address(dead_h),
                        A::Address(iq_tile),
                        A::Address(steps_tile),
                        A::I64(max_blocks() as i64),
                        A::Address(scores),
                    ],
                )?;
            }
            push(
                Launch::ScoreScan((count * max_blocks()) as u32),
                vec![
                    A::Address(scores),
                    A::Address(steps_tile),
                    A::I32(count as i32),
                    A::I64(max_blocks() as i64),
                    A::Address(status),
                    A::U32(4),
                ],
            )?;
            push(
                Launch::Topk(ct),
                vec![
                    A::Address(scores),
                    A::Address(steps_tile),
                    A::I64(max_blocks() as i64),
                    A::I64(CAP as i64),
                    A::Address(ids_tile),
                ],
            )?;
        }
        push(Launch::Round((n * 128) as u32), vec![A::Address(raw_h), A::I64((n * 128) as i64)])?;
        push(
            Launch::Scan((n * 128) as u32),
            vec![A::Address(raw_h), A::I64((n * 128) as i64), A::Address(status), A::U32(5)],
        )?;
        let context = self.context;
        let blas = ws.blas()?;
        let guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.failed = true;
                ws.mark_failed();
                context.poison();
                context.retain_driver();
                return Err(error);
            }
        };
        let operation = (|| {
            context.driver.api.copy_from(status, &zero)?;
            context.driver.api.copy_from(out[4], &steps)?;
            if let Some(positions) = positions {
                context.driver.api.copy_from(positions, &decode_positions)?;
            }
            // Pageable uploads/status have a real dependency before the nonblocking shared stream.
            context.driver.api.synchronize()?;
            let module = self.module.as_ref().ok_or(Error::ContextPoisoned)?;
            for (shape, args) in &mut commands {
                module.launch(*shape, blas.stream(), args)?;
            }
            Ok(())
        })();
        let sync = blas.synchronize();
        let read = if sync.is_ok() { context.driver.api.copy_to(status, &mut flags) } else { Ok(()) };
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || read.is_err() || pop.is_err() {
            self.failed = true;
            ws.mark_failed();
            context.poison();
            context.retain_driver();
            std::mem::forget((commands, steps, zero, flags, decode_positions));
            return combine(combine(combine(operation, sync), read), pop);
        }
        combine(combine(combine(operation, sync), read), pop)?;
        for flag in flags.as_chunks::<4>().0 {
            if u32::from_le_bytes(*flag) > 1 {
                self.failed = true;
                return Err(Error::InvalidDriverValue("QSA finite status"));
            }
        }
        if flags[24..].iter().any(|x| *x != 0) {
            self.failed = true;
            return Err(Error::InvalidDriverValue("QSA unused status"));
        }
        if flags[..24].iter().any(|x| *x != 0) {
            return Err(Error::NonFiniteMmqOutput("QSA prompt normalized/index/scores"));
        }
        let ids = self.read(out[3], n * CAP * 4)?;
        for row in 0..n {
            let width = (p + row + 1).min(CAP);
            let mut last = None;
            for i in 0..width {
                let at = (row * CAP + i) * 4;
                let id = i32::from_le_bytes(ids[at..at + 4].try_into().map_err(|_| Error::InvalidSize)?);
                if id < 0 || id as usize > p + row || last.is_some_and(|old| old >= id) {
                    return Err(Error::InvalidDriverValue("QSA selected IDs"));
                }
                last = Some(id);
            }
        }
        Ok(())
    }
    pub(super) fn final_state_original_arena(
        &mut self,
        p0: usize,
        t: usize,
        initial_tail: &[f32],
        raw_h: ffi::BufferHandle,
    ) -> Result<QsaPromptIndexState> {
        let end = p0 + t;
        let sizes = [(end / 4 + 1) * 128 * 4, 384 * 4, 128 * 4];
        let mut values: Vec<Box<[f32]>> = Vec::new();
        values.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
        for (i, size) in sizes.into_iter().enumerate() {
            let bytes = self.read(self.handle(i, size)?, size)?;
            let mut v = Vec::new();
            v.try_reserve_exact(size / 4).map_err(|_| Error::HostAllocation)?;
            v.extend(bytes.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)));
            if v.iter().any(|x| !x.is_finite()) {
                return Err(Error::NonFiniteMmqOutput("QSA final index"));
            }
            values.push(v.into_boxed_slice());
        }
        let bytes = self.read(raw_h, t * 128 * 4)?;
        let mut rounded = Vec::new();
        rounded.try_reserve_exact(t * 128).map_err(|_| Error::HostAllocation)?;
        rounded.extend(bytes.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)));
        if rounded.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("QSA rounded index rows"));
        }
        let mut old_tail = [0.0; 384];
        old_tail.copy_from_slice(initial_tail);
        Ok(QsaPromptIndexState {
            end: end as u32,
            p0: p0 as u32,
            t: t as u32,
            initial_tail: old_tail,
            rounded: rounded.into_boxed_slice(),
            pooled: values.remove(0),
            tail: values.remove(0),
            dead: values.remove(0),
        })
    }
}
