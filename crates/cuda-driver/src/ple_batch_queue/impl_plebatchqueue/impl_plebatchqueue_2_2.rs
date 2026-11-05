//! Moved out of the parent module by STRA-338: impl PleBatchQueue (2).

#[allow(unused_imports)]
use super::*;


impl<'ctx> PleBatchQueue<'ctx> {
    /// Literal original batch profile, explicit hi-only or hi+low; no automatic
    /// equivalence to the old F32 MMVF reduction is asserted. Actual binding,
    /// row/position/history provenance must be supplied by the runtime caller.
    pub fn compose<'loan>(
        &'loan mut self,
        workspace: &mut NativeBatchWorkspace<'_>,
        weights: PleClosedWeights<'_, '_>,
        embedding: &[f32],
        streams: &[f32],
        history: &[f32],
    ) -> Result<PleBatchCompletion<'loan, 'ctx>> {
        workspace.validate_context(self.context)?;
        let h = self.handles()?;
        for (handle, bytes) in h.into_iter().zip(self.sizes) {
            workspace.reject_alias(handle, bytes)?;
        }
        if !embedding.len().is_multiple_of(2560) {
            return Err(Error::InvalidQwenShape);
        }
        let rows = embedding.len() / 2560;
        if !(1..=self.capacity).contains(&rows) || streams.len() != rows * 10240 || history.len() != 92160 {
            return Err(Error::InvalidQwenShape);
        }
        if embedding
            .iter()
            .chain(streams)
            .chain(history)
            .any(|v| !v.is_finite())
        {
            return Err(Error::InvalidDriverValue("PLE batch source finite"));
        }
        let key = self.weight(weights.key, 52428800, 2)?;
        let value = self.weight(weights.value, 13107200, 2)?;
        let mut aux = [h[0]; 4];
        for (i, w) in weights.aux.iter().enumerate() {
            aux[i] = self.weight(
                w,
                if i == 3 { 81920 } else { 40960 },
                if i == 3 { 2 } else { 4 },
            )?;
        }
        for (weight, bytes) in [
            (key, 52428800),
            (value, 13107200),
            (aux[0], 40960),
            (aux[1], 40960),
            (aux[2], 40960),
            (aux[3], 81920),
        ] {
            workspace.reject_alias(weight, bytes)?;
        }
        let t = rows as i32;
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(24)
            .map_err(|_| Error::HostAllocation)?;
        let pack_low = if self.mode == PleBf16Mode::HighAndLow {
            A::Address(h[13])
        } else {
            A::NullAddress
        };
        push(
            &mut commands,
            0,
            (rows * 2560).div_ceil(256) as u32,
            256,
            vec![
                A::Address(h[0]),
                A::Address(h[12]),
                pack_low,
                A::I64(i64::from(t) * 2560),
            ],
        );
        for (out, n, w) in [(3, 10240, key), (4, 2560, value)] {
            commands.push(Command::Gemm {
                input: h[12],
                weight: w,
                output: h[out],
                rows: t,
                n,
                alpha: 1.0,
                beta: 0.0,
            });
            if self.mode == PleBf16Mode::HighAndLow {
                commands.push(Command::Gemm {
                    input: h[13],
                    weight: w,
                    output: h[out],
                    rows: t,
                    n,
                    alpha: 1.0,
                    beta: 1.0,
                });
            }
            scan(
                &mut commands,
                h[out],
                h[14],
                n,
                t,
                if out == 3 { 0 } else { 1 },
            );
        }
        push(
            &mut commands,
            1,
            (rows * 4) as u32,
            1024,
            vec![A::Address(h[3]), A::Address(aux[0]), A::Address(h[5])],
        );
        scan(&mut commands, h[5], h[14], 10240, t, 2);
        push(
            &mut commands,
            1,
            (rows * 4) as u32,
            1024,
            vec![A::Address(h[1]), A::Address(aux[1]), A::Address(h[6])],
        );
        scan(&mut commands, h[6], h[14], 10240, t, 3);
        push(
            &mut commands,
            2,
            (rows * 4) as u32,
            512,
            vec![
                A::Address(h[5]),
                A::Address(h[6]),
                A::Address(h[7]),
                A::F32(1.0 / 2560.0f32.sqrt()),
            ],
        );
        scan(&mut commands, h[7], h[14], 4, t, 4);
        push(
            &mut commands,
            3,
            (rows * 40) as u32,
            256,
            vec![
                A::Address(h[4]),
                A::Address(h[7]),
                A::Address(h[8]),
                A::I32(t),
            ],
        );
        scan(&mut commands, h[8], h[14], 10240, t, 5);
        push(
            &mut commands,
            1,
            (rows * 4) as u32,
            1024,
            vec![A::Address(h[8]), A::Address(aux[2]), A::Address(h[9])],
        );
        scan(&mut commands, h[9], h[14], 10240, t, 6);
        push(
            &mut commands,
            4,
            (rows * 40) as u32,
            256,
            vec![
                A::Address(h[2]),
                A::Address(h[9]),
                A::Address(aux[3]),
                A::Address(h[1]),
                A::Address(h[8]),
                A::Address(h[10]),
                A::I32(t),
            ],
        );
        scan(&mut commands, h[10], h[14], 10240, t, 7);
        push(
            &mut commands,
            6,
            (rows * 360) as u32,
            256,
            vec![
                A::Address(h[2]),
                A::Address(h[9]),
                A::Address(h[11]),
                A::I32(t),
            ],
        );
        scan(&mut commands, h[11], h[14], 92160, t, 8);
        push(
            &mut commands,
            5,
            40,
            256,
            vec![A::Address(h[2]), A::Address(h[9]), A::I32(t)],
        );
        scan(&mut commands, h[1], h[14], 10240, t, 9);
        let e = float_staging(embedding)?;
        let s = float_staging(streams)?;
        let p = float_staging(history)?;
        let zero = staging(rows * 40)?;
        let mut statuses = staging(rows * 40)?;
        let mut flags = Vec::new();
        flags
            .try_reserve_exact(rows * 10)
            .map_err(|_| Error::HostAllocation)?;
        flags.resize(rows * 10, 0);
        let context = self.context;
        let guard = context.enter()?;
        let mut operation = context.driver.api.copy_from(h[0], &e);
        if operation.is_ok() {
            operation = context.driver.api.copy_from(h[1], &s);
        }
        if operation.is_ok() {
            operation = context.driver.api.copy_from(h[2], &p);
        }
        if operation.is_ok() {
            operation = context.driver.api.copy_from(h[14], &zero);
        }
        // Synchronous pageable H2D may return after staging before device DMA.
        // The private NON_BLOCKING vendor stream has no implicit default-stream
        // dependency: prove completion of real source uploads before enqueuing.
        if operation.is_ok() {
            operation = context.driver.api.synchronize();
        }
        let blas = workspace.blas()?;
        let module = self.module.as_ref().ok_or(Error::ContextPoisoned)?;
        let pack = self.pack_module.as_ref().ok_or(Error::ContextPoisoned)?;
        for command in &mut commands {
            if operation.is_err() {
                break;
            }
            operation = command.launch(blas, pack, module);
        }
        let sync = blas.synchronize();
        if operation.is_ok() && sync.is_ok() {
            operation = context.driver.api.copy_to(h[14], &mut statuses);
        }
        let all = context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || all.is_err() || pop.is_err() {
            self.failed = true;
            workspace.mark_failed();
        }
        if sync.is_err() || all.is_err() || pop.is_err() {
            std::mem::forget((commands, e, s, p, zero, statuses, flags, weights));
            context.retain_driver();
            return combine(combine(combine(operation, sync), all), pop)
                .map(|()| unreachable!("uncertain PLE batch drain"));
        }
        combine(combine(combine(operation, sync), all), pop)?;
        for (flag, bytes) in flags.iter_mut().zip(statuses.as_chunks::<4>().0) {
            *flag = u32::from_le_bytes(*bytes);
            if *flag > 1 {
                self.failed = true;
                context.poisoned.set(true);
                return Err(Error::InvalidDriverValue("PLE batch finite status"));
            }
        }
        Ok(PleBatchCompletion {
            owner: self,
            rows,
            next: 0,
            flags: flags.into_boxed_slice(),
        })
    }
}
