//! Moved out of the parent module by STRA-338: impl OriginalMoePromptDevice (2).

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalMoePromptDevice<'ctx> {
    /// Weights are the actual router, shared scalar gate, shared gate/up/down.
    /// Runtime authenticates their binding/role; driver admits their whole owners.
    pub fn prepare<'program, 'arena, 'loan>(
        &'program mut self,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 5],
        formats: [GdnNativeFormat; 3],
        low: bool,
    ) -> Result<OriginalMoePromptLayer<'program, 'arena, 'loan, 'ctx>> {
        if !read.context_matches(self.context) || read.rows() == 0 || read.rows() > self.capacity {
            return Err(Error::ContextMismatch);
        }
        let rows = read.lease();
        let t = rows.rows();
        workspace.validate_context(self.context)?;
        let high = common(rows, S::MixedHigh, 5120)?;
        let half = common(rows, S::MixedHalf, 5120)?;
        let low_image = if low {
            Some(common(rows, S::MixedLow, 5120)?)
        } else {
            None
        };
        let logits = phase(rows, "logits", 512 * 4)?;
        let ids = phase(rows, "ids", 10 * 4)?;
        let w = phase(rows, "w", 10 * 4)?;
        let gate = phase(rows, "sgate", 640 * 4)?;
        let up = phase(rows, "sup", 640 * 4)?;
        let h = phase(rows, "sh_h", 640 * 2)?;
        let shared = phase(rows, "shared", 2560 * 4)?;
        let sg = phase(rows, "sg", 4)?;
        let router = self.weight(rows, workspace, weights[0], 512 * 2560 * 2)?;
        let scalar = self.weight(rows, workspace, weights[1], 2560 * 2)?;
        let dims = [(640, 2560), (640, 2560), (2560, 640)];
        let mut native = Vec::new();
        native
            .try_reserve_exact(3)
            .map_err(|_| Error::HostAllocation)?;
        for (index, (n, k)) in dims.iter().copied().enumerate() {
            native.push(self.weight(
                rows,
                workspace,
                weights[index + 2],
                formats[index].matrix_bytes(n, k)?,
            )?);
        }
        let scratch = self.handle(&self.scratch, SCRATCH)?;
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(32)
            .map_err(|_| Error::HostAllocation)?;
        self.scan(&mut commands, half, t * 2560, true, 0)?;
        gemm(&mut commands, true, high, router, logits, t, 512, 2560, 0.0)?;
        if let Some(lo) = low_image {
            gemm(&mut commands, true, lo, router, logits, t, 512, 2560, 1.0)?;
        }
        self.scan(&mut commands, logits, t * 512, false, 1)?;
        // route_kernel<16>: one warp/token, eight token rows per256-thread CTA.
        commands.push(Command::Kernel {
            dequant: false,
            index: 4,
            grid: t.div_ceil(8) as u32,
            args: KernelArguments::new(vec![
                A::Address(logits),
                A::Address(ids),
                A::Address(w),
                A::I64(t as i64),
            ]),
        });
        self.scan(&mut commands, w, t * 10, false, 2)?;
        for index in 0..3 {
            let (n, k) = dims[index];
            let destination = [gate, up, shared][index];
            kernel(
                &mut commands,
                true,
                dequant_index(formats[index]),
                n * (k / 32),
                vec![
                    A::Address(native[index]),
                    A::I64(formats[index].matrix_bytes(1, k)? as i64),
                    A::I64(0),
                    A::I64(n as i64),
                    A::I64((k / 32) as i64),
                    A::Address(scratch),
                ],
            )?;
            gemm(
                &mut commands,
                false,
                if index == 2 { h } else { half },
                scratch,
                destination,
                t,
                n,
                k,
                0.0,
            )?;
            self.scan(&mut commands, destination, t * n, false, [3, 4, 6][index])?;
            if index == 1 {
                kernel(
                    &mut commands,
                    false,
                    5,
                    t * 640,
                    vec![
                        A::Address(gate),
                        A::Address(up),
                        A::Address(h),
                        A::I64(t as i64),
                    ],
                )?;
                self.scan(&mut commands, h, t * 640, true, 5)?;
            }
        }
        gemm(&mut commands, true, high, scalar, sg, t, 1, 2560, 0.0)?;
        if let Some(lo) = low_image {
            gemm(&mut commands, true, lo, scalar, sg, t, 1, 2560, 1.0)?;
        }
        self.scan(&mut commands, sg, t, false, 7)?;
        self.run(
            workspace,
            commands,
            &[
                "MixedH",
                "router",
                "route weights",
                "shared Gate",
                "shared Up",
                "shared SwiGLU",
                "shared Down",
                "shared scalar",
            ],
        )?;
        let mut raw = blank(t * 10 * 4)?;
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_to(ids, &mut raw);
        let wait = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if wait.is_err() || pop.is_err() {
            std::mem::forget(raw);
            self.failed = true;
            self.context.poison();
            return combine(combine(copy, wait), pop).map(|()| unreachable!());
        }
        combine(combine(copy, wait), pop)?;
        let mut counts = [0u32; 512];
        for row in raw.chunks_exact(40) {
            let mut seen = [0u64; 8];
            for word in row.as_chunks::<4>().0 {
                let id = i32::from_le_bytes(*word);
                if !(0..512).contains(&id) {
                    return Err(Error::InvalidDriverValue("Original routed ID"));
                }
                let id = id as usize;
                let bit = 1u64 << (id % 64);
                if seen[id / 64] & bit != 0 {
                    return Err(Error::InvalidDriverValue("Original duplicate routed ID"));
                }
                seen[id / 64] |= bit;
                counts[id] += 1;
            }
        }
        let mut offsets = [0usize; 513];
        for expert in 0..512 {
            offsets[expert + 1] = offsets[expert] + counts[expert] as usize;
        }
        let mut cursor = offsets;
        let mut source_rows = Vec::new();
        source_rows
            .try_reserve_exact(t * 10)
            .map_err(|_| Error::HostAllocation)?;
        source_rows.resize(t * 10, 0);
        let mut slot_map = Vec::new();
        slot_map
            .try_reserve_exact(t * 10)
            .map_err(|_| Error::HostAllocation)?;
        for (i, word) in raw.as_chunks::<4>().0.iter().enumerate() {
            let id = i32::from_le_bytes(*word) as usize;
            let p = cursor[id];
            cursor[id] += 1;
            slot_map.push(p as i32);
            source_rows[p] = (i / 10) as u32;
        }
        let mut order = Vec::new();
        let mut actual_counts = Vec::new();
        order
            .try_reserve_exact(512)
            .map_err(|_| Error::HostAllocation)?;
        actual_counts
            .try_reserve_exact(512)
            .map_err(|_| Error::HostAllocation)?;
        for (id, count) in counts.iter().copied().enumerate() {
            if count > 0 {
                order.push(id as u32);
                actual_counts.push(count);
            }
        }
        Ok(OriginalMoePromptLayer {
            program: self,
            read,
            order,
            counts: actual_counts,
            source_rows,
            slot_map,
            slot_uploaded: false,
            completed_experts: 0,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
