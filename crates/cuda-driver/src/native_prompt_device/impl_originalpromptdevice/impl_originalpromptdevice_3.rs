//! Moved out of the parent module by STRA-338: impl OriginalPromptDevice (3).

#[allow(unused_imports)]
use super::*;



impl<'ctx> OriginalPromptDevice<'ctx> {
    pub fn apply_ple<'arena, 'loan>(
        &mut self,
        mut residual: OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: PleClosedWeights<'_, '_>,
        history: &mut OriginalPleHistory<'ctx>,
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.profile_tag = "ple";
        let lease = &mut residual.lease;
        self.validate(lease, workspace)?;
        if history.failed || !std::ptr::eq(history.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        let hb = history.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if hb.len() != 368640 {
            return Err(Error::InvalidQwenShape);
        }
        let hist = hb.handle.ok_or(Error::ContextPoisoned)?;
        hist.validate_projection_extent(368640, 4)?;
        workspace.reject_alias(hist, 368640)?;
        let key = self.weight(lease, workspace, weights.key, 52428800, 2)?;
        let value = self.weight(lease, workspace, weights.value, 13107200, 2)?;
        let mut aux = [key; 4];
        for (i, w) in weights.aux.iter().enumerate() {
            aux[i] = self.weight(
                lease,
                workspace,
                w,
                if i == 3 { 81920 } else { 40960 },
                if i == 3 { 2 } else { 4 },
            )?;
        }
        let sb = lease.ple_subbatch_capacity()?;
        let total = lease.rows();
        for first in (0..total).step_by(sb) {
            let t = sb.min(total - first);
            let rh = Self::span(lease, S::R, 40960)?.checked_subspan(
                total * 40960,
                first * 40960,
                t * 40960,
            )?;
            let eh = Self::span(lease, S::PleEmbedding, 10240)?.checked_subspan(
                total * 10240,
                first * 10240,
                t * 10240,
            )?;
            let get = |role: P| -> Result<BufferHandle> {
                let (h, n) = lease.ple_span(role, t)?;
                workspace.reject_alias(h, n)?;
                if h.overlaps(n, hist, 368640) || h.overlaps(n, self.status()?, self.capacity * 40)
                {
                    return Err(Error::OutputAliasesInput);
                }
                for (w, wn) in [
                    (key, 52428800),
                    (value, 13107200),
                    (aux[0], 40960),
                    (aux[1], 40960),
                    (aux[2], 40960),
                    (aux[3], 81920),
                ] {
                    if h.overlaps(n, w, wn) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
                Ok(h)
            };
            let kh = get(P::Key)?;
            let qn = get(P::Qn)?;
            let gated = get(P::Gated)?;
            let val = get(P::Value)?;
            let gate = get(P::Gate)?;
            let packed = get(P::PackedEmbedding)?;
            let low = if self.mode == PleBf16Mode::HighAndLow {
                Some(get(P::PackedEmbeddingLow)?)
            } else {
                None
            };
            for (h, n) in [
                (rh, t * 40960),
                (eh, t * 10240),
                (self.status()?, self.capacity * 40),
            ] {
                if h.overlaps(n, hist, 368640) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for (w, n) in [
                (key, 52428800),
                (value, 13107200),
                (aux[0], 40960),
                (aux[1], 40960),
                (aux[2], 40960),
                (aux[3], 81920),
            ] {
                if w.overlaps(n, hist, 368640) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            let flags = self.status()?;
            let mut v = Vec::new();
            v.try_reserve_exact(28).map_err(|_| Error::HostAllocation)?;
            // Candidate history is source bytes, never a caller finite witness.
            scan_ple(&mut v, hist, flags, 92160, 1, 8);
            kernel(
                &mut v,
                0,
                0,
                (t * 2560).div_ceil(256),
                256,
                vec![
                    A::Address(eh),
                    A::Address(packed),
                    low.map_or(A::NullAddress, A::Address),
                    A::I64((t * 2560) as i64),
                ],
            );
            for (out, n, w, role) in [(kh, 10240, key, 0), (val, 2560, value, 1)] {
                v.push(C::Gemm {
                    input: packed,
                    weight: w,
                    output: out,
                    t: t as i32,
                    n,
                    k: 2560,
                    alpha: 1.,
                    beta: 0.,
                });
                if let Some(l) = low {
                    v.push(C::Gemm {
                        input: l,
                        weight: w,
                        output: out,
                        t: t as i32,
                        n,
                        k: 2560,
                        alpha: 1.,
                        beta: 1.,
                    })
                }
                scan_ple(&mut v, out, flags, n as usize, t, role);
            }
            // Literal native_ple_postops_batch reuses Key and Qn in place.
            kernel(
                &mut v,
                1,
                0,
                t * 4,
                1024,
                vec![A::Address(kh), A::Address(aux[0]), A::Address(kh)],
            );
            scan_ple(&mut v, kh, flags, 10240, t, 2);
            kernel(
                &mut v,
                1,
                0,
                t * 4,
                1024,
                vec![A::Address(rh), A::Address(aux[1]), A::Address(qn)],
            );
            scan_ple(&mut v, qn, flags, 10240, t, 3);
            kernel(
                &mut v,
                1,
                1,
                t * 4,
                512,
                vec![
                    A::Address(kh),
                    A::Address(qn),
                    A::Address(gate),
                    A::F32(1. / 2560.0f32.sqrt()),
                ],
            );
            scan_ple(&mut v, gate, flags, 4, t, 4);
            kernel(
                &mut v,
                1,
                2,
                t * 40,
                256,
                vec![
                    A::Address(val),
                    A::Address(gate),
                    A::Address(gated),
                    A::I32(t as i32),
                ],
            );
            scan_ple(&mut v, gated, flags, 10240, t, 5);
            kernel(
                &mut v,
                1,
                0,
                t * 4,
                1024,
                vec![A::Address(gated), A::Address(aux[2]), A::Address(qn)],
            );
            scan_ple(&mut v, qn, flags, 10240, t, 6);
            kernel(
                &mut v,
                1,
                3,
                t * 40,
                256,
                vec![
                    A::Address(hist),
                    A::Address(qn),
                    A::Address(aux[3]),
                    A::Address(rh),
                    A::Address(gated),
                    A::Address(flags),
                    A::I32(t as i32),
                ],
            );
            kernel(
                &mut v,
                1,
                4,
                40,
                256,
                vec![A::Address(hist), A::Address(qn), A::I32(t as i32)],
            );
            scan_ple(&mut v, hist, flags, 92160, 1, 8);
            scan_ple(&mut v, rh, flags, 10240, t, 9);
            if let Err(e) = self.run(
                lease,
                workspace,
                v,
                t,
                10,
                &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                &[
                    "PLE key",
                    "PLE value",
                    "PLE key norm",
                    "PLE query norm",
                    "PLE gate",
                    "PLE gated",
                    "PLE normalized",
                    "PLE conv",
                    "PLE history",
                    "PLE streams",
                ],
            ) {
                history.failed = true;
                return Err(e);
            }
        }
        Ok(residual)
    }
}
