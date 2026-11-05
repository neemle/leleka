//! Moved out of the parent module by STRA-338: impl OriginalPromptDevice (5).

#[allow(unused_imports)]
use super::*;



impl<'ctx> OriginalPromptDevice<'ctx> {
    pub(in super::super) fn read_gr_impl<'arena, 'loan>(
        &mut self,
        mut residual: OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
        normed: bool,
    ) -> Result<OriginalDeviceGrRead<'arena, 'loan, 'ctx>> {
        self.profile_tag = if normed { "readn" } else { "read" };
        let lease = &mut residual.lease;
        self.validate(lease, workspace)?;
        if !epsilon.is_finite() || epsilon < 0. {
            return Err(Error::InvalidQwenShape);
        }
        let t = lease.rows();
        let mut h = [self.status()?; 15];
        for (i, r, n) in [
            (0, S::R, 40960),
            (1, S::GrRS, 16),
            (2, S::XHigh, 20480),
            (4, S::Lo, 1280),
            (5, S::LoHigh, 640),
            (7, S::Gated, 40960),
            (8, S::Mixed, 10240),
            (9, S::MixedHigh, 5120),
            (11, S::MixedHalf, 5120),
            (12, S::Inject, 16),
            (13, S::Block, 10240),
        ] {
            h[i] = Self::span(lease, r, n)?;
        }
        if self.profile == GrNativeProfile::HighAndLow {
            for (i, r, n) in [
                (3, S::XLow, 20480),
                (6, S::LoLow, 640),
                (10, S::MixedLow, 5120),
            ] {
                h[i] = Self::span(lease, r, n)?;
            }
        }
        let mut w = [h[0]; 4];
        for (i, n) in [40960, 6553600, 6553600, 81920].into_iter().enumerate() {
            w[i] = self.weight(lease, workspace, weights[i], n, if i == 0 { 4 } else { 2 })?;
        }
        let low = |i| {
            if self.profile == GrNativeProfile::HighAndLow {
                A::Address(h[i])
            } else {
                A::NullAddress
            }
        };
        let flags = self.status()?;
        let mut v = Vec::new();
        v.try_reserve_exact(20).map_err(|_| Error::HostAllocation)?;
        let fused = fused_scans();
        if fused {
            // the norm guard rides on the norm kernel; a normed read follows `inject_gr_fused`, which already guarded
            // this very norm (same R, rs and gamma), so nothing is left to scan
            if !normed {
                kernel(
                    &mut v,
                    3,
                    3,
                    t * 4,
                    256,
                    vec![
                        A::Address(h[0]),
                        A::Address(w[0]),
                        A::F32(epsilon),
                        A::Address(h[1]),
                        A::Address(h[2]),
                        low(3),
                        A::Address(flags),
                    ],
                );
            }
        } else {
            if !normed {
                kernel(
                    &mut v,
                    2,
                    0,
                    t * 4,
                    256,
                    vec![
                        A::Address(h[0]),
                        A::Address(w[0]),
                        A::F32(epsilon),
                        A::Address(h[1]),
                        A::Address(h[2]),
                        low(3),
                    ],
                );
            }
            kernel(
                &mut v,
                2,
                5,
                (t * 10240).div_ceil(256),
                256,
                vec![
                    A::Address(h[0]),
                    A::Address(h[1]),
                    A::Address(w[0]),
                    A::Address(flags),
                    A::I64(t as i64),
                ],
            );
        }
        let gemm = |v: &mut Vec<C>, input, lo, weight, out, n, k| {
            v.push(C::Gemm {
                input: h[input],
                weight,
                output: h[out],
                t: t as i32,
                n,
                k,
                alpha: 1.,
                beta: 0.,
            });
            if self.profile == GrNativeProfile::HighAndLow {
                v.push(C::Gemm {
                    input: h[lo],
                    weight,
                    output: h[out],
                    t: t as i32,
                    n,
                    k,
                    alpha: 1.,
                    beta: 1.,
                })
            }
        };
        gemm(&mut v, 2, 3, w[1], 4, 320, 10240);
        scan_gr(&mut v, h[4], flags, 320, t, 1);
        kernel(
            &mut v,
            2,
            1,
            (t * 320).div_ceil(256),
            256,
            vec![
                A::Address(h[4]),
                A::Address(h[5]),
                low(6),
                A::I64((t * 320) as i64),
            ],
        );
        kernel(
            &mut v,
            2,
            6,
            (t * 320).div_ceil(256),
            256,
            vec![A::Address(h[4]), A::Address(flags), A::I64(t as i64)],
        );
        gemm(&mut v, 5, 6, w[2], 7, 10240, 320);
        if !fused {
            scan_gr(&mut v, h[7], flags, 10240, t, 3);
        }
        // Original injection GEMM precedes mixed production.
        gemm(&mut v, 2, 3, w[3], 12, 4, 10240);
        scan_gr(&mut v, h[12], flags, 4, t, 6);
        if fused {
            // mix + the guards of the gated tensor (3), the products (4) and the mixed row (5)
            kernel(
                &mut v,
                3,
                4,
                (t * 2560).div_ceil(256),
                256,
                vec![
                    A::Address(h[0]),
                    A::Address(h[1]),
                    A::Address(w[0]),
                    A::Address(h[7]),
                    A::Address(h[8]),
                    A::Address(h[9]),
                    A::I64(t as i64),
                    A::Address(h[11]),
                    low(10),
                    A::Address(flags),
                ],
            );
        } else {
            kernel(
                &mut v,
                2,
                2,
                (t * 2560).div_ceil(256),
                256,
                vec![
                    A::Address(h[0]),
                    A::Address(h[1]),
                    A::Address(w[0]),
                    A::Address(h[7]),
                    A::Address(h[8]),
                    A::Address(h[9]),
                    A::I64(t as i64),
                    A::Address(h[11]),
                    low(10),
                ],
            );
            kernel(
                &mut v,
                2,
                7,
                (t * 10240).div_ceil(256),
                256,
                vec![
                    A::Address(h[0]),
                    A::Address(h[1]),
                    A::Address(w[0]),
                    A::Address(h[7]),
                    A::Address(flags),
                    A::I64(t as i64),
                ],
            );
            scan_gr(&mut v, h[8], flags, 2560, t, 5);
        }
        self.run(
            lease,
            workspace,
            v,
            t,
            8,
            &[0, 1, 2, 3, 6, 4, 5],
            &[
                "GR native norm",
                "GR native down",
                "GR native silu",
                "GR native up",
                "GR native products",
                "GR native mixed",
                "GR native inject",
                "GR native candidate",
            ],
        )?;
        Ok(OriginalDeviceGrRead {
            lease: residual.lease,
        })
    }
}
