//! Moved out of the parent module by STRA-338: impl OriginalPromptDevice (6).

#[allow(unused_imports)]
use super::*;



impl<'ctx> OriginalPromptDevice<'ctx> {
    /// A completed real attention/MoE producer moved the read lease into Block.
    /// Recheck its full actual Block before the Original ascending R write.
    pub fn inject_gr<'arena, 'loan>(
        &mut self,
        mut block: OriginalDeviceBlock<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.profile_tag = "injectchk";
        let lease = &mut block.read.lease;
        self.validate(lease, workspace)?;
        let t = lease.rows();
        let flags = self.status()?;
        let r = Self::span(lease, S::R, 40960)?;
        let b = Self::span(lease, S::Block, 10240)?;
        let inj = Self::span(lease, S::Inject, 16)?;
        // Prewrite full Block scan/drain rejects numerical errors before R is
        // modified. No host floats are treated as a device-completion witness.
        let mut check = Vec::new();
        check
            .try_reserve_exact(1)
            .map_err(|_| Error::HostAllocation)?;
        scan_gr(&mut check, b, flags, 2560, t, 7);
        self.run(
            lease,
            workspace,
            check,
            t,
            8,
            &[7],
            &[
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "GR native block",
            ],
        )?;
        self.profile_tag = "inject";
        let mut v = Vec::new();
        v.try_reserve_exact(2).map_err(|_| Error::HostAllocation)?;
        if fused_scans() {
            kernel(
                &mut v,
                3,
                6,
                (t * 10240).div_ceil(256),
                256,
                vec![
                    A::Address(r),
                    A::Address(b),
                    A::Address(inj),
                    A::I64(4),
                    A::I64(t as i64),
                    A::Address(flags),
                ],
            );
        } else {
            kernel(
                &mut v,
                2,
                3,
                (t * 10240).div_ceil(256),
                256,
                vec![
                    A::Address(r),
                    A::Address(b),
                    A::Address(inj),
                    A::I64(4),
                    A::I64(t as i64),
                ],
            );
            scan_gr(&mut v, r, flags, 10240, t, 7);
        }
        self.run(
            lease,
            workspace,
            v,
            t,
            8,
            &[7],
            &[
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "GR native candidate",
            ],
        )?;
        Ok(OriginalDeviceResidual {
            lease: block.read.lease,
        })
    }
    pub fn inject_gr_fused<'weight, 'arena, 'loan>(
        &mut self,
        mut block: OriginalDeviceBlock<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        gamma: &'weight DeviceBuffer<'ctx>,
        epsilon: f32,
    ) -> Result<OriginalDeviceNormedResidual<'weight, 'arena, 'loan, 'ctx>> {
        self.profile_tag = "injectchk";
        let lease = &mut block.read.lease;
        self.validate(lease, workspace)?;
        if !epsilon.is_finite() || epsilon < 0. {
            return Err(Error::InvalidQwenShape);
        }
        let w = self.weight(lease, workspace, gamma, 40960, 4)?;
        let t = lease.rows();
        let flags = self.status()?;
        let r = Self::span(lease, S::R, 40960)?;
        let b = Self::span(lease, S::Block, 10240)?;
        let inj = Self::span(lease, S::Inject, 16)?;
        let rs = Self::span(lease, S::GrRS, 16)?;
        let high = Self::span(lease, S::XHigh, 20480)?;
        let low = if self.profile == GrNativeProfile::HighAndLow {
            A::Address(Self::span(lease, S::XLow, 20480)?)
        } else {
            A::NullAddress
        };
        let mut check = Vec::new();
        check
            .try_reserve_exact(1)
            .map_err(|_| Error::HostAllocation)?;
        scan_gr(&mut check, b, flags, 2560, t, 7);
        self.run(
            lease,
            workspace,
            check,
            t,
            8,
            &[7],
            &[
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "GR native block",
            ],
        )?;
        self.profile_tag = "injectf";
        let mut v = Vec::new();
        v.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
        if fused_scans() {
            // write + the guards of R after the write (7) and of the next half's norm (0)
            kernel(
                &mut v,
                3,
                5,
                t * 4,
                256,
                vec![
                    A::Address(r),
                    A::Address(b),
                    A::Address(inj),
                    A::I64(4),
                    A::Address(w),
                    A::F32(epsilon),
                    A::Address(rs),
                    A::Address(high),
                    low,
                    A::Address(flags),
                ],
            );
        } else {
            kernel(
                &mut v,
                2,
                8,
                t * 4,
                256,
                vec![
                    A::Address(r),
                    A::Address(b),
                    A::Address(inj),
                    A::I64(4),
                    A::Address(w),
                    A::F32(epsilon),
                    A::Address(rs),
                    A::Address(high),
                    low,
                ],
            );
            scan_gr(&mut v, r, flags, 10240, t, 7);
            kernel(
                &mut v,
                2,
                5,
                (t * 10240).div_ceil(256),
                256,
                vec![
                    A::Address(r),
                    A::Address(rs),
                    A::Address(w),
                    A::Address(flags),
                    A::I64(t as i64),
                ],
            );
        }
        self.run(
            lease,
            workspace,
            v,
            t,
            8,
            &[7, 0],
            &[
                "GR native next norm",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "GR native candidate",
            ],
        )?;
        Ok(OriginalDeviceNormedResidual {
            residual: OriginalDeviceResidual {
                lease: block.read.lease,
            },
            gamma,
            epsilon,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
