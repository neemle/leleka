//! STRA-338 size: the phases of `OriginalPromptDevice::{inject_gr, inject_gr_fused}`.

use super::{
    A, BufferHandle, C, Error, GrNativeProfile, LaunchGeometry, NativeBatchWorkspace, OriginalPromptDevice,
    OriginalPromptRows, PhaseGuards, Result, S, ScanExtent, fused_scans, kernel, scan_gr,
};
use crate::Dims;

pub(super) const INJECT_NAMES: [&str; 8] =
    ["unused", "unused", "unused", "unused", "unused", "unused", "unused", "GR native candidate"];
const BLOCK_NAMES: [&str; 8] =
    ["unused", "unused", "unused", "unused", "unused", "unused", "unused", "GR native block"];
const FUSED_NAMES: [&str; 8] =
    ["GR native next norm", "unused", "unused", "unused", "unused", "unused", "unused", "GR native candidate"];

/// R, Block and Inject spans of an injection plus the status words.
#[derive(Clone, Copy)]
pub(super) struct InjectSpans {
    pub(super) r: BufferHandle,
    pub(super) b: BufferHandle,
    pub(super) inj: BufferHandle,
    pub(super) flags: BufferHandle,
    pub(super) dims: Dims,
}

/// What the fused injection adds: the norm weight, the row scales and the high/low X halves.
pub(super) struct FusedSpans {
    w: BufferHandle,
    rs: BufferHandle,
    high: BufferHandle,
    low: Option<BufferHandle>,
}

impl<'ctx> OriginalPromptDevice<'ctx> {
    pub(super) fn inject_spans(&self, lease: &OriginalPromptRows<'_, '_, 'ctx>) -> Result<InjectSpans> {
        let flags = self.status()?;
        let dims = self.dims();
        let r = Self::span(lease, S::R, dims.hc_width() * 4)?;
        let b = Self::span(lease, S::Block, dims.n * 4)?;
        let inj = Self::span(lease, S::Inject, dims.hc * 4)?;
        Ok(InjectSpans { r, b, inj, flags, dims })
    }

    pub(super) fn fused_spans(&self, lease: &OriginalPromptRows<'_, '_, 'ctx>, w: BufferHandle) -> Result<FusedSpans> {
        let dims = self.dims();
        let rs = Self::span(lease, S::GrRS, dims.hc * 4)?;
        let high = Self::span(lease, S::XHigh, dims.hc_width() * 2)?;
        let low = if self.profile == GrNativeProfile::HighAndLow {
            Some(Self::span(lease, S::XLow, dims.hc_width() * 2)?)
        } else {
            None
        };
        Ok(FusedSpans { w, rs, high, low })
    }

    /// Prewrite full Block scan/drain rejects numerical errors before R is
    /// modified. No host floats are treated as a device-completion witness.
    pub(super) fn check_block(
        &mut self,
        lease: &mut OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        (b, flags): (BufferHandle, BufferHandle),
        t: usize,
    ) -> Result<()> {
        let mut check = Vec::new();
        check.try_reserve_exact(1).map_err(|_| Error::HostAllocation)?;
        scan_gr(&mut check, b, flags, ScanExtent::new(self.dims().n, t), 7);
        self.run(lease, workspace, check, PhaseGuards { rows: t, stride: 8, order: &[7], labels: &BLOCK_NAMES })
    }

    pub(super) fn run_inject(
        &mut self,
        lease: &mut OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        v: Vec<C>,
        t: usize,
    ) -> Result<()> {
        self.run(lease, workspace, v, PhaseGuards { rows: t, stride: 8, order: &[7], labels: &INJECT_NAMES })
    }

    pub(super) fn run_inject_fused(
        &mut self,
        lease: &mut OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        v: Vec<C>,
        t: usize,
    ) -> Result<()> {
        self.run(lease, workspace, v, PhaseGuards { rows: t, stride: 8, order: &[7, 0], labels: &FUSED_NAMES })
    }
}

/// The plain injection: add the Block into R, scanning R after it (fused scans fold the guard in).
pub(super) fn inject_commands(sp: &InjectSpans, t: usize) -> Result<Vec<C>> {
    let (r, b, inj, flags) = (sp.r, sp.b, sp.inj, sp.flags);
    let (hc, d) = (sp.dims.hc as i64, sp.dims.hc_width());
    let mut v = Vec::new();
    v.try_reserve_exact(2).map_err(|_| Error::HostAllocation)?;
    if fused_scans() {
        let args = vec![A::Address(r), A::Address(b), A::Address(inj), A::I64(hc), A::I64(t as i64), A::Address(flags)];
        kernel(&mut v, 3, 6, LaunchGeometry::new((t * d).div_ceil(256), 256), args);
    } else {
        let args = vec![A::Address(r), A::Address(b), A::Address(inj), A::I64(hc), A::I64(t as i64)];
        kernel(&mut v, 2, 3, LaunchGeometry::new((t * d).div_ceil(256), 256), args);
        scan_gr(&mut v, r, flags, ScanExtent::new(d, t), 7);
    }
    Ok(v)
}

/// The injection that also writes the next half's row scales and high/low X (the norm rides along).
pub(super) fn inject_fused_commands(sp: &InjectSpans, fs: &FusedSpans, epsilon: f32, t: usize) -> Result<Vec<C>> {
    let (r, flags) = (sp.r, sp.flags);
    let (hc, d) = (sp.dims.hc, sp.dims.hc_width());
    let low = fs.low.map_or(A::NullAddress, A::Address);
    let mut v = Vec::new();
    v.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
    let mut args = vec![
        A::Address(r),
        A::Address(sp.b),
        A::Address(sp.inj),
        A::I64(hc as i64),
        A::Address(fs.w),
        A::F32(epsilon),
        A::Address(fs.rs),
        A::Address(fs.high),
        low,
    ];
    if fused_scans() {
        // write + the guards of R after the write (7) and of the next half's norm (0)
        args.push(A::Address(flags));
        kernel(&mut v, 3, 5, LaunchGeometry::new(t * hc, 256), args);
    } else {
        kernel(&mut v, 2, 8, LaunchGeometry::new(t * hc, 256), args);
        scan_gr(&mut v, r, flags, ScanExtent::new(d, t), 7);
        let norm = vec![A::Address(r), A::Address(fs.rs), A::Address(fs.w), A::Address(flags), A::I64(t as i64)];
        kernel(&mut v, 2, 5, LaunchGeometry::new((t * d).div_ceil(256), 256), norm);
    }
    Ok(v)
}

#[cfg(test)]
mod tests;
