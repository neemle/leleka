//! STRA-338 size: the phases of `OriginalPromptDevice::read_gr_impl`, extracted in command order.

use super::{A, BufferHandle, C, Error, LaunchGeometry, Result, ScanExtent, fused_scans, kernel, scan_gr};
use crate::Dims;

pub(super) const GR_READ_ORDER: [usize; 7] = [0, 1, 2, 3, 6, 4, 5];
pub(super) const GR_READ_NAMES: [&str; 8] = [
    "GR native norm",
    "GR native down",
    "GR native silu",
    "GR native up",
    "GR native products",
    "GR native mixed",
    "GR native inject",
    "GR native candidate",
];

/// Spans, weights and scalars every command of one GR read shares.
pub(super) struct GrReadPlan {
    h: [BufferHandle; 15],
    w: [BufferHandle; 4],
    flags: BufferHandle,
    t: usize,
    low_half: bool,
    dims: Dims,
}

/// Which of the plan's spans a GEMM reads (the high half and its low half) and writes.
#[derive(Clone, Copy)]
struct ProjectionSlots {
    input: usize,
    low_input: usize,
    output: usize,
}

impl GrReadPlan {
    /// `(t, low_half)` is the row count and whether the profile keeps a low half.
    pub(super) fn new(
        h: [BufferHandle; 15],
        w: [BufferHandle; 4],
        flags: BufferHandle,
        (t, low_half): (usize, bool),
        dims: Dims,
    ) -> Self {
        Self { h, w, flags, t, low_half, dims }
    }

    /// All commands of one GR read: norm, projections, mix.
    pub(super) fn commands(&self, epsilon: f32, normed: bool) -> Result<Vec<C>> {
        let mut v = Vec::new();
        v.try_reserve_exact(20).map_err(|_| Error::HostAllocation)?;
        let fused = fused_scans();
        self.push_norm(&mut v, epsilon, normed, fused);
        self.push_projections(&mut v, fused);
        self.push_mix(&mut v, fused);
        Ok(v)
    }

    fn low(&self, i: usize) -> A {
        if self.low_half { A::Address(self.h[i]) } else { A::NullAddress }
    }

    fn gemm(&self, v: &mut Vec<C>, slots: ProjectionSlots, weight: BufferHandle, (n, k): (i32, i32)) {
        let ProjectionSlots { input, low_input: lo, output: out } = slots;
        let (h, t) = (&self.h, self.t as i32);
        v.push(C::Gemm { input: h[input], weight, output: h[out], t, n, k, alpha: 1., beta: 0. });
        if self.low_half {
            v.push(C::Gemm { input: h[lo], weight, output: h[out], t, n, k, alpha: 1., beta: 1. })
        }
    }

    /// RMS-norm of R into the row scales and the high/low X; the scan rides on it when fused.
    pub(super) fn push_norm(&self, v: &mut Vec<C>, epsilon: f32, normed: bool, fused: bool) {
        if fused {
            self.push_norm_fused(v, epsilon, normed);
        } else {
            self.push_norm_scanned(v, epsilon, normed);
        }
    }

    fn push_norm_fused(&self, v: &mut Vec<C>, epsilon: f32, normed: bool) {
        let (h, w) = (&self.h, &self.w);
        // the norm guard rides on the norm kernel; a normed read follows `inject_gr_fused`, which already guarded
        // this very norm (same R, rs and gamma), so nothing is left to scan
        if !normed {
            let args = vec![
                A::Address(h[0]),
                A::Address(w[0]),
                A::F32(epsilon),
                A::Address(h[1]),
                A::Address(h[2]),
                self.low(3),
                A::Address(self.flags),
            ];
            kernel(v, 3, 3, LaunchGeometry::new(self.t * self.dims.hc, 256), args);
        }
    }

    fn push_norm_scanned(&self, v: &mut Vec<C>, epsilon: f32, normed: bool) {
        let (h, w, t) = (&self.h, &self.w, self.t);
        if !normed {
            let args = vec![
                A::Address(h[0]),
                A::Address(w[0]),
                A::F32(epsilon),
                A::Address(h[1]),
                A::Address(h[2]),
                self.low(3),
            ];
            kernel(v, 2, 0, LaunchGeometry::new(t * self.dims.hc, 256), args);
        }
        let scan = vec![A::Address(h[0]), A::Address(h[1]), A::Address(w[0]), A::Address(self.flags), A::I64(t as i64)];
        kernel(v, 2, 5, LaunchGeometry::new((t * self.dims.hc_width()).div_ceil(256), 256), scan);
    }

    /// Down projection, SiLU, up projection and the injection GEMM, each followed by its guard.
    pub(super) fn push_projections(&self, v: &mut Vec<C>, fused: bool) {
        let (h, w, t, flags) = (&self.h, &self.w, self.t, self.flags);
        let (d, lr, hc) = (self.dims.hc_width(), self.dims.hc_lr, self.dims.hc);
        self.gemm(v, ProjectionSlots { input: 2, low_input: 3, output: 4 }, w[1], (lr as i32, d as i32));
        scan_gr(v, h[4], flags, ScanExtent::new(lr, t), 1);
        let silu = vec![A::Address(h[4]), A::Address(h[5]), self.low(6), A::I64((t * lr) as i64)];
        kernel(v, 2, 1, LaunchGeometry::new((t * lr).div_ceil(256), 256), silu);
        kernel(
            v,
            2,
            6,
            LaunchGeometry::new((t * lr).div_ceil(256), 256),
            vec![A::Address(h[4]), A::Address(flags), A::I64(t as i64)],
        );
        self.gemm(v, ProjectionSlots { input: 5, low_input: 6, output: 7 }, w[2], (d as i32, lr as i32));
        if !fused {
            scan_gr(v, h[7], flags, ScanExtent::new(d, t), 3);
        }
        // Original injection GEMM precedes mixed production.
        self.gemm(v, ProjectionSlots { input: 2, low_input: 3, output: 12 }, w[3], (hc as i32, d as i32));
        scan_gr(v, h[12], flags, ScanExtent::new(hc, t), 6);
    }

    /// Mixed production; fused folds the gated, product and mixed-row guards into the mix kernel.
    pub(super) fn push_mix(&self, v: &mut Vec<C>, fused: bool) {
        let (h, t, flags) = (&self.h, self.t, self.flags);
        let mut mix = vec![
            A::Address(h[0]),
            A::Address(h[1]),
            A::Address(self.w[0]),
            A::Address(h[7]),
            A::Address(h[8]),
            A::Address(h[9]),
            A::I64(t as i64),
            A::Address(h[11]),
            self.low(10),
        ];
        if fused {
            // mix + the guards of the gated tensor (3), the products (4) and the mixed row (5)
            mix.push(A::Address(flags));
            kernel(v, 3, 4, LaunchGeometry::new((t * self.dims.n).div_ceil(256), 256), mix);
        } else {
            kernel(v, 2, 2, LaunchGeometry::new((t * self.dims.n).div_ceil(256), 256), mix);
            self.push_mix_guards(v);
        }
    }

    fn push_mix_guards(&self, v: &mut Vec<C>) {
        let (h, w, t, flags) = (&self.h, &self.w, self.t, self.flags);
        let guard = vec![
            A::Address(h[0]),
            A::Address(h[1]),
            A::Address(w[0]),
            A::Address(h[7]),
            A::Address(flags),
            A::I64(t as i64),
        ];
        kernel(v, 2, 7, LaunchGeometry::new((t * self.dims.hc_width()).div_ceil(256), 256), guard);
        scan_gr(v, h[8], flags, ScanExtent::new(self.dims.n, t), 5);
    }
}

#[cfg(test)]
mod tests;
