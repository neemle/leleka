//! STRA-338 size: the phases of `OriginalPromptDevice::apply_ple`, extracted in call order.

use super::{
    A, BufferHandle, C, Error, LaunchGeometry, NativeBatchWorkspace, OriginalPleHistory, OriginalPromptDevice,
    OriginalPromptRows, P, PhaseGuards, PleBf16Mode, PleClosedWeights, Result, S, ScanExtent, WeightExtent, kernel,
    scan_ple,
};

const PLE_ORDER: [usize; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const PLE_NAMES: [&str; 10] = [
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
];

/// The validated key, value and auxiliary weight handles of one PLE application.
#[derive(Clone, Copy)]
pub(super) struct PleWeights {
    key: BufferHandle,
    value: BufferHandle,
    aux: [BufferHandle; 4],
}

impl PleWeights {
    fn all(&self) -> [(BufferHandle, usize); 6] {
        let aux = &self.aux;
        [
            (self.key, 52428800),
            (self.value, 13107200),
            (aux[0], 40960),
            (aux[1], 40960),
            (aux[2], 40960),
            (aux[3], 81920),
        ]
    }
}

/// The spans one PLE sub-batch reads and writes.
pub(super) struct PleChunk {
    rh: BufferHandle,
    eh: BufferHandle,
    /// Key, Qn, Gated, Value, Gate, PackedEmbedding.
    roles: [BufferHandle; 6],
    low: Option<BufferHandle>,
    flags: BufferHandle,
}

impl<'ctx> OriginalPromptDevice<'ctx> {
    /// The history buffer handle, validated against the context, its size and the workspace.
    pub(super) fn ple_history_handle(
        &self,
        history: &OriginalPleHistory<'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
    ) -> Result<BufferHandle> {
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
        Ok(hist)
    }

    pub(super) fn ple_weights(
        &self,
        lease: &OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        weights: &PleClosedWeights<'_, '_>,
    ) -> Result<PleWeights> {
        let key = self.weight(lease, workspace, weights.key, WeightExtent::new(52428800, 2))?;
        let value = self.weight(lease, workspace, weights.value, WeightExtent::new(13107200, 2))?;
        let mut aux = [key; 4];
        for (i, w) in weights.aux.iter().enumerate() {
            let (bytes, alignment) = if i == 3 { (81920, 2) } else { (40960, 4) };
            aux[i] = self.weight(lease, workspace, w, WeightExtent::new(bytes, alignment))?;
        }
        Ok(PleWeights { key, value, aux })
    }

    /// One role span of a sub-batch of `t` rows: it must not alias the workspace, the history, the status words
    /// or any weight.
    fn ple_role(
        &self,
        lease: &OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        (hist, pw): (BufferHandle, &PleWeights),
        (role, t): (P, usize),
    ) -> Result<BufferHandle> {
        let (h, n) = lease.ple_span(role, t)?;
        workspace.reject_alias(h, n)?;
        if h.overlaps(n, hist, 368640) || h.overlaps(n, self.status()?, self.capacity * 40) {
            return Err(Error::OutputAliasesInput);
        }
        if pw.all().iter().any(|(w, wn)| h.overlaps(n, *w, *wn)) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(h)
    }

    /// Resolves and admits the spans of the sub-batch starting at row `first`.
    pub(super) fn ple_chunk(
        &self,
        lease: &OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        (hist, pw): (BufferHandle, &PleWeights),
        (first, t, total): (usize, usize, usize),
    ) -> Result<PleChunk> {
        let rh = Self::span(lease, S::R, 40960)?.checked_subspan(total * 40960, first * 40960, t * 40960)?;
        let eh = Self::span(lease, S::PleEmbedding, 10240)?.checked_subspan(total * 10240, first * 10240, t * 10240)?;
        let get = |role: P| self.ple_role(lease, workspace, (hist, pw), (role, t));
        let mut roles = [rh; 6];
        for (i, role) in [P::Key, P::Qn, P::Gated, P::Value, P::Gate, P::PackedEmbedding].into_iter().enumerate() {
            roles[i] = get(role)?;
        }
        let low = (self.mode == PleBf16Mode::HighAndLow).then(|| get(P::PackedEmbeddingLow)).transpose()?;
        self.check_clear_of_history((rh, eh), hist, pw, t)?;
        Ok(PleChunk { rh, eh, roles, low, flags: self.status()? })
    }

    /// The row, embedding and status spans and every weight must stay clear of the history.
    fn check_clear_of_history(
        &self,
        (rh, eh): (BufferHandle, BufferHandle),
        hist: BufferHandle,
        pw: &PleWeights,
        t: usize,
    ) -> Result<()> {
        for (h, n) in [(rh, t * 40960), (eh, t * 10240), (self.status()?, self.capacity * 40)] {
            if h.overlaps(n, hist, 368640) {
                return Err(Error::OutputAliasesInput);
            }
        }
        if pw.all().iter().any(|(w, n)| w.overlaps(*n, hist, 368640)) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }

    /// Runs one sub-batch's commands; a failure marks the history failed.
    pub(super) fn run_ple_chunk(
        &mut self,
        lease: &mut OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        v: Vec<C>,
        t: usize,
    ) -> Result<()> {
        self.run(lease, workspace, v, PhaseGuards { rows: t, stride: 10, order: &PLE_ORDER, labels: &PLE_NAMES })
    }
}

/// The launches of one sub-batch: candidate-history scan, packing, projections, norms, gate, conv, history.
pub(super) fn ple_commands(c: &PleChunk, pw: &PleWeights, hist: BufferHandle, t: usize) -> Result<Vec<C>> {
    let mut v = Vec::new();
    v.try_reserve_exact(28).map_err(|_| Error::HostAllocation)?;
    push_ple_projections(&mut v, c, pw, hist, t);
    push_ple_norms(&mut v, c, pw, t);
    push_ple_tail(&mut v, c, pw, hist, t);
    Ok(v)
}

fn push_ple_projections(v: &mut Vec<C>, c: &PleChunk, pw: &PleWeights, hist: BufferHandle, t: usize) {
    let [kh, _, _, val, _, packed] = c.roles;
    // Candidate history is source bytes, never a caller finite witness.
    scan_ple(v, hist, c.flags, ScanExtent::new(92160, 1), 8);
    let pack =
        vec![A::Address(c.eh), A::Address(packed), c.low.map_or(A::NullAddress, A::Address), A::I64((t * 2560) as i64)];
    kernel(v, 0, 0, LaunchGeometry::new((t * 2560).div_ceil(256), 256), pack);
    for (out, n, w, role) in [(kh, 10240, pw.key, 0), (val, 2560, pw.value, 1)] {
        v.push(C::Gemm { input: packed, weight: w, output: out, t: t as i32, n, k: 2560, alpha: 1., beta: 0. });
        if let Some(l) = c.low {
            v.push(C::Gemm { input: l, weight: w, output: out, t: t as i32, n, k: 2560, alpha: 1., beta: 1. })
        }
        scan_ple(v, out, c.flags, ScanExtent::new(n as usize, t), role);
    }
}

/// Literal native_ple_postops_batch reuses Key and Qn in place.
fn push_ple_norms(v: &mut Vec<C>, c: &PleChunk, pw: &PleWeights, t: usize) {
    let [kh, qn, _, _, gate, _] = c.roles;
    let (aux, flags, rh) = (&pw.aux, c.flags, c.rh);
    kernel(v, 1, 0, LaunchGeometry::new(t * 4, 1024), vec![A::Address(kh), A::Address(aux[0]), A::Address(kh)]);
    scan_ple(v, kh, flags, ScanExtent::new(10240, t), 2);
    kernel(v, 1, 0, LaunchGeometry::new(t * 4, 1024), vec![A::Address(rh), A::Address(aux[1]), A::Address(qn)]);
    scan_ple(v, qn, flags, ScanExtent::new(10240, t), 3);
    let gate_args = vec![A::Address(kh), A::Address(qn), A::Address(gate), A::F32(1. / 2560.0f32.sqrt())];
    kernel(v, 1, 1, LaunchGeometry::new(t * 4, 512), gate_args);
    scan_ple(v, gate, flags, ScanExtent::new(4, t), 4);
}

fn push_ple_tail(v: &mut Vec<C>, c: &PleChunk, pw: &PleWeights, hist: BufferHandle, t: usize) {
    let [_, qn, gated, val, gate, _] = c.roles;
    let (aux, flags, rh) = (&pw.aux, c.flags, c.rh);
    let gated_args = vec![A::Address(val), A::Address(gate), A::Address(gated), A::I32(t as i32)];
    kernel(v, 1, 2, LaunchGeometry::new(t * 40, 256), gated_args);
    scan_ple(v, gated, flags, ScanExtent::new(10240, t), 5);
    kernel(v, 1, 0, LaunchGeometry::new(t * 4, 1024), vec![A::Address(gated), A::Address(aux[2]), A::Address(qn)]);
    scan_ple(v, qn, flags, ScanExtent::new(10240, t), 6);
    let conv = vec![
        A::Address(hist),
        A::Address(qn),
        A::Address(aux[3]),
        A::Address(rh),
        A::Address(gated),
        A::Address(flags),
        A::I32(t as i32),
    ];
    kernel(v, 1, 3, LaunchGeometry::new(t * 40, 256), conv);
    kernel(v, 1, 4, LaunchGeometry::new(40, 256), vec![A::Address(hist), A::Address(qn), A::I32(t as i32)]);
    scan_ple(v, hist, flags, ScanExtent::new(92160, 1), 8);
    scan_ple(v, rh, flags, ScanExtent::new(10240, t), 9);
}
