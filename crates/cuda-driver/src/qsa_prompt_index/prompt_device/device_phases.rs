//! STRA-338 size: the phases of `OriginalQsaPromptDevice::{new, admit, prepare, close_inner}` and `complete`.

use super::{
    CAP, Context, DECODE_POSTOPS, DeviceBuffer, Error, GATE_PTX, GATE_SHA, INDEX, KernelModule, Module,
    NativeBatchWorkspace, OriginalDeviceGrRead, OriginalQsaDeviceSelection, OriginalQsaPromptDevice,
    OriginalQsaPromptWeights, POSTOPS, ProjectionSpans, ProjectionWeight, QsaNativeKind, QsaNativePacking,
    QsaPromptIndexWorkspace, QsaWidths, RESERVE, Result, S, SCRATCH, SELECT, arena_span, combine, common, ffi,
    max_blocks, sizes,
};
use leleka_context::geometry::QsaGeometry;

type Spans = Vec<(ffi::BufferHandle, usize)>;

/// The gate PTX must be its pinned, NUL-terminated self; the index assets must be sealed.
pub(super) fn check_assets() -> Result<()> {
    if GATE_PTX.len() < 2
        || GATE_PTX.last() != Some(&0)
        || GATE_PTX[..GATE_PTX.len() - 1].contains(&0)
        || crate::qwen_ffi::sha256(&GATE_PTX[..GATE_PTX.len() - 1]) != GATE_SHA
    {
        return Err(Error::UnsupportedQwenOperation);
    }
    if [INDEX, SELECT, POSTOPS, DECODE_POSTOPS].iter().any(|x| x.starts_with(b"// UNSEALED")) {
        return Err(Error::UnsupportedQwenOperation);
    }
    Ok(())
}

/// The device buffers and the one-element index workspace sizes for `capacity` rows.
pub(super) fn index_for<'ctx>(
    context: &'ctx Context<'ctx>,
    capacity: usize,
) -> ([usize; 11], QsaPromptIndexWorkspace<'ctx>) {
    let geometry = context.serving_geometry();
    let mut sizes = sizes(geometry);
    for i in [4, 5, 6, 7, 8] {
        sizes[i] = 4
    }
    sizes[9] = capacity.min(256) * max_blocks(geometry) * 4;
    let index = QsaPromptIndexWorkspace {
        capacity,
        sizes,
        context,
        buffers: std::array::from_fn(|_| None),
        module: None,
        late: None,
        failed: false,
    };
    (sizes, index)
}

fn load_dequant() -> Result<KernelModule> {
    if crate::prefill_stage::fast_dequant() {
        return KernelModule::load(crate::prefill_stage::PTX, crate::prefill_stage::ENTRIES);
    }
    KernelModule::load(
        concat!(include_str!("../../offline_native_dequant_f16.ptx"), "\0").as_bytes(),
        crate::qsa_native_batch::QSA_DEQUANT_ENTRIES,
    )
}

/// A kernel module closes under the context guard, or leaks when the context is unusable; a failure poisons.
fn close_module(context: &Context<'_>, m: KernelModule) -> Result<()> {
    let r = if context.is_poisoned() {
        std::mem::forget(m);
        Err(Error::ContextPoisoned)
    } else {
        match context.enter() {
            Ok(g) => combine(m.close(), g.finish()),
            Err(e) => {
                std::mem::forget(m);
                Err(e)
            }
        }
    };
    poison_on_error(context, r)
}

fn close_scratch<'ctx>(context: &Context<'ctx>, b: DeviceBuffer<'ctx>) -> Result<()> {
    let r = if context.is_poisoned() {
        std::mem::forget(b);
        Err(Error::ContextPoisoned)
    } else {
        b.release()
    };
    poison_on_error(context, r)
}

fn poison_on_error(context: &Context<'_>, r: Result<()>) -> Result<()> {
    if r.is_err() {
        context.poison();
        context.retain_driver()
    }
    r
}

impl<'ctx> OriginalQsaPromptDevice<'ctx> {
    /// Allocates the index buffers, scratch and steps, then loads every kernel module under the context guard.
    pub(super) fn init_resources(&mut self, sizes: [usize; 11]) -> Result<()> {
        let context = self.context;
        self.allocate_buffers(sizes)?;
        let guard = context.enter().map_err(|e| {
            context.poison();
            context.retain_driver();
            e
        })?;
        let load = self.load_kernels();
        let pop = guard.finish();
        if pop.is_err() {
            context.poison();
            context.retain_driver()
        }
        combine(load, pop)?;
        if context.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }

    fn allocate_buffers(&mut self, sizes: [usize; 11]) -> Result<()> {
        for (i, n) in sizes.into_iter().enumerate() {
            self.index.as_mut().ok_or(Error::ContextPoisoned)?.buffers[i] = Some(self.context.allocate(n)?)
        }
        self.scratch = Some(self.context.allocate(SCRATCH)?);
        self.steps = Some(self.context.allocate(self.capacity * 16)?);
        Ok(())
    }

    fn load_kernels(&mut self) -> Result<()> {
        self.index.as_mut().ok_or(Error::ContextPoisoned)?.module =
            Some(Module::load(INDEX, SELECT, POSTOPS, DECODE_POSTOPS)?);
        self.dequant = Some(load_dequant()?);
        self.pack = Some(KernelModule::load(
            concat!(include_str!("../../qsa_native_batch.ptx"), "\0").as_bytes(),
            &[c"qsa_pack", c"qsa_gate_pack", c"qsa_scan_half"],
        )?);
        self.gate = Some(KernelModule::load(GATE_PTX, &[c"qsa_prompt_device_gate"])?);
        Ok(())
    }

    pub(super) fn close_resources(&mut self) -> Result<()> {
        let context = self.context;
        self.failed = true;
        let mut result = Ok(());
        for m in [self.dequant.take(), self.pack.take(), self.gate.take()].into_iter().flatten() {
            result = combine(result, close_module(context, m));
        }
        for b in [self.scratch.take(), self.steps.take()].into_iter().flatten() {
            result = combine(result, close_scratch(context, b));
        }
        if let Some(i) = self.index.take() {
            let r = if context.is_poisoned() {
                std::mem::forget(i);
                Err(Error::ContextPoisoned)
            } else {
                i.close()
            };
            result = combine(result, r)
        }
        result
    }

    /// The device and read must be live, from this context and within the row capacity.
    pub(super) fn check_admit_state(
        &self,
        read: &OriginalDeviceGrRead<'_, '_, '_>,
        ws: &NativeBatchWorkspace<'_>,
    ) -> Result<()> {
        if self.is_failed() || read.lease().is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if !read.context_matches(self.context) {
            return Err(Error::ContextMismatch);
        }
        if !(1..=self.capacity).contains(&read.rows()) {
            return Err(Error::InvalidQwenShape);
        }
        ws.validate_context(self.context)
    }

    /// The projection and norm weight handles with their byte sizes, each rejected when aliasing the workspace.
    pub(super) fn weight_handles(
        &self,
        w: &OriginalQsaPromptWeights<'_, 'ctx>,
        ws: &NativeBatchWorkspace<'_>,
    ) -> Result<([ffi::BufferHandle; 6], [usize; 6], [ffi::BufferHandle; 4])> {
        let widths = self.widths();
        let sizes = widths.matrix_sizes(w.kinds, w.out_kind);
        let mut matrices = [self.own(w.projections[0], sizes[0], 2)?; 6];
        for (i, b) in w.projections.iter().enumerate() {
            matrices[i] = self.own(b, sizes[i], 2)?;
            ws.reject_alias(matrices[i], sizes[i])?;
        }
        let mut norms = [matrices[0]; 4];
        for (i, (b, n)) in w.norms.iter().zip(widths.norm_sizes()).enumerate() {
            norms[i] = self.own(b, n, 4)?;
            ws.reject_alias(norms[i], n)?;
        }
        Ok((matrices, sizes, norms))
    }

    /// Every device-resident span of the pipeline: workspace buffers, the read's block roles and the arena spans.
    pub(super) fn resident_spans(&self, read: &OriginalDeviceGrRead<'_, '_, '_>) -> Result<Spans> {
        let mut all = Vec::new();
        all.try_reserve_exact(32).map_err(|_| Error::HostAllocation)?;
        let index = self.index.as_ref().ok_or(Error::ContextPoisoned)?;
        for b in index.buffers.iter().flatten().chain(self.scratch.iter()).chain(self.steps.iter()) {
            all.push((self.own(b, b.len(), 4)?, b.len()));
        }
        let n = self.widths().n;
        for (role, width) in [(S::MixedHalf, n * 2), (S::MixedHigh, n * 2), (S::Block, n * 4)] {
            all.push((common(read, role, width)?, read.rows() * width));
        }
        if self.packing == QsaNativePacking::HighAndLow {
            all.push((common(read, S::MixedLow, n * 2)?, read.rows() * n * 2));
        }
        push_arena_spans(read, self.widths(), &mut all)?;
        Ok(all)
    }

    /// No span may overlap an earlier span, a projection weight or a norm weight.
    pub(super) fn check_spans_disjoint(
        all: &Spans,
        ws: &NativeBatchWorkspace<'_>,
        weights: (&[ffi::BufferHandle; 6], &[usize; 6], &[ffi::BufferHandle; 4]),
        norm_sizes: [usize; 4],
    ) -> Result<()> {
        let (matrices, sizes, norms) = weights;
        for (i, (h, n)) in all.iter().enumerate() {
            h.validate_projection_extent(*n, 2)?;
            ws.reject_alias(*h, *n)?;
            if all[..i].iter().any(|(a, b)| h.overlaps(*n, *a, *b)) {
                return Err(Error::OutputAliasesInput);
            }
            let hits_matrix = matrices.iter().enumerate().any(|(j, wh)| h.overlaps(*n, *wh, sizes[j]));
            let hits_norm = norms.iter().zip(norm_sizes).any(|(wh, bytes)| h.overlaps(*n, *wh, bytes));
            if hits_matrix || hits_norm {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }

    /// The prior image must have the lengths of a prompt starting at `p` and be finite.
    pub(super) fn check_prior(geometry: QsaGeometry, t: usize, p: usize, prior: [&[f32]; 3]) -> Result<()> {
        let [pooled, tail, dead] = prior;
        if p.checked_add(t).is_none_or(|end| end > geometry.cells())
            || pooled.len() != p / 4 * 128
            || tail.len() != 384
            || dead.len() != 128
        {
            return Err(Error::InvalidQwenShape);
        }
        if pooled.iter().chain(tail).chain(dead).any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("QSA prior"));
        }
        Ok(())
    }

    /// Projects K, V, Qfull, the raw index rows and the index query into the arena.
    pub(super) fn project_prior(
        &mut self,
        read: &OriginalDeviceGrRead<'_, '_, '_>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        kinds: &[Option<QsaNativeKind>; 3],
        w: [ffi::BufferHandle; 6],
    ) -> Result<()> {
        let m = self.widths();
        let half = common(read, S::MixedHalf, m.n * 2)?;
        let high = common(read, S::MixedHigh, m.n * 2)?;
        let rows = [("Kc", m.kv), ("Vc", m.kv), ("Qf", m.q_full()), ("idx_raw", m.index_dim), ("q_idx", m.index_query)];
        for (i, (name, n)) in rows.into_iter().enumerate() {
            let kind = if i < 3 { kinds[i] } else { None };
            let out = arena_span(read, name, n * 4)?;
            let weight = ProjectionWeight { handle: w[i], kind, output_width: n, input_width: m.n };
            // a quantized matrix multiplies the FP16 rows, a BF16 one the high (and low) BF16 rows
            let input = if kind.is_some() { half } else { high };
            self.project(read, ws, weight, ProjectionSpans { input, output: out })?;
        }
        Ok(())
    }

    fn steps_span(&self, t: usize) -> Result<ffi::BufferHandle> {
        self.own(self.steps.as_ref().ok_or(Error::ContextPoisoned)?, self.capacity * 16, 4)?.checked_subspan(
            self.capacity * 16,
            0,
            t * 16,
        )
    }

    /// The five output spans of the index program (K, V, Qfull, selected ids, steps) and its raw, Qfull and
    /// index-query inputs.
    pub(super) fn index_spans(
        &self,
        read: &OriginalDeviceGrRead<'_, '_, '_>,
        t: usize,
    ) -> Result<([ffi::BufferHandle; 5], [ffi::BufferHandle; 3])> {
        let steps = self.steps_span(t)?;
        let m = self.widths();
        let out = [
            arena_span(read, "Kc", m.kv * 4)?,
            arena_span(read, "Vc", m.kv * 4)?,
            arena_span(read, "q", m.attended * 4)?,
            arena_span(read, "sel_ids", CAP * 4)?,
            steps,
        ];
        let inputs = [
            arena_span(read, "idx_raw", m.index_dim * 4)?,
            arena_span(read, "Qf", m.q_full() * 4)?,
            arena_span(read, "q_idx", m.index_query * 4)?,
        ];
        Ok((out, inputs))
    }
}

fn push_arena_spans(read: &OriginalDeviceGrRead<'_, '_, '_>, m: QsaWidths, all: &mut Spans) -> Result<()> {
    for (name, width) in [
        ("Kc", m.kv * 4),
        ("Vc", m.kv * 4),
        ("Qf", m.q_full() * 4),
        ("q", m.attended * 4),
        ("idx_raw", m.index_dim * 4),
        ("q_idx", m.index_query * 4),
        ("attn", m.attended * 4),
        ("attn_h", m.attended * 2),
        ("sel_ids", CAP * 4),
    ] {
        all.push((arena_span(read, name, width)?, read.rows() * width));
    }
    Ok(())
}

impl<'lease, 'arena, 'loan, 'ctx> OriginalQsaDeviceSelection<'lease, 'arena, 'loan, 'ctx> {
    /// The Out weight must not overlap a workspace buffer, the attention, gate or Qf spans or the block span.
    pub(super) fn check_out_weight_clear(&self, weight: ffi::BufferHandle, bytes: usize) -> Result<()> {
        let t = self.rows();
        let index = self.owner.index.as_ref().ok_or(Error::ContextPoisoned)?;
        for b in index.buffers.iter().flatten().chain(self.owner.scratch.iter()).chain(self.owner.steps.iter()) {
            if weight.overlaps(bytes, b.handle.ok_or(Error::ContextPoisoned)?, b.len()) {
                return Err(Error::OutputAliasesInput);
            }
        }
        let m = self.owner.widths();
        for (name, width) in [("attn", m.attended * 4), ("attn_h", m.attended * 2), ("Qf", m.q_full() * 4)] {
            if weight.overlaps(bytes, arena_span(&self.read, name, width)?, t * width) {
                return Err(Error::OutputAliasesInput);
            }
        }
        if weight.overlaps(bytes, common(&self.read, S::Block, m.n * 4)?, t * m.n * 4) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }

    /// Native FP16 Out projection of the gated attention rows into the block span.
    pub(super) fn project_out(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        weight: ffi::BufferHandle,
        (kind, half): (QsaNativeKind, ffi::BufferHandle),
    ) -> Result<()> {
        let m = self.owner.widths();
        let block = common(&self.read, S::Block, m.n * 4)?;
        let weight = ProjectionWeight { handle: weight, kind: Some(kind), output_width: m.n, input_width: m.attended };
        self.owner.project(&self.read, ws, weight, ProjectionSpans { input: half, output: block })
    }
}
