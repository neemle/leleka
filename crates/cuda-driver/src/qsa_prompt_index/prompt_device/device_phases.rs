//! STRA-338 size: the phases of `OriginalQsaPromptDevice::{new, admit, prepare, close_inner}` and `complete`.

use super::{
    CAP, Context, DECODE_POSTOPS, DeviceBuffer, Error, GATE_PTX, GATE_SHA, INDEX, KernelModule, Module,
    NativeBatchWorkspace, OriginalDeviceGrRead, OriginalQsaDeviceSelection, OriginalQsaPromptDevice,
    OriginalQsaPromptWeights, POSTOPS, ProjectionSpans, ProjectionWeight, QsaNativeKind, QsaNativePacking,
    QsaPromptIndexWorkspace, RESERVE, Result, S, SCRATCH, SELECT, arena_span, combine, common, ffi, max_blocks,
    native_block, sizes,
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
        &[
            c"leleka_native_dequant_f16_q4_k",
            c"leleka_native_dequant_f16_q5_k",
            c"leleka_native_dequant_f16_q6_k",
            c"leleka_native_dequant_f16_iq4_xs",
        ],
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
        let sizes = [
            512 * (2560 / 256) * native_block(w.kinds[0]),
            512 * (2560 / 256) * native_block(w.kinds[1]),
            12288 * (2560 / 256) * native_block(w.kinds[2]),
            128 * 2560 * 2,
            512 * 2560 * 2,
            2560 * (6144 / 256) * native_block(w.kinds[3]),
        ];
        let mut matrices = [self.own(w.projections[0], sizes[0], 2)?; 6];
        for (i, b) in w.projections.iter().enumerate() {
            matrices[i] = self.own(b, sizes[i], 2)?;
            ws.reject_alias(matrices[i], sizes[i])?;
        }
        let mut norms = [matrices[0]; 4];
        for (i, b) in w.norms.iter().enumerate() {
            let n = if i < 2 { 1024 } else { 512 };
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
        for (role, width) in [(S::MixedHalf, 5120), (S::MixedHigh, 5120), (S::Block, 10240)] {
            all.push((common(read, role, width)?, read.rows() * width));
        }
        if self.packing == QsaNativePacking::HighAndLow {
            all.push((common(read, S::MixedLow, 5120)?, read.rows() * 5120));
        }
        push_arena_spans(read, &mut all)?;
        Ok(all)
    }

    /// No span may overlap an earlier span, a projection weight or a norm weight.
    pub(super) fn check_spans_disjoint(
        all: &Spans,
        ws: &NativeBatchWorkspace<'_>,
        weights: (&[ffi::BufferHandle; 6], &[usize; 6], &[ffi::BufferHandle; 4]),
    ) -> Result<()> {
        let (matrices, sizes, norms) = weights;
        for (i, (h, n)) in all.iter().enumerate() {
            h.validate_projection_extent(*n, 2)?;
            ws.reject_alias(*h, *n)?;
            if all[..i].iter().any(|(a, b)| h.overlaps(*n, *a, *b)) {
                return Err(Error::OutputAliasesInput);
            }
            let hits_matrix = matrices.iter().enumerate().any(|(j, wh)| h.overlaps(*n, *wh, sizes[j]));
            let hits_norm = norms.iter().enumerate().any(|(j, wh)| h.overlaps(*n, *wh, if j < 2 { 1024 } else { 512 }));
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
        kinds: &[QsaNativeKind; 4],
        w: [ffi::BufferHandle; 6],
    ) -> Result<()> {
        let half = common(read, S::MixedHalf, 5120)?;
        let high = common(read, S::MixedHigh, 5120)?;
        for (i, name, n) in [(0, "Kc", 512), (1, "Vc", 512), (2, "Qf", 12288), (3, "idx_raw", 128), (4, "q_idx", 512)] {
            let kind = if i < 3 { Some(kinds[i]) } else { None };
            let out = arena_span(read, name, n * 4)?;
            let weight = ProjectionWeight { handle: w[i], kind, output_width: n, input_width: 2560 };
            self.project(read, ws, weight, ProjectionSpans { input: if i < 3 { half } else { high }, output: out })?;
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
        let out = [
            arena_span(read, "Kc", 2048)?,
            arena_span(read, "Vc", 2048)?,
            arena_span(read, "q", 24576)?,
            arena_span(read, "sel_ids", CAP * 4)?,
            steps,
        ];
        let inputs =
            [arena_span(read, "idx_raw", 512)?, arena_span(read, "Qf", 49152)?, arena_span(read, "q_idx", 2048)?];
        Ok((out, inputs))
    }
}

fn push_arena_spans(read: &OriginalDeviceGrRead<'_, '_, '_>, all: &mut Spans) -> Result<()> {
    for (name, width) in [
        ("Kc", 2048),
        ("Vc", 2048),
        ("Qf", 49152),
        ("q", 24576),
        ("idx_raw", 512),
        ("q_idx", 2048),
        ("attn", 24576),
        ("attn_h", 12288),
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
        for (name, width) in [("attn", 24576), ("attn_h", 12288), ("Qf", 49152)] {
            if weight.overlaps(bytes, arena_span(&self.read, name, width)?, t * width) {
                return Err(Error::OutputAliasesInput);
            }
        }
        if weight.overlaps(bytes, common(&self.read, S::Block, 10240)?, t * 10240) {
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
        let block = common(&self.read, S::Block, 10240)?;
        let weight = ProjectionWeight { handle: weight, kind: Some(kind), output_width: 2560, input_width: 6144 };
        self.owner.project(&self.read, ws, weight, ProjectionSpans { input: half, output: block })
    }
}
