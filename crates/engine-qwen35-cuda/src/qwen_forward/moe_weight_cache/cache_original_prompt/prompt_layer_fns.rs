//! One original-prompt MoE layer: expert spans, copy ring and finish.

use super::{
    Context, DenseWeightCache, DeviceBuffer, Error, GdnNativeFormat, LayerId, ModelBinding, MoeExpertWeights,
    MoeMatrixRole, MoeWeightDescriptor, NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead, PStage, Rc,
    ResidentExpertBankSpan, Result, binding_error, driver_error, original_dual_layout, prof, prompt_stream_settings,
};
use crate::model_binding::weight_binding::MoeRoutedSourceScope;
use leleka_cuda_driver::{
    MappedExpertBank, MmqFormat, MmqWorkspace, OriginalMmqCopySchedule, OriginalMoePromptDevice, OriginalMoePromptLayer,
};

mod calibration_dump;
mod prompt_ring_prefetch;
#[cfg(test)]
mod routing_tests;

type SpanCache = (usize, Vec<Option<([ResidentExpertBankSpan; 3], [MmqFormat; 3])>>);
type Spans = [ResidentExpertBankSpan; 3];
/// Admitted-expert bits and span cache slots: room for the largest model, of which a model uses `table_len`.
const BITS: usize = leleka_cuda_driver::MAX_LAYERS as usize * leleka_cuda_driver::MAX_EXPERTS as usize;

/// The model binding and the dense weight cache one original prompt layer reads its non-expert weights from.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct PromptWeightOwners<'a, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) dense: &'a DenseWeightCache<'ctx>,
}

/// The owners one layer drives through the copy ring (disjoint cache fields).
pub(super) struct PromptIo<'a, 'ctx> {
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) binding: &'a ModelBinding,
    pub(super) layer: LayerId,
    pub(super) program: &'a mut OriginalMoePromptDevice<'ctx>,
    pub(super) mmq: &'a mut MmqWorkspace<'ctx>,
    pub(super) schedule: &'a mut OriginalMmqCopySchedule<'ctx>,
    pub(super) routing: Option<&'a mut (Vec<f32>, f32)>,
}

/// The bank span resolution state: admitted-expert bits and the span cache.
pub(super) struct SpanScan<'a, 'ctx> {
    pub(super) binding: &'a ModelBinding,
    pub(super) layer: LayerId,
    pub(super) bank: &'a Rc<MappedExpertBank<'ctx>>,
    pub(super) finite: &'a mut [u64; BITS / 64],
    pub(super) span_cache: &'a mut SpanCache,
    pub(super) span_cache_on: bool,
}

/// The disjoint owners and shared weights of one layer, borrowed from the cache.
pub(super) struct PromptParts<'a, 'ctx> {
    pub(super) io: PromptIo<'a, 'ctx>,
    pub(super) scan: SpanScan<'a, 'ctx>,
    pub(super) weights: [&'a DeviceBuffer<'ctx>; 5],
}

/// One expert's resolved bank spans and where they came from.
struct Resolved {
    bit: usize,
    admitted: bool,
    spans: Spans,
    format: [MmqFormat; 3],
    cached: bool,
    scanned: bool,
}

/// Genuine device FFN read -> router/shared -> ascending groups of16 -> weighted combine.
pub(super) fn run_prompt_layer<'arena, 'loan, 'ctx>(
    parts: &mut PromptParts<'_, 'ctx>,
    read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    shared: &mut NativeBatchWorkspace<'ctx>,
    formats: [GdnNativeFormat; 3],
) -> Result<OriginalDeviceBlock<'arena, 'loan, 'ctx>> {
    let PromptParts { io, scan, weights } = parts;
    let weights = *weights;
    let drain = Some(io.context);
    begin_stream(io.schedule, (scan.bank, io.layer), &read, &io.binding.settings().kv)?;
    // High-only is the selected literal Original mixed BF16 policy.
    let prepare_span = prof::span(PStage::MoePrepare, drain);
    let layout = leleka_cuda_driver::SharedExpertLayout { formats, has_low_half: false };
    let mut layer_program = io.program.prepare(read, shared, weights, layout).map_err(driver_error)?;
    drop(prepare_span);
    calibration_dump::dump(io.binding, io.layer, &mut layer_program)?;
    note_routing(io.routing.as_deref_mut(), (io.layer, io.binding), (layer_program.experts(), layer_program.counts()));
    let spans_span = prof::span(PStage::MoeSpans, None);
    let (sources, routed) = scan.collect(layer_program.experts()).map_err(at("collect"))?;
    charge_sources(io.schedule, scan.bank, &sources, || layer_program.metadata_bytes().ok())?;
    drop(spans_span);
    let ring_span = prof::span(PStage::MoeRing, drain);
    let ring = RingOwners { mmq: io.mmq, schedule: io.schedule, layer: io.layer, bank: scan.bank };
    copy_ring(&mut layer_program, ring, &sources, routed).map_err(at("copy_ring"))?;
    drop(ring_span);
    prompt_ring_prefetch::prefetch_next_layer(&layer_program, io.schedule, scan);
    let _span = prof::span(PStage::MoeFinish, drain);
    let block = layer_program.finish(shared).map_err(driver_error)?;
    end_stream_if_last(io)?;
    Ok(block)
}

fn end_stream_if_last(io: &mut PromptIo<'_, '_>) -> Result<()> {
    let last_layer = io.layer.get() + 1 == io.binding.layer_count();
    if last_layer && io.schedule.prompt_stream_active() {
        io.schedule.end_prompt_stream().map_err(driver_error)?;
    }
    Ok(())
}

/// Charge the host metadata the sources and the layer program keep outside the bank.
fn charge_sources(
    schedule: &mut OriginalMmqCopySchedule<'_>,
    bank: &MappedExpertBank<'_>,
    sources: &Vec<Spans>,
    layer_metadata: impl FnOnce() -> Option<usize>,
) -> Result<()> {
    let outside = outside_bytes(bank, sources, layer_metadata)?;
    schedule.retain_host_metadata_charge(outside).map_err(driver_error)
}

/// The copy ring's owners, borrowed beside the live layer program.
struct RingOwners<'a, 'ctx> {
    mmq: &'a mut MmqWorkspace<'ctx>,
    schedule: &'a mut OriginalMmqCopySchedule<'ctx>,
    layer: LayerId,
    bank: &'a Rc<MappedExpertBank<'ctx>>,
}

fn copy_ring<'program, 'arena, 'loan, 'ctx>(
    layer_program: &mut OriginalMoePromptLayer<'program, 'arena, 'loan, 'ctx>,
    ring: RingOwners<'_, 'ctx>,
    sources: &[Spans],
    routed: Option<[MmqFormat; 3]>,
) -> Result<()> {
    let formats = routed.ok_or(Error::IdentityMismatch)?;
    let layer = ring.layer.get() as usize;
    let layer_sources = leleka_cuda_driver::OriginalLayerExpertSources { layer, formats, sources };
    layer_program
        .execute_original_copy_ring(ring.mmq, ring.schedule, Rc::clone(ring.bank), layer_sources)
        .map_err(driver_error)
}

/// The whole chunk's expert stream starts with the first MoE layer.
fn begin_stream<'arena, 'loan, 'ctx>(
    schedule: &mut OriginalMmqCopySchedule<'ctx>,
    (bank, layer): (&Rc<MappedExpertBank<'ctx>>, LayerId),
    read: &OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    kv: &crate::settings::KvSettings,
) -> Result<()> {
    if layer.get() == 0
        && !schedule.prompt_stream_active()
        && let Some((minimum, bytes_per_second)) = prompt_stream_settings(kv)
        && read.rows() >= minimum
        && !bank.pageable()
    {
        schedule.begin_prompt_stream(read, bank, 0, bytes_per_second).map_err(driver_error)?;
        crate::bringup_trace!("DBG prefill stream: begin rows={}", read.rows());
    }
    Ok(())
}

/// Seed capture of one layer's routed rows, in the table of this model's experts per layer.
fn note_routing(
    routing: Option<&mut (Vec<f32>, f32)>,
    (layer, binding): (LayerId, &ModelBinding),
    (experts, counts): (&[u32], &[u32]),
) {
    record_routing(routing, (layer, binding.routed_shape().experts), experts, counts);
}

/// Seed capture: the routed rows per expert are already on the host (grouping read the route IDs); the first layer
/// of a chunk fades the earlier chunks' counts (decay 1: none).
fn record_routing(
    routing: Option<&mut (Vec<f32>, f32)>,
    (layer, stride): (LayerId, usize),
    experts: &[u32],
    counts: &[u32],
) {
    let Some((routing, decay)) = routing else {
        return;
    };
    if layer.get() == 0 && *decay != 1.0 {
        routing.iter_mut().for_each(|v| *v *= *decay);
    }
    for (&expert, &rows) in experts.iter().zip(counts) {
        routing[layer.get() as usize * stride + expert as usize] += rows as f32;
    }
}

fn outside_bytes(
    bank: &MappedExpertBank<'_>,
    sources: &Vec<Spans>,
    layer_metadata: impl FnOnce() -> Option<usize>,
) -> Result<usize> {
    bank.metadata_bytes()
        .checked_add(leleka_cuda_driver::OriginalPromptLeaseIdentity::metadata_bytes())
        .and_then(|n| n.checked_add(sources.capacity().checked_mul(std::mem::size_of::<Spans>())?))
        .and_then(|n| n.checked_add(layer_metadata()?))
        .ok_or(Error::Overflow)
}

impl SpanScan<'_, '_> {
    /// The slot of `expert` of this scan's layer in the admitted-expert bits and the span cache.
    fn bit(&self, expert: u32) -> Option<usize> {
        self.binding.routed_shape().slot(self.layer.get(), expert)
    }
    /// The bank spans of every routed expert, in order, and the one routed format they share.
    fn collect(&mut self, experts: &[u32]) -> Result<(Vec<Spans>, Option<[MmqFormat; 3]>)> {
        let mut sources = Vec::new();
        sources.try_reserve_exact(experts.len()).map_err(|_| Error::InputAllocation)?;
        let mut routed_formats = None;
        for &expert in experts {
            let resolved = self.resolve(expert)?;
            if routed_formats.is_some_and(|previous| previous != resolved.format) {
                return Err(Error::IdentityMismatch);
            }
            routed_formats = Some(resolved.format);
            self.remember(&resolved);
            sources.push(resolved.spans);
        }
        Ok((sources, routed_formats))
    }

    fn resolve(&mut self, expert: u32) -> Result<Resolved> {
        let bound = self.bound_weights(expert).map_err(at("bound_weights"))?;
        let bit = self.bit(expert).ok_or(Error::InvalidExpert)?;
        let admitted = self.finite[bit / 64] >> (bit % 64) & 1 == 1;
        if self.span_cache_on
            && admitted
            && let Some((spans, format)) = self.span_cache.1.get(bit).and_then(Option::as_ref)
        {
            // the same checks the walk below ends with, on the spans it resolved when this expert was admitted
            if !self.bank.eligible(spans) {
                return Err(Error::IdentityMismatch);
            }
            return Ok(Resolved { bit, admitted, spans: spans.clone(), format: *format, cached: true, scanned: false });
        }
        let ((spans, scanned), format) = self.walk(&bound, expert, admitted).map_err(at("walk"))?;
        if bit >= BITS {
            return Err(Error::InvalidExpert);
        }
        if scanned {
            self.finite[bit / 64] |= 1 << (bit % 64);
        }
        Ok(Resolved { bit, admitted, spans, format, cached: false, scanned })
    }

    fn bound_weights(&self, expert: u32) -> Result<MoeExpertWeights> {
        self.binding.moe_expert_weights_leading(self.layer.get(), expert).map_err(binding_error)
    }

    /// Cache the spans of an expert that was admitted before and resolved without a rescan.
    fn remember(&mut self, resolved: &Resolved) {
        if resolved.cached || !self.span_cache_on || !resolved.admitted || resolved.scanned {
            return;
        }
        if self.span_cache.1.is_empty() {
            self.span_cache.1.resize_with(BITS, || None);
        }
        self.span_cache.1[resolved.bit] = Some((resolved.spans.clone(), resolved.format));
    }

    /// These are binding-resolved weights, not a synthetic RouteRow. The expert itself is the actual GPU route's
    /// authenticated ID. Actual retained immutable spans survive the source fence; every later DMA holds the real
    /// bank owner, not this scope.
    fn walk(&self, bound: &MoeExpertWeights, expert: u32, admitted: bool) -> Result<((Spans, bool), [MmqFormat; 3])> {
        let members = [(bound, 0)];
        self.binding.with_moe_routed_source(&members, binding_error, |source| {
            let operation = self.walk_source(source, expert, admitted);
            let finish = source.finish().map_err(binding_error);
            operation.and_then(|value| finish.map(|()| value))
        })
    }

    fn walk_source(
        &self,
        source: &mut MoeRoutedSourceScope<'_, '_>,
        expert: u32,
        admitted: bool,
    ) -> Result<((Spans, bool), [MmqFormat; 3])> {
        let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
        let formats = self.source_formats(source, expert).map_err(at("source_formats"))?;
        let spans = self.walk_spans(source, &roles, admitted).map_err(at("walk_spans"))?;
        if !self.bank.eligible(&spans.0) {
            return Err(Error::IdentityMismatch);
        }
        Ok((spans, formats))
    }

    fn source_formats(&self, source: &mut MoeRoutedSourceScope<'_, '_>, expert: u32) -> Result<[MmqFormat; 3]> {
        source.validate_binding(self.binding).map_err(binding_error)?;
        let keys = source_triplet(source)?;
        if keys.iter().any(|key| key.layer != self.layer.get() || key.expert != Some(expert)) {
            return Err(Error::IdentityMismatch);
        }
        dual_formats(&keys)
    }

    /// The whole finite admission of an expert's immutable bank bytes runs once per bank; later chunks take the
    /// same descriptor/geometry-checked span without the rescan. An expert the copy ring stages through page-locked
    /// host buffers (a pageable bank) is checked by the stager's helpers on the bytes they copy, so the source is
    /// not read twice.
    fn walk_spans(
        &self,
        source: &mut MoeRoutedSourceScope<'_, '_>,
        roles: &[MoeMatrixRole; 3],
        admitted: bool,
    ) -> Result<(Spans, bool)> {
        let located = [
            source.bank_span(0, roles[0]).map_err(binding_error)?,
            source.bank_span(0, roles[1]).map_err(binding_error)?,
            source.bank_span(0, roles[2]).map_err(binding_error)?,
        ];
        if admitted || self.bank.host_staged(&located) {
            return Ok((located, false));
        }
        let mapped = [
            source.mapped_span(0, roles[0]).map_err(binding_error)?,
            source.mapped_span(0, roles[1]).map_err(binding_error)?,
            source.mapped_span(0, roles[2]).map_err(binding_error)?,
        ];
        Ok((mapped, true))
    }
}

fn source_triplet(source: &mut MoeRoutedSourceScope<'_, '_>) -> Result<[MoeWeightDescriptor; 3]> {
    let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
    Ok([
        source.descriptor(0, roles[0]).map_err(binding_error)?,
        source.descriptor(0, roles[1]).map_err(binding_error)?,
        source.descriptor(0, roles[2]).map_err(binding_error)?,
    ])
}

fn dual_formats(keys: &[MoeWeightDescriptor; 3]) -> Result<[MmqFormat; 3]> {
    Ok([
        original_dual_layout(keys[0])?.ok_or(Error::InvalidDimension)?.0,
        original_dual_layout(keys[1])?.ok_or(Error::InvalidDimension)?.0,
        original_dual_layout(keys[2])?.ok_or(Error::InvalidDimension)?.0,
    ])
}

/// Traces the step of the layer that refused and passes the error on.
fn at(site: &'static str) -> impl Fn(Error) -> Error {
    move |error| {
        crate::bringup_trace!("DBG moe layer step {site} err {error:?}");
        error
    }
}
