//! Binding adapter for the literal Original physical prefill arena.
//! Reuses the one real MMQ/native owners and immutable encoded shared weights;
//! routed experts come from the actual registered retained model bank.
//! This does not fabricate scalar FFN rows or publish a session checkpoint.
use super::*;
use crate::qwen_forward::{contract::LayerId, dense_weight_cache::DenseWeightCache};
use leleka_cuda_driver::{GdnNativeFormat, NativeBatchWorkspace,
    OriginalDeviceBlock, OriginalDeviceGrRead};
use leleka_model_format::qwen4exp::ResidentExpertBankSpan;
use crate::qwen_forward::prefill_profile::{self as prof, Stage as PStage};

/// prefill.cpp `stream_all` order (`begin_prompt_stream`): for chunks of at least `STRATA_PREFILL_STREAM_MIN` rows
/// (default 4096: it copies every expert of every layer, while the per-layer ring copies only the routed ones, about
/// 60% of them at 2048 rows, so a 2048-row chunk is DMA-bound and 20% slower with the stream; ~100% at 8192) over a registered bank every layer's experts are copied by an issuer thread with a bounded copy queue,
/// overlapped with the mixers; the compute path's drains are stream-scoped meanwhile. `LELEKA_PREFILL_STREAM=0`
/// keeps the per-layer copy ring. Measured (docs/prefill-throughput.md, jobs 956-965): 16,000 tokens at chunk 8192
/// +13..27% prefill tok/s over the per-layer ring, identical greedy ids.
fn prompt_stream_settings() -> Option<(usize, f64)> {
    use std::sync::atomic::Ordering;
    let on = match PREFILL_STREAM_OVERRIDE.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => std::env::var("LELEKA_PREFILL_STREAM").map_or(true, |v| v != "0"),
    };
    if !on {
        return None;
    }
    let number = |name: &str, default: usize| std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default);
    Some((number("STRATA_PREFILL_STREAM_MIN", 4096), 45e9))
}
/// Test harness switch for in-process paired A/B (`LELEKA_PREFILL_STREAM_SEQ`): -1 = the environment, 0 off, 1 on.
pub static PREFILL_STREAM_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

fn native_format(key: MoeWeightDescriptor) -> Result<GdnNativeFormat> {
    match key.raw_kind {
        8 => Ok(GdnNativeFormat::Q8_0), 12 => Ok(GdnNativeFormat::Q4K),
        13 => Ok(GdnNativeFormat::Q5K), 14 => Ok(GdnNativeFormat::Q6K),
        20 => Ok(GdnNativeFormat::Iq4Nl), 23 => Ok(GdnNativeFormat::Iq4Xs),
        _ => Err(Error::InvalidDimension),
    }
}


/// `LELEKA_PREFILL_MOE_SPAN_CACHE` (on by default; `0` restores the walk): see `MoeWeightCache::original_span_cache`.
pub(crate) fn span_cache_enabled() -> bool {
    match SPAN_CACHE_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LELEKA_PREFILL_MOE_SPAN_CACHE").map_or(true, |v| v != "0"))
}
static SPAN_CACHE_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
/// Per-arm override for the replay harness: 1 on, 0 off, -1 follow the environment.
pub(crate) fn set_span_cache_override(value: i8) {
    SPAN_CACHE_OVERRIDE.store(value, std::sync::atomic::Ordering::Relaxed);
}

impl<'ctx> MoeWeightCache<'ctx> {
    /// Explicit selected factory: real arena-backed MMQ, with no second
    /// X/weight/GU/H/Q8/Down payload bank or old host-window prefill owner.
    /// The caller loads/adopts the authentic model bank before this boundary.
    /// `mtp_pack_experts`: also upload the pinned MTP pack's expert bank (675 MiB). Only the pack-driven draft (no RT directory) reads it;
    /// see `new_with_mtp_experts`.
    pub(crate) fn new_original_prompt_arena(
        binding: &ModelBinding, context: &'ctx Context<'ctx>, options: leleka_cuda_driver::PrefillLayoutOptions, mtp_pack_experts: bool,
    ) -> Result<Self> {
        let capacity = u32::try_from(options.capacity).map_err(|_|Error::InvalidDimension)?;
        if !(1..=8192).contains(&capacity) || binding.layer_count() != 48 {
            return Err(Error::InvalidDimension);
        }
        crate::bringup_trace!("DBG arena: start capacity={capacity}");
        let (lease, members) = binding.retained_expert_bank_members().map_err(|e|{crate::bringup_trace!("DBG arena members err: {e:?}");binding_error(e)})?;
        crate::bringup_trace!("DBG arena: members ok ({})", members.len());
        let mut workspace = context.native_integer_iq3_mmq_original_formats_workspace()
            .map_err(|e|{crate::bringup_trace!("DBG arena step 1 driver err: {e:?}");driver_error(e)})?;
        if let Err(primary) = workspace.enable_original_expert_group_arena(capacity) {
            let _ = workspace.close();
            return Err(driver_error(primary));
        }
        crate::bringup_trace!("DBG arena: workspace+group arena ok");
        let mut cache = match Self::assemble_mmq_with_mtp_experts(binding, context, workspace, mtp_pack_experts) { Ok(c)=>c, Err(e)=>{crate::bringup_trace!("DBG arena assemble_mmq err: {e:?}");return Err(e)} };
        crate::bringup_trace!("DBG arena: assemble_mmq ok");
        cache.original_prompt_mmq = true;
        cache.mmq_policy = MmqRoutingPolicy::NativeIntegerIq3;
        let result = (|| {
            // Create persistent actual streams/events before model cache fills.
            // Slot count comes from the same options used to carve the arena.
            cache.original_copy_schedule = Some(context.original_mmq_copy_schedule(options.original_ring_slots().map_err(|e|{crate::bringup_trace!("DBG arena step 2 driver err: {e:?}");driver_error(e)})?)
                .map_err(|e|{crate::bringup_trace!("DBG arena step 3 driver err: {e:?}");driver_error(e)})?);
            cache.original_prompt_device = Some(context.original_moe_prompt_device(capacity as usize)
                .map_err(|e|{crate::bringup_trace!("DBG arena step 4 driver err: {e:?}");driver_error(e)})?);
            cache.original_expert_bank = Some(Rc::new(context.mapped_expert_bank(lease, members)
                .map_err(|e|{crate::bringup_trace!("DBG arena step 5 driver err: {e:?}");driver_error(e)})?));
            let schedule = cache.original_copy_schedule.as_ref().ok_or(Error::IdentityMismatch)?;
            let bank = cache.original_expert_bank.as_ref().ok_or(Error::IdentityMismatch)?;
            cache.original_prompt_metadata_bytes = schedule.metadata_bytes().map_err(|e|{crate::bringup_trace!("DBG arena step 6 driver err: {e:?}");driver_error(e)})?
                .checked_add(bank.metadata_bytes()).and_then(|n|n.checked_add(leleka_cuda_driver::OriginalPromptLeaseIdentity::metadata_bytes()))
                .ok_or(Error::Overflow)?;
            if cache.original_prompt_metadata_bytes > 16<<20 {return Err(Error::InputAllocation)}
            crate::bringup_trace!("DBG arena: schedule/device/bank ok");
            cache.room(0).map_err(|e|{crate::bringup_trace!("DBG arena room err: {e:?}");e})?;
            cache.validate(binding, context).map_err(|e|{crate::bringup_trace!("DBG arena validate err: {e:?}");e})
        })();
        if let Err(primary) = result { let _ = cache.close(); return Err(primary); }
        Ok(cache)
    }

    /// Start (`true`: zeroed counts) or stop collecting the prompt chunks' routed rows per (layer, expert).
    pub(in crate::qwen_forward) fn capture_prompt_routing(&mut self, on: bool, decay: f32) {
        self.prompt_routing = on.then(|| (vec![0f32; 48 * 512], decay));
    }
    /// The counts collected since `capture_prompt_routing(true)` (`layer * 512 + expert`), capture off afterwards.
    pub(in crate::qwen_forward) fn take_prompt_routing(&mut self) -> Option<Vec<f32>> {
        self.prompt_routing.take().map(|(counts, _)| counts)
    }

    /// End the prompt chunk's expert stream, if any (idempotent; every forward exit calls it).
    pub(in crate::qwen_forward) fn end_prompt_stream(&mut self) -> Result<()> {
        match self.original_copy_schedule.as_mut() {
            Some(schedule) => schedule.end_prompt_stream().map_err(driver_error),
            None => Ok(()),
        }
    }

    /// The registered retained model bank the prompt path streams from: also the source of the VRAM expert
    /// tier's fills, lent-slot refills, adaptive swaps and PCIe copies.
    pub(crate) fn original_expert_bank(&self) -> Option<Rc<leleka_cuda_driver::MappedExpertBank<'ctx>>> {
        self.original_expert_bank.clone()
    }

    /// The registered gate/up/down spans of routed expert `expert` of `layer` (generate.cpp `srcp->blob(l, e)`:
    /// the bytes of one native expert, in the `native_expert::Format` order the window kernels read).
    pub(crate) fn original_expert_spans(
        &self, binding: &ModelBinding, layer: u32, expert: u32,
    ) -> Result<[ResidentExpertBankSpan; 3]> {
        let bank = self.original_expert_bank.as_ref().ok_or(Error::IdentityMismatch)?;
        if layer >= 48 || expert >= 512 { return Err(Error::InvalidExpert); }
        let selected = std::array::from_fn(|i| (expert + i as u32) % 512);
        let bound = binding.moe_expert_weights(layer, selected).map_err(binding_error)?;
        let members = [(&bound, 0)];
        binding.with_moe_routed_source(&members, binding_error, |source| {
            let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
            let operation = (|| {
                source.validate_binding(binding).map_err(binding_error)?;
                for role in roles {
                    let key = source.descriptor(0, role).map_err(binding_error)?;
                    if key.layer != layer || key.expert != Some(expert) { return Err(Error::IdentityMismatch); }
                }
                let spans = [source.mapped_span(0, roles[0]).map_err(binding_error)?,
                    source.mapped_span(0, roles[1]).map_err(binding_error)?,
                    source.mapped_span(0, roles[2]).map_err(binding_error)?];
                if !bank.eligible(&spans) { return Err(Error::IdentityMismatch); }
                Ok(spans)
            })();
            let finish = source.finish().map_err(binding_error);
            match operation { Err(e) => Err(e), Ok(v) => { finish?; Ok(v) } }
        })
    }

    /// Resolve genuine whole shared G/U/D/scalar buffers before lending any of
    /// them to the device program. Protect all four against cache eviction.
    pub(super) fn original_shared_layer(
        &mut self, binding: &ModelBinding, layer: LayerId,
    ) -> Result<[MoeWeightDescriptor; 4]> {
        let weights = binding.moe_expert_weights(layer.get(), std::array::from_fn(|i| i as u32))
            .map_err(binding_error)?;
        if !weights.matches(&binding.identity(), layer.get()) { return Err(Error::IdentityMismatch); }
        let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
        let keys = [
            binding.moe_weight_descriptor(&weights, MoeExpertSelection::Shared, roles[0]).map_err(binding_error)?,
            binding.moe_weight_descriptor(&weights, MoeExpertSelection::Shared, roles[1]).map_err(binding_error)?,
            binding.moe_weight_descriptor(&weights, MoeExpertSelection::Shared, roles[2]).map_err(binding_error)?,
            binding.moe_shared_scalar_descriptor(&weights).map_err(binding_error)?,
        ];
        crate::qwen_forward::shared_expert_workspace::validate_descriptors(&keys)?;
        if keys.iter().any(|key| key.layer != layer.get()) { return Err(Error::IdentityMismatch); }
        for (i, key) in keys.iter().enumerate() {
            let _ = self.main_entry_protected(*key, &keys, || {
                if i == 3 { binding.moe_shared_scalar(&weights).map_err(binding_error) }
                else { Ok(binding.moe_expert_block(&weights, MoeExpertSelection::Shared,
                    roles[i], 0, key.rows).map_err(binding_error)?.into_bytes()) }
            })?;
        }
        self.room_protected(0, &keys)?;
        Ok(keys)
    }

    /// Genuine device FFN read -> router/shared -> ascending groups of16 ->
    /// weighted combine, preserving the affine arena loan through final drain.
    /// The outer PromptDeviceRead authenticates every chronological session row
    /// before this call and performs the following GR injection itself.
    pub(in crate::qwen_forward) fn original_prompt_moe<'arena, 'loan>(
        &mut self, binding: &ModelBinding, dense: &DenseWeightCache<'ctx>,
        layer: LayerId, read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        shared: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<OriginalDeviceBlock<'arena, 'loan, 'ctx>> {
        self.validate(binding, self.context)?;
        if !self.original_prompt_mmq || self.original_prompt_device.is_none()
            || self.original_expert_bank.is_none() { return Err(Error::IdentityMismatch); }
        let retained = dense.retained_context(binding, self.context)?;
        if !std::ptr::eq(retained, self.context) { return Err(Error::IdentityMismatch); }
        let keys = self.original_shared_layer(binding, layer)?;
        let formats = [native_format(keys[0])?, native_format(keys[1])?, native_format(keys[2])?];
        let router = dense.router(binding, layer.get())?;
        let main = &self.main;
        let raw = |i: usize| -> Result<&DeviceBuffer<'ctx>> {
            let entry = main.get(&keys[i]).ok_or(Error::IdentityMismatch)?;
            if entry.charged_bytes != keys[i].bytes { return Err(Error::IdentityMismatch); }
            match &entry.weight { EncodedWeight::Raw(b) => Ok(b), _ => Err(Error::IdentityMismatch) }
        };
        let weights = [router, raw(3)?, raw(0)?, raw(1)?, raw(2)?];
        let bank = Rc::clone(self.original_expert_bank.as_ref().ok_or(Error::IdentityMismatch)?);
        let program = self.original_prompt_device.as_mut().ok_or(Error::IdentityMismatch)?;
        let mmq = self.mmq_workspace.as_mut().ok_or(Error::IdentityMismatch)?;
        let schedule = self.original_copy_schedule.as_mut().ok_or(Error::IdentityMismatch)?;
        let finite = &mut self.original_finite_experts;
        let span_cache = &mut self.original_span_cache;
        let span_cache_on = span_cache_enabled();
        if span_cache_on && span_cache.0 != Rc::as_ptr(&bank) as usize {
            *span_cache = (Rc::as_ptr(&bank) as usize, Vec::new());
        }
        schedule.validate_context(self.context).map_err(driver_error)?;
        let context = self.context;
        let drain = Some(context as &dyn prof::Drain);
        let last_layer = layer.get() + 1 == binding.layer_count();
        let result = (|| {
            if layer.get() == 0 && !schedule.prompt_stream_active()
                && let Some((minimum, bytes_per_second)) = prompt_stream_settings()
                && read.rows() >= minimum && !bank.pageable()
            {
                // the whole chunk's expert stream starts with the first MoE layer
                schedule.begin_prompt_stream(&read, &bank, 0, bytes_per_second).map_err(driver_error)?;
                crate::bringup_trace!("DBG prefill stream: begin rows={}", read.rows());
            }
            // High-only is the selected literal Original mixed BF16 policy.
            let prepare_span = prof::span(PStage::MoePrepare, drain);
            let mut layer_program = program.prepare(read, shared, weights, formats, false)
                .map_err(driver_error)?;
            drop(prepare_span);
            if let Some((routing, decay)) = self.prompt_routing.as_mut() {
                // seed capture: the routed rows per expert are already on the host (grouping read the route IDs);
                // the first layer of a chunk fades the earlier chunks' counts (decay 1: none)
                if layer.get() == 0 && *decay != 1.0 {
                    routing.iter_mut().for_each(|v| *v *= *decay);
                }
                for (&expert, &rows) in layer_program.experts().iter().zip(layer_program.counts()) {
                    routing[layer.get() as usize * 512 + expert as usize] += rows as f32;
                }
            }
            let spans_span = prof::span(PStage::MoeSpans, None);
            let mut sources: Vec<[ResidentExpertBankSpan; 3]> = Vec::new();
            sources.try_reserve_exact(layer_program.experts().len()).map_err(|_| Error::InputAllocation)?;
            let mut routed_formats = None;
            for &expert in layer_program.experts() {
                // These are binding-resolved weights, not a synthetic RouteRow.
                // The expert itself is the actual GPU route's authenticated ID.
                let selected = std::array::from_fn(|i| (expert + i as u32) % 512);
                let bound = binding.moe_expert_weights(layer.get(), selected).map_err(binding_error)?;
                let members = [(&bound, 0)];
                let bit = layer.get() as usize * 512 + expert as usize;
                let admitted = bit < 48 * 512 && finite[bit / 64] >> (bit % 64) & 1 == 1;
                if span_cache_on && admitted
                    && let Some((spans, format)) = span_cache.1.get(bit).and_then(Option::as_ref)
                {
                    // the same checks the walk below ends with, on the spans it resolved when this expert was admitted
                    if !bank.eligible(spans) { return Err(Error::IdentityMismatch); }
                    if routed_formats.is_some_and(|previous| previous != *format) { return Err(Error::IdentityMismatch); }
                    routed_formats = Some(*format);
                    sources.push(spans.clone());
                    continue;
                }
                let ((span, scanned), format) = binding.with_moe_routed_source(&members, binding_error, |source| {
                    let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
                    let operation = (|| {
                        source.validate_binding(binding).map_err(binding_error)?;
                        let keys = [source.descriptor(0, roles[0]).map_err(binding_error)?,
                            source.descriptor(0, roles[1]).map_err(binding_error)?,
                            source.descriptor(0, roles[2]).map_err(binding_error)?];
                        if keys.iter().any(|key| key.layer != layer.get() || key.expert != Some(expert)) {
                            return Err(Error::IdentityMismatch);
                        }
                        let formats = [original_dual_layout(keys[0])?.ok_or(Error::InvalidDimension)?.0,
                            original_dual_layout(keys[1])?.ok_or(Error::InvalidDimension)?.0,
                            original_dual_layout(keys[2])?.ok_or(Error::InvalidDimension)?.0];
                        // The whole finite admission of an expert's immutable bank bytes runs once per bank;
                        // later chunks take the same descriptor/geometry-checked span without the rescan. An expert
                        // the copy ring stages through page-locked host buffers (a pageable bank) is checked by the
                        // stager's helpers on the bytes they copy, so the source is not read twice.
                        let located = [source.bank_span(0, roles[0]).map_err(binding_error)?,
                            source.bank_span(0, roles[1]).map_err(binding_error)?,
                            source.bank_span(0, roles[2]).map_err(binding_error)?];
                        let (spans, scanned) = if admitted || bank.host_staged(&located) { (located, false) } else {
                            ([source.mapped_span(0, roles[0]).map_err(binding_error)?,
                                source.mapped_span(0, roles[1]).map_err(binding_error)?,
                                source.mapped_span(0, roles[2]).map_err(binding_error)?], true)
                        };
                        if !bank.eligible(&spans) { return Err(Error::IdentityMismatch); }
                        Ok(((spans, scanned), formats))
                    })();
                    // Actual retained immutable spans survive this source fence;
                    // every later DMA holds the real bank owner, not this scope.
                    let finish = source.finish().map_err(binding_error);
                    match operation { Err(e) => Err(e), Ok(v) => { finish?; Ok(v) } }
                })?;
                if bit >= 48 * 512 { return Err(Error::InvalidExpert); }
                if scanned { finite[bit / 64] |= 1 << (bit % 64); }
                if routed_formats.is_some_and(|previous| previous != format) { return Err(Error::IdentityMismatch); }
                routed_formats = Some(format);
                if span_cache_on && admitted && !scanned {
                    if span_cache.1.is_empty() { span_cache.1.resize_with(48 * 512, || None); }
                    span_cache.1[bit] = Some((span.clone(), format));
                }
                sources.push(span);
            }
            let outside = bank.metadata_bytes().checked_add(leleka_cuda_driver::OriginalPromptLeaseIdentity::metadata_bytes())
                .and_then(|n|n.checked_add(sources.capacity().checked_mul(std::mem::size_of::<[ResidentExpertBankSpan;3]>())?))
                .and_then(|n|n.checked_add(layer_program.metadata_bytes().ok()?)).ok_or(Error::Overflow)?;
            schedule.retain_host_metadata_charge(outside).map_err(driver_error)?;
            drop(spans_span);
            let ring_span = prof::span(PStage::MoeRing, drain);
            layer_program.execute_original_copy_ring(mmq, schedule, layer.get() as usize, Rc::clone(&bank),
                routed_formats.ok_or(Error::IdentityMismatch)?, &sources).map_err(driver_error)?;
            drop(ring_span);
            let _span = prof::span(PStage::MoeFinish, drain);
            let block = layer_program.finish(shared).map_err(driver_error)?;
            if last_layer && schedule.prompt_stream_active() {
                schedule.end_prompt_stream().map_err(driver_error)?;
            }
            Ok(block)
        })();
        if result.is_err() {
            // the stream never outlives a failed layer
            let _ = schedule.end_prompt_stream();
        }
        if self.context.is_poisoned() || matches!(result, Err(Error::CudaExecution)) { self.failed.set(true); }
        result
    }
}
