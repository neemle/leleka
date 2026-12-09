//! Admission rules of the MoE cache: bounded validation of a ranked profile before the driver loads, the room
//! predicate, which descriptors get the padded dual MMQ layout (and the Original prompt formats), triplet shape
//! checks, and `RoutedFiniteOwner`, the guard that proves a routed stage output is finite.

use super::{
    Cell, Context, DeviceBuffer, EncodedWeight, Error, MAIN_LIMIT, MmqFormat, MoeWeightDescriptor, RefCell, Result,
    RoutedFiniteOwner, RoutedFiniteStage, WORKING_RESERVE, cache_profile, driver_error,
};

/// Pure, bounded profile admission before Driver load; no device capability.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) fn validate_ranked_profile(bytes: &[u8]) -> Result<()> {
    cache_profile::RankedProfile::parse(bytes, cache_profile::PROFILE_SHA).map(|_| ())
}

/// Exact production admission predicate; overflow always refuses.
pub(in super::super) fn room_fits(allocated: usize, budget: usize, main_bytes: usize, extra: usize) -> bool {
    allocated.checked_add(extra).and_then(|n| n.checked_add(WORKING_RESERVE)).is_some_and(|n| n <= budget)
        && main_bytes.checked_add(extra).is_some_and(|n| n <= MAIN_LIMIT)
}
pub(in super::super) fn oldest_weight(
    entries: impl Iterator<Item = (MoeWeightDescriptor, u64)>,
) -> Option<MoeWeightDescriptor> {
    entries.min_by_key(|(_, age)| *age).map(|(key, _)| key)
}
impl EncodedWeight<'_> {
    pub(super) fn close(self) -> std::result::Result<(), leleka_cuda_driver::Error> {
        match self {
            Self::Raw(buffer) => buffer.release(),
            Self::Dual(_, owner) => owner.close(),
        }
    }
}
/// Original descriptor remains raw. Only actual routed fixed formats admit a
/// padded dual owner; all shared/other kinds stay on their unchanged native path.
pub(super) fn dual_layout(key: MoeWeightDescriptor) -> Result<Option<(MmqFormat, usize)>> {
    if key.expert.is_none() {
        return Ok(None);
    }
    let Some((format, raw, tail)) = routed_dual_spec(key)? else {
        return Ok(None);
    };
    if key.bytes != raw {
        return Err(Error::InvalidDimension);
    }
    Ok(Some((format, raw + tail)))
}
/// Hidden width and expert feed-forward width the sealed MMQ formats below are laid out for (Flash-Next). The MMQ
/// kernels, their padded owners and the byte constants of the tables are fixed to them: a descriptor of any other
/// geometry (Qwen4: 2048 and 512) has no MMQ layout, so its chunk is declined and takes the non-MMQ prompt path.
const MMQ_SEALED_HIDDEN: usize = 2560;
const MMQ_SEALED_FF: usize = 640;
fn is_gate_up_shape(key: &MoeWeightDescriptor) -> bool {
    matches!(key.role, 0 | 1) && key.rows == MMQ_SEALED_FF && key.columns == MMQ_SEALED_HIDDEN
}
fn is_down_shape(key: &MoeWeightDescriptor) -> bool {
    key.role == 2 && key.rows == MMQ_SEALED_HIDDEN && key.columns == MMQ_SEALED_FF
}
// (format, raw bytes, padded tail bytes) of a routed fixed format with the sealed geometry; `None` for any other.
fn routed_dual_spec(key: MoeWeightDescriptor) -> Result<Option<(MmqFormat, usize, usize)>> {
    let spec = match (key.raw_kind, is_gate_up_shape(&key), is_down_shape(&key)) {
        (18, true, _) => (MmqFormat::Iq3XxsGateUp, 627_200, 0),
        (22, true, _) => (MmqFormat::Iq2SGateUp, 524_800, 0),
        (20, _, true) => (MmqFormat::Iq4NlDown, 921_600, 216),
        (42, _, true) => (MmqFormat::Q2Down, 460_800, 108),
        _ => return Ok(None),
    };
    Ok(Some(spec))
}
/// Literal Original prompt MMQ formats, from actual bound descriptor geometry.
/// This adds no fabricated device view and never expands the ordinary policy.
pub(in crate::qwen_forward) fn original_dual_layout(key: MoeWeightDescriptor) -> Result<Option<(MmqFormat, usize)>> {
    if key.expert.is_none() {
        return Ok(None);
    }
    if is_gate_up_shape(&key) {
        let (format, raw) = match key.raw_kind {
            21 => (MmqFormat::Iq3SGateUp, 704_000),
            23 => (MmqFormat::Iq4XsGateUp, 870_400),
            20 => (MmqFormat::Iq4NlGateUp, 921_600),
            _ => return dual_layout(key),
        };
        if key.bytes != raw {
            return Err(Error::InvalidDimension);
        }
        return Ok(Some((format, raw)));
    }
    dual_layout(key)
}
pub(super) fn original_mmq_triplet(keys: &[MoeWeightDescriptor; 3]) -> Result<bool> {
    let [gate, up, down] = *keys;
    if triplet_roles_mismatch(&gate, &up, &down)
        || triplet_ids_mismatch(&gate, &up, &down)
        || gate.raw_kind != up.raw_kind
    {
        return Err(Error::IdentityMismatch);
    }
    let layouts = [original_dual_layout(gate)?, original_dual_layout(up)?, original_dual_layout(down)?];
    Ok(layouts.iter().all(Option::is_some))
}
fn triplet_roles_mismatch(gate: &MoeWeightDescriptor, up: &MoeWeightDescriptor, down: &MoeWeightDescriptor) -> bool {
    gate.role != 0
        || up.role != 1
        || down.role != 2
        || gate.expert.is_none_or(|e| e >= leleka_cuda_driver::MAX_EXPERTS)
}
fn triplet_ids_mismatch(gate: &MoeWeightDescriptor, up: &MoeWeightDescriptor, down: &MoeWeightDescriptor) -> bool {
    gate.expert != up.expert || gate.expert != down.expert || gate.layer != up.layer || gate.layer != down.layer
}
fn gate_up_geometry_mismatch(gate: &MoeWeightDescriptor, up: &MoeWeightDescriptor) -> bool {
    !is_gate_up_shape(gate)
        || !is_gate_up_shape(up)
        || gate.bytes != 627_200
        || up.bytes != 627_200
}
pub(super) fn integer_iq3_triplet(keys: &[MoeWeightDescriptor; 3]) -> Result<bool> {
    let [gate, up, down] = *keys;
    // Legal other GU formats make the whole layer take actual native execution.
    // No kernel attempt precedes this decision, and no failed MMQ22 is retried.
    if gate.raw_kind != 18 || up.raw_kind != 18 {
        return Ok(false);
    }
    if triplet_roles_mismatch(&gate, &up, &down) || triplet_ids_mismatch(&gate, &up, &down) {
        return Err(Error::InvalidDimension);
    }
    // A geometry the sealed formats are not laid out for declines the chunk, as any other legal format does.
    if !is_gate_up_shape(&gate) {
        return Ok(false);
    }
    if gate_up_geometry_mismatch(&gate, &up) {
        return Err(Error::InvalidDimension);
    }
    // Down20/42 remains the existing explicit candidate's operator. This does
    // not attest native equivalence for Down or the whole layer/model.
    Ok(matches!(dual_layout(down)?, Some((MmqFormat::Iq4NlDown | MmqFormat::Q2Down, _))))
}
impl<'ctx> RoutedFiniteOwner<'ctx> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        let guard = context.routed_stage_finite_guard().map_err(driver_error)?;
        if guard.allocated_bytes() != 4 {
            let _ = guard.close();
            return Err(Error::IdentityMismatch);
        }
        Ok(Self { context, guard: RefCell::new(Some(guard)), failed: Cell::new(false) })
    }
    pub(in crate::qwen_forward) fn matches_context(&self, context: &Context<'_>) -> bool {
        std::ptr::eq(self.context, context)
    }
    pub(in crate::qwen_forward) fn is_failed(&self) -> bool {
        self.failed.get() || self.context.is_poisoned()
    }
    pub(in crate::qwen_forward) fn check_stage(
        &self,
        source: &DeviceBuffer<'_>,
        stage: RoutedFiniteStage,
        columns: usize,
    ) -> Result<()> {
        if self.is_failed() {
            return Err(Error::CudaExecution);
        }
        let mut loan = self.guard.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        let result = loan
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .check_stage(source, stage, columns)
            .map_err(driver_error)
            .and_then(|finite| if finite { Ok(()) } else { Err(Error::NonFinite) });
        if matches!(result, Err(Error::CudaExecution)) || self.context.is_poisoned() {
            self.failed.set(true);
        }
        result
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        let release = self.guard.get_mut().take().map_or(Ok(()), |guard| guard.close().map_err(driver_error));
        if release.is_err() {
            self.failed.set(true);
        }
        if self.is_failed() { Err(Error::CudaExecution) } else { release }
    }
}
impl Drop for RoutedFiniteOwner<'_> {
    fn drop(&mut self) {
        if let Some(guard) = self.guard.get_mut().take()
            && guard.close().is_err()
        {
            self.failed.set(true);
        }
    }
}
