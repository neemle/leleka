//! Safe actor-side source association; native ownership lives in the leaf crate.
//! Returned bytes are NOT source/current-row/Context/publication certificates.
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, InputBindingError, ModelBinding, MoeMatrixRole, MoeRoutedSourceScope, MoeWeightDescriptor,
};
use leleka_native_cpu_expert::{CpuPool, DownFormat, GateUpFormat, PendingBatch, PreparedJob};
const H: usize = 2560;
const FF: usize = 640;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CpuMissError {
    Source(InputBindingError),
    Identity,
    Shape,
    Unsupported,
    Allocation,
    NonFinite,
    NativeFailure,
}
type Result<T> = std::result::Result<T, CpuMissError>;
pub(crate) struct CpuMissWorkspace {
    binding: BindingIdentity,
    pool: CpuPool,
}
pub(crate) struct PreparedCpuMiss {
    binding: BindingIdentity,
    descriptors: [MoeWeightDescriptor; 3],
    job: PreparedJob,
}
impl PreparedCpuMiss {
    pub(crate) fn owned_bytes(&self) -> Result<usize> {
        self.job
            .owned_bytes()
            .map_err(native_error)?
            .checked_add(std::mem::size_of::<Self>())
            .ok_or(CpuMissError::Allocation)
    }
}
pub(crate) struct CpuMissRows {
    binding: BindingIdentity,
    descriptors: [MoeWeightDescriptor; 3],
    values: Box<[f32]>,
}
impl CpuMissRows {
    pub(crate) fn matches(&self, binding: &ModelBinding, keys: &[MoeWeightDescriptor; 3]) -> bool {
        self.binding.matches(&binding.identity()) && self.descriptors == *keys
    }
    pub(crate) fn values(&self) -> &[f32] {
        &self.values
    }
    pub(crate) fn into_values(self) -> Box<[f32]> {
        self.values
    }
}
impl CpuMissWorkspace {
    pub(crate) fn new(binding: &ModelBinding, workers: i32) -> Result<Self> {
        Ok(Self { binding: binding.identity(), pool: CpuPool::new(workers).map_err(native_error)? })
    }
    pub(crate) fn workers(&self) -> usize {
        self.pool.workers()
    }
    /// Copies only actual source-scoped bytes. Caller explicitly finishes this
    /// scope BEFORE starting GPU callbacks; it cannot send a source/Binding loan.
    pub(crate) fn prepare_scoped(
        &self,
        binding: &ModelBinding,
        source: &mut MoeRoutedSourceScope<'_, '_>,
        member: usize,
        activations: &[&[f32]],
    ) -> Result<PreparedCpuMiss> {
        if !self.binding.matches(&binding.identity()) {
            return Err(CpuMissError::Identity);
        }
        source.validate_binding(binding).map_err(CpuMissError::Source)?;
        if !(1..=leleka_native_cpu_expert::MAX_ROWS).contains(&activations.len()) {
            return Err(CpuMissError::Shape);
        }
        for input in activations {
            if input.len() != H {
                return Err(CpuMissError::Shape);
            }
            if input.iter().any(|x| !x.is_finite()) {
                return Err(CpuMissError::NonFinite);
            }
        }
        let gate = source.descriptor(member, MoeMatrixRole::Gate).map_err(CpuMissError::Source)?;
        let up = source.descriptor(member, MoeMatrixRole::Up).map_err(CpuMissError::Source)?;
        let down = source.descriptor(member, MoeMatrixRole::Down).map_err(CpuMissError::Source)?;
        let (gu, dt) = validate_triplet([gate, up, down])?;
        let gate_bytes = source.block(member, MoeMatrixRole::Gate).map_err(CpuMissError::Source)?.into_bytes();
        let up_bytes = source.block(member, MoeMatrixRole::Up).map_err(CpuMissError::Source)?.into_bytes();
        let down_bytes = source.block(member, MoeMatrixRole::Down).map_err(CpuMissError::Source)?.into_bytes();
        if [gate_bytes.len(), up_bytes.len(), down_bytes.len()] != [gate.bytes, up.bytes, down.bytes] {
            return Err(CpuMissError::Shape);
        }
        let mut input = Vec::new();
        input.try_reserve_exact(activations.len() * H).map_err(|_| CpuMissError::Allocation)?;
        for row in activations {
            input.extend_from_slice(row);
        }
        let job =
            PreparedJob::new(gu, dt, gate_bytes, up_bytes, down_bytes, input.into_boxed_slice(), activations.len())
                .map_err(native_error)?;
        source.validate_binding(binding).map_err(CpuMissError::Source)?;
        Ok(PreparedCpuMiss { binding: binding.identity(), descriptors: [gate, up, down], job })
    }
    /// Single bounded batch; actor metadata never crosses the coordinator thread.
    /// Root must include all preparation peak/live owners in its host admission.
    pub(crate) fn start(&mut self, jobs: Vec<PreparedCpuMiss>, allowance: usize) -> Result<PendingCpuMissBatch<'_>> {
        let count = jobs.len();
        if !(1..=leleka_native_cpu_expert::MAX_JOBS).contains(&count)
            || jobs.capacity() > leleka_native_cpu_expert::MAX_JOBS
        {
            return Err(CpuMissError::Shape);
        }
        let first = jobs[0].descriptors;
        for (i, job) in jobs.iter().enumerate() {
            if !job.binding.matches(&self.binding) {
                return Err(CpuMissError::Identity);
            }
            if job.descriptors[0].layer != first[0].layer
                || job.descriptors[0].raw_kind != first[0].raw_kind
                || job.descriptors[2].raw_kind != first[2].raw_kind
                || jobs[..i].iter().any(|old| old.descriptors[0].expert == job.descriptors[0].expert)
            {
                return Err(CpuMissError::Shape);
            }
        }
        if allowance > leleka_native_cpu_expert::MAX_BATCH_BYTES {
            return Err(CpuMissError::Allocation);
        }
        let mut descriptors = Vec::new();
        descriptors.try_reserve_exact(count).map_err(|_| CpuMissError::Allocation)?;
        let mut native = Vec::new();
        native.try_reserve_exact(count).map_err(|_| CpuMissError::Allocation)?;
        let mut results = Vec::new();
        results.try_reserve_exact(count).map_err(|_| CpuMissError::Allocation)?;
        let metadata = jobs
            .capacity()
            .checked_mul(std::mem::size_of::<PreparedCpuMiss>())
            .and_then(|n| {
                descriptors
                    .capacity()
                    .checked_mul(std::mem::size_of::<[MoeWeightDescriptor; 3]>())
                    .and_then(|m| n.checked_add(m))
            })
            .and_then(|n| {
                results.capacity().checked_mul(std::mem::size_of::<CpuMissRows>()).and_then(|m| n.checked_add(m))
            })
            .ok_or(CpuMissError::Allocation)?;
        let remaining = allowance.checked_sub(metadata).ok_or(CpuMissError::Allocation)?;
        for job in jobs {
            descriptors.push(job.descriptors);
            native.push(job.job);
        }
        let pending = self.pool.start(native, remaining).map_err(native_error)?;
        Ok(PendingCpuMissBatch { native: pending, binding: self.binding.clone(), descriptors, results })
    }
}
pub(crate) struct PendingCpuMissBatch<'pool> {
    native: PendingBatch<'pool>,
    binding: BindingIdentity,
    descriptors: Vec<[MoeWeightDescriptor; 3]>,
    results: Vec<CpuMissRows>,
}
impl PendingCpuMissBatch<'_> {
    /// Waits for genuine completion even on cancellation/error/unwind. Before
    /// any packet admission caller reopens the real source, compares ALL actual
    /// descriptors via matches, finishes, and rechecks current row/Context/epoch.
    pub(crate) fn join(mut self) -> Result<Vec<CpuMissRows>> {
        let rows = self.native.join().map_err(native_error)?;
        if rows.len() != self.descriptors.len() {
            return Err(CpuMissError::NativeFailure);
        }
        for (row, descriptors) in rows.into_iter().zip(self.descriptors) {
            let values = row.into_values();
            if values.len() % H != 0 || !(1..=leleka_native_cpu_expert::MAX_ROWS).contains(&(values.len() / H)) {
                return Err(CpuMissError::Shape);
            }
            if values.iter().any(|x| !x.is_finite()) {
                return Err(CpuMissError::NonFinite);
            }
            self.results.push(CpuMissRows { binding: self.binding.clone(), descriptors, values });
        }
        Ok(self.results)
    }
}
fn native_error(error: leleka_native_cpu_expert::Error) -> CpuMissError {
    use leleka_native_cpu_expert::Error as E;
    match error {
        E::Shape => CpuMissError::Shape,
        E::Unsupported => CpuMissError::Unsupported,
        E::Allocation | E::BudgetExceeded => CpuMissError::Allocation,
        E::NonFinite => CpuMissError::NonFinite,
        E::NativeFailure | E::Closed => CpuMissError::NativeFailure,
    }
}
pub(crate) fn validate_triplet([gate, up, down]: [MoeWeightDescriptor; 3]) -> Result<(GateUpFormat, DownFormat)> {
    if gate.expert.is_none()
        || gate.expert != up.expert
        || gate.expert != down.expert
        || gate.layer != up.layer
        || gate.layer != down.layer
        || gate.role != 0
        || up.role != 1
        || down.role != 2
        || gate.columns != H
        || up.columns != H
        || gate.rows != FF
        || up.rows != FF
        || down.columns != FF
        || down.rows != H
        || gate.raw_kind != up.raw_kind
        || gate.bytes != up.bytes
    {
        return Err(CpuMissError::Shape);
    }
    let (gu, block, bytes) = match gate.raw_kind {
        18 => (GateUpFormat::Iq3Xxs, 256, 98),
        21 => (GateUpFormat::Iq3S, 256, 110),
        22 => (GateUpFormat::Iq2S, 256, 82),
        23 => (GateUpFormat::Iq4Xs, 256, 136),
        42 => (GateUpFormat::Q2_0, 64, 18),
        _ => return Err(CpuMissError::Unsupported),
    };
    let (dt, dblock, dbytes) = match down.raw_kind {
        20 => (DownFormat::Iq4Nl, 32, 18),
        42 => (DownFormat::Q2_0, 64, 18),
        _ => return Err(CpuMissError::Unsupported),
    };
    if gate.bytes != H / block * bytes * FF || down.bytes != FF / dblock * dbytes * H {
        return Err(CpuMissError::Shape);
    }
    Ok((gu, dt))
}

pub(crate) fn runtime_error(error: CpuMissError) -> super::contract::Error {
    use super::contract::{Error, Stage};
    match error {
        CpuMissError::Source(error) => match error {
            InputBindingError::Allocation => Error::InputAllocation,
            InputBindingError::Read | InputBindingError::Busy => Error::InputRead,
            InputBindingError::NonFinite => Error::NonFinite,
            InputBindingError::UnsupportedKind => Error::Unsupported(Stage::Binding),
            _ => Error::InvalidDimension,
        },
        CpuMissError::Identity => Error::IdentityMismatch,
        CpuMissError::Shape => Error::InvalidDimension,
        CpuMissError::Allocation => Error::InputAllocation,
        CpuMissError::NonFinite => Error::NonFinite,
        CpuMissError::Unsupported | CpuMissError::NativeFailure => Error::Unsupported(Stage::Executor),
    }
}
