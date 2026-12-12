//! Safe actor-side source association; native ownership lives in the leaf crate.
//! Returned bytes are NOT source/current-row/Context/publication certificates.
use crate::model_binding::weight_binding::{
    BindingIdentity, InputBindingError, ModelBinding, MoeMatrixRole, MoeRoutedSourceScope, MoeWeightDescriptor,
    RoutedShape,
};
use leleka_native_cpu_expert::{
    CpuPool, DownFormat, ExpertBytes, ExpertFormats, GateUpFormat, PendingBatch, PreparedJob,
};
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
    shape: RoutedShape,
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
fn triplet_descriptors(source: &MoeRoutedSourceScope<'_, '_>, member: usize) -> Result<[MoeWeightDescriptor; 3]> {
    let gate = source.descriptor(member, MoeMatrixRole::Gate).map_err(CpuMissError::Source)?;
    let up = source.descriptor(member, MoeMatrixRole::Up).map_err(CpuMissError::Source)?;
    let down = source.descriptor(member, MoeMatrixRole::Down).map_err(CpuMissError::Source)?;
    Ok([gate, up, down])
}
impl CpuMissWorkspace {
    pub(crate) fn new(binding: &ModelBinding, workers: i32) -> Result<Self> {
        let pool = CpuPool::new(workers).map_err(native_error)?;
        Ok(Self { binding: binding.identity(), shape: binding.routed_shape(), pool })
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
        check_activations(self.shape.n, activations)?;
        let [gate, up, down] = triplet_descriptors(source, member)?;
        let (gu, dt) = validate_triplet(self.shape, [gate, up, down])?;
        let [gate_bytes, up_bytes, down_bytes] = read_triplet_bytes(source, member, [gate, up, down])?;
        let input = flatten_activations(self.shape.n, activations)?;
        let formats = ExpertFormats { gu, down: dt };
        let bytes = ExpertBytes { gate: gate_bytes, up: up_bytes, down: down_bytes };
        let job = PreparedJob::new(formats, bytes, input, activations.len()).map_err(native_error)?;
        source.validate_binding(binding).map_err(CpuMissError::Source)?;
        Ok(PreparedCpuMiss { binding: binding.identity(), descriptors: [gate, up, down], job })
    }
    fn check_jobs(&self, jobs: &Vec<PreparedCpuMiss>) -> Result<()> {
        if !(1..=leleka_native_cpu_expert::MAX_JOBS).contains(&jobs.len())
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
        Ok(())
    }
    /// Single bounded batch; actor metadata never crosses the coordinator thread.
    /// Root must include all preparation peak/live owners in its host admission.
    pub(crate) fn start(&mut self, jobs: Vec<PreparedCpuMiss>, allowance: usize) -> Result<PendingCpuMissBatch<'_>> {
        let count = jobs.len();
        self.check_jobs(&jobs)?;
        if allowance > leleka_native_cpu_expert::MAX_BATCH_BYTES {
            return Err(CpuMissError::Allocation);
        }
        let mut descriptors = reserve_vec(count)?;
        let mut native = reserve_vec(count)?;
        let results = reserve_vec(count)?;
        let metadata = batch_metadata(&jobs, &descriptors, &results)?;
        let remaining = allowance.checked_sub(metadata).ok_or(CpuMissError::Allocation)?;
        for job in jobs {
            descriptors.push(job.descriptors);
            native.push(job.job);
        }
        let pending = self.pool.start(native, remaining).map_err(native_error)?;
        let (binding, width) = (self.binding.clone(), self.shape.n);
        Ok(PendingCpuMissBatch { native: pending, binding, width, descriptors, results })
    }
}
pub(crate) struct PendingCpuMissBatch<'pool> {
    native: PendingBatch<'pool>,
    binding: BindingIdentity,
    /// Values of one output row: the model's hidden width.
    width: usize,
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
            let rows = values.len() / self.width;
            if values.len() % self.width != 0 || !(1..=leleka_native_cpu_expert::MAX_ROWS).contains(&rows) {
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
fn triplet_coordinates_match(gate: &MoeWeightDescriptor, up: &MoeWeightDescriptor, down: &MoeWeightDescriptor) -> bool {
    gate.expert.is_some()
        && gate.expert == up.expert
        && gate.expert == down.expert
        && gate.layer == up.layer
        && gate.layer == down.layer
        && gate.role == 0
        && up.role == 1
        && down.role == 2
}
fn triplet_geometry_matches(
    RoutedShape { n, ff, .. }: RoutedShape,
    [gate, up, down]: [&MoeWeightDescriptor; 3],
) -> bool {
    gate.columns == n
        && up.columns == n
        && gate.rows == ff
        && up.rows == ff
        && down.columns == ff
        && down.rows == n
        && gate.raw_kind == up.raw_kind
        && gate.bytes == up.bytes
}
/// The native format, weights per block and bytes per block of a gate/up kind. IQ2_XXS (16) and IQ2_XS (17) have
/// native formats the pool does not admit yet (it answers `Unsupported`); IQ1_M (29) has no native format at all.
fn gate_up_layout(raw_kind: u32) -> Result<(GateUpFormat, usize, usize)> {
    match raw_kind {
        16 => Ok((GateUpFormat::Iq2Xxs, 256, 66)),
        17 => Ok((GateUpFormat::Iq2Xs, 256, 74)),
        18 => Ok((GateUpFormat::Iq3Xxs, 256, 98)),
        21 => Ok((GateUpFormat::Iq3S, 256, 110)),
        22 => Ok((GateUpFormat::Iq2S, 256, 82)),
        23 => Ok((GateUpFormat::Iq4Xs, 256, 136)),
        42 => Ok((GateUpFormat::Q2_0, 64, 18)),
        _ => Err(CpuMissError::Unsupported),
    }
}
/// The native format, weights per block and bytes per block of a down kind. The native crate computes down matrices
/// of IQ4_NL and Q2_0 only: IQ3_XXS (18), IQ3_S (21) and IQ2_S (22), which Qwen4 stores, have no native down format.
fn down_layout(raw_kind: u32) -> Result<(DownFormat, usize, usize)> {
    match raw_kind {
        20 => Ok((DownFormat::Iq4Nl, 32, 18)),
        42 => Ok((DownFormat::Q2_0, 64, 18)),
        _ => Err(CpuMissError::Unsupported),
    }
}
pub(crate) fn validate_triplet(
    shape: RoutedShape,
    [gate, up, down]: [MoeWeightDescriptor; 3],
) -> Result<(GateUpFormat, DownFormat)> {
    if !triplet_coordinates_match(&gate, &up, &down) || !triplet_geometry_matches(shape, [&gate, &up, &down]) {
        return Err(CpuMissError::Shape);
    }
    let (gu, block, bytes) = gate_up_layout(gate.raw_kind)?;
    let (dt, dblock, dbytes) = down_layout(down.raw_kind)?;
    let (n, ff) = (shape.n, shape.ff);
    if gate.bytes != n / block * bytes * ff || down.bytes != ff / dblock * dbytes * n {
        return Err(CpuMissError::Shape);
    }
    Ok((gu, dt))
}
fn check_activations(width: usize, activations: &[&[f32]]) -> Result<()> {
    if !(1..=leleka_native_cpu_expert::MAX_ROWS).contains(&activations.len()) {
        return Err(CpuMissError::Shape);
    }
    for input in activations {
        if input.len() != width {
            return Err(CpuMissError::Shape);
        }
        if input.iter().any(|x| !x.is_finite()) {
            return Err(CpuMissError::NonFinite);
        }
    }
    Ok(())
}
fn read_triplet_bytes(
    source: &mut MoeRoutedSourceScope<'_, '_>,
    member: usize,
    [gate, up, down]: [MoeWeightDescriptor; 3],
) -> Result<[Box<[u8]>; 3]> {
    let gate_bytes = source.block(member, MoeMatrixRole::Gate).map_err(CpuMissError::Source)?.into_bytes();
    let up_bytes = source.block(member, MoeMatrixRole::Up).map_err(CpuMissError::Source)?.into_bytes();
    let down_bytes = source.block(member, MoeMatrixRole::Down).map_err(CpuMissError::Source)?.into_bytes();
    if [gate_bytes.len(), up_bytes.len(), down_bytes.len()] != [gate.bytes, up.bytes, down.bytes] {
        return Err(CpuMissError::Shape);
    }
    Ok([gate_bytes, up_bytes, down_bytes])
}
fn flatten_activations(width: usize, activations: &[&[f32]]) -> Result<Box<[f32]>> {
    let mut input = Vec::new();
    input.try_reserve_exact(activations.len() * width).map_err(|_| CpuMissError::Allocation)?;
    for row in activations {
        input.extend_from_slice(row);
    }
    Ok(input.into_boxed_slice())
}
fn reserve_vec<T>(count: usize) -> Result<Vec<T>> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(count).map_err(|_| CpuMissError::Allocation)?;
    Ok(vec)
}
fn batch_metadata(
    jobs: &Vec<PreparedCpuMiss>,
    descriptors: &Vec<[MoeWeightDescriptor; 3]>,
    results: &Vec<CpuMissRows>,
) -> Result<usize> {
    jobs.capacity()
        .checked_mul(std::mem::size_of::<PreparedCpuMiss>())
        .and_then(|n| {
            descriptors
                .capacity()
                .checked_mul(std::mem::size_of::<[MoeWeightDescriptor; 3]>())
                .and_then(|m| n.checked_add(m))
        })
        .and_then(|n| results.capacity().checked_mul(std::mem::size_of::<CpuMissRows>()).and_then(|m| n.checked_add(m)))
        .ok_or(CpuMissError::Allocation)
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
