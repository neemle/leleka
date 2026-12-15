//! Source descriptors and reads of routed experts: model-metadata and finite-weight admission, and the scope's
//! descriptor, block, bank-span and mapped-span reads over the retained artifact owners.

use super::{
    BindingIdentity, E, InputResult, LayerRole, Matrix, ModelBinding, MoeExpertBlock, MoeExpertSelection,
    MoeExpertWeights, MoeMatrixRole, MoeRoutedSourceScope, MoeWeightDescriptor, RoutedShape, descriptor,
    encoded_finite, index,
};
use leleka_model_format::qwen4exp::TRELLIS_EXPERT_KIND;

/// The model metadata states the shape the model was bound under.
pub(super) fn check_moe_metadata(
    shape: RoutedShape,
    artifact: &leleka_model_format::qwen4exp::Qwen4ExpArtifact,
) -> InputResult<()> {
    let t = artifact.topology();
    if t.embedding_length() != shape.n as u32
        || t.expert_count() != shape.experts as u32
        || t.expert_used_count() != shape.selected as u32
        || t.expert_feed_forward_length() != shape.ff as u32
        || t.expert_shared_feed_forward_length() != shape.ff as u32
    {
        return Err(E::Metadata);
    }
    Ok(())
}
/// The finite admission of every row of an encoded matrix: the proven encoded validators when `encoded_proven`
/// and the format has one, the original decoder otherwise. `shape` is (row bytes, raw kind, columns).
pub(super) fn validate_rows_finite(
    bytes: &[u8],
    (row_bytes, raw_kind, columns): (usize, u32, usize),
    encoded_proven: bool,
) -> InputResult<()> {
    if encoded_proven && matches!(raw_kind, 8 | 16 | 17 | 18 | 21 | 22 | 23 | 20 | 42 | 29 | TRELLIS_EXPERT_KIND) {
        // the scale scan of the whole matrix at once (the prompt path admits every routed expert through here)
        return encoded_finite::validate_rows(raw_kind, bytes, (row_bytes, columns));
    }
    for row in bytes.chunks_exact(row_bytes) {
        let _finite = super::super::decode::row(raw_kind, row, columns)?;
    }
    Ok(())
}
/// The expert a selection names; `None` for the shared matrices.
pub(super) fn selected_expert(weights: &MoeExpertWeights, selection: MoeExpertSelection) -> Option<u32> {
    match selection {
        MoeExpertSelection::Routed { slot } => Some(weights.selected[slot]),
        MoeExpertSelection::Shared => None,
    }
}
/// The bound tensor of a matrix has the kind, shape and extent the matrix was admitted with.
pub(super) fn check_matrix_tensor(
    shape: RoutedShape,
    artifact: &leleka_model_format::qwen4exp::Qwen4ExpArtifact,
    (matrix, flags): (&Matrix, (bool, bool)),
) -> InputResult<()> {
    let tensor = artifact.tensor(matrix.role).map_err(|_| E::Geometry)?;
    let checked = descriptor(shape, (tensor.kind(), tensor.dimensions(), tensor.byte_length()), flags)?;
    if tensor.shard() != 0 || tensor.kind() != matrix.raw_kind || checked != (matrix.kind, matrix.row_bytes) {
        return Err(E::Geometry);
    }
    Ok(())
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn routed_source_descriptor(
    (shape, binding): (RoutedShape, &BindingIdentity),
    weights: &MoeExpertWeights,
    slot: usize,
    role: MoeMatrixRole,
    tensor: &leleka_model_format::qwen4exp::ResolvedTensor,
) -> InputResult<MoeWeightDescriptor> {
    if !weights.matches(binding, weights.layer) {
        return Err(E::Metadata);
    }
    let matrix = weights.matrix(MoeExpertSelection::Routed { slot }, role)?;
    let expert = *weights.selected.get(slot).ok_or(E::Range)?;
    let flags = (true, role == MoeMatrixRole::Down);
    let checked = descriptor(shape, (tensor.kind(), tensor.dimensions(), tensor.byte_length()), flags)?;
    if tensor.shard() != 0 || tensor.kind() != matrix.raw_kind || checked != (matrix.kind, matrix.row_bytes) {
        return Err(E::Geometry);
    }
    Ok(MoeWeightDescriptor {
        layer: weights.layer,
        expert: Some(expert),
        role: index(role) as u8,
        raw_kind: matrix.raw_kind,
        columns: matrix.columns,
        rows: matrix.rows,
        bytes: matrix.rows.checked_mul(matrix.row_bytes).ok_or(E::Geometry)?,
    })
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn routed_source_role(role: MoeMatrixRole) -> LayerRole {
    match role {
        MoeMatrixRole::Gate => LayerRole::FfnGateExperts,
        MoeMatrixRole::Up => LayerRole::FfnUpExperts,
        MoeMatrixRole::Down => LayerRole::FfnDownExperts,
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl MoeRoutedSourceScope<'_, '_> {
    pub(crate) fn validate_binding(&self, binding: &ModelBinding) -> InputResult<()> {
        if !self.binding.identity().matches(&binding.identity()) || self.source.is_none() {
            return Err(E::Metadata);
        }
        Ok(())
    }
    pub(crate) fn descriptor(&self, member: usize, role: MoeMatrixRole) -> InputResult<MoeWeightDescriptor> {
        let (weights, slot) = *self.members.get(member).ok_or(E::Range)?;
        if weights.layer != self.layer || weights.selected.get(slot) != Some(&self.expert) {
            return Err(E::Metadata);
        }
        let tensor = self.source.as_ref().ok_or(E::Read)?.tensor(routed_source_role(role)).map_err(|_| E::Geometry)?;
        let shape = self.binding.routed_shape();
        let key = routed_source_descriptor((shape, &self.binding.identity()), weights, slot, role, tensor)?;
        self.source.as_ref().ok_or(E::Read)?.validate_descriptor(routed_source_role(role)).map_err(|_| E::Read)?;
        Ok(key)
    }
    /// Actual fixed-expert full encoded matrix, including original finite
    /// admission. The cold reader never reenters ModelBinding's RefCell.
    pub(crate) fn block(&mut self, member: usize, role: MoeMatrixRole) -> InputResult<MoeExpertBlock> {
        let key = self.descriptor(member, role)?;
        let (weights, slot) = self.members[member];
        let matrix = weights.matrix(MoeExpertSelection::Routed { slot }, role)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(key.bytes).map_err(|_| E::Allocation)?;
        bytes.resize(key.bytes, 0);
        let bytes = self
            .source
            .as_mut()
            .ok_or(E::Read)?
            .read_matrix_owned(routed_source_role(role), bytes.into_boxed_slice())
            .map_err(|_| E::Read)?;
        if bytes.len() != key.bytes {
            return Err(E::Read);
        }
        validate_rows_finite(&bytes, (matrix.row_bytes, matrix.raw_kind, matrix.columns), true)?;
        Ok(MoeExpertBlock { kind: matrix.kind, columns: matrix.columns, rows: matrix.rows, bytes })
    }
    pub(crate) fn bank_span(
        &self,
        member: usize,
        role: MoeMatrixRole,
    ) -> InputResult<leleka_model_format::qwen4exp::ResidentExpertBankSpan> {
        let key = self.descriptor(member, role)?;
        let span =
            self.source.as_ref().ok_or(E::Read)?.resident_matrix_span(routed_source_role(role)).map_err(|_| E::Read)?;
        if span.bytes().len() != key.bytes
            || span.raw_kind() != key.raw_kind
            || span.expert() != key.expert.ok_or(E::Metadata)?
        {
            return Err(E::Geometry);
        }
        Ok(span)
    }
    /// Validate the whole actual encoded matrix in place. Addressability is
    /// never a finite certificate: every staged role retains original order.
    pub(crate) fn mapped_span(
        &self,
        member: usize,
        role: MoeMatrixRole,
    ) -> InputResult<leleka_model_format::qwen4exp::ResidentExpertBankSpan> {
        let key = self.descriptor(member, role)?;
        let (weights, slot) = self.members[member];
        let matrix = weights.matrix(MoeExpertSelection::Routed { slot }, role)?;
        let span = self.bank_span(member, role)?;
        if span.bytes().len() != key.bytes
            || span.raw_kind() != key.raw_kind
            || span.expert() != key.expert.ok_or(E::Metadata)?
        {
            return Err(E::Geometry);
        }
        validate_rows_finite(span.bytes(), (matrix.row_bytes, matrix.raw_kind, matrix.columns), true)?;
        Ok(span)
    }
    /// Required explicitly after the last private consumer and before accepting
    /// group outputs. Success consumes the source loan; no subsequent use/reset.
    pub(crate) fn finish(&mut self) -> InputResult<()> {
        self.finished = false;
        let source = self.source.take().ok_or(E::Read)?;
        let result = source.finish().map_err(|_| E::Read);
        self.finished = result.is_ok();
        result
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl ModelBinding {
    /// Only a source fence, not a Context/row/session certificate. The future
    /// caller MUST validate actual current group rows/epoch/Context before this
    /// callback and again before accepting its private result after finish.
    pub(crate) fn with_moe_routed_source<T, F>(
        &self,
        members: &[(&MoeExpertWeights, usize)],
        map_source_error: impl Fn(E) -> F,
        execute: impl FnOnce(&mut MoeRoutedSourceScope<'_, '_>) -> std::result::Result<T, F>,
    ) -> std::result::Result<T, F> {
        if !(1..=64).contains(&members.len()) {
            return Err(map_source_error(E::Range));
        }
        let (first, first_slot) = members[0];
        if !first.matches(&self.identity(), first.layer) {
            return Err(map_source_error(E::Metadata));
        }
        let expert = *first.selected.get(first_slot).ok_or(E::Range).map_err(&map_source_error)?;
        if expert >= self.routed_shape().experts as u32 {
            return Err(map_source_error(E::Range));
        }
        self.check_members_select(members, first.layer, expert).map_err(&map_source_error)?;
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| map_source_error(E::Busy))?;
        // Preserve first Gate geometry BEFORE the first same-FD observation.
        let source = self.open_routed_source(&mut artifact, (first, first_slot), expert, &map_source_error)?;
        run_routed_scope(self, members, (first.layer, expert, source), map_source_error, execute)
    }
    /// Every member is of `layer` and selects `expert` in its slot.
    fn check_members_select(&self, members: &[(&MoeExpertWeights, usize)], layer: u32, expert: u32) -> InputResult<()> {
        for (weights, slot) in members {
            if !weights.matches(&self.identity(), layer) {
                return Err(E::Metadata);
            }
            let selected = weights.selected.get(*slot).ok_or(E::Range)?;
            if *selected != expert {
                return Err(E::Metadata);
            }
        }
        Ok(())
    }
    /// Check the first Gate geometry, then begin the routed source of `expert` on the artifact.
    pub(super) fn open_routed_source<'a, F>(
        &self,
        artifact: &'a mut leleka_model_format::qwen4exp::Qwen4ExpArtifact,
        (first, first_slot): (&MoeExpertWeights, usize),
        expert: u32,
        map_source_error: &impl Fn(E) -> F,
    ) -> std::result::Result<leleka_model_format::qwen4exp::RoutedMoeSourceScope<'a>, F> {
        let first_role = first
            .matrix(MoeExpertSelection::Routed { slot: first_slot }, MoeMatrixRole::Gate)
            .map_err(map_source_error)?
            .role;
        routed_source_descriptor(
            (self.routed_shape(), &self.identity()),
            first,
            first_slot,
            MoeMatrixRole::Gate,
            artifact.tensor(first_role).map_err(|_| map_source_error(E::Geometry))?,
        )
        .map_err(map_source_error)?;
        artifact.begin_routed_moe_source(first.layer, expert).map_err(|_| map_source_error(E::Read))
    }
}
/// Run `execute` in a scope over the opened source. Always attempt the final same-FD observation on callback
/// errors and on a missing explicit finish; an existing callback primary error is preserved.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn run_routed_scope<'s, 'g, T, F>(
    binding: &'g ModelBinding,
    members: &'g [(&'g MoeExpertWeights, usize)],
    (layer, expert, source): (u32, u32, leleka_model_format::qwen4exp::RoutedMoeSourceScope<'s>),
    map_source_error: impl Fn(E) -> F,
    execute: impl FnOnce(&mut MoeRoutedSourceScope<'s, 'g>) -> std::result::Result<T, F>,
) -> std::result::Result<T, F> {
    let mut scope = MoeRoutedSourceScope { binding, members, expert, layer, source: Some(source), finished: false };
    let result = execute(&mut scope);
    let explicitly_finished = scope.finished;
    let cleanup = if scope.source.is_some() {
        scope.finish()
    } else if scope.finished {
        Ok(())
    } else {
        Err(E::Read)
    };
    match result {
        Err(primary) => Err(primary),
        Ok(value) if explicitly_finished => cleanup.map(|()| value).map_err(&map_source_error),
        Ok(_) => {
            cleanup.map_err(&map_source_error)?;
            Err(map_source_error(E::Read))
        }
    }
}
