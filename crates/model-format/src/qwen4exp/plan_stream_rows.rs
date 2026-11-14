//! Whole-matrix streaming plan: a span of more than 64 rows is admitted only as one complete, known matrix
//! shape (table of role shapes), plus the byte-span arithmetic; also the scoped routed-MoE source loan for one expert.

use super::{
    BindingError, GlobalRole, LayerRole, ResidentExpertBankSpan, ResolvedTensor, RoutedMoeSourceScope, TensorRole, io,
    plan_row, plan_rows,
};

/// (columns, rows, routed) of the one complete matrix a role may stream whole.
type MatrixShape = (u64, u64, bool);

/// Layer roles that stream as one whole matrix, by shape: (roles, columns, rows, routed per expert).
const LAYER_MATRIX_SHAPES: &[(&[LayerRole], u64, u64, bool)] = &[
    (&[LayerRole::FfnGateExperts, LayerRole::FfnUpExperts], 2560, 640, true),
    (&[LayerRole::FfnDownExperts], 640, 2560, true),
    (&[LayerRole::FfnGateShared, LayerRole::FfnUpShared], 2560, 640, false),
    (&[LayerRole::FfnDownShared], 640, 2560, false),
    (&[LayerRole::AttnQkv], 2560, 10240, false),
    (&[LayerRole::AttnGate], 2560, 6144, false),
    (&[LayerRole::SsmConv1d], 4, 10240, false),
    (&[LayerRole::SsmOut, LayerRole::AttnOutput], 6144, 2560, false),
    (&[LayerRole::AttnQ], 2560, 12288, false),
    (&[LayerRole::AttnK, LayerRole::AttnV, LayerRole::IndexerQProj, LayerRole::FfnGateInp], 2560, 512, false),
    (&[LayerRole::IndexerKProj], 2560, 128, false),
    (&[LayerRole::HcAttnDown, LayerRole::HcFfnDown], 10240, 320, false),
    (&[LayerRole::HcAttnUp, LayerRole::HcFfnUp], 320, 10240, false),
];

/// The shape of the whole matrix a role may stream, if it has one.
fn matrix_shape(tensor: &ResolvedTensor, role: TensorRole) -> Option<MatrixShape> {
    match role {
        TensorRole::Layer { layer, role } => layer_matrix_shape(layer, role, tensor.kind),
        TensorRole::Global(role) => global_matrix_shape(role),
    }
}

fn layer_matrix_shape(layer: u8, role: LayerRole, kind: u32) -> Option<MatrixShape> {
    let ple = match (layer, role, kind) {
        (1, LayerRole::PleKey, 30) => Some((2560, 10240, false)),
        (1, LayerRole::PleValue, 30) => Some((2560, 2560, false)),
        (1, LayerRole::PleConv1d, 1) => Some((4, 10240, false)),
        _ => None,
    };
    ple.or_else(|| {
        LAYER_MATRIX_SHAPES
            .iter()
            .find(|entry| entry.0.contains(&role))
            .map(|&(_, columns, rows, routed)| (columns, rows, routed))
    })
}

fn global_matrix_shape(role: GlobalRole) -> Option<MatrixShape> {
    match role {
        GlobalRole::OutputHcDown => Some((10240, 320, false)),
        GlobalRole::OutputHcUp => Some((320, 10240, false)),
        // The complete vocabulary-major head / embedding table: the native head and embedding owners
        // (`generate.cpp` NativeHead / embedding upload) read each as ONE whole-tensor stream.
        GlobalRole::Output | GlobalRole::TokenEmbedding => Some((2560, 248320, false)),
        _ => None,
    }
}

/// Larger spans are restricted to one complete, source-defined matrix.
/// Other roles and partial ranges retain the existing 64-row admission.
pub(super) fn plan_stream_rows(
    tensor: &ResolvedTensor,
    role: TensorRole,
    first: u64,
    count: u64,
    expert: Option<u64>,
) -> Result<(u64, u64), BindingError> {
    if count <= 64 {
        return plan_rows(tensor, first, count, expert);
    }
    let (columns, rows, routed) = matrix_shape(tensor, role).ok_or(BindingError::Range("row_count"))?;
    let expected = [columns, rows, 512];
    let rank = if routed { 3 } else { 2 };
    if first != 0 || count != rows || expert.is_some() != routed || tensor.dimensions != expected[..rank] {
        return Err(BindingError::Range("row_count"));
    }
    plan_row_span(tensor, first, count, expert)
}

pub(super) fn plan_row_span(
    tensor: &ResolvedTensor,
    first: u64,
    count: u64,
    expert: Option<u64>,
) -> Result<(u64, u64), BindingError> {
    let end_row = first.checked_add(count).ok_or(BindingError::Range("row_index"))?;
    let (offset, row_bytes) = plan_row(tensor, first, expert)?;
    let (last_offset, last_bytes) = plan_row(tensor, end_row - 1, expert)?;
    let bytes = row_bytes.checked_mul(count).ok_or(BindingError::Range("byte_count"))?;
    let end = offset.checked_add(bytes).ok_or(BindingError::Range("row_offset"))?;
    if last_bytes != row_bytes || last_offset.checked_add(last_bytes) != Some(end) || end > tensor.byte_length {
        return Err(BindingError::Range("tensor_bounds"));
    }
    if tensor.absolute_start.checked_add(end).is_none_or(|absolute_end| absolute_end > tensor.file_size) {
        return Err(BindingError::Range("file_bounds"));
    }
    Ok((offset, bytes))
}
impl RoutedMoeSourceScope<'_> {
    /// Point the same loan at another expert of its layer: a group fence (one source observation at
    /// begin and one at finish) covering every expert of a layer group. Every request after this still
    /// rechecks its exact indexed tensor, as before.
    pub fn retarget(&mut self, expert: u32) -> Result<(), BindingError> {
        if expert >= self.expert_count {
            return Err(BindingError::Range("routed_moe_source"));
        }
        self.expert = expert;
        Ok(())
    }
    pub(super) fn role(&self, role: LayerRole) -> Result<TensorRole, BindingError> {
        if !matches!(role, LayerRole::FfnGateExperts | LayerRole::FfnUpExperts | LayerRole::FfnDownExperts) {
            return Err(BindingError::Role("routed_moe_source"));
        }
        Ok(TensorRole::Layer { layer: self.layer, role })
    }
    /// Every request rechecks its exact immutable indexed tensor and empty-span
    /// extent. Source length observations belong to begin/explicit finish.
    pub fn tensor(&self, role: LayerRole) -> Result<&ResolvedTensor, BindingError> {
        let tensor = self.roles.get(&self.role(role)?).ok_or(BindingError::Role("not_present"))?;
        if tensor.shard != 0 {
            return Err(BindingError::Geometry("routed_moe_source_shard"));
        }
        Ok(tensor)
    }
    pub fn validate_descriptor(&self, role: LayerRole) -> Result<(), BindingError> {
        let tensor = self.tensor(role)?;
        self.source.validate_tensor(tensor.tensor_number).map_err(BindingError::Io)
    }
    /// One complete actual matrix of this source's fixed expert only.
    pub fn stream_matrix(
        &mut self,
        role: LayerRole,
        consume: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), BindingError> {
        let tensor_role = self.role(role)?;
        let tensor = self.roles.get(&tensor_role).ok_or(BindingError::Role("not_present"))?;
        if tensor.shard != 0 {
            return Err(BindingError::Geometry("routed_moe_source_shard"));
        }
        let rows = if role == LayerRole::FfnDownExperts { 2560 } else { 640 };
        let range = plan_stream_rows(tensor, tensor_role, 0, rows, Some(u64::from(self.expert)))?;
        self.source.stream_tensor(tensor.tensor_number, range.0, range.1, consume).map_err(BindingError::Io)
    }
    /// Whole fixed-expert span into its initialized final owner, retaining the
    /// same real source loan and full original stream bounds/size observations.
    pub fn read_matrix_owned(&mut self, role: LayerRole, bytes: Box<[u8]>) -> Result<Box<[u8]>, BindingError> {
        let tensor_role = self.role(role)?;
        let tensor = self.roles.get(&tensor_role).ok_or(BindingError::Role("not_present"))?;
        if tensor.shard != 0 {
            return Err(BindingError::Geometry("routed_moe_source_shard"));
        }
        let rows = if role == LayerRole::FfnDownExperts { 2560 } else { 640 };
        let range = plan_stream_rows(tensor, tensor_role, 0, rows, Some(u64::from(self.expert)))?;
        if range.1 != bytes.len() as u64 {
            return Err(BindingError::Range("owned_expert_extent"));
        }
        if let Some(bank) = self.resident_experts {
            let resident = bank.tensor(tensor_role, tensor)?;
            let bytes = self.source.copy_resident_tensor(resident, range.0, bytes).map_err(BindingError::Io)?;
            bank.note_copy(bytes.len());
            Ok(bytes)
        } else {
            self.source.read_tensor_owned(tensor.tensor_number, range.0, bytes).map_err(BindingError::Io)
        }
    }

    /// No-copy, fixed expert span of the actual retained catalog. The source
    /// fence stays held; completion still requires explicit finish.
    pub fn resident_matrix_span(&self, role: LayerRole) -> Result<ResidentExpertBankSpan, BindingError> {
        let tensor_role = self.role(role)?;
        let tensor = self.tensor(role)?;
        self.validate_descriptor(role)?;
        let bank = self.resident_experts.ok_or(BindingError::Role("resident_expert_source_absent"))?;
        bank.span(tensor_role, tensor, self.expert)
    }

    /// Consumes the actual source loan. A failed finish is not publication.
    pub fn finish(self) -> Result<(), BindingError> {
        self.source.finish().map_err(BindingError::Io)
    }
}
