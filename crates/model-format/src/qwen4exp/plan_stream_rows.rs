//! Moved out of the parent module by STRA-338: fn plan_stream_rows, fn plan_row_span, impl RoutedMoeSourceScope.

#[allow(unused_imports)]
use super::*;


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
    use LayerRole as L;
    let (columns, rows, routed) = match role {
        TensorRole::Layer {
            role: L::FfnGateExperts | L::FfnUpExperts,
            ..
        } => (2560, 640, true),
        TensorRole::Layer {
            role: L::FfnDownExperts,
            ..
        } => (640, 2560, true),
        TensorRole::Layer {
            role: L::FfnGateShared | L::FfnUpShared,
            ..
        } => (2560, 640, false),
        TensorRole::Layer {
            role: L::FfnDownShared,
            ..
        } => (640, 2560, false),
        TensorRole::Layer {
            role: L::AttnQkv, ..
        } => (2560, 10240, false),
        TensorRole::Layer {
            role: L::AttnGate, ..
        } => (2560, 6144, false),
        TensorRole::Layer {
            role: L::SsmConv1d, ..
        } => (4, 10240, false),
        TensorRole::Layer {
            layer: 1,
            role: L::PleKey,
        } if tensor.kind == 30 => (2560, 10240, false),
        TensorRole::Layer {
            layer: 1,
            role: L::PleValue,
        } if tensor.kind == 30 => (2560, 2560, false),
        TensorRole::Layer {
            layer: 1,
            role: L::PleConv1d,
        } if tensor.kind == 1 => (4, 10240, false),
        TensorRole::Layer {
            role: L::SsmOut | L::AttnOutput,
            ..
        } => (6144, 2560, false),
        TensorRole::Layer { role: L::AttnQ, .. } => (2560, 12288, false),
        TensorRole::Layer {
            role: L::AttnK | L::AttnV | L::IndexerQProj | L::FfnGateInp,
            ..
        } => (2560, 512, false),
        TensorRole::Layer {
            role: L::IndexerKProj,
            ..
        } => (2560, 128, false),
        TensorRole::Layer {
            role: L::HcAttnDown | L::HcFfnDown,
            ..
        }
        | TensorRole::Global(GlobalRole::OutputHcDown) => (10240, 320, false),
        TensorRole::Layer {
            role: L::HcAttnUp | L::HcFfnUp,
            ..
        }
        | TensorRole::Global(GlobalRole::OutputHcUp) => (320, 10240, false),
        // The complete vocabulary-major head / embedding table: the native head and embedding owners
        // (`generate.cpp` NativeHead / embedding upload) read each as ONE whole-tensor stream.
        TensorRole::Global(GlobalRole::Output | GlobalRole::TokenEmbedding) => (2560, 248320, false),
        _ => return Err(BindingError::Range("row_count")),
    };
    let expected = [columns, rows, 512];
    if first != 0
        || count != rows
        || expert.is_some() != routed
        || tensor.dimensions != expected[..if routed { 3 } else { 2 }]
    {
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
    let end_row = first
        .checked_add(count)
        .ok_or(BindingError::Range("row_index"))?;
    let (offset, row_bytes) = plan_row(tensor, first, expert)?;
    let (last_offset, last_bytes) = plan_row(tensor, end_row - 1, expert)?;
    let bytes = row_bytes
        .checked_mul(count)
        .ok_or(BindingError::Range("byte_count"))?;
    let end = offset
        .checked_add(bytes)
        .ok_or(BindingError::Range("row_offset"))?;
    if last_bytes != row_bytes
        || last_offset.checked_add(last_bytes) != Some(end)
        || end > tensor.byte_length
    {
        return Err(BindingError::Range("tensor_bounds"));
    }
    if tensor
        .absolute_start
        .checked_add(end)
        .is_none_or(|absolute_end| absolute_end > tensor.file_size)
    {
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
        if !matches!(
            role,
            LayerRole::FfnGateExperts | LayerRole::FfnUpExperts | LayerRole::FfnDownExperts
        ) {
            return Err(BindingError::Role("routed_moe_source"));
        }
        Ok(TensorRole::Layer {
            layer: self.layer,
            role,
        })
    }
    /// Every request rechecks its exact immutable indexed tensor and empty-span
    /// extent. Source length observations belong to begin/explicit finish.
    pub fn tensor(&self, role: LayerRole) -> Result<&ResolvedTensor, BindingError> {
        let tensor = self
            .roles
            .get(&self.role(role)?)
            .ok_or(BindingError::Role("not_present"))?;
        if tensor.shard != 0 {
            return Err(BindingError::Geometry("routed_moe_source_shard"));
        }
        Ok(tensor)
    }
    pub fn validate_descriptor(&self, role: LayerRole) -> Result<(), BindingError> {
        let tensor = self.tensor(role)?;
        self.source
            .validate_tensor(tensor.tensor_number)
            .map_err(BindingError::Io)
    }
    /// One complete actual matrix of this source's fixed expert only.
    pub fn stream_matrix(
        &mut self,
        role: LayerRole,
        consume: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), BindingError> {
        let tensor_role = self.role(role)?;
        let tensor = self
            .roles
            .get(&tensor_role)
            .ok_or(BindingError::Role("not_present"))?;
        if tensor.shard != 0 {
            return Err(BindingError::Geometry("routed_moe_source_shard"));
        }
        let rows = if role == LayerRole::FfnDownExperts {
            2560
        } else {
            640
        };
        let range = plan_stream_rows(tensor, tensor_role, 0, rows, Some(u64::from(self.expert)))?;
        self.source
            .stream_tensor(tensor.tensor_number, range.0, range.1, consume)
            .map_err(BindingError::Io)
    }
    /// Whole fixed-expert span into its initialized final owner, retaining the
    /// same real source loan and full original stream bounds/size observations.
    pub fn read_matrix_owned(
        &mut self,
        role: LayerRole,
        bytes: Box<[u8]>,
    ) -> Result<Box<[u8]>, BindingError> {
        let tensor_role = self.role(role)?;
        let tensor = self
            .roles
            .get(&tensor_role)
            .ok_or(BindingError::Role("not_present"))?;
        if tensor.shard != 0 {
            return Err(BindingError::Geometry("routed_moe_source_shard"));
        }
        let rows = if role == LayerRole::FfnDownExperts {
            2560
        } else {
            640
        };
        let range = plan_stream_rows(tensor, tensor_role, 0, rows, Some(u64::from(self.expert)))?;
        if range.1 != bytes.len() as u64 {
            return Err(BindingError::Range("owned_expert_extent"));
        }
        if let Some(bank) = self.resident_experts {
            let resident = bank.tensor(tensor_role, tensor)?;
            let bytes = self
                .source
                .copy_resident_tensor(resident, range.0, bytes)
                .map_err(BindingError::Io)?;
            bank.note_copy(bytes.len());
            Ok(bytes)
        } else {
            self.source
                .read_tensor_owned(tensor.tensor_number, range.0, bytes)
                .map_err(BindingError::Io)
        }
    }

    /// No-copy, fixed expert span of the actual retained catalog. The source
    /// fence stays held; completion still requires explicit finish.
    pub fn resident_matrix_span(
        &self,
        role: LayerRole,
    ) -> Result<ResidentExpertBankSpan, BindingError> {
        let tensor_role = self.role(role)?;
        let tensor = self.tensor(role)?;
        self.validate_descriptor(role)?;
        let bank = self
            .resident_experts
            .ok_or(BindingError::Role("resident_expert_source_absent"))?;
        bank.span(tensor_role, tensor, self.expert)
    }

    /// Consumes the actual source loan. A failed finish is not publication.
    pub fn finish(self) -> Result<(), BindingError> {
        self.source.finish().map_err(BindingError::Io)
    }
}
