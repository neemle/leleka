//! Binding of the two pinned GGUF shards into a Qwen4ExpArtifact (identity, split and metadata checks), and its
//! read API: tensor lookup and streaming of rows, expert rows, whole matrices and the token embedding table.

use super::expert_weights::file_of_mut;
use super::{
    BindingError, GlobalRole, LogicalShardView, MetadataSnapshot, PinnedModel, Qwen4ExpArtifact, Qwen4ExpTopology,
    ResolvedTensor, RowRange, RowTableSource, TensorRole, TokenizerMetadata, VerifiedGgufFile, check_row_range, io,
    plan_row, plan_stream_rows, topology, validate_logical_views, validate_owner_index_split,
    validate_owner_metadata_split,
};

impl Qwen4ExpArtifact {
    pub fn bind(shard0: VerifiedGgufFile, shard1: VerifiedGgufFile) -> Result<Self, BindingError> {
        let owners = [shard0, shard1];
        let model = PinnedModel::by_tensor_total(owners[0].index().summary.split_tensors_count);
        for (index, owner) in owners.iter().enumerate() {
            if !model.is_pinned_shard(index, owner.index().summary.file_size, owner.artifact_sha256()) {
                return Err(BindingError::Identity(index as u8));
            }
        }
        Self::bind_after_identity(owners)
    }

    pub(super) fn bind_after_identity(owners: [VerifiedGgufFile; 2]) -> Result<Self, BindingError> {
        let mut owners = owners;
        check_owner_split(&mut owners)?;
        let [metadata0, metadata1] = read_profile_snapshots(&mut owners)?;
        let views = [
            LogicalShardView { index: owners[0].index(), metadata: metadata0 },
            LogicalShardView { index: owners[1].index(), metadata: metadata1 },
        ];
        let validated = validate_logical_views(views)?;
        Ok(Self {
            shards: owners,
            topology: validated.topology,
            tokenizer: validated.tokenizer,
            roles: validated.roles,
            resident_experts: None,
            expert_override: None,
            expert_form: None,
        })
    }

    pub fn topology(&self) -> &Qwen4ExpTopology {
        &self.topology
    }
    pub fn tokenizer(&self) -> &TokenizerMetadata {
        &self.tokenizer
    }

    pub fn tensor(&self, role: TensorRole) -> Result<&ResolvedTensor, BindingError> {
        self.roles.get(&role).ok_or(BindingError::Role("not_present"))
    }

    /// Recheck the retained verified source without rereading immutable weights.
    pub fn validate_tensor_source(&mut self, role: TensorRole) -> Result<(), BindingError> {
        let tensor = self.roles.get(&role).ok_or(BindingError::Role("not_present"))?;
        file_of_mut(&mut self.shards, &mut self.expert_override, role, tensor.shard)
            .stream_tensor(tensor.tensor_number, 0, 0, |_| Ok(()))
            .map_err(BindingError::Io)
    }

    /// Geometry and a duplicated descriptor of a 2-D row table, for positional
    /// batched reads that must return exactly the bytes `stream_row` would.
    /// Row 0 and the last row pass the single-row planner's admission.
    pub fn row_table_source(&self, role: TensorRole) -> Result<RowTableSource, BindingError> {
        let tensor = self.roles.get(&role).ok_or(BindingError::Role("not_present"))?;
        if tensor.dimensions.len() != 2 {
            return Err(BindingError::Role("rank_mismatch"));
        }
        let n_rows = tensor.dimensions[1];
        let (first, row_bytes) = plan_row(tensor, 0, None)?;
        let (last, _) = plan_row(tensor, n_rows.checked_sub(1).ok_or(BindingError::Range("row_index"))?, None)?;
        if first != 0 || last != (n_rows - 1) * row_bytes {
            return Err(BindingError::Geometry("row_stride"));
        }
        let file = self.shards[tensor.shard as usize].duplicate_descriptor().map_err(BindingError::Io)?;
        Ok(RowTableSource { file, table_offset: tensor.absolute_start, n_rows, row_bytes, file_size: tensor.file_size })
    }

    pub fn stream_row(
        &mut self,
        role: TensorRole,
        row: u64,
        mut consume: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), BindingError> {
        let tensor = self.roles.get(&role).ok_or(BindingError::Role("not_present"))?;
        let range = plan_row(tensor, row, None)?;
        self.shards[tensor.shard as usize]
            .stream_tensor(tensor.tensor_number, range.0, range.1, |chunk| consume(chunk))
            .map_err(BindingError::Io)
    }

    /// Whole native token table from the same retained verified GGUF owner.
    /// This closed global source does not widen the expert/row planners.
    pub fn stream_token_embedding(&mut self, consume: impl FnMut(&[u8]) -> io::Result<()>) -> Result<(), BindingError> {
        let tensor =
            self.roles.get(&TensorRole::Global(GlobalRole::TokenEmbedding)).ok_or(BindingError::Role("not_present"))?;
        if tensor.shard != 0
            || tensor.dimensions != [u64::from(self.topology.embedding_length), 248_320]
            || tensor.byte_length == 0
        {
            return Err(BindingError::Range("token_embedding_extent"));
        }
        self.shards[tensor.shard as usize]
            .stream_tensor(tensor.tensor_number, 0, tensor.byte_length, consume)
            .map_err(BindingError::Io)
    }

    pub fn stream_expert_row(
        &mut self,
        role: TensorRole,
        expert: u64,
        row: u64,
        mut consume: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), BindingError> {
        let tensor = self.roles.get(&role).ok_or(BindingError::Role("not_present"))?;
        check_row_range(tensor, row, 1)?;
        let range = plan_row(tensor, row, Some(expert))?;
        file_of_mut(&mut self.shards, &mut self.expert_override, role, tensor.shard)
            .stream_tensor(tensor.tensor_number, range.0, range.1, |chunk| consume(chunk))
            .map_err(BindingError::Io)
    }

    /// Exact existing expert-row planner with a caller-owned initialized final
    /// span. No geometry/range widening or source reopen; errors drop the owner.
    pub fn read_expert_rows_owned(
        &mut self,
        role: TensorRole,
        expert: u64,
        rows: RowRange,
        bytes: Box<[u8]>,
    ) -> Result<Box<[u8]>, BindingError> {
        let tensor = self.roles.get(&role).ok_or(BindingError::Role("not_present"))?;
        let range = plan_stream_rows(tensor, role, rows.first, rows.count, Some(expert))?;
        if range.1 != bytes.len() as u64 {
            return Err(BindingError::Range("owned_expert_extent"));
        }
        let file = file_of_mut(&mut self.shards, &mut self.expert_override, role, tensor.shard);
        if let Some(bank) = &self.resident_experts {
            let resident = bank.tensor(role, tensor)?;
            let bytes = file.copy_resident_tensor(resident, range.0, bytes).map_err(BindingError::Io)?;
            bank.note_copy(bytes.len());
            Ok(bytes)
        } else {
            file.read_tensor_owned(tensor.tensor_number, range.0, bytes).map_err(BindingError::Io)
        }
    }

    /// Stream 1..64 ordered rows, or one complete closed MoE matrix.
    /// The retained verified file is never reopened. All geometry and complete
    /// span checks precede the first callback; chunks may cross row boundaries
    /// and remain bounded by the 16 MiB file-stream buffer.
    pub fn stream_rows(
        &mut self,
        role: TensorRole,
        first: u64,
        count: u64,
        consume: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), BindingError> {
        let tensor = self.roles.get(&role).ok_or(BindingError::Role("not_present"))?;
        let range = plan_stream_rows(tensor, role, first, count, None)?;
        file_of_mut(&mut self.shards, &mut self.expert_override, role, tensor.shard)
            .stream_tensor(tensor.tensor_number, range.0, range.1, consume)
            .map_err(BindingError::Io)
    }

    /// Stream 1..64 rows or one complete closed MoE matrix of one expert.
    /// Callback chunk boundaries are independent of encoded row boundaries.
    /// File-size checks and consumer-error propagation are the same as for
    /// `stream_expert_row`; no decoding or numeric operation is performed.
    pub fn stream_expert_rows(
        &mut self,
        role: TensorRole,
        expert: u64,
        rows: RowRange,
        consume: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), BindingError> {
        let tensor = self.roles.get(&role).ok_or(BindingError::Role("not_present"))?;
        let range = plan_stream_rows(tensor, role, rows.first, rows.count, Some(expert))?;
        file_of_mut(&mut self.shards, &mut self.expert_override, role, tensor.shard)
            .stream_tensor(tensor.tensor_number, range.0, range.1, consume)
            .map_err(BindingError::Io)
    }
}

/// Both shards say they are the two halves of the split, in the index and in the split metadata.
fn check_owner_split(owners: &mut [VerifiedGgufFile; 2]) -> Result<(), BindingError> {
    validate_owner_index_split(owners)?;
    let split_metadata =
        [owners[0].split_snapshot().map_err(BindingError::Io)?, owners[1].split_snapshot().map_err(BindingError::Io)?];
    validate_owner_metadata_split(&split_metadata)
}

/// The profile snapshots of both shards, with the tokenizer of shard 0.
fn read_profile_snapshots(owners: &mut [VerifiedGgufFile; 2]) -> Result<[MetadataSnapshot; 2], BindingError> {
    let mut snapshots = [
        owners[0].profile_snapshot().map_err(BindingError::Io)?,
        owners[1].profile_snapshot().map_err(BindingError::Io)?,
    ];
    // Profile/topology admission precedes tokenizer parsing and validation.
    if snapshots[0].architecture.as_deref() != Some("qwen4exp") {
        return Err(BindingError::Metadata("general.architecture"));
    }
    if snapshots[1].architecture.as_deref().is_some_and(|value| value != "qwen4exp") {
        return Err(BindingError::Metadata("general.architecture"));
    }
    topology(&snapshots[0])?;
    snapshots[0].tokenizer = owners[0].tokenizer_snapshot().map_err(BindingError::Io)?;
    Ok(snapshots)
}
