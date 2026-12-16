//! Literal FileExpertSource GGUF role directory. No payload copy, finite or
//! pinning authority. The immutable directory retains the actual admitted FD.
use super::compiled_shapes;
use super::{BindingError, LayerRole, Qwen4ExpArtifact, ResolvedTensor, TensorRole, gguf, plan_stream_rows};
use std::mem::size_of;
#[derive(Clone, Copy)]
pub struct FileExpertExtent {
    role: TensorRole,
    absolute: u64,
    bytes: u64,
    expert_bytes: usize,
    kind: u32,
}
impl FileExpertExtent {
    pub fn role(&self) -> TensorRole {
        self.role
    }
    pub fn absolute_start(&self) -> u64 {
        self.absolute
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn expert_bytes(&self) -> usize {
        self.expert_bytes
    }
    pub fn raw_kind(&self) -> u32 {
        self.kind
    }
    /// Routed experts of the bank: its bytes are this many equal spans of `expert_bytes`.
    pub fn experts(&self) -> usize {
        usize::try_from(self.bytes).map_or(0, |bytes| bytes / self.expert_bytes.max(1))
    }
}
pub struct FileExpertSourceLease {
    file: gguf::ExpertFileOwner,
    members: Vec<FileExpertExtent>,
    metadata_bytes: usize,
}
impl FileExpertSourceLease {
    pub fn file(&self) -> &std::fs::File {
        self.file.file()
    }
    pub fn indexed_bytes(&self) -> u64 {
        self.file.indexed_bytes()
    }
    pub fn digest(&self) -> [u8; 32] {
        self.file.digest()
    }
    pub fn metadata_bytes(&self) -> usize {
        self.metadata_bytes
    }
    pub fn validate_current(&self) -> Result<(), BindingError> {
        self.file.validate_current().map_err(BindingError::Io)
    }
    /// Trunk layers that have routed experts.
    pub fn layers(&self) -> usize {
        self.members.len() / 3
    }
    pub fn member(&self, layer: u8, role: LayerRole) -> Result<&FileExpertExtent, BindingError> {
        let r = match role {
            LayerRole::FfnGateExperts => 0,
            LayerRole::FfnUpExperts => 1,
            LayerRole::FfnDownExperts => 2,
            _ => return Err(BindingError::Role("file_expert_role")),
        };
        self.members.get(usize::from(layer) * 3 + r).ok_or(BindingError::Range("file_expert_layer"))
    }
}
impl Qwen4ExpArtifact {
    pub fn file_expert_source_lease(&self) -> Result<FileExpertSourceLease, BindingError> {
        // One descriptor and offsets into it: experts that are files of their own have no such form.
        if self.expert_file().has_external_tensors() {
            return Err(BindingError::Role("file_expert_weight_files"));
        }
        let members = self.file_expert_extents()?;
        let file = self.expert_file().expert_file_owner().map_err(BindingError::Io)?;
        let metadata_bytes = members
            .capacity()
            .checked_mul(size_of::<FileExpertExtent>())
            .and_then(|n| n.checked_add(size_of::<FileExpertSourceLease>()))
            .ok_or(BindingError::Geometry("file_expert_metadata"))?;
        if metadata_bytes > 16 * 1024 * 1024 {
            return Err(BindingError::Geometry("file_expert_metadata"));
        }
        Ok(FileExpertSourceLease { file, members, metadata_bytes })
    }

    /// The extent of every routed-expert bank, in layer order.
    fn file_expert_extents(&self) -> Result<Vec<FileExpertExtent>, BindingError> {
        let (blocks, experts) = (self.topology.block_count, self.topology.expert_count);
        let layers = compiled_shapes::expert_layers(blocks, experts, self.topology.embedding_length)
            .ok_or(BindingError::Geometry("file_expert_metadata"))?;
        let count = usize::from(layers) * 3;
        let mut members = Vec::new();
        members.try_reserve_exact(count).map_err(|_| BindingError::Io("file expert directory allocation".into()))?;
        if members.capacity() > count {
            return Err(BindingError::Geometry("file_expert_metadata"));
        }
        for layer in 0..layers {
            for role in [LayerRole::FfnGateExperts, LayerRole::FfnUpExperts, LayerRole::FfnDownExperts] {
                members.push(self.file_expert_extent(layer, role)?);
            }
        }
        Ok(members)
    }

    /// The extent of one routed-expert bank in the file, after the bank shape and stride admission.
    fn file_expert_extent(&self, layer: u8, role: LayerRole) -> Result<FileExpertExtent, BindingError> {
        let named = TensorRole::Layer { layer, role };
        let tensor = self.roles.get(&named).ok_or(BindingError::Role("file_expert_role"))?;
        // Reuse the actual routed bank shape/kind/domain admission; no wider stream geometry.
        if tensor.shard != 0 || tensor.dimensions.len() != 3 {
            return Err(BindingError::Geometry("file_expert_bank"));
        }
        let length = expert_stride(tensor, named)?;
        self.expert_file().validate_empty_tensor_source(tensor.tensor_number).map_err(BindingError::Io)?;
        Ok(FileExpertExtent {
            role: named,
            absolute: tensor.absolute_start,
            bytes: tensor.byte_length,
            expert_bytes: usize::try_from(length).map_err(|_| BindingError::Range("file_expert_bytes"))?,
            kind: tensor.kind,
        })
    }

    pub fn validate_file_expert_source(&self, lease: &FileExpertSourceLease) -> Result<(), BindingError> {
        lease.validate_current()?;
        if self.expert_file().artifact_sha256() != lease.digest()
            || self.expert_file().index().summary.file_size != lease.indexed_bytes()
        {
            return Err(BindingError::Identity(0));
        }
        // Two dup'd file descriptors of the same actual admitted FD, not pathname identity.
        let current = self.expert_file().expert_file_owner().map_err(BindingError::Io)?;
        check_same_file(&current, lease)?;
        self.check_lease_members(lease)
    }

    /// Every member of the lease still describes the tensor of its role.
    fn check_lease_members(&self, lease: &FileExpertSourceLease) -> Result<(), BindingError> {
        for member in &lease.members {
            let tensor = self.roles.get(&member.role).ok_or(BindingError::Role("file_expert_role"))?;
            if tensor.absolute_start != member.absolute
                || tensor.byte_length != member.bytes
                || tensor.kind != member.kind
            {
                return Err(BindingError::Geometry("file_expert_directory"));
            }
        }
        Ok(())
    }
}

/// The bytes of one expert of the bank: the experts are equal spans that fill the tensor from its start.
fn expert_stride(tensor: &ResolvedTensor, named: TensorRole) -> Result<u64, BindingError> {
    let &[_, rows, experts] = tensor.dimensions.as_slice() else {
        return Err(BindingError::Geometry("file_expert_bank"));
    };
    let (offset, length) = plan_stream_rows(tensor, named, 0, rows, Some(0))?;
    if offset != 0 || length.checked_mul(experts) != Some(tensor.byte_length) {
        return Err(BindingError::Geometry("file_expert_bank"));
    }
    Ok(length)
}

/// The current owner and the lease name the same device and inode.
#[cfg(unix)]
fn check_same_file(current: &gguf::ExpertFileOwner, lease: &FileExpertSourceLease) -> Result<(), BindingError> {
    use std::os::unix::fs::MetadataExt;
    let a = current.file().metadata().map_err(|e| BindingError::Io(e.into()))?;
    let b = lease.file().metadata().map_err(|e| BindingError::Io(e.into()))?;
    if a.dev() != b.dev() || a.ino() != b.ino() {
        return Err(BindingError::Identity(0));
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_same_file(_current: &gguf::ExpertFileOwner, _lease: &FileExpertSourceLease) -> Result<(), BindingError> {
    Ok(())
}
