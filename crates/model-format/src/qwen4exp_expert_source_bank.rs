//! Optional raw encoded source retention, distinct from finite/device admission.
use super::{
    BTreeMap, BTreeSet, BindingError, Error, LayerRole, PINNED_IDENTITIES, Qwen4ExpArtifact, ResolvedTensor,
    TensorIndex, TensorRole, VerifiedGgufFile, expert_roles, fmt, gguf, io, plan_stream_rows, topology,
};
use std::{cell::Cell, mem::size_of, rc::Rc};
#[cfg(target_os = "linux")]
use std::{fs::File, io::Read};

const BANKS: usize = 48 * 3;
const SOURCE_CAP: u64 = 52 * 1024 * 1024 * 1024;
const FUTURE_HEADROOM: u64 = 8 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
pub struct ResidentExpertSourceReport {
    pub source_bytes: u64,
    pub charged_bytes: u64,
    pub bank_count: u32,
    pub source_cap_bytes: u64,
    pub observed_mem_available_bytes: u64,
    pub future_headroom_bytes: u64,
    pub shard0_sha256: [u8; 32],
    pub copied_spans: u64,
    pub copied_bytes: u64,
    /// The banks are read-only shared mappings of shard 0 (`load_mapped_expert_source`), not RAM copies.
    pub file_mapped: bool,
}
#[derive(Debug)]
pub enum ResidentExpertSourceError {
    Geometry,
    Allocation,
    MemoryAdmission,
    AlreadyEnabled,
    Read(BindingError),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct BankDescriptor {
    role: TensorRole,
    tensor_number: usize,
    raw_kind: u32,
    absolute_start: u64,
    file_size: u64,
    bytes: usize,
}
struct Bank {
    descriptor: BankDescriptor,
    tensor: Rc<gguf::ResidentTensor>,
}
pub(super) struct ResidentExpertBank {
    banks: Rc<Vec<Bank>>,
    report: ResidentExpertSourceReport,
    copied_spans: Cell<u64>,
    copied_bytes: Cell<u64>,
}

#[path = "qwen4exp_digest_capture.rs"]
mod digest_capture;
pub use digest_capture::ProvisionalExpertSource;

/// Complete admitted catalog retention. This owns existing storage only:
/// no current-row, finite, registration, alias or completion authority.
pub struct ResidentExpertBankLease {
    banks: Rc<Vec<Bank>>,
    report: ResidentExpertSourceReport,
}
/// Exact named bank retained from an admitted catalog, not caller bytes/ranges.
/// `bytes` is initialized immutable addressability, never a finite/pinned proof.
#[derive(Clone)]
pub struct ResidentExpertBankMember {
    descriptor: BankDescriptor,
    tensor: Rc<gguf::ResidentTensor>,
}

/// Immutable initialized fixed-expert addressability, not source health,
/// registration, finite data or a runtime row/Context certificate.
#[derive(Clone)]
pub struct ResidentExpertBankSpan {
    member: ResidentExpertBankMember,
    expert: u32,
    offset: usize,
    length: usize,
}

#[path = "qwen4exp_expert_source_bank/retention_metadata_bytes.rs"]
mod retention_metadata_bytes;
#[allow(unused_imports)]
pub use retention_metadata_bytes::*;
#[path = "qwen4exp_expert_source_bank/qwen4_exp_artifact.rs"]
mod qwen4_exp_artifact;
#[allow(unused_imports)]
pub use qwen4_exp_artifact::*;
#[path = "qwen4exp_expert_source_bank/resident_expert_bank_lease.rs"]
mod resident_expert_bank_lease;
#[allow(unused_imports)]
pub use resident_expert_bank_lease::*;
